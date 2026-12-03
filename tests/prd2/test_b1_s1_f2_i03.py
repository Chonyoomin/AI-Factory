import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from factory.config import FactoryError, Settings
from factory.models import Router
from factory.orchestration import Workflow
from factory.persistence import Store
from factory.schemas import Approval, ModelResponse, Plan
from factory.security import Git

ROOT = Path(__file__).resolve().parents[2]
FINDING = "Bootstrap fixture verified the runner boundary."
REQUIREMENT = "S1-R1"
ISSUE = "S1-I1"
COMMAND = ["python", "-I", "-B", "/opt/factory/run-tests.py", "tests"]


def task(name, dependencies):
    return {
        "task_id": name,
        "requirement_ids": [REQUIREMENT],
        "objective": f"Implement {name}",
        "dependencies": dependencies,
        "allowed_paths": ["src/", "tests/"],
        "acceptance_criteria": ["The CLI prints its help."],
        "validation_commands": [COMMAND],
    }


class PlanningFixture:
    def __init__(self):
        self.roles = []
        self.architecture_input = None
        self.planning_input = None

    async def generate(self, request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        self.roles.append(role)
        frame = json.loads(request.prompt)
        evidence = frame["evidence"]
        if role == "architect":
            self.architecture_input = evidence
            uses_finding = FINDING in json.dumps(evidence)
            payload = {
                "markdown": f"# Candidate architecture\n\n{FINDING if uses_finding else 'No finding supplied.'}",
                "decisions": ["Separate planning from implementation."],
                "review": "Fixture architecture review",
            }
        elif role == "planner":
            self.planning_input = evidence
            payload = {"tasks": [task("T2", ["T1"]), task("T1", [])]}
        else:
            pytest.fail(f"Unexpected stage in planning fixture: {role}", pytrace=False)
        return ModelResponse(content=json.dumps({"summary": f"Fixture {role}", "payload": payload}))


@pytest.fixture
def planning(tmp_path, monkeypatch):
    settings = Settings(ROOT)
    for role in settings.models.agents:
        settings.models.agents[role] = "qwen-local"
    monkeypatch.setenv("LOCAL_MODEL_ID", "synthetic-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    Git(workspace).call("init")
    product = tmp_path / "product.md"
    product.write_text("# Fixture CLI\n\nProvide a help command.", encoding="utf-8")
    bootstrap = tmp_path / "bootstrap.md"
    bootstrap.write_text(f"# Bootstrap findings\n\n{FINDING}", encoding="utf-8")
    store = Store(tmp_path / "state")
    adapter = PlanningFixture()
    workflow = Workflow(settings, store, router=Router(settings, store, {"qwen-local": adapter}))
    project = workflow.register("planning", workspace, prd=product, references=[bootstrap])
    source = store.artifact(project.id, "source")[0]
    requirements = [
        {
            "id": REQUIREMENT,
            "statement": "Provide help",
            "acceptance": ["Help succeeds"],
            "sources": [source["locator"]],
        }
    ]
    issues = [
        {"id": ISSUE, "title": "CLI help", "requirement_ids": [REQUIREMENT], "dependencies": []}
    ]
    project.stage = "architecture"
    store.checkpoint(
        project,
        "fixture_approved_intake",
        artifacts={
            "REQUIREMENTS.json": requirements,
            "ISSUES.json": issues,
            "ingestion-0.json": {"requirements": requirements, "issues": issues},
            "INTAKE_PROVENANCE.json": {"requirement_issues": {REQUIREMENT: [ISSUE]}},
        },
    )
    return workflow, store, adapter


def test_architecture_receives_read_only_bootstrap_findings_and_accepted_slices(planning):
    workflow, store, adapter = planning
    references_before = store.artifact("planning", "references")
    intake_before = store.artifact("planning", "INTAKE_PROVENANCE.json")
    result = asyncio.run(workflow.run("planning"))
    assert result.status == "waiting" and result.gate == "plan"
    evidence = json.dumps(adapter.architecture_input)
    assert FINDING in evidence
    assert ISSUE in evidence and REQUIREMENT in evidence
    assert FINDING in store.artifact("planning", "ARCHITECTURE.md")
    assert store.artifact("planning", "references") == references_before
    assert store.artifact("planning", "INTAKE_PROVENANCE.json") == intake_before


def test_planning_orders_prerequisites_and_requires_exact_approval_on_resume(planning):
    workflow, store, adapter = planning
    waiting = asyncio.run(workflow.run("planning"))
    assert waiting.status == "waiting" and waiting.gate == "plan"
    proposed = store.artifact("planning", "TASKS.json")
    assert [item["task_id"] for item in proposed] == ["B1-T1", "B1-T2"]
    assert proposed[1]["dependencies"] == ["B1-T1"]
    assert all(item["requirement_ids"] == [REQUIREMENT] for item in proposed)
    assert ISSUE in json.dumps(adapter.planning_input)
    assert "approval-plan.json" not in store.artifact_names("planning")
    assert asyncio.run(workflow.run("planning")).pending_fingerprint == waiting.pending_fingerprint
    with pytest.raises(FactoryError, match="active gate and fingerprint"):
        workflow.approve(
            "planning",
            Approval(gate="plan", fingerprint="stale", actor="fixture-operator", approved=True),
        )
    approved = workflow.approve(
        "planning",
        Approval(
            gate="plan",
            fingerprint=waiting.pending_fingerprint,
            actor="fixture-operator",
            approved=True,
        ),
    )
    assert (
        store.artifact("planning", "approval-plan.json")["fingerprint"]
        == waiting.pending_fingerprint
    )
    workflow.set_status(approved.id, "pause")
    paused = store.get(approved.id)
    proposed[0]["objective"] = "Changed fixture implementation"
    store.checkpoint(paused, "fixture_revised_plan", artifacts={"TASKS.json": proposed})
    workflow.set_status(approved.id, "resume")
    blocked = asyncio.run(workflow.run(approved.id))
    assert blocked.status == "blocked" and blocked.stop_reason == "The plan approval is stale"
    assert adapter.roles == ["architect", "planner"]


def test_resume_blocks_implementation_without_recorded_plan_approval(planning):
    workflow, store, adapter = planning
    waiting = asyncio.run(workflow.run("planning"))
    assert waiting.gate == "plan"
    assert "approval-plan.json" not in store.artifact_names(waiting.id)

    # Simulate an interrupted handoff that left an implementation state without its approval.
    interrupted = waiting.model_copy(
        update={"status": "paused", "stage": "testing", "gate": None, "pending_fingerprint": None}
    )
    store.checkpoint(interrupted, "fixture_interrupted_implementation_handoff")
    resumed = workflow.set_status(waiting.id, "resume")
    assert resumed.status == "ready" and resumed.stage == "testing"
    blocked = asyncio.run(workflow.run(waiting.id))
    assert blocked.status == "blocked"
    assert blocked.stop_reason == "No artifact named approval-plan.json"
    assert adapter.roles == ["architect", "planner"]


@pytest.mark.parametrize(
    "tasks, problem",
    [
        ([task("T1", ["MISSING"])], "unknown dependencies"),
        ([task("T1", ["T2"]), task("T2", ["T1"])], "Dependency cycle"),
    ],
)
def test_plan_rejects_missing_or_cyclic_prerequisites(tasks, problem):
    with pytest.raises(ValidationError, match=problem):
        Plan.model_validate({"tasks": tasks})
