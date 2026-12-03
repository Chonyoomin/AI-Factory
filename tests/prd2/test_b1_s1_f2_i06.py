import asyncio
import json
from pathlib import Path

from factory.config import Settings
from factory.models import Router
from factory.orchestration import EVALUATORS, Workflow
from factory.persistence import Store, fingerprint
from factory.schemas import Approval, Evaluation, ModelResponse, Plan, Review, Usage, Validation
from factory.security import Git, Workspace

ROOT = Path(__file__).resolve().parents[2]


class AssessmentAdapter:
    def __init__(self):
        self.checkpoints = []
        self.planning_context = None

    async def generate(self, request):
        frame = json.loads(request.prompt)
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        if role == "architect":
            checkpoint = frame["evidence"]["requirements"]
            self.checkpoints.append(checkpoint)
            assert "Read-only" in request.instructions
            assert set(frame["tools"]).isdisjoint({"apply_patch", "create_file", "execute_command"})
            payload = {
                "markdown": "Candidate structural assessment",
                "review": f"Reviewed checkpoint {checkpoint['commit']}",
                "decisions": ["Consider extracting a shared interface"]
                if len(self.checkpoints) == 2
                else [],
            }
        else:
            assert role == "planner"
            self.planning_context = frame["evidence"]["architecture"]
            payload = {"tasks": [{**frame["task"], "dependencies": []}]}
        return ModelResponse(
            content=json.dumps({"summary": "Fixture verdict", "payload": payload}),
            usage=Usage(input_tokens=100, output_tokens=100),
        )


def test_candidate_assesses_two_checkpoints_across_restart(tmp_path, monkeypatch):
    settings = Settings(ROOT)
    for role in settings.models.agents:
        settings.models.agents[role] = "qwen-local"
    monkeypatch.setenv("LOCAL_MODEL_ID", "assessment-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    state = tmp_path / "state"
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    git = Git(workspace)
    git.call("init")
    source = tmp_path / "prd.md"
    source.write_text("# Assessment fixture\n\nAssess checkpoint evidence.", encoding="utf-8")
    ws = Workspace(workspace, settings.security)
    adapter = AssessmentAdapter()
    security_path = ROOT / "configs/security.yaml"
    original_security = security_path.read_bytes()

    def workflow():
        store = Store(state)
        return Workflow(settings, store, router=Router(settings, store, {"qwen-local": adapter}))

    factory = workflow()
    project = factory.register("assessment", workspace, prd=source, candidate=True)
    plan = Plan.model_validate(
        {
            "tasks": [
                {
                    "task_id": name,
                    "objective": "Add a fixture source file.",
                    "requirement_ids": ["R1"],
                    "dependencies": dependencies,
                    "allowed_paths": [
                        f"app/{name.lower()}.py",
                        f"tests/test_{name.lower()}_fixture.py",
                    ],
                    "acceptance_criteria": ["Store fixture data."],
                    "validation_commands": [settings.security.commands["pytest"].argv],
                }
                for name, dependencies in (("T1", []), ("T2", ["T1"]))
            ]
        }
    )
    architecture = {"markdown": "Fixture", "review": "Initial", "decisions": ["Keep boundaries"]}
    task_values = [task.model_dump() for task in plan.ordered()]
    factory.store.checkpoint(
        project,
        "fixture_plan",
        artifacts={"architecture.json": architecture, "TASKS.json": task_values},
    )
    approval = Approval(
        gate="plan",
        fingerprint=fingerprint(factory._plan_fingerprint(project, plan)),
        approved=True,
        actor="fixture",
    ).model_dump()
    factory.store.checkpoint(
        project, "fixture_approval", artifacts={"approval-plan.json": approval}
    )

    commits = []
    for task in plan.ordered():
        filename = task.allowed_paths[0]
        ws.edit(filename, "FIXTURE = True\n", None, task.allowed_paths, "coder")
        project.inventory = ws.snapshot()
        project.stage = "checkpoint"
        key = task.task_id
        revision = fingerprint({"head": project.head, "inventory": project.inventory})
        validation = Validation(
            command=task.validation_commands[0],
            environment="fixture",
            exit_code=0,
            stdout="Fixture passed",
            stderr="",
            duration_ms=0,
        )
        review = Review(approved=True, findings=[], summary="Fixture review")
        evaluation = Evaluation(
            passed=True,
            covered_requirements=task.requirement_ids,
            findings=[],
            defects=[],
            summary="Fixture evaluation",
        )
        factory.store.checkpoint(
            project,
            "fixture_validation",
            artifacts={
                f"{key}-validation.json": [validation.model_dump()],
                f"{key}-review.json": review.model_dump(),
                **{f"{key}-{role}.json": evaluation.model_dump() for role in EVALUATORS},
                **{
                    f"_{key}-{phase}-revision.json": revision
                    for phase in ("validation", "review", *EVALUATORS)
                },
            },
        )
        commit_approval = Approval(
            gate="checkpoint",
            fingerprint=fingerprint(factory._checkpoint_value(project, task)),
            approved=True,
            actor="fixture",
        ).model_dump()
        factory.store.checkpoint(
            project,
            "fixture_checkpoint_approval",
            artifacts={"approval-checkpoint.json": commit_approval},
        )
        asyncio.run(factory._step(project, ws))
        assert project.stage == "checkpoint_architecture"
        assert project.status == "ready"
        commits.append(project.head)
        assert factory.store.artifact(project.id, f"{key}-checkpoint.json") == {
            "commit": project.head
        }

        factory = workflow()
        project = factory.store.get(project.id)
        snapshot = ws.snapshot()
        asyncio.run(factory._step(project, ws))
        assert ws.snapshot() == snapshot
        assert git.identity() == (project.branch, project.head)
        record = factory.store.artifact(project.id, f"{key}-architecture-assessment.json")
        assert record["commit"] == project.head
        assert f"{key}-validation.json" in record["evidence"]
        assert record["outcome"] == ("no_change" if key == "T1" else "proposed")
        assert record["assessment"]["review"] == f"Reviewed checkpoint {project.head}"
        if key == "T1":
            assert f"{key}-architecture-planning-proposal.json" not in factory.store.artifact_names(
                project.id
            )
            assert project.stage == "testing"
            assert project.status == "ready"

    assert commits[0] != commits[1]
    assert [event["commit"] for event in adapter.checkpoints] == commits
    assert project.status == "complete"
    factory = workflow()
    asyncio.run(factory.run(project.id))
    assert len(adapter.checkpoints) == 2
    key = "T2-architecture-planning-proposal.json"
    proposal = factory.store.artifact(project.id, key)
    assert proposal["assessment"] == "T2-architecture-assessment.json"
    assert proposal["status"] == "pending_operator_review"
    asyncio.run(factory.standalone(project.id, "planner", "Review checkpoint proposals.", []))
    assert adapter.planning_context["proposals_for_operator_review"] == [proposal]
    assert factory.store.artifact(project.id, "approval-plan.json") == approval
    assert factory.store.artifact(project.id, "architecture.json") == architecture
    assert factory.store.artifact(project.id, "TASKS.json") == task_values
    assert security_path.read_bytes() == original_security
