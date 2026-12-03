import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.config import Settings
from factory.models import Router
from factory.orchestration import EVALUATORS, Workflow
from factory.persistence import Store, fingerprint
from factory.schemas import Approval, ModelResponse, Plan, Usage, Validation
from factory.security import Git

ROOT = Path(__file__).resolve().parents[2]
TEST = "tests/test_dispatch_fixture.py"
APP = "app/__main__.py"
REQUIREMENT = "R1"
TEST_CONTENT = """from pathlib import Path


def test_cli_source_exists():
    assert Path("app/__main__.py").is_file()
"""
APP_CONTENT = 'import argparse\nargparse.ArgumentParser(description="Fixture CLI").parse_args()\n'


class DispatchRunner:
    def check(self, workspace):
        return "dispatch-fixture"

    def run(self, workspace, command, tool):
        args = (
            [sys.executable, "-B", "-m", "app", "--help"]
            if tool == "launch_application"
            else [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "tests"]
        )
        process = subprocess.run(
            args, cwd=workspace.root, capture_output=True, text=True, timeout=20, check=False
        )
        return Validation(
            command=command,
            environment="dispatch-fixture",
            exit_code=process.returncode,
            stdout=process.stdout,
            stderr=process.stderr,
            duration_ms=0,
        )


class DispatchAdapter:
    def __init__(self, settings):
        self.commands = settings.security.commands
        self.roles = []
        self.wait = True
        self.test_path = TEST
        self.review_evidence = None

    async def generate(self, request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0].replace(" ", "_")
        frame = json.loads(request.prompt)
        self.roles.append(role)
        result = {"summary": role}
        if role == "tester" and self.wait and not frame["answers"]:
            result["question"] = "Continue the fixture task?"
        elif role in {"tester", "coder"}:
            path, content = (
                (self.test_path, TEST_CONTENT) if role == "tester" else (APP, APP_CONTENT)
            )
            result["changes"] = [{"path": path, "content": content, "before_sha256": None}]
            result["payload"] = {"summary": "Scoped fixture change"}
        elif role == "reviewer":
            self.review_evidence = frame["evidence"]
            result["payload"] = {"approved": True, "findings": [], "summary": "Fixture review"}
        elif role == "user_simulator" and "last_tool_results" not in frame:
            result["tools"] = [
                {"name": "launch_application", "command": self.commands["cli_help"].argv}
            ]
        else:
            assert role in EVALUATORS
            result["payload"] = {
                "passed": True,
                "covered_requirements": frame["task"]["requirement_ids"],
                "summary": "Fixture evaluation",
                "findings": [],
                "defects": [],
            }
        return ModelResponse(
            content=json.dumps(result), usage=Usage(input_tokens=100, output_tokens=100)
        )


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    settings = Settings(ROOT)
    for role in settings.models.agents:
        settings.models.agents[role] = "qwen-local"
    monkeypatch.setenv("LOCAL_MODEL_ID", "synthetic-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    workspace = tmp_path / "candidate"
    workspace.mkdir()
    Git(workspace).call("init")
    source = tmp_path / "prd.md"
    source.write_text("# Fixture dispatch\n\nCreate a CLI.", encoding="utf-8")
    store = Store(tmp_path / "state")
    adapter = DispatchAdapter(settings)

    def workflow():
        return Workflow(
            settings,
            store,
            runner=DispatchRunner(),
            router=Router(settings, store, {"qwen-local": adapter}),
        )

    return workflow, store, adapter, workspace, source, settings


def prepare(dispatch, *, task_index=0):
    factory, store, _, workspace, source, settings = dispatch
    workflow = factory()
    project = workflow.register("dispatch", workspace, prd=source)

    def agent_task(name, prerequisites):
        return {
            "task_id": name,
            "requirement_ids": [REQUIREMENT],
            "objective": "Implement the fixture CLI",
            "dependencies": prerequisites,
            "allowed_paths": [APP, TEST],
            "acceptance_criteria": ["Create the CLI entry point."],
            "validation_commands": [settings.security.commands["pytest"].argv],
        }

    tasks = [agent_task("T1", [])]
    if task_index:
        tasks.append(agent_task("T2", ["T1"]))
    plan = Plan.model_validate({"tasks": tasks})
    project.stage = "planning"
    project.status = "waiting"
    project.gate = "plan"
    project.task_index = task_index
    store.checkpoint(
        project, "fixture_plan", artifacts={"TASKS.json": tasks, "architecture.json": {}}
    )
    project.pending_fingerprint = fingerprint(workflow._plan_fingerprint(project, plan))
    store.checkpoint(project, "fixture_plan_gate")
    return project


def approve_plan(workflow, project):
    workflow.approve(
        project.id,
        Approval(
            gate="plan",
            fingerprint=project.pending_fingerprint,
            approved=True,
            actor="fixture-operator",
        ),
    )


def test_approved_dispatch_holds_one_claim_through_resume_and_records_evidence(dispatch):
    factory, store, adapter, workspace, _, settings = dispatch
    policy = settings.root / "configs/security.yaml"
    trusted_before = policy.read_bytes()
    gate = prepare(dispatch)
    workflow = factory()
    assert asyncio.run(workflow.run(gate.id)).gate == "plan"
    assert not adapter.roles
    assert "T1-claim.json" not in store.artifact_names(gate.id)

    approve_plan(workflow, gate)
    interrupted = asyncio.run(workflow.run(gate.id))
    assert interrupted.stage == "testing" and interrupted.question
    claim = store.artifact(gate.id, "T1-claim.json")
    assert claim["task"] == "T1" and claim["requirement_ids"] == [REQUIREMENT]
    assert claim["plan_fingerprint"] == gate.pending_fingerprint
    assert not (workspace / APP).exists()
    assert asyncio.run(factory().run(gate.id)).question
    assert adapter.roles == ["tester"]

    resumed = factory()
    resumed.answer(gate.id, "Continue")
    checkpoint = asyncio.run(resumed.run(gate.id))
    assert checkpoint.gate == "checkpoint"
    assert store.artifact(gate.id, "T1-claim.json") == claim
    assert len([record for record in store.records(gate.id) if record.kind == "task_claimed"]) == 1
    assert store.artifact(gate.id, "T1-red.json")[0]["exit_code"] == 1
    assert store.artifact(gate.id, "T1-validation.json")[0]["exit_code"] == 0
    assert store.artifact(gate.id, "T1-testing-paths.json") == [TEST]
    assert store.artifact(gate.id, "T1-coding-paths.json") == [APP]
    assert {entry["path"] for entry in adapter.review_evidence["changes"]} == {TEST, APP}
    records = store.records(gate.id)
    assert {
        record.data["skill"]
        for record in records
        if record.kind == "skill" and record.data.get("agent") == "coder"
    } == {"tdd", "caveman"}
    assert {path.relative_to(workspace).as_posix() for path in workspace.rglob("*.py")} == {
        TEST,
        APP,
    }
    assert policy.read_bytes() == trusted_before


def test_approved_task_waits_for_dependency_checkpoint(dispatch):
    factory, store, adapter, _, _, _ = dispatch
    gate = prepare(dispatch, task_index=1)
    workflow = factory()
    approve_plan(workflow, gate)
    blocked = asyncio.run(workflow.run(gate.id))
    assert blocked.status == "blocked"
    assert "prerequisite" in blocked.stop_reason.lower()
    assert not adapter.roles
    assert "T2-claim.json" not in store.artifact_names(gate.id)


def test_dispatch_cannot_write_an_unapproved_test_path(dispatch):
    factory, _, adapter, workspace, _, _ = dispatch
    gate = prepare(dispatch)
    adapter.wait = False
    adapter.test_path = "tests/outside_scope.py"
    workflow = factory()
    approve_plan(workflow, gate)
    blocked = asyncio.run(workflow.run(gate.id))
    assert blocked.status == "blocked" and adapter.roles == ["tester"]
    assert not (workspace / adapter.test_path).exists()
    assert not (workspace / APP).exists()
