import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from factory.config import FactoryError, Settings
from factory.execution import DockerRunner
from factory.github_push import GitHubPushAgent
from factory.models import Router
from factory.orchestration import EVALUATORS, Workflow
from factory.persistence import Project, Store
from factory.schemas import Approval, ModelRequest, ModelResponse, Tool, Usage, Validation
from factory.security import Git, Workspace

ROOT = Path(__file__).resolve().parents[2]
REVIEW = {"approved": True, "findings": [], "summary": "Evidence reviewed"}
PRD = {"accepted": True, "gaps": [], "material_changes": False, "summary": "Validated"}
ARCH = {"markdown": "# Design", "decisions": ["Use a CLI"], "review": "Reviewed"}
APP = "import argparse\nargparse.ArgumentParser(description='Synthetic CLI').parse_args()\n"
FIRST_TEST = """import subprocess
import sys

def test_cli_help():
    result = subprocess.run([sys.executable, "-m", "app", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "Synthetic CLI" in result.stdout
"""
SECOND_TEST = """import subprocess
import sys

def test_cli_version():
    result = subprocess.run([sys.executable, "-m", "app", "--version"], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.strip() == "1.0"
"""
VERSION = APP.replace(
    "argparse.ArgumentParser(description='Synthetic CLI').parse_args()",
    "parser = argparse.ArgumentParser(description='Synthetic CLI')\n"
    "parser.add_argument('--version', action='version', version='1.0')\n"
    "parser.parse_args()",
)


class FixtureRunner(DockerRunner):
    """Run only the fixed synthetic fixture, inside the test process environment."""

    def check(self, workspace: Workspace) -> str:
        return "fixture"

    def run(self, workspace: Workspace, command: list[str], tool: Tool) -> Validation:
        if tool == "launch_application":
            args = [sys.executable, "-B", "-m", "app", "--help"]
        else:
            args = [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "tests"]
        result = subprocess.run(
            args,
            cwd=workspace.root,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return Validation(
            command=command,
            environment="synthetic-test-fixture",
            exit_code=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            duration_ms=0,
        )


class ScriptedAdapter:
    def __init__(self, settings: Settings):
        self.commands = settings.security.commands
        self.repairs = 0
        self.invalid = 0

    async def health(self) -> None:
        return None

    async def generate(self, request: ModelRequest) -> ModelResponse:
        agent = request.instructions.split("\n# ", 1)[1].splitlines()[0].replace(" ", "_")
        frame = json.loads(request.prompt)
        task = frame.get("task", {})
        evidence = frame["evidence"]
        changes = []
        tools = []
        question = None
        payload: dict[str, Any] | None
        if agent == "prd":
            if self.invalid == 0:
                self.invalid += 1
                return ModelResponse(content="not JSON")
            if not frame["answers"]:
                question = "Is this a Python CLI?"
                payload = None
            else:
                payload = PRD
        elif agent == "ingestion":
            payload = {
                "requirements": [
                    {
                        "id": f"R{i}",
                        "statement": f"CLI behavior {i}",
                        "sources": [evidence["source"]["reference"]],
                        "acceptance": ["CLI works"],
                    }
                    for i in (1, 2)
                ],
                "issues": [
                    {
                        "id": f"I{i}",
                        "title": f"Behavior {i}",
                        "requirement_ids": [f"R{i}"],
                        "dependencies": ["I1"] if i == 2 else [],
                    }
                    for i in (1, 2)
                ],
            }
        elif agent == "architect":
            if "last_tool_results" not in frame:
                tools = [
                    {"name": "list_directory", "path": "."},
                    {"name": "load_artifact", "artifact": "requirements"},
                ]
                payload = None
            else:
                listing, missing = frame["last_tool_results"]
                assert listing == {"tool": "list_directory", "value": []}
                assert missing["value"]["missing"] == "requirements"
                assert "REQUIREMENTS.json" in missing["value"]["available"]
                payload = ARCH
        elif agent == "planner":
            payload = {
                "tasks": [
                    {
                        "task_id": f"T{i}",
                        "requirement_ids": [f"S1-R{i}"],
                        "objective": f"Implement {i}",
                        "dependencies": ["T1"] if i == 2 else [],
                        "allowed_paths": ["app/", "tests/"],
                        "acceptance_criteria": ["CLI works"],
                        "retry_limit": 1,
                        "validation_commands": [self.commands["pytest"].argv],
                    }
                    for i in (1, 2)
                ]
            }
        elif agent in {"tester", "coder", "debugger"}:
            payload = {"summary": "Designed scoped change"}
            first = task["task_id"].endswith("T1")
            if agent == "tester":
                changes = [
                    {
                        "path": f"tests/test_{'help' if first else 'version'}.py",
                        "content": FIRST_TEST if first else SECOND_TEST,
                        "before_sha256": None,
                    }
                ]
            elif not first and "last_tool_results" not in frame:
                tools = [{"name": "read_file", "path": "app/__main__.py"}]
                payload = None
            else:
                before = frame["last_tool_results"][0]["value"]["sha256"] if not first else None
                content = APP if first or agent == "coder" else VERSION
                changes = [{"path": "app/__main__.py", "content": content, "before_sha256": before}]
                if agent == "debugger":
                    self.repairs += 1
        elif agent == "reviewer":
            if "last_tool_results" not in frame:
                tools = [{"name": "git_diff"}]
                payload = None
            else:
                assert "after/app/__main__.py" in frame["last_tool_results"][0]["value"]["content"]
                payload = REVIEW
        elif agent == "user_simulator" and "last_tool_results" not in frame:
            tools = [{"name": "launch_application", "command": self.commands["cli_help"].argv}]
            payload = None
        else:
            assert agent in EVALUATORS
            payload = {
                "passed": True,
                "covered_requirements": task["requirement_ids"],
                "summary": "Synthetic evidence checked",
                "findings": [],
                "defects": [],
            }
        return ModelResponse(
            content=json.dumps(
                {
                    "summary": agent,
                    "payload": payload,
                    "changes": changes,
                    "tools": tools,
                    "question": question,
                }
            ),
            usage=Usage(input_tokens=100, output_tokens=100),
        )


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    settings = Settings(ROOT)
    for key in settings.models.agents:
        settings.models.agents[key] = "qwen-local"
    monkeypatch.setenv("LOCAL_MODEL_ID", "synthetic-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    Git(workspace).call("init")
    prd = tmp_path / "prd.md"
    prd.write_text("# CLI\n\nProvide help and version commands.", encoding="utf-8")
    store = Store(tmp_path / "state")
    adapter = ScriptedAdapter(settings)

    def workflow() -> Workflow:
        fresh = Store(tmp_path / "state")
        router = Router(settings, fresh, {"qwen-local": adapter})
        runner = DockerRunner() if os.getenv("FACTORY_TEST_DOCKER") == "1" else FixtureRunner()
        return Workflow(settings, fresh, runner=runner, router=router)

    def run(*, planning_only: bool = False) -> Project:
        return asyncio.run(workflow().run("benchmark", planning_only=planning_only))

    def approve(state: Project) -> Project:
        return workflow().approve(
            "benchmark",
            Approval(
                gate=state.gate,
                fingerprint=state.pending_fingerprint,
                approved=True,
                actor="fixture-operator",
            ),
        )

    return workspace, prd, store, adapter, workflow, run, approve


def test_multitask_benchmark_recovers_and_requires_human_approval(fixture):
    workspace, prd, store, adapter, workflow, run, approve = fixture
    workflow().register("benchmark", workspace, prd=prd)
    first = run(planning_only=True)
    assert first.status == "waiting" and first.question == "Is this a Python CLI?", first
    workflow().answer("benchmark", "Yes")
    prd_gate = run(planning_only=True)
    assert prd_gate.gate == "prd", prd_gate
    with pytest.raises(FactoryError, match="active gate"):
        workflow().approve(
            "benchmark",
            Approval(gate="prd", fingerprint="wrong", approved=True, actor="fixture-operator"),
        )
    approve(prd_gate)
    plan_gate = run(planning_only=True)
    assert plan_gate.gate == "plan", plan_gate
    assert not (workspace / "tests").exists()
    approve(plan_gate)
    first_commit = run()
    assert first_commit.gate == "checkpoint", (first_commit.stage, first_commit.stop_reason)
    assert Git(workspace).identity()[1] is None
    approve(first_commit)
    second_commit = run()
    assert second_commit.gate == "checkpoint", (second_commit.stage, second_commit.stop_reason)
    assert Git(workspace).identity()[1] is not None
    approve(second_commit)
    final = run()
    assert final.status == "complete", final
    assert adapter.repairs == 1
    assert Git(workspace).call("rev-list", "--count", "HEAD").strip() == b"2"
    assert (
        len([record for record in store.records("benchmark") if record.kind == "evaluated"]) == 14
    )
    assert any(record.kind == "invalid_agent_output" for record in store.records("benchmark"))
    assert store.artifact("benchmark", "B1-T2-red.json")[0]["exit_code"] == 1
    assert store.artifact("benchmark", "B1-T2-validation.json")[0]["exit_code"] == 0
    if os.getenv("FACTORY_TEST_DOCKER") == "1":
        assert store.artifact("benchmark", "B1-T2-validation.json")[0]["environment"].startswith(
            "docker:sha256:"
        )


def test_cannot_register_bootstrap_as_candidate(tmp_path):
    settings = Settings(ROOT)
    workflow = Workflow(settings, Store(tmp_path / "state"))
    with pytest.raises(FactoryError, match="separate"):
        workflow.register("blocked", ROOT, candidate=True)


def test_github_push_waits_for_final_checkpoint_and_retries(fixture, monkeypatch):
    workspace, prd, _, _, workflow, run, approve = fixture
    workflow().register("benchmark", workspace, prd=prd)
    workflow().enable_github_push("benchmark", "operator/factory")
    attempts = []

    def publish(self, project, repository):
        assert project.status == "complete"
        attempts.append((project.head, repository))
        if len(attempts) == 1:
            raise FactoryError("Publication blocked by fixture")
        return {"repository": repository, "status": "pushed", "commit": project.head}

    monkeypatch.setattr(GitHubPushAgent, "publish", publish)
    assert run(planning_only=True).question
    workflow().answer("benchmark", "Yes")
    approve(run(planning_only=True))
    approve(run(planning_only=True))
    approve(run())
    last = run()
    assert last.gate == "checkpoint" and not attempts
    approve(last)
    final = run()
    assert final.status == "complete"
    assert workflow().github_push_status("benchmark")["status"] == "blocked"
    assert run(planning_only=True).head == final.head and len(attempts) == 1
    for _ in range(2):
        assert run().head == final.head
        assert workflow().github_push_status("benchmark")["status"] == "pushed"
    assert attempts == [(final.head, "operator/factory")] * 2
