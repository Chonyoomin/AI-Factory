import asyncio
import os
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.execution import DockerRunner
from factory.models import Router, local_endpoint
from factory.persistence import Project, Store
from factory.schemas import Plan
from factory.security import Workspace, digest

ROOT = Path(__file__).resolve().parents[2]


def test_path_policy_rejects_traversal_links_and_protected_names(tmp_path):
    workspace = Workspace(tmp_path.resolve(), Settings(ROOT).security)
    for path in (
        "../file",
        "a/../file",
        "/file",
        "C:/file",
        "a\\b",
        "CON.txt",
        ".git/config",
        "file.py:stream",
        "a/.env.local",
        "secrets/data",
        "foo.key",
    ):
        with pytest.raises(FactoryError):
            workspace.path(path)
    external = tmp_path.parent / "external-secret"
    external.write_text("protected")
    os.link(external, tmp_path / "linked")
    with pytest.raises(FactoryError, match="Links"):
        workspace.read("linked")


def test_task_and_tool_permissions(tmp_path):
    workspace = Workspace(tmp_path.resolve(), Settings(ROOT).security)
    workspace.edit("tests/test_example.py", "first", None, ["tests/"], "tester")
    original = digest(b"first")
    with pytest.raises(FactoryError, match="category"):
        workspace.edit("tests/test_example.py", "second", original, ["tests/"], "coder")
    with pytest.raises(FactoryError, match="approved task"):
        workspace.edit("src/a.py", "text", None, ["app/"], "coder")
    with pytest.raises(FactoryError, match="since"):
        workspace.edit("tests/test_example.py", "second", "a" * 64, ["tests/"], "tester")
    with pytest.raises(FactoryError, match="allowlist"):
        DockerRunner().run(workspace, ["python", "-c", "print('outside')"], "execute_command")
    workspace.edit("tests/test_example.py", "second", original, ["tests/"], "tester")
    assert workspace.read("tests/test_example.py") == b"second"


def test_cycles_rejected():
    common = {
        "requirement_ids": ["R1"],
        "objective": "Synthetic case",
        "allowed_paths": ["app/"],
        "acceptance_criteria": ["works"],
        "validation_commands": [["pytest"]],
    }
    with pytest.raises(ValueError, match="Dependency cycle"):
        Plan.model_validate(
            {
                "tasks": [
                    common | {"task_id": "A", "dependencies": ["B"]},
                    common | {"task_id": "B", "dependencies": ["A"]},
                ]
            }
        )


def test_budget_and_egress_opt_in_precede_provider_call(tmp_path, monkeypatch):
    settings = Settings(ROOT)
    monkeypatch.setenv("CLAUDE_MODEL_ID", "fixture")
    monkeypatch.setenv("CLAUDE_CONTEXT_TOKENS", "32768")
    spec = settings.models.models["claude"]
    spec.input_microusd_per_token = 10
    spec.output_microusd_per_token = 10
    store = Store(tmp_path / "state")
    project = Project(
        id="p",
        workspace="w",
        branch="b",
        stage="prd",
        head=None,
        budget_microusd=4,
        external_models=False,
    )
    router = Router(settings, store)
    for external, expected in [(False, "opt-in"), (True, "budget")]:
        project.external_models = external
        with pytest.raises(FactoryError, match=expected):
            asyncio.run(
                router.infer(project, "prd", "Task", {"private": "input"}, {"type": "object"})
            )
    assert store.spent("p") == 0
    with pytest.raises(FactoryError, match="loopback"):
        local_endpoint("https://example.com/v1")
