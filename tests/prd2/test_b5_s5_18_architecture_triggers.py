import asyncio
import json
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.models import Router
from factory.orchestration import Workflow
from factory.persistence import Project, Store
from factory.schemas import AgentTask, ModelResponse, Usage
from factory.security import Git, Workspace


class Adapter:
    def __init__(self):
        self.calls = []

    async def generate(self, request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        frame = json.loads(request.prompt)
        self.calls.append((role, frame, request.instructions))
        payload = ({"markdown": "Architecture observations", "review": "Observed interfaces", "decisions": []}
                   if role == "architect" else {"approved": True, "summary": "Reviewed structure", "findings": []})
        return ModelResponse(content=json.dumps({"summary": "Assessment", "payload": payload}),
                             usage=Usage(input_tokens=10, output_tokens=10))


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_ID", "architecture-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    settings = Settings(Path(__file__).resolve().parents[2])
    for role in ("architect", "reviewer"):
        settings.models.agents[role] = "qwen-local"
    root = (tmp_path / "work").resolve()
    root.mkdir()
    git = Git(root)
    git.call("init", "-b", "candidate")
    git.call("commit", "--allow-empty", "-m", "Fixture parent")
    branch, head = git.identity()
    ws = Workspace(root, settings.security)
    project = Project(id="architecture-fixture", workspace=str(root), branch=branch, head=head, stage="review",
                      candidate=True, budget_microusd=0)
    task = AgentTask(task_id="T-ARCH", requirement_ids=["S5-8"], objective="Inspect architecture",
                     allowed_paths=["src/", "tests/"], dependencies=[], acceptance_criteria=["Review boundaries"],
                     validation_commands=[settings.security.commands["pytest"].argv])
    store = Store(tmp_path / "state")
    store.register(project, {"architecture.json": {"decisions": ["Keep independent modules"]}})
    adapter = Adapter()
    workflow = Workflow(settings, store, router=Router(settings, store, {"qwen-local": adapter}))
    return workflow, project, ws, task, adapter


@pytest.mark.parametrize("trigger", ["milestone", "major_change", "drift", "repeated_failure", "maintenance"])
def test_each_trigger_dispatches_both_architecture_roles(case, trigger):
    assert hasattr(Workflow, "assess_architecture"), "Workflow-owned architecture triggers are missing"
    verify_trigger(case, trigger)


def verify_trigger(case, trigger):
    workflow, project, ws, task, adapter = case
    if trigger == "milestone":
        project.task_index = 5
        workflow.store.checkpoint(project, "fixture_milestone", artifacts={
            f"{task.task_id}-checkpoint.json": {"commit": project.head},
        })
    if trigger in {"major_change", "drift"}:
        files = {"src/alpha/main.py": "", "src/beta/main.py": "", "src/beta/service.py": ""}
        if trigger == "drift":
            files = {"src/alpha.py": "import beta\n", "src/beta.py": "import alpha\n"}
        for name, value in files.items():
            path = ws.path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value, encoding="utf-8")
        project.inventory = ws.snapshot()
    if trigger == "repeated_failure":
        for _ in range(2):
            workflow.store.log(project.id, "validation", task=task.task_id, phase="validation",
                               result={"command": task.validation_commands[0], "exit_code": 1})
    if trigger == "maintenance":
        record = asyncio.run(workflow.architecture_maintenance(project.id, task, actor="fixture operator",
                                                               reason="Review component ownership"))
    else:
        record = asyncio.run(workflow.assess_architecture(project, ws, task, milestone=trigger == "milestone"))
    assert trigger in record["triggers"] and record["evidence"][trigger]
    assert [role for role, _, _ in adapter.calls] == ["architect", "reviewer"]
    for _, frame, instructions in adapter.calls:
        assert "improve-codebase-architecture" in instructions
        assert {"create_file", "apply_patch", "execute_command"}.isdisjoint(frame["tools"])
        for dimension in ("module depth", "interfaces", "coupling", "cohesion", "dependency direction",
                          "duplication", "cycles", "testability", "abstraction quality", "drift"):
            assert dimension in frame["objective"]
    receipts = [entry for entry in workflow.store.records(project.id) if entry.kind == "skill"
                and entry.data.get("skill") == "improve-codebase-architecture"]
    assert {entry.data["agent"] for entry in receipts} == {"architect", "reviewer"}
    assert record["outcomes"].keys() == {"architect", "reviewer"}
    assert ws.snapshot() == project.inventory and Git(ws.root).identity() == (project.branch, project.head)
    assert not any(key.startswith("approval-") for key in workflow.store.artifact_names(project.id))


def test_maintenance_requires_operator_identity_and_reason(case):
    assert hasattr(Workflow, "architecture_maintenance"), "Workflow maintenance authorization is missing"
    workflow, project, _, task, adapter = case
    with pytest.raises(FactoryError):
        asyncio.run(workflow.architecture_maintenance(project.id, task, actor=" ", reason="Review"))
    assert adapter.calls == []
