from pathlib import Path

import pytest

from factory.config import Settings
from factory.orchestration import Workflow
from factory.persistence import Project, Store
from factory.schemas import AgentTask, Validation


@pytest.fixture
def run(tmp_path):
    settings = Settings(Path(__file__).resolve().parents[2])
    store = Store(tmp_path / "state")
    project = Project(id="audit-fixture", workspace=str(tmp_path / "work"), branch="refs/heads/fixture",
                      head="a" * 40, stage="evaluation", candidate=True, budget_microusd=0)
    command = settings.security.commands["pytest"].argv
    task = AgentTask(task_id="T-AUDIT", requirement_ids=["S5-13"], objective="Audit recorded execution",
                     allowed_paths=["src/example.py", "tests/test_example.py"], dependencies=[],
                     acceptance_criteria=["Verify recorded evidence"], validation_commands=[command], retry_limit=1)
    flow = Workflow(settings, store)
    green = Validation(command=command, environment="docker:fixture", exit_code=0, stdout="1 passed",
                       stderr="", duration_ms=1).model_dump()
    red = {**green, "exit_code": 1, "stdout": "FAILED tests/test_example.py::test_behavior"}
    approval = {"actor": "fixture operator", "approved": True, "fingerprint": "a" * 64}
    artifacts = {f"approval-{gate}.json": {**approval, "gate": gate} for gate in ("prd", "plan")}
    artifacts.update(flow._revision_verdict(project, task, "validation", [green]))
    artifacts.update(flow._revision_verdict(project, task, "review", {"approved": True, "summary": "Reviewed", "findings": []}))
    artifacts[f"{task.task_id}-red.json"] = [red]
    store.register(project, artifacts)
    for gate in ("prd", "plan"):
        store.log(project.id, "approval", gate=gate, **approval)
    store.log(project.id, "stage", stage="testing", task_index=project.task_index)
    store.log(project.id, "file_edit", task=task.task_id, agent="tester", path="tests/test_example.py")
    store.log(project.id, "validation", task=task.task_id, phase="red", result=red)
    skill = settings.skills.skills["caveman"]
    store.log(project.id, "caveman_invocation", agent="coder", task=task.task_id, pin=skill.revision, applied=True)
    store.log(project.id, "file_edit", task=task.task_id, agent="coder", path="src/example.py")
    store.log(project.id, "validation", task=task.task_id, phase="validation", result=green)
    return flow, project, task, green


def test_compliant_audit_cites_records_without_writing_state(run):
    assert hasattr(Workflow, "execution_audit"), "read-only execution audit is missing"
    flow, project, task, _ = run
    before = (flow.store.records(project.id), flow.store.artifact_names(project.id), flow.store.get(project.id))
    result = flow.execution_audit(project, task)
    assert result["passed"] and not result["findings"] and result["evidence"]
    assert before == (flow.store.records(project.id), flow.store.artifact_names(project.id), flow.store.get(project.id))


@pytest.mark.parametrize("category", ["workflow", "permissions", "skill", "validation", "retry", "approvals", "budget", "evidence"])
def test_audit_reports_each_recorded_violation(run, category, monkeypatch):
    assert hasattr(Workflow, "execution_audit"), "read-only execution audit is missing"
    check_violation(run, category, monkeypatch)


def check_violation(run, category, monkeypatch):
    flow, project, task, green = run
    store = flow.store
    events = {
        "workflow": ("file_edit", {"agent": "tester", "path": "tests/test_example.py"}),
        "permissions": ("tool", {"agent": "coder", "tool": "store_artifact"}),
        "skill": ("caveman_invocation", {"agent": "coder", "pin": "wrong", "applied": True}),
        "approvals": ("approval", {"gate": "plan", "approved": False, "actor": "operator", "fingerprint": "stale"}),
    }
    if category in events:
        kind, data = events[category]
        store.log(project.id, kind, task=task.task_id, **data)
    elif category == "validation":
        failure = {**green, "exit_code": 1}
        store.checkpoint(project, "fixture_validation", artifacts=flow._revision_verdict(project, task, "validation", [failure]))
    elif category == "retry":
        project.repairs = 2
    elif category == "budget":
        monkeypatch.setattr(store, "spent", lambda project_id: 1)
    else:
        store.checkpoint(project, "fixture_stale", artifacts={f"_{task.task_id}-validation-revision.json": "stale"})
    report = flow.execution_audit(project, task)
    assert not report["passed"]
    findings = [finding for finding in report["findings"] if finding["category"] == category]
    assert findings and all(item["evidence"] for item in findings)


def test_supplemental_audit_cannot_promote_or_fill_missing_evidence(run):
    assert hasattr(Workflow, "execution_audit"), "read-only execution audit is missing"
    check_audit_cannot_promote_or_fill_missing_evidence(run)


def check_audit_cannot_promote_or_fill_missing_evidence(run):
    flow, project, task, _ = run
    store = flow.store
    key = f"{task.task_id}-validation.json"
    with store.connect() as conn:
        conn.execute("DELETE FROM artifact WHERE project = ? AND name = ?", (project.id, key))
    before = (store.records(project.id), store.artifact_names(project.id), store.get(project.id))
    audit = flow.execution_audit(project, task)
    assert not audit["passed"]
    assert any(item["category"] == "evidence" and f"missing:{key}" in item["evidence"] for item in audit["findings"])
    assert before == (store.records(project.id), store.artifact_names(project.id), store.get(project.id))
    assert project.stage == "evaluation" and project.gate is None and project.head == "a" * 40
    assert "approval-checkpoint.json" not in store.artifact_names(project.id)


def test_supplemental_audit_is_delivered_through_dispatch(run, monkeypatch):
    assert hasattr(Workflow, "execution_audit"), "read-only execution audit is missing"
    check_audit_is_delivered_through_dispatch(run, monkeypatch)


def check_audit_is_delivered_through_dispatch(run, monkeypatch):
    import asyncio
    import json

    from factory.security import Workspace

    flow, project, task, _ = run
    observed = {}

    async def support(*args):
        return True

    async def invoke(project, workspace, role, objective, evidence, task):
        prefix = " Recorded execution audit: "
        observed["role"] = role
        observed["audit"] = json.loads(objective.split(prefix, 1)[1])

    monkeypatch.setattr(flow, "_candidate_support", support)
    monkeypatch.setattr(flow, "_invoke", invoke)
    root = Path(project.workspace).resolve()
    root.mkdir()
    asyncio.run(flow._evaluate(project, task, Workspace(root, flow.settings.security)))
    assert observed == {"role": "execution_evaluator", "audit": flow.execution_audit(project, task)}
    assert observed["audit"]["passed"]
    assert not project.gate and "approval-checkpoint.json" not in flow.store.artifact_names(project.id)
