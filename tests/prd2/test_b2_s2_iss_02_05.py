import asyncio
import runpy
from pathlib import Path

from factory.orchestration import EVALUATORS
from factory.persistence import fingerprint
from factory.schemas import Approval, Evaluation, Review, Validation
from factory.security import Workspace

SLICES = runpy.run_path(str(Path(__file__).with_name("test_b2_s2_iss_02_02.py")))
PROJECT = SLICES["PROJECT"]
TASK = "B1-T-HELP"
TRACE = "EXECUTION_TRACE.json"


def traced_plan(tmp_path, monkeypatch):
    reopening, store, _, _ = SLICES["make_slice_fixture"](tmp_path, monkeypatch)
    waiting = SLICES["INTAKE"]["run"](reopening)
    assert waiting.gate == "plan"
    workflow = reopening()
    project = workflow.approve(PROJECT, Approval(
        gate="plan", fingerprint=waiting.pending_fingerprint, approved=True, actor="fixture",
    ))
    tasks = workflow._task_plan(project)
    return workflow, store, project, tasks


def test_execution_trace_marks_untested_tasks_pending_with_constraints(tmp_path, monkeypatch):
    _, store, _, _ = traced_plan(tmp_path, monkeypatch)
    assert TRACE in store.artifact_names(PROJECT)
    trace = store.artifact(PROJECT, TRACE)
    task = trace["tasks"][TASK]
    assert task["status"] == "pending" and task["validation"]["status"] == "pending"
    assert task["review"]["status"] == "pending" and task["commit"] is None
    assert task["constraints"] == store.artifact(PROJECT, "ISSUE_TASK_TRACE.json")["tasks"][TASK]["constraints"]
    assert trace["defects"] == []


def make_receipts(workflow, store, project, task, *, passed=True):
    ws = Workspace(Path(project.workspace), workflow.settings.security)
    ws.edit("app/help.py", "HELP = 'help'\n", None, task.allowed_paths, "coder")
    project.inventory = ws.snapshot()
    project.stage = "checkpoint" if passed else "evaluation"
    validation = [Validation(command=task.validation_commands[0], environment="fixture",
                             exit_code=0, stdout="Tests passed", stderr="", duration_ms=1).model_dump()]
    review = Review(approved=True, findings=[], summary="Read-only review finished")
    verdict = Evaluation(passed=passed, covered_requirements=task.requirement_ids,
                         findings=[], defects=[], summary="Independent evaluation finished")
    outputs = workflow._revision_verdict(project, task, "validation", validation)
    outputs.update(workflow._revision_verdict(project, task, "review", review.model_dump()))
    for role in EVALUATORS:
        outputs.update(workflow._revision_verdict(project, task, role, verdict.model_dump()))
    store.checkpoint(project, "fixture_recorded_evidence", artifacts=outputs)
    return ws


def test_checkpoint_traces_recorded_evidence_and_reports_a_dangling_link(tmp_path, monkeypatch):
    workflow, store, project, tasks = traced_plan(tmp_path, monkeypatch)
    task = tasks[0]
    assert task.task_id == TASK
    ws = make_receipts(workflow, store, project, task)
    revision = workflow._revision(project)
    checkpoint = workflow._checkpoint_value(project, task)
    store.checkpoint(project, "fixture_checkpoint_approval", artifacts={
        "approval-checkpoint.json": Approval(gate="checkpoint", fingerprint=fingerprint(checkpoint),
                                             approved=True, actor="fixture").model_dump(),
    })
    asyncio.run(workflow._step(project, ws))
    trace = store.artifact(PROJECT, TRACE)
    item = trace["tasks"][TASK]
    assert item["status"] == "recorded" and item["revision"] == revision
    assert item["commit"] == project.head
    assert item["source_changes"]["app/help.py"] == project.inventory["app/help.py"]
    for evidence in (item["validation"], item["review"], item["evaluations"]["final_evaluator"]):
        assert evidence["status"] == "recorded" and evidence["revision"] == revision
        assert evidence["artifact"] in store.artifact_names(PROJECT)
    assert trace["plan_trace"]["requirements"]["S1-REQ-HELP"]["issues"] == ["S1-I-HELP"]
    assert trace["tasks"]["B1-T-VERSION"]["status"] == "pending"
    assert trace["defects"] == []
    review_ref = item["review"]["artifact"]
    with store.connect() as connection:
        connection.execute("DELETE FROM artifact WHERE project = ? AND name = ?", (PROJECT, review_ref))
    trace = store.artifact(PROJECT, TRACE)
    assert trace["tasks"][TASK]["review"]["status"] == "missing"
    assert any(defect["task_id"] == TASK and defect["artifact"] == review_ref for defect in trace["defects"])


def test_independent_failure_remains_separate_from_passing_validation(tmp_path, monkeypatch):
    workflow, store, project, tasks = traced_plan(tmp_path, monkeypatch)
    make_receipts(workflow, store, project, tasks[0], passed=False)
    task = store.artifact(PROJECT, TRACE)["tasks"][TASK]
    assert task["validation"]["passed"] is True
    assert task["evaluations"]["final_evaluator"]["passed"] is False
    assert task["commit"] is None


def test_completed_task_missing_checkpoint_evidence_is_not_active(tmp_path, monkeypatch):
    workflow, store, project, tasks = traced_plan(tmp_path, monkeypatch)
    ws = make_receipts(workflow, store, project, tasks[0])
    approval = Approval(
        gate="checkpoint", fingerprint=fingerprint(workflow._checkpoint_value(project, tasks[0])),
        approved=True, actor="fixture",
    )
    store.checkpoint(project, "fixture_checkpoint_approval", artifacts={
        "approval-checkpoint.json": approval.model_dump(),
    })
    asyncio.run(workflow._step(project, ws))
    assert store.get(PROJECT).task_index == 1
    with store.connect() as connection:
        for name in (f"{TASK}-checkpoint.json", f"_{TASK}-execution-checkpoint.json"):
            connection.execute("DELETE FROM artifact WHERE project = ? AND name = ?", (PROJECT, name))
    trace = store.artifact(PROJECT, TRACE)
    assert trace["tasks"][TASK]["status"] == "missing"
    assert any(
        issue["task_id"] == TASK and issue["artifact"] == f"{TASK}-checkpoint.json"
        for issue in trace["defects"]
    )
    assert trace["tasks"]["B1-T-VERSION"]["status"] == "pending"
