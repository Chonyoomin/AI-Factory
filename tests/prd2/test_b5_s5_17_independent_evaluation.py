import asyncio
import json
from pathlib import Path

import pytest

from factory.agents import ToolSession
from factory.config import FactoryError, Settings
from factory.orchestration import EVALUATORS, Workflow
from factory.persistence import Project, Store
from factory.schemas import AgentResult, AgentTask, ToolCall, Validation
from factory.security import Workspace


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    settings = Settings(Path(__file__).resolve().parents[2])
    root = (tmp_path / "candidate").resolve()
    root.mkdir()
    ws = Workspace(root, settings.security)
    store = Store(tmp_path / "state")
    project = Project(id="receipt-fixture", workspace=str(root), branch="refs/heads/fixture", head="a" * 40,
                      candidate=True, stage="evaluation", budget_microusd=0)
    command = settings.security.commands["pytest"].argv
    task = AgentTask(task_id="T-EVAL", requirement_ids=["R-TRACE"], objective="Check independent evaluation",
                     allowed_paths=["src/sample.py", "tests/sample_test.py"], dependencies=[],
                     acceptance_criteria=["Keep evaluator receipts attributed"], validation_commands=[command])
    passed = Validation(command=command, environment="docker:fixture", exit_code=0, duration_ms=1,
                        stdout="1 passed", stderr="")
    store.register(project, {})
    workflow = Workflow(settings, store)
    review = {"approved": True, "summary": "Independent review", "findings": []}
    store.checkpoint(project, "fixture_mandatory_checks", artifacts={
        **workflow._revision_verdict(project, task, "validation", [passed.model_dump()]),
        **workflow._revision_verdict(project, task, "review", review),
    })
    calls = []

    async def mock_provider(project, workspace, role, objective, evidence, task):
        calls.append(role)
        return AgentResult(summary=role, payload={"passed": True, "covered_requirements": ["R-TRACE"],
                                                 "findings": [], "defects": [], "summary": f"Verdict from {role}"})

    async def existing_support(*args):
        return True

    monkeypatch.setattr(workflow, "_invoke", mock_provider)
    monkeypatch.setattr(workflow, "_candidate_support", existing_support)
    return workflow, project, task, ws, calls, passed


def finish_evaluation(workflow, project, task, ws):
    for _ in EVALUATORS:
        asyncio.run(workflow._evaluate(project, task, ws))


def get_receipt(workflow, project, task, role):
    getter = getattr(workflow, "evaluator_receipt", None)
    assert callable(getter), "attributed evaluator receipt entry point is missing"
    receipt = getter(project, task, role)
    return receipt if isinstance(receipt, dict) else receipt.model_dump()


def test_all_seven_evaluator_receipts_are_attributed_and_durable(evaluation):
    workflow, project, task, ws, calls, _ = evaluation
    finish_evaluation(workflow, project, task, ws)
    assert tuple(calls) == EVALUATORS
    assert project.gate == "checkpoint" and project.status == "waiting"
    assert "approval-checkpoint.json" not in workflow.store.artifact_names(project.id)
    reopened = Workflow(workflow.settings, Store(workflow.store.home))
    for role in EVALUATORS:
        receipt = get_receipt(reopened, project, task, role)
        assert receipt["role"] == role and receipt["task_id"] == task.task_id
        assert receipt["revision"] == workflow._revision(project)
        assert receipt["verdict"]["summary"] == f"Verdict from {role}"
        assert receipt["evidence"], "expected durable links to deterministic and review evidence"


def test_work_producer_cannot_replace_or_substitute_an_evaluator_receipt(evaluation):
    workflow, project, task, ws, _, _ = evaluation
    finish_evaluation(workflow, project, task, ws)
    role = EVALUATORS[0]
    receipt = get_receipt(workflow, project, task, role)
    tools = ToolSession(workflow.settings, workflow.store, project, ws, workflow.runner,
                        "documentation", task, None, allow_commands=False)
    key = f"{task.task_id}-{role}.json"
    result = tools.run(ToolCall(name="store_artifact", artifact=key, content=json.dumps({"passed": False})))
    assert result["artifact"] != key
    assert get_receipt(workflow, project, task, role) == receipt
    with pytest.raises(FactoryError):
        get_receipt(workflow, project, task, "documentation")


def test_passing_evaluators_cannot_waive_failed_mandatory_checks(evaluation):
    workflow, project, task, ws, calls, passed = evaluation
    finish_evaluation(workflow, project, task, ws)
    assert get_receipt(workflow, project, task, EVALUATORS[-1])["verdict"]["passed"]
    calls.clear()
    failure = passed.model_copy(update={"exit_code": 1, "stdout": "1 failed"})
    workflow.store.checkpoint(project, "fixture_mandatory_failure", artifacts=workflow._revision_verdict(
        project, task, "validation", [failure.model_dump()]
    ))
    with pytest.raises(FactoryError, match="mandatory checks"):
        workflow._checkpoint_value(project, task)
    assert calls == []


def test_receipt_cannot_be_replayed_on_a_different_revision(evaluation):
    workflow, project, task, ws, _, _ = evaluation
    finish_evaluation(workflow, project, task, ws)
    role = EVALUATORS[-1]
    assert get_receipt(workflow, project, task, role)["revision"] == workflow._revision(project)
    changed = project.model_copy(update={"head": "b" * 40})
    with pytest.raises(FactoryError):
        get_receipt(workflow, changed, task, role)
