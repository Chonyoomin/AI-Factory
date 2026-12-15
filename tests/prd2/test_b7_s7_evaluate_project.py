import asyncio
import subprocess
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.orchestration import Workflow
from factory.persistence import Store, fingerprint
from factory.schemas import AgentResult, Plan, Validation


class Runner:
    image = "sha256:" + "a" * 64

    def __init__(self):
        self.calls = []

    def check(self, workspace):
        return self.image

    def run(self, workspace, command, tool):
        self.calls.append((tuple(command), tool))
        return Validation(command=command, environment=f"docker:{self.image}", exit_code=0,
                          stdout="fixture passed", stderr="", duration_ms=1)


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    settings = Settings(Path(__file__).resolve().parents[2])
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    (repo / "README.md").write_text("evaluation fixture", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Fixture", "-c",
                    "user.email=fixture@localhost", "commit", "-qm", "initial"], check=True)
    store = Store(tmp_path / "state")
    runner = Runner()
    flow = Workflow(settings, store, runner=runner)
    project = flow.register("evaluation", repo)
    plan = Plan.model_validate({"tasks": [{
        "task_id": "feature", "requirement_ids": ["REQ"], "objective": "Evaluate the fixture",
        "dependencies": [], "allowed_paths": ["src/feature.py", "tests/test_feature.py"],
        "acceptance_criteria": ["Record the outcome"], "validation_commands": [settings.security.commands["pytest"].argv],
    }]})
    store.checkpoint(project, "fixture_plan", artifacts={"source": [], "architecture.json": {},
                                                        "TASKS.json": plan.model_dump()["tasks"]})
    store.checkpoint(project, "fixture_approval", artifacts={"approval-plan.json": {
        "gate": "plan", "approved": True, "actor": "Fixture operator",
        "fingerprint": fingerprint(flow._plan_fingerprint(project, plan)),
    }})
    calls, unavailable = [], set()

    async def invoke(project, ws, role, objective, evidence, task=None, **kwargs):
        calls.append(role)
        if role in unavailable:
            raise FactoryError("fixture budget limit")
        if role == "architect":
            payload = {"markdown": "Fixture architecture", "decisions": [], "review": "Evidence recorded"}
        elif role == "reviewer":
            payload = {"approved": True, "summary": "Review passed", "findings": []}
        else:
            payload = {"passed": True, "summary": "Check passed", "covered_requirements": ["REQ"],
                       "findings": [], "defects": []}
        return AgentResult(summary="Fixture verdict", payload=payload)

    monkeypatch.setattr(flow, "_invoke", invoke)
    return flow, runner, calls, unavailable


def run(evaluation, event, **kwargs):
    flow, _, _, _ = evaluation
    assert callable(getattr(flow, "evaluate_project_event", None)), "Project evaluation scheduling is missing"
    return asyncio.run(flow.evaluate_project_event("evaluation", event, "feature", **kwargs))


def test_event_defaults_are_executed_and_persisted(evaluation):
    flow, runner, calls, _ = evaluation
    matrix = [
        ("implementation_attempt", {}, []),
        ("implementation_attempt", {"attempt": 2}, []),
        ("task_completed", {}, ["reviewer", "execution_evaluator"]),
        ("phase_completed", {}, ["execution_evaluator"]),
        ("feature_completed", {}, ["functional_evaluator", "bug_detector"]),
        ("feature_completed", {"user_facing": True}, ["functional_evaluator", "user_simulator", "bug_detector"]),
        ("milestone_completed", {}, ["user_simulator", "bug_detector", "architect"]),
        ("change_accepted", {}, ["regression_evaluator"]),
        ("integration_completed", {}, ["regression_evaluator"]),
        ("sensitive_change", {}, ["security_evaluator"]),
        ("architecture_drift", {}, ["architect"]),
        ("project_completed", {}, ["final_evaluator"]),
    ]
    for event, options, roles in matrix:
        before = len(calls)
        report = run(evaluation, event, **options)
        assert report["passed"] and calls[before:] == roles
    assert len(runner.calls) == 2 and all(tool == "run_tests" for _, tool in runner.calls)
    history = Store(flow.store.home).project_evaluation_history("evaluation")
    assert [item["event"] for item in history] == [item[0] for item in matrix]
    assert [item["attempt"] for item in history[:2]] == [1, 2]
    assert all(item["revision"] == history[0]["revision"] for item in history)


def test_risk_expands_checks_without_scheduling_all_roles(evaluation):
    _, _, calls, _ = evaluation
    run(evaluation, "change_accepted")
    minor = set(calls)
    calls.clear()
    run(evaluation, "change_accepted", risk="high")
    assert minor == {"regression_evaluator"}
    assert set(calls) == {"regression_evaluator", "security_evaluator"}
    calls.clear()
    run(evaluation, "change_accepted", risk="high", cost_pressure=True)
    assert calls == ["regression_evaluator"]


def test_release_holds_mandatory_checks_under_cost_pressure(evaluation):
    flow, _, calls, unavailable = evaluation
    unavailable.add("security_evaluator")
    report = run(evaluation, "release", cost_pressure=True)
    assert calls == ["security_evaluator", "final_evaluator"]
    assert not report["passed"]
    assert report["deterministic_validation"][0]["exit_code"] == 0
    verdicts = {item["role"]: item["status"] for item in report["independent_verdicts"]}
    assert verdicts == {"security_evaluator": "unavailable", "final_evaluator": "passed"}
    with pytest.raises(FactoryError, match="release evaluation"):
        flow.require_project_evaluation_release("evaluation")
    unavailable.clear()
    report = run(evaluation, "release", cost_pressure=True)
    assert report["passed"]
    flow.require_project_evaluation_release("evaluation")
    with pytest.raises(FactoryError):
        flow.handoff_release("evaluation", None)
    assert "RELEASE_HANDOFF.json" not in flow.store.artifact_names("evaluation")
