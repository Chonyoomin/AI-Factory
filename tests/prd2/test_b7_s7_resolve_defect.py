import subprocess
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.orchestration import Workflow
from factory.persistence import Store, fingerprint
from factory.schemas import ObservedDefect, Plan, Validation


@pytest.fixture
def lifecycle(tmp_path):
    settings = Settings(Path(__file__).resolve().parents[2])
    repo = tmp_path / "checkout"
    repo.mkdir()
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / "README.md").write_text("Greeting fixture", encoding="utf-8")
    subprocess.run([*git, "add", "README.md"], check=True)
    subprocess.run([*git, "-c", "user.name=Fixture", "-c", "user.email=fixture@localhost",
                    "commit", "-qm", "initial"], check=True)
    store = Store(tmp_path / "state")
    flow = Workflow(settings, store)
    project = flow.register("fixture", repo)
    plan = Plan.model_validate({"tasks": [
        {"task_id": name, "requirement_ids": ["REQ"], "objective": "Render greeting",
         "dependencies": [], "allowed_paths": ["src/greeting.py", "tests/test_greeting.py"],
         "acceptance_criteria": ["Greeting is present"], "validation_commands": [settings.security.commands["pytest"].argv]}
        for name in ("feature", "correction")
    ]})
    store.checkpoint(project, "fixture_plan", artifacts={"source": [], "architecture.json": {},
                                                        "TASKS.json": plan.model_dump()["tasks"]})
    store.checkpoint(project, "fixture_approval", artifacts={"approval-plan.json": {
        "gate": "plan", "approved": True, "actor": "Fixture operator",
        "fingerprint": fingerprint(flow._plan_fingerprint(project, plan)),
    }})
    return flow, project


def detect(lifecycle):
    flow, project = lifecycle
    assert callable(getattr(flow, "record_defect_detection", None)), "Defect lifecycle is missing"
    defect = ObservedDefect(
        bug_id="GREETING", requirement_ids=["REQ"], severity="medium", source_agent="bug_detector",
        reproducible=True, steps_to_reproduce=["Open the greeting fixture"],
        expected_behavior="Display Hello", actual_behavior="Empty greeting", evidence=["fixture output"],
        blocking=False, status="open",
    )
    flow.record_defect_detection(project.id, "feature", defect)


def step(lifecycle, phase, role, **evidence):
    flow, project = lifecycle
    artifact = f"fixture-{phase}.json"
    flow.store.checkpoint(project, "fixture_evidence", artifacts={artifact: {
        "revision": flow._revision(project), "defect_id": "GREETING", **evidence,
    }})
    return flow.advance_defect(project.id, "GREETING", phase, role=role, artifact=artifact)


def correction(lifecycle):
    flow, _ = lifecycle
    command = flow.settings.security.commands["pytest"].argv
    red = Validation(command=command, environment="docker:sha256:" + "a" * 64,
                     exit_code=1, stdout="FAILED tests/test_greeting.py::test_greeting", stderr="", duration_ms=1)
    step(lifecycle, "reproduced", "bug_detector", observed=True)
    with pytest.raises(FactoryError, match="regression"):
        step(lifecycle, "correction_task", "planner", task_id="correction")
    step(lifecycle, "regression_test", "tester", path="tests/test_greeting.py", run=red.model_dump())
    step(lifecycle, "correction_task", "planner", task_id="correction")
    step(lifecycle, "implemented", "coder", task_id="correction", checkpoint=lifecycle[1].head)
    green = red.model_copy(update={"exit_code": 0, "stdout": "1 passed"})
    step(lifecycle, "validated", "tester", task_id="correction", runs=[green.model_dump()])


def test_verified_defect_closes_only_after_independent_re_evaluation(lifecycle):
    flow, project = lifecycle
    detect(lifecycle)
    correction(lifecycle)
    with pytest.raises(FactoryError, match="re-evaluation"):
        step(lifecycle, "closed", "reviewer")
    with pytest.raises(FactoryError, match="independent"):
        step(lifecycle, "re_evaluated", "coder", task_id="correction", passed=True)
    step(lifecycle, "re_evaluated", "bug_detector", task_id="correction", passed=True)
    with pytest.raises(FactoryError, match="independent"):
        step(lifecycle, "closed", "coder")
    step(lifecycle, "closed", "reviewer")
    history = Store(flow.store.home).defect_history(project.id, "GREETING")
    assert [item["phase"] for item in history] == [
        "detected", "reproduced", "regression_test", "correction_task", "implemented",
        "validated", "re_evaluated", "closed",
    ]
    assert all(item["revision"] == flow._revision(project) for item in history)


def test_failed_independent_re_evaluation_escalates(lifecycle):
    flow, project = lifecycle
    detect(lifecycle)
    correction(lifecycle)
    step(lifecycle, "re_evaluated", "regression_evaluator", task_id="correction", passed=False)
    with pytest.raises(FactoryError):
        step(lifecycle, "closed", "reviewer")
    step(lifecycle, "escalated", "reviewer")
    assert flow.store.defect_history(project.id, "GREETING")[-1]["phase"] == "escalated"


def test_unreproducible_finding_never_opens_correction(lifecycle):
    flow, project = lifecycle
    detect(lifecycle)
    step(lifecycle, "unreproducible", "bug_detector", observed=False)
    with pytest.raises(FactoryError):
        step(lifecycle, "correction_task", "planner", task_id="correction")
    assert [item["phase"] for item in flow.store.defect_history(project.id, "GREETING")] == [
        "detected", "unreproducible",
    ]
