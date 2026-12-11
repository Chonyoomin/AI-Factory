from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.orchestration import Workflow
from factory.persistence import Project, Store, fingerprint
from factory.schemas import AgentTask, Plan, Validation
from factory.security import Git, Workspace


ROOT = Path(__file__).resolve().parents[2]
TEST = "tests/new_contract.py"
OLD_TEST = "tests/previous.py"


def test_tdd_gate_is_available():
    assert hasattr(Workflow, "approve_tdd_exception"), "TDD evidence and exception gate is missing"


class Runner:
    def __init__(self):
        self.output = f"AssertionError: expected capability\nFAILED {TEST}::test_contract"
        self.code = 1
        self.calls = 0

    def run(self, workspace, command, tool):
        self.calls += 1
        return Validation(command=command, environment="docker:fixture", exit_code=self.code,
                          stdout=self.output, stderr="", duration_ms=1)


@pytest.fixture(scope="module")
def settings():
    return Settings(ROOT)


@pytest.fixture
def sample(tmp_path, settings):
    if not hasattr(Workflow, "approve_tdd_exception"):
        pytest.skip("TDD gate is awaiting implementation")
    root = (tmp_path / "repo").resolve()
    (root / "tests").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "src/app.py").write_bytes(b"result = None\n")
    (root / OLD_TEST).write_bytes(b"assert True\n")
    git = Git(root)
    git.call("init", "-b", "candidate")
    git.call("add", ".")
    git.call("commit", "-m", "Reviewed baseline")
    branch, head = git.identity()
    ws = Workspace(root, settings.security)
    baseline = ws.snapshot()
    (root / TEST).write_bytes(b"def test_contract():\n    assert False\n")
    project = Project(id="demo", workspace=str(root), branch=branch, head=head, stage="red",
                      budget_microusd=0, candidate=True, baseline=baseline, inventory=ws.snapshot())
    command = settings.security.commands["pytest"].argv
    task = AgentTask(task_id="T-01", requirement_ids=["R-1"], objective="Preserve workflow behavior",
                     dependencies=[], allowed_paths=["src/app.py", TEST],
                     acceptance_criteria=["Preserve the approved contract"], validation_commands=[command])
    plan = Plan(tasks=[task])
    store = Store(tmp_path / "state")
    store.register(project, {"source": [], "architecture.json": {}, "TASKS.json": [task.model_dump()],
                             "T-01-testing-paths.json": [TEST]})
    runner = Runner()
    workflow = Workflow(settings, store, runner=runner)
    store.checkpoint(project, "fixture_plan_approved", artifacts={"approval-plan.json": {
        "gate": "plan", "approved": True, "actor": "operator",
        "fingerprint": fingerprint(workflow._plan_fingerprint(project, plan)),
    }})
    return workflow, project, task, ws, runner


def _green(sample, replacement=b"result = 'correct'\n"):
    workflow, project, task, ws, runner = sample
    ws.path("src/app.py").write_bytes(replacement)
    project.inventory = ws.snapshot()
    project.stage = "validation"
    runner.code, runner.output = 0, "1 passed"
    workflow._validate(project, task, ws)


def test_red_green_and_refactor_evidence_follow_real_validation(sample):
    workflow, project, task, ws, runner = sample
    workflow._validate(project, task, ws)
    red = workflow.store.artifact(project.id, "T-01-tdd.json")
    assert project.stage == "coding"
    assert red["red"]["runs"][0]["exit_code"] == 1 and red["green"] is None
    assert set(red["test_hashes"]) == {TEST}
    _green(sample)
    first = workflow.store.artifact(project.id, "T-01-tdd.json")
    assert first["green"]["runs"][0]["exit_code"] == 0
    assert first["refactor"]["revision"] == first["green"]["revision"]
    assert not first["refactored"]
    _green(sample, b"result = ('correct')\n")
    current = Store(workflow.store.home).artifact(project.id, "T-01-tdd.json")
    assert current["green"]["revision"] == first["green"]["revision"]
    assert current["refactor"]["revision"] != first["refactor"]["revision"]
    assert current["refactor"]["runs"][0]["exit_code"] == 0
    assert current["refactored"] and current["test_hashes"] == red["test_hashes"]


def test_green_requires_red_before_running_validations(sample):
    workflow, project, task, ws, runner = sample
    project.stage = "validation"
    with pytest.raises(FactoryError, match="red evidence"):
        workflow._validate(project, task, ws)
    assert runner.calls == 0


@pytest.mark.parametrize("tamper", ["old", "weaken", "remove"])
def test_required_test_integrity_blocks_validation_without_running_commands(sample, tamper):
    workflow, project, task, ws, runner = sample
    workflow._validate(project, task, ws)
    if tamper == "old":
        ws.path(OLD_TEST).write_bytes(b"assert 1\n")
    elif tamper == "weaken":
        ws.path(TEST).write_bytes(b"def test_contract():\n    assert True\n")
    else:
        ws.path(TEST).unlink()
    project.inventory = ws.snapshot()
    project.stage = "validation"
    with pytest.raises(FactoryError, match="test"):
        workflow._validate(project, task, ws)
    assert runner.calls == 1


def test_reviewed_exception_can_accept_pre_existing_behavior_but_cannot_waive_green(sample):
    from factory.schemas import TddException

    workflow, project, task, ws, runner = sample
    runner.code = 0
    with pytest.raises(FactoryError, match="red evidence"):
        workflow._validate(project, task, ws)
    reason = "This approved behavior is already present on the baseline."
    signature = workflow.tdd_exception_fingerprint(project.id, reason)
    denied = TddException(actor="operator", approved=False, reason=reason, fingerprint=signature)
    with pytest.raises(FactoryError, match="approval"):
        workflow.approve_tdd_exception(project.id, denied)
    wrong = TddException(actor="operator", approved=True, reason=reason, fingerprint="0" * 64)
    with pytest.raises(FactoryError, match="approval"):
        workflow.approve_tdd_exception(project.id, wrong)
    approval = TddException(actor="operator", approved=True, reason=reason, fingerprint=signature)
    workflow.approve_tdd_exception(project.id, approval)
    workflow._validate(project, task, ws)
    assert project.stage == "coding"
    assert workflow.store.artifact(project.id, "T-01-tdd.json")["exception"]["reason"] == reason
    project.stage = "validation"
    runner.code, runner.output = 1, "regression"
    workflow._validate(project, task, ws)
    with pytest.raises(FactoryError, match="passing mandatory"):
        workflow._require_green_review(project, task)
    assert workflow.store.artifact(project.id, "T-01-tdd.json")["green"] is None


@pytest.mark.parametrize("diagnostic", [
    "Execution failed before collecting the bound test",
    f"TypeError: unexpected fixture failure\nFAILED {TEST}::test_contract",
    f"> assert read_value()\nE TypeError: fixture failed\nFAILED {TEST}::test_contract - TypeError: fixture failed",
])
def test_wrong_red_failure_cannot_use_exception(sample, diagnostic):
    from factory.schemas import TddException

    workflow, project, task, ws, runner = sample
    reason = "The baseline already supports the expected behavior."
    approval = TddException(actor="operator", approved=True, reason=reason,
                            fingerprint=workflow.tdd_exception_fingerprint(project.id, reason))
    workflow.approve_tdd_exception(project.id, approval)
    runner.output = diagnostic
    with pytest.raises(FactoryError, match="red evidence"):
        workflow._validate(project, task, ws)


@pytest.mark.parametrize("change", ["head", "test"])
def test_exception_cannot_replay_against_different_head_or_test_bytes(sample, change):
    from factory.schemas import TddException

    workflow, project, task, ws, runner = sample
    reason = "The behavior is already present on the approved baseline."
    original = workflow.tdd_exception_fingerprint(project.id, reason)
    workflow.approve_tdd_exception(project.id, TddException(
        actor="operator", approved=True, reason=reason, fingerprint=original,
    ))
    if change == "head":
        git = Git(ws.root)
        git.call("commit", "--allow-empty", "-m", "Different approved revision")
        _, project.head = git.identity()
    else:
        ws.path(TEST).write_bytes(b"def test_contract():\n    assert True\n")
        project.inventory = ws.snapshot()
    workflow.store.checkpoint(project, "fixture_changed_revision")
    assert workflow.tdd_exception_fingerprint(project.id, reason) != original
    runner.code, runner.output = 0, "1 passed"
    with pytest.raises(FactoryError, match="red evidence"):
        workflow._validate(project, task, ws)


@pytest.mark.parametrize("second", ["AssertionError", "TypeError"])
def test_shortened_summary_mixed_failures_use_each_test_diagnostic(sample, second):
    workflow, project, task, ws, runner = sample
    runner.output = (
        "=================================== FAILURES ===================================\n"
        "____________________________ test_contract ____________________________\n"
        "E       AssertionError: expected first failure\n"
        "____________________________ test_other _____________________________\n"
        f"E       {second}: second failure\n"
        "=========================== short test summary info ============================\n"
        f"FAILED {TEST}::test_contract\nFAILED {TEST}::test_other\n"
    )
    if second == "AssertionError":
        workflow._validate(project, task, ws)
        assert project.stage == "coding"
    else:
        with pytest.raises(FactoryError, match="red evidence"):
            workflow._validate(project, task, ws)
