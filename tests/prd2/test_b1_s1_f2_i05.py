import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from factory.config import FactoryError
from factory.orchestration import EVALUATORS, Workflow
from factory.schemas import Validation

COMMAND = ["python", "-I", "-B", "/opt/factory/run-tests.py", "tests"]
REQS = ["S1-F2-R03", "S1-F2-R04", "S1-F2-R09"]


class CountingRunner:
    def __init__(self, codes: list[int]) -> None:
        self.codes = list(codes)
        self.calls: list[dict[str, str]] = []

    def run(self, ws: Any, command: list[str], kind: str) -> Validation:
        self.calls.append(dict(ws.inventory))
        code = self.codes.pop(0)
        return Validation(
            command=command,
            environment="fixture",
            exit_code=code,
            stdout="1 passed" if code == 0 else "FAILED tests/x.py::t",
            stderr="",
            duration_ms=0,
        )


class FakeStore:
    def __init__(self) -> None:
        self.artifacts: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []

    def log(self, project_id: str, kind: str, **data: Any) -> None:
        self.events.append((kind, data))

    def checkpoint(
        self,
        project: Any,
        kind: str,
        data: dict | None = None,
        artifacts: dict | None = None,
        record: dict | None = None,
    ) -> None:
        for source in (artifacts, record):
            for key, value in (source or {}).items():
                self.artifacts[key] = value
        self.events.append((kind, data or {}))

    def artifact(self, project_id: str, key: str) -> Any:
        return self.artifacts[key]

    def artifact_names(self, project_id=None) -> list[str]:
        return sorted(self.artifacts)

    def records(self, project_id: str) -> list:
        return []


def make(codes: list[int], max_retries: int = 5):
    profile = SimpleNamespace(argv=COMMAND, red_exit_code=None)
    ws = SimpleNamespace(config=SimpleNamespace(commands={"t": profile}), inventory={})
    flow = object.__new__(Workflow)
    flow.runner = CountingRunner(codes)
    flow.store = FakeStore()
    flow.settings = SimpleNamespace(
        router=SimpleNamespace(routing=SimpleNamespace(max_retries=max_retries))
    )
    stages: list[str] = []

    def move(project: Any, stage: str) -> None:
        project.stage = stage
        stages.append(stage)

    flow._move = move
    project = SimpleNamespace(
        candidate=False,
        id="p",
        stage="validation",
        test_replay=False,
        repairs=0,
        inventory={},
        baseline={},
        eval_index=0,
        head="h",
    )
    task = SimpleNamespace(
        task_id="B1-S1-F2-I05",
        validation_commands=[COMMAND],
        retry_limit=2,
        requirement_ids=REQS,
        allowed_paths=[],
    )
    return flow, project, task, ws, stages


def validate(flow, project, task, ws, revision: str) -> None:
    project.inventory = {"src/app.py": revision}
    ws.inventory = dict(project.inventory)
    project.stage = "validation"
    flow._validate(project, task, ws)


def test_fail_fix_rerun_moves_through_debugging_then_review_in_order():
    flow, project, task, ws, stages = make([1, 0])
    validate(flow, project, task, ws, "rev1")
    assert stages == ["debugging"] and project.repairs == 1
    validate(flow, project, task, ws, "rev2")
    assert stages == ["debugging", "review"]
    assert flow.runner.calls == [{"src/app.py": "rev1"}, {"src/app.py": "rev2"}]


@pytest.mark.parametrize("max_retries,expected_runs", [(5, 3), (1, 2)])
def test_retry_exhaustion_is_bounded_by_task_and_router_limits(max_retries, expected_runs):
    flow, project, task, ws, stages = make([1] * 10, max_retries)
    with pytest.raises(FactoryError, match="bounded repairs"):
        for number in range(10):
            validate(flow, project, task, ws, f"rev{number}")
    assert len(flow.runner.calls) == expected_runs
    assert stages == ["debugging"] * (expected_runs - 1)
    assert "review" not in stages


def test_evidence_is_retained_per_revision_and_stale_evidence_not_overwritten():
    flow, project, task, ws, _ = make([1, 0])
    validate(flow, project, task, ws, "rev1")
    validate(flow, project, task, ws, "rev2")
    records = {key: value for key, value in flow.store.artifacts.items() if not key.startswith("_")}
    assert len(records) == 2, "each candidate revision needs its own evidence record"
    failed = [v for v in records.values() if v and v[0]["exit_code"] == 1]
    passed = [v for v in records.values() if v and v[0]["exit_code"] == 0]
    assert len(failed) == 1 and len(passed) == 1


@pytest.mark.parametrize("role", ["functional_evaluator", "final_evaluator"])
def test_evaluator_failure_after_green_checks_blocks_progress(role):
    flow, project, task, ws, stages = make([0])
    validate(flow, project, task, ws, "rev1")
    assert stages == ["review"]
    project.eval_index = EVALUATORS.index(role)
    seen: list[tuple[str, str]] = []

    async def invoke(project_, ws_, name, objective, evidence, task_):
        seen.append((name, objective))
        return SimpleNamespace(
            payload={
                "passed": False,
                "summary": "observed gap",
                "findings": [],
                "defects": [],
                "covered_requirements": list(REQS),
            }
        )

    flow._invoke = invoke
    flow._evidence = lambda *a: {}
    flow._get = lambda *a: {"candidate_inventory": {"src/app.py": "stale"}}
    with pytest.raises(FactoryError):
        asyncio.run(flow._evaluate(project, task, ws))
    assert [name for name, _ in seen] == [role]
    assert "Verified evidence" not in seen[0][1], "stale revision evidence must not be supplied"
    assert "checkpoint" not in stages


def test_failed_candidate_is_reviewed_before_using_a_repair():
    flow, project, task, ws, stages = make([1, 0])
    project.candidate = True
    review_calls = []

    async def review(project_, ws_, name, objective, evidence, task_):
        review_calls.append((name, project_.inventory.copy()))
        return SimpleNamespace(payload={"approved": True, "findings": [], "summary": "Reviewed"})

    flow._evidence = lambda *args: {}
    flow._invoke = review
    validate(flow, project, task, ws, "broken")
    assert stages == ["review"]
    assert project.repairs == 0
    asyncio.run(flow._review_task(project, task, ws))
    assert stages == ["review", "debugging"]
    assert project.repairs == 1
    validate(flow, project, task, ws, "fixed")
    asyncio.run(flow._review_task(project, task, ws))
    assert stages == ["review", "debugging", "review", "evaluation"]
    assert review_calls == [
        ("reviewer", {"src/app.py": "broken"}),
        ("reviewer", {"src/app.py": "fixed"}),
    ]


def test_candidate_evaluator_rejects_checks_from_a_previous_revision():
    flow, project, task, ws, _ = make([0])
    project.candidate = True
    validate(flow, project, task, ws, "reviewed")
    project.inventory["src/app.py"] = "changed"
    ws.inventory = project.inventory.copy()
    calls = []

    async def unexpected_invoke(*args):
        calls.append(args)

    flow._invoke = unexpected_invoke
    flow._evidence = lambda *args: {}
    with pytest.raises(FactoryError, match="does not match the current revision"):
        asyncio.run(flow._evaluate(project, task, ws))
    assert calls == []


@pytest.mark.parametrize(
    ("phase", "missing"),
    [
        ("validation", True),
        ("validation", False),
        ("review", True),
        ("review", False),
        ("functional_evaluator", True),
        ("functional_evaluator", False),
    ],
)
def test_candidate_checkpoint_requires_current_evidence_for_every_phase(phase, missing):
    flow, project, task, ws, _ = make([0])
    project.candidate = True
    validate(flow, project, task, ws, "reviewed")
    review = {"approved": True, "findings": [], "summary": "Reviewed"}
    evaluation = {
        "passed": True,
        "covered_requirements": REQS,
        "findings": [],
        "defects": [],
        "summary": "Fixture evaluation",
    }
    flow.store.artifacts.update(flow._revision_verdict(project, task, "review", review))
    for role in EVALUATORS:
        flow.store.artifacts.update(flow._revision_verdict(project, task, role, evaluation))
    assert flow._checkpoint_value(project, task)["review"] == review

    key = f"_{task.task_id}-{phase}-revision.json"
    if missing:
        del flow.store.artifacts[key]
    else:
        flow.store.artifacts[key] = "prior-revision"
    with pytest.raises(FactoryError, match=f"{phase} evidence does not match the current revision"):
        flow._checkpoint_value(project, task)


def candidate_with_current_verdicts():
    flow, project, task, ws, _ = make([0])
    project.candidate = True
    validate(flow, project, task, ws, "reviewed")
    review = {"approved": True, "findings": [], "summary": "Reviewed"}
    evaluation = {
        "passed": True,
        "covered_requirements": REQS,
        "findings": [],
        "defects": [],
        "summary": "Fixture evaluation",
    }
    flow.store.artifacts.update(flow._revision_verdict(project, task, "review", review))
    for role in EVALUATORS:
        flow.store.artifacts.update(flow._revision_verdict(project, task, role, evaluation))
    project.stage = "evaluation"
    flow._evidence = lambda *args: {}
    return flow, project, task, ws, evaluation


def test_candidate_checkpoint_rejects_failed_verdict_with_current_marker():
    flow, project, task, _, evaluation = candidate_with_current_verdicts()
    role = "functional_evaluator"
    flow.store.artifacts.update(
        flow._revision_verdict(project, task, role, {**evaluation, "passed": False})
    )
    with pytest.raises(FactoryError, match=f"{role} reported a blocking result"):
        flow._checkpoint_value(project, task)


def test_candidate_failed_evaluator_runs_after_current_green_review():
    flow, project, task, ws, evaluation = candidate_with_current_verdicts()
    role = "functional_evaluator"
    project.eval_index = EVALUATORS.index(role)
    seen = []

    async def invoke(project_, ws_, agent, objective, evidence, task_):
        seen.append(agent)
        return SimpleNamespace(payload={**evaluation, "passed": False})

    flow._invoke = invoke
    with pytest.raises(FactoryError, match=f"{role} reported a blocking result"):
        asyncio.run(flow._evaluate(project, task, ws))
    assert seen == [role]
    assert project.stage == "evaluation"
    assert project.eval_index == EVALUATORS.index(role)


def test_candidate_checkpoint_validation_precedes_the_stage_transition():
    flow, project, task, ws, evaluation = candidate_with_current_verdicts()
    project.eval_index = EVALUATORS.index("final_evaluator")

    async def invoke(*args):
        return SimpleNamespace(payload=evaluation)

    checkpoint_value = flow._checkpoint_value

    def invalidate_checkpoint(project_, task_):
        del flow.store.artifacts[f"_{task_.task_id}-validation-revision.json"]
        return checkpoint_value(project_, task_)

    flow._invoke = invoke
    flow._checkpoint_value = invalidate_checkpoint
    with pytest.raises(FactoryError, match="validation evidence does not match"):
        asyncio.run(flow._evaluate(project, task, ws))
    assert project.stage == "evaluation"
