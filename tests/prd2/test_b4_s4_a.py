import asyncio
import runpy
from pathlib import Path

import pytest

from factory import persistence, schemas
from factory.persistence import Store


METRICS = ("local_runtime_ms", "commercial_calls", "commercial_cost_microusd", "tokens", "retries")
KEYS = {"global": "*", "project": "budget-fixture", "agent": "coder",
        "task": "budget-fixture/T1", "request": "request-one"}


def budget_api():
    if not hasattr(schemas, "BudgetContext") or not hasattr(Store, "reserve_budget"):
        pytest.fail("The scoped accounting API is missing", pytrace=False)
    return schemas.BudgetContext, persistence.BudgetExhausted


@pytest.mark.parametrize("metric", METRICS)
def test_each_budget_scope_blocks_independently_and_atomically(tmp_path, metric):
    context_type, exhausted = budget_api()
    context = context_type(project="budget-fixture", agent="coder", task="T1", request="request-one")
    for constrained in KEYS:
        home = tmp_path / constrained
        store = Store(home)
        for scope, key in KEYS.items():
            store.set_budget_limit(scope, key, metric, 10 if scope == constrained else 100)
        store.reserve_budget(context, {metric: 6})
        store.reserve_budget(context, {metric: 4})
        store = Store(home)
        with pytest.raises(exhausted) as observed:
            store.reserve_budget(context, {metric: 1})
        assert (observed.value.scope, observed.value.metric) == (constrained, metric)
        assert all(store.budget_usage(scope, key, metric) == 10 for scope, key in KEYS.items())


def test_request_default_and_task_isolation_apply_to_the_correct_identity(tmp_path):
    context_type, exhausted = budget_api()
    store = Store(tmp_path / "state")
    store.set_budget_limit("request", "*", "tokens", 4)
    store.set_budget_limit("task", "budget-fixture/T1", "tokens", 4)
    context = context_type(project="budget-fixture", agent="coder", task="T1", request="request-one")
    store.reserve_budget(context, {"tokens": 4})
    with pytest.raises(exhausted) as same_request:
        store.reserve_budget(context.model_copy(update={"task": "T2"}), {"tokens": 1})
    assert same_request.value.scope == "request"
    with pytest.raises(exhausted) as same_task:
        store.reserve_budget(context.model_copy(update={"request": "request-two"}), {"tokens": 1})
    assert same_task.value.scope == "task"
    store.reserve_budget(context.model_copy(update={"project": "other-project", "request": "request-three"}),
                         {"tokens": 4})


def test_workflow_pauses_before_starting_work_after_budget_exhaustion(tmp_path, monkeypatch):
    budget_api()
    integration = runpy.run_path(str(Path(__file__).with_name("test_b2_s2_iss_02_06.py")))
    opening, store, _, adapter = integration["setup"](tmp_path, monkeypatch, "document")
    project_id = integration["PROJECT"]
    original = adapter.generate
    calls = []

    async def generate(request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        calls.append(role)
        response = await original(request)
        if role == "tester":
            store.set_budget_limit("task", f"{project_id}/B1-T1", "tokens", 200)
        return response

    for gate in ("prd", "plan"):
        awaiting = asyncio.run(opening().run(project_id))
        assert awaiting.gate == gate
        integration["decide"](opening, awaiting, approved=True)
    adapter.generate = generate
    paused = asyncio.run(opening().run(project_id))
    assert paused.status == "paused" and paused.stage == "coding", paused.stop_reason
    assert "Budget exhausted" in paused.stop_reason
    assert calls == ["tester"]
    assert asyncio.run(opening().run(project_id)).status == "paused"
    assert calls == ["tester"]
