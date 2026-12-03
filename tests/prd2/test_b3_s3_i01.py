import asyncio
import json
import runpy
from pathlib import Path

import pytest

from factory.config import FactoryError
from factory.persistence import Store
from factory.schemas import Approval, ModelResponse, Usage

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("test_b2_s2_iss_02_02.py")))
PROJECT = PREVIOUS["PROJECT"]
STATES = {
    "CREATED", "READY", "IN_PROGRESS", "VALIDATING", "UNDER_REVIEW", "CHANGES_REQUESTED",
    "EVALUATING", "APPROVED", "COMMITTED", "COMPLETED", "FAILED", "RETRYING", "BLOCKED",
    "ESCALATED", "AWAITING_APPROVAL", "CANCELLED",
}


@pytest.mark.parametrize("from_state,to_state", [
    ("CREATED", "READY"), ("READY", "IN_PROGRESS"),
    ("IN_PROGRESS", "VALIDATING"), ("IN_PROGRESS", "BLOCKED"),
])
def test_task_states_and_deterministic_transition_guards(from_state, to_state):
    from factory import orchestration, schemas

    state = getattr(schemas, "TaskState", None)
    transition = getattr(orchestration, "task_transition", None)
    assert state is not None and transition is not None, "The dispatch task-state contract is missing"
    assert {item.value for item in state} == STATES
    args = (state(from_state), state(to_state))
    with pytest.raises(FactoryError, match="exit guard"):
        transition(*args, exit_ready=False, entry_ready=True)
    with pytest.raises(FactoryError, match="entry guard"):
        transition(*args, exit_ready=True, entry_ready=False)
    assert transition(*args, exit_ready=True, entry_ready=True) == state(to_state)
    assert transition(*args, exit_ready=True, entry_ready=True) == state(to_state)
    with pytest.raises(FactoryError, match="transition"):
        transition(state.CREATED, state.APPROVED, exit_ready=True, entry_ready=True)


def test_parallel_proposals_use_disjoint_scopes_and_respect_capacity(tmp_path, monkeypatch):
    reopening, store, adapter, _ = PREVIOUS["make_slice_fixture"](tmp_path, monkeypatch)
    original = adapter.generate
    observations = {"roles": [], "active": 0, "high_water": 0}

    async def generate(request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        frame = json.loads(request.prompt)
        if role in {"planner", "ingestion"}:
            result = await original(request)
            content = json.loads(result.content)
            if role == "ingestion":
                content["payload"]["issues"][1]["dependencies"] = []
            else:
                for task in content["payload"]["tasks"]:
                    name = task["task_id"].removeprefix("T-").lower()
                    task["allowed_paths"] = [f"tests/test_{name}.py"]
            return result.model_copy(update={"content": json.dumps(content)})
        if role == "tester":
            task = frame["task"]
            observations["roles"].append((role, task["task_id"]))
            observations["active"] += 1
            observations["high_water"] = max(observations["high_water"], observations["active"])
            await asyncio.sleep(0.04)
            observations["active"] -= 1
            return ModelResponse(content=json.dumps({
                "summary": "Generated a test proposal",
                "payload": {"summary": "Synthetic ready task"},
                "changes": [{"path": task["allowed_paths"][0], "content": "assert True\n", "before_sha256": None}],
            }), usage=Usage(input_tokens=100, output_tokens=100))
        return await original(request)

    adapter.generate = generate
    pending = PREVIOUS["INTAKE"]["run"](reopening)
    assert pending.gate == "plan"
    workflow = reopening()
    benchmark = runpy.run_path(str(Path(__file__).resolve().parents[1] / "integration/test_workflow.py"))
    workflow.runner = benchmark["FixtureRunner"]()
    workflow.settings.models.models["qwen-local"].concurrency = 2
    workflow.router.slots["qwen-local"] = asyncio.Semaphore(2)
    project = workflow.approve(PROJECT, Approval(
        gate="plan", fingerprint=pending.pending_fingerprint, approved=True, actor="fixture",
    ))
    prepare = getattr(workflow, "prefetch_ready_tests", None)
    assert prepare is not None, "The runner cannot prefetch compatible ready work"
    assert asyncio.run(prepare(project.id)) == ["B1-T-HELP", "B1-T-VERSION"]
    assert observations["high_water"] == 2
    assert set(observations["roles"]) == {("tester", "B1-T-HELP"), ("tester", "B1-T-VERSION")}
    assert not list(Path(project.workspace).glob("tests/*.py"))
    assert store.get(project.id).stage == "testing"
    assert any(record.kind == "task_transition" for record in store.records(PROJECT))


def test_project_scoped_reservations_deny_foreign_release_until_capacity_frees(tmp_path):
    store = Store(tmp_path / "state")
    assert hasattr(store, "reserve_dispatch"), "Durable dispatch capacity is missing"
    lease = store.reserve_dispatch("first-project", "T1", "model", 1)
    assert lease
    assert store.reserve_dispatch("second-project", "T1", "model", 1) is None
    store.release_dispatch("second-project", "T1", lease)
    assert store.reserve_dispatch("second-project", "T1", "model", 1) is None
    store.release_dispatch("first-project", "T1", lease)
    other = store.reserve_dispatch("second-project", "T1", "model", 1)
    assert other and other != lease
