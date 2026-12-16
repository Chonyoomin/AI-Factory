import asyncio
from pathlib import Path

import pytest

from factory.config import Settings
from factory.orchestration import Workflow
from factory.persistence import BudgetExhausted, Store
from factory.schemas import BudgetContext, MemoryQuery, MemoryRecord, ModelRequest, ModelResponse, Usage
from factory.security import Git


def workspace(tmp_path, name):
    path = tmp_path / name
    path.mkdir()
    Git(path).call("init", "-q")
    return path


def test_shared_batch_isolates_existing_and_new_projects(tmp_path, monkeypatch):
    settings = Settings(Path(__file__).resolve().parents[2])
    state = tmp_path / "state"
    first = Workflow(settings, Store(state))
    first.register("existing", workspace(tmp_path, "old"), prompt="An existing fixture")
    flow = Workflow(settings, Store(state))
    flow.register("new", workspace(tmp_path, "new"), prompt="A new fixture")
    assert callable(getattr(flow, "run_projects", None)), "Shared project execution is missing"
    workloads = []
    model = settings.models.agents["coder"]

    class FixtureAdapter:
        async def generate(self, request):
            return ModelResponse(content="ok", usage=Usage(input_tokens=1, output_tokens=1))

    flow.router.adapters[model] = FixtureAdapter()

    async def run_task(project, ws):
        workloads.append((project.id, ws.root.name, flow.router))
        budget = BudgetContext(project=project.id, agent="coder", task="T1", request="run")
        async with flow.router.slots[model]:
            result = await flow.router._budgeted_generate(
                project, budget, model,
                ModelRequest(instructions="Fixture", prompt="Run task", schema_={},
                             effort="minimal", max_output_tokens=1),
                input_bound=1, timeout=1,
            )
        assert result.content == "ok"
        flow.store.put_memory(project.id, MemoryRecord(
            kind="attempt", source_id=project.id, text=f"fixture marker {project.id}",
        ))
        flow._move(project, "prd")
        project.status = "waiting"
        flow.store.checkpoint(project, "fixture_task_finished")

    monkeypatch.setattr(flow, "_step", run_task)
    for identifier in ("existing", "new"):
        flow.store.set_budget_limit("project", identifier, "tokens", 2)
    flow.store.set_budget_limit("global", "*", "tokens", 4)
    states = asyncio.run(flow.run_projects(["existing", "new"]))
    assert {key: value.status for key, value in states.items()} == {"existing": "waiting", "new": "waiting"}
    assert {(project, path) for project, path, _ in workloads} == {("existing", "old"), ("new", "new")}
    assert all(router is flow.router for _, _, router in workloads)
    assert flow.store.budget_usage("global", "*", "tokens") == 4
    for identifier in states:
        assert flow.store.budget_usage("project", identifier, "tokens") == 2
        matches = flow.store.search_memory(identifier, MemoryQuery(text="fixture marker"))
        assert {item.source_id for item in matches} == {identifier}


def test_cancelled_running_project_releases_capacity_and_resumes(tmp_path, monkeypatch):
    flow = Workflow(Settings(Path(__file__).resolve().parents[2]), Store(tmp_path / "state"))
    for name in ("active", "queued"):
        flow.register(name, workspace(tmp_path, name), prompt="A fixture prompt")
    assert callable(getattr(flow, "run_projects", None)), "Shared project execution is missing"
    started = None
    called = []
    released = []
    resumes = []

    async def step(project, ws):
        lease = flow.store.reserve_dispatch(project.id, "T1", "test-fixture", 1)
        assert lease
        called.append(project.id)
        try:
            if project.id == "active" and not resumes:
                started.set()
                await asyncio.Event().wait()
            project.status = "waiting"
            flow.store.checkpoint(project, "fixture_completed")
        finally:
            flow.store.release_dispatch(project.id, "T1", lease)
            released.append(project.id)

    monkeypatch.setattr(flow, "_step", step)

    async def scenario():
        nonlocal started
        started = asyncio.Event()
        original = flow.store.get("active")
        batch = asyncio.create_task(flow.run_projects(["active", "queued"], concurrency=1))
        await asyncio.wait_for(started.wait(), 2)
        flow.set_status("active", "cancel")
        results = await asyncio.wait_for(batch, 3)
        assert results["active"].status == "cancelled"
        assert results["queued"].status == "waiting"
        assert called == ["active", "queued"] and released == called
        state = flow.set_status("active", "resume")
        assert (state.stage, state.head, state.task_index) == (original.stage, original.head, original.task_index)
        resumes.append(True)
        assert (await flow.run_projects(["active"], concurrency=1))["active"].status == "waiting"
        assert called.count("active") == 2 and released.count("active") == 2

    asyncio.run(scenario())


def test_mandatory_limits_bound_shared_override(tmp_path, monkeypatch):
    settings = Settings(Path(__file__).resolve().parents[2])
    model = settings.models.agents["coder"]
    for role in settings.models.agents:
        settings.models.agents[role] = model
    settings.models.models[model] = settings.models.models[model].model_copy(update={"concurrency": 1})
    flow = Workflow(settings, Store(tmp_path / "state"))
    for name in ("first", "second"):
        flow.register(name, workspace(tmp_path, name), prompt="A shared limit fixture")
    limits = settings.resolve_settings(
        defaults={}, budget_ceiling=2, allow_external_models=False,
        project={"budget_microusd": 100}, task={"budget_microusd": 75},
        project_authorized=True, task_authorized=True,
    )
    assert limits["budget_microusd"] == 2
    flow.store.set_budget_limit("global", "*", "tokens", 2)
    entered = []
    denied = []

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()

        class FixtureAdapter:
            async def generate(self, request):
                started.set()
                await release.wait()
                return ModelResponse(content="ok", usage=Usage(input_tokens=1, output_tokens=1))

        flow.router.adapters[model] = FixtureAdapter()

        async def step(project, ws):
            entered.append(project.id)
            context = BudgetContext(project=project.id, agent="coder", task="T1", request="run")
            request = ModelRequest(instructions="Fixture", prompt="Run task", schema_={},
                                   effort="minimal", max_output_tokens=1)
            try:
                await flow.router._budgeted_generate(project, context, model, request,
                                                     input_bound=1, timeout=2)
            except BudgetExhausted as exc:
                denied.append((project.id, exc.scope))
            project.status = "waiting"
            flow.store.checkpoint(project, "fixture_task_finished")

        monkeypatch.setattr(flow, "_step", step)
        batch = asyncio.create_task(flow.run_projects(["first", "second"], concurrency=99))
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert entered == ["first"]
        finally:
            release.set()
            await asyncio.wait_for(batch, 4)

    asyncio.run(scenario())
    assert entered == ["first", "second"] and denied == [("second", "global")]
    assert flow.store.budget_usage("global", "*", "tokens") == 2
    assert flow.store.budget_usage("project", "first", "tokens") == 2
    assert flow.store.budget_usage("project", "second", "tokens") == 0
    with flow.store.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM scoped_budget_reservation").fetchone()[0] == 0
