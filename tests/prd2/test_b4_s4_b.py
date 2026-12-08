import asyncio
from pathlib import Path

import pytest

from factory import schemas
from factory.config import FactoryError, ModelSpec, Settings
from factory.models import ProviderError, Router
from factory.persistence import BudgetExhausted, Project, Store
from factory.schemas import ModelResponse, Usage


ROOT = Path(__file__).resolve().parents[2]
PROJECT = "commercial-fixture"


def policy_type():
    if not hasattr(schemas, "CommercialRoutingPolicy") or not hasattr(Store, "set_commercial_routing"):
        pytest.fail("Commercial routing policy and reservation extensions are missing", pytrace=False)
    return schemas.CommercialRoutingPolicy


class Adapter:
    def __init__(self, *, fail=False, unknown=False, before=None):
        self.calls = []
        self.fail = fail
        self.unknown = unknown
        self.before = before

    async def generate(self, request):
        self.calls.append(request)
        if self.before:
            await self.before()
        if self.fail:
            raise ProviderError("Simulated transient failure", retryable=True)
        usage = Usage() if self.unknown else Usage(input_tokens=20, output_tokens=10)
        return ModelResponse(content="{}", usage=usage, effective_controls={"max_output_tokens": request.max_output_tokens})


def make_router(tmp_path, *, authorized=True, local_primary=False, priced=True, adapters=None):
    policy_type()
    settings = Settings(ROOT)
    settings.models.agents["coder"] = "primary"
    settings.router.routing.allow_commercial_fallback = True
    settings.router.routing.max_retries = 0
    settings.router.effort_profiles["medium"].max_output_tokens = 64
    for name in ("primary", "secondary", "terminal"):
        settings.models.models[name] = ModelSpec(provider="anthropic", model=name, credential_env="UNUSED_FIXTURE_KEY",
                                               context_tokens=8192, concurrency=2,
                                               input_microusd_per_token=1 if priced else None,
                                               output_microusd_per_token=2 if priced else None)
    if local_primary:
        settings.models.models["primary"] = ModelSpec(provider="openai_compatible", model="local-fixture",
                                                      endpoint="http://127.0.0.1:11434/v1", context_tokens=8192)
    store = Store(tmp_path / "state")
    project = Project(id=PROJECT, workspace=str(tmp_path / "candidate"), branch="fixture", head=None,
                      stage="coding", external_models=authorized, budget_microusd=10_000)
    store.register(project, {})
    adapters = adapters or {name: Adapter() for name in ("primary", "secondary", "terminal")}
    return store, project, Router(settings, store, adapters)


def run(router, project):
    return router.infer(project, "coder", "Fixture", {"task": {"task_id": "T1"}}, {"type": "object"})


def events(store):
    return [record.data for record in store.records(PROJECT) if record.kind == "routing_dispatch"]


@pytest.mark.parametrize("fallback", [False, True])
def test_unauthorized_commercial_route_is_logged_and_never_dispatched(tmp_path, fallback):
    adapters = {name: Adapter(fail=(name == "primary" and fallback)) for name in ("primary", "secondary", "terminal")}
    store, project, router = make_router(tmp_path, authorized=False, local_primary=fallback, adapters=adapters)
    if fallback:
        store.set_commercial_routing(project.id, policy_type()(fallback_by_model={"primary": "secondary"}))
    with pytest.raises(FactoryError):
        asyncio.run(run(router, project))
    assert len(adapters["primary"].calls) == int(fallback)
    assert adapters["secondary"].calls == []
    assert any(item["decision"] == "denied" and item["model"] == ("secondary" if fallback else "primary")
               for item in events(store))


@pytest.mark.parametrize("fallback", [False, True])
def test_exhaustion_blocks_direct_and_fallback_before_provider_dispatch(tmp_path, fallback):
    adapters = {name: Adapter(fail=(name == "primary" and fallback)) for name in ("primary", "secondary", "terminal")}
    store, project, router = make_router(tmp_path, adapters=adapters)
    store.set_commercial_routing(project.id, policy_type()(fallback_by_model={"primary": "secondary"}))
    store.set_budget_limit("task", f"{PROJECT}/T1", "commercial_calls", int(fallback))
    with pytest.raises(BudgetExhausted, match="commercial_calls"):
        asyncio.run(run(router, project))
    assert len(adapters["primary"].calls) == int(fallback)
    assert adapters["secondary"].calls == []
    assert events(store)[-1]["decision"] == "denied"


@pytest.mark.parametrize("links", [{"primary": "primary"}, {"primary": "secondary", "secondary": "primary"}])
def test_fallback_cycles_are_rejected_before_routing(links):
    with pytest.raises(ValueError, match="[Cc]ycl"):
        policy_type()(fallback_by_model=links)


def test_acyclic_chain_uses_existing_router_and_logs_effective_settings(tmp_path):
    adapters = {name: Adapter(fail=(name != "terminal")) for name in ("primary", "secondary", "terminal")}
    store, project, router = make_router(tmp_path, adapters=adapters)
    store.set_commercial_routing(project.id, policy_type()(fallback_by_model={"primary": "secondary", "secondary": "terminal"}))
    assert asyncio.run(run(router, project)).content == "{}"
    dispatched = [item for item in events(store) if item["decision"] != "denied"]
    assert [item["model"] for item in dispatched] == ["primary", "secondary", "terminal"]
    assert [item["decision"] for item in dispatched] == ["direct", "fallback", "fallback"]
    assert dispatched[-1]["effective_settings"]["max_output_tokens"] == adapters["terminal"].calls[0].max_output_tokens == 64


def test_committed_reservations_limit_concurrency_and_release_unused_capacity(tmp_path):
    entered = asyncio.Event()
    release = asyncio.Event()
    amounts = []

    async def before():
        scoped = store.budget_usage("global", "*", "commercial_cost_microusd")
        legacy = store.spent(PROJECT)
        amounts.append((scoped, legacy))
        entered.set()
        await release.wait()

    primary = Adapter(before=before)
    store, project, router = make_router(tmp_path, adapters={"primary": primary})
    store.set_budget_limit("global", "*", "commercial_cost_microusd", 550)

    async def race():
        first = asyncio.create_task(run(router, project))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            with pytest.raises(BudgetExhausted, match="commercial_cost"):
                await run(router, project)
            assert len(primary.calls) == 1
        finally:
            release.set()
            await first
        return await run(router, project)

    assert asyncio.run(race()).content == "{}"
    first_scoped, first_legacy = amounts[0]
    assert 275 < first_scoped == first_legacy <= 550
    assert store.spent(PROJECT) == 80
    assert store.budget_usage("global", "*", "commercial_cost_microusd") == 80


def test_missing_cost_bound_denies_and_trusted_ceiling_reports_uncertainty(tmp_path):
    primary = Adapter(unknown=True)
    store, project, router = make_router(tmp_path, priced=False, adapters={"primary": primary})
    with pytest.raises(FactoryError, match="nonzero commercial token rates"):
        asyncio.run(run(router, project))
    assert primary.calls == []
    store.set_commercial_routing(project.id, policy_type()(cost_ceilings={
        "primary": {"input_microusd_per_token": 1, "output_microusd_per_token": 2},
    }))
    result = asyncio.run(run(router, project))
    assert result.usage.estimated_cost_microusd is None
    assert events(store)[-1]["cost_uncertain"] is True
    assert events(store)[-1]["reserved_cost_microusd"] == store.spent(PROJECT) > 0
