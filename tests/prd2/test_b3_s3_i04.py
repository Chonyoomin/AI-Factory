import asyncio
import json
from pathlib import Path

import httpx
import pytest

from factory.config import FactoryError, ModelSpec, Settings
from factory.models import HTTPAdapter, Router
from factory.persistence import Project, Store
from factory.schemas import ModelRequest, ModelResponse, Usage

ROOT = Path(__file__).resolve().parents[2]


class Adapter:
    def __init__(self):
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        return ModelResponse(content=json.dumps({"complexity": "high", "uncertainty": "low"}),
                             usage=Usage(input_tokens=160, output_tokens=15, reasoning_tokens=4))


def router_fixture(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_ID", "routing-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    settings = Settings(ROOT, subscriptions=True)
    for agent in settings.models.agents:
        settings.models.agents[agent] = "qwen-local"
    store = Store(tmp_path / "state")
    project = Project(id="budgeted-routing", workspace=str(tmp_path / "worktree"),
                      branch="refs/heads/fixture", head=None, stage="testing", budget_microusd=0,
                      subscription_mode=True)
    local = Adapter()
    codex = Adapter()
    return settings, store, project, Router(settings, store, {"qwen-local": local, "codex-subscription": codex}), local, codex


def payload(paths, dependencies=(), missing=False):
    return {
        "task": {"task_id": "T1", "allowed_paths": paths, "dependencies": list(dependencies),
                 "acceptance_criteria": ["Exercise one operator-facing behavior."]},
        "evidence": {"routing_context": {"missing_context": missing}},
    }


def test_routing_prioritizes_deterministic_classification_and_bounds_local_probe(tmp_path, monkeypatch):
    _, _, project, router, local, _ = router_fixture(tmp_path, monkeypatch)
    decide = getattr(router, "decide_route", None)
    assert decide is not None, "Budgeted routing decisions are not exposed"
    result = asyncio.run(decide(project, "coder", {}, deterministic=True))
    assert result.tier == 0 and result.model is None and not local.requests
    choice = asyncio.run(decide(project, "coder", payload(["src/app.py"])))
    assert choice.tier == 1 and choice.model == "qwen-local" and not local.requests
    assert (choice.risk, choice.complexity, choice.uncertainty) == ("low", "low", "low")
    escalated = asyncio.run(decide(project, "coder", payload([".github/workflows/publish.yml"], ("T0",), True)))
    assert escalated.tier == 2 and escalated.model == "qwen-local"
    assert len(local.requests) == 1 and local.requests[0].max_output_tokens <= 256
    assert escalated.risk == "high" and escalated.complexity == "high" and escalated.uncertainty == "low"


def test_supervisory_override_requires_project_authorization(tmp_path, monkeypatch):
    _, _, project, router, local, codex = router_fixture(tmp_path, monkeypatch)
    decide = getattr(router, "decide_route", None)
    assert decide is not None, "Budgeted routing decisions are not exposed"
    with pytest.raises(FactoryError, match="authorization"):
        asyncio.run(decide(project, "coder", payload(["src/app.py"]), model_override="codex-subscription"))
    assert not local.requests and not codex.requests


def test_assignment_and_effort_changes_remain_independent(tmp_path, monkeypatch):
    settings, _, project, router, local, _ = router_fixture(tmp_path, monkeypatch)
    decide = getattr(router, "decide_route", None)
    assert decide is not None, "Budgeted routing decisions are not exposed"
    project.external_models = True
    initial = asyncio.run(decide(project, "coder", payload(["src/app.py"])))
    settings.models.agents["coder"] = "codex-subscription"
    reassigned = asyncio.run(decide(project, "coder", payload(["src/app.py"])))
    assert reassigned.model != initial.model and reassigned.effort == initial.effort
    settings.router.agents["coder"] = "low"
    adjusted = asyncio.run(decide(project, "coder", payload(["src/app.py"])))
    assert adjusted.model == reassigned.model and adjusted.effort != reassigned.effort
    assert not local.requests


@pytest.mark.parametrize("profile,claude,codex", [
    ("minimal", "low", "minimal"), ("low", "low", "low"), ("medium", "medium", "medium"),
    ("high", "high", "high"), ("maximum", "max", "high"),
])
def test_provider_effort_matrix_sends_only_supported_controls(profile, claude, codex, monkeypatch):
    monkeypatch.setenv("ROUTING_FIXTURE_TOKEN", "mock-token")
    request = ModelRequest(instructions="Return the fixture object", prompt="Example", effort=profile,
                           schema_={"type": "object"}, max_output_tokens=128)

    def mock_wire(call):
        body = json.loads(call.content)
        if call.url.path.endswith("/messages"):
            assert body["thinking"] == {"type": "adaptive"}
            assert body["output_config"]["effort"] == claude
            return httpx.Response(200, json={"stop_reason": "end_turn", "content": [{"type": "text", "text": "{}"}],
                                            "usage": {"input_tokens": 3, "output_tokens": 2}})
        if call.url.path.endswith("/responses"):
            assert body["reasoning"] == {"effort": codex}
            return httpx.Response(200, json={"status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "{}"}]}
            ], "usage": {"input_tokens": 3, "output_tokens": 4, "output_tokens_details": {"reasoning_tokens": 2}}})
        assert "reasoning_effort" not in body and "reasoning" not in body
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]})

    for provider, reasoning, requested in (
        ("anthropic", "anthropic_adaptive", claude), ("codex_adapter", "openai", codex),
        ("openai_compatible", "none", "unsupported"),
    ):
        spec = ModelSpec(provider=provider, model="router-fixture", context_tokens=32768,
                         credential_env="ROUTING_FIXTURE_TOKEN",
                         endpoint="http://127.0.0.1:1234/v1" if provider == "openai_compatible" else None,
                         reasoning=reasoning)
        result = asyncio.run(HTTPAdapter(spec, httpx.MockTransport(mock_wire)).generate(request))
        assert result.effective_controls["reasoning"] == requested
        assert result.usage.reasoning_tokens == (2 if provider == "codex_adapter" else None)


def test_adaptive_effort_limits_and_eligible_history_are_project_scoped(tmp_path, monkeypatch):
    from factory import config

    settings, store, project, router, local, _ = router_fixture(tmp_path, monkeypatch)
    decide = getattr(router, "decide_route", None)
    limits_type = getattr(config, "AdaptiveEffort", None)
    assert decide is not None and limits_type is not None, "Adaptive effort policy is missing"
    settings.router.adaptive_effort["coder"] = limits_type(enabled=True, minimum="low", maximum="medium")
    selected = asyncio.run(decide(project, "coder", payload(["src/factory/security.py"]), input_bound=500))
    assert selected.effort == "medium" and selected.risk == "high" and selected.complexity == "low"
    assert selected.max_output_tokens == settings.router.effort_profiles["medium"].max_output_tokens
    store.log("different-project", "model", model="qwen-local", duration_ms=1)
    store.log(project.id, "model", model="qwen-local", duration_ms=40)
    store.log(project.id, "model_failure", model="qwen-local", elapsed_ms=80)
    options = router.compare_routes(project, "coder", 500)
    assert {option["effort"] for option in options} == {"low", "medium"}
    assert all(option["observed_latency_ms"] == 60 and option["observed_success_rate"] == 0.5
               for option in options)
    assert all(option["model"] == "qwen-local" and option["commercial_microusd"] == 0 for option in options)
    assert not local.requests


def test_model_invocation_records_actual_eligible_options(tmp_path, monkeypatch):
    _, store, project, router, local, _ = router_fixture(tmp_path, monkeypatch)
    asyncio.run(router.infer(project, "coder", "Return the fixture.", payload(["src/app.py"]),
                             {"type": "object"}))
    events = [event for event in store.records(project.id) if event.kind == "routing_decision"]
    assert len(events) == 1, "The actual model invocation must expose its eligible options"
    option, = events[0].data["eligible_options"]
    request, = local.requests
    assert option["model"] == "qwen-local"
    assert option["effort"] == request.effort
    assert option["input_tokens"] > 0
    assert option["output_tokens"] == request.max_output_tokens
    assert option["context_capacity"] > option["input_tokens"]
    assert option["commercial_microusd"] == 0
    assert option["max_retries"] >= 0


def test_alternatives_respect_model_context_and_subscription_limits(tmp_path, monkeypatch):
    settings, _, project, router, _, _ = router_fixture(tmp_path, monkeypatch)
    project.external_models = True
    settings.models.agents["coder"] = "codex-subscription"
    compare = getattr(router, "compare_routes", None)
    assert compare is not None, "The route comparison interface is required"
    project.subscription_call_limit = 1
    assert compare(project, "coder", 500)
    assert compare(project, "coder", 300_000) == []
    project.subscription_call_limit = 0
    assert compare(project, "coder", 500) == []


@pytest.mark.parametrize("allowance", [0, 1])
def test_dispatch_uses_the_same_eligible_options_it_reports(tmp_path, monkeypatch, allowance):
    from factory.models import ProviderError

    settings, store, project, router, _, fallback = router_fixture(tmp_path, monkeypatch)
    project.external_models = True
    project.subscription_call_limit = allowance
    settings.router.routing.allow_commercial_fallback = True
    settings.router.routing.fallback_models["coder"] = "codex-subscription"
    settings.router.routing.max_retries = 0

    class RetryableFailure:
        async def generate(self, request):
            raise ProviderError("Primary failed", retryable=True)

    router.adapters["qwen-local"] = RetryableFailure()
    job = router.infer(project, "coder", "Return the fixture.", payload(["src/app.py"]),
                       {"type": "object"})
    if allowance:
        asyncio.run(job)
        assert len(fallback.requests) == 1
    else:
        with pytest.raises(ProviderError, match="Primary failed"):
            asyncio.run(job)
        assert not fallback.requests
    decision, = [event for event in store.records(project.id) if event.kind == "routing_decision"]
    recorded = [option["model"] for option in decision.data["eligible_options"]]
    assert recorded == (["qwen-local", "codex-subscription"] if allowance else ["qwen-local"])
