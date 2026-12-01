import asyncio
import json
from pathlib import Path

import pytest

import factory.subscriptions as subscriptions
from factory.config import FactoryError, Settings
from factory.models import ProviderError, Router
from factory.persistence import Project, Store
from factory.schemas import ModelRequest, ModelResponse, Usage

ROOT = Path(__file__).resolve().parents[2]


def test_subscription_profile_selects_native_logins():
    api = Settings(ROOT)
    subscription = Settings(ROOT, subscriptions=True)
    assert api.models.agents["prd"] == "claude"
    assert api.models.agents["reviewer"] == "codex"
    assert subscription.models.agents["prd"] == "claude-subscription"
    assert subscription.models.agents["reviewer"] == "codex-subscription"
    assert subscription.models.agents["coder"] == "qwen-local"


def test_subscriptions_drop_credentials_and_detect_native_actions(monkeypatch):
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.setenv(name, "synthetic-secret")
        assert name not in subscriptions.cli_env()
    events = subscriptions.CodexEvents()
    events(
        b'{"type":"item.completed","item":{"type":"error","message":"Code Mode is unavailable '
        b'because code-mode host is disabled. Code mode will fail closed; install the host."}}'
    )
    with pytest.raises(ProviderError, match="unexpected native tool"):
        events(b'{"type":"item.started","item":{"type":"command_execution"}}')


def test_subscription_call_budget_is_durable_and_requires_egress_opt_in(tmp_path):
    settings = Settings(ROOT, subscriptions=True)
    store = Store(tmp_path)
    project = Project(
        id="fixture",
        workspace="fixture",
        branch="fixture",
        head=None,
        stage="prd",
        budget_microusd=0,
        subscription_call_limit=1,
        subscription_mode=True,
    )
    calls = []

    class Adapter:
        async def generate(self, request):
            calls.append(request)
            return ModelResponse(content="{}", usage=Usage(input_tokens=20, output_tokens=10))

    def request():
        return asyncio.run(
            Router(settings, Store(tmp_path), {"claude-subscription": Adapter()}).infer(
                project, "prd", "Validate", {}, {"type": "object"}
            )
        )

    with pytest.raises(FactoryError, match="opt-in"):
        request()
    assert calls == []
    project.external_models = True
    assert request().content == "{}"
    with pytest.raises(FactoryError, match="call allowance exhausted"):
        request()
    assert len(calls) == 1
    assert store.subscription_calls(project.id) == {"claude-subscription": 1}
    assert store.spent(project.id) == 0


def test_router_fits_output_to_remaining_context(tmp_path, monkeypatch):
    settings = Settings(ROOT, subscriptions=True)
    monkeypatch.setenv("CODEX_SUBSCRIPTION_CONTEXT_TOKENS", "14000")
    project = Project(
        id="fixture",
        workspace="fixture",
        branch="fixture",
        head=None,
        stage="planning",
        budget_microusd=0,
        subscription_call_limit=1,
        subscription_mode=True,
        external_models=True,
    )

    class Adapter:
        async def generate(self, request):
            assert 0 < request.max_output_tokens < 2000
            return ModelResponse(content="{}", usage=Usage(input_tokens=20, output_tokens=10))

    result = asyncio.run(
        Router(settings, Store(tmp_path), {"codex-subscription": Adapter()}).infer(
            project, "planner", "Plan", {}, {"type": "object"}
        )
    )
    assert result.content == "{}"


@pytest.mark.parametrize("name", ["claude-subscription", "codex-subscription"])
def test_subscription_adapter_parses_structured_cli_results(name, monkeypatch):
    settings = Settings(ROOT, subscriptions=True)
    spec = settings.models.models[name]
    adapter = subscriptions.SubscriptionAdapter(spec)

    async def fake_run(executable, args, cwd, **kwargs):
        assert not (cwd / ".git").exists()
        if args == ["auth", "status"]:
            return 0, b'{"loggedIn":true,"authMethod":"claude.ai","apiProvider":"firstParty"}', b""
        if args == ["login", "status"]:
            return 0, b"", b"Logged in using ChatGPT"
        assert kwargs["payload"] == "Synthesize"
        if executable == "claude":
            assert "--tools=" in args and "--safe-mode" in args
            assert kwargs["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "1024"
            return (
                0,
                (
                    b'{"type":"result","subtype":"success","is_error":false,'
                    b'"structured_output":{"value":"ok"},'
                    b'"usage":{"input_tokens":17,"output_tokens":8,"cache_read_input_tokens":4}}'
                ),
                b"",
            )
        assert "read-only" in args and "shell_tool" in args and "--ignore-user-config" in args
        event = kwargs["event"]
        event(
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": json.dumps({"value": "ok"})},
                }
            ).encode()
        )
        event(b'{"type":"turn.completed","usage":{"input_tokens":21,"output_tokens":8}}')
        return 0, b"", b""

    monkeypatch.setattr(subscriptions, "run_cli", fake_run)
    result = asyncio.run(
        adapter.generate(
            ModelRequest(
                instructions="Produce JSON.",
                prompt="Synthesize",
                schema_={"type": "object"},
                effort="low",
                max_output_tokens=1024,
            )
        )
    )
    assert result.usage.input_tokens == 21
    assert result.usage.output_tokens == 8
    assert result.effective_controls["billing"] == "subscription"


@pytest.mark.parametrize(
    ("name", "output"),
    [
        ("codex-subscription", b"Logged in using API key"),
        (
            "claude-subscription",
            b'{"loggedIn":true,"authMethod":"apiKey","apiProvider":"firstParty"}',
        ),
    ],
)
def test_subscription_adapter_rejects_usage_billed_login(name, output, monkeypatch):
    settings = Settings(ROOT, subscriptions=True)
    adapter = subscriptions.SubscriptionAdapter(settings.models.models[name])

    async def api_login(*args):
        return 0, output, b""

    monkeypatch.setattr(subscriptions, "run_cli", api_login)
    with pytest.raises(FactoryError, match="subscription account"):
        asyncio.run(adapter.health())
