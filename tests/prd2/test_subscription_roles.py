import asyncio
import json
from pathlib import Path

import pytest

from factory import subscriptions
from factory.cli import main
from factory.config import AGENT_IDS, FactoryError, Settings
from factory.models import Router
from factory.persistence import Project, Store
from factory.schemas import ModelRequest


ROOT = Path(__file__).resolve().parents[2]


def test_role_assignments_discoverable(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("CLAUDE_SUBSCRIPTION_MODEL_ID", raising=False)
    monkeypatch.delenv("CODEX_SUBSCRIPTION_MODEL_ID", raising=False)
    assert main(["--config-root", str(ROOT), "--state", str(tmp_path), "--subscriptions", "agents", "list"]) == 0
    agents = json.loads(capsys.readouterr().out)
    assert set(agents) == set(AGENT_IDS)
    assert all("subscription_models" in item for item in agents.values()), "Role subscription assignments are missing"
    for item in agents.values():
        assert set(item["subscription_models"]) == {"claude-subscription", "codex-subscription"}
        assert all(info["model"] != "default" and info["effort"] == item["effort"]
                   for info in item["subscription_models"].values())
    assert agents["reviewer"]["subscription_models"]["claude-subscription"] == {"model": "opus", "effort": "high"}
    assert agents["documentation"]["subscription_models"]["codex-subscription"] == {"model": "gpt-6-luna", "effort": "low"}


def test_select_either_subscription_for_all_roles(monkeypatch):
    for provider in ("claude", "codex"):
        monkeypatch.setenv("FACTORY_SUBSCRIPTION_PROVIDER", provider)
        settings = Settings(ROOT, subscriptions=True)
        assert set(settings.models.agents.values()) == {f"{provider}-subscription"}, "All-role subscription selection is missing"
        assert Settings(ROOT).models.agents["coder"] == "qwen-local"
    monkeypatch.setenv("FACTORY_SUBSCRIPTION_PROVIDER", "hybrid")
    assert Settings(ROOT, subscriptions=True).models.agents["coder"] == "qwen-local"
    monkeypatch.setenv("FACTORY_SUBSCRIPTION_PROVIDER", "invalid")
    with pytest.raises(FactoryError, match="FACTORY_SUBSCRIPTION_PROVIDER"):
        Settings(ROOT, subscriptions=True)


@pytest.mark.parametrize(("provider", "role", "model", "effort"), [
    ("claude", "reviewer", "opus", "high"),
    ("codex", "coder", "gpt-6.2-sol", "medium"),
])
def test_native_model_effort_and_audit(tmp_path, monkeypatch, provider, role, model, effort):
    monkeypatch.delenv("CLAUDE_SUBSCRIPTION_MODEL_ID", raising=False)
    monkeypatch.delenv("CODEX_SUBSCRIPTION_MODEL_ID", raising=False)
    assert "agent" in ModelRequest.model_fields, "Native role identity is missing from inference requests"
    settings = Settings(ROOT, subscriptions=True)
    key = f"{provider}-subscription"
    profile = settings.models.models[key]
    seen = []

    async def fake_run(executable, args, cwd, **kwargs):
        if args == ["auth", "status"]:
            return 0, b'{"loggedIn":true,"authMethod":"claude.ai","apiProvider":"firstParty"}', b""
        if args == ["login", "status"]:
            return 0, b"", b"Logged in using ChatGPT"
        seen.append(args)
        assert args[args.index("--model") + 1] == model
        if provider == "claude":
            assert args[args.index("--effort") + 1] == effort
            assert "--tools=" in args
            return 0, b'{"type":"result","subtype":"success","structured_output":{},"usage":{"input_tokens":20,"output_tokens":10}}', b""
        assert f'model_reasoning_effort="{effort}"' in args and "read-only" in args
        kwargs["event"](b'{"type":"item.completed","item":{"type":"agent_message","text":"{}"}}')
        kwargs["event"](b'{"type":"turn.completed","usage":{"input_tokens":20,"output_tokens":10}}')
        return 0, b"", b""

    monkeypatch.setattr(subscriptions, "run_cli", fake_run)
    project = Project(id="test", workspace="test", branch="test", head=None, stage="prd", budget_microusd=0,
                      external_models=True, subscription_mode=True, subscription_call_limit=1)
    store = Store(tmp_path)
    result = asyncio.run(Router(settings, store, {key: subscriptions.SubscriptionAdapter(profile)}).infer(
        project, role, "Return JSON", {}, {"type": "object"}, model_override=key))
    assert len(seen) == 1 and result.effective_controls["model_id"] == model
    assert result.effective_controls["reasoning"] == effort
    assert store.subscription_calls(project.id) == {key: 1} and store.spent(project.id) == 0
    logs = [r.data for r in store.records(project.id) if r.kind in {"model", "routing_dispatch"}]
    assert all(r["model_id"] == model for r in logs if "model_id" in r)
    assert any(r.get("model_id") == model for r in logs)
