import asyncio
import json
import runpy
from datetime import UTC, datetime
from pathlib import Path

import pytest

from factory.cli import main
from factory.config import Settings
from factory.models import ProviderError
from factory.orchestration import Workflow
from factory.persistence import Store
from factory.schemas import BudgetContext, ModelRequest, ModelResponse, Usage
from factory.security import Git

ROOT = Path(__file__).resolve().parents[2]


def test_inference_keeps_partial_usage_and_actual_cost_separate(tmp_path, monkeypatch):
    assert hasattr(Store, "execution_report"), "Structured execution report is missing"
    settings = Settings(ROOT)
    spec = settings.models.models["claude"].model_copy(
        update={"model": "fixture-model", "input_microusd_per_token": 2, "output_microusd_per_token": 3},
    )
    settings.models.models["claude"] = spec
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    Git(workspace).call("init")
    store = Store(tmp_path / "state")
    flow = Workflow(settings, store)
    project = flow.register("metrics", workspace, prompt="Fixture", external_models=True,
                            budget_microusd=1000)
    secret = "example-control-value"
    monkeypatch.setenv("FIXTURE_CONTROL_TOKEN", secret)
    observations = iter((
        Usage(input_tokens=3, output_tokens=2, reasoning_tokens=1, cached_tokens=0,
              actual_cost_microusd=7),
        Usage(output_tokens=1),
        None,
    ))

    class Adapter:
        async def generate(self, request):
            usage = next(observations)
            if usage is None:
                raise ProviderError("fixture provider unavailable")
            return ModelResponse(content="{}", usage=usage,
                                 effective_controls={"reasoning": "low", "metadata": {"authorization": secret}})

    flow.router.adapters["claude"] = Adapter()
    request = ModelRequest(instructions="fixture", prompt="do not log this prompt", schema_={},
                           effort="low", max_output_tokens=8)

    async def invoke(index):
        context = BudgetContext(project=project.id, agent="coder", task="T1", request=f"call-{index}")
        await flow.router._budgeted_generate(project, context, "claude", request, input_bound=8, timeout=2)

    asyncio.run(invoke(1))
    usage = store.execution_report(project.id)["inference"]
    assert usage["totals"] == {
        "input_tokens": 3, "output_tokens": 2, "reasoning_tokens": 1, "cached_tokens": 0,
        "estimated_cost_microusd": 12, "actual_cost_microusd": 7,
    }
    asyncio.run(invoke(2))
    report = store.execution_report(project.id)
    assert report["inference"]["totals"]["output_tokens"] == 3
    assert report["inference"]["totals"]["input_tokens"] is None
    assert report["inference"]["reported_counts"]["actual_cost_microusd"] == 1
    with pytest.raises(ProviderError, match="fixture provider unavailable"):
        asyncio.run(invoke(3))
    report = Store(store.home).execution_report(project.id)
    assert report["inference"]["attempts"] == 3
    assert all(value is None for value in report["inference"]["totals"].values())
    calls = [event["data"] for event in report["events"] if event["kind"] == "routing_dispatch"]
    assert [call["outcome"] for call in calls] == ["succeeded", "succeeded", "failed"]
    assert calls[0]["model_id"] == "fixture-model"
    assert calls[0]["model_config"]["provider"] == "anthropic"
    assert calls[0]["requested_settings"]["effort"] == "low"
    assert calls[0]["effective_settings"]["reasoning"] == "low"
    assert all(call["duration_ms"] >= 0 and call["task"] == "T1" for call in calls)
    assert secret not in json.dumps(report) and request.prompt not in json.dumps(report)


def test_workflow_and_cli_expose_structured_execution(tmp_path, monkeypatch, capsys):
    assert hasattr(Store, "execution_report"), "Structured execution report is missing"
    trace = runpy.run_path(str(Path(__file__).with_name("test_b1_s1_f2_i07.py")))
    _, store, make = trace["make_works"](tmp_path, monkeypatch)
    workflow, adapter, _ = make("telemetry", limit=8)
    original = adapter.generate

    async def generate(request):
        response = await original(request)
        if "\n# reviewer" in request.instructions:
            envelope = json.loads(response.content)
            envelope["payload"]["findings"] = [{
                "severity": "low", "blocking": False, "summary": "A sample review observation",
                "evidence": ["Fixture finding"],
            }]
            response = response.model_copy(update={"content": json.dumps(envelope)})
        return response

    monkeypatch.setattr(adapter, "generate", generate)
    project, _ = trace["continue_with_approvals"](workflow, "telemetry")
    assert project.status == "complete", project.stop_reason
    blocked, _, _ = make("limited-telemetry", limit=0)
    denied = asyncio.run(blocked.run("limited-telemetry"))
    assert denied.status == "blocked"
    assert any(event["kind"] == "escalation" for event in store.execution_report(denied.id)["events"])

    assert main(["--config-root", str(ROOT), "--state", str(store.home), "--subscriptions", "report", project.id]) == 0
    report = json.loads(capsys.readouterr().out)
    events = report["execution"]
    assert {"agent", "agent_outcome", "model", "skill", "tool", "validation", "review", "evaluated"} <= {
        item["kind"] for item in events
    }
    assert any(event["data"]["revision"] for event in events if event["kind"] == "skill")
    assert any(event["data"].get("findings") for event in events if event["kind"] == "review")
    assert all(event["data"].get("passed") is not None for event in events if event["kind"] == "evaluated")
    execution = store.execution_report(project.id)
    assert execution["events"] == events
    model_calls = [event for event in events if event["kind"] == "routing_dispatch" and "duration_ms" in event["data"]]
    assert execution["inference"]["attempts"] == len(model_calls)
    readiness = store.artifact(project.id, "RUN_READINESS.json")
    assert readiness["inference"]["usage"] == execution["inference"]


def test_legacy_logs_and_nested_credentials_are_safe(tmp_path):
    assert hasattr(Store, "execution_report"), "Structured execution report is missing"
    settings = Settings(ROOT)
    store = Store(tmp_path / "state")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    Git(workspace).call("init")
    project = Workflow(settings, store).register("history", workspace, prompt="Historic audit")
    secret = "example-audit-value"
    command = ["tool", "--token", "--password", secret, "--api-key=" + secret]
    legacy = {
        "usage": {"input_tokens": 5}, "controls": {"Authorization": secret}, "agent": "coder",
        "command": command,
    }
    with store.connect() as connection:
        connection.execute(
            "INSERT INTO audit(project,time,kind,value) VALUES (?,?,?,?)",
            (project.id, datetime.now(UTC).isoformat(), "model", json.dumps(legacy)),
        )
    store.log(project.id, "tool", command=command, details={"access_token": {"value": secret}})
    report = store.execution_report(project.id)
    assert report["inference"]["attempts"] == 1
    assert report["inference"]["totals"]["input_tokens"] == 5
    assert report["inference"]["totals"]["actual_cost_microusd"] is None
    assert secret not in json.dumps(report)
    masked = ["tool", "--token", "--password", "[REDACTED]", "--api-key=[REDACTED]"]
    assert [event["data"]["command"] for event in report["events"] if "command" in event["data"]] == [masked, masked]
    with store.connect() as connection:
        saved = connection.execute("SELECT value FROM audit WHERE kind='tool'").fetchone()[0]
    assert secret not in saved and "[REDACTED]" in saved
