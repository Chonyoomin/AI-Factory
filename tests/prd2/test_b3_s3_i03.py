import asyncio
import json
import runpy
from pathlib import Path

import pytest

from factory.agents import ToolSession
from factory.config import FactoryError
from factory.schemas import Approval, ModelResponse, ToolCall, Usage
from factory.security import Workspace
from factory.skills import Skills

RECOVERY = runpy.run_path(str(Path(__file__).with_name("test_b3_s3_i02.py")))
INTEGRATION = RECOVERY["INTEGRATION"]
PROJECT = RECOVERY["PROJECT"]


def reviewer_fixture(tmp_path, monkeypatch, always_block):
    opening, store, _, adapter = INTEGRATION["setup"](tmp_path, monkeypatch, "document")
    original = adapter.generate
    observations = {"reviews": 0, "debugger": 0}

    async def generate(request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        frame = json.loads(request.prompt)
        if role == "reviewer":
            observations["reviews"] += 1
            blocked = always_block or observations["reviews"] == 1
            payload = {
                "approved": not blocked,
                "findings": [{"summary": "Add the public CLI module description", "severity": "high",
                              "evidence": ["The module docstring is absent"], "blocking": True}] if blocked else [],
                "summary": "Implementation review",
            }
            changes = []
        elif role == "debugger":
            if "last_tool_results" not in frame:
                return ModelResponse(content=json.dumps({
                    "summary": "Read the source before producing the correction",
                    "tools": [{"name": "read_file", "path": "app/__main__.py"}],
                }), usage=Usage(input_tokens=100, output_tokens=100))
            observations["debugger"] += 1
            payload = {"summary": "The module description was added"}
            source = frame["last_tool_results"][0]["value"]
            changes = [{"path": "app/__main__.py", "before_sha256": source["sha256"],
                        "content": '"""The synthetic CLI demonstration."""\n' + INTEGRATION["BENCHMARK"]["APP"]}]
        else:
            return await original(request)
        return ModelResponse(content=json.dumps({"summary": role, "payload": payload, "changes": changes}),
                             usage=Usage(input_tokens=100, output_tokens=100))

    adapter.generate = generate
    for gate in ("prd", "plan"):
        pending = asyncio.run(opening().run(PROJECT))
        assert pending.gate == gate
        INTEGRATION["decide"](opening, pending, approved=True)
    return opening, store, observations


def test_review_correction_stops_for_exact_human_checkpoint_approval(tmp_path, monkeypatch):
    opening, store, counts = reviewer_fixture(tmp_path, monkeypatch, False)
    waiting = asyncio.run(opening().run(PROJECT))
    assert waiting.gate == "checkpoint" and waiting.status == "waiting", waiting.stop_reason
    assert counts == {"reviews": 2, "debugger": 1} and waiting.repairs == 1
    assert "B1-T1-checkpoint.json" not in store.artifact_names(PROJECT)
    reopened = opening()
    current = store.get(PROJECT)
    task = reopened._task_plan(current)[current.task_index]
    ws = Workspace(Path(current.workspace), reopened.settings.security)
    reviewer = ToolSession(reopened.settings, store, current, ws, reopened.runner, "reviewer", task,
                           Skills(reopened.settings), True)
    with pytest.raises(FactoryError):
        reviewer.run(ToolCall(name="git_commit"))
    with pytest.raises(FactoryError, match="active gate"):
        reopened.approve(PROJECT, Approval(gate="checkpoint", fingerprint="0" * 64,
                                           approved=True, actor="fixture-operator"))
    current = store.get(PROJECT)
    assert current.status == "waiting" and current.pending_fingerprint == waiting.pending_fingerprint
    assert any(row.kind == "approval_required" and row.data.get("task_state") == "AWAITING_APPROVAL"
               for row in store.records(PROJECT))
    authorized = INTEGRATION["decide"](opening, current, approved=True)
    assert authorized.status == "ready" and authorized.stage == "checkpoint"
    assert any(row.kind == "approval" and row.data.get("task_state") == "APPROVED" and
               row.data["fingerprint"] == waiting.pending_fingerprint for row in store.records(PROJECT))


def test_persistent_review_findings_emit_revision_bound_escalation_once(tmp_path, monkeypatch):
    opening, store, counts = reviewer_fixture(tmp_path, monkeypatch, True)
    stopped = asyncio.run(opening().run(PROJECT))
    assert stopped.status == "blocked" and stopped.repairs == 1
    assert counts == {"reviews": 2, "debugger": 1}
    name = "B1-T1-correction-escalation.json"
    receipt = store.artifact(PROJECT, name)
    assert receipt["state"] == "ESCALATED" and receipt["repairs"] == receipt["limit"] == 1
    assert receipt["revision"] == opening()._revision(stopped)
    assert receipt["cause"] == "review"
    unchanged = asyncio.run(opening().run(PROJECT))
    assert unchanged.repairs == 1 and unchanged.head == stopped.head and unchanged.gate is None
    assert counts == {"reviews": 2, "debugger": 1}
    assert store.artifact(PROJECT, name) == receipt
    assert any(row.kind == "task_transition" and row.data["target"] == "RETRYING"
               for row in store.records(PROJECT))
    assert sum(row.kind == "correction_escalated" for row in store.records(PROJECT)) == 1
