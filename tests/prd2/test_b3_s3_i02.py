import asyncio
import runpy
from pathlib import Path

import pytest

from factory.config import FactoryError
from factory.schemas import Approval
from factory.security import Git

INTEGRATION = runpy.run_path(str(Path(__file__).with_name("test_b2_s2_iss_02_06.py")))
PROJECT = INTEGRATION["PROJECT"]
BENCHMARK = INTEGRATION["BENCHMARK"]


def prepared(tmp_path, monkeypatch):
    opening, store, workspace, _ = INTEGRATION["setup"](tmp_path, monkeypatch, "document")
    for gate in ("prd", "plan"):
        state = asyncio.run(opening().run(PROJECT))
        assert state.gate == gate
        INTEGRATION["decide"](opening, state, approved=True)
    return opening, store, workspace


def test_cancelled_work_requires_explicit_resume_and_releases_its_capacity(tmp_path, monkeypatch):
    opening, store, workspace = prepared(tmp_path, monkeypatch)
    workflow = opening()
    lease = store.reserve_dispatch(PROJECT, "B1-T1", "qwen-local", 1)
    assert lease
    another = tmp_path / "another"
    another.mkdir()
    Git(another).call("init")
    workflow.register("another-project", another, prompt="A separate fixture")
    store.request_control(PROJECT, "cancel")
    assert store.reserve_dispatch(PROJECT, "B1-T2", "another-model", 1) is None
    stopped = asyncio.run(workflow.run(PROJECT))
    assert stopped.status == "cancelled"
    assert not list(workspace.glob("tests/*.py"))
    events = len(store.records(PROJECT))
    assert asyncio.run(opening().run(PROJECT)).status == "cancelled"
    assert len(store.records(PROJECT)) == events
    other = store.reserve_dispatch("another-project", "B1-T1", "qwen-local", 1)
    assert other and other != lease
    store.release_dispatch("another-project", "B1-T1", other)
    resumed = opening().set_status(PROJECT, "resume")
    assert resumed.status == "ready" and resumed.stage == "testing"
    assert store.get("another-project").stage == "intent"
    recorded = asyncio.run(opening().run(PROJECT))
    assert recorded.gate == "checkpoint"
    assert any(row.kind == "control_processed" and row.data["action"] == "cancel"
               for row in store.records(PROJECT))


def test_restart_reconciles_stale_lease_and_keeps_prior_checkpoint(tmp_path, monkeypatch):
    opening, store, _ = prepared(tmp_path, monkeypatch)
    waiting = asyncio.run(opening().run(PROJECT))
    assert waiting.gate == "checkpoint"
    INTEGRATION["decide"](opening, waiting, approved=True)

    class FaultAfterCheckpoint(BENCHMARK["FixtureRunner"]):
        def check(self, workspace):
            assert store.reserve_dispatch(PROJECT, "B1-T2", "qwen-local", 1)
            raise FactoryError("Fixture runner stopped after the first checkpoint")

    interrupted = opening()
    interrupted.runner = FaultAfterCheckpoint()
    blocked = asyncio.run(interrupted.run(PROJECT))
    assert blocked.status == "blocked" and blocked.task_index == 1
    exact_first = store.artifact(PROJECT, "B1-T1-checkpoint.json")
    prior = [row.sequence for row in store.records(PROJECT)
             if "B1-T1-checkpoint.json" in row.data.get("recorded_artifacts", []) or
             row.kind == "file_edit" and row.data.get("task") == "B1-T1"]
    fresh = opening()
    fresh.set_status(PROJECT, "resume")
    next_gate = asyncio.run(fresh.run(PROJECT))
    assert next_gate.gate == "checkpoint" and next_gate.task_index == 1
    assert store.artifact(PROJECT, "B1-T1-checkpoint.json") == exact_first
    assert prior == [row.sequence for row in store.records(PROJECT)
                     if "B1-T1-checkpoint.json" in row.data.get("recorded_artifacts", []) or
                     row.kind == "file_edit" and row.data.get("task") == "B1-T1"]
    assert any(row.kind == "dispatch_capacity_reconciled" and row.data["released"] == 1
               for row in store.records(PROJECT))


def test_cancelled_plan_gate_resumes_waiting_and_still_requires_approval(tmp_path, monkeypatch):
    opening, store, _, _ = INTEGRATION["setup"](tmp_path, monkeypatch, "document")
    flow = opening()
    first = asyncio.run(flow.run(PROJECT))
    assert first.gate == "prd"
    flow.set_status(PROJECT, "cancel")
    with pytest.raises(FactoryError, match="active gate"):
        flow.approve(PROJECT, Approval(gate="prd", fingerprint=first.pending_fingerprint,
                                       approved=True, actor="fixture"))
    restored = opening().set_status(PROJECT, "resume")
    assert restored.status == "waiting" and restored.pending_fingerprint == first.pending_fingerprint
    assert "INGESTION_RECORD.json" not in store.artifact_names(PROJECT)
