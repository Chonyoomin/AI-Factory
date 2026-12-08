import asyncio
import json
import runpy
from pathlib import Path

import pytest

from factory.persistence import Store


REVIEW = runpy.run_path(str(Path(__file__).with_name("test_b3_s3_i03.py")))
PROJECT = REVIEW["PROJECT"]


def test_reopened_workflow_restores_task_checkpoint_approval_retries_and_position(tmp_path, monkeypatch):
    if not hasattr(Store, "working_memory"):
        pytest.fail("Store does not expose restored working memory", pytrace=False)
    opening, store, counts = REVIEW["reviewer_fixture"](tmp_path, monkeypatch, False)
    initial = asyncio.run(opening().run(PROJECT))
    assert (initial.status, initial.stage, initial.gate) == ("waiting", "checkpoint", "checkpoint")
    assert initial.repairs == 1
    snapshot = store.working_memory(PROJECT)
    assert snapshot.active_task == "B1-T1"
    assert snapshot.last_checkpoint is None
    assert snapshot.stage == "checkpoint" and snapshot.status == "waiting"
    assert snapshot.pending_fingerprint == initial.pending_fingerprint
    assert snapshot.approval is None and snapshot.repair_count == 1

    fresh = opening()
    assert fresh.store.working_memory(PROJECT) == snapshot
    before = dict(counts)
    pending = asyncio.run(fresh.run(PROJECT))
    assert pending.gate == "checkpoint" and pending.pending_fingerprint == snapshot.pending_fingerprint
    assert counts == before
    assert "B1-T1-checkpoint.json" not in store.artifact_names(PROJECT)

    REVIEW["INTEGRATION"]["decide"](opening, pending, approved=True)
    approved = Store(store.home).working_memory(PROJECT)
    assert approved.status == "ready" and approved.approval.approved
    assert approved.approval.fingerprint == snapshot.pending_fingerprint
    assert approved.repair_count == snapshot.repair_count

    adapter = fresh.router.adapters["qwen-local"]
    first_task_adapter = adapter.generate

    async def generate(request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        task = json.loads(request.prompt).get("task") or {}
        if role == "debugger" and task.get("task_id") == "B1-T2":
            return await type(adapter).generate(adapter, request)
        return await first_task_adapter(request)

    adapter.generate = generate
    advanced = asyncio.run(opening().run(PROJECT))
    completed = store.artifact(PROJECT, "B1-T1-checkpoint.json")
    second = Store(store.home).working_memory(PROJECT)
    assert advanced.task_index == 1 and advanced.gate == "checkpoint", advanced.stop_reason
    assert second.active_task == "B1-T2" and second.last_checkpoint == completed["commit"]
    assert second.pending_fingerprint == advanced.pending_fingerprint and second.approval is None
    assert asyncio.run(opening().run(PROJECT)).head == completed["commit"]
    assert store.artifact(PROJECT, "B1-T1-checkpoint.json") == completed
    assert "B1-T2-checkpoint.json" not in store.artifact_names(PROJECT)
