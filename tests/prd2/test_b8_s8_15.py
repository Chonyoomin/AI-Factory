import asyncio
import json
import runpy
from pathlib import Path

import pytest

from factory.config import FactoryError
from factory.handoff import RELEASE_ARTIFACT, RELEASE_HANDOFF
from factory.orchestration import Workflow
from factory.persistence import fingerprint
from factory.schemas import Approval, ReleaseApproval
from factory.security import Git


@pytest.fixture
def make_supervised(tmp_path, monkeypatch):
    fixture = runpy.run_path(str(Path(__file__).with_name("test_b1_s1_f2_i08.py")))
    _, store, make = fixture["TRACE"]["make_works"](tmp_path, monkeypatch)
    register = Workflow.register

    def register_supervised(self, *args, **kwargs):
        return register(self, *args, supervised=True, **kwargs)

    monkeypatch.setattr(Workflow, "register", register_supervised)

    def open_project(name):
        flow, adapter, root = make(name, limit=8)
        flow.runner = fixture["AttestedTestRunner"]()
        return flow, adapter, store, root

    return open_project


def decide(flow, state, *, approved=True, revision=None):
    return flow.approve(state.id, Approval(
        gate=state.gate, fingerprint=revision or state.pending_fingerprint,
        actor="fixture-operator", approved=approved,
    ))


def test_supervised_workflow_gates_and_release_receipts(make_supervised):
    assert hasattr(Workflow, "_architecture_approval_value"), "Supervised approval gates are missing"
    flow, adapter, store, root = make_supervised("supervised-flow")
    original = adapter.generate

    async def generate(request):
        response = await original(request)
        if "\n# coder" in request.instructions:
            value = json.loads(response.content)
            if value["changes"] and json.loads(request.prompt)["task"]["task_id"].endswith("T1"):
                value["changes"].extend([
                    {"path": "app/requirements.txt", "content": "# No extra packages\n", "before_sha256": None},
                    {"path": "app/security.yaml", "content": "enabled: true\n", "before_sha256": None},
                    {"path": "app/configs/runtime.yaml", "content": "version: 1\n", "before_sha256": None},
                ])
                return response.model_copy(update={"content": json.dumps(value)})
        return response

    adapter.generate = generate
    name = "supervised-flow"
    gate = asyncio.run(flow.run(name))
    assert gate.gate == "prd"
    for expected, following in (("prd", "architecture"), ("architecture", "plan"), ("plan", "dependency")):
        assert gate.gate == expected
        with pytest.raises(FactoryError, match="active gate"):
            decide(flow, gate, revision="f" * 64)
        assert asyncio.run(flow.run(name)).gate == expected
        if expected == "plan":
            configured = flow.settings.security
            flow.settings.security = configured.model_copy(update={"timeout_seconds": configured.timeout_seconds - 1})
            with pytest.raises(FactoryError, match="current plan"):
                decide(flow, gate)
            assert asyncio.run(flow.run(name)).gate == "plan"
            flow.settings.security = configured
        if expected == "architecture":
            flow.answer(name, f"approve {gate.pending_fingerprint}")
        else:
            decide(flow, gate)
        gate = asyncio.run(flow.run(name))
        assert gate.gate == following

    assert gate.stage == "validation"
    pending = store.artifact(name, f"{flow._task_plan(gate)[gate.task_index].task_id}-profile-operator-review.json")
    assert set(pending["changes"]) == {"app/requirements.txt", "app/security.yaml", "app/configs/runtime.yaml"}
    with pytest.raises(FactoryError, match="active protected-change fingerprint"):
        flow.answer(name, "approve " + "f" * 64)
    assert asyncio.run(flow.run(name)).gate == "dependency"
    assert Git(root).identity()[1] is None
    flow.answer(name, f"approve {gate.pending_fingerprint}")
    for _ in range(2):
        gate = asyncio.run(flow.run(name))
        assert gate.gate == "checkpoint"
        with pytest.raises(FactoryError, match="active gate"):
            decide(flow, gate, revision="f" * 64)
        decide(flow, gate)
    completed = asyncio.run(flow.run(name))
    assert completed.status == "complete", completed.stop_reason
    saved = store.artifact(name, RELEASE_ARTIFACT)
    operator = ReleaseApproval(project_id=name, revision=completed.head, approved=True,
                               evidence_fingerprint=fingerprint(saved), actor="fixture-operator")
    with pytest.raises(FactoryError, match="matching operator approval"):
        flow.handoff_release(name, None)
    with pytest.raises(FactoryError, match="matching operator approval"):
        flow.handoff_release(name, operator.model_copy(update={"revision": "f" * 40}))
    with pytest.raises(FactoryError, match="passing release evaluation"):
        flow.handoff_release(name, operator)
    assert RELEASE_HANDOFF not in store.artifact_names(name)
    evaluated = asyncio.run(flow.evaluate_project_event(name, "release", saved["task_id"]))
    assert evaluated["passed"]
    assert evaluated["deterministic_validation"]
    assert {row["role"] for row in evaluated["independent_verdicts"]} >= {"security_evaluator", "final_evaluator"}
    refs = Git(root).call("show-ref")
    assert flow.handoff_release(name, operator).revision == completed.head
    assert Git(root).call("show-ref") == refs and not Git(root).call("remote").strip()
    events = store.execution_report(name)["events"]
    assert {event["data"].get("gate") for event in events if event["kind"] == "approval_required"} >= {
        "prd", "architecture", "plan", "dependency", "checkpoint", "release",
    }
    assert any(event["kind"] == "release_handoff_verified" and event["data"]["gate"] == "release"
               for event in events)


def test_rejected_and_changed_architecture_cannot_advance(make_supervised):
    assert hasattr(Workflow, "_architecture_approval_value"), "Supervised approval gates are missing"
    flow, _, store, root = make_supervised("supervised-rejection")
    name = "supervised-rejection"
    decide(flow, asyncio.run(flow.run(name)))
    gate = asyncio.run(flow.run(name))
    assert gate.gate == "architecture"
    architecture = store.artifact(name, "architecture.json")
    store.checkpoint(gate, "fixture_changed_architecture", artifacts={
        "architecture.json": {**architecture, "markdown": "Different architecture"},
    })
    with pytest.raises(FactoryError, match="current architecture"):
        decide(flow, gate)
    assert store.get(name).gate == "architecture"
    store.checkpoint(gate, "fixture_restored_architecture", artifacts={"architecture.json": architecture})
    rejected = decide(flow, gate, approved=False)
    assert rejected.status == "blocked" and rejected.gate == "architecture"
    assert asyncio.run(flow.run(name)).status == "blocked"
    assert flow.set_status(name, "resume").gate == "architecture"
    assert Git(root).identity()[1] is None
    events = store.execution_report(name)["events"]
    assert any(event["data"].get("gate") == "architecture" and event["data"].get("approved") is False
               for event in events if event["kind"] == "approval")
