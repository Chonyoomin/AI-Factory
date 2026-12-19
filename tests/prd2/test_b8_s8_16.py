import asyncio
import runpy
from pathlib import Path

import pytest

from factory.config import FactoryError
from factory.orchestration import Workflow
from factory.schemas import Approval, FileChange
from factory.security import Git, Workspace


@pytest.fixture
def admitted(tmp_path, monkeypatch):
    trace = runpy.run_path(str(Path(__file__).with_name("test_b1_s1_f2_i07.py")))
    _, store, make = trace["make_works"](tmp_path, monkeypatch)
    flow, _, root = make("autonomous-fixture", limit=8)
    name = "autonomous-fixture"
    return flow, store, root, name


def approve(flow, state, *, decision=True, exact=None):
    return flow.approve(state.id, Approval(
        gate=state.gate, fingerprint=exact or state.pending_fingerprint,
        actor="fixture-operator", approved=decision,
    ))


def plan(flow, name):
    for gate in ("prd", "plan"):
        pending = asyncio.run(flow.run(name))
        assert pending.gate == gate
        approve(flow, pending)
    return flow._task_plan(flow.store.get(name))[0]


def test_autonomous_admission_and_bounded_checkpoint(admitted):
    assert hasattr(Workflow, "run_autonomous"), "Bounded autonomous execution is missing"
    flow, store, root, name = admitted
    with pytest.raises(FactoryError):
        asyncio.run(flow.run_autonomous(name, "unapproved"))
    first = plan(flow, name)
    with pytest.raises(FactoryError, match="approved current task"):
        asyncio.run(flow.run_autonomous(name, "unapproved"))
    result = asyncio.run(flow.run_autonomous(name, first.task_id))
    assert result.gate == "checkpoint" and result.autonomous
    assert Git(root).identity()[1] is None
    approve(flow, result)
    complete = asyncio.run(flow.run_autonomous(name, first.task_id))
    assert complete.task_index == 1 and complete.stage == "testing"
    assert Git(root).identity()[1] == complete.head
    assert not (root / "tests/test_version.py").exists()
    events = store.execution_report(name)["events"]
    assert any(event["kind"] == "autonomous_denied" for event in events)
    assert any(event["kind"] == "autonomous_task_admitted" and event["data"]["monitoring_enabled"] is False
               for event in events)


def test_autonomous_exception_gates_do_not_extend_authority(admitted):
    assert hasattr(Workflow, "request_autonomous_exception"), "Bounded autonomous execution is missing"
    flow, store, root, name = admitted
    first = plan(flow, name)
    initial = store.get(name)
    security = flow.settings.security
    for category in (
        "requirements_change", "architecture_deviation", "privileged_operation",
        "security_policy", "budget_increase", "release",
    ):
        gate = flow.request_autonomous_exception(name, first.task_id, category, "Operator review fixture")
        assert gate.gate == "autonomous-exception" and gate.status == "waiting"
        with pytest.raises(FactoryError):
            asyncio.run(flow.run_autonomous(name, first.task_id))
        with pytest.raises(FactoryError, match="active autonomous exception"):
            approve(flow, gate, exact="a" * 64)
        if category == "architecture_deviation":
            rejected = approve(flow, gate, decision=False)
            assert rejected.status == "blocked"
            gate = flow.set_status(name, "resume")
            assert gate.gate == "autonomous-exception"
        result = approve(flow, gate)
        assert result.status == "ready" and result.gate is None
        assert result.stage == initial.stage and result.task_index == initial.task_index
        assert result.budget_microusd == initial.budget_microusd and result.external_models == initial.external_models
    assert flow.settings.security == security
    workspace = Workspace(root, security)
    with pytest.raises(FactoryError, match="outside the role or task scope"):
        flow._check_changes(result, first, workspace, "coder", [
            FileChange(path="README.md", content="Unapproved", before_sha256=None),
        ])
    assert Git(root).identity()[1] is None
    data = [event["data"] for event in store.execution_report(name)["events"]
            if event["kind"] == "autonomous_exception_decided"]
    assert {item["category"] for item in data if item["approved"]} == {
        "requirements_change", "architecture_deviation", "privileged_operation",
        "security_policy", "budget_increase", "release",
    }
    assert any(not item["approved"] for item in data)


def test_autonomous_respects_durable_budget_denial(admitted):
    assert hasattr(Workflow, "run_autonomous"), "Bounded autonomous execution is missing"
    flow, store, root, name = admitted
    first = plan(flow, name)
    store.set_budget_limit("project", name, "tokens", 0)
    state = asyncio.run(flow.run_autonomous(name, first.task_id))
    assert state.status == "paused" and state.stage == "testing"
    assert not (root / "tests/test_help.py").exists()
    events = store.execution_report(name)["events"]
    assert any(event["kind"] == "budget_exhausted" for event in events)
    assert Git(root).identity()[1] is None
