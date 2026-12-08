import asyncio
import json
import runpy
from pathlib import Path

import pytest

from factory import execution
from factory.config import AdaptiveEffort, FactoryError, Settings
from factory.orchestration import Workflow
from factory.persistence import Project, Store
from factory.schemas import AgentTask, ModelResponse, Usage
from factory.security import Workspace


ROOT = Path(__file__).resolve().parents[2]
PROJECT = "recovery-fixture"
ORDER = ["deterministic", "local_qwen", "higher_local_effort", "codex_diagnosis", "claude_intervention", "human"]


def failure(kind, **evidence):
    if not hasattr(execution, "RecoverableFailure"):
        pytest.fail("The failure recovery policy is missing", pytrace=False)
    return execution.RecoverableFailure(kind, "synthetic failure evidence", **evidence)


@pytest.mark.parametrize(("kind", "action"), [
    ("insufficient_reasoning", "review_reasoning"),
    ("missing_context", "retrieve_context"),
    ("truncated_output", "compact_output"),
    ("invalid_schema", "repair_schema"),
    ("implementation_defect", "correct_implementation"),
    ("tool_failure", "repair_tool_use"),
    ("infrastructure_failure", "restore_infrastructure"),
    ("missing_capability", "verify_capability"),
    ("unresolved_requirement", "clarify_requirement"),
])
def test_distinct_failure_classifications_preserve_evidence(kind, action):
    incident = failure(kind)
    assert incident.evidence.kind == kind
    assert incident.evidence.action == action
    assert incident.evidence.detail == "synthetic failure evidence"


def make_flow(tmp_path, monkeypatch, *, external_models=True, on_attempt=None):
    monkeypatch.setenv("LOCAL_MODEL_ID", "routing-fixture")
    monkeypatch.setenv("LOCAL_CONTEXT_TOKENS", "32768")
    settings = Settings(ROOT, subscriptions=True)
    settings.models.agents["coder"] = "qwen-local"
    settings.router.adaptive_effort["coder"] = AdaptiveEffort(enabled=True, minimum="low", maximum="high")
    root = tmp_path / "project"
    root.mkdir()
    task = AgentTask(task_id="fixture-task", requirement_ids=["R1"], agent_id="coder", objective="Add behavior",
                     dependencies=[], allowed_paths=["src/example.py"], acceptance_criteria=["Behavior is available"],
                     validation_commands=[settings.security.commands["pytest"].argv], retry_limit=1)
    project = Project(id=PROJECT, workspace=str(root), branch="fixture", head=None, stage="coding",
                      budget_microusd=0, external_models=external_models, subscription_mode=True,
                      subscription_call_limit=10, candidate=True)
    store = Store(tmp_path / "state")
    store.register(project, {})
    observed = []

    class FixtureWorkflow(Workflow):
        def _task_plan(self, project):
            return [task]

        def _assert_snapshot(self, project, workspace):
            assert workspace.snapshot() == project.inventory

        async def _task_step(self, project, workspace):
            assert project.stage == "coding"
            project.status = "paused"
            self.store.checkpoint(project, "fixture_work_resumed")

        async def _attempt_recovery(self, project, task, workspace, state, step):
            observed.append(step)
            return on_attempt(self, step) if on_attempt else False

    return FixtureWorkflow(settings, store), project, task, observed


def start(flow, project, task, incident):
    begin = getattr(flow, "_begin_recovery", None)
    assert begin is not None, "Workflow must persist recoverable failures before dispatch"
    assert begin(project, task, incident)


def test_recovery_walks_the_authorized_escalation_order_once(tmp_path, monkeypatch):
    flow, project, task, observed = make_flow(tmp_path, monkeypatch)
    start(flow, project, task, failure("insufficient_reasoning", reasoning_justification="Proof missed a precondition"))
    stopped = asyncio.run(flow.run(PROJECT))
    assert stopped.status == "blocked" and stopped.stage == "recovery"
    assert observed == ORDER[:-1]
    events = flow.store.records(PROJECT)
    assert [e.data["step"] for e in events if e.kind == "recovery_started"] == ORDER
    assert stopped.gate is None and stopped.head is None
    flow.set_status(PROJECT, "resume")
    assert asyncio.run(flow.run(PROJECT)).status == "blocked"
    assert observed == ORDER[:-1]


def test_supervisory_recovery_requires_authorization(tmp_path, monkeypatch):
    flow, project, task, observed = make_flow(tmp_path, monkeypatch, external_models=False)
    start(flow, project, task, failure("insufficient_reasoning", reasoning_justification="Proof missed a precondition"))
    assert asyncio.run(flow.run(PROJECT)).status == "blocked"
    assert observed == ORDER[:3]
    skips = [e.data["step"] for e in flow.store.records(PROJECT) if e.kind == "recovery_skipped"]
    assert skips == ["codex_diagnosis", "claude_intervention"]


def test_success_stops_escalation_and_returns_to_the_unapproved_phase(tmp_path, monkeypatch):
    flow, project, task, observed = make_flow(tmp_path, monkeypatch, on_attempt=lambda _, step: step == "local_qwen")
    start(flow, project, task, failure("invalid_schema"))
    current = asyncio.run(flow.run(PROJECT))
    assert current.stage == "coding" and current.status == "paused"
    assert observed == ["deterministic", "local_qwen"]
    assert current.head is None and current.gate is None
    assert not any(e.kind == "approval" for e in flow.store.records(PROJECT))


def test_restart_and_explicit_resume_preserve_attempts_and_cancellation(tmp_path, monkeypatch):
    def interrupt(flow, step):
        if step == "deterministic":
            raise RuntimeError("runner stopped after its durable attempt reservation")
        if step == "local_qwen":
            flow.store.request_control(PROJECT, "cancel")
        return False

    flow, project, task, observed = make_flow(tmp_path, monkeypatch, on_attempt=interrupt)
    start(flow, project, task, failure("insufficient_reasoning", reasoning_justification="Proof missed a precondition"))
    with pytest.raises(RuntimeError, match="durable attempt"):
        asyncio.run(flow.run(PROJECT))
    reopened = type(flow)(flow.settings, Store(flow.store.home))
    assert asyncio.run(reopened.run(PROJECT)).status == "cancelled"
    assert observed == ORDER[:2]
    assert asyncio.run(reopened.run(PROJECT)).status == "cancelled"
    assert observed == ORDER[:2]
    reopened.set_status(PROJECT, "resume")
    assert asyncio.run(reopened.run(PROJECT)).status == "blocked"
    assert observed == ORDER[:-1]
    attempts = [row.data["step"] for row in reopened.store.records(PROJECT) if row.kind == "recovery_started"]
    assert attempts == ORDER


def test_escalation_requires_justified_effort_and_identified_context(tmp_path, monkeypatch):
    flow, project, task, _ = make_flow(tmp_path, monkeypatch)
    route = getattr(flow, "_recovery_route", None)
    assert route is not None, "Recovery routing must obey the approved token policy"
    assert route(project, task, failure("insufficient_reasoning").evidence, "higher_local_effort") is None
    evidence = failure("insufficient_reasoning", reasoning_justification="Unproven branch").evidence
    choice = route(project, task, evidence, "higher_local_effort")
    assert choice.effort == "high" and choice.model == "qwen-local"
    flow.settings.router.adaptive_effort["coder"].enabled = False
    assert route(project, task, evidence, "higher_local_effort") is None
    infrastructure = failure("infrastructure_failure").evidence
    assert route(project, task, infrastructure, "local_qwen") is None
    assert route(project, task, infrastructure, "higher_local_effort") is None

    ws = Workspace(Path(project.workspace), flow.settings.security)
    gather = flow._recovery_context
    assert gather(ws, task, failure("missing_context").evidence, 512) == {}
    path = Path(project.workspace) / "src/example.py"
    path.parent.mkdir()
    path.write_text("useful result\n")
    identified = failure("missing_context", missing_context=["src/example.py", "src/private.py"]).evidence
    assert gather(ws, task, identified, 512) == {"src/example.py": "useful result\n"}
    assert gather(ws, task, identified, 4) == {}


def test_model_failure_recovers_through_normal_validation_and_approval(tmp_path, monkeypatch):
    incident = failure("truncated_output")
    integration = runpy.run_path(str(Path(__file__).with_name("test_b2_s2_iss_02_06.py")))
    opening, store, _, adapter = integration["setup"](tmp_path, monkeypatch, "document")
    project_id = integration["PROJECT"]
    original = adapter.generate
    observed = []

    async def generate(request):
        role = request.instructions.split("\n# ", 1)[1].splitlines()[0]
        if role == "coder":
            observed.append((request.effort, request.max_output_tokens))
            if len(observed) == 1:
                raise incident
        if role == "integrator":
            return ModelResponse(content=json.dumps({"summary": "Integration checked", "payload": {
                "approved": True, "findings": [], "summary": "Integration checked",
            }}), usage=Usage(input_tokens=100, output_tokens=100))
        if role == "documentation":
            return ModelResponse(content=json.dumps({"summary": "Documented", "payload": {
                "markdown": "The synthetic help command is available.",
            }}), usage=Usage(input_tokens=100, output_tokens=100))
        return await original(request)

    adapter.generate = generate
    for expected in ("prd", "plan"):
        waiting = asyncio.run(opening().run(project_id))
        assert waiting.gate == expected, waiting.stop_reason
        integration["decide"](opening, waiting, approved=True)
    current = store.get(project_id)
    current.candidate = True
    store.checkpoint(current, "fixture_candidate_enabled")
    waiting = asyncio.run(opening().run(project_id))
    assert (waiting.status, waiting.gate, waiting.head) == ("waiting", "checkpoint", None), waiting.stop_reason
    assert len(observed) == 2 and observed[0] == observed[1]
    kinds = store.records(project_id)
    assert [row.data["step"] for row in kinds if row.kind == "recovery_started"] == ORDER[:2]
    assert [row.data["step"] for row in kinds if row.kind == "recovery_succeeded"] == ["local_qwen"]
    assert "B1-T1-checkpoint.json" not in store.artifact_names(project_id)
