import asyncio
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.orchestration import EVALUATORS, Workflow
from factory.persistence import Project, Store, fingerprint
from factory.schemas import AgentResult, AgentTask, Approval, Plan
from factory.security import Git, Workspace


@pytest.fixture
def case(tmp_path):
    settings = Settings(Path(__file__).resolve().parents[2])
    root = (tmp_path / "candidate").resolve()
    root.mkdir()
    git = Git(root)
    git.call("init", "-b", "candidate")
    (root / "src").mkdir()
    (root / "src/shared.py").write_text("def response(value):\n    return 'ok' if value > 0 else 'ok'\n", encoding="utf-8")
    git.call("add", "src/shared.py")
    git.call("commit", "-m", "Fixture baseline")
    branch, head = git.identity()
    ws = Workspace(root, settings.security)
    store = Store(tmp_path / "state")
    project = Project(id="refactor-fixture", workspace=str(root), branch=branch, head=head, stage="testing",
                      candidate=True, budget_microusd=0, inventory=ws.snapshot(), baseline=ws.snapshot())
    flow = Workflow(settings, store)
    key = "T-ARCH-architecture-assessment.json"
    store.register(project, {key: {"task_id": "T-ARCH", "commit": head, "outcome": "proposed",
                                  "evidence": ["T-ARCH-checkpoint.json"],
                                  "assessment": {"decisions": ["Extract a shared interface"], "review": "Duplication"}},
                             "T-ARCH-checkpoint.json": {"commit": head}})
    return flow, project, ws, key


def propose(case, paths=None):
    flow, project, _, key = case
    return flow.propose_refactor_issue(project.id, key, 0, requirement_ids=["S5-9"],
                                      allowed_paths=paths or ["src/shared.py", "tests/test_shared.py"],
                                      dependencies=["T-ARCH"], acceptance_criteria=["Preserve public responses"])


def test_architecture_finding_retains_provenance_and_scope(case):
    assert hasattr(Workflow, "propose_refactor_issue"), "Architecture finding handoff is missing"
    flow, project, _, key = case
    result = propose(case)
    assert flow.store.artifact(project.id, result["artifact"])["assessment"] == key
    assert result["finding"] == "Extract a shared interface"
    assert result["status"] == "pending_operator_review"
    assert result["dependencies"] == ["T-ARCH"]
    assert result["allowed_paths"] == ["src/shared.py", "tests/test_shared.py"]
    assert result["acceptance_criteria"] == ["Preserve public responses"]
    assert "T-ARCH-checkpoint.json" in result["evidence"]


def test_unapproved_issue_cannot_dispatch_planner_or_coder(case):
    assert hasattr(Workflow, "plan_refactor_issue"), "Approved refactor planner handoff is missing"
    flow, project, _, _ = case
    proposed = propose(case)
    with pytest.raises(FactoryError, match="approval|approved"):
        asyncio.run(flow.plan_refactor_issue(project.id, proposed["artifact"]))
    assert not any(entry.kind == "agent" for entry in flow.store.records(project.id))


def test_approval_is_bound_to_the_issue_revision(case):
    assert hasattr(Workflow, "approve_refactor_issue"), "Revision-bound refactor approval is missing"
    flow, project, _, _ = case
    proposed = propose(case)
    stale = Approval(gate="plan", approved=True, actor="Fixture operator", fingerprint="stale")
    with pytest.raises(FactoryError, match="fingerprint|stale"):
        flow.approve_refactor_issue(project.id, proposed["artifact"], stale)


def test_protected_changes_require_separate_operator_review(case):
    assert hasattr(Workflow, "propose_refactor_issue"), "Architecture finding handoff is missing"
    result = propose(case, ["pyproject.toml", "tests/test_shared.py"])
    assert result["protected_paths"] == ["pyproject.toml"]
    flow, project, _, _ = case
    ordinary = Approval(gate="plan", approved=True, actor="Fixture operator", fingerprint=result["fingerprint"])
    with pytest.raises(FactoryError, match="protected|separate"):
        flow.approve_refactor_issue(project.id, result["artifact"], ordinary)


def test_adopted_refactor_plan_enters_the_approved_task_sequence(case, monkeypatch):
    assert hasattr(Workflow, "approve_refactor_plan"), "Approved refactor task sequencing is missing"
    verify_planning(case, monkeypatch)


def verify_planning(case, monkeypatch):
    flow, project, ws, _ = case
    cmd = ws.config.commands["pytest"].argv
    past = AgentTask(task_id="T-ARCH", objective="Record architecture findings", dependencies=[],
                     requirement_ids=["S5-8"], acceptance_criteria=["Record reviewed findings"],
                     allowed_paths=["src/old.py", "tests/test_old.py"], validation_commands=[cmd])
    old_plan = Plan(tasks=[past])
    project.task_index = 1
    empty_trace = {"tasks": {}, "requirements": {}}
    flow.store.checkpoint(project, "fixture_prior_plan", artifacts={"source": [], "architecture.json": {},
                           "REQUIREMENTS.json": [{"id": "S5-9", "statement": "Keep refactoring approved and traceable"}],
                           "TASKS.json": [past.model_dump()],
                           "ISSUE_TASK_TRACE.json": empty_trace, "EXECUTION_TRACE.json": {
                               "plan_trace": empty_trace, "evaluator_roles": EVALUATORS, "task_order": [past.task_id],
                           }})
    prior = Approval(gate="plan", approved=True, actor="Fixture operator",
                     fingerprint=fingerprint(flow._plan_fingerprint(project, old_plan)))
    flow.store.checkpoint(project, "fixture_prior_approval", artifacts={"approval-plan.json": prior.model_dump()})
    issue = propose(case)
    flow.approve_refactor_issue(project.id, issue["artifact"], prior.model_copy(update={"fingerprint": issue["fingerprint"]}))
    draft = AgentTask(task_id="T-REFACTOR", objective="Use one shared implementation", dependencies=[],
                      requirement_ids=["S5-9"], acceptance_criteria=["Preserve public responses"],
                      allowed_paths=issue["allowed_paths"], validation_commands=[cmd])

    async def planner(project, ws, role, objective, evidence, **kwargs):
        assert role == "planner" and kwargs["detached"]
        assert issue["assessment"] in objective and evidence["requirements"]["id"] == issue["issue"]["id"]
        return AgentResult(summary="Proposed sequence", payload=Plan(tasks=[draft]).model_dump())

    monkeypatch.setattr(flow, "_invoke", planner)
    plan = asyncio.run(flow.plan_refactor_issue(project.id, issue["artifact"]))
    assert [task.task_id for task in flow._task_plan(flow.store.get(project.id))] == [past.task_id]
    flow.approve_refactor_plan(project.id, plan["artifact"], prior.model_copy(update={"fingerprint": plan["fingerprint"]}))
    tasks = flow._task_plan(flow.store.get(project.id))
    assert [task.task_id for task in tasks] == [past.task_id, draft.task_id]
    assert tasks[-1].dependencies == [past.task_id]
    trace = flow.store.artifact(project.id, "ISSUE_TASK_TRACE.json")["tasks"][draft.task_id]
    assert trace["approved_scope"] == draft.allowed_paths and issue["assessment"] in trace["source_evidence"]
    execution = flow.store.artifact(project.id, "EXECUTION_TRACE.json")
    assert execution["tasks"][draft.task_id]["status"] == "pending" and not execution["defects"]
    assert trace["issue_ids"] == [issue["issue"]["id"]]


def test_supplemental_refactor_provenance_reaches_coder_and_regression(case, monkeypatch):
    assert hasattr(Workflow, "approve_refactor_plan"), "Approved refactor task sequencing is missing"
    verify_refactor_dispatch(case, monkeypatch)


def verify_refactor_dispatch(case, monkeypatch):
    import json
    import runpy

    from factory.schemas import ModelResponse, Usage

    flow, project, ws, _ = case
    verify_planning(case, monkeypatch)
    monkeypatch.undo()
    project = flow.store.get(project.id)
    task = flow._task_plan(project)[project.task_index]
    invocations = []

    class FixtureRouter:
        async def infer(self, project, role, instructions, payload, schema, **kwargs):
            assert "Approved refactor provenance" in payload["objective"]
            assert "architecture-assessment.json" in payload["objective"]
            invocations.append(role)
            if role == "coder":
                outcome = {"summary": "Preserved behavior", "payload": {"summary": "Refactored"}, "changes": [
                    {"path": "src/shared.py", "before_sha256": project.inventory["src/shared.py"],
                     "content": "def response(value):\n    return 'ok'\n"},
                ]}
            else:
                outcome = {"summary": "Behavior preserved", "payload": {"passed": True,
                           "covered_requirements": ["S5-9"], "findings": [], "defects": [], "summary": "Preserved"}}
            return ModelResponse(content=json.dumps(outcome), usage=Usage(input_tokens=20, output_tokens=10))

    flow.router = FixtureRouter()
    command = task.validation_commands[0]
    code = asyncio.run(flow._invoke(project, ws, "coder", "Implement the approved refactor", {}, task))
    flow._check_changes(project, task, ws, "coder", code.changes)
    outside = code.changes[0].model_copy(update={"path": "src/outside_scope.py"})
    with pytest.raises(FactoryError):
        flow._check_changes(project, task, ws, "coder", [outside])
    inputs = [-1, 0, 1]
    path = ws.path("src/shared.py")
    before = [runpy.run_path(str(path))["response"](item) for item in inputs]
    edit = code.changes[0]
    ws.edit(edit.path, edit.content, edit.before_sha256, task.allowed_paths, "coder")
    after = [runpy.run_path(str(path))["response"](item) for item in inputs]
    assert before == after == ["ok", "ok", "ok"]
    report = asyncio.run(flow._invoke(project, ws, "regression_evaluator", "Verify preserved behavior",
                                     {"validation": [{"command": command, "exit_code": 0, "observed": after}]}, task))
    assert report.payload["passed"] and invocations == ["coder", "regression_evaluator"]
    assert set(ws.snapshot()) == set(project.inventory)
