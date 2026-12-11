import asyncio
import json
from pathlib import Path

import pytest

from factory.agents import Agent
from factory.config import FactoryError, Settings
from factory.persistence import Project, Store
from factory.schemas import AgentContext, AgentTask, ModelResponse, Usage
from factory.security import Workspace


ROOT = Path(__file__).resolve().parents[2]


def test_caveman_benchmark_entrypoint_exists():
    assert hasattr(Agent, "benchmark_caveman"), "paired Caveman benchmark is missing"


class FixtureRouter:
    def __init__(self, store, change):
        self.store = store
        self.change = change
        self.frames = []

    async def infer(self, project, role, instructions, payload, schema, **kwargs):
        self.frames.append((instructions, payload.copy()))
        mode = "Compress summaries while preserving" in instructions
        usage = Usage(input_tokens=10, output_tokens=20 if mode else 15)
        self.store.log(project.id, "model", agent=role, model="qwen-local", model_id="fixture-model",
                       effort="minimal", usage=usage.model_dump(), controls={"fixture": True})
        return ModelResponse(
            content=json.dumps({"summary": "Modified", "payload": {"summary": "Implemented"},
                                "changes": [self.change]}),
            usage=usage,
        )


@pytest.fixture(scope="module")
def settings():
    return Settings(ROOT)


@pytest.fixture
def trial(tmp_path, settings):
    def make(role, path="src/tool.py", *, scope=None):
        root = (tmp_path / "repo").resolve()
        root.mkdir()
        store = Store(tmp_path / "state")
        project = Project(id="benchmark", workspace=str(root), branch="refs/heads/fixture",
                          head=None, stage="coding", budget_microusd=0)
        store.register(project, {})
        command = settings.security.commands["pytest"].argv
        task = AgentTask(task_id="T-COMPACT", requirement_ids=["R-1"], objective="Implement approved change",
                         allowed_paths=[scope or path], dependencies=[], acceptance_criteria=["Preserve contract"],
                         validation_commands=[command])
        change = {"path": path, "before_sha256": None, "content": "VALUE = 1\n"}
        router = FixtureRouter(store, change)
        ws = Workspace(root, settings.security)
        agent = Agent(settings, store, router, project, ws, None, role, allow_commands=True, proposal_only=True)
        context = AgentContext(project_id=project.id, objective=task.objective, task=task, evidence={}, answers=[])
        return agent, task, context, router

    return make


@pytest.mark.parametrize("role", ["coder", "debugger"])
def test_caveman_invocation_is_recorded_for_source_work(trial, role):
    agent, task, context, router = trial(role)
    assert asyncio.run(agent.execute(task, context)).changes
    event = next((record for record in agent.store.records(agent.project.id)
                  if record.kind == "caveman_invocation"), None)
    assert event is not None, f"Caveman source invocation audit is missing for {role}"
    assert event.data["applied"] and event.data["agent"] == role
    assert event.data["task"] == task.task_id and event.data["pin"]
    assert "Compress summaries while preserving" in router.frames[0][0]


def test_non_source_work_records_non_applicability(trial):
    agent, task, context, router = trial("coder", "docs/readiness.md")
    asyncio.run(agent.execute(task, context))
    event = next((record for record in agent.store.records(agent.project.id)
                  if record.kind == "caveman_invocation"), None)
    assert event is not None, "Caveman non-applicability audit is missing"
    assert not event.data["applied"] and event.data["reason"] == "non-source task"
    assert "Compress summaries while preserving" not in router.frames[0][0]


def test_paired_report_retains_measured_counts_quality_and_negative_savings(trial):
    assert hasattr(Agent, "benchmark_caveman"), "measured Caveman paired report is missing"
    from factory.schemas import CavemanQuality

    agent, task, context, router = trial("coder")
    quality = CavemanQuality(behavior=True, readability=True, error_handling=True, typed_contracts=True,
                             scope=True, security=True, evidence=True)
    checked = []

    def assess(proposal):
        checked.append(proposal)
        return quality

    report = asyncio.run(agent.benchmark_caveman(task, context, model="qwen-local", assess=assess))
    assert report.baseline.input_tokens == report.applied.input_tokens == 10
    assert report.baseline.output_tokens == 15 and report.applied.output_tokens == 20
    assert report.output_savings == -5 and report.total_savings == -5 and report.quality_preserved
    assert report.measurement == "fixture"
    assert router.frames[0][1] == router.frames[1][1] and len(checked) == 2
    assert not agent.workspace.path(task.allowed_paths[0]).exists()


def test_zero_savings_are_reported_without_claiming_quality_preservation():
    from factory import skills

    assert hasattr(skills, "compare_caveman"), "Caveman savings and quality comparison is missing"
    from factory.schemas import CavemanBenchmarkArm, CavemanQuality
    from factory.skills import compare_caveman

    rubric = CavemanQuality(behavior=True, readability=True, error_handling=True, typed_contracts=True,
                            scope=True, security=True, evidence=True)
    baseline = CavemanBenchmarkArm(mode="baseline", model="fixture", input_tokens=25, output_tokens=8,
                                  quality=rubric, measurement="fixture")
    applied = baseline.model_copy(update={"mode": "caveman",
                                         "quality": rubric.model_copy(update={"error_handling": False})})
    result = compare_caveman("coder", "T-COMPACT", "b" * 64, "pinned", baseline, applied)
    assert result.total_savings == result.output_savings == 0 and not result.quality_preserved
    mismatched = applied.model_copy(update={"model": "other model"})
    with pytest.raises(FactoryError, match="comparable"):
        compare_caveman("coder", "T-COMPACT", "b" * 64, "pinned", baseline, mismatched)


def test_assessor_never_receives_a_noncanonical_path(trial):
    assert hasattr(Agent, "benchmark_caveman"), "Caveman benchmark path validation is missing"
    agent, task, context, _ = trial("coder", "src/nested/../unapproved.py", scope="src/")

    def assess(proposal):
        pytest.fail("The assessor received a noncanonical path")

    with pytest.raises(FactoryError, match="Path is outside policy"):
        asyncio.run(agent.benchmark_caveman(task, context, model="qwen-local", assess=assess))
