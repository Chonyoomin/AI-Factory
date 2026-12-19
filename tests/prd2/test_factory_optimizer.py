import asyncio
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.defects import FixtureCase, detect_fixture_defects
from factory.persistence import Store


def _faulty_count(value):
    return len(value) + 1


def test_filtered_audit_reads_preserve_sequence_redaction_and_project_scope(tmp_path):
    store = Store(tmp_path / "state")
    assert hasattr(store, "latest_sequence")
    with store.connect() as connection:
        rows = [
            ("target", "model", {"usage": {"input_tokens": 1}}),
            ("target", "tool", {"authorization": "example-local-token"}),
            ("other", "model", {"usage": {"input_tokens": 99}}),
            ("target", "model_failure", {"error": "Fixture"}),
        ]
        connection.executemany(
            "INSERT INTO audit(project,time,kind,value) VALUES (?,?,?,?)",
            [(project, datetime.now(UTC).isoformat(), kind, json.dumps(data))
             for project, kind, data in rows],
        )
    original = store.records("target")
    assert store.latest_sequence("target") == original[-1].sequence
    assert store.latest_sequence("missing") == 0
    assert store.records("target", kinds=("model", "model_failure")) == [
        original[0], original[-1],
    ]
    assert store.records("target", after=original[0].sequence) == original[1:]
    assert store.records("target", after=original[0].sequence, kinds=("tool",)) == [original[1]]
    assert original[1].data["authorization"] == "[REDACTED]"
    assert store.records("target", kinds=()) == []
    assert Store(store.home).records("target") == original


def test_optimizer_checks_behavior_and_reports_measurements(tmp_path):
    from factory.optimizer import benchmark_factory, cleanup_candidates

    report = benchmark_factory(rows=1000, repeats=3, target=100)
    assert report["target_speedup"] == 100
    assert set(report["benchmarks"]) == {"latest_sequence", "routing_history", "recent_events"}
    for measurement in report["benchmarks"].values():
        assert measurement["behavior_preserved"]
        assert measurement["reference_seconds"] > 0
        assert measurement["optimized_seconds"] > 0
        assert measurement["speedup"] > 0
    source = tmp_path / "src" / "factory"
    source.mkdir(parents=True)
    (source / "sample.py").write_text(
        "def _unused():\n    return 1\n\ndef _called():\n    return 2\n\n"
        "def _dynamic():\n    return 3\n\nvalue = _called()\n"
        "callback = globals().get('_dynamic')\n",
        encoding="utf-8",
    )
    assert {candidate["name"] for candidate in cleanup_candidates(tmp_path)} == {"_unused"}


def test_reproducible_bug_becomes_an_executable_regression():
    from factory.optimizer import regression_test_proposal

    defects = detect_fixture_defects(
        _faulty_count, [FixtureCase("small list", [1, 2], 2)],
        requirement_ids=["S1"], seed=3,
    )
    proposal = regression_test_proposal(defects[0], module=__name__, function="_faulty_count")
    assert proposal["path"].startswith("tests/regressions/test_bug_")
    assert proposal["status"] == "requires_failing_docker_test"
    namespace = {}
    exec(compile(proposal["content"], proposal["path"], "exec"), namespace)
    test = next(value for name, value in namespace.items() if name.startswith("test_bug_"))
    with pytest.raises(AssertionError):
        test()
    namespace["observe"] = len
    test()
    with pytest.raises(ValueError, match="target"):
        regression_test_proposal(defects[0], module="builtins", function="len")
    with pytest.raises(ValueError):
        regression_test_proposal(defects[0], module="builtins; import os", function="len")
    with pytest.raises(ValueError):
        regression_test_proposal(defects[0].model_copy(update={"reproducible": False}),
                                 module=__name__, function="_faulty_count")
    receipt = {**defects[0].evidence[0], "input": ["[REDACTED]"]}
    with pytest.raises(ValueError, match="benign"):
        regression_test_proposal(defects[0].model_copy(update={"evidence": [receipt]}),
                                 module=__name__, function="_faulty_count")
    missing = {key: value for key, value in defects[0].evidence[0].items() if key != "actual"}
    with pytest.raises(ValueError, match="observed|reproduced"):
        regression_test_proposal(defects[0].model_copy(update={"evidence": [missing]}),
                                 module=__name__, function="_faulty_count")
    same_result = {**defects[0].evidence[0], "actual": {"outcome": "return", "value": 2, "extra": True}}
    with pytest.raises(ValueError, match="differ"):
        regression_test_proposal(defects[0].model_copy(update={"evidence": [same_result]}),
                                 module=__name__, function="_faulty_count")


def test_optimizer_records_only_revision_bound_proposals(tmp_path, monkeypatch):
    from factory.config import FactoryError, Settings
    from factory.optimizer import record_optimization, record_regression_test, review_optimization
    from factory.orchestration import Workflow
    from factory.schemas import DefectTransition
    from factory.security import Git

    root = Path(__file__).resolve().parents[2]
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    for directory in ("src", "tests", "configs", "prompts", "skills", "docker"):
        shutil.copytree(root / directory, candidate / directory, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("AGENTS.md", "MODELS.md", "ROUTER.md", "SKILLS.md", "EVALUATION.md", "pyproject.toml"):
        shutil.copyfile(root / name, candidate / name)
    git = Git(candidate)
    git.call("init")
    git.call("add", ".")
    git.call("commit", "-m", "Fixture candidate")
    store = Store(tmp_path / "state")
    workflow = Workflow(Settings(root), store)
    project = workflow.register("optimizer", candidate, candidate=True)
    report = record_optimization(workflow, project.id, rows=100, repeats=1, target=1_000_000_000)
    links = report.pop("artifacts")
    value = store.artifact(project.id, links["report"])
    assert value["report"] == report and value["commit"] == project.head
    with pytest.raises(FactoryError, match="current architecture"):
        workflow.propose_refactor_issue(
            project.id, links["report"], 0, requirement_ids=["R1"],
            allowed_paths=["src/factory/persistence.py"], dependencies=[],
            acceptance_criteria=["Preserve benchmark behavior"],
        )
    task = SimpleNamespace(task_id="T1")
    monkeypatch.setattr(workflow, "_worktree_task", lambda project, task_id: task)

    async def assessment(project, workspace, requested_task, evidence):
        assert requested_task is task and evidence["optimization"][0] == links["report"]
        assert evidence["optimization"][1] == f"OPT-1: {report['recommendations'][0]}"
        return {"outcomes": {
            "architect": {"assessment": {"decisions": ["OPT-1: Preserve benchmark behavior"]},
                          "invocation": "audit:1:skill"},
            "reviewer": {"assessment": {"approved": True, "findings": []},
                         "invocation": "audit:2:skill"},
        }}

    monkeypatch.setattr(workflow, "_assess_architecture", assessment)
    reviewed = asyncio.run(review_optimization(
        workflow, project.id, links["report"], task_id="T1", actor="fixture-operator",
    ))
    issue = workflow.propose_refactor_issue(
        project.id, reviewed["assessment"], 0, requirement_ids=["R1"],
        allowed_paths=["src/factory/persistence.py"], dependencies=[],
        acceptance_criteria=["Preserve benchmark behavior"],
    )
    assert issue["status"] == "pending_operator_review"
    assert issue["finding"] == f"OPT-1: {report['recommendations'][0]}"
    with pytest.raises(FactoryError, match="approval is required"):
        asyncio.run(workflow.plan_refactor_issue(project.id, issue["artifact"]))
    fake = {"report": report, "revision": workflow._revision(project), "commit": project.head}
    from factory.persistence import fingerprint

    fake["report"] = {**report, "recommendations": ["Invented finding"]}
    fake_key = f"self-optimization-{fingerprint(fake)[:16]}.json"
    store.checkpoint(project, "fixture_unmeasured_report", artifacts={fake_key: fake})
    with pytest.raises(FactoryError, match="no recorded measurement"):
        asyncio.run(review_optimization(workflow, project.id, fake_key, task_id="T1", actor="fixture-operator"))
    assert git.identity()[1] == project.head
    defect = detect_fixture_defects(
        _faulty_count, [FixtureCase("one", [1], 1)],
        requirement_ids=["R1"], seed=9,
    )[0]
    revision = workflow._revision(project)
    store.append_defect_transition(project.id, DefectTransition(
        defect_id=defect.bug_id, phase="detected", role="bug_detector", task_id="T1",
        revision=revision, evidence=defect.model_dump(),
    ), expected_length=0)
    with pytest.raises(FactoryError, match="current reproduced"):
        record_regression_test(workflow, project.id, defect.bug_id, module=__name__, function="_faulty_count")
    fixture = {**defect.evidence[0], "input": [1, 2], "expected": {"outcome": "return", "value": 2},
               "actual": {"outcome": "return", "value": 3}}
    store.append_defect_transition(project.id, DefectTransition(
        defect_id=defect.bug_id, phase="reproduced", role="bug_detector", task_id="T1",
        revision=revision, artifact="fixture.json", evidence={"observed": True, "fixture": fixture},
    ), expected_length=1)
    proposal = record_regression_test(workflow, project.id, defect.bug_id, module=__name__, function="_faulty_count")
    assert "1, 2" in proposal["content"]
    assert record_regression_test(workflow, project.id, defect.bug_id, module=__name__, function="_faulty_count") == proposal
    assert not (candidate / proposal["path"]).exists()
    different = detect_fixture_defects(
        _faulty_count, [FixtureCase("different", [1, 2], 2)], requirement_ids=["R1"], seed=10,
    )[0]
    store.append_defect_transition(project.id, DefectTransition(
        defect_id=different.bug_id, phase="detected", role="bug_detector", task_id="T1",
        revision=revision, evidence=different.model_dump(),
    ), expected_length=0)
    wrong_target = {**different.evidence[0], "target": {"module": "builtins", "function": "len"}}
    store.append_defect_transition(project.id, DefectTransition(
        defect_id=different.bug_id, phase="reproduced", role="bug_detector", task_id="T1",
        revision=revision, artifact="different.json", evidence={"observed": True, "fixture": wrong_target},
    ), expected_length=1)
    with pytest.raises(FactoryError, match="originally detected"):
        record_regression_test(workflow, project.id, different.bug_id, module="builtins", function="len")


def test_optimizer_cli_runs_locally(tmp_path, capsys):
    from factory.cli import main

    root = Path(__file__).resolve().parents[2]
    status = main(["--config-root", str(root), "--state", str(tmp_path / "state"),
                   "self", "optimize", "--rows", "100", "--repeats", "1"])
    assert status == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["benchmarks"]) == 3
    assert len(report["source_fingerprint"]) == 64
    status = main(["--config-root", str(root), "--state", str(tmp_path / "state"),
                   "self", "optimize", "--rows", "100", "--repeats", "1",
                   "--project", "one", "--profile-project", "two"])
    assert status == 1
    assert "same project" in capsys.readouterr().err


def test_runtime_profile_uses_actual_receipts_without_duplicates(tmp_path):
    from factory.optimizer import profile_execution

    store = Store(tmp_path / "state")
    store.log("fixture", "routing_dispatch", duration_ms=42, request_id="test", purpose="generation")
    store.log("fixture", "routing_classification", request_id="test")
    store.log("fixture", "model", duration_ms=42, request_id="test")
    store.log("fixture", "model_failure", elapsed_ms=16)
    store.log("fixture", "model", duration_ms=12, request_id="unmatched")
    store.log("fixture", "validation", result={"duration_ms": 20})
    store.log("fixture", "model", usage={})
    report = profile_execution(store.records("fixture"))
    assert report["recorded_duration_ms"] == {"inference": 70, "validation": 20}
    assert report["timed_events"] == {"inference": 3, "validation": 1}
    assert report["largest_total_duration_category"] == "inference"
    store.log("fixture", "routing_dispatch", duration_ms=30, request_id="both",
              purpose="classification", outcome="succeeded")
    store.log("fixture", "routing_classification", duration_ms=30, request_id="both")
    store.log("fixture", "model", duration_ms=10, request_id="both")
    assert profile_execution(store.records("fixture"))["recorded_duration_ms"]["inference"] == 110
    store.log("fixture", "routing_dispatch", duration_ms=21, request_id="legacy-classification")
    store.log("fixture", "routing_classification", duration_ms=24, request_id="legacy-classification")
    store.log("fixture", "model", duration_ms=9, request_id="legacy-classification")
    assert profile_execution(store.records("fixture"))["recorded_duration_ms"]["inference"] == 140
    store.log("fixture", "routing_dispatch", duration_ms=42, request_id="legacy-untimed")
    store.log("fixture", "routing_classification", request_id="legacy-untimed")
    store.log("fixture", "model", duration_ms=42, request_id="legacy-untimed")
    assert profile_execution(store.records("fixture"))["recorded_duration_ms"]["inference"] == 182
    from factory.config import FactoryError

    store.log("other", "model", duration_ms=3, request_id="legacy-classification")
    with pytest.raises(FactoryError, match="one project"):
        profile_execution(store.records("fixture") + store.records("other"))


def test_routing_summary_matches_legacy_usage_and_read_time_redaction(tmp_path, monkeypatch):
    store = Store(tmp_path / "state")
    store.log("fixture", "model", model="qwen-local", duration_ms=2)
    store.log("fixture", "model_failure", model="qwen-local", elapsed_ms=4.5)
    store.log("fixture", "model", model="qwen-local", duration_ms=None, elapsed_ms=300)
    store.log("fixture", "tool", model="qwen-local", duration_ms=1000)
    store.log("other", "model", model="qwen-local", duration_ms=1000)
    assert store.routing_statistics("fixture", ["qwen-local", "missing"]) == {
        "qwen-local": (3.25, 2 / 3), "missing": (None, None),
    }
    monkeypatch.setenv("MODEL_FIXTURE_TOKEN", "qwen-local")
    assert store.routing_statistics("fixture", ["qwen-local"]) == {"qwen-local": (None, None)}
    assert store.routing_statistics("fixture", ["[REDACTED]"]) == {"[REDACTED]": (3.25, 2 / 3)}


def test_factory_checkpoint_profiles_new_events_and_feeds_architecture(tmp_path, monkeypatch):
    from factory.config import Settings
    from factory.orchestration import Workflow
    from factory.persistence import Store
    from factory.security import Git, Workspace

    root = Path(__file__).resolve().parents[2]
    candidate = tmp_path / "factory-project"
    source = candidate / "src" / "factory"
    source.mkdir(parents=True)
    for name in ("optimizer.py", "orchestration.py", "persistence.py"):
        (source / name).write_text("# fixture\n", encoding="utf-8")
    git = Git(candidate)
    git.call("init")
    git.call("add", ".")
    git.call("commit", "-m", "Fixture factory")
    store = Store(tmp_path / "state")
    flow = Workflow(Settings(root), store)
    project = flow.register("factory-profile", candidate, candidate=True)
    task = SimpleNamespace(task_id="T1", objective="Improve factory", requirement_ids=["R1"])
    monkeypatch.setattr(flow, "_task_plan", lambda _: [task, SimpleNamespace(task_id="T2")])
    project.task_index = 1
    project.stage = "checkpoint_architecture"
    store.checkpoint(project, "fixture_checkpoint", artifacts={"T1-checkpoint.json": {"commit": project.head}})
    store.log(project.id, "routing_dispatch", duration_ms=60)
    store.log(project.id, "validation", result={"duration_ms": 20})
    ws = Workspace(candidate, flow.settings.security)
    evidence = []

    async def invoke(project, ws, role, objective, payload, *args, **kwargs):
        evidence.append(payload["requirements"])
        return SimpleNamespace(payload={"decisions": []})

    monkeypatch.setattr(flow, "_invoke", invoke)
    asyncio.run(flow._checkpoint_architecture(project, ws))
    profile = store.artifact(project.id, "T1-optimization-profile.json")
    assert profile["runtime_profile"]["recorded_duration_ms"] == {"inference": 60, "validation": 20}
    assert "T1-optimization-profile.json" in evidence[0]["artifacts"]
    assert evidence[0]["self_optimization"]["target_speedup"] == 100
    assert store.get(project.id).stage == "testing"
    store.log(project.id, "validation", result={"duration_ms": 4})
    from factory.optimizer import checkpoint_profile

    assert checkpoint_profile(store, project, "T1")[1] == profile
    next_profile = checkpoint_profile(store, project, "T2")[1]
    assert next_profile["after_sequence"] == profile["through_sequence"]
    assert next_profile["runtime_profile"]["recorded_duration_ms"] == {"validation": 4}
