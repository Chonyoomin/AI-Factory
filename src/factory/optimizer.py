"""Repeatable, local self-optimization measurements and revision-bound proposals."""

import ast
import json
import keyword
import math
import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any

from factory.config import FactoryError
from factory.persistence import Project, Store, clean, fingerprint
from factory.schemas import ExecutionRecord, ObservedDefect
from factory.security import Workspace, digest

if TYPE_CHECKING:
    from factory.orchestration import Workflow


def _measure_pair(reference: Callable[[], Any], optimized: Callable[[], Any],
                  repeats: int, target: float) -> dict[str, Any]:
    expected = reference()
    if optimized() != expected:
        raise FactoryError("Optimization changed the observed behavior")
    times: list[list[float]] = [[], []]
    operations = (reference, optimized)
    for repetition in range(repeats):
        order = (0, 1) if repetition % 2 == 0 else (1, 0)
        for index in order:
            started = perf_counter()
            actual = operations[index]()
            elapsed = perf_counter() - started
            if actual != expected:
                raise FactoryError("The benchmark returned inconsistent behavior")
            times[index].append(elapsed)
    before, after = map(median, times)
    speedup = before / max(after, 1e-12)
    return {
        "reference_seconds": before, "optimized_seconds": after, "speedup": speedup,
        "target_met": speedup >= target, "behavior_preserved": True,
        "reference_samples": times[0], "optimized_samples": times[1],
    }


def benchmark_factory(*, rows: int = 20_000, repeats: int = 7,
                      target: float = 100) -> dict[str, Any]:
    """Compare the previous audit traversal with indexed production reads."""
    if not 100 <= rows <= 100_000 or not 1 <= repeats <= 15 or not math.isfinite(target) or target <= 0:
        raise FactoryError("Use 100–100000 rows, 1–15 repeats, and a positive target")
    project = "optimizer-fixture"
    kinds = ("model", "model_failure")
    with TemporaryDirectory(prefix="factory-optimization-") as directory:
        store = Store(Path(directory))
        with store.connect() as connection:
            connection.executemany(
                "INSERT INTO audit(project,time,kind,value) VALUES (?,?,?,?)",
                ((project if index % 11 else "other-fixture", "2020-01-01T00:00:00Z",
                  kinds[index % 2] if index % 25 == 0 else "tool",
                  '{"model":"fixture","duration_ms":12,"usage":{"input_tokens":7}}')
                 for index in range(rows)),
            )
        cursor = store.latest_sequence(project) - 20

        def reference_routing():
            trials = [record for record in store.records(project)
                      if record.kind in kinds and record.data.get("model") == "fixture"]
            timings = [elapsed for record in trials if isinstance(
                elapsed := record.data.get("duration_ms", record.data.get("elapsed_ms")), int | float,
            )]
            latency = sum(timings) / len(timings) if timings else None
            success = sum(record.kind == "model" for record in trials) / len(trials) if trials else None
            return {"fixture": (latency, success)}

        cases = {
            "latest_sequence": (
                lambda: max((record.sequence for record in store.records(project)), default=0),
                lambda: store.latest_sequence(project),
            ),
            "routing_history": (
                reference_routing,
                lambda: store.routing_statistics(project, ["fixture"]),
            ),
            "recent_events": (
                lambda: [record for record in store.records(project) if record.sequence > cursor],
                lambda: store.records(project, after=cursor),
            ),
        }
        measurements = {name: _measure_pair(*operations, repeats, target)
                        for name, operations in cases.items()}
    return {
        "workload": {"rows": rows, "repeats": repeats, "kind": "synthetic local audit history",
                     "model_event_interval": 25},
        "target_speedup": target,
        "benchmarks": measurements,
        "all_targets_met": all(result["target_met"] for result in measurements.values()),
    }


def _python_files(root: Path, directory: str) -> list[Path]:
    return sorted(path for path in (root / directory).rglob("*.py")
                  if not path.is_symlink() and path.resolve().is_relative_to(root)
                  and "__pycache__" not in path.parts)


def cleanup_candidates(root: Path) -> list[dict[str, Any]]:
    """Identify unreferenced private definitions for explicit behavior review."""
    root = root.resolve(strict=True)
    files = _python_files(root, "src/factory")
    text = {path: path.read_text(encoding="utf-8") for path in files}
    references: Counter[str] = Counter()
    for path in files + _python_files(root, "tests"):
        references.update(re.findall(r"\b[A-Za-z_]\w*\b", text.get(path) or path.read_text(encoding="utf-8")))
    candidates = []
    for path, contents in text.items():
        tree = ast.parse(contents, filename=str(path))
        definitions = list(tree.body)
        for item in tree.body:
            if isinstance(item, ast.ClassDef):
                definitions.extend(item.body)
        for definition in definitions:
            if (isinstance(definition, ast.FunctionDef | ast.AsyncFunctionDef)
                    and definition.name.startswith("_") and not definition.name.startswith("__")
                    and not definition.decorator_list and references[definition.name] == 1):
                candidates.append({
                    "path": path.relative_to(root).as_posix(), "line": definition.lineno,
                    "name": definition.name, "evidence": "Only its definition occurs in Python source and tests",
                    "status": "needs_behavior_review",
                })
    return candidates


def _source_fingerprint(root: Path) -> str:
    root = root.resolve(strict=True)
    directories = ("src", "app", "tests", "configs", "prompts", "skills", "docker")
    names = ("AGENTS.md", "MODELS.md", "ROUTER.md", "SKILLS.md", "EVALUATION.md",
             "pyproject.toml", "requirements.txt", "uv.lock", "poetry.lock")
    paths = [root / name for name in names]
    for directory in directories:
        paths.extend((root / directory).rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise FactoryError("Optimization requires a source layout without symbolic links")
    return fingerprint({
        path.relative_to(root).as_posix(): digest(path.read_bytes())
        for path in sorted(paths) if path.is_file() and not path.is_symlink()
        and path.resolve().is_relative_to(root) and "__pycache__" not in path.parts
    })


def optimize_factory(root: Path, *, rows: int = 20_000, repeats: int = 7,
                     target: float = 100) -> dict[str, Any]:
    snapshot = _source_fingerprint(root)
    report = benchmark_factory(rows=rows, repeats=repeats, target=target)
    cleanup = cleanup_candidates(root)
    if _source_fingerprint(root) != snapshot:
        raise FactoryError("Factory source changed during optimization measurement")
    findings = [
        f"Investigate {name} ({result['speedup']:.2f}x; target {target:g}x). Preserve benchmark outputs."
        for name, result in report["benchmarks"].items() if not result["target_met"]
    ]
    findings.extend(f"Review {item['path']}:{item['line']} {item['name']} for possible removal."
                    for item in cleanup)
    return {**report, "source_fingerprint": snapshot, "cleanup_candidates": cleanup,
            "recommendations": findings}


def profile_execution(records: list[ExecutionRecord]) -> dict[str, Any]:
    """Summarize actual recorded latency without double-counting inference receipts."""
    if len({record.project_id for record in records}) > 1:
        raise FactoryError("Profile one project's execution history at a time")
    times: dict[str, float] = {}
    counts: Counter[str] = Counter()
    pending_dispatches: Counter[tuple[Any, ...]] = Counter()
    for record in records:
        data = record.data
        key = (data.get("request_id"), data.get("model"), data.get("agent"))
        linked = all(value is None or isinstance(value, str) for value in key) and bool(key[0])
        if record.kind == "routing_dispatch" and type(data.get("duration_ms")) in {int, float}:
            category, duration = "inference", data["duration_ms"]
            if linked and math.isfinite(duration) and duration >= 0:
                purpose = data.get("purpose")
                outcome = data.get("outcome")
                pending_dispatches[(*key, purpose if isinstance(purpose, str) else None,
                                    outcome if isinstance(outcome, str) else None)] += 1
        elif record.kind in {"model", "model_failure", "routing_classification"}:
            category = "inference"
            duration = data.get("duration_ms", data.get("elapsed_ms"))
            if type(duration) not in {int, float} or not math.isfinite(duration) or duration < 0:
                continue
            purpose = "classification" if record.kind == "routing_classification" else "generation"
            outcome = "failed" if record.kind == "model_failure" else "succeeded"
            match = next((candidate for candidate in (
                (*key, purpose, outcome), (*key, purpose, None), (*key, None, outcome), (*key, None, None),
            ) if linked and pending_dispatches[candidate]), None)
            if match is not None:
                pending_dispatches[match] -= 1
                continue
        elif record.kind in {"validation", "agent_validation"}:
            result = data.get("result")
            category, duration = "validation", result.get("duration_ms") if isinstance(result, dict) else None
        else:
            continue
        if type(duration) in {int, float} and math.isfinite(duration) and duration >= 0:
            times[category] = times.get(category, 0.0) + duration
            counts[category] += 1
    window = None
    if records:
        try:
            window = (datetime.fromisoformat(records[-1].time) - datetime.fromisoformat(records[0].time)).total_seconds()
            if window < 0:
                window = None
        except (TypeError, ValueError):
            pass
    return {
        "events": len(records), "observed_window_seconds": window,
        "recorded_duration_ms": dict(times), "timed_events": dict(counts),
        "largest_total_duration_category": max(times, key=times.__getitem__) if times else None,
    }


def checkpoint_profile(store: Store, project: Project, task_id: str) -> tuple[str, dict[str, Any]] | None:
    """Persist actual factory checkpoint timings for the existing architecture review."""
    markers = {"src/factory/optimizer.py", "src/factory/orchestration.py", "src/factory/persistence.py"}
    if not project.candidate or not markers.issubset(project.inventory):
        return None
    if not project.head or project.inventory != project.baseline:
        raise FactoryError("Self-optimization profiling requires a completed checkpoint")
    key = f"{task_id}-optimization-profile.json"
    names = store.artifact_names(project.id)
    if key in names:
        receipt = store.artifact(project.id, key)
        if receipt.get("commit") != project.head:
            raise FactoryError("The optimization profile belongs to another checkpoint")
        return key, receipt
    cursor_key = "_self-optimization-profile-cursor.json"
    cursor = store.artifact(project.id, cursor_key) if cursor_key in names else {"sequence": 0}
    if type(cursor.get("sequence")) is not int or not 0 <= cursor["sequence"] <= store.latest_sequence(project.id):
        raise FactoryError("The self-optimization profile cursor is invalid")
    records = store.records(project.id, after=cursor["sequence"])
    end = records[-1].sequence if records else cursor["sequence"]
    profile = profile_execution(records)
    dominant = profile["largest_total_duration_category"]
    receipt = {
        "commit": project.head, "task": task_id, "after_sequence": cursor["sequence"],
        "through_sequence": end, "target_speedup": 100, "runtime_profile": profile,
        "recommendations": [f"Investigate measured {dominant} latency while preserving approval and regression checks."]
                           if dominant else [],
    }
    store.checkpoint(project, "self_optimization_checkpoint_profile",
                     {"task": task_id, "commit": project.head, "profile": key},
                     {key: receipt, cursor_key: {"sequence": end, "commit": project.head}})
    return key, receipt


def record_optimization(workflow: "Workflow", project_id: str, *, rows: int = 20_000,
                        repeats: int = 7, target: float = 100, profile: bool = False) -> dict[str, Any]:
    """Record measured improvement opportunities at a clean candidate checkpoint."""
    store = workflow.store
    report = optimize_factory(Path(__file__).resolve().parents[2], rows=rows, repeats=repeats, target=target)
    with store.lock(project_id):
        project = store.get(project_id)
        if (not project.candidate or not project.head or project.gate or project.question
                or project.status not in {"ready", "complete"} or project.inventory != project.baseline):
            raise FactoryError("Optimization proposals require a completed candidate checkpoint")
        ws = Workspace(Path(project.workspace), workflow.settings.security)
        with store.lock(f"workspace:{ws.root}"):
            workflow._assert_snapshot(project, ws)
            if _source_fingerprint(ws.root) != report["source_fingerprint"]:
                raise FactoryError("Run the optimizer from the exact candidate source revision")
            if profile:
                report["runtime_profile"] = profile_execution(store.records(project_id))
            value = {"revision": workflow._revision(project), "commit": project.head, "report": report}
            key = f"self-optimization-{fingerprint(value)[:16]}.json"
            store.checkpoint(project, "self_optimization_measured",
                             {"revision": value["revision"], "report": key}, {key: value})
            return {**report, "artifacts": {"report": key}}


async def review_optimization(workflow: "Workflow", project_id: str, artifact: str, *,
                              task_id: str, actor: str) -> dict[str, str]:
    """Convert benchmark findings to refactoring evidence through the pinned read-only roles."""
    if not actor.strip():
        raise FactoryError("Optimization review requires an operator identity")
    store = workflow.store
    with store.lock(project_id):
        project = store.get(project_id)
        if (not project.candidate or not project.head or project.gate or project.question
                or project.status not in {"ready", "complete"} or project.inventory != project.baseline):
            raise FactoryError("Optimization review requires a completed candidate checkpoint")
        ws = Workspace(Path(project.workspace), workflow.settings.security)
        with store.lock(f"workspace:{ws.root}"):
            workflow._assert_snapshot(project, ws)
            value = store.artifact(project.id, artifact)
            if (not isinstance(value, dict) or artifact != f"self-optimization-{fingerprint(value)[:16]}.json"
                    or value.get("revision") != workflow._revision(project)
                    or value.get("commit") != project.head
                    or value.get("report", {}).get("source_fingerprint") != _source_fingerprint(ws.root)):
                raise FactoryError("Optimization review requires a current measured report")
            measured = store.records(project.id, kinds=("self_optimization_measured",))
            if not any(row.data.get("report") == artifact and row.data.get("revision") == value["revision"]
                       for row in measured):
                raise FactoryError("The optimization report has no recorded measurement")
            task = workflow._worktree_task(project, task_id)
            store.log(project.id, "optimization_review_requested", actor=actor, task=task_id, report=artifact)
            recommendations = value["report"]["recommendations"]
            identified = {f"OPT-{index}": finding for index, finding in enumerate(recommendations, 1)}
            receipt = await workflow._assess_architecture(project, ws, task, {
                "optimization": [artifact, *(f"{key}: {finding}" for key, finding in identified.items())],
            })
            architect = receipt["outcomes"]["architect"]
            reviewer = receipt["outcomes"]["reviewer"]
            verdict = reviewer["assessment"]
            if not verdict.get("approved") or any(item.get("blocking") or item.get("severity") in {"high", "critical"}
                                                  for item in verdict.get("findings", [])):
                raise FactoryError("Independent architecture review did not approve the optimization findings")
            decisions = architect["assessment"].get("decisions", [])
            selected = []
            for decision in decisions:
                identifier, separator, rationale = decision.partition(":")
                if identifier not in identified or not separator or not rationale.strip():
                    raise FactoryError("Each optimization refactor must reference a measured finding")
                if identifier not in selected:
                    selected.append(identifier)
            assessment = f"{artifact.removesuffix('.json')}-architecture-assessment.json"
            record = {
                "commit": project.head, "source": "reviewed_self_optimization", "evidence": [artifact],
                "assessment": {**architect["assessment"],
                               "decisions": [f"{key}: {identified[key]}" for key in selected]},
                "architect_recommendations": decisions, "independent_review": reviewer,
                "architecture_invocation": architect["invocation"],
            }
            store.checkpoint(project, "self_optimization_reviewed", {"report": artifact}, {assessment: record})
            return {"report": artifact, "assessment": assessment}


def regression_test_proposal(defect: ObservedDefect, *, module: str, function: str) -> dict[str, str]:
    """Translate a reproducible fixture defect into a pytest test with its expected behavior."""
    if (not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", module)
            or not re.fullmatch(r"[A-Za-z_]\w*", function)
            or module == "__main__"
            or any(keyword.iskeyword(part) for part in [*module.split("."), function])):
        raise ValueError("Provide a Python module and callable name")
    if not defect.reproducible:
        raise ValueError("The defect must have been reproduced")
    receipt = next((item for item in defect.evidence if isinstance(item, dict)
                    and item.get("source") == "benign_fixture"), None)
    if (not receipt or "input" not in receipt or not isinstance(receipt.get("expected"), dict)
            or receipt["expected"].get("outcome") != "return" or "value" not in receipt["expected"]
            or not isinstance(receipt.get("actual"), dict)):
        raise ValueError("A reproduced fixture with a verified expected return value is required")
    if receipt.get("target") != {"module": module, "function": function}:
        raise ValueError("The regression target must match the verified reproduced callable")
    actual = receipt["actual"]
    actual_valid = (actual.get("outcome") == "return" and "value" in actual
                    or actual.get("outcome") == "error" and isinstance(actual.get("type"), str))
    if (not actual_valid or actual.get("outcome") == "return"
            and fingerprint(actual["value"]) == fingerprint(receipt["expected"]["value"])):
        raise ValueError("The observed outcome must differ from the expected behavior")
    fixture = [receipt["input"], receipt["expected"], receipt.get("actual")]
    if clean(fixture) != fixture or "[REDACTED]" in json.dumps(fixture):
        raise ValueError("Use a benign, unredacted reproduction fixture so the generated test remains meaningful")
    identifier = re.sub(r"[^a-z0-9_]", "_", defect.bug_id.casefold())
    name = identifier if identifier.startswith("bug_") else f"bug_{identifier}"
    value = json.dumps(receipt["input"], allow_nan=False)
    expected = json.dumps(receipt["expected"]["value"], allow_nan=False, sort_keys=True)
    content = (
        "import json\n\n"
        f"from {module} import {function} as observe\n\n\n"
        f"def test_{name}():\n"
        f"    result = observe(json.loads({value!r}))\n"
        f"    assert json.dumps(result, allow_nan=False, sort_keys=True) == {expected!r}\n"
    )
    ast.parse(content)
    return {"path": f"tests/regressions/test_{name}.py", "content": content,
            "defect_id": defect.bug_id, "status": "requires_failing_docker_test"}


def record_regression_test(workflow: "Workflow", project_id: str, evidence: str, *,
                           module: str, function: str) -> dict[str, Any]:
    store = workflow.store
    with store.lock(project_id):
        project = store.get(project_id)
        if (not project.candidate or project.gate or project.question
                or project.status not in {"ready", "complete"}):
            raise FactoryError("Regression proposals require a ready candidate")
        ws = Workspace(Path(project.workspace), workflow.settings.security)
        with store.lock(f"workspace:{ws.root}"):
            workflow._assert_snapshot(project, ws)
            revision = workflow._revision(project)
            history = store.defect_history(project_id, evidence)
            if not history or history[-1]["phase"] != "reproduced" or history[-1]["revision"] != revision:
                raise FactoryError("A current reproduced defect transition is required")
            source = history[-1]
            reproduction = source["evidence"]
            fixture = reproduction.get("fixture")
            if not isinstance(fixture, dict) or fixture.get("source") != "benign_fixture":
                raise FactoryError("The verified reproduction must contain its observed fixture")
            defect = ObservedDefect.model_validate(history[0]["evidence"])
            original = next((item for item in defect.evidence if isinstance(item, dict)
                             and item.get("source") == "benign_fixture"), None)
            if not original or not isinstance(original.get("target"), dict) or original["target"] != fixture.get("target"):
                raise FactoryError("The verified reproduction must match the originally detected callable")
            defect = defect.model_copy(update={"reproducible": True, "evidence": [fixture]})
            try:
                proposal = regression_test_proposal(defect, module=module, function=function)
            except ValueError as exc:
                raise FactoryError(str(exc)) from exc
            value = {**proposal, "evidence": evidence, "evidence_hash": fingerprint(source),
                     "revision": revision, "checkpoint": project.head}
            key = f"{defect.bug_id}-regression-test-proposal.json"
            if key in store.artifact_names(project_id):
                if store.artifact(project_id, key) != value:
                    raise FactoryError("A different regression proposal already exists for this defect")
            else:
                store.checkpoint(project, "regression_test_proposed", {"defect": defect.bug_id}, {key: value})
            return value
