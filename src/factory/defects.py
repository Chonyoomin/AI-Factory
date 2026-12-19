import json
import random
import sys
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from factory.persistence import redact
from factory.schemas import ObservedDefect

MAX_CASES = 128


@dataclass(frozen=True)
class FixtureCase:
    name: str
    input: Any
    expected: Any


def boundary_samples(lower: int, upper: int, *, seed: int, count: int) -> list[int]:
    if lower > upper or not 4 <= count <= MAX_CASES:
        raise ValueError(f"Supply ordered bounds and between 4 and {MAX_CASES} samples")
    randomizer = random.Random(seed)
    return [lower - 1, lower, upper, upper + 1] + [randomizer.randint(lower - 1, upper + 1) for _ in range(count - 4)]


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _observe(observe: Callable[[Any], Any], value: Any) -> dict[str, Any]:
    try:
        result = observe(deepcopy(value))
        _json(result)
    except Exception as exc:
        return {"outcome": "error", "type": type(exc).__name__, "message": redact(str(exc))[:1000]}
    return {"outcome": "return", "value": result}


def detect_fixture_defects(
    observe: Callable[[Any], Any], cases: Sequence[FixtureCase], *, requirement_ids: list[str], seed: int,
) -> list[ObservedDefect]:
    if not requirement_ids or not 1 <= len(cases) <= MAX_CASES:
        raise ValueError(f"Supply linked requirements and between 1 and {MAX_CASES} benign fixture cases")
    if any(not case.name.strip() for case in cases) or len({case.name for case in cases}) != len(cases):
        raise ValueError("Fixture case names must be nonempty and unique")
    for case in cases:
        _json([case.input, case.expected])
    reports = []
    for case in cases:
        expected = {"outcome": "return", "value": case.expected}
        actual = _observe(observe, case.input)
        if _json(actual) == _json(expected):
            continue
        reproduced = _json(_observe(observe, case.input)) == _json(actual)
        receipt = {"source": "benign_fixture", "case": case.name, "seed": seed, "input": deepcopy(case.input),
                   "expected": deepcopy(expected), "actual": deepcopy(actual)}
        module = getattr(observe, "__module__", None)
        function = getattr(observe, "__name__", None)
        if isinstance(module, str) and module != "__main__" and isinstance(function, str) and function.isidentifier():
            namespace = sys.modules.get(module)
            if namespace is not None and vars(namespace).get(function) is observe:
                receipt["target"] = {"module": module, "function": function}
        identity = sha256(_json([requirement_ids, seed, case.name, case.input]).encode()).hexdigest()[:12]
        reports.append(ObservedDefect(
            bug_id=f"BUG-{identity}", requirement_ids=list(requirement_ids), source_agent="bug_detector",
            severity="high" if actual["outcome"] == "error" else "medium", reproducible=reproduced,
            steps_to_reproduce=[f"Replay fixture case {case.name} with the recorded input and seed {seed}."],
            expected_behavior=_json(expected), actual_behavior=_json(actual), evidence=[receipt],
            blocking=reproduced, status="open",
        ))
    return reports


def replay_fixture_defect(observe: Callable[[Any], Any], defect: ObservedDefect) -> dict[str, Any]:
    receipt = next((item for item in defect.evidence if isinstance(item, dict) and item.get("source") == "benign_fixture"), None)
    if receipt is None or "input" not in receipt:
        raise ValueError("The defect has no recorded replay input")
    return _observe(observe, receipt["input"])
