import json
from importlib.util import find_spec

import pytest
from pydantic import ValidationError

from factory import schemas


def test_defect_contract_accepts_the_empty_example_without_using_defaults():
    assert hasattr(schemas, "ObservedDefect"), "Observed defect report contract is missing"
    example = {"bug_id": "BUG-001", "requirement_ids": ["REQ-003"], "severity": "high",
               "source_agent": "user_simulator", "reproducible": True, "steps_to_reproduce": [],
               "expected_behavior": "", "actual_behavior": "", "evidence": [], "blocking": True, "status": "open"}
    assert schemas.ObservedDefect.model_validate(example).model_dump() == example
    with pytest.raises(ValidationError):
        schemas.ObservedDefect.model_validate({key: value for key, value in example.items() if key != "evidence"})


def test_benign_fixture_failures_produce_reproducible_reports():
    assert find_spec("factory.defects"), "Benign fixture defect detection is missing"
    from factory import defects

    def observe(value):
        if value == 0:
            raise ValueError("Zero was rejected")
        return value in {1, 2}

    cases = [defects.FixtureCase("lower-bound", 0, True), defects.FixtureCase("routine", 1, True),
             defects.FixtureCase("invalid", -1, "invalid"), defects.FixtureCase("sequence", "save-before-start", "rejected")]
    reports = defects.detect_fixture_defects(observe, cases, requirement_ids=["REQ-003"], seed=37)
    assert len(reports) == 3 and all(item.reproducible and item.evidence for item in reports)
    assert reports[0].requirement_ids == ["REQ-003"] and "ValueError" in reports[0].actual_behavior
    assert reports[0].steps_to_reproduce and "lower-bound" in reports[0].steps_to_reproduce[0]
    assert defects.replay_fixture_defect(observe, reports[0]) == {"outcome": "error", "type": "ValueError", "message": "Zero was rejected"}
    print("OBSERVED_FIXTURE_DEFECT=" + json.dumps(reports[0].model_dump(), sort_keys=True))


def test_seeded_boundary_samples_are_repeatable_and_bounded():
    assert find_spec("factory.defects"), "Benign fixture defect detection is missing"
    from factory import defects

    first = defects.boundary_samples(-4, 4, seed=72, count=10)
    assert first == defects.boundary_samples(-4, 4, seed=72, count=10)
    assert first[:4] == [-5, -4, 4, 5] and len(first) == 10
    with pytest.raises(ValueError):
        defects.boundary_samples(-4, 4, seed=72, count=5000)


def test_unserializable_fixture_returns_are_replayable_defects():
    assert find_spec("factory.defects"), "Benign fixture defect detection is missing"
    from factory import defects

    value = defects.boundary_samples(-4, 4, seed=72, count=4)[0]
    observe = lambda number: {number}
    report, = defects.detect_fixture_defects(observe, [defects.FixtureCase("generated-boundary", value, [])],
                                            requirement_ids=["REQ-003"], seed=72)
    assert report.reproducible and report.evidence[0]["seed"] == 72 and report.evidence[0]["input"] == value
    assert defects.replay_fixture_defect(observe, report)["type"] == "TypeError"
