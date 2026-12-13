import json
from importlib.util import find_spec

import pytest

from factory.config import FactoryError
from factory.persistence import Project, Store


@pytest.fixture
def case(tmp_path):
    store = Store(tmp_path / "state")
    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir()
    project = Project(id="regression-fixture", workspace=str(workspace), branch="refs/heads/fixture",
                      head="a" * 40, stage="evaluation", budget_microusd=0)
    store.register(project, {"verified.json": {"requirement": "REQ-8", "input": 2, "actual": 4, "passed": True}})
    return store, project


def test_verified_baseline_survives_reopen_and_rejects_replacement(case):
    assert find_spec("factory.regression"), "Verified regression suite is missing"
    from factory.regression import RegressionSuite

    store, project = case
    suite = RegressionSuite(store)
    baseline = suite.register_verified(project.id, "double", "verified.json")
    reopened = RegressionSuite(Store(store.home))
    assert reopened.baseline(project.id, "double") == baseline
    store.checkpoint(project, "fixture_changed_observation", artifacts={"another.json": {
        "requirement": "REQ-8", "input": 2, "actual": 8, "passed": True,
    }})
    with pytest.raises(FactoryError, match="replace|verified"):
        reopened.register_verified(project.id, "double", "another.json")


def test_corrected_fixture_reruns_the_original_defect_and_links_outcomes(case):
    assert find_spec("factory.regression"), "Verified regression suite is missing"
    from factory.defects import FixtureCase, detect_fixture_defects
    from factory.regression import RegressionSuite

    store, project = case
    report, = detect_fixture_defects(lambda value: value, [FixtureCase("two", 2, 4)], requirement_ids=["REQ-8"], seed=17)
    store.checkpoint(project, "fixture_bug_report", artifacts={"defect.json": report.model_dump()})
    suite = RegressionSuite(store)
    suite.register_verified(project.id, "double", "verified.json")
    observed = []

    def corrected(value):
        observed.append(value)
        return value * 2

    result = suite.replay_defect(project.id, "defect.json", corrected)
    assert observed == [2] and result["outcome"] == "fixed"
    assert result["defect_id"] == report.bug_id and result["evidence_ref"] == "defect.json"
    assert result["before"]["value"] == 2 and result["after"]["value"] == 4
    assert RegressionSuite(Store(store.home)).baseline(project.id, "double")["expected"] == 4
    print("REGRESSION_REPLAY=" + json.dumps(result, sort_keys=True))


def test_independent_behavior_change_is_reported_against_the_verified_baseline(case):
    assert find_spec("factory.regression"), "Verified regression suite is missing"
    from factory.regression import RegressionSuite

    store, project = case
    suite = RegressionSuite(store)
    baseline = suite.register_verified(project.id, "double", "verified.json")
    drift = suite.observe(project.id, "double", lambda value: value * 3)
    assert drift["outcome"] == "regression" and drift["expected"] == 4
    assert drift["actual"]["value"] == 6 and drift["evidence_ref"] == "verified.json"
    assert suite.baseline(project.id, "double") == baseline
    print("REGRESSION_DRIFT=" + json.dumps(drift, sort_keys=True))
