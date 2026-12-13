from importlib.util import find_spec
import json
from pathlib import Path

import pytest

from factory.config import FactoryError, Settings
from factory.persistence import Project
from factory.schemas import Approval
from factory.security import Workspace


@pytest.fixture
def boundary(tmp_path):
    settings = Settings(Path(__file__).resolve().parents[2])
    candidate, bootstrap = tmp_path / "candidate", tmp_path / "bootstrap"
    candidate.mkdir()
    bootstrap.mkdir()
    ws = Workspace(candidate.resolve(), settings.security)
    project = Project(id="security-fixture", workspace=str(ws.root), stage="evaluation", branch="refs/heads/fixture",
                      head="a" * 40, candidate=True, budget_microusd=0, inventory=ws.snapshot())
    return project, ws, bootstrap.resolve()


def test_security_assessment_denies_missing_authorization_before_reading_candidate(boundary, monkeypatch):
    assert find_spec("factory.security_evaluation"), "Defensive security evaluator is missing"
    from factory import security_evaluation as audit

    project, ws, bootstrap = boundary
    monkeypatch.setattr(ws, "snapshot", lambda: pytest.fail("Missing authorization must stop before candidate reads"))
    with pytest.raises(FactoryError, match="authoriz|approval"):
        audit.evaluate_security(project, ws, bootstrap, approval=None)


def test_security_assessment_denies_overlapping_workspaces(boundary, monkeypatch):
    assert find_spec("factory.security_evaluation"), "Defensive security evaluator is missing"
    from factory import security_evaluation as audit

    project, ws, _ = boundary
    bootstrap = ws.root / "nested-bootstrap"
    bootstrap.mkdir()
    approval = Approval(gate="plan", approved=True, actor="Fixture operator",
                        fingerprint=audit.assessment_fingerprint(project, ws, bootstrap))
    monkeypatch.setattr(ws, "snapshot", lambda: pytest.fail("Overlapping boundaries must stop before candidate reads"))
    with pytest.raises(FactoryError, match="overlap|isolat|disjoint|separate"):
        audit.evaluate_security(project, ws, bootstrap, approval=approval)


def test_security_report_covers_all_controls_and_matches_only_approved_advisories(boundary):
    assert find_spec("factory.security_evaluation"), "Defensive security evaluator is missing"
    from factory import security_evaluation as audit

    project, ws, bootstrap = boundary
    approval = Approval(gate="plan", approved=True, actor="Fixture operator",
                        fingerprint=audit.assessment_fingerprint(project, ws, bootstrap))
    result = audit.evaluate_security(project, ws, bootstrap, approval=approval, settings=Settings(Path(__file__).resolve().parents[2]),
                                     dependencies={"example_lib": "1.0"},
                                     advisories=[{"id": "FIXTURE-1", "package": "example-lib", "versions": ["1.0"],
                                                  "evidence": "operator-approved synthetic advisory"}])
    matrix = result["controls"]
    assert set(matrix) == {"authorization", "authentication", "input_validation", "information_exposure",
                           "dependency_vulnerabilities", "workspace_isolation", "tool_permissions", "prompt_injection"}
    assert all(item["check"] and item["evidence"] for item in matrix.values())
    assert matrix["dependency_vulnerabilities"]["outcome"] == "finding"
    assert "FIXTURE-1" in str(matrix["dependency_vulnerabilities"]["evidence"])
    assert matrix["authentication"]["outcome"] == "not_assessed"
    assert matrix["tool_permissions"]["outcome"] == "verified"
    assert ws.snapshot() == project.inventory
    print("DEFENSIVE_SECURITY_MATRIX=" + json.dumps(result, sort_keys=True))
