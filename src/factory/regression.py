import re
from collections.abc import Callable
from typing import Any

from factory.config import FactoryError
from factory.defects import _observe, replay_fixture_defect
from factory.persistence import Store, fingerprint
from factory.schemas import ObservedDefect


class RegressionSuite:
    def __init__(self, store: Store):
        self.store = store

    @staticmethod
    def _key(scenario: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", scenario):
            raise FactoryError("Use a stable identifier for a verified regression scenario")
        return f"{scenario}-verified-baseline.json"

    def baseline(self, project_id: str, scenario: str) -> dict[str, Any]:
        return self.store.artifact(project_id, self._key(scenario))

    def register_verified(self, project_id: str, scenario: str, evidence_ref: str) -> dict[str, Any]:
        key = self._key(scenario)
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            evidence = self.store.artifact(project_id, evidence_ref)
            if (not isinstance(evidence, dict) or evidence.get("passed") is not True
                    or not isinstance(evidence.get("requirement"), str) or not evidence["requirement"].strip()
                    or "input" not in evidence or "actual" not in evidence):
                raise FactoryError("A passing observed fixture with a linked requirement, input and output is required")
            bound = {"scenario": scenario, "requirement": evidence["requirement"], "input": evidence["input"],
                     "expected": evidence["actual"], "evidence_ref": evidence_ref, "evidence_hash": fingerprint(evidence),
                     "verified_revision": project.head}
            if key in self.store.artifact_names(project_id):
                previous = self.store.artifact(project_id, key)
                if previous != bound:
                    raise FactoryError("Cannot replace a verified regression baseline with a later observation")
                return previous
            self.store.checkpoint(project, "regression_baseline_verified", {"scenario": scenario}, {key: bound})
            return bound

    def observe(self, project_id: str, scenario: str, run: Callable[[Any], Any]) -> dict[str, Any]:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            baseline = self.baseline(project_id, scenario)
            evidence = self.store.artifact(project_id, baseline["evidence_ref"])
            if fingerprint(evidence) != baseline["evidence_hash"]:
                raise FactoryError("Recorded baseline evidence changed after verification")
            actual = _observe(run, baseline["input"])
            expected = {"outcome": "return", "value": baseline["expected"]}
            result = {"scenario": scenario, "revision": project.head, "requirement": baseline["requirement"],
                      "outcome": "preserved" if fingerprint(actual) == fingerprint(expected) else "regression",
                      "expected": baseline["expected"], "actual": actual, "evidence_ref": baseline["evidence_ref"],
                      "baseline_ref": self._key(scenario), "baseline_revision": baseline["verified_revision"]}
            key = f"{scenario}-regression-{fingerprint(result)[:16]}.json"
            self.store.checkpoint(project, "regression_scenario_observed", {"scenario": scenario}, {key: result})
            return result

    def replay_defect(self, project_id: str, evidence_ref: str, run: Callable[[Any], Any]) -> dict[str, Any]:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            defect = ObservedDefect.model_validate(self.store.artifact(project_id, evidence_ref))
            receipt = next((item for item in defect.evidence if isinstance(item, dict)
                            and item.get("source") == "benign_fixture" and {"expected", "actual", "input"}.issubset(item)), None)
            if not defect.reproducible or receipt is None:
                raise FactoryError("A reproducible defect with recorded fixture evidence is required")
            observed = replay_fixture_defect(run, defect)
            outcome = "fixed" if fingerprint(observed) == fingerprint(receipt["expected"]) else "still_failing"
            result = {"defect_id": defect.bug_id, "requirement_ids": defect.requirement_ids, "revision": project.head,
                      "evidence_ref": evidence_ref, "outcome": outcome, "before": receipt["actual"],
                      "expected": receipt["expected"], "after": observed, "seed": receipt.get("seed")}
            key = f"{defect.bug_id}-regression-replay-{fingerprint(result)[:16]}.json"
            self.store.checkpoint(project, "regression_defect_replayed", {"defect": defect.bug_id}, {key: result})
            return result
