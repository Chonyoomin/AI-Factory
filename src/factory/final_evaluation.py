from collections.abc import Mapping, Sequence
from typing import Any

from factory.config import FactoryError
from factory.persistence import Store, fingerprint


AREAS = ("requirements_coverage", "functional_results", "user_simulation", "regression", "security_findings",
         "execution_compliance", "unresolved_defects", "resources", "release_risks")


def assess_candidate(
    store: Store, project_id: str, revision: str, *, independent: Mapping[str, str | Sequence[str]],
    mandatory: Sequence[str],
) -> dict[str, Any]:
    project = store.get(project_id)
    current = fingerprint({"head": project.head, "inventory": project.inventory})
    accepted = {current}
    if project.inventory == project.baseline:
        accepted.add(project.head)
    if not project.candidate or not revision or revision not in accepted:
        raise FactoryError("Final assessment requires the current registered candidate revision")
    available = set(store.artifact_names(project_id))
    gaps = []

    def read(area, ref):
        if ref not in available:
            gaps.append({"area": area, "status": "missing", "artifact": ref})
            return None
        value = store.artifact(project_id, ref)
        if not isinstance(value, dict) or value.get("revision") != revision:
            gaps.append({"area": area, "status": "stale", "artifact": ref})
            return None
        return value

    evaluations = {}
    for area in AREAS:
        refs = independent.get(area, [])
        refs = [refs] if isinstance(refs, str) else list(dict.fromkeys(refs))
        if not refs:
            gaps.append({"area": area, "status": "missing", "artifact": None})
        valid = []
        for ref in refs:
            value = read(area, ref)
            if value is None:
                continue
            if not isinstance(value.get("outcome"), str) or not value["outcome"].strip() or not value.get("evidence"):
                gaps.append({"area": area, "status": "missing", "artifact": ref})
                continue
            valid.append((ref, value))
        if len({value["outcome"] for _, value in valid}) > 1:
            gaps.append({"area": area, "status": "conflicting", "artifacts": [ref for ref, _ in valid]})
        elif valid:
            ref, value = valid[0]
            evaluations[area] = {"artifact": ref, "outcome": value["outcome"],
                                 "evidence": value["evidence"], "corroboration": [ref for ref, _ in valid[1:]]}

    validation = []
    if not mandatory:
        gaps.append({"area": "deterministic", "status": "missing", "artifact": None})
    for ref in dict.fromkeys(mandatory):
        value = read("deterministic", ref)
        if value is None:
            continue
        if (not value.get("command") or type(value.get("exit_code")) is not int
                or type(value.get("timed_out")) is not bool or not value.get("source")):
            gaps.append({"area": "deterministic", "status": "missing", "artifact": ref})
            continue
        validation.append({"artifact": ref, **{key: value[key] for key in ("command", "exit_code", "timed_out", "source")},
                           "passed": value["exit_code"] == 0 and not value["timed_out"]})

    return {"project": project_id, "revision": revision, "complete": not gaps, "advisory": True,
            "mandatory_checks_passed": bool(validation) and all(item["passed"] for item in validation)
                                        and not any(item["area"] == "deterministic" for item in gaps),
            "promotion_authorized": False, "deterministic": validation, "independent": evaluations, "gaps": gaps}
