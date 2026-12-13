import re
from pathlib import Path
from typing import Any

from factory.config import FactoryError, Settings
from factory.persistence import Project, fingerprint, redact
from factory.schemas import Approval
from factory.security import Workspace, assert_disjoint


def assessment_fingerprint(project: Project, workspace: Workspace, bootstrap: Path) -> str:
    return fingerprint({"project": project.id, "revision": project.head, "candidate": str(workspace.root),
                        "bootstrap": str(bootstrap.resolve()), "inventory": project.inventory,
                        "policy": workspace.config.model_dump()})


def _control(check: str, outcome: str, *evidence: str) -> dict[str, Any]:
    return {"check": check, "outcome": outcome, "evidence": list(evidence)}


def _package(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).casefold()


def evaluate_security(
    project: Project, workspace: Workspace, bootstrap: Path, *, approval: Approval | None,
    dependencies: dict[str, str] | None = None, advisories: list[dict[str, Any]] | None = None,
    settings: Settings | None = None, inspection_paths: tuple[str, ...] = (),
) -> dict[str, Any]:
    if approval is None or approval.gate != "plan" or not approval.approved or not approval.actor.strip():
        raise FactoryError("A recorded operator approval is required for the defensive assessment")
    revision = assessment_fingerprint(project, workspace, bootstrap)
    if approval.fingerprint != revision:
        raise FactoryError("The operator approval does not match the defensive assessment boundary")
    if not project.candidate or workspace.root != Path(project.workspace).resolve(strict=True):
        raise FactoryError("Security evaluation requires the registered isolated candidate")
    assert_disjoint(bootstrap.resolve(strict=True), workspace.root)
    current = workspace.snapshot()
    if current != project.inventory:
        raise FactoryError("The isolated candidate inventory changed since approval")

    controls = {
        "authorization": _control("Verify operator approval", "verified", f"approval:{approval.fingerprint}"),
        "authentication": _control("Inspect recorded authentication evidence", "not_assessed", "No authentication fixture was supplied"),
        "input_validation": _control("Verify registered workspace path policy", "verified", "Registered Workspace validated all inventory paths"),
        "workspace_isolation": _control("Compare canonical bootstrap and candidate roots", "verified", "Absolute roots are disjoint; candidate inventory matches approval"),
    }

    exposure = []
    for path in inspection_paths:
        if path not in current:
            raise FactoryError("Static inspection paths must belong to the approved candidate inventory")
        source = workspace.read(path).decode(errors="replace")
        if redact(source) != source:
            exposure.append(path)
    controls["information_exposure"] = _control("Check selected static files for configured sensitive-value patterns",
        "finding" if exposure else "verified" if inspection_paths else "not_assessed",
        *(exposure or inspection_paths or ("No static content scope was supplied",)))

    matches = []
    if dependencies is not None and advisories is not None:
        installed = {_package(name): version for name, version in dependencies.items()}
        for item in advisories:
            if (not isinstance(item.get("id"), str) or not isinstance(item.get("package"), str)
                    or not isinstance(item.get("evidence"), str) or not isinstance(item.get("versions"), list)
                    or not all(isinstance(version, str) for version in item["versions"])):
                raise FactoryError("Supplied advisory records require an ID, package, exact version list, and evidence")
            if installed.get(_package(item["package"])) in item["versions"]:
                matches.append(f"{item['id']}: {item['evidence']}")
    controls["dependency_vulnerabilities"] = _control("Match exact versions against supplied advisory data",
        "finding" if matches else "verified" if dependencies is not None and advisories is not None else "not_assessed",
        *(matches or ("No exact version matched the supplied advisories" if dependencies is not None and advisories is not None
                     else "No complete dependency and advisory inputs were supplied",)))

    writes = {"apply_patch", "create_file", "store_artifact", "execute_command", "run_tests", "launch_application"}
    if settings is None or settings.security != workspace.config:
        controls["tool_permissions"] = _control("Inspect configured security evaluator permissions", "not_assessed",
                                                 "No matching operator configuration was supplied")
    else:
        assigned = set(settings.agents.agents["security_evaluator"].tools)
        forbidden = sorted(writes & assigned)
        controls["tool_permissions"] = _control("Inspect configured security evaluator permissions",
            "finding" if forbidden else "verified", *(forbidden or sorted(assigned) or ["No tools granted"]))
    controls["prompt_injection"] = _control("Review treatment of candidate text as untrusted data", "not_assessed",
        "This static evaluator does not dispatch candidate text to a model. No independent prompt policy receipt was supplied.")
    return {"project_id": project.id, "revision": project.head, "authorization": revision, "controls": controls}
