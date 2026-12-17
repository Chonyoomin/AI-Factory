import ast
import json
import re
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile

from factory.config import FactoryError, Settings
from factory.doctor import doctor
from factory.orchestration import EVALUATORS, Workflow
from factory.persistence import Project, Store, encode, fingerprint
from factory.schemas import (
    AgentTask,
    ReleaseApproval,
    ReleaseCandidate,
    ReleaseEvidence,
    Validation,
)
from factory.security import Git, Workspace, assert_disjoint, digest
from factory.skills import Skills


async def prepare_handoff(
    settings: Settings,
    store: Store,
    verified_project: str,
    base: Path,
    *,
    external_models: bool,
    budget_microusd: int,
    subscription_call_limit: int = 0,
) -> dict[str, Any]:
    evidence = store.get(verified_project)
    if evidence.status != "complete":
        raise FactoryError("A completed independent benchmark project is required before handoff")
    if evidence.subscription_mode != settings.subscriptions:
        raise FactoryError("Handoff must use the verified benchmark's billing profile")
    records = store.records(verified_project)
    if not any(
        record.kind == "validation"
        and record.data.get("phase") == "validation"
        and record.data.get("result", {}).get("environment", "").startswith("docker:")
        for record in records
    ):
        raise FactoryError("The benchmark lacks verified Docker validation evidence")
    if settings.subscriptions:
        required = {
            key for key in settings.active_models if settings.models.models[key].subscription
        }
        observed = {
            record.data.get("model")
            for record in records
            if record.kind == "model"
            and record.data.get("controls", {}).get("billing") == "subscription"
        }
        if required - observed:
            raise FactoryError("The benchmark lacks live evidence for an active subscription")
    report = await doctor(settings, probe=True, benchmark_local=True)
    if (
        not str(report["docker"]).startswith("sha256:")
        or not all(item["healthy"] for item in report["models"].values())
        or not any("benchmark" in item for item in report["models"].values())
    ):
        raise FactoryError("The current environment did not pass live provider and Docker checks")
    git = Git(settings.root)
    _, revision = git.identity()
    if not revision or git.call("status", "--porcelain=v1").strip():
        raise FactoryError("Commit the verified bootstrap before creating its immutable snapshot")
    base = base.resolve(strict=True)
    runtime = base / "factory-bootstrap"
    development = base / "factory-development"
    execution = base / "factory-candidate-runtime"
    for destination in (runtime, development, execution):
        for occupied in (settings.root, store.home, Path(evidence.workspace)):
            assert_disjoint(destination, occupied)
    if any(path.exists() or path.is_symlink() for path in (runtime, development, execution)):
        raise FactoryError("Choose an empty handoff parent directory")
    prds = settings.root / "PRD"
    try:
        prd_inputs = {
            f"PRD/{name}": (prds / name).read_bytes()
            for name in ("PRD-01-BOOTSTRAP.pdf", "PRD-02-FACTORY.pdf")
        }
    except OSError as exc:
        raise FactoryError("Supply both local PRDs in the bootstrap's PRD directory") from exc
    git.call(
        "worktree",
        "add",
        "-b",
        f"codex/factory-candidate-{revision[:10]}",
        str(development),
        revision,
    )
    archive = git.call("archive", "--format=zip", revision)
    runtime.mkdir()
    manifest = {}
    with ZipFile(BytesIO(archive)) as bundle:
        for item in bundle.infolist():
            path = runtime / item.filename
            if not path.resolve().is_relative_to(runtime):
                raise FactoryError("Archive content escaped the bootstrap snapshot")
            if item.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            blob = bundle.read(item)
            path.write_bytes(blob)
            path.chmod(0o444)
            manifest[item.filename] = digest(blob)
    for relative_path, blob in prd_inputs.items():
        if relative_path in manifest:
            continue
        path = runtime / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        path.chmod(0o444)
        manifest[relative_path] = digest(blob)
    execution.mkdir()
    record = {"bootstrap_revision": revision, "benchmark": verified_project, "files": manifest}
    manifest_path = runtime / "BOOTSTRAP-MANIFEST.json"
    manifest_path.write_text(encode(record), encoding="utf-8")
    manifest_path.chmod(0o444)
    frozen_settings = Settings(runtime, subscriptions=settings.subscriptions)
    candidate_store = Store(execution / "state")
    project = Workflow(frozen_settings, candidate_store).register(
        "factory-v1",
        development,
        prd=runtime / "PRD/PRD-02-FACTORY.pdf",
        references=[runtime / "PRD/PRD-01-BOOTSTRAP.pdf"],
        candidate=True,
        external_models=external_models,
        budget_microusd=budget_microusd,
        subscription_call_limit=subscription_call_limit,
    )
    candidate_store.checkpoint(
        project,
        "frozen_bootstrap_attached",
        {"revision": revision},
        {FROZEN_BOOTSTRAP_ARTIFACT: {
            "baseline_revision": revision,
            "baseline_manifest_sha256": digest(manifest_path.read_bytes()),
        }},
    )
    record.pop("files")
    return {
        **record,
        "project": project.id,
        "bootstrap": str(runtime),
        "development": str(development),
        "state": str(candidate_store.home),
    }


COMPATIBILITY_ARTIFACT = "BOOTSTRAP_COMPATIBILITY.json"
FROZEN_BOOTSTRAP_ARTIFACT = "FROZEN_BOOTSTRAP.json"

ADAPTER_CLASSES = {
    "src/factory/models.py": ("Adapter", "HTTPAdapter"),
    "src/factory/subscriptions.py": ("SubscriptionAdapter",),
}


def _adapter_contracts(root: Path) -> dict[str, dict[str, str]]:
    interfaces: dict[str, dict[str, str]] = {}
    for filename, classes in ADAPTER_CLASSES.items():
        tree = ast.parse((root / filename).read_text(encoding="utf-8"))
        for item in tree.body:
            if isinstance(item, ast.ClassDef) and item.name in classes:
                interfaces[item.name] = {
                    method.name: ast.dump(method.args) + " -> " + ast.dump(method.returns)
                    for method in item.body
                    if isinstance(method, ast.AsyncFunctionDef)
                    and method.name in {"health", "generate"}
                    and method.returns is not None
                }
    if set(interfaces) != {name for classes in ADAPTER_CLASSES.values() for name in classes} or any(
        set(methods) != {"health", "generate"} for methods in interfaces.values()
    ):
        raise FactoryError("Bootstrap adapter compatibility requires health and generate contracts")
    return interfaces


def bootstrap_compatibility(frozen: Path, candidate: Path, *, subscriptions: bool = False) -> dict[str, Any]:
    """Compare the candidate contracts with the recorded frozen bootstrap."""
    frozen = frozen.resolve()
    assert_disjoint(frozen, candidate.resolve())
    try:
        manifest_bytes = (frozen / "BOOTSTRAP-MANIFEST.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        revision = manifest["bootstrap_revision"]
        files = manifest["files"]
        if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40,64}", revision) is None:
            raise ValueError("invalid frozen revision")
        required_files = {"AGENTS.md", "MODELS.md", "SKILLS.md", *ADAPTER_CLASSES}
        if not isinstance(files, dict) or not required_files <= files.keys():
            raise ValueError("missing frozen contract files")
        for filename, checksum in files.items():
            path = (frozen / filename).resolve(strict=True)
            if not path.is_relative_to(frozen) or digest(path.read_bytes()) != checksum:
                raise ValueError("frozen file checksum mismatch")
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise FactoryError("A verified frozen bootstrap manifest is required for compatibility") from exc
    baseline = Settings(frozen, subscriptions=subscriptions)
    proposed = Settings(candidate, subscriptions=subscriptions)
    baseline_skills = Skills(baseline)
    candidate_skills = Skills(proposed)
    baseline_skills.verify()
    candidate_skills.verify()
    roles = sorted(baseline.agents.agents)
    skills = sorted(baseline.skills.skills)
    required_skills = {"caveman", "grill-me", "improve-codebase-architecture", "prd-to-issues", "tdd", "write-a-prd"}
    role_match = all(
        role in proposed.agents.agents
        and baseline.agents.agents[role].output == proposed.agents.agents[role].output
        and set(baseline.agents.agents[role].tools) <= set(proposed.agents.agents[role].tools)
        for role in roles
    )
    skills_match = required_skills <= set(skills) <= set(proposed.skills.skills) and role_match and all(
        set(baseline_skills.assigned(role)) <= set(candidate_skills.assigned(role)) for role in roles
    )
    adapters = _adapter_contracts(frozen)
    adapter_match = adapters == _adapter_contracts(candidate) and all(
        name in proposed.models.models
        and spec.provider == proposed.models.models[name].provider
        and spec.structured == proposed.models.models[name].structured
        and spec.subscription == proposed.models.models[name].subscription
        for name, spec in baseline.models.models.items()
    )
    checks = {"registry_lookup": role_match, "model_adapter_contracts": adapter_match, "required_skills": skills_match}
    if not all(checks.values()):
        failed = ", ".join(key for key, passed in checks.items() if not passed)
        raise FactoryError("Bootstrap compatibility failed for " + failed)
    return {"baseline_revision": revision, "baseline_manifest_sha256": digest(manifest_bytes),
            "roles": roles, "adapters": sorted(adapters), "skills": skills, "checks": checks}


RELEASE_ARTIFACT = "RELEASE_CANDIDATE.json"
RELEASE_HANDOFF = "RELEASE_HANDOFF.json"


def release_candidate(
    project: Project, task: AgentTask, revision: str, checkpoint: dict[str, Any]
) -> ReleaseCandidate:
    def evidence(artifact: str, value: Any) -> ReleaseEvidence:
        return ReleaseEvidence(artifact=f"{task.task_id}-{artifact}.json", sha256=fingerprint(value))

    functionality = checkpoint["evaluation"][EVALUATORS.index("functional_evaluator")]
    return ReleaseCandidate(
        project_id=project.id,
        task_id=task.task_id,
        revision=revision,
        checkpoint_fingerprint=fingerprint(checkpoint),
        deterministic_validation=evidence("validation", checkpoint["validation"]),
        independent_review=evidence("review", checkpoint["review"]),
        observed_functionality=evidence("functional_evaluator", functionality),
        final_recommendation=evidence("final_evaluator", checkpoint["final"]),
    )


def verify_release_handoff(
    workflow: Workflow, project_id: str, approval: ReleaseApproval | None
) -> ReleaseCandidate:
    """Read and verify a handoff in the trusted operator process."""
    store = workflow.store
    with store.lock(project_id):
        project = store.get(project_id)
        if not project.candidate or project.status != "complete" or not project.head:
            raise FactoryError("A completed candidate is required for release handoff")
        saved = ReleaseCandidate.model_validate(store.artifact(project.id, RELEASE_ARTIFACT))
        exact = fingerprint(saved.model_dump())
        if project.supervised and RELEASE_HANDOFF not in store.artifact_names(project.id):
            store.log(project.id, "approval_required", gate="release", fingerprint=exact, revision=project.head)
        if (
            approval is None
            or not approval.approved
            or not approval.actor.strip()
            or approval.project_id != project.id
            or approval.revision != project.head
            or approval.evidence_fingerprint != exact
        ):
            if project.supervised:
                store.log(project.id, "release_approval_denied", gate="release", revision=project.head,
                          outcome="missing" if approval is None else "rejected_or_stale")
            raise FactoryError("Release handoff requires matching operator approval")
        ws = Workspace(Path(project.workspace), workflow.settings.security)
        with store.lock(f"workspace:{ws.root}"):
            workflow._assert_snapshot(project, ws)
            git = Git(ws.root)
            git.assert_index_clean(project.head)
            if project.supervised:
                assert_disjoint(ws.root, workflow.settings.root)
                assert_disjoint(ws.root, store.home)
                workflow._require_managed_release_evaluation(project, required=True)
            tasks = workflow._task_plan(project)
            task = tasks[-1]
            if project.task_index != len(tasks):
                raise FactoryError("The release candidate has unfinished tasks")
            checkpoint_key = f"{task.task_id}-checkpoint.json"
            recorded_checkpoint = store.artifact(project.id, checkpoint_key)
            if (
                not isinstance(recorded_checkpoint, dict)
                or recorded_checkpoint.get("commit") != project.head
            ):
                raise FactoryError("The release revision does not match the final checkpoint")
            parent = git.call("show", "-s", "--format=%P", project.head).decode().strip()
            reviewed = project.model_copy(update={"head": parent or None})
            checkpoint = workflow._checkpoint_value(reviewed, task)
            workflow._approval(project, "checkpoint", checkpoint)
            expected = release_candidate(project, task, project.head, checkpoint)
            message = git.call("show", "-s", "--format=%B", project.head).decode().strip()
            if (
                saved != expected
                or message != f"Factory task {task.task_id}\n\nFactory-Approval: {expected.checkpoint_fingerprint}"
            ):
                raise FactoryError("Release evidence does not match the approved Git checkpoint")
            validation = [Validation.model_validate(item) for item in checkpoint["validation"]]
            runner_image = workflow.runner.check(ws)
            if (
                not validation
                or [run.command for run in validation] != task.validation_commands
                or not runner_image.startswith("sha256:")
                or any(run.environment != f"docker:{runner_image}" for run in validation)
            ):
                raise FactoryError("Release evidence requires the approved Docker image and checks")
            receipt = {"candidate": expected.model_dump(), "approval": approval.model_dump()}
            artifacts: dict[str, Any] = {RELEASE_HANDOFF: receipt}
            frozen = workflow._get(project, FROZEN_BOOTSTRAP_ARTIFACT, None)
            if frozen is not None or (workflow.settings.root / "BOOTSTRAP-MANIFEST.json").is_file():
                comparison = bootstrap_compatibility(workflow.settings.root, ws.root, subscriptions=workflow.settings.subscriptions)
                if frozen is not None and any(comparison[field] != value for field, value in frozen.items()):
                    raise FactoryError("Bootstrap compatibility evidence is for a different frozen baseline")
                artifacts[COMPATIBILITY_ARTIFACT] = {**comparison, "candidate_revision": project.head}
            previous = workflow._get(project, RELEASE_HANDOFF, None)
            if previous is None:
                details = {"revision": expected.revision}
                if project.supervised:
                    details.update(gate="release", fingerprint=exact, outcome="approved", actor=approval.actor)
                store.checkpoint(
                    project,
                    "release_handoff_verified",
                    details,
                    artifacts,
                )
            elif previous != receipt:
                raise FactoryError("The recorded handoff does not match this release approval")
            return expected


def export_product_handoff(
    workflow: Workflow,
    project_id: str,
    approval: ReleaseApproval | None,
    destination: Path,
    *,
    artifacts: tuple[str, ...],
    install: tuple[str, ...],
    run: tuple[str, ...],
) -> dict[str, Any]:
    """Export selected product files from an approved revision for standalone delivery."""
    if not run:
        raise FactoryError("A standalone run command is required")
    for command in (install, run):
        if (
            not isinstance(command, tuple | list)
            or any(not isinstance(argument, str) or "\x00" in argument for argument in command)
            or (command and not command[0].strip())
        ):
            raise FactoryError("Delivery commands must be argument vectors")
    if not isinstance(artifacts, tuple | list) or not artifacts:
        raise FactoryError("Select the files required to install and run the product")

    project = workflow.store.get(project_id)
    workspace = Workspace(Path(project.workspace), workflow.settings.security)
    manifest = "DELIVERY.json"
    seen = {manifest.casefold()}
    for artifact in artifacts:
        if not isinstance(artifact, str):
            raise FactoryError("Delivery artifacts must be relative file paths")
        parts = workspace.parts(artifact)
        if artifact.casefold() in seen or parts[0].casefold() == manifest.casefold():
            raise FactoryError("Delivery artifacts must be unique and cannot use the manifest name")
        seen.add(artifact.casefold())

    try:
        target = destination.parent.resolve(strict=True) / destination.name
    except OSError as exc:
        raise FactoryError("Delivery requires an existing parent directory") from exc
    for occupied in (workspace.root, workflow.settings.root, workflow.store.home):
        assert_disjoint(target, occupied)
    if target.exists() or target.is_symlink():
        raise FactoryError("Choose a new directory for standalone delivery")

    candidate = verify_release_handoff(workflow, project_id, approval)
    git = Git(workspace.root)
    checksums: dict[str, str] = {}
    receipt: dict[str, Any] = {
        "version": 1, "revision": candidate.revision, "artifacts": checksums,
        "install": list(install), "run": list(run),
    }
    try:
        with TemporaryDirectory(prefix=".factory-delivery-", dir=target.parent) as temporary:
            bundle = Path(temporary) / "bundle"
            bundle.mkdir()
            for artifact in artifacts:
                entry = git.call(
                    "--literal-pathspecs", "ls-tree", "-z", candidate.revision, "--", artifact,
                )
                metadata, _, name = entry.partition(b"\t")
                fields = metadata.split()
                if (
                    len(fields) != 3
                    or fields[0] not in (b"100644", b"100755")
                    or fields[1] != b"blob"
                    or name != artifact.encode("utf-8") + b"\0"
                ):
                    raise FactoryError(f"Delivery artifact must be a committed regular file: {artifact}")
                content = git.call("cat-file", "blob", fields[2].decode("ascii"))
                path = bundle / artifact
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                if fields[0] == b"100755":
                    path.chmod(0o755)
                checksums[artifact] = digest(content)
            (bundle / manifest).write_text(encode(receipt), encoding="utf-8")
            if target.exists() or target.is_symlink():
                raise FactoryError("Choose a new directory for standalone delivery")
            bundle.rename(target)
    except OSError as exc:
        raise FactoryError("Could not write the standalone delivery") from exc
    return receipt
