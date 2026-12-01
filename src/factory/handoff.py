from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from factory.config import FactoryError, Settings
from factory.doctor import doctor
from factory.orchestration import Workflow
from factory.persistence import Store, encode
from factory.security import Git, assert_disjoint, digest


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
    record.pop("files")
    return {
        **record,
        "project": project.id,
        "bootstrap": str(runtime),
        "development": str(development),
        "state": str(candidate_store.home),
    }
