import re
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import BinaryIO, get_args

from factory.config import FactoryError, ValidationProfile
from factory.persistence import redact
from factory.schemas import FailureEvidence, FailureKind, ProfileCheckResult, Tool, Validation, ValidationCategory
from factory.security import Git, Workspace

OUTPUT_LIMIT = 12_000


RECOVERY_ACTIONS = {
    "insufficient_reasoning": "review_reasoning",
    "missing_context": "retrieve_context",
    "truncated_output": "compact_output",
    "invalid_schema": "repair_schema",
    "implementation_defect": "correct_implementation",
    "tool_failure": "repair_tool_use",
    "infrastructure_failure": "restore_infrastructure",
    "missing_capability": "verify_capability",
    "unresolved_requirement": "clarify_requirement",
}


class RecoverableFailure(FactoryError):
    """A trusted failure observation that can enter the workflow's recovery policy."""

    def __init__(
        self, kind: FailureKind, detail: str, *, missing_context: list[str] | None = None,
        reasoning_justification: str | None = None,
    ):
        super().__init__(detail)
        self.evidence = FailureEvidence(
            kind=kind, action=RECOVERY_ACTIONS[kind], detail=redact(detail),
            missing_context=missing_context or [],
            reasoning_justification=redact(reasoning_justification) if reasoning_justification else None,
        )


def task_git(workspace: Workspace) -> Git:
    git = Git(workspace.root)
    if git.call("config", "--name-only", "--get-regexp", r"^(filter|merge)\.", optional=True):
        raise FactoryError("Task worktrees require a repository without custom merge drivers or filters")
    return git


def merge_task_tree(git: Git, target: str, change: str) -> str | None:
    result = git.call("merge-tree", "--write-tree", target, change, optional=True)
    if not result:
        return None
    tree = result.decode().splitlines()[0]
    if git.call("cat-file", "-t", tree).strip() != b"tree":
        raise FactoryError("Git did not return a valid integration tree")
    return tree


def bounded_read(stream: BinaryIO, data: bytearray) -> None:
    with stream:
        while chunk := stream.read(4096):
            data.extend(chunk[: max(0, OUTPUT_LIMIT - len(data))])


class DockerRunner:
    def check(self, workspace: Workspace) -> str:
        try:
            server = subprocess.run(
                ["docker", "info", "--format", "{{.OSType}}"],
                capture_output=True,
                timeout=12,
                check=False,
            )
            if server.returncode or server.stdout.strip() != b"linux":
                raise RecoverableFailure("infrastructure_failure", "A reachable Linux Docker daemon is required")
            image = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", workspace.config.image],
                capture_output=True,
                timeout=12,
                check=False,
                text=True,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RecoverableFailure("infrastructure_failure", "Docker or its daemon is unavailable") from exc
        identifier = image.stdout.strip()
        if image.returncode or not identifier.startswith("sha256:"):
            raise FactoryError("Build or load the configured runner image before executing")
        return identifier

    def run(self, workspace: Workspace, command: list[str], tool: Tool) -> Validation:
        config = workspace.config
        if not any(
            command == spec.argv and tool in spec.tools for spec in config.commands.values()
        ):
            raise FactoryError("Command and arguments are outside the tool allowlist")
        image = self.check(workspace)
        with tempfile.TemporaryDirectory(prefix="factory-run-") as name:
            snapshot = Path(name) / "source"
            snapshot.mkdir(mode=0o755)
            workspace.snapshot(snapshot)
            mount_source = str(snapshot)
            if "," in mount_source:
                raise FactoryError("Docker snapshot path cannot contain a comma")
            container = f"ai-factory-{uuid.uuid4().hex}"
            args = [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--name",
                container,
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--user=65534:65534",
                "--log-driver=none",
                f"--cpus={config.cpus}",
                f"--memory={config.memory}",
                f"--memory-swap={config.memory}",
                f"--pids-limit={config.pids}",
                "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m",
                "--workdir=/project",
                "--env=HOME=/tmp",
                "--env=PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
                "--mount",
                f"type=bind,src={mount_source},dst=/project,readonly",
                "--entrypoint",
                command[0],
                image,
                *command[1:],
            ]
            start = time.monotonic()
            try:
                process = subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
            except OSError as exc:
                raise RecoverableFailure("infrastructure_failure", "Docker could not launch the isolated command") from exc
            assert process.stdout is not None and process.stderr is not None
            stdout, stderr = bytearray(), bytearray()
            readers = [
                threading.Thread(target=bounded_read, args=(stream, data), daemon=True)
                for stream, data in ((process.stdout, stdout), (process.stderr, stderr))
            ]
            for reader in readers:
                reader.start()
            timed_out = False
            try:
                code = process.wait(timeout=config.timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                code = 124
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                    try:
                        subprocess.run(
                            ["docker", "rm", "--force", container],
                            capture_output=True,
                            timeout=10,
                            check=False,
                        )
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        raise FactoryError(
                            "Timed-out Docker container cleanup could not be verified"
                        ) from exc
                for reader in readers:
                    reader.join(timeout=5)
            return Validation(
                command=command,
                environment=f"docker:{image}",
                exit_code=code,
                stdout=redact(stdout.decode(errors="replace")),
                stderr=redact(stderr.decode(errors="replace")),
                duration_ms=round((time.monotonic() - start) * 1000),
                timed_out=timed_out,
            )


def protected_profile_path(path: str) -> bool:
    parts = Path(path.casefold()).parts
    if not parts:
        return False
    name = parts[-1]
    protected_directories = {
        "config", "configs", ".github", ".gitlab", "policy", "policies", "security",
        "requirements", "constraints", "dependencies",
    }
    protected_names = {
        "agents.md", "models.md", "router.md", "github_push.md", "skills.md", "dockerfile",
        "security.md", "security.yaml", "security.yml", "security.json", "public_files.txt",
        "bootstrap-manifest.json", "pyproject.toml", "setup.py", "setup.cfg", "pipfile",
        "environment.yml", "environment.yaml", "package.json", "npm-shrinkwrap.json",
        "pnpm-workspace.yaml", "deno.json", "deno.jsonc", "go.mod", "go.sum", "cargo.toml",
        "gemfile", "composer.json", "pom.xml", "build.gradle", "build.gradle.kts",
        ".npmrc", ".yarnrc", ".yarnrc.yml", ".yarnrc.yaml", ".pre-commit-config.yaml",
        ".pre-commit-config.yml", ".python-version", ".node-version", ".nvmrc",
        "tox.ini", "noxfile.py", "manifest.in", "uv.toml", "pylock.toml",
    }
    return (
        bool(protected_directories.intersection(parts[:-1]))
        or parts == ("src", "factory", "security.py")
        or name in protected_names
        or name.startswith(("dockerfile.", "security-policy."))
        or name.endswith((".lock", ".lockb", ".lock.hcl", "-lock.json", "-lock.yaml", "-lock.yml"))
        or (name.endswith((".txt", ".in")) and (name.startswith(("requirements", "constraints"))
            or bool(re.search(r"[-_.](?:requirements|constraints)[-_.]", name))))
    )


def run_validation_profile(
    runner: DockerRunner, workspace: Workspace, profile: ValidationProfile, artifact: str
) -> list[ProfileCheckResult]:
    records = []
    for category in get_args(ValidationCategory):
        spec = profile.checks[category]
        if spec.command is None:
            continue
        command = workspace.config.commands.get(spec.command)
        if command is None or "run_tests" not in command.tools:
            raise FactoryError("A validation profile command is outside the runtime allowlist")
        try:
            result = runner.run(workspace, command.argv, "run_tests")
            if result.command != command.argv:
                raise FactoryError("The runner receipt does not match the authorized profile command")
        except FactoryError as exc:
            result = Validation(command=command.argv, environment="factory:runner", exit_code=1,
                                stdout="", stderr=redact(str(exc)), duration_ms=0)
        records.append(ProfileCheckResult(category=category, mandatory=spec.mandatory, result=result,
                                          artifact_references=[artifact]))
    return records


def _pytest_failure_details(lines: list[str], case: str, *, single: bool) -> list[str]:
    if single:
        return [line[1:].strip() for line in lines if line.startswith("E ")] + [
            line for line in lines if line.startswith(("AssertionError:", "Failed:"))
        ]
    sections: list[list[str]] = []
    current: list[str] | None = None
    for line in lines:
        heading = re.fullmatch(r"_{3,} (.+?) _{3,}", line)
        if heading:
            name = heading[1]
            current = [] if name == case or name.endswith("." + case) else None
            if current is not None:
                sections.append(current)
        elif line.startswith("==="):
            current = None
        elif current is not None and line.startswith("E "):
            current.append(line[1:].strip())
    return sections[0] if len(sections) == 1 else []


def expected_test_failure(
    runs: list[Validation], exit_codes: Mapping[tuple[str, ...], int | None], test_paths: Collection[str]
) -> bool:
    if not runs or not test_paths:
        return False
    for run in runs:
        if run.timed_out or run.exit_code != exit_codes.get(tuple(run.command)):
            return False
        lines = run.stdout.splitlines()
        failed = [line.removeprefix("FAILED ") for line in lines if line.startswith("FAILED ")]
        if not failed or any(line.startswith("ERROR ") for line in lines):
            return False
        expected = ("AssertionError", "Failed:", "assert ")
        for item in failed:
            node, _, detail = item.partition(" - ")
            if not any(node.startswith(path + "::") for path in test_paths):
                return False
            detail = detail.strip()
            if detail.startswith(expected):
                continue
            prefix = detail.removesuffix("...")
            if detail and (prefix == detail or len(prefix) < 3
                           or not any(marker.startswith(prefix) for marker in expected)):
                return False
            diagnostics = _pytest_failure_details(lines, node.rsplit("::", 1)[-1], single=len(failed) == 1)
            if not any(diagnostic.startswith(expected) for diagnostic in diagnostics):
                return False
            if any(re.match(r"(?:[A-Za-z_][\w.]*(?:Error|Exception)|Exception):", diagnostic)
                   and not diagnostic.startswith(expected) for diagnostic in diagnostics):
                return False
    return True
