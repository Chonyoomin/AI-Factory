import hashlib
import os
import re
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from factory.config import FactoryError, SecurityConfig
from factory.schemas import AgentTask

PORTABLE_PART = re.compile(r"^[A-Za-z0-9_. -]+$")
DEVICE_NAME = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\.|$)", re.IGNORECASE)
SECRET_SUFFIXES = {".pem", ".key", ".pfx", ".p12", ".kdbx"}


def linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def assert_disjoint(first: Path, second: Path) -> None:
    if first.is_relative_to(second) or second.is_relative_to(first):
        raise FactoryError("Workspace and bootstrap runtime/state must be separate directories")


class Workspace:
    def __init__(self, root: Path, config: SecurityConfig):
        if root.resolve(strict=True) != root or linked(root.lstat()):
            raise FactoryError("Registered workspace moved or became a link")
        self.root = root
        self.config = config
        self.protected = {name.casefold() for name in config.protected_names}

    def forbidden(self, part: str) -> bool:
        value = part.casefold()
        return (
            value in self.protected
            or value.startswith((".env.", "id_rsa", "id_ed25519"))
            or value in {"credentials", "secrets", ".netrc", ".npmrc", ".pypirc"}
            or Path(value).suffix in SECRET_SUFFIXES
        )

    def parts(self, relative: str) -> list[str]:
        parts = relative.split("/")
        for part in parts:
            if (
                not PORTABLE_PART.fullmatch(part)
                or part in {".", ".."}
                or part.endswith((".", " "))
                or DEVICE_NAME.match(part)
                or self.forbidden(part)
            ):
                raise FactoryError("Path is outside policy or references a protected name")
        return parts

    def path(self, relative: str) -> Path:
        current = self.root
        for part in self.parts(relative):
            current = current / part
            try:
                info = current.lstat()
            except FileNotFoundError:
                continue
            if linked(info) or (stat.S_ISREG(info.st_mode) and info.st_nlink != 1):
                raise FactoryError("Links and reparse points cannot be accessed")
            if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise FactoryError("Special files cannot be accessed")
        if not current.resolve().is_relative_to(self.root):
            raise FactoryError("Path resolves outside the registered workspace")
        return current

    def read(self, relative: str) -> bytes:
        path = self.path(relative)
        if not path.is_file():
            raise FactoryError("Requested path is not a file")
        with path.open("rb") as stream:
            data = stream.read(self.config.max_file_bytes + 1)
        if len(data) > self.config.max_file_bytes:
            raise FactoryError("File exceeds the size limit")
        return data

    def snapshot(self, destination: Path | None = None) -> dict[str, str]:
        result: dict[str, str] = {}
        total = 0
        seen: set[str] = set()
        visited = 0
        for directory, subdirs, files in os.walk(self.root):
            subdirs[:] = sorted(name for name in subdirs if not self.forbidden(name))
            for name in [*subdirs, *sorted(files)]:
                if self.forbidden(name):
                    continue
                relative = (Path(directory) / name).relative_to(self.root).as_posix()
                target = self.path(relative)
                visited += 1
                if relative.casefold() in seen or visited > self.config.max_workspace_files:
                    raise FactoryError("Workspace contains ambiguous paths or too many entries")
                seen.add(relative.casefold())
                if target.is_dir():
                    continue
                data = self.read(relative)
                total += len(data)
                if total > self.config.max_workspace_bytes:
                    raise FactoryError("Workspace exceeds snapshot limits")
                result[relative] = digest(data)
                if destination is not None:
                    output = destination / relative
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(data)
        return result

    def validate_scope(self, scope: str) -> None:
        self.parts(scope.removesuffix("/"))
        if not matches(scope, self.config.write_paths):
            raise FactoryError("Task includes a path outside operator-configured write scopes")

    def edit(
        self, relative: str, content: str, before: str | None, scopes: list[str], role: str
    ) -> str:
        target = self.path(relative)
        is_test = matches(relative, self.config.test_paths)
        if not matches(relative, self.config.write_paths) or not matches(relative, scopes):
            raise FactoryError("Write is outside the approved task scope")
        if (role == "tester") != is_test or role not in {
            "coder",
            "tester",
            "debugger",
            "documentation",
        }:
            raise FactoryError("Agent cannot edit this category of file")
        desired = content.encode("utf-8")
        if len(desired) > self.config.max_file_bytes:
            raise FactoryError("Proposed file exceeds the size limit")
        current = digest(self.read(relative)) if target.exists() else None
        if current == digest(desired):
            return current
        if current != before:
            raise FactoryError("File changed since the agent read it")
        target.parent.mkdir(parents=True, exist_ok=True)
        temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(desired)
                stream.flush()
                os.fsync(stream.fileno())
            if target.exists():
                temp.chmod(stat.S_IMODE(target.stat().st_mode))
            os.replace(temp, self.path(relative))
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return digest(desired)


def matches(path: str, scopes: list[str]) -> bool:
    path = path.casefold()
    return any(
        path == scope.casefold() or (scope.endswith("/") and path.startswith(scope.casefold()))
        for scope in scopes
    )


def validate_task(task: AgentTask, workspace: Workspace) -> None:
    for path in task.allowed_paths:
        workspace.validate_scope(path)
    commands = {tuple(spec.argv): spec for spec in workspace.config.commands.values()}
    for command in task.validation_commands:
        spec = commands.get(tuple(command))
        if spec is None or "run_tests" not in spec.tools:
            raise FactoryError("A validation command is outside the operator allowlist")
    if not any(commands[tuple(cmd)].red_exit_code is not None for cmd in task.validation_commands):
        raise FactoryError("Each task requires an authorized red-green test command")
    if not any(
        matches(scope, workspace.config.test_paths)
        or (
            scope.endswith("/")
            and any(path.startswith(scope) for path in workspace.config.test_paths)
        )
        for scope in task.allowed_paths
    ):
        raise FactoryError("Each task must grant the tester a test path")


class Git:
    def __init__(self, root: Path):
        self.root = root
        self.env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        self.env.update(
            {
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_NO_REPLACE_OBJECTS": "1",
                "GIT_AUTHOR_NAME": "AI Factory",
                "GIT_AUTHOR_EMAIL": "factory@localhost",
                "GIT_COMMITTER_NAME": "AI Factory",
                "GIT_COMMITTER_EMAIL": "factory@localhost",
            }
        )

    def call(
        self,
        *args: str,
        optional: bool = False,
        allowed_exit_codes: tuple[int, ...] = (0,),
        **kwargs: Any,
    ) -> bytes:
        result = self.run(*args, **kwargs)
        if result.returncode not in allowed_exit_codes and not optional:
            raise FactoryError(f"Git {args[0]} failed ({result.returncode})")
        return result.stdout if result.returncode in allowed_exit_codes else b""

    def run(self, *args: str, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        env = self.env | kwargs.pop("extra_env", {})
        with tempfile.TemporaryDirectory(prefix="factory-empty-hooks-") as hooks:
            try:
                return subprocess.run(
                    [
                        "git",
                        "-c",
                        f"core.hooksPath={hooks}",
                        "-c",
                        "core.fsmonitor=false",
                        "-c",
                        "commit.gpgSign=false",
                        "-C",
                        str(self.root),
                        *args,
                    ],
                    env=env,
                    capture_output=True,
                    timeout=25,
                    check=False,
                    **kwargs,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise FactoryError("Git is unavailable or timed out") from exc

    def identity(self) -> tuple[str, str | None]:
        top = self.call("rev-parse", "--show-toplevel").decode().strip()
        if Path(top).resolve() != self.root:
            raise FactoryError("Register the root of a Git workspace")
        branch = self.call("symbolic-ref", "HEAD").decode().strip()
        if not branch.startswith("refs/heads/"):
            raise FactoryError("Workspace must be on a local branch")
        head = self.call("rev-parse", "--verify", "HEAD", optional=True).decode().strip()
        return branch, head or None

    def assert_index_clean(self, head: str | None) -> None:
        if head:
            if self.call("diff-index", "--cached", "--name-only", "-z", head, "--"):
                raise FactoryError("The Git index contains independently staged changes")
        elif self.call("ls-files", "-z"):
            raise FactoryError("Commit the initial Git index before registration")

    def assert_worktree_clean(self, workspace: Workspace, inventory: dict[str, str]) -> None:
        entries = {}
        for item in self.call("ls-files", "--stage", "-z").split(b"\0"):
            if not item:
                continue
            metadata, raw_name = item.split(b"\t", 1)
            name = raw_name.decode()
            if any(workspace.forbidden(part) for part in name.split("/")):
                continue
            mode, blob_bytes, stage = metadata.split()
            if mode not in {b"100644", b"100755"} or stage != b"0":
                raise FactoryError("Only regular files on a conflict-free branch are supported")
            entries[name] = blob_bytes.decode()
        if set(inventory) != entries.keys():
            raise FactoryError("Register a clean Git workspace with no untracked runner inputs")
        for name, blob in entries.items():
            prior = self.call("cat-file", "blob", blob)
            current = workspace.read(name)
            if prior != current and prior != current.replace(b"\r\n", b"\n"):
                raise FactoryError("Register a Git workspace without uncommitted source changes")

    def checkpoint(
        self, workspace: Workspace, branch: str, head: str | None, changed: list[str], message: str
    ) -> str:
        if self.identity() != (branch, head):
            raise FactoryError("Git branch or base changed after registration")
        self.assert_index_clean(head)
        if not changed:
            if head is None:
                raise FactoryError("No changes are available for a checkpoint")
            return head
        actual_index = Path(self.call("rev-parse", "--git-path", "index").decode().strip())
        if not actual_index.is_absolute():
            actual_index = self.root / actual_index
        lock_path = actual_index.with_name(actual_index.name + ".lock")
        try:
            lock = lock_path.open("xb")
        except FileExistsError as exc:
            raise FactoryError("Git index is locked by another process") from exc
        try:
            with tempfile.TemporaryDirectory(prefix="factory-index-") as directory:
                index = Path(directory) / "index"
                env = {"GIT_INDEX_FILE": str(index)}
                self.call("read-tree", head or "--empty", extra_env=env)
                for relative in changed:
                    blob = (
                        self.call(
                            "hash-object",
                            "-w",
                            "--stdin",
                            "--no-filters",
                            input=workspace.read(relative),
                        )
                        .decode()
                        .strip()
                    )
                    target = workspace.path(relative)
                    mode = "100755" if target.stat().st_mode & stat.S_IXUSR else "100644"
                    self.call(
                        "update-index",
                        "--add",
                        "--cacheinfo",
                        f"{mode},{blob},{relative}",
                        extra_env=env,
                    )
                tree = self.call("write-tree", extra_env=env).decode().strip()
                parent = ("-p", head) if head else ()
                commit = self.call("commit-tree", tree, *parent, "-m", message).decode().strip()
                lock.write(index.read_bytes())
                lock.flush()
                os.fsync(lock.fileno())
                self.call("update-ref", branch, commit, head or "0" * len(commit))
                lock.close()
                os.replace(lock_path, actual_index)
            return commit
        finally:
            lock.close()
            lock_path.unlink(missing_ok=True)
