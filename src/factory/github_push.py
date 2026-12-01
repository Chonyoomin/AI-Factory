import os
import re
from fnmatch import fnmatchcase
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from urllib.parse import quote

from pydantic import Field, ValidationError
from yaml import YAMLError

from factory.config import FactoryError, Settings, read_yaml
from factory.persistence import Project, Store, redact
from factory.schemas import Approval, Contract, Plan
from factory.security import DEVICE_NAME, PORTABLE_PART, Git, digest

PUSH_ARTIFACT = "GITHUB_PUSH.json"
REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")
OBJECT_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
MAX_COMMITS = 5_000
MAX_FILE_BYTES = 2_000_000
CREDENTIAL_PATTERN = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|\b(?:gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[\w-]{35}|xox[baprs]-[\w-]{12,}"
    r"|sk-(?:ant-)?[\w-]{16,}|eyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]{8,})"
    r"|\b[a-z][a-z0-9+.-]*://[^\s/@:]+:[^\s/@]+@",
)
VALUE_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:(?:export|set)[ \t]+)?[\"']?([\w.-]*(?:api[_-]?key|password|secret|token|"
    r"credential|access[_-]?key)[\w.-]*)[\"']?[ \t]*[:=][ \t]*([\"'])([^\r\n]+?)\2"
    r"|^[ \t]*(?:export[ \t]+)?([\w.-]*(?:api[_-]?key|password|secret|token|credential)[\w.-]*)"
    r"[ \t]*=[ \t]*([A-Za-z0-9_./+=@%~$<>{}-]+)[ \t]*(?:#.*)?\r?$"
)
PLACEHOLDER = re.compile(
    r"(?:\$\{[A-Z0-9_]+\}|<[^<>]+>|(?:your|example|placeholder)[_-][\w-]+)", re.I
)
EMAIL_DOMAIN = re.compile(
    r"(?<![\w.+-])[\w.!#$%&'*+/=?^`{|}~-]+@([a-z0-9-]+(?:\.[a-z0-9-]+)+)", re.I
)
EXAMPLE_EMAIL_DOMAINS = {"example.com", "example.net", "example.org"}
RESERVED_EMAIL_SUFFIXES = (".example", ".invalid", ".localhost", ".test")


def possible_credential_assignment(name: str, quoted: str, bare: str) -> bool:
    value = quoted or bare
    name = name.casefold()
    if name == "credential_env" and re.fullmatch(
        r"[A-Z][A-Z_]*_(?:KEY|TOKEN|SECRET|PASSWORD)", value
    ):
        return False
    if name.endswith("_context_tokens") and value.isdecimal():
        return False
    if name == "max_tokens" and re.fullmatch(r"(?:[a-z_]\w*\.)+[a-z_]\w*", bare):
        return False
    return len(value) >= 8 and not PLACEHOLDER.fullmatch(value)


class PushPolicy(Contract):
    version: Literal[1]
    protected_branches: list[str] = Field(min_length=1)
    merge_target: str = "main"
    private_components: list[str] = Field(min_length=1)
    private_markers: list[str] = Field(min_length=1)
    approved_binaries: dict[str, str]

    @classmethod
    def load(cls, root: Path) -> "PushPolicy":
        path = root / "GITHUB_PUSH.md"
        try:
            if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root):
                raise FactoryError("GitHub push policy must be in the trusted configuration")
            policy = cls.model_validate(read_yaml(path, True))
            if any(
                not re.fullmatch(r"[0-9a-f]{64}", sha) for sha in policy.approved_binaries.values()
            ):
                raise FactoryError("Invalid approved binary hash in GITHUB_PUSH.md")
            if any(
                not re.fullmatch(r"[A-Z][A-Z0-9_]+", marker) for marker in policy.private_markers
            ):
                raise FactoryError("Invalid private marker in GITHUB_PUSH.md")
            return policy
        except (OSError, UnicodeError, ValidationError, YAMLError) as exc:
            raise FactoryError("A valid GITHUB_PUSH.md is required to publish") from exc

    def private_path(self, path: str) -> bool:
        return any(
            fnmatchcase(part.casefold(), pattern.casefold())
            for part in path.split("/")
            if part.casefold() != ".env.example"
            for pattern in self.private_components
        )


def github_repository(value: str) -> str:
    if not REPOSITORY.fullmatch(value) or value.rsplit("/", 1)[1] in {".", ".."}:
        raise FactoryError("Supply a GitHub repository as OWNER/REPOSITORY")
    return value.casefold()


class GitHubGit(Git):
    def __init__(self, root: Path):
        super().__init__(root)
        # Network Git may use the operator's existing Git credential helper.
        self.env.pop("GIT_CONFIG_NOSYSTEM")
        self.env.pop("GIT_CONFIG_GLOBAL")

    def network(self, *args: str) -> bytes:
        return self.call("-c", "http.followRedirects=false", *args)


def changed_entries(git: Git, commit: str) -> list[tuple[str, str]]:
    output = git.call(
        "diff-tree",
        "--root",
        "-m",
        "-r",
        "--raw",
        "--no-abbrev",
        "--no-renames",
        "--no-commit-id",
        "-z",
        commit,
    )
    fields = output.split(b"\0")[:-1]
    entries = []
    for metadata, raw_path in zip(fields[::2], fields[1::2], strict=True):
        _, mode, _, blob, _ = metadata.split()
        if mode == b"000000":
            continue
        if mode not in {b"100644", b"100755"}:
            raise FactoryError(f"Unsupported link or submodule in outgoing commit {commit[:12]}")
        entries.append((raw_path.decode("utf-8"), blob.decode("ascii")))
    return entries


def ignored_paths(git: Git, paths: set[str]) -> set[str]:
    if not paths:
        return set()
    data = ("\0".join(sorted(paths)) + "\0").encode("utf-8")
    fields = git.call(
        "check-ignore", "--no-index", "-z", "-v", "--stdin", input=data, allowed_exit_codes=(0, 1)
    ).split(b"\0")[:-1]
    return {
        path.decode("utf-8")
        for _, _, pattern, path in zip(
            fields[::4], fields[1::4], fields[2::4], fields[3::4], strict=True
        )
        if not pattern.startswith(b"!")
    }


def historical_ignores(git: Git, commit: str, paths: set[str]) -> set[str]:
    if not paths:
        return set()
    sources = []
    for entry in git.call("ls-tree", "-r", "-z", commit).split(b"\0"):
        metadata, _, raw_path = entry.partition(b"\t")
        if raw_path.rsplit(b"/", 1)[-1] != b".gitignore":
            continue
        mode, _, raw_blob = metadata.split()
        path = raw_path.decode("utf-8")
        if mode not in {b"100644", b"100755"} or any(
            not PORTABLE_PART.fullmatch(part)
            or part.endswith((".", " "))
            or part.casefold() == ".git"
            or DEVICE_NAME.match(part)
            for part in path.split("/")
        ):
            raise FactoryError("Could not safely read historical Git ignore rules")
        blob = raw_blob.decode("ascii")
        if int(git.call("cat-file", "-s", blob)) > MAX_FILE_BYTES:
            raise FactoryError("Historical Git ignore file exceeds the scan limit")
        sources.append((path, blob))
    if not sources:
        return set()
    with TemporaryDirectory(prefix="factory-ignore-scan-") as directory:
        fixture = Git(Path(directory).resolve())
        fixture.call("init", "-q")
        for path, blob in sources:
            target = fixture.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git.call("cat-file", "blob", blob))
        return ignored_paths(fixture, paths)


class ExposureCheck:
    def __init__(self, policy: PushPolicy):
        self.policy = policy
        self.markers = re.compile(
            r"(?im)^\s*(?:[#;/]+\s*)?(?:" + "|".join(policy.private_markers) + r")\s*(?:$|:)"
        )
        self.environment_values = {
            value
            for name, value in os.environ.items()
            if len(value) >= 8 and re.search(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", name, re.I)
        }

    def reason(self, text: str) -> str | None:
        if any(secret in text for secret in self.environment_values):
            return "credential from the operator environment"
        if CREDENTIAL_PATTERN.search(text) or any(
            possible_credential_assignment(quoted_name or bare_name, quoted, bare)
            for quoted_name, _, quoted, bare_name, bare in VALUE_PATTERN.findall(text)
        ):
            return "possible credential"
        if self.markers.search(text):
            return "private content marker"
        if text.startswith("version https://git-lfs.github.com/spec/v1\n"):
            return "unreviewed Git LFS object"
        if any(
            domain not in EXAMPLE_EMAIL_DOMAINS and not domain.endswith(RESERVED_EMAIL_SUFFIXES)
            for domain in map(str.casefold, EMAIL_DOMAIN.findall(text))
        ):
            return "possible personal email address"
        return None

    def check(
        self, git: Git, head: str, base: str | None, *, published_target: str | None = None
    ) -> int:
        exclusions = [f"^{commit}" for commit in dict.fromkeys((base, published_target)) if commit]
        commits = (
            git.call("rev-list", f"--max-count={MAX_COMMITS + 1}", head, *exclusions)
            .decode()
            .splitlines()
        )
        if len(commits) > MAX_COMMITS:
            raise FactoryError("Outgoing history exceeds the GitHub push scan limit")
        paths: dict[tuple[str, str], str] = {}
        try:
            for commit in commits:
                if int(git.call("cat-file", "-s", commit)) > MAX_FILE_BYTES:
                    raise FactoryError("Commit metadata exceeds the exposure scan limit")
                if self.reason(git.call("cat-file", "commit", commit).decode("utf-8")):
                    raise FactoryError(
                        f"Potential exposure in metadata of outgoing commit {commit[:12]}"
                    )
                entries = changed_entries(git, commit)
                if historical_ignores(git, commit, {path for path, _ in entries}):
                    raise FactoryError(f"Push blocked at {commit[:12]} (private or ignored path)")
                for path, blob in entries:
                    paths.setdefault((path, blob), commit)
            ignored = ignored_paths(git, {path for path, _ in paths})
        except (UnicodeError, ValueError) as exc:
            raise FactoryError("Could not safely inspect outgoing Git entries") from exc
        blobs: dict[str, tuple[str | None, str | None]] = {}
        for (path, blob), commit in paths.items():
            reason = self.reason(path) or (
                "private or ignored path"
                if self.policy.private_path(path) or path in ignored
                else None
            )
            if reason is None:
                if blob not in blobs:
                    blobs[blob] = self.inspect_blob(git, blob)
                reason, binary_hash = blobs[blob]
                if (
                    binary_hash is not None
                    and self.policy.approved_binaries.get(path) != binary_hash
                ):
                    reason = "binary requires an exact path and hash approval in GITHUB_PUSH.md"
            if reason is not None:
                display = "[redacted path]" if self.reason(path) else redact(path)
                raise FactoryError(f"Push blocked at {commit[:12]}: {display!r} ({reason})")
        return len(commits)

    def inspect_blob(self, git: Git, blob: str) -> tuple[str | None, str | None]:
        if int(git.call("cat-file", "-s", blob)) > MAX_FILE_BYTES:
            return "file exceeds the exposure scan limit", None
        content = git.call("cat-file", "blob", blob)
        try:
            text = content.decode("utf-8-sig")
        except UnicodeError:
            text = "\0"
        if "\0" in text:
            return self.reason(content.decode("utf-8", "ignore")), digest(content)
        return self.reason(text), None


class GitHubPushAgent:
    def __init__(self, settings: Settings, store: Store):
        self.settings = settings
        self.store = store

    def publish(self, project: Project, repository: str) -> dict[str, str | int]:
        git = GitHubGit(Path(project.workspace))
        head = self.approved_head(git, project)
        return publish_branch(
            git, head, project.branch, repository, PushPolicy.load(self.settings.root)
        )

    def approved_head(self, git: Git, project: Project) -> str:
        if project.status != "complete" or project.gate is not None or project.head is None:
            raise FactoryError("GitHub push requires the completed and approved pipeline")
        plan = Plan.model_validate({"tasks": self.store.artifact(project.id, "TASKS.json")})
        task = plan.ordered()[-1]
        checkpoint = self.store.artifact(project.id, f"{task.task_id}-checkpoint.json")
        approval = Approval.model_validate(
            self.store.artifact(project.id, "approval-checkpoint.json")
        )
        if (
            project.task_index != len(plan.tasks)
            or checkpoint.get("commit") != project.head
            or git.identity() != (project.branch, project.head)
            or not approval.approved
            or approval.gate != "checkpoint"
        ):
            raise FactoryError("GitHub push requires the exact final approved checkpoint")
        message = git.call("show", "-s", "--format=%B", project.head).decode().strip()
        if message != f"Factory task {task.task_id}\n\nFactory-Approval: {approval.fingerprint}":
            raise FactoryError("Final Git commit does not match the checkpoint approval")
        return project.head


def remote_head(git: GitHubGit, branch: str) -> str | None:
    response = git.network("ls-remote", "--refs", "origin", branch).decode().splitlines()
    if not response:
        return None
    sha, separator, ref = response[0].partition("\t")
    if len(response) != 1 or not separator or ref != branch or not OBJECT_ID.fullmatch(sha):
        raise FactoryError("GitHub returned an unexpected branch response")
    return sha


def check_merge_target(git: GitHubGit, target: str, head: str) -> tuple[str, str]:
    ref = f"refs/heads/{target}"
    git.call("check-ref-format", ref)
    base = remote_head(git, ref)
    if base is None:
        raise FactoryError("The configured GitHub merge target does not exist")
    if git.call("cat-file", "-t", base, optional=True).strip() != b"commit":
        git.network(
            "fetch", "--no-tags", "--no-recurse-submodules", "--no-write-fetch-head", "origin", ref
        )
    if git.call("cat-file", "-t", base).strip() != b"commit":
        raise FactoryError("Could not verify the requested GitHub merge target commit")
    local_git = Git(git.root)
    if not int(local_git.call("rev-list", "--count", f"{base}..{head}")):
        return base, "already_in_target"
    if local_git.call(
        "config", "--name-only", "--get-regexp", r"^merge\..*\.driver$", allowed_exit_codes=(0, 1)
    ):
        raise FactoryError("Cannot check merge conflicts with repository-specific merge drivers")
    result = local_git.run("merge-tree", "--write-tree", "--quiet", base, head)
    if result.returncode not in (0, 1):
        raise FactoryError("Git could not calculate merge availability")
    return base, "conflicts" if result.returncode else "conflict_free"


def publish_branch(
    git: GitHubGit, head: str, ref: str, repository: str, policy: PushPolicy
) -> dict[str, str | int]:
    repository = github_repository(repository)
    branch = ref.removeprefix("refs/heads/")
    protected = {
        name.casefold() for name in (*policy.protected_branches, "main", policy.merge_target)
    }
    if branch.casefold() in protected or not ref.startswith("refs/heads/"):
        raise FactoryError("GitHub publication requires a separate candidate branch")
    if git.identity() != (ref, head):
        raise FactoryError("GitHub publication must use the exact candidate branch and commit")
    urls = {f"https://github.com/{repository}", f"https://github.com/{repository}.git"}
    for flags in ((), ("--push",)):
        actual = git.call("remote", "get-url", "--all", *flags, "origin").decode().splitlines()
        if len(actual) != 1 or actual[0].casefold() not in urls:
            raise FactoryError("GitHub origin does not match the explicitly authorized repository")
    if git.call("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise FactoryError("GitHub push needs a complete local Git history")
    target_head, merge_status = check_merge_target(git, policy.merge_target, head)
    base = remote_head(git, ref)
    if base and int(git.call("rev-list", "--count", f"{head}..{base}")):
        raise FactoryError("GitHub destination has history outside the approved checkpoint")
    scanned = ExposureCheck(policy).check(git, head, base, published_target=target_head)
    if base != head:
        # The explicit expected remote SHA makes the checked fast-forward atomic.
        git.network(
            "-c",
            "remote.origin.mirror=false",
            "push",
            "--porcelain",
            "--no-follow-tags",
            "--recurse-submodules=no",
            f"--force-with-lease={ref}:{base or ''}",
            "origin",
            f"{head}:{ref}",
        )
        if remote_head(git, ref) != head:
            raise FactoryError("GitHub did not confirm the approved checkpoint on its branch")
    target = quote(policy.merge_target, safe="")
    candidate = quote(branch, safe="")
    return {
        "repository": repository,
        "branch": branch,
        "commit": head,
        "status": "pushed",
        "scanned_commits": scanned,
        "merge_target": policy.merge_target,
        "merge_target_commit": target_head,
        "merge_status": merge_status,
        "compare_url": f"https://github.com/{repository}/compare/{target}...{candidate}",
    }
