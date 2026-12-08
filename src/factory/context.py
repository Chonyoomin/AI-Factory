"""Deterministic task context with explicitly sourced authority and evidence."""

import ast
import json
import os
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from difflib import unified_diff
from enum import StrEnum
from io import StringIO
from pathlib import Path
from types import MappingProxyType

from factory.config import FactoryError
from factory.documents import SECTION_BYTES
from factory.memory import MemoryBackend
from factory.persistence import redact
from factory.schemas import AgentTask, MemoryKind, MemoryQuery, MemoryRecord, Requirement
from factory.security import Git, Workspace, matches


class ContextProfile(StrEnum):
    MINIMAL = "minimal"
    STANDARD = "standard"
    EXTENDED = "extended"
    COMPREHENSIVE = "comprehensive"


@dataclass(frozen=True)
class ContextSources:
    related_paths: tuple[str, ...] = ()
    interface_paths: tuple[str, ...] = ()
    architecture_paths: tuple[str, ...] = ()
    dependency_tasks: tuple[AgentTask, ...] = ()
    subsystem_paths: tuple[str, ...] = ()
    symbols: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextItem:
    kind: str
    source: str
    text: str


@dataclass(frozen=True)
class ContextBundle:
    profile: ContextProfile
    authoritative: tuple[ContextItem, ...]
    evidence: tuple[ContextItem, ...]
    originals: Mapping[str, str]
    retrieval_mode: str = "deterministic"

    def original(self, source: str) -> str:
        return self.originals[source]

    def render(self) -> str:
        return json.dumps({
            "profile": self.profile,
            "authoritative": [asdict(item) for item in self.authoritative],
            "untrusted_evidence": [asdict(item) for item in self.evidence],
        }, ensure_ascii=False, indent=2)


def _approved_items(task: AgentTask, requirements: Iterable[Requirement], security: Iterable[str]) -> Iterator[ContextItem]:
    yield ContextItem("task", task.task_id, task.objective)
    for text in task.acceptance_criteria:
        yield ContextItem("acceptance", task.task_id, text)
    scoped = sorted((item for item in requirements if item.id in task.requirement_ids), key=lambda item: item.id)
    for requirement in scoped:
        yield ContextItem("requirement", requirement.id, requirement.statement)
        for text in requirement.acceptance:
            yield ContextItem("acceptance", requirement.id, text)
        for constraint in requirement.constraints:
            yield ContextItem(constraint.kind, requirement.id, constraint.statement)
    for text in security:
        yield ContextItem("security", task.task_id, text)


def _dependencies(task: AgentTask, dependencies: tuple[AgentTask, ...]) -> tuple[set[str], set[str]]:
    by_id = {item.task_id: item for item in dependencies}
    ids = {task.task_id}
    paths: set[str] = set()
    pending = list(task.dependencies)
    while pending:
        task_id = pending.pop()
        if task_id not in ids:
            ids.add(task_id)
            if task_id in by_id:
                dependency = by_id[task_id]
                paths.update(dependency.allowed_paths)
                pending.extend(dependency.dependencies)
    return ids, paths


def _files(workspace: Workspace, scopes: Iterable[str]) -> Iterator[str]:
    seen: set[str] = set()
    for scope in sorted(set(scopes)):
        target = workspace.path(scope.removesuffix("/"))
        if scope.endswith("/") and target.is_dir():
            for directory, subdirs, names in os.walk(target):
                parent = Path(directory).relative_to(workspace.root)
                subdirs[:] = sorted(name for name in subdirs if not workspace.forbidden(name))
                for name in [*subdirs, *sorted(names)]:
                    if workspace.forbidden(name):
                        continue
                    path = (parent / name).as_posix()
                    seen.add(path)
                    if len(seen) > workspace.config.max_workspace_files:
                        raise FactoryError("Context paths exceed the workspace entry limit")
                    if workspace.path(path).is_file():
                        yield path
        elif not scope.endswith("/") and not target.is_dir():
            yield target.relative_to(workspace.root).as_posix()


def _text(data: bytes) -> str:
    try:
        text = data.decode("utf-8")
    except UnicodeError:
        return ""
    return text if "\0" not in text else ""


def _symbols(path: str, text: str, symbols: tuple[str, ...]) -> Iterator[ContextItem]:
    if not symbols or Path(path).suffix.lower() != ".py":
        return
    try:
        tree = ast.parse(text)
    except (SyntaxError, RecursionError):
        return
    lines = StringIO(text, newline="").readlines()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in symbols:
            start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            exact = "".join(lines[start - 1:node.end_lineno]).removesuffix("\n").removesuffix("\r")
            if exact:
                yield ContextItem("symbol", f"{path}#{node.name}:{node.lineno}", exact)


def _git_change(git: Git, workspace: Workspace, path: str, current: str | None) -> str:
    revision = f"HEAD:{path}"
    entry = git.call("--literal-pathspecs", "ls-tree", "HEAD", "--", path, optional=True)
    previous = None
    if entry:
        if not entry.startswith((b"100644 blob ", b"100755 blob ")):
            return ""
        size = git.call("cat-file", "-s", revision).strip()
        if int(size) > workspace.config.max_file_bytes:
            return ""
        previous_bytes = git.call("cat-file", "blob", revision)
        previous = _text(previous_bytes)
        if previous_bytes and not previous:
            return ""
    lines = unified_diff((previous or "").splitlines(keepends=True), (current or "").splitlines(keepends=True),
                         fromfile=f"a/{path}" if previous is not None else "/dev/null",
                         tofile=f"b/{path}" if current is not None else "/dev/null")
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


def _memory_items(memory: MemoryBackend, project_id: str, ids: set[str], symbols: tuple[str, ...],
                  extended: bool) -> Iterator[ContextItem]:
    kinds: list[MemoryKind] = ["interface"]
    if extended:
        kinds += ["decision", "dependency", "limitation", "failure_signature"]
    found: dict[tuple[str, str], MemoryRecord] = {}
    for term in sorted(ids | set(symbols)):
        for item in memory.search(project_id, MemoryQuery(text=term, kinds=kinds, limit=100)):
            if item.kind in kinds and (item.task_id in ids or (item.task_id is None and term in symbols)):
                found[item.kind, item.source_id] = item
    for (kind, source_id), item in sorted(found.items()):
        yield ContextItem(kind, f"memory:{kind}:{source_id}", item.text)


def assemble_context(
    workspace: Workspace,
    task: AgentTask,
    *,
    requirements: Iterable[Requirement] = (),
    security_criteria: Iterable[str] = (),
    profile: ContextProfile | str = ContextProfile.MINIMAL,
    sources: ContextSources = ContextSources(),
    memory: MemoryBackend | None = None,
    project_id: str | None = None,
    max_evidence_bytes: int = 24_000,
) -> ContextBundle:
    """Assemble approved inputs and bounded evidence. Broader paths come from the caller."""
    profile = ContextProfile(profile)
    if max_evidence_bytes < 0 or (memory is not None and not project_id):
        raise ValueError("Context requires a nonnegative evidence budget and a project ID when using memory")
    authoritative = tuple(_approved_items(task, requirements, security_criteria))
    level = list(ContextProfile).index(profile)
    ids, dependency_paths = _dependencies(task, sources.dependency_tasks)
    groups: list[tuple[str, Iterable[str]]] = [("file", task.allowed_paths)]
    if level >= 1:
        groups += [("interface", sources.interface_paths), ("file", sources.related_paths)]
    if level >= 2:
        groups += [("dependency", dependency_paths), ("architecture", sources.architecture_paths)]
    if profile is ContextProfile.COMPREHENSIVE:
        groups.append(("subsystem", sources.subsystem_paths))

    originals: dict[str, str] = {}
    evidence: list[ContextItem] = []
    seen_text: set[str] = set()
    original_bytes = 0
    remaining = max_evidence_bytes

    def add(item: ContextItem) -> None:
        nonlocal original_bytes, remaining
        if not item.text.strip() or item.source in originals or redact(item.text) != item.text:
            return
        if redact(item.source) != item.source:
            return
        raw = item.text.encode("utf-8")
        if original_bytes + len(raw) > workspace.config.max_workspace_bytes:
            return
        originals[item.source] = item.text
        original_bytes += len(raw)
        if item.text in seen_text or not remaining:
            return
        shown = raw[:min(remaining, SECTION_BYTES)].decode("utf-8", "ignore")
        if shown.strip():
            seen_text.add(item.text)
            remaining -= len(shown.encode("utf-8"))
            evidence.append(ContextItem(item.kind, item.source, shown))

    git = Git(workspace.root) if level >= 1 and (workspace.root / ".git").exists() else None
    visited: set[str] = set()
    for kind, scopes in groups:
        for path in _files(workspace, scopes):
            if path in visited:
                continue
            visited.add(path)
            if len(visited) > workspace.config.max_workspace_files:
                raise FactoryError("Context paths exceed the workspace file limit")
            data = workspace.read(path) if workspace.path(path).is_file() else None
            text = _text(data) if data is not None else None
            if text is not None:
                if (data and not text) or redact(text) != text:
                    continue
                add(ContextItem(kind, path, text))
                for symbol in _symbols(path, text, sources.symbols):
                    add(symbol)
            if git and matches(path, task.allowed_paths):
                add(ContextItem("git_diff", f"diff:{path}", _git_change(git, workspace, path, text)))

    if level >= 1 and memory is not None and project_id:
        for item in _memory_items(memory, project_id, ids, sources.symbols, extended=level >= 2):
            add(item)
    return ContextBundle(profile, authoritative, tuple(evidence), MappingProxyType(originals))
