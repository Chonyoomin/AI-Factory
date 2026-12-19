import ast
import asyncio
from collections.abc import Awaitable, Callable, Iterable
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict, get_args

from langgraph.graph import END, START, StateGraph

from factory.agents import OUTPUTS, Agent
from factory.config import FactoryError, Settings, ValidationProfile
from factory.documents import declared_requirement_ids, load_sections
from factory.execution import task_git, merge_task_tree, DockerRunner, RecoverableFailure, expected_test_failure, protected_profile_path, run_validation_profile
from factory.memory import MemoryBackend, SQLiteMemoryBackend
from factory.models import ProviderError, Router
from factory.optimizer import checkpoint_profile
from factory.persistence import BudgetExhausted, Busy, Project, Store, encode, fingerprint, redact
from factory.schemas import (
    AutonomousExceptionKind,
    BudgetMetric, ParallelTaskClaim, TaskIntegrationResult, TaskWorktree,
    AgentContext,
    AgentResult,
    AgentTask,
    Approval,
    Architecture, DefectPhase, DefectTransition, ObservedDefect,
    ProjectEvaluationEvent,
    ProjectEvaluationRequest,
    ProjectEvaluationReport,
    ProjectEvaluationVerdict,
    Constraint,
    ContextApproval,
    ContextEntry,
    ContextRecord,
    Evaluation,
    FailureEvidence,
    FileChange,
    Ingestion,
    IngestionRecord,
    IntakeIntent,
    IntakeRevision,
    IntakeSource,
    IntakeValidation,
    Issue,
    Intent,
    IssueScenario,
    MemoryQuery,
    MemoryRecord,
    Plan,
    PRDValidation,
    ProjectContext,
    ProfileCheckResult,
    ProfileValidation,
    ReleaseApproval,
    ReleaseCandidate,
    RecoveryRoute,
    RecoveryState,
    RecoveryStep,
    Requirement,
    Review,
    SourceSection,
    SupplementedIntakeSource,
    TaskState,
    TddCycle,
    TddException,
    TddRun,
    ValidatedIntake,
    Validation,
    ValidationProfileKind,
)
from factory.skills import Skills
from factory.telemetry import summarize_inference
from factory.security import Git, Workspace, assert_disjoint, digest, matches, validate_task

EVALUATORS = (
    "execution_evaluator",
    "functional_evaluator",
    "user_simulator",
    "bug_detector",
    "regression_evaluator",
    "security_evaluator",
    "final_evaluator",
)
TEST_STAGES = {"testing": "tester", "coding": "coder", "debugging": "debugger"}
RECOVERABLE_STAGES = {*TEST_STAGES, "red", "validation"}
RECOVERY_STEPS: tuple[RecoveryStep, ...] = (
    "deterministic", "local_qwen", "higher_local_effort", "codex_diagnosis", "claude_intervention", "human",
)
STAGES = (
    "recovery",
    "intent",
    "prd",
    "ingestion",
    "architecture",
    "planning",
    "testing",
    "red",
    "coding",
    "validation",
    "debugging",
    "review",
    "evaluation",
    "checkpoint",
    "checkpoint_architecture",
    "intake_intent",
    "supplement",
)
PLANNING_STAGES = {"intent", "prd", "intake_intent", "supplement", "ingestion", "architecture", "planning"}


PROJECT_EVALUATION_DEFAULTS: dict[ProjectEvaluationEvent, tuple[str, ...]] = {
    "implementation_attempt": ("tests",),
    "task_completed": ("reviewer", "execution_evaluator"),
    "phase_completed": ("execution_evaluator",),
    "feature_completed": ("functional_evaluator", "bug_detector"),
    "milestone_completed": ("user_simulator", "bug_detector", "architect"),
    "change_accepted": ("regression_evaluator",),
    "integration_completed": ("regression_evaluator",),
    "sensitive_change": ("security_evaluator",),
    "architecture_drift": ("architect",),
    "project_completed": ("final_evaluator",),
    "release": ("tests", "security_evaluator", "final_evaluator"),
}


DEFECT_INDEPENDENT_ROLES = {"reviewer", "bug_detector", "functional_evaluator", "regression_evaluator"}
DEFECT_PREREQUISITES: dict[DefectPhase, DefectPhase] = {
    "reproduced": "detected", "unreproducible": "detected", "regression_test": "reproduced",
    "correction_task": "regression_test", "implemented": "correction_task", "validated": "implemented",
    "re_evaluated": "validated", "closed": "re_evaluated", "escalated": "re_evaluated",
}


class GraphState(TypedDict):
    stage: str


PROPOSAL_TRANSITIONS = {
    TaskState.CREATED: {TaskState.READY},
    TaskState.READY: {TaskState.IN_PROGRESS},
    TaskState.IN_PROGRESS: {TaskState.VALIDATING, TaskState.BLOCKED},
}


def task_transition(current: TaskState, target: TaskState, *, exit_ready: bool, entry_ready: bool) -> TaskState:
    if target not in PROPOSAL_TRANSITIONS.get(current, set()):
        raise FactoryError("The task transition is not available in parallel proposal dispatch")
    if not exit_ready:
        raise FactoryError("The task transition exit guard failed")
    if not entry_ready:
        raise FactoryError("The task transition entry guard failed")
    return target


def source_ref(section: SourceSection) -> str:
    return f"{section.source} {section.locator}"


def blocked(result: Review | Evaluation) -> bool:
    return (
        any(item.blocking or item.severity in {"critical", "high"} for item in result.findings)
        or (
            isinstance(result, Evaluation)
            and (
                not result.passed
                or any(
                    item.blocking or item.severity in {"critical", "high"}
                    for item in result.defects
                )
            )
        )
        or (isinstance(result, Review) and not result.approved)
    )


class Workflow:
    def __init__(
        self,
        settings: Settings,
        store: Store,
        runner: DockerRunner | None = None,
        router: Router | None = None,
        *,
        memory_backend: MemoryBackend | None = None,
    ):
        self.settings = settings
        self.store = store
        self.runner = runner or DockerRunner()
        self.router = router or Router(settings, store)
        self.memory_backend = memory_backend if memory_backend is not None else SQLiteMemoryBackend(store)

    def retrieve_memory(self, project_id: str, query: MemoryQuery) -> list[MemoryRecord]:
        return self.memory_backend.search(project_id, query)[:query.limit]

    def retrieve_project_context(self, project_id: str) -> ProjectContext:
        return self.store.project_context(project_id)

    def project_context_fingerprint(self, project_id: str, entry: ContextEntry) -> str:
        return self.store.project_context_fingerprint(project_id, entry)

    def write_project_context(
        self, project_id: str, entry: ContextEntry, approval: ContextApproval | None = None
    ) -> ContextRecord:
        """Record operator-attested context without changing the approved plan or PRD."""
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            return self.store.put_project_context(project_id, entry, approval)

    def register(
        self,
        project_id: str,
        directory: Path,
        *,
        prd: Path | None = None,
        references: list[Path] | None = None,
        prompt: str | None = None,
        supplement: str | None = None,
        external_models: bool = False,
        budget_microusd: int = 0,
        subscription_call_limit: int = 0,
        candidate: bool = False,
        supervised: bool = False,
    ) -> Project:
        if prd is not None and prompt is not None:
            raise FactoryError("Choose either a PRD or a product prompt")
        if supplement is not None:
            if prd is None:
                raise FactoryError("Supplemental instructions require an existing PRD")
            supplement = redact(supplement).strip()
            if not supplement:
                raise FactoryError("Supplemental instructions cannot be blank")
        root = directory.resolve(strict=True)
        for location in (self.settings.root, self.store.home):
            assert_disjoint(root, location)
        workspace = Workspace(root, self.settings.security)
        git = Git(root)
        branch, head = git.identity()
        git.assert_index_clean(head)
        inventory = workspace.snapshot()
        git.assert_worktree_clean(workspace, inventory)
        artifacts: dict[str, Any] = {
            "references": [
                section.model_dump()
                for path in (references or [])
                for section in load_sections(path)
            ]
        }
        if prd is not None:
            artifacts["source"] = [section.model_dump() for section in load_sections(prd)]
            if supplement is not None:
                artifacts["_supplement-original.json"] = {
                    "sections": artifacts["source"], "supplement": supplement,
                }
        if prompt is not None:
            request = redact(prompt)
            if not request.strip():
                raise FactoryError("The product prompt must contain instructions")
            artifacts.update({"request": request, "_prompt-intake-source.json": request})
        project = Project(
            id=project_id,
            workspace=str(root),
            branch=branch,
            head=head,
            stage="supplement" if supplement is not None else "prd" if prd else "intent" if prompt else "source",
            external_models=external_models,
            budget_microusd=budget_microusd,
            subscription_call_limit=subscription_call_limit,
            subscription_mode=self.settings.subscriptions,
            candidate=candidate,
            supervised=supervised,
            baseline=inventory,
            inventory=inventory,
        )
        with self.store.lock(f"workspace:{root}"):
            self.store.register(project, artifacts)
        return project

    async def run_parallel_tasks(
        self, project_id: str, task_ids: list[str],
        execute: Callable[[AgentTask, Callable[[str, str, str | None], str]], Awaitable[None]],
        *, budget: dict[BudgetMetric, int] | None = None,
    ) -> dict[str, str]:
        """Run admitted tasks in their prepared worktrees via a LangGraph execution node.

        The trusted executor receives a scoped write function. It owns the task work
        and does not integrate revisions. The admission budget is a temporary hold.
        Provider usage is accounted by the inference router.
        """
        if len(set(task_ids)) != len(task_ids):
            raise FactoryError("Parallel task IDs must be unique")
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            self.store.apply_control(project)
            target = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{target.root}"):
                self._assert_snapshot(project, target)
                self.store.reconcile_parallel_tasks(project_id)
                return await self._run_parallel_tasks(project, target, task_ids, execute, budget or {"tokens": 1})

    async def _run_parallel_tasks(
        self, project: Project, target: Workspace, task_ids: list[str],
        execute: Callable[[AgentTask, Callable[[str, str, str | None], str]], Awaitable[None]],
        budget: dict[BudgetMetric, int],
    ) -> dict[str, str]:
        tasks = {task.task_id: task for task in self._task_plan(project)}
        if set(task_ids) - tasks.keys():
            raise FactoryError("Parallel task is outside the approved project plan")
        model = self.settings.models.agents["coder"]
        capacity = self.settings.models.models[model].concurrency
        common = task_git(target).call("rev-parse", "--path-format=absolute", "--git-common-dir")
        repository = str(Path(common.decode().strip()).resolve(strict=True))
        outcomes: dict[str, str] = {}
        admitted: dict[str, tuple[AgentTask, TaskWorktree, ParallelTaskClaim]] = {}

        async def run_node(state: GraphState) -> GraphState:
            task, record, claim = admitted[state["stage"]]

            def write(path: str, content: str, previous: str | None) -> str:
                with self.store.parallel_task_write(claim, path):
                    workspace, _, _ = self._task_workspace(target, record)
                    return workspace.edit(path, content, previous, claim.scopes, "coder")

            try:
                await execute(task, write)
                outcomes[task.task_id] = "completed"
                return state
            finally:
                self.store.release_parallel_task(claim)

        graph = StateGraph(GraphState)
        graph.add_node("execute", run_node)
        graph.add_edge(START, "execute")
        graph.add_edge("execute", END)
        driver = graph.compile()
        try:
            for task_id in task_ids:
                task = tasks[task_id]
                validate_task(task, target)
                try:
                    record = self._require_task_worktree(project, task_id)
                    workspace, _, _ = self._task_workspace(target, record)
                    assert_disjoint(target.root, workspace.root)
                except (FactoryError, OSError):
                    outcomes[task_id] = "workspace"
                    continue
                claim, reason = self.store.claim_parallel_task(
                    project.id, task, model=model, capacity=capacity, repository=repository,
                    workspace=str(workspace.root), budget=budget,
                )
                if claim is None:
                    outcomes[task_id] = reason
                else:
                    admitted[task_id] = task, record, claim
            results = await asyncio.gather(
                *(driver.ainvoke({"stage": task_id}) for task_id in admitted), return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            for _, _, claim in admitted.values():
                self.store.release_parallel_task(claim)
        return {task_id: outcomes[task_id] for task_id in task_ids}

    def prepare_task_worktree(self, project_id: str, task_id: str) -> TaskWorktree:
        """Open a dedicated local branch from the recorded project revision."""
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._worktree_task(project, task_id)
            target = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{target.root}"):
                self._assert_snapshot(project, target)
                git = task_git(target)
                record = self._task_worktree(project, task_id)
                if record is None:
                    if not project.head:
                        raise FactoryError("Task worktrees require a committed project base")
                    git.assert_index_clean(project.head)
                    git.assert_worktree_clean(target, project.inventory)
                    key = fingerprint({"project": project.id, "workspace": project.workspace, "task": task_id})
                    record = TaskWorktree(
                        project_id=project.id, task_id=task_id, checkpoint_id=key, base=project.head,
                        branch=f"refs/heads/codex/work-{key[:24]}",
                        worktree=str(self.store.home / "task-worktrees" / key[:24]),
                    )
                    if git.call("rev-parse", "--verify", record.branch, optional=True):
                        raise FactoryError("Task branch already exists outside the workflow")
                    if Path(record.worktree).exists() or Path(record.worktree).is_symlink():
                        raise FactoryError("Task worktree already exists outside the workflow")
                    self._save_task_worktree(project, record, "task_worktree_reserved")
                directory = Path(record.worktree)
                directory.parent.mkdir(exist_ok=True)
                if directory.parent.resolve(strict=True) != directory.parent or directory.parent.is_symlink():
                    raise FactoryError("Task worktree storage moved or became a link")
                if not directory.exists():
                    branch = git.call("rev-parse", "--verify", record.branch, optional=True).decode().strip()
                    if branch and branch != record.base:
                        raise FactoryError("Missing task worktree has a changed branch")
                    if branch:
                        git.call("worktree", "add", str(directory), record.branch.removeprefix("refs/heads/"))
                    else:
                        git.call("worktree", "add", "-b", record.branch.removeprefix("refs/heads/"),
                                 str(directory), record.base)
                self._task_workspace(target, record)
                return record

    def checkpoint_task_worktree(self, project_id: str, task_id: str, approval: Approval) -> TaskWorktree:
        """Bind approval to the exact checked-out task revision."""
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            task = self._worktree_task(project, task_id)
            record = self._require_task_worktree(project, task_id)
            target = Workspace(Path(project.workspace), self.settings.security)
            workspace, git, head = self._task_workspace(target, record)
            self._validate_task_revision(task, record, workspace, git, head)
            expected = fingerprint({"checkpoint_id": record.checkpoint_id, "head": head})
            if approval.gate != "checkpoint" or not approval.approved or approval.fingerprint != expected:
                raise FactoryError("Task checkpoint approval does not match the task revision")
            if record.integration or record.pending_operation:
                raise FactoryError("A task cannot be reapproved after integration has started")
            record.checkpoint = head
            self._save_task_worktree(project, record, "task_worktree_checkpoint", approval)
            return record

    def integrate_task(self, project_id: str, task_id: str) -> TaskIntegrationResult:
        return self._reconcile_task(project_id, task_id, "integrate")

    def rollback_task(self, project_id: str, task_id: str) -> TaskIntegrationResult:
        return self._reconcile_task(project_id, task_id, "rollback")

    def _worktree_task(self, project: Project, task_id: str) -> AgentTask:
        for task in self._task_plan(project):
            if task.task_id == task_id:
                return task
        raise FactoryError("Task is outside the approved project plan")

    def _task_worktree(self, project: Project, task_id: str) -> TaskWorktree | None:
        data = self._get(project, f"{task_id}-worktree.json", None)
        return TaskWorktree.model_validate(data) if data is not None else None

    def _require_task_worktree(self, project: Project, task_id: str) -> TaskWorktree:
        record = self._task_worktree(project, task_id)
        if record is None:
            raise FactoryError("Prepare the task worktree before operating on its checkpoint")
        if (record.project_id, record.task_id) != (project.id, task_id):
            raise FactoryError("Task worktree belongs to a different project or task")
        return record

    def _save_task_worktree(
        self, project: Project, record: TaskWorktree, event: str, approval: Approval | None = None,
    ) -> None:
        artifacts: dict[str, Any] = {f"{record.task_id}-worktree.json": record.model_dump()}
        if approval is not None:
            artifacts[f"{record.task_id}-worktree-approval.json"] = approval.model_dump()
        self.store.checkpoint(project, event, {"task": record.task_id}, artifacts)

    def _task_workspace(self, target: Workspace, record: TaskWorktree) -> tuple[Workspace, Git, str]:
        workspace = Workspace(Path(record.worktree), self.settings.security)
        git = task_git(workspace)
        branch, head = git.identity()
        common = ("rev-parse", "--path-format=absolute", "--git-common-dir")
        if branch != record.branch or head is None or git.call(*common) != task_git(target).call(*common):
            raise FactoryError("Task worktree Git identity changed")
        git.call("merge-base", "--is-ancestor", record.base, head)
        return workspace, git, head

    def _validate_task_revision(
        self, task: AgentTask, record: TaskWorktree, workspace: Workspace, git: Git, head: str,
    ) -> None:
        git.assert_index_clean(head)
        git.assert_worktree_clean(workspace, workspace.snapshot())
        paths = git.call("diff", "--name-only", "--no-renames", "-z", record.base, head, "--")
        if not paths:
            raise FactoryError("Task branch has no integration changes")
        self._validate_task_paths(task, workspace, paths)

    def _validate_task_paths(self, task: AgentTask, workspace: Workspace, paths: bytes) -> None:
        for raw in paths.split(b"\0"):
            if not raw:
                continue
            path = raw.decode()
            workspace.path(path)
            if not matches(path, task.allowed_paths) or not matches(path, workspace.config.write_paths):
                raise FactoryError("Task checkpoint changes a path outside the approved scope")

    def _reconcile_task(
        self, project_id: str, task_id: str, operation: str,
    ) -> TaskIntegrationResult:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            task = self._worktree_task(project, task_id)
            record = self._require_task_worktree(project, task_id)
            target = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{target.root}"):
                return self._reconcile_task_at_target(project, task, record, target, operation)

    def _reconcile_task_at_target(
        self, project: Project, task: AgentTask, record: TaskWorktree, target: Workspace, operation: str,
    ) -> TaskIntegrationResult:
        git = task_git(target)
        branch, head = git.identity()
        if branch != project.branch or not head or not project.head:
            raise FactoryError("The registered project branch changed")
        git.call("merge-base", "--is-ancestor", project.head, head)
        git.assert_index_clean(head)
        git.assert_worktree_clean(target, target.snapshot())
        if record.pending_operation is not None:
            if record.pending_operation != operation or head not in {record.pending_target, record.pending_revision}:
                raise FactoryError("The pending task operation no longer matches the project revision")
        elif operation == "integrate":
            if record.integration:
                git.call("merge-base", "--is-ancestor", record.rollback or record.integration, head)
                return TaskIntegrationResult(revision=record.rollback or record.integration)
            workspace, source_git, current = self._task_workspace(target, record)
            if record.checkpoint is None or current != record.checkpoint:
                raise FactoryError("Integration requires a current approved task checkpoint")
            self._validate_task_revision(task, record, workspace, source_git, current)
            change = current
        else:
            if record.rollback:
                git.call("merge-base", "--is-ancestor", record.rollback, head)
                return TaskIntegrationResult(revision=record.rollback)
            if not record.integration or not record.integration_base:
                raise FactoryError("Rollback requires a recorded integration")
            git.call("merge-base", "--is-ancestor", record.integration, head)
            prior = git.call("rev-parse", f"{record.integration_base}^{{tree}}").decode().strip()
            change = git.call("commit-tree", prior, "-p", record.integration,
                              "-m", f"Reverse task {task.task_id}").decode().strip()

        if record.pending_operation is None:
            tree = merge_task_tree(git, head, change)
            if tree is None:
                return TaskIntegrationResult(conflict=True)
            applied_paths = git.call("diff", "--name-only", "--no-renames", "-z", head, tree, "--")
            self._validate_task_paths(task, target, applied_paths)
            revision = git.call("commit-tree", tree, "-p", head,
                                "-m", f"Factory {operation} task {task.task_id}").decode().strip()
            record.pending_target = head
            record.pending_revision = revision
            record.pending_operation = operation
            self._save_task_worktree(project, record, "task_git_operation_prepared")
        revision = record.pending_revision
        if revision is None:
            raise FactoryError("The pending task operation lacks a revision")
        if head != revision:
            git.call("merge", "--ff-only", revision)
        if git.identity() != (project.branch, revision):
            raise FactoryError("The project did not advance to the exact planned revision")
        project.head = revision
        project.inventory = target.snapshot()
        project.baseline = project.inventory.copy()
        if operation == "integrate":
            record.integration = revision
            record.integration_base = record.pending_target
        else:
            record.rollback = revision
        record.pending_operation = None
        record.pending_target = None
        record.pending_revision = None
        self._save_task_worktree(project, record, f"task_{operation}_complete")
        return TaskIntegrationResult(revision=revision)

    def attach(self, project_id: str, prd: Path, references: list[Path]) -> Project:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self.store.apply_control(project)
            if project.stage != "source" or project.status != "ready":
                raise FactoryError("Attach a PRD to a fresh registration")
            project.stage = "prd"
            self.store.checkpoint(
                project,
                "source_attached",
                artifacts={
                    "source": [entry.model_dump() for entry in load_sections(prd)],
                    "references": [
                        entry.model_dump() for path in references for entry in load_sections(path)
                    ],
                },
            )
            return project

    async def run_projects(
        self, project_ids: list[str], *, concurrency: int | None = None,
    ) -> dict[str, Project]:
        """Run registered projects through the shared router and normal LangGraph workflow."""
        if len(project_ids) != len(set(project_ids)):
            raise FactoryError("Shared execution requires distinct project IDs")
        if concurrency is not None and (type(concurrency) is not int or concurrency < 1):
            raise FactoryError("Shared execution concurrency must be positive")
        for project_id in project_ids:
            self._check_billing_mode(self.store.get(project_id))
        names = self.settings.active_models
        capacity = sum(self.settings.models.models[name].concurrency for name in names)
        limit = asyncio.Semaphore(min(concurrency or capacity, capacity))

        async def dispatch(project_id: str) -> Project:
            async with limit:
                return await self.run(project_id, interruptible=True)

        calls = [asyncio.create_task(dispatch(project_id)) for project_id in project_ids]
        results = await asyncio.gather(*calls, return_exceptions=True)
        completed = {}
        for project_id, result in zip(project_ids, results, strict=True):
            if isinstance(result, BaseException):
                raise result
            completed[project_id] = result
        return completed

    async def _run_interruptible_stage(self, project: Project, invocation: Awaitable[Any]) -> bool:
        """Stop an active graph node before reconciling its durable cancellation."""
        async def wait_for_cancel() -> None:
            while self.store.pending_control(project.id) != "cancel":
                await asyncio.sleep(0.05)

        active = asyncio.ensure_future(invocation)
        cancellation = asyncio.create_task(wait_for_cancel())
        try:
            completed, _ = await asyncio.wait((active, cancellation), return_when=asyncio.FIRST_COMPLETED)
            if cancellation in completed:
                await cancellation
                return True
            await active
            return False
        finally:
            for child in (active, cancellation):
                if not child.done():
                    child.cancel()
            await asyncio.gather(active, cancellation, return_exceptions=True)

    async def run_autonomous(self, project_id: str, task_id: str) -> Project:
        """Run at most the explicitly approved current task and honor every existing gate."""
        return await self.run(project_id, interruptible=True, autonomous_task=task_id)

    def _autonomous_task(self, project: Project, task_id: str) -> AgentTask:
        if project.status != "ready" or project.gate or project.question:
            raise FactoryError("Autonomous execution requires a ready project with no pending gate")
        tasks = self._task_plan(project)
        index = project.task_index - int(project.stage == "checkpoint_architecture")
        if (not 0 <= index < len(tasks) or tasks[index].task_id != task_id
                or project.stage not in {*TEST_STAGES, "red", "validation", "review", "evaluation",
                                         "checkpoint", "checkpoint_architecture", "recovery"}):
            raise FactoryError("Autonomous execution requires the approved current task")
        return tasks[index]

    def request_autonomous_exception(
        self, project_id: str, task_id: str, category: AutonomousExceptionKind, reason: str,
    ) -> Project:
        """Stop autonomous work pending a human decision about a consequential operation."""
        if category not in get_args(AutonomousExceptionKind) or not reason.strip():
            raise FactoryError("An authorized exception category and explanation are required")
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            self._autonomous_task(project, task_id)
            ws = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{ws.root}"):
                self._assert_snapshot(project, ws)
                value = {"project": project.id, "task": task_id, "stage": project.stage,
                         "category": category, "reason": redact(reason)[:1200],
                         "revision": self._revision(project)}
                exact = fingerprint(value)
                project.autonomous = True
                project.question = f"Review the autonomous exception. Use 'approve {exact}' or 'reject {exact}'."
                self._gate(project, "autonomous-exception", value, {
                    "_active-autonomous-exception.json": value,
                    f"autonomous-exception-{exact}.json": value,
                })
                self.store.log(project.id, "autonomous_escalation", category=category, task=task_id,
                               fingerprint=exact, revision=value["revision"])
                return project

    def _decide_autonomous_exception(self, project: Project, approval: Approval) -> Project:
        value = self._get(project, "_active-autonomous-exception.json", {})
        if (not project.autonomous or project.status != "waiting" or project.gate != "autonomous-exception"
                or not approval.actor.strip() or project.pending_fingerprint != approval.fingerprint
                or fingerprint(value) != approval.fingerprint or value.get("project") != project.id
                or value.get("revision") != self._revision(project) or value.get("stage") != project.stage):
            self.store.log(project.id, "autonomous_exception_denied", task=value.get("task"),
                           category=value.get("category"), reason="Stale or invalid approval")
            raise FactoryError("Approval does not match the active autonomous exception")
        ws = Workspace(Path(project.workspace), self.settings.security)
        with self.store.lock(f"workspace:{ws.root}"):
            self._assert_snapshot(project, ws)
            tasks = self._task_plan(project)
            index = project.task_index - int(project.stage == "checkpoint_architecture")
            if not 0 <= index < len(tasks) or tasks[index].task_id != value["task"]:
                raise FactoryError("The autonomous exception is for a stale task")
            decision = {**value, **approval.model_dump()}
            # Approval records a decision; the actual operation must still use its existing authorized entry point.
            if approval.approved:
                project.status, project.stop_reason = "ready", None
                project.gate = project.pending_fingerprint = project.question = None
            else:
                project.status, project.stop_reason = "blocked", "Human rejected the autonomous exception"
            self.store.checkpoint(project, "autonomous_exception_decided", decision, {
                f"autonomous-exception-{approval.fingerprint}-decision.json": decision,
            })
            return project

    async def run(self, project_id: str, *, planning_only: bool = False,
                  interruptible: bool = False, autonomous_task: str | None = None) -> Project:
        with self.store.lock(project_id):
            project, memory = self.store.restore_checkpoint(project_id)
            self._check_billing_mode(project)
            self.store.apply_control(project)
            admitted_index = project.task_index - int(project.stage == "checkpoint_architecture")
            if autonomous_task is not None:
                try:
                    task = self._autonomous_task(project, autonomous_task)
                    validate_task(task, Workspace(Path(project.workspace), self.settings.security))
                except FactoryError as exc:
                    self.store.log(project.id, "autonomous_denied", task=autonomous_task, reason=redact(str(exc)))
                    raise
                project.autonomous = True
                self.store.checkpoint(project, "autonomous_task_admitted", {
                    "task": task.task_id, "revision": self._revision(project), "monitoring_enabled": False,
                })
            if project.stage == "source":
                raise FactoryError("Attach a PRD before planning this registration")
            if project.status != "ready":
                return project
            if planning_only and project.stage not in PLANNING_STAGES:
                return project
            workspace = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{workspace.root}"):
                self.store.reconcile_dispatch(project.id)
                if memory.active_task:
                    self.store.log(project.id, "working_memory_restored", task=memory.active_task,
                                   stage=memory.stage, checkpoint=memory.last_checkpoint,
                                   repair_count=memory.repair_count,
                                   context_fingerprint=fingerprint(memory.project_context.model_dump())
                                   if memory.project_context is not None else None)
                graph = StateGraph(GraphState)

                def node(stage: str) -> Any:
                    async def process(state: GraphState) -> GraphState:
                        if stage != state["stage"] or stage != project.stage:
                            raise FactoryError(
                                "Persisted workflow position does not match the graph"
                            )
                        await self._step(project, workspace)
                        return {"stage": project.stage}

                    return process

                for stage in STAGES:
                    graph.add_node(stage, node(stage))
                    graph.add_edge(stage, END)
                graph.add_conditional_edges(
                    START, lambda state: state["stage"], {key: key for key in STAGES}
                )
                compiled = graph.compile()
                while True:
                    self.store.apply_control(project)
                    if (autonomous_task is not None and project.task_index != admitted_index
                            and project.stage != "checkpoint_architecture"):
                        break
                    if project.status != "ready":
                        break
                    if planning_only and project.stage not in PLANNING_STAGES:
                        break
                    try:
                        invocation = compiled.ainvoke({"stage": project.stage})
                        if interruptible:
                            if await self._run_interruptible_stage(project, invocation):
                                project = self.store.get(project_id)
                                self.store.apply_control(project)
                                break
                        else:
                            await invocation
                    except BudgetExhausted as exc:
                        project = self.store.get(project_id)
                        self.store.apply_control(project)
                        if project.status == "ready":
                            project.status = "paused"
                            project.stop_reason = str(exc)
                            self.store.checkpoint(project, "budget_exhausted", {
                                "stage": project.stage, "scope": exc.scope, "metric": exc.metric,
                            })
                        break
                    except (FactoryError, OSError) as exc:
                        project = self.store.get(project_id)
                        if isinstance(exc, RecoverableFailure) and project.candidate and project.stage in RECOVERABLE_STAGES:
                            task = self._task_plan(project)[project.task_index]
                            if self._begin_recovery(project, task, exc):
                                continue
                        project.status = "blocked"
                        project.stop_reason = (
                            redact(str(exc))
                            if isinstance(exc, FactoryError)
                            else type(exc).__name__
                        )
                        self.store.checkpoint(
                            project,
                            "escalation",
                            {
                                "stage": project.stage,
                                "reason": project.stop_reason,
                            },
                        )
                        break
            return project

    async def standalone(
        self, project_id: str, agent: str, objective: str, sources: list[Path]
    ) -> dict[str, Any]:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            ws = Workspace(Path(project.workspace), self.settings.security)
            if agent not in self.settings.agents.agents:
                raise FactoryError("Unknown agent")
            sections = [section for path in sources for section in load_sections(path)]
            if (
                not sections
                and agent in {"prd", "ingestion"}
                and "source" in self.store.artifact_names(project.id)
            ):
                sections = self._sections(project)
            if agent not in {"prd", "ingestion"} and len(sections) > 1:
                raise FactoryError("Use a focused input for standalone agents")
            inputs: list[SourceSection | None] = [*sections] if sections else [None]
            results = []
            for part in inputs:
                raw_tasks = self._get(project, "TASKS.json", [])
                task = None
                evidence = {"workspace": sorted(project.inventory)}
                if raw_tasks:
                    task = Plan.model_validate({"tasks": raw_tasks}).ordered()[
                        min(project.task_index, len(raw_tasks) - 1)
                    ]
                    evidence = self._evidence(project, task, ws)
                if agent == "planner":
                    self._add_architecture_proposals(project, evidence)
                if part:
                    evidence.update(self._source_input(part))
                result = await self._invoke(
                    project, ws, agent, objective, evidence, task, detached=True
                )
                assert result is not None
                results.append(result.model_dump())
            key = f"standalone-{agent}.json"
            self.store.checkpoint(project, "standalone", {"agent": agent}, {key: results})
            return {"artifact": key, "results": results}

    def record_defect_detection(
        self, project_id: str, task_id: str, defect: ObservedDefect,
    ) -> dict[str, Any]:
        """Open a finding. Reproduction is a distinct, evidence-bound transition."""
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            ws = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{ws.root}"):
                self._assert_snapshot(project, ws)
                task = self._worktree_task(project, task_id)
                if defect.source_agent not in DEFECT_INDEPENDENT_ROLES | {"user_simulator"}:
                    raise FactoryError("Defect detection requires a review or evaluation role")
                if not defect.evidence or not defect.requirement_ids or set(defect.requirement_ids) - set(task.requirement_ids):
                    raise FactoryError("Defect detection requires evidence and approved requirements")
                entry = DefectTransition(
                    defect_id=defect.bug_id, phase="detected", role=defect.source_agent, task_id=task_id,
                    revision=self._revision(project), evidence=defect.model_dump(),
                )
                self.store.append_defect_transition(project.id, entry, expected_length=0)
                return entry.model_dump()

    def advance_defect(
        self, project_id: str, defect_id: str, phase: DefectPhase, *, role: str, artifact: str,
    ) -> dict[str, Any]:
        """Apply a transition from a trusted workflow role against current project evidence."""
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            ws = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{ws.root}"):
                self._assert_snapshot(project, ws)
                history = self.store.defect_history(project.id, defect_id)
                self._check_defect_transition(history, phase, role)
                proof = self.store.artifact(project.id, artifact)
                revision = self._revision(project)
                if not isinstance(proof, dict) or proof.get("defect_id") != defect_id or proof.get("revision") != revision:
                    raise FactoryError("Defect evidence does not match its project revision and finding")
                task_id = self._check_defect_evidence(project, ws, history, phase, proof)
                entry = DefectTransition(
                    defect_id=defect_id, phase=phase, role=role, task_id=task_id, revision=revision,
                    artifact=artifact, evidence=proof,
                )
                self.store.append_defect_transition(project.id, entry, expected_length=len(history))
                return entry.model_dump()

    @staticmethod
    def _check_defect_transition(history: list[dict[str, Any]], phase: DefectPhase, role: str) -> None:
        if not history or phase not in DEFECT_PREREQUISITES:
            raise FactoryError("A recorded detection is required")
        if phase in {"closed", "escalated", "re_evaluated"} and role not in DEFECT_INDEPENDENT_ROLES:
            raise FactoryError("An independent role is required for defect disposition")
        if history[-1]["phase"] != DEFECT_PREREQUISITES[phase]:
            if phase == "correction_task":
                raise FactoryError("Correction requires recorded failing regression-test evidence")
            if phase in {"closed", "escalated"}:
                raise FactoryError("Disposition requires independent re-evaluation")
            raise FactoryError("The defect transition is out of order")
        authorities = {
            "reproduced": DEFECT_INDEPENDENT_ROLES | {"user_simulator"},
            "unreproducible": DEFECT_INDEPENDENT_ROLES | {"user_simulator"},
            "regression_test": {"tester"}, "correction_task": {"planner"},
            "implemented": {"coder", "debugger"}, "validated": {"tester"},
        }
        if phase in authorities and role not in authorities[phase]:
            raise FactoryError("The role cannot record this defect transition")

    def _check_defect_evidence(
        self, project: Project, ws: Workspace, history: list[dict[str, Any]],
        phase: DefectPhase, proof: dict[str, Any],
    ) -> str:
        source = history[0]["task_id"]
        task_id = next((entry["task_id"] for entry in history if entry["phase"] == "correction_task"), source)
        if phase in {"reproduced", "unreproducible"}:
            if proof.get("observed") is not (phase == "reproduced"):
                raise FactoryError("The recorded observation does not establish the finding outcome")
        elif phase == "regression_test":
            source_task = self._worktree_task(project, source)
            run = Validation.model_validate(proof.get("run"))
            path = proof.get("path")
            if not isinstance(path, str) or not matches(path, ws.config.test_paths):
                raise FactoryError("Regression evidence requires a test path")
            ws.path(path)
            if (not matches(path, source_task.allowed_paths) or run.command not in source_task.validation_commands
                    or not run.environment.startswith("docker:sha256:") or run.timed_out or run.exit_code != 1
                    or f"FAILED {path}::" not in run.stdout):
                raise FactoryError("Regression evidence requires a failing approved Docker test")
        elif phase == "correction_task":
            task_id = proof.get("task_id")
            if not isinstance(task_id, str) or task_id == source:
                raise FactoryError("A distinct approved correction task is required")
            task = self._worktree_task(project, task_id)
            if not set(history[0]["evidence"]["requirement_ids"]).issubset(task.requirement_ids):
                raise FactoryError("The correction task does not cover the finding requirements")
            regression_path = history[-1]["evidence"]["path"]
            if not matches(regression_path, task.allowed_paths):
                raise FactoryError("The correction task does not cover the recorded regression test")
        elif phase in {"implemented", "validated", "re_evaluated"}:
            if proof.get("task_id") != task_id:
                raise FactoryError("Evidence does not match the approved correction task")
            if phase == "implemented" and (not project.head or proof.get("checkpoint") != project.head):
                raise FactoryError("Implementation evidence requires the current Git checkpoint")
            if phase == "validated":
                runs = [Validation.model_validate(run) for run in proof.get("runs", [])]
                task = self._worktree_task(project, task_id)
                if ([run.command for run in runs] != task.validation_commands or
                        not all(run.passed and run.environment.startswith("docker:sha256:") for run in runs)):
                    raise FactoryError("Correction requires passing mandatory Docker validation")
            if phase in {"validated", "re_evaluated"} and history[-1]["revision"] != self._revision(project):
                raise FactoryError("Correction evidence is for a different revision")
            if phase == "re_evaluated" and type(proof.get("passed")) is not bool:
                raise FactoryError("An independent re-evaluation verdict is required")
        elif phase in {"closed", "escalated"}:
            independent = history[-1]
            if independent["revision"] != self._revision(project):
                raise FactoryError("Independent re-evaluation is for a different revision")
            if independent["evidence"]["passed"] != (phase == "closed"):
                raise FactoryError("Disposition does not match the independent verdict")
        return task_id

    async def evaluate_project_event(
        self, project_id: str, event: ProjectEvaluationEvent, task_id: str, *, attempt: int = 1,
        user_facing: bool = False, risk: str = "minor", cost_pressure: bool = False,
    ) -> dict[str, Any]:
        """Run and record the checks selected for a project event at its exact revision."""
        request = ProjectEvaluationRequest(event=event, task_id=task_id, attempt=attempt,
                                           user_facing=user_facing, risk=risk, cost_pressure=cost_pressure)
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            self.store.apply_control(project)
            if project.status not in {"ready", "complete"} or project.gate or project.question:
                raise FactoryError("Project is not ready for evaluation")
            ws = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{ws.root}"):
                self._assert_snapshot(project, ws)
                task = self._worktree_task(project, request.task_id)
                validate_task(task, ws)
                return (await self._run_project_evaluation(project, ws, task, request)).model_dump()

    @staticmethod
    def _project_evaluation_schedule(request: ProjectEvaluationRequest) -> list[str]:
        defaults = list(PROJECT_EVALUATION_DEFAULTS[request.event])
        if request.event == "feature_completed" and request.user_facing:
            defaults.insert(1, "user_simulator")
        if request.risk == "high" and not request.cost_pressure:
            defaults = list(dict.fromkeys([*defaults, "regression_evaluator", "security_evaluator"]))
        return defaults

    async def _run_project_evaluation(
        self, project: Project, ws: Workspace, task: AgentTask, request: ProjectEvaluationRequest,
    ) -> ProjectEvaluationReport:
        report = ProjectEvaluationReport(
            **request.model_dump(), revision=self._revision(project),
            scheduled=self._project_evaluation_schedule(request),
        )
        sequence = self.store.begin_project_evaluation(project.id, report)
        if "tests" in report.scheduled:
            try:
                image = self.runner.check(ws)
                for command in task.validation_commands:
                    run = self.runner.run(ws, command, "run_tests")
                    if run.command != command or not image.startswith("sha256:") or run.environment != f"docker:{image}":
                        raise FactoryError("Deterministic validation does not match the approved Docker runner")
                    report.deterministic_validation.append(run)
            except (FactoryError, OSError) as exc:
                report.validation_error = redact(str(exc))[:300]
        for role in report.scheduled:
            if role != "tests":
                self._assert_snapshot(project, ws)
                report.independent_verdicts.append(
                    await self._project_event_verdict(project, ws, task, report, role)
                )
        self._assert_snapshot(project, ws)
        commands_pass = "tests" not in report.scheduled or (
            not report.validation_error
            and [run.command for run in report.deterministic_validation] == task.validation_commands
            and all(run.passed for run in report.deterministic_validation)
        )
        report.passed = commands_pass and all(verdict.status == "passed" for verdict in report.independent_verdicts)
        report.state = "complete"
        self.store.finish_project_evaluation(project.id, sequence, report)
        return report

    async def _project_event_verdict(
        self, project: Project, ws: Workspace, task: AgentTask, report: ProjectEvaluationReport, role: str,
    ) -> ProjectEvaluationVerdict:
        try:
            result = await self._invoke(
                project, ws, role, f"Evaluate project event {report.event} at the recorded revision.",
                {"revision": report.revision, "validation": [run.model_dump() for run in report.deterministic_validation]},
                task, resumable_question=False,
            )
            if result is None or result.question or not result.payload:
                return ProjectEvaluationVerdict(role=role, status="unavailable", detail="No independent verdict")
            if role == "architect":
                Architecture.model_validate(result.payload)
                passed = True
            elif role == "reviewer":
                review = Review.model_validate(result.payload)
                passed = review.approved and not blocked(review)
            else:
                evaluation = Evaluation.model_validate(result.payload)
                try:
                    self._require_passing_evaluation(task, role, evaluation)
                    passed = True
                except FactoryError:
                    passed = False
            return ProjectEvaluationVerdict(role=role, status="passed" if passed else "failed", payload=result.payload)
        except (FactoryError, OSError, ValueError) as exc:
            return ProjectEvaluationVerdict(role=role, status="unavailable", detail=redact(str(exc))[:300])

    def require_project_evaluation_release(self, project_id: str) -> None:
        with self.store.lock(project_id):
            self._require_managed_release_evaluation(self.store.get(project_id), required=True)

    def _require_managed_release_evaluation(self, project: Project, *, required: bool = False) -> None:
        history = self.store.project_evaluation_history(project.id)
        if not required and not history:
            return
        revision = self._revision(project)
        latest = next((item for item in reversed(history)
                       if item["event"] == "release" and item["revision"] == revision), None)
        if not latest or latest["state"] != "complete" or not latest["passed"]:
            raise FactoryError("A passing release evaluation is required for this project revision")
        required_roles = {"security_evaluator", "final_evaluator"}
        actual = {item["role"] for item in latest["independent_verdicts"] if item["status"] == "passed"}
        if not required_roles.issubset(actual) or not latest["deterministic_validation"]:
            raise FactoryError("The release evaluation lacks mandatory independent verdicts or validation")

    def handoff_release(
        self, project_id: str, approval: ReleaseApproval | None
    ) -> ReleaseCandidate:
        from factory.handoff import verify_release_handoff

        return verify_release_handoff(self, project_id, approval)

    def _check_billing_mode(self, project: Project) -> None:
        if project.subscription_mode != self.settings.subscriptions:
            raise FactoryError("Use the billing profile recorded when this project was registered")

    def retry_tests(self, project_id: str, reason: str) -> Project:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            if (
                project.status != "blocked"
                or project.stage not in {"validation", "debugging", "red"}
                or project.head
                or project.baseline
                or project.test_replay >= self.settings.agents.agents["tester"].retries
                or not reason.strip()
            ):
                raise FactoryError(
                    "Test correction requires a blocked first task with an empty baseline"
                )
            task = self._task_plan(project)[project.task_index]
            original = self.store.artifact(project.id, f"{task.task_id}-validation.json")
            if not original or all(Validation.model_validate(value).passed for value in original):
                raise FactoryError("Test correction requires recorded failing validation")
            project.test_replay += 1
            project.status = "ready"
            project.stop_reason = None
            project.stage = "testing"
            self.store.checkpoint(
                project,
                "test_replay_requested",
                {"task": task.task_id, "reason": redact(reason)},
                {f"{task.task_id}-test-correction.txt": reason[:1600]},
            )
            return project

    def set_status(self, project_id: str, action: str) -> Project:
        try:
            return self._set_status(project_id, action)
        except Busy:
            if action not in {"pause", "cancel"}:
                raise
            project = self.store.get(project_id)
            self.store.request_control(project.id, "pause" if action == "pause" else "cancel")
            project.stop_reason = f"{action} requested at the next checkpoint"
            return project

    def _set_status(self, project_id: str, action: str) -> Project:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self.store.apply_control(project)
            previous = project.status
            if action == "pause" and previous == "ready":
                project.status = "paused"
            elif action == "resume" and previous in {"paused", "blocked", "cancelled"}:
                if previous == "cancelled":
                    self._verify_cancelled_resume(project)
                self.store.reconcile_dispatch(project.id)
                project.status = "waiting" if project.gate or project.question else "ready"
                project.stop_reason = None
            elif action == "cancel" and previous not in {"complete", "cancelled"}:
                self.store.reconcile_dispatch(project.id)
                project.status = "cancelled"
            else:
                raise FactoryError(f"Cannot {action} a project in state {project.status}")
            self.store.checkpoint(project, action, {"previous": previous, "current": project.status, "stage": project.stage})
            return project

    def _verify_cancelled_resume(self, project: Project) -> None:
        self._check_billing_mode(project)
        ws = Workspace(Path(project.workspace), self.settings.security)
        with self.store.lock(f"workspace:{ws.root}"):
            if project.stage in TEST_STAGES:
                if Git(ws.root).identity() != (project.branch, project.head):
                    raise FactoryError("Cancelled work cannot resume on a different Git baseline")
            elif project.stage == "checkpoint":
                if Git(ws.root).identity()[0] != project.branch or ws.snapshot() != project.inventory:
                    raise FactoryError("Cancelled checkpoint cannot resume in a changed workspace")
            else:
                self._assert_snapshot(project, ws)
            if project.stage in {*TEST_STAGES, "red", "validation", "review", "evaluation", "checkpoint", "checkpoint_architecture", "recovery"}:
                self._task_plan(project)
            if project.gate and not project.pending_fingerprint:
                raise FactoryError("Cancelled work cannot resume with an incomplete approval gate")

    def answer(self, project_id: str, text: str) -> Project:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            if project.status != "waiting" or not project.question:
                raise FactoryError("No agent question is awaiting an answer")
            if project.gate == "autonomous-exception":
                parts = text.split()
                if len(parts) != 2 or parts[0] not in {"approve", "reject"}:
                    raise FactoryError("Use approve or reject with the active autonomous exception fingerprint")
                return self._decide_autonomous_exception(project, Approval(
                    gate="autonomous-exception", fingerprint=parts[1], approved=parts[0] == "approve",
                    actor="operator",
                ))
            if project.gate == "architecture":
                parts = text.split()
                if len(parts) != 2 or parts[0] not in {"approve", "reject"}:
                    raise FactoryError("Use approve or reject with the active architecture fingerprint")
                return self._approve_locked(project, Approval(
                    gate="architecture", fingerprint=parts[1], approved=parts[0] == "approve",
                    actor="operator",
                ))
            if project.waiting_agent == "validation_operator":
                return self._answer_profile_operator_review(project, text)
            key = self._answers_key(project)
            answers = self._get(project, key, [])
            answers.append({"question": project.question, "answer": redact(text)[:1200]})
            project.status = "ready"
            project.question = None
            project.waiting_agent = None
            self.store.checkpoint(project, "answered", artifacts={key: answers})
            return project

    def approve(self, project_id: str, approval: Approval) -> Project:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            return self._approve_locked(project, approval)

    def _approve_locked(self, project: Project, approval: Approval) -> Project:
        if approval.gate == "autonomous-exception":
            return self._decide_autonomous_exception(project, approval)
        if (
            project.status != "waiting"
            or project.gate != approval.gate
            or project.pending_fingerprint != approval.fingerprint
        ):
            if project.supervised:
                self.store.log(project.id, "approval_mismatch", gate=approval.gate,
                               revision=self._revision(project))
            raise FactoryError("Approval does not match the active gate and fingerprint")
        if project.supervised:
            if not approval.actor.strip():
                raise FactoryError("Supervised approval requires an operator identity")
            if approval.approved and approval.gate in {"architecture", "plan"}:
                workspace = Workspace(Path(project.workspace), self.settings.security)
                with self.store.lock(f"workspace:{workspace.root}"):
                    self._assert_snapshot(project, workspace)
                    if approval.gate == "architecture":
                        value = self._architecture_approval_value(
                            project, self.store.artifact(project.id, "architecture.json"),
                        )
                    else:
                        plan = Plan.model_validate({"tasks": self.store.artifact(project.id, "TASKS.json")})
                        value = self._plan_fingerprint(project, plan)
                    if fingerprint(value) != approval.fingerprint:
                        self.store.log(project.id, "approval_mismatch", gate=approval.gate,
                                       revision=self._revision(project))
                        raise FactoryError(f"Approval does not match the current {approval.gate}")
        artifacts = {f"approval-{approval.gate}.json": approval.model_dump()}
        if approval.approved and approval.gate == "prd":
            artifacts.update(self._approve_intake(project, approval))
        if approval.approved and approval.gate == "checkpoint":
            task = self._task_plan(project)[project.task_index]
            ws = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{ws.root}"):
                self._assert_snapshot(project, ws)
                if fingerprint(self._checkpoint_value(project, task)) != approval.fingerprint:
                    raise FactoryError("Checkpoint approval does not match the current candidate revision")
        project.status = "ready" if approval.approved else "blocked"
        project.stop_reason = None if approval.approved else "Human rejected the approval"
        if approval.approved:
            project.stage = {
                "prd": "ingestion", "architecture": "planning", "plan": "testing", "checkpoint": "checkpoint",
            }[approval.gate]
            if approval.gate == "architecture":
                project.question = None
            project.gate = None
            project.pending_fingerprint = None
            project.section_index = 0
        decision = approval.model_dump()
        if project.supervised:
            decision.update(revision=self._revision(project), outcome="approved" if approval.approved else "rejected")
        if approval.gate == "checkpoint":
            decision["task_state"] = (TaskState.APPROVED if approval.approved else TaskState.CHANGES_REQUESTED).value
        self.store.checkpoint(project, "approval", decision, artifacts)
        return project

    def _get(self, project: Project, key: str, default: Any) -> Any:
        if key not in self.store.artifact_names(project.id):
            return default
        return self.store.artifact(project.id, key)

    def _sections(self, project: Project) -> list[SourceSection]:
        return [
            SourceSection.model_validate(part) for part in self.store.artifact(project.id, "source")
        ]

    def _source_input(self, section: SourceSection) -> dict[str, Any]:
        return {"source": {"reference": source_ref(section), "text": section.text}}

    def _answers_key(self, project: Project) -> str:
        return f"answers-{project.stage}-{project.task_index}-{project.section_index}-{project.eval_index}"

    async def _invoke(
        self,
        project: Project,
        ws: Workspace,
        role: str,
        objective: str,
        evidence: dict[str, Any],
        task: AgentTask | None = None,
        *,
        detached: bool = False,
        recovery: RecoveryRoute | None = None,
        resumable_question: bool = True,
    ) -> AgentResult | None:
        if task and role in {"tester", "coder", "debugger", "regression_evaluator"}:
            tasks = self._get(project, "ISSUE_TASK_TRACE.json", {}).get("tasks", {})
            if tasks.get(task.task_id, {}).get("refactor_issue"):
                objective += " Approved refactor provenance: " + encode(tasks[task.task_id])
        spec = self.settings.agents.agents[role]
        if spec.output not in OUTPUTS:
            raise FactoryError("Agent output contract is unavailable")
        past_answers = self._get(project, self._answers_key(project), []) if not detached else []
        answers = [f"{pair['question']} Answer: {pair['answer']}" for pair in past_answers]
        self.store.log(
            project.id,
            "agent",
            agent=role,
            task=task.task_id if task else None,
            stage=project.stage,
            permissions=spec.tools,
        )
        agent = Agent(
            self.settings,
            self.store,
            self.router,
            project,
            ws,
            self.runner,
            role,
            allow_commands=not detached and task is not None,
            recovery=recovery,
        )
        result = await agent.execute(
            task,
            AgentContext(
                project_id=project.id,
                objective=objective,
                task=task,
                evidence=evidence,
                answers=answers,
            ),
        )
        if project.candidate and not detached and result.question is None:
            self.store.log(
                project.id,
                "agent_contribution",
                role=role,
                task=task.task_id if task else None,
                stage=project.stage,
                revision=self._revision(project),
                outcome={
                    "summary": result.summary,
                    "payload_sha256": fingerprint(result.payload),
                    "changes": [
                        {"path": change.path, "sha256": digest(change.content.encode("utf-8"))}
                        for change in result.changes
                    ],
                },
            )
        if result.question and not detached and resumable_question:
            if project.question_count >= 20:
                raise FactoryError("Project exceeded its resumable question limit")
            project.question_count += 1
            project.status = "waiting"
            project.question = result.question
            project.waiting_agent = role
            self.store.checkpoint(project, "question", {"agent": role, "question": result.question})
            return None
        return result

    def _move(self, project: Project, stage: str, artifacts: dict[str, Any] | None = None) -> None:
        project.question = None
        project.waiting_agent = None
        project.stage = stage
        transition = (artifacts or {}).get("_correction-transition.json")
        details = {"stage": stage, "task_index": project.task_index, **(transition or {})}
        self.store.checkpoint(project, "task_transition" if transition else "stage", details, artifacts)

    def _gate(
        self, project: Project, label: str, value: Any, artifacts: dict[str, Any] | None = None
    ) -> None:
        project.gate = label
        project.pending_fingerprint = fingerprint(value)
        project.status = "waiting"
        details = {"gate": label, "fingerprint": project.pending_fingerprint}
        if project.supervised:
            details["revision"] = self._revision(project)
        if label == "checkpoint":
            details["task_state"] = TaskState.AWAITING_APPROVAL.value
        self.store.checkpoint(project, "approval_required", details, artifacts)

    def _approval(self, project: Project, gate: str, value: Any) -> None:
        record = Approval.model_validate(self.store.artifact(project.id, f"approval-{gate}.json"))
        if not record.approved or record.fingerprint != fingerprint(value):
            raise FactoryError(f"The {gate} approval is stale")

    def _assert_snapshot(self, project: Project, ws: Workspace) -> None:
        if ws.snapshot() != project.inventory:
            raise FactoryError("Workspace content changed outside the workflow")
        if Git(ws.root).identity() != (project.branch, project.head):
            raise FactoryError("Workspace Git branch or checkpoint changed outside the workflow")

    async def _step(self, project: Project, ws: Workspace) -> None:
        stage = project.stage
        profile_validation = stage == "validation" and self._profile_for(project) is not None
        if stage not in {*TEST_STAGES, "checkpoint"} and not profile_validation:
            self._assert_snapshot(project, ws)
        if stage == "recovery":
            await self._recover(project, ws)
        elif stage == "intent":
            await self._intent(project, ws)
        elif stage == "prd":
            await self._prd(project, ws)
        elif stage == "supplement":
            await self._reconcile_supplement(project, ws)
        elif stage == "intake_intent":
            await self._intake_intent(project, ws)
        elif stage == "ingestion":
            await self._ingest(project, ws)
        elif stage == "architecture":
            await self._architecture(project, ws)
        elif stage == "planning":
            await self._planning(project, ws)
        elif stage == "checkpoint_architecture":
            await self._checkpoint_architecture(project, ws)
        else:
            await self._task_step(project, ws)

    def _intake_request(self, project: Project) -> str | None:
        return self._get(project, "_prompt-intake-source.json", self._get(project, "request", None))

    def _confirmed_intent(self, project: Project) -> dict[str, Any] | None:
        return self._get(project, "_prompt-intake-intent.json", self._get(project, "intent.json", None))

    async def _intent(self, project: Project, ws: Workspace) -> None:
        request = self._intake_request(project)
        if request is None:
            raise FactoryError("The prompt intake source is missing")
        intent = await self._invoke(
            project,
            ws,
            "intent",
            "Use grill-me to resolve consequential questions and record the confirmed product intent.",
            {"source": request},
        )
        if intent:
            self._move(
                project,
                "prd",
                {
                    "INTENT.md": intent.payload["markdown"],
                    "intent.json": intent.payload,
                    "_prompt-intake-source.json": request,
                    "_prompt-intake-intent.json": intent.payload,
                },
            )

    async def _reconcile_supplement(self, project: Project, ws: Workspace) -> None:
        original = self.store.artifact(project.id, "_supplement-original.json")
        index = project.section_index
        part = SourceSection.model_validate(original["sections"][index])
        result = await self._invoke(
            project,
            ws,
            "prd",
            "Assess only this original PRD section against the supplemental instructions. "
            "Flag changes to behavior, constraints, or acceptance criteria as material. "
            "Describe conflicts in gaps and ask about unresolved disagreements. If applying a change, "
            "return the full revised section and retain all unaffected requirements and IDs.",
            {"source": {**self._source_input(part)["source"], "supplement": original["supplement"]}},
        )
        if not result:
            return
        verdict = PRDValidation.model_validate(result.payload)
        if not verdict.accepted or verdict.ambiguities:
            raise FactoryError("The supplemental instructions have unresolved PRD findings")
        revised_text = redact(verdict.proposed_markdown or "").strip()
        if verdict.material_changes and (not revised_text or revised_text == part.text):
            raise FactoryError("A material supplement requires a distinct proposed PRD revision")
        assessment = {"source": source_ref(part), **verdict.model_dump()}
        reports = self._get(project, "SUPPLEMENT_ASSESSMENT.json", [])
        reports.append(assessment)
        candidate = self._get(project, "_supplement-proposal.json", [])
        revision = part
        if revised_text and revised_text != part.text:
            revision = SourceSection(source="PROPOSED_PRD.md", locator=part.locator, text=revised_text)
        candidate.append(revision.model_dump())
        artifacts = {"SUPPLEMENT_ASSESSMENT.json": reports, "_supplement-proposal.json": candidate}
        if index + 1 < len(original["sections"]):
            project.section_index += 1
            self.store.checkpoint(project, "supplement_section_assessed", {"index": index}, artifacts)
            return
        artifacts["source"] = candidate
        if any(assessment["material_changes"] for assessment in reports):
            artifacts["PROPOSED_PRD.md"] = "\n\n".join(section["text"] for section in candidate)
        project.section_index = 0
        self._move(project, "prd", artifacts)


    async def _prd(self, project: Project, ws: Workspace) -> None:
        sections = self._get(project, "source", [])
        proposal = self._get(project, "_supplement-proposal.json", None)
        if proposal is not None and sections != proposal:
            raise FactoryError("The supplemental PRD proposal changed before validation")
        if not sections:
            generated = await self._invoke(
                project,
                ws,
                "prd",
                "Use write-a-prd to draft a complete specification from the confirmed intent. "
                "Reflect the confirmed decisions and keep their constraints in the proposed PRD.",
                {"intent": self._confirmed_intent(project)},
            )
            if not generated:
                return
            markdown = PRDValidation.model_validate(generated.payload).proposed_markdown
            if not markdown:
                raise FactoryError("The PRD agent did not provide a proposed document")
            if len(markdown.encode()) > 3250:
                chunks = [markdown[index : index + 2200] for index in range(0, len(markdown), 2200)]
            else:
                chunks = [markdown]
            sections = [
                SourceSection(source="PRD.md", locator=f"part {index}", text=chunk).model_dump()
                for index, chunk in enumerate(chunks, 1)
            ]
            self.store.checkpoint(
                project, "prd_generated", artifacts={"source": sections, "PRD.md": markdown}
            )
        revision = fingerprint(sections)
        pinned = self._get(project, "_prd-validation-source.json", None)
        if pinned is None:
            artifacts: dict[str, Any] = {"_prd-validation-source.json": revision}
            if project.section_index:
                project.section_index = 0
                artifacts["PRD_VALIDATION.json"] = []
            self.store.checkpoint(
                project, "prd_validation_revision_pinned", {"fingerprint": revision}, artifacts
            )
        elif pinned != revision:
            raise FactoryError("The PRD changed during validation")
        index = project.section_index
        part = SourceSection.model_validate(sections[index])
        references = self._get(project, "references", [])
        reference = [f"{item['source']} {item['locator']}" for item in references]
        if references:
            reference.append(references[min(index, len(references) - 1)]["text"][:1500])
        result = await self._invoke(
            project,
            ws,
            "prd",
            "Validate this section of the supplied PRD. Use ambiguities for consequential "
            "questions about intent. Verify that this revision faithfully reflects any confirmed "
            "decisions. Report omissions or conflicts before approval.",
            self._source_input(part)
            | {"reference": reference, "intent": self._confirmed_intent(project)},
        )
        if result is None:
            return
        verdict = PRDValidation.model_validate(result.payload)
        if verdict.ambiguities and self._intake_request(project) is None:
            clarification = {
                "section": index,
                "revision": fingerprint(sections),
                "ambiguities": verdict.ambiguities,
            }
            previous = self._get(project, "_intake-ambiguity-resolved.json", None)
            if previous is not None and previous["section"] == index:
                raise FactoryError("The PRD remains ambiguous after intent clarification")
            self._move(project, "intake_intent", {"_intake-ambiguity.json": clarification})
            return
        if not verdict.accepted or verdict.material_changes or verdict.ambiguities:
            self.store.checkpoint(
                project,
                "prd_validation_rejected",
                {"section": source_ref(part)},
                {f"prd-rejection-{index}.json": verdict.model_dump()},
            )
            raise FactoryError("The PRD has unresolved validation findings")
        reports = self._get(project, "PRD_VALIDATION.json", [])
        reports.append({"source": source_ref(part), **verdict.model_dump()})
        if index + 1 == len(sections):
            snapshot = self._intake_snapshot(project, sections, reports).model_dump()
            self._gate(
                project,
                "prd",
                snapshot,
                {"PRD_VALIDATION.json": reports, "_validated-intake.json": snapshot},
            )
        else:
            project.section_index += 1
            self.store.checkpoint(
                project,
                "prd_section",
                {"section": source_ref(part)},
                {"PRD_VALIDATION.json": reports},
            )


    async def _intake_intent(self, project: Project, ws: Workspace) -> None:
        clarification = self.store.artifact(project.id, "_intake-ambiguity.json")
        sections = self._sections(project)
        if clarification["revision"] != fingerprint([section.model_dump() for section in sections]):
            raise FactoryError("The PRD changed while its ambiguity was being resolved")
        part = sections[project.section_index]
        result = await self._invoke(
            project,
            ws,
            "intent",
            "Resolve the recorded consequential ambiguities with the operator.",
            {
                "source": {
                    **self._source_input(part)["source"],
                    "ambiguities": clarification["ambiguities"],
                },
            },
        )
        if result is not None:
            self._move(
                project,
                "prd",
                {
                    "INTENT.md": result.payload["markdown"],
                    "intent.json": result.payload,
                    "_intake-ambiguity-resolved.json": clarification,
                },
            )

    def _intake_snapshot(
        self, project: Project, sections: list[dict[str, Any]], reports: list[dict[str, Any]]
    ) -> ValidatedIntake:
        request = self._intake_request(project)
        intent = self._confirmed_intent(project)
        supplement = self._get(project, "_supplement-original.json", None)
        if supplement is None:
            original: IntakeSource | SupplementedIntakeSource = IntakeSource(
                kind="document" if request is None else "prompt",
                sections=[SourceSection.model_validate(item) for item in sections] if request is None else [],
                request=request,
            )
        else:
            original = SupplementedIntakeSource.model_validate({
                "kind": "supplemented_document", **supplement,
                "assessment": self.store.artifact(project.id, "SUPPLEMENT_ASSESSMENT.json"),
            })
        return ValidatedIntake(
            project_id=project.id,
            original_source=original,
            confirmed_intent=IntakeIntent(
                status="as_written" if intent is None else "confirmed",
                intent=None if intent is None else Intent.model_validate(intent),
            ),
            validation=[IntakeValidation.model_validate(report) for report in reports],
            approved_revision=IntakeRevision(
                sections=[SourceSection.model_validate(item) for item in sections],
                sha256=fingerprint(sections),
            ),
        )

    def _approve_intake(self, project: Project, approval: Approval) -> dict[str, Any]:
        stored = self._get(project, "_validated-intake.json", None)
        if stored is None:
            return {}
        current = self._intake_snapshot(
            project,
            self.store.artifact(project.id, "source"),
            self.store.artifact(project.id, "PRD_VALIDATION.json"),
        ).model_dump()
        if stored != current or fingerprint(current) != approval.fingerprint:
            raise FactoryError("The validated PRD changed before approval")
        record = IngestionRecord.model_validate({**current, "approval": approval.model_dump()})
        return {"INGESTION_RECORD.json": record.model_dump()}

    def _approved_intake_sections(self, project: Project) -> list[SourceSection]:
        value = self._get(project, "INGESTION_RECORD.json", None)
        if value is None:
            sections = self._sections(project)
            self._approval(project, "prd", [section.model_dump() for section in sections])
            return sections
        record = IngestionRecord.model_validate(value)
        snapshot = record.model_dump(exclude={"approval"})
        approval = Approval.model_validate(self.store.artifact(project.id, "approval-prd.json"))
        if record.project_id != project.id or record.approval != approval:
            raise FactoryError("The approved ingestion record does not match this project")
        self._approval(project, "prd", snapshot)
        return record.approved_revision.sections

    async def _ingest(self, project: Project, ws: Workspace) -> None:
        sections = self._approved_intake_sections(project)
        index = project.section_index
        part = sections[index]
        result = await self._invoke(
            project,
            ws,
            "ingestion",
            "Derive independent end-to-end issues from this approved PRD section. "
            "Keep every explicitly labeled REQ identifier. Quote nonfunctional constraints "
            "from the section and mark shared versus issue scope. Describe intended and "
            "blocked behavioral outcomes, boundaries, and human intervention.",
            self._source_input(part),
        )
        if result is None:
            return
        batch = Ingestion.model_validate(result.payload)
        self._record_issue_scope(project, part, batch)
        prefix = f"S{index + 1}-"
        for req in batch.requirements:
            req.id = prefix + req.id
        for issue in batch.issues:
            issue.id = prefix + issue.id
            issue.requirement_ids = [prefix + key for key in issue.requirement_ids]
            issue.dependencies = [prefix + key for key in issue.dependencies]
        batch = Ingestion.model_validate(batch.model_dump())
        requirements = self._get(project, "REQUIREMENTS.json", [])
        requirements.extend(item.model_dump() for item in batch.requirements)
        issues = self._get(project, "ISSUES.json", [])
        issues.extend(item.model_dump() for item in batch.issues)
        artifacts = {
            f"ingestion-{index}.json": batch.model_dump(),
            "REQUIREMENTS.json": requirements,
            "ISSUES.json": issues,
            "ISSUE_COVERAGE.json": {"source": source_ref(part), "uncovered": []},
        }
        if index + 1 == len(sections):
            intake = self._get(project, "INGESTION_RECORD.json", None)
            if intake is None:
                request = self._get(project, "request", None)
                intent = self._get(project, "intent.json", None)
                validation = self._get(project, "PRD_VALIDATION.json", [])
            else:
                request = intake["original_source"]["request"]
                intent = intake["confirmed_intent"]["intent"]
                validation = intake["validation"]
            requirement_issues: dict[str, list[str]] = {item["id"]: [] for item in requirements}
            for issue in issues:
                for requirement_id in issue["requirement_ids"]:
                    requirement_issues[requirement_id].append(issue["id"])
            artifacts["INTAKE_PROVENANCE.json"] = {
                "origin": "document" if request is None else "prompt",
                "request_fingerprint": None if request is None else fingerprint(request),
                "intent_fingerprint": None if intent is None else fingerprint(intent),
                "approved_prd_fingerprint": fingerprint(
                    [section.model_dump() for section in sections]
                ),
                "validation_fingerprint": fingerprint(validation),
                "requirement_issues": requirement_issues,
            }
            project.section_index = 0
            self._move(project, "architecture", artifacts)
        else:
            project.section_index += 1
            self.store.checkpoint(
                project, "ingested_section", {"section": source_ref(part)}, artifacts
            )


    def _record_issue_scope(
        self, project: Project, part: SourceSection, batch: Ingestion
    ) -> None:
        reference = source_ref(part)
        requirements = {item.id: item for item in batch.requirements}
        declared = declared_requirement_ids(part.text)
        uncovered = sorted(declared - requirements.keys())
        if uncovered:
            self.store.checkpoint(
                project,
                "issue_coverage_incomplete",
                {"source": reference, "uncovered": uncovered},
                {"ISSUE_COVERAGE.json": {"source": reference, "uncovered": uncovered}},
            )
            raise FactoryError("Approved requirements are uncovered: " + ", ".join(uncovered))
        intake = self._get(project, "INGESTION_RECORD.json", None)
        intent_ref = (
            "INGESTION_RECORD.json#confirmed_intent" if intake is not None else
            "intent.json" if self._get(project, "intent.json", None) is not None else
            "source"
        )
        normalized_source = " ".join(part.text.split()).casefold()
        for requirement in batch.requirements:
            if requirement.sources != [reference]:
                raise FactoryError("Ingestion returned an unverified source reference")
            if any(
                " ".join(item.statement.split()).casefold() not in normalized_source
                for item in requirement.constraints
            ):
                raise FactoryError("Ingestion returned a constraint outside the approved source")
        for issue in batch.issues:
            if issue.prd_references and issue.prd_references != [reference]:
                raise FactoryError("Issue refers to an unapproved PRD source")
            if issue.intent_reference and issue.intent_reference != intent_ref:
                raise FactoryError("Issue refers to an unapproved intent record")
            linked = [requirements[key] for key in issue.requirement_ids]
            accepted_constraints = self._distinct_constraints(
                item for requirement in linked for item in requirement.constraints
            )
            if any(constraint not in accepted_constraints for constraint in issue.constraints):
                raise FactoryError("Issue refers to a constraint outside its approved requirements")
            criteria = list(dict.fromkeys(item for requirement in linked for item in requirement.acceptance))
            issue.outcome = issue.outcome or issue.title
            issue.prd_references = [reference]
            issue.intent_reference = intent_ref
            issue.constraints = accepted_constraints
            issue.acceptance_criteria = list(dict.fromkeys([*criteria, *issue.acceptance_criteria]))
            issue.behavioral_tests = issue.behavioral_tests or criteria
            if not issue.evaluation_scenarios:
                issue.evaluation_scenarios = [
                    IssueScenario(outcome="intended", exercise=issue.outcome, expected=criterion)
                    for criterion in criteria
                ]
                issue.evaluation_scenarios.append(
                    IssueScenario(
                        outcome="blocked",
                        exercise=f"Run the behavioral checks for {issue.outcome} with an unmet acceptance criterion.",
                        expected="Validation fails and the issue remains open.",
                    )
                )
            issue.boundaries = issue.boundaries or ["Implement the behavior of the linked requirements."]
            issue.human_intervention = issue.human_intervention or [
                "Require explicit task plan approval before implementation.",
                "Escalate unresolved scope or exhausted repairs to the operator.",
            ]

    @staticmethod
    def _distinct_constraints(items: Iterable[Constraint]) -> list[Constraint]:
        return list({(item.kind, item.statement, item.scope): item for item in items}.values())

    def _link_issue_tasks(
        self, project: Project, batch: Ingestion, plan: Plan
    ) -> dict[str, dict[str, Any]]:
        all_requirements = [
            Requirement.model_validate(item)
            for item in self.store.artifact(project.id, "REQUIREMENTS.json")
        ]
        shared = self._distinct_constraints(
            item for requirement in all_requirements for item in requirement.constraints
            if item.scope == "shared"
        )
        tasks_by_issue = {
            issue.id: [
                task for task in plan.tasks
                if set(task.requirement_ids).intersection(issue.requirement_ids)
            ]
            for issue in batch.issues
        }
        links = {}
        for task in plan.tasks:
            issues = [issue for issue in batch.issues if task in tasks_by_issue[issue.id]]
            local = [
                item
                for requirement in batch.requirements
                if requirement.id in task.requirement_ids
                for item in requirement.constraints
                if item.scope == "issue"
            ]
            constraints = self._distinct_constraints([*shared, *local])
            needed = [
                prerequisite.task_id
                for issue in issues
                for dependency in issue.dependencies
                for prerequisite in tasks_by_issue[dependency]
                if prerequisite.task_id != task.task_id
            ]
            task.dependencies = list(dict.fromkeys([*task.dependencies, *needed]))
            for constraint in constraints:
                criterion = f"Retain the {constraint.kind} constraint. {constraint.statement}"
                if criterion not in task.acceptance_criteria:
                    task.acceptance_criteria.append(criterion)
            links[task.task_id] = {
                "issue_ids": [issue.id for issue in issues],
                "requirement_ids": task.requirement_ids,
                "constraints": [item.model_dump() for item in constraints],
            }
        try:
            plan.ordered()
        except ValueError as exc:
            raise FactoryError("The execution task order conflicts with issue dependencies") from exc
        return links

    async def _architecture(self, project: Project, ws: Workspace) -> None:
        requirements = self.store.artifact(project.id, "REQUIREMENTS.json")
        intake = self._get(project, "INTAKE_PROVENANCE.json", {})
        result = await self._invoke(
            project,
            ws,
            "architect",
            "Design a bootstrap-compatible candidate. Cite the supplied bootstrap findings.",
            {
                "requirements": {
                    "items": requirements,
                    "bootstrap_findings": self._get(project, "references", []),
                    "accepted_requirement_issues": intake.get("requirement_issues", {}),
                },
                "workspace": sorted(project.inventory),
            },
        )
        if result:
            artifacts = {
                "architecture.json": result.payload,
                "ARCHITECTURE.md": result.payload["markdown"],
                "ARCHITECTURE_REVIEW.md": result.payload["review"],
                "architecture-decisions.json": result.payload["decisions"],
            }
            if project.supervised:
                value = self._architecture_approval_value(project, result.payload)
                exact = fingerprint(value)
                project.question = f"Review architecture. Use 'approve {exact}' or 'reject {exact}'."
                self._gate(project, "architecture", value, artifacts)
            else:
                self._move(project, "planning", artifacts)

    def _architecture_approval_value(self, project: Project, architecture: dict[str, Any]) -> dict[str, Any]:
        return {
            "project": project.id,
            "revision": self._revision(project),
            "requirements": self.store.artifact(project.id, "REQUIREMENTS.json"),
            "prd_approval": self.store.artifact(project.id, "approval-prd.json"),
            "architecture": architecture,
        }

    def _architecture_cycles(self, project: Project, ws: Workspace, changed: set[str]) -> list[str]:
        python_paths = {path for path in project.inventory if path.endswith(".py")
                        and matches(path, ws.config.write_paths) and not matches(path, ws.config.test_paths)}
        modules = {path.removesuffix(".py").replace("/", "."): path for path in python_paths}
        short_names: dict[str, list[str]] = {}
        for name in modules:
            short_names.setdefault(name.rsplit(".", 1)[-1], []).append(name)
        graph = {}
        for name, path in sorted(modules.items()):
            try:
                tree = ast.parse(ws.read(path))
            except SyntaxError:
                continue
            dependencies = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    dependencies.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    dependencies.add(node.module)
                    dependencies.update(f"{node.module}.{alias.name}" for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level:
                    package = name.split(".")[:-node.level]
                    base = ".".join([*package, *([node.module] if node.module else [])])
                    dependencies.add(base)
                    dependencies.update(f"{base}.{alias.name}" for alias in node.names)
            edges = set()
            for dependency in dependencies:
                exact = [item for item in modules if item == dependency or item.endswith("." + dependency)]
                if len(exact) == 1:
                    edges.add(exact[0])
                elif "." not in dependency and len(short_names.get(dependency, [])) == 1:
                    edges.add(short_names[dependency][0])
            graph[name] = edges - {name}
        cycles = set()
        for name, path in modules.items():
            if path not in changed:
                continue
            pending = list(graph.get(name, ()))
            visited = set()
            while pending:
                target = pending.pop()
                if target == name:
                    cycles.add(path)
                    break
                if target not in visited:
                    visited.add(target)
                    pending.extend(graph.get(target, ()))
        return sorted(cycles)

    def _architecture_trigger_evidence(
        self, project: Project, ws: Workspace, task: AgentTask, milestone: bool,
    ) -> dict[str, list[str]]:
        changed = {path for path, value in project.inventory.items() if value != project.baseline.get(path)
                   and matches(path, ws.config.write_paths) and not matches(path, ws.config.test_paths)}
        evidence = {}
        if milestone:
            key = f"{task.task_id}-checkpoint.json"
            if not project.head or self._get(project, key, {}).get("commit") != project.head:
                raise FactoryError("Architecture milestone requires the verified checkpoint")
            evidence["milestone"] = [key, f"checkpoint:{project.head}"]
        if len(changed) >= 3 and len({str(Path(path).parent) for path in changed}) >= 2:
            evidence["major_change"] = sorted(changed)
        if changed and (cycles := self._architecture_cycles(project, ws, changed)):
            evidence["drift"] = [f"import-cycle:{path}" for path in cycles]
        failed: dict[tuple[str, ...], list[str]] = {}
        for entry in self.store.records(project.id, kinds=("validation",)):
            if entry.data.get("task") == task.task_id and entry.data.get("phase") == "validation":
                result = entry.data.get("result", {})
                if result.get("exit_code") == 1 and not result.get("timed_out") and result.get("command"):
                    failed.setdefault(tuple(result["command"]), []).append(f"audit:{entry.sequence}:validation")
        repeated = sorted({link for group in failed.values() if len(group) >= 2 for link in group})
        if repeated:
            evidence["repeated_failure"] = repeated
        return evidence

    async def architecture_maintenance(
        self, project_id: str, task: AgentTask, *, actor: str, reason: str,
    ) -> dict[str, Any]:
        if not actor.strip() or not reason.strip():
            raise FactoryError("Architecture maintenance requires an operator identity and reason")
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            ws = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{ws.root}"):
                self._assert_snapshot(project, ws)
                authorization = {"actor": actor.strip(), "reason": reason.strip(), "task": task.task_id,
                                 "revision": self._revision(project)}
                key = f"_{task.task_id}-architecture-maintenance-{fingerprint(authorization)}.json"
                self.store.checkpoint(project, "architecture_maintenance_authorized", authorization, {key: authorization})
                return await self._assess_architecture(project, ws, task, {"maintenance": [key]})

    async def assess_architecture(
        self, project: Project, ws: Workspace, task: AgentTask, *, milestone: bool = False,
    ) -> dict[str, Any] | None:
        evidence = self._architecture_trigger_evidence(project, ws, task, milestone)
        if not evidence:
            return None
        return await self._assess_architecture(project, ws, task, evidence)

    async def _assess_architecture(
        self, project: Project, ws: Workspace, task: AgentTask, evidence: dict[str, list[str]],
    ) -> dict[str, Any]:
        self._assert_snapshot(project, ws)
        revision = self._revision(project)
        key = f"{task.task_id}-architecture-triggers-{fingerprint([revision, evidence])}.json"
        receipt = self._get(project, key, {"task_id": task.task_id, "revision": revision,
                                         "triggers": sorted(evidence), "evidence": evidence, "outcomes": {}})
        skill = "improve-codebase-architecture"
        pin = self.settings.skills.skills.get(skill)
        dimensions = ("module depth, interfaces, coupling, cohesion, dependency direction, duplication, cycles, "
                      "testability, abstraction quality, and drift")
        for role in ("architect", "reviewer"):
            if role in receipt["outcomes"]:
                continue
            permissions = self.settings.agents.agents[role].tools
            if (pin is None or skill not in Skills(self.settings).assigned(role)
                    or {"apply_patch", "create_file", "execute_command", "store_artifact", "run_tests", "launch_application"}.intersection(permissions)):
                raise FactoryError("Architecture assessment requires a pinned, read-only role")
            before = self.store.latest_sequence(project.id)
            instructions = (
                f"Perform a read-only structural assessment. Consider {dimensions}. Cite concrete evidence. "
                f"Record recommendations for operator review. Trigger evidence: {encode(evidence)}"
            )
            if "optimization" in evidence:
                instructions += " Prefix each actionable optimization decision with its OPT-number and a colon."
                if role == "reviewer":
                    decisions = receipt["outcomes"]["architect"]["assessment"].get("decisions", [])
                    instructions += f" Review these exact proposed decisions against the measurements: {encode(decisions)}"
            result = await self._invoke(project, ws, role, instructions,
                {"requirements": {"task": task.task_id, "revision": revision, "triggers": evidence},
                 "workspace": sorted(project.inventory), "changes": evidence}, task, detached=True)
            if result is None or result.question or result.changes:
                raise FactoryError("Architecture assessment must return observations without edits or questions")
            self._assert_snapshot(project, ws)
            invocation = next((item for item in self.store.records(project.id, after=before, kinds=("skill",))
                               if item.data.get("agent") == role
                               and item.data.get("skill") == skill and item.data.get("revision") == pin.revision), None)
            if invocation is None:
                raise FactoryError("Architecture assessment lacks its pinned skill invocation")
            receipt["outcomes"][role] = {"assessment": result.payload, "skill": skill, "pin": pin.revision,
                                          "invocation": f"audit:{invocation.sequence}:skill"}
            self.store.checkpoint(project, "architecture_trigger_assessed",
                                  {"task": task.task_id, "role": role, "revision": revision}, {key: receipt})
        return receipt

    async def _checkpoint_architecture(self, project: Project, ws: Workspace) -> None:
        tasks = self._task_plan(project)
        if not project.candidate or not 0 < project.task_index <= len(tasks):
            raise FactoryError("Architecture assessment requires a completed candidate task")
        task = tasks[project.task_index - 1]
        checkpoint_key = f"{task.task_id}-checkpoint.json"
        commit = self.store.artifact(project.id, checkpoint_key)["commit"]
        if not commit or commit != project.head:
            raise FactoryError("Architecture assessment requires the current Git checkpoint")
        optimization = checkpoint_profile(self.store, project, task.task_id)
        if project.task_index == len(tasks) and "EXECUTION_TRACE.json" in self.store.artifact_names(project.id):
            await self.assess_architecture(project, ws, task, milestone=True)
        assessment_key = f"{task.task_id}-architecture-assessment.json"
        previous = self._get(project, assessment_key, None)
        artifacts: dict[str, Any] = {}
        if previous is not None:
            if previous["commit"] != commit or previous["task_id"] != task.task_id:
                raise FactoryError("Architecture assessment belongs to a different checkpoint")
        else:
            git = Git(ws.root)
            changed = git.call(
                "diff-tree", "--root", "--no-commit-id", "--name-only", "-r", "-z", commit
            ).decode()
            links = [checkpoint_key, f"{task.task_id}-validation.json", "architecture.json"]
            performance = {}
            if optimization is not None:
                profile_key, profile = optimization
                links.append(profile_key)
                performance = {"self_optimization": {
                    "target_speedup": profile["target_speedup"],
                    "observed_timings": profile["runtime_profile"],
                    "recommendations": profile["recommendations"],
                }}
            result = await self._invoke(
                project,
                ws,
                "architect",
                "Assess structural changes at the completed Git checkpoint. Cite the commit, "
                "paths or supplied artifact links in the review. Put actionable recommendations "
                "for operator planning in decisions. Leave decisions empty and explain the "
                "no-change finding when the evidence warrants no change.",
                {
                    "requirements": {
                        "task_id": task.task_id,
                        "objective": task.objective,
                        "requirement_ids": task.requirement_ids,
                        "commit": commit,
                        "artifacts": links,
                        **performance,
                    },
                    "workspace": {
                        "changed_paths": changed.rstrip("\0").split("\0") if changed else [],
                        "paths": sorted(project.inventory),
                    },
                },
            )
            if result is None:
                return
            self._assert_snapshot(project, ws)
            proposals = result.payload["decisions"]
            artifacts[assessment_key] = {
                "task_id": task.task_id,
                "commit": commit,
                "outcome": "proposed" if proposals else "no_change",
                "evidence": links,
                "assessment": result.payload,
            }
            if proposals:
                artifacts[f"{task.task_id}-architecture-planning-proposal.json"] = {
                    "assessment": assessment_key,
                    "commit": commit,
                    "proposals": proposals,
                    "status": "pending_operator_review",
                }
        if project.task_index == len(tasks):
            project.status = "complete"
            artifacts["RUN_READINESS.json"] = self._run_readiness(project)
        self._move(
            project, "testing" if project.status == "ready" else "checkpoint", artifacts
        )

    def _run_readiness(self, project: Project) -> dict[str, Any]:
        roles: dict[str, list[dict[str, Any]]] = {}
        calls: dict[str, dict[str, Any]] = {}
        pending = None
        records = self.store.records(project.id)
        for record in records:
            data = record.data
            if record.kind == "agent":
                pending = None
            elif record.kind == "agent_contribution":
                pending = record
            elif record.kind in {"model", "model_failure"}:
                role = data["agent"]
                accounting = calls.setdefault(
                    role,
                    {
                        "purpose": self.settings.agents.agents[role].responsibility,
                        "attempts": 0,
                        "successful": 0,
                        "models": {},
                    },
                )
                accounting["attempts"] += 1
                accounting["successful"] += int(record.kind == "model")
                model = data["model"]
                accounting["models"][model] = accounting["models"].get(model, 0) + 1
            elif pending is not None and data.get("recorded_artifacts"):
                links = self._contribution_artifacts(pending.data, data["recorded_artifacts"])
                if links:
                    contribution = dict(pending.data)
                    role = contribution.pop("role")
                    roles.setdefault(role, []).append(
                        {
                            "audit_sequence": pending.sequence,
                            "outcome_sequence": record.sequence,
                            "artifacts": links,
                            **contribution,
                        }
                    )
                    pending = None
        artifacts = set(self.store.artifact_names(project.id))
        tasks = self._task_plan(project)
        return {
            "project_id": project.id,
            "head": project.head,
            "roles": roles,
            "unobserved_roles": sorted(self.settings.agents.agents.keys() - roles.keys()),
            "deterministic_validation": [
                f"{task.task_id}-validation.json"
                for task in tasks if f"{task.task_id}-validation.json" in artifacts
            ],
            "independent_evaluations": [
                f"{task.task_id}-{role}.json"
                for task in tasks for role in EVALUATORS
                if f"{task.task_id}-{role}.json" in artifacts
            ],
            "inference": {
                "by_role": calls,
                "usage": summarize_inference(records),
                "subscription_calls": self.store.subscription_calls(project.id),
                "commercial_accounted_microusd": self.store.spent(project.id),
            },
        }

    def _contribution_artifacts(self, contribution: dict[str, Any], names: list[str]) -> list[str]:
        role = contribution["role"]
        task = contribution["task"]
        standard = {
            "intent": ("intent.json",),
            "prd": ("PRD.md", "PRD_VALIDATION.json"),
            "ingestion": ("REQUIREMENTS.json", "ISSUES.json"),
            "architect": ("architecture.json",),
            "planner": ("TASKS.json",),
        }
        if role in standard:
            return [
                name for name in names
                if name in standard[role]
                or (role == "architect" and name.endswith("-architecture-assessment.json"))
            ]
        if role in {"integrator", "documentation", "overseer"}:
            return [
                name for name in names
                if name.endswith(f"-{role}-{contribution['revision']}.json")
            ]
        if role == "reviewer":
            return [name for name in names if name == f"{task}-review.json"]
        paths = {"tester": "testing", "coder": "coding", "debugger": "debugging"}
        expected = f"{task}-{paths[role]}-paths.json" if role in paths else f"{task}-{role}.json"
        return [name for name in names if name == expected]

    def propose_refactor_issue(
        self, project_id: str, assessment_key: str, index: int, *, requirement_ids: list[str],
        allowed_paths: list[str], dependencies: list[str], acceptance_criteria: list[str],
    ) -> dict[str, Any]:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            if not project.candidate:
                raise FactoryError("Refactor issues require a registered candidate")
            ws = Workspace(Path(project.workspace), self.settings.security)
            self._assert_snapshot(project, ws)
            assessment = self.store.artifact(project.id, assessment_key)
            if not assessment_key.endswith("-architecture-assessment.json") or assessment.get("commit") != project.head:
                raise FactoryError("The finding must come from the current architecture checkpoint")
            decisions = assessment.get("assessment", {}).get("decisions", [])
            if not 0 <= index < len(decisions) or not allowed_paths or not acceptance_criteria:
                raise FactoryError("A recorded architecture finding, exact scope and acceptance criteria are required")
            profile = self._profile_for(project)
            protected = []
            for path in allowed_paths:
                if path.endswith("/"):
                    raise FactoryError("Refactoring issues require exact paths")
                ws.path(path)
                if protected_profile_path(path) or (profile and matches(path, profile[1].protected_paths)):
                    protected.append(path)
                else:
                    ws.validate_scope(path)
            issue_id = "RF-" + fingerprint([assessment_key, index, project.head])[:12]
            issue = Issue(id=issue_id, title=decisions[index], requirement_ids=requirement_ids,
                          dependencies=dependencies, acceptance_criteria=acceptance_criteria)
            requirements = self._get(project, "REQUIREMENTS.json", None)
            if requirements is not None and not set(issue.requirement_ids).issubset({item["id"] for item in requirements}):
                raise FactoryError("Refactor requirements must come from the approved baseline")
            record = {"issue": issue.model_dump(), "assessment": assessment_key, "finding_index": index,
                      "finding": decisions[index], "assessment_hash": fingerprint(assessment),
                      "revision": self._revision(project), "head": project.head,
                      "allowed_paths": allowed_paths, "dependencies": dependencies,
                      "acceptance_criteria": acceptance_criteria, "protected_paths": protected,
                      "evidence": list(dict.fromkeys([assessment_key, *assessment.get("evidence", [])]))}
            key = f"{issue_id}-refactor-issue.json"
            prior = self._get(project, key, None)
            receipt = {**record, "artifact": key, "fingerprint": fingerprint(record), "status": "pending_operator_review"}
            if prior and prior != receipt:
                raise FactoryError("An existing architecture finding cannot be re-scoped in place")
            if prior is None:
                self.store.checkpoint(project, "refactor_issue_proposed", {"issue": issue_id}, {key: receipt})
            return receipt

    def _refactor_issue(self, project: Project, key: str) -> dict[str, Any]:
        value = self.store.artifact(project.id, key)
        payload = {name: item for name, item in value.items() if name not in {"artifact", "fingerprint", "status"}}
        if (value.get("artifact") != key or not key.endswith("-refactor-issue.json")
                or value.get("revision") != self._revision(project) or value.get("fingerprint") != fingerprint(payload)
                or value.get("assessment_hash") != fingerprint(self.store.artifact(project.id, value["assessment"]))):
            raise FactoryError("Refactor issue or finding is stale")
        return value

    def approve_refactor_issue(self, project_id: str, key: str, approval: Approval) -> None:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            issue = self._refactor_issue(project, key)
            if issue["protected_paths"]:
                raise FactoryError("Protected refactoring paths require separate operator review")
            if (approval.gate != "plan" or not approval.approved or not approval.actor.strip()
                    or approval.fingerprint != issue["fingerprint"]):
                raise FactoryError("Refactor approval fingerprint does not match the issue")
            self.store.checkpoint(project, "refactor_issue_approved", {"issue": key, "actor": approval.actor},
                                  {f"{key}-approval": approval.model_dump()})

    async def plan_refactor_issue(self, project_id: str, key: str) -> dict[str, Any]:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            issue = self._refactor_issue(project, key)
            approved = self._get(project, f"{key}-approval", None)
            if not approved or not approved["approved"] or approved["fingerprint"] != issue["fingerprint"]:
                raise FactoryError("Refactor issue approval is required before dispatch")
            ws = Workspace(Path(project.workspace), self.settings.security)
            self._assert_snapshot(project, ws)
            existing = self._task_plan(project)
            completed = {task.task_id for task in existing[:project.task_index]}
            if not set(issue["dependencies"]).issubset(completed):
                raise FactoryError("Refactor issue dependencies must be completed checkpoints")
            result = await self._invoke(project, ws, "planner",
                "Sequence the approved refactor issue into bounded tasks. Preserve all approved criteria and use "
                "only exact approved paths. Use internal task IDs for ordering; the workflow attaches the issue dependencies. "
                f"Approved refactor issue: {encode(issue)}",
                {"workspace": sorted(project.inventory), "requirements": issue["issue"],
                 "commands": {name: spec.argv for name, spec in ws.config.commands.items()}}, detached=True)
            if result is None or result.question or result.changes:
                raise FactoryError("Refactor planning must return a proposal without edits or questions")
            self._assert_snapshot(project, ws)
            tasks = Plan.model_validate(result.payload).ordered()
            occupied = {task.task_id for task in existing}
            required = set(issue["issue"]["requirement_ids"])
            path_scope = set(issue["allowed_paths"])
            if (any(task.task_id in occupied or not set(task.allowed_paths).issubset(path_scope) for task in tasks)
                    or set().union(*(set(task.requirement_ids) for task in tasks)) != required
                    or not set(issue["acceptance_criteria"]).issubset(set().union(*(set(task.acceptance_criteria) for task in tasks)))):
                raise FactoryError("Planner proposed work outside the approved refactor issue")
            for task in tasks:
                validate_task(task, ws)
                if not task.dependencies:
                    task.dependencies = list(dict.fromkeys([*issue["dependencies"], *([existing[-1].task_id] if existing else [])]))
            bundle = {"issue": key, "issue_fingerprint": issue["fingerprint"], "revision": self._revision(project),
                      "tasks": [task.model_dump() for task in tasks]}
            proposal = f"{key}-plan-{fingerprint(bundle)[:16]}"
            value = {**bundle, "artifact": proposal, "fingerprint": fingerprint(bundle)}
            self.store.checkpoint(project, "refactor_plan_proposed", {"issue": key}, {proposal: value})
            return value

    def approve_refactor_plan(self, project_id: str, key: str, approval: Approval) -> None:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            if (project.gate or project.stage not in {"testing", "checkpoint"}
                    or project.status not in {"ready", "complete"} or project.inventory != project.baseline):
                raise FactoryError("Refactor plans can only be adopted between tasks")
            ws = Workspace(Path(project.workspace), self.settings.security)
            self._assert_snapshot(project, ws)
            value = self.store.artifact(project.id, key)
            if (value.get("artifact") != key or approval.gate != "plan" or not approval.approved
                    or not approval.actor.strip() or value.get("revision") != self._revision(project)
                    or approval.fingerprint != value.get("fingerprint")
                    or fingerprint({k: v for k, v in value.items() if k not in {"artifact", "fingerprint"}}) != approval.fingerprint):
                raise FactoryError("Refactor plan approval fingerprint is stale")
            issue = self._refactor_issue(project, value["issue"])
            if issue["fingerprint"] != value["issue_fingerprint"] or issue["protected_paths"]:
                raise FactoryError("The refactor plan no longer matches its approved issue")
            existing = self._task_plan(project)
            plan = Plan.model_validate({"tasks": [*existing, *value["tasks"]]})
            if [task.task_id for task in plan.ordered()[:len(existing)]] != [task.task_id for task in existing]:
                raise FactoryError("A refactor plan cannot reorder the approved work")
            trace = self._get(project, "ISSUE_TASK_TRACE.json", {"requirements": {}, "tasks": {}})
            for task in value["tasks"]:
                trace["tasks"][task["task_id"]] = {"refactor_issue": issue["artifact"], "refactor_plan": key,
                                                    "source_evidence": issue["evidence"], "requirement_ids": task["requirement_ids"],
                                                    "issue_ids": [issue["issue"]["id"]],
                                                    "approved_scope": task["allowed_paths"]}
            plan = Plan(tasks=plan.ordered())
            record = Approval(gate="plan", approved=True, actor=approval.actor,
                              fingerprint=fingerprint(self._plan_fingerprint(project, plan, trace)))
            project.stage, project.status = "testing", "ready"
            tasks = [task.model_dump() for task in plan.tasks]
            issues = self._get(project, "ISSUES.json", [])
            if not any(item["id"] == issue["issue"]["id"] for item in issues):
                issues.append(issue["issue"])
            artifacts = {f"{key}-approval": approval.model_dump(), "approval-plan.json": record.model_dump(),
                         "TASKS.json": tasks, "ISSUE_TASK_TRACE.json": trace, "ISSUES.json": issues}
            if "EXECUTION_TRACE.json" in self.store.artifact_names(project.id):
                artifacts["EXECUTION_TRACE.json"] = {"plan_trace": trace, "evaluator_roles": EVALUATORS,
                                                     "task_order": [task["task_id"] for task in tasks]}
            self.store.checkpoint(project, "refactor_plan_adopted", {"plan": key, "actor": approval.actor}, {
                **artifacts,
            })

    def _add_architecture_proposals(
        self, project: Project, evidence: dict[str, Any]
    ) -> None:
        if not project.candidate:
            return
        proposals = [
            self.store.artifact(project.id, key)
            for key in self.store.artifact_names(project.id)
            if key.endswith("-architecture-planning-proposal.json")
        ]
        if proposals:
            evidence["architecture"] = {
                "approved_decisions": self.store.artifact(project.id, "architecture.json")["decisions"],
                "proposals_for_operator_review": proposals,
            }

    async def _planning(self, project: Project, ws: Workspace) -> None:
        index = project.section_index
        batch = Ingestion.model_validate(self.store.artifact(project.id, f"ingestion-{index}.json"))
        commands = {
            name: spec.argv
            for name, spec in ws.config.commands.items()
            if "run_tests" in spec.tools
        }
        expected_ids = {item.id for item in batch.requirements}
        architecture = self.store.artifact(project.id, "architecture.json")
        if project.supervised:
            self._approval(project, "architecture", self._architecture_approval_value(project, architecture))
        planning_context = {"architecture": architecture["decisions"]}
        self._add_architecture_proposals(project, planning_context)
        result = await self._invoke(
            project,
            ws,
            "planner",
            "Plan the approved vertical slices in this batch. Cover these exact requirement IDs: "
            + ", ".join(sorted(expected_ids)),
            {
                "requirements": {
                    "statements": {item.id: item.statement for item in batch.requirements},
                    "issues": [
                        {
                            "id": item.id,
                            "covers": item.requirement_ids,
                            "depends_on": item.dependencies,
                            "outcome": item.outcome,
                            "constraints": [constraint.model_dump() for constraint in item.constraints],
                        }
                        for item in batch.issues
                    ],
                },
                "commands": commands,
                **planning_context,
                "workspace": sorted(project.inventory),
            },
        )
        if not result:
            return
        plan = Plan.model_validate(result.payload)
        prefix = f"B{index + 1}-"
        covered = {key for task in plan.tasks for key in task.requirement_ids}
        if covered != expected_ids:
            raise FactoryError("Planned tasks do not cover exactly the approved requirements")
        links = self._link_issue_tasks(project, batch, plan)
        prior = self._get(project, "TASKS.json", [])
        intake = self._get(project, "INGESTION_RECORD.json", None)
        trace = self._get(
            project,
            "ISSUE_TASK_TRACE.json",
            {
                "intake_approval": None if intake is None else intake["approval"]["fingerprint"],
                "intent_reference": None if intake is None else "INGESTION_RECORD.json#confirmed_intent",
                "requirements": {},
                "tasks": {},
            },
        )
        for requirement in batch.requirements:
            trace["requirements"][requirement.id] = {
                "source": requirement.sources[0],
                "module": f"S{index + 1}",
                "issues": [
                    item.id for item in batch.issues if requirement.id in item.requirement_ids
                ],
            }
        for task in plan.ordered():
            validate_task(task, ws)
            trace["tasks"][prefix + task.task_id] = links[task.task_id]
            task.task_id = prefix + task.task_id
            task.dependencies = [prefix + key for key in task.dependencies]
            if prior and not task.dependencies and not any(
                item["task_id"].startswith(prefix) for item in prior
            ):
                task.dependencies = [prior[-1]["task_id"]]
            prior.append(task.model_dump())
        combined = Plan.model_validate({"tasks": prior})
        artifacts = {"TASKS.json": prior, "ISSUE_TASK_TRACE.json": trace}
        sections = (
            self._approved_intake_sections(project)
            if intake is not None or self._get(project, "_validated-intake.json", None) is not None
            else self._sections(project)
        )
        if index + 1 == len(sections):
            artifacts["EXECUTION_TRACE.json"] = {
                "plan_trace": trace,
                "task_order": [task.task_id for task in combined.ordered()],
                "evaluator_roles": EVALUATORS,
            }
            self._gate(project, "plan", self._plan_fingerprint(project, combined, trace), artifacts)
        else:
            project.section_index += 1
            self.store.checkpoint(project, "planned_section", {"index": index}, artifacts)

    def _plan_fingerprint(
        self, project: Project, plan: Plan, trace: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        intake = self._get(project, "INGESTION_RECORD.json", None)
        source = (
            self.store.artifact(project.id, "source")
            if intake is None
            else intake["approved_revision"]["sections"]
        )
        value = {
            "tasks": plan.model_dump(),
            "source": source,
            "architecture": self.store.artifact(project.id, "architecture.json"),
            "security": self.settings.security.model_dump(),
            "agents": self.settings.agents.model_dump(),
        }
        if project.supervised:
            value["architecture_approval"] = self.store.artifact(project.id, "approval-architecture.json")
        profile = self._profile_for(project)
        if profile is not None:
            policy = profile[1].model_dump()
            if not profile[1].protected_paths:
                policy.pop("protected_paths")
            value["validation_profile"] = {"kind": profile[0], "profile": policy}
        if trace is None:
            trace = self._get(project, "ISSUE_TASK_TRACE.json", None)
        if trace is not None:
            value["issue_task_trace"] = trace
        return value

    def _task_plan(self, project: Project) -> list[AgentTask]:
        plan = Plan.model_validate({"tasks": self.store.artifact(project.id, "TASKS.json")})
        self._approval(project, "plan", self._plan_fingerprint(project, plan))
        return plan.ordered()

    def _evidence(self, project: Project, task: AgentTask, ws: Workspace) -> dict[str, Any]:
        key = task.task_id
        validation = self._get(project, f"{key}-validation.json", [])
        supplemental = self._get(project, f"{key}-operator-verification.json", None)
        if supplemental and supplemental.get("candidate_inventory") == project.inventory:
            validation = {
                "mandatory_runs": validation,
                "operator_verification": supplemental,
                "artifact": f"{key}-operator-verification.json",
            }
        changes = [
            name for name, value in project.inventory.items() if project.baseline.get(name) != value
        ]
        changed_files = []
        for name in changes:
            data = ws.read(name)
            changed_files.append(
                {
                    "path": name,
                    "sha256": project.inventory[name],
                    "content": redact(data[:4096].decode(errors="replace")),
                    "truncated": len(data) > 4096,
                }
            )
        return {
            "workspace": sorted(project.inventory),
            "commands": {k: item.argv for k, item in ws.config.commands.items()},
            "changes": changed_files,
            "red": self._get(project, f"{key}-red.json", []),
            "validation": validation,
            "repair": (
                {
                    "validation": self._get(project, f"{key}-validation.json", []),
                    "review": self._get(project, f"{key}-review.json", {}),
                    "integration": self._get(
                        project, f"{key}-integrator-{self._revision(project)}.json", {}
                    ),
                    "oversight": self._get(
                        project, f"{key}-overseer-{self._revision(project)}.json", {}
                    ),
                }
                if project.candidate and project.stage == "debugging"
                else self._get(project, f"{key}-validation.json", [])
            ),
            "review": self._get(project, f"{key}-review.json", {}),
            "evaluations": {
                role: self._get(project, f"{key}-{role}.json", {})
                for role in EVALUATORS[: project.eval_index]
            },
            "approvals": {"prd": True, "plan": True, "checkpoint": False},
            "routing_context": {
                "missing_context": project.stage in {"review", "evaluation"} and not validation,
                "prior_failures": project.repairs,
            },
        }

    async def _task_step(self, project: Project, ws: Workspace) -> None:
        tasks = self._task_plan(project)
        task = tasks[project.task_index]
        validate_task(task, ws)
        self._claim_task(project, task)
        stage = project.stage
        if project.candidate and isinstance(self.store, Store) and stage in {"debugging", "review"}:
            await self.assess_architecture(project, ws, task)
        if stage in TEST_STAGES:
            await self._mutate(project, task, ws)
        elif stage in {"red", "validation"}:
            decision = await self.router.decide_route(project, task.agent_id, {}, deterministic=True)
            self.store.log(project.id, "routing_decision", agent=task.agent_id, **decision.model_dump())
            self._validate(project, task, ws)
        elif stage == "review":
            await self._review_task(project, task, ws)
        elif stage == "evaluation":
            await self._evaluate(project, task, ws)
        elif stage == "checkpoint":
            self._commit(project, task, tasks, ws)
        else:
            raise FactoryError("Unknown workflow stage")

    async def _candidate_support(
        self, project: Project, task: AgentTask, ws: Workspace, role: str
    ) -> bool:
        revision = self._revision(project)
        key = f"{task.task_id}-{role}-{revision}.json"
        prior = self._get(project, key, None)
        if prior is None:
            evidence = self._evidence(project, task, ws)
            evidence["task"] = task.model_dump()
            evidence["architecture"] = self._get(project, "architecture.json", {})
            result = await self._invoke(
                project,
                ws,
                role,
                f"Assess {task.task_id} at revision {revision} from the recorded evidence. "
                "Return a result without changing the workspace.",
                evidence,
            )
            if result is None:
                return False
            self._assert_snapshot(project, ws)
            prior = result.payload
            self.store.checkpoint(
                project, "candidate_support", {"role": role, "task": task.task_id}, {key: prior}
            )
        if role == "integrator" and blocked(Review.model_validate(prior)):
            self._repair_validation(project, task)
            return False
        return True

    def _claim_task(self, project: Project, task: AgentTask) -> None:
        prerequisites = {}
        for dependency in task.dependencies:
            checkpoint = self._get(project, f"{dependency}-checkpoint.json", None)
            if not isinstance(checkpoint, dict) or not checkpoint.get("commit"):
                raise FactoryError(f"Task prerequisite has no approved checkpoint: {dependency}")
            prerequisites[dependency] = checkpoint["commit"]
        claim = {
            "task": task.task_id,
            "requirement_ids": task.requirement_ids,
            "plan_fingerprint": self.store.artifact(project.id, "approval-plan.json")["fingerprint"],
            "baseline_head": project.head,
            "prerequisites": prerequisites,
        }
        key = f"{task.task_id}-claim.json"
        held = self._get(project, key, None)
        if held is None:
            self.store.checkpoint(project, "task_claimed", {"task": task.task_id}, {key: claim})
        elif held != claim:
            raise FactoryError("The held task claim does not match the approved task and Git baseline")

    async def prefetch_ready_tests(self, project_id: str) -> list[str]:
        """Prepare scoped tests for independent approved tasks without applying edits."""
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            self.store.apply_control(project)
            if project.status != "ready" or project.stage != "testing":
                return []
            ws = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{ws.root}"):
                self.store.reconcile_dispatch(project.id)
                return await self._prefetch_ready_tests(project, ws)

    @staticmethod
    def _scopes_overlap(first: AgentTask, second: AgentTask) -> bool:
        left = [scope.casefold().rstrip("/") for scope in first.allowed_paths]
        right = [scope.casefold().rstrip("/") for scope in second.allowed_paths]
        return any(a == b or a.startswith(b + "/") or b.startswith(a + "/") for a in left for b in right)

    def _proposal_transition(
        self, project: Project, task: AgentTask, current: TaskState, target: TaskState,
        *, exit_ready: bool, entry_ready: bool,
    ) -> None:
        state = task_transition(current, target, exit_ready=exit_ready, entry_ready=entry_ready)
        self.store.log(project.id, "task_transition", task=task.task_id, source=current.value,
                       target=state.value, activity="test_proposal")

    async def _prefetch_ready_tests(self, project: Project, ws: Workspace) -> list[str]:
        self._assert_snapshot(project, ws)
        tasks = self._task_plan(project)
        if project.repairs or project.test_replay or project.task_index >= len(tasks):
            return []
        role = TEST_STAGES[project.stage]
        model = self.settings.models.agents[role]
        capacity = self.settings.models.models[model].concurrency
        if capacity < 2:
            return []
        names = set(self.store.artifact_names(project.id))
        ready: list[AgentTask] = []
        for task in tasks[project.task_index:]:
            if f"_journal-{task.task_id}-testing-0" in names:
                continue
            if any(not self._get(project, f"{dependency}-checkpoint.json", {}).get("commit")
                   for dependency in task.dependencies):
                continue
            if any(self._scopes_overlap(task, item) for item in ready):
                continue
            validate_task(task, ws)
            ready.append(task)
        if len(ready) < 2:
            return []
        self.runner.check(ws)

        async def propose(task: AgentTask) -> str | None:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.settings.agents.agents[role].timeout_seconds
            lease = self.store.reserve_dispatch(project.id, task.task_id, model, capacity)
            while lease is None and loop.time() < deadline and not self.store.has_control_request(project.id):
                await asyncio.sleep(0.05)
                lease = self.store.reserve_dispatch(project.id, task.task_id, model, capacity)
            if lease is None:
                return None
            try:
                self._proposal_transition(project, task, TaskState.CREATED, TaskState.READY,
                                          exit_ready=True, entry_ready=task in ready)
                self._proposal_transition(project, task, TaskState.READY, TaskState.IN_PROGRESS,
                                          exit_ready=task in ready, entry_ready=bool(lease))
                self.store.log(project.id, "agent", agent=role, task=task.task_id, stage=project.stage,
                               permissions=self.settings.agents.agents[role].tools)
                agent = Agent(self.settings, self.store, self.router, project, ws, self.runner, role,
                              allow_commands=True, proposal_only=True)
                result = await agent.execute(task, AgentContext(project_id=project.id, objective=task.objective,
                                                               task=task, evidence=self._evidence(project, task, ws), answers=[]))
                if result.question:
                    self._proposal_transition(project, task, TaskState.IN_PROGRESS, TaskState.BLOCKED,
                                              exit_ready=True, entry_ready=bool(result.question))
                    return None
                self._check_changes(project, task, ws, role, result.changes)
                self._assert_snapshot(project, ws)
                self.store.checkpoint(
                    project, "parallel_test_proposed", {"task": task.task_id, "revision": self._revision(project)},
                    {f"_journal-{task.task_id}-testing-0": [change.model_dump() for change in result.changes]},
                )
                self._proposal_transition(project, task, TaskState.IN_PROGRESS, TaskState.VALIDATING,
                                          exit_ready=bool(result.changes), entry_ready=True)
                return task.task_id
            except FactoryError as exc:
                self.store.log(project.id, "parallel_test_deferred", task=task.task_id, reason=redact(str(exc)))
                self._proposal_transition(project, task, TaskState.IN_PROGRESS, TaskState.BLOCKED,
                                          exit_ready=True, entry_ready=True)
                return None
            finally:
                self.store.release_dispatch(project.id, task.task_id, lease)

        results: list[str] = []
        for offset in range(0, len(ready), capacity):
            results.extend(item for item in await asyncio.gather(*(propose(task) for task in ready[offset:offset + capacity]))
                           if item is not None)
        self._assert_snapshot(project, ws)
        return results

    async def _mutate(self, project: Project, task: AgentTask, ws: Workspace) -> None:
        stage = project.stage
        if project.candidate and stage == "debugging":
            if not await self._candidate_support(project, task, ws, "overseer"):
                return
        role = TEST_STAGES[stage]
        key = f"_journal-{task.task_id}-{stage}-{project.repairs}"
        objective = task.objective
        if stage == "testing" and project.test_replay:
            key += f"-replay-{project.test_replay}"
            reason = self.store.artifact(project.id, f"{task.task_id}-test-correction.txt")
            objective = (
                "Repair the existing tests against the unchanged approved criteria. " + reason
            )
        journal = self._get(project, key, None)
        if journal is None and stage == "testing":
            await self._prefetch_ready_tests(project, ws)
            self.store.apply_control(project)
            if project.status != "ready":
                return
            journal = self._get(project, key, None)
        if journal is None:
            self._assert_snapshot(project, ws)
            if stage == "testing":
                self.runner.check(ws)
            result = await self._invoke(
                project, ws, role, objective, self._evidence(project, task, ws), task
            )
            if not result:
                return
            if not result.changes:
                raise FactoryError(f"{role} did not provide a scoped file change")
            journal = [change.model_dump() for change in result.changes]
            self._check_changes(project, task, ws, role, result.changes)
            self.store.checkpoint(
                project, "journal_prepared", {"task": task.task_id, "agent": role}, {key: journal}
            )
        changes = [FileChange.model_validate(change) for change in journal]
        self._check_changes(project, task, ws, role, changes)
        observed = ws.snapshot()
        expected = project.inventory.copy()
        for change in changes:
            new_hash = digest(change.content.encode("utf-8"))
            expected[change.path] = new_hash
            if observed.get(change.path) == new_hash:
                if change.path in project.inventory:
                    observed[change.path] = project.inventory[change.path]
                else:
                    observed.pop(change.path)
        if observed != project.inventory or Git(ws.root).identity() != (
            project.branch,
            project.head,
        ):
            raise FactoryError("Workspace changed outside the recorded edit transaction")
        for change in changes:
            ws.edit(change.path, change.content, change.before_sha256, task.allowed_paths, role)
            self.store.log(project.id, "file_edit", task=task.task_id, agent=role, path=change.path)
        if ws.snapshot() != expected:
            raise FactoryError("Recorded edits did not yield the expected workspace")
        project.inventory = expected
        self._move(
            project,
            "red" if stage == "testing" else "validation",
            {
                f"{task.task_id}-{stage}-paths.json": [change.path for change in changes],
            },
        )

    def _check_changes(
        self, project: Project, task: AgentTask, ws: Workspace, role: str, changes: list[FileChange]
    ) -> None:
        paths: set[str] = set()
        registered = {path.casefold(): path for path in project.inventory}
        for change in changes:
            ws.path(change.path)
            folded = change.path.casefold()
            if folded in paths or registered.get(folded, change.path) != change.path:
                raise FactoryError("Duplicate changed paths")
            paths.add(folded)
            if (
                not matches(change.path, task.allowed_paths)
                or not matches(change.path, ws.config.write_paths)
                or (role == "tester") != matches(change.path, ws.config.test_paths)
            ):
                raise FactoryError("Proposed edit is outside the role or task scope")
            if role == "tester" and change.path in project.baseline:
                raise FactoryError("Existing tests are protected")
            if change.before_sha256 != project.inventory.get(change.path):
                raise FactoryError("Proposed edit uses a stale base hash")
            if len(change.content.encode()) > ws.config.max_file_bytes:
                raise FactoryError("Proposed edit exceeds the workspace file limit")

    def _profile_for(self, project: Project) -> tuple[ValidationProfileKind, ValidationProfile] | None:
        configured = getattr(self.settings, "validation_profiles", None)
        if configured is None or project.id not in configured.projects:
            return None
        kind = configured.projects[project.id]
        return kind, configured.profiles[kind]

    def _profile_operator_scope(self, project: Project, task: AgentTask, ws: Workspace) -> dict[str, Any]:
        selected = self._profile_for(project)
        protected_paths = selected[1].protected_paths if selected else []
        changes = {
            path: {"before": project.baseline.get(path), "after": project.inventory.get(path)}
            for path in sorted(project.baseline.keys() | project.inventory.keys())
            if project.baseline.get(path) != project.inventory.get(path)
            and (protected_profile_path(path) or matches(path, protected_paths))
        }
        within_scope = all(
            matches(path, task.allowed_paths) and matches(path, ws.config.write_paths) for path in changes
        )
        return {"project": project.id, "task": task.task_id, "revision": self._revision(project),
                "changes": changes, "within_scope": within_scope}

    def _profile_operator_review(self, project: Project, task: AgentTask, ws: Workspace) -> bool:
        scope = self._profile_operator_scope(project, task, ws)
        if not scope["changes"]:
            return True
        self._assert_snapshot(project, ws)
        if self._task_plan(project)[project.task_index] != task:
            raise FactoryError("The protected changes do not match the approved task")
        exact = fingerprint(scope)
        key = f"{task.task_id}-profile-operator-review.json"
        prior = self._get(project, key, {})
        if prior.get("fingerprint") == exact:
            if prior.get("status") == "approved" and scope["within_scope"]:
                return True
            if prior.get("status") == "rejected":
                raise FactoryError("The operator rejected protected changes for this revision")
        request = scope | {"fingerprint": exact, "status": "pending"}
        project.status = "waiting"
        project.waiting_agent = "validation_operator"
        project.question = (
            f"Review {len(scope['changes'])} protected changes in {key}. "
            f"Use 'approve {exact}' to accept changes within the approved plan, or 'reject {exact}'."
        )
        if project.supervised or project.autonomous:
            self._gate(project, "dependency", scope, {key: request})
        else:
            self.store.checkpoint(project, "validation_policy_review_requested", {"task": task.task_id},
                                  {key: request})
        return False

    def _answer_profile_operator_review(self, project: Project, text: str) -> Project:
        task = self._task_plan(project)[project.task_index]
        key = f"{task.task_id}-profile-operator-review.json"
        pending = self.store.artifact(project.id, key)
        ws = Workspace(Path(project.workspace), self.settings.security)
        with self.store.lock(f"workspace:{ws.root}"):
            self._assert_snapshot(project, ws)
            current = self._profile_operator_scope(project, task, ws)
            expected = fingerprint(current)
            response = text.strip().split()
            if (
                project.stage != "validation" or pending.get("status") != "pending"
                or pending.get("fingerprint") != expected or len(response) != 2
                or response[0] not in {"approve", "reject"} or response[1] != expected
            ):
                raise FactoryError("Review must match the active protected-change fingerprint")
            if (project.supervised or project.autonomous) and (
                    project.gate != "dependency" or project.pending_fingerprint != expected):
                raise FactoryError("Review must match the active dependency gate")
            approved = response[0] == "approve"
            if approved and not current["within_scope"]:
                raise FactoryError("Protected paths outside the approved plan require a separately approved task")
            status = "approved" if approved else "rejected"
            project.status = "ready" if approved else "blocked"
            project.stop_reason = None if approved else "The operator rejected protected changes"
            project.question = None
            project.waiting_agent = None
            decision = current | {"fingerprint": expected, "status": status, "actor": "operator"}
            details = {"task": task.task_id, "status": status}
            if project.supervised or project.autonomous:
                details.update(gate="dependency", approved=approved, fingerprint=expected, revision=current["revision"])
                project.gate = None
                project.pending_fingerprint = None
            self.store.checkpoint(project, "validation_policy_review_decided", details,
                                  {key: decision, f"{task.task_id}-profile-operator-review-{expected}.json": decision})
            return project

    def _profile_integrity(self, project: Project, task: AgentTask, ws: Workspace, artifact: str) -> ProfileCheckResult:
        try:
            self._assert_snapshot(project, ws)
            tasks = self._task_plan(project)
            if project.task_index >= len(tasks) or tasks[project.task_index] != task:
                raise FactoryError("The validation task or its acceptance criteria do not match the approved plan")
            changed = {path for path in project.baseline.keys() | project.inventory.keys()
                       if project.baseline.get(path) != project.inventory.get(path)}
            for path in sorted(changed):
                if path in project.baseline and matches(path, ws.config.test_paths):
                    raise FactoryError("Existing tests are protected")
                if not matches(path, task.allowed_paths) or not matches(path, ws.config.write_paths):
                    raise FactoryError("Validation detected a change outside the approved scope")
        except FactoryError as exc:
            result = Validation(command=["factory", "workspace-integrity"], environment="factory:workspace",
                                exit_code=1, stdout="", stderr=redact(str(exc)), duration_ms=0)
        else:
            result = Validation(command=["factory", "workspace-integrity"], environment="factory:workspace",
                                exit_code=0, stdout="Approved task and workspace verified", stderr="", duration_ms=0)
        return ProfileCheckResult(category="unauthorized_changes", mandatory=True, result=result,
                                  artifact_references=[artifact])

    @staticmethod
    def _tdd_artifact(task: AgentTask) -> str:
        return f"{task.task_id}-tdd.json"

    def _tdd_test_hashes(self, project: Project, task: AgentTask, ws: Workspace) -> dict[str, str]:
        existing = {path: sha for path, sha in project.baseline.items() if matches(path, ws.config.test_paths)}
        if any(project.inventory.get(path) != sha for path, sha in existing.items()):
            raise FactoryError("An existing mandatory test was changed or removed")
        paths = self._get(project, f"{task.task_id}-testing-paths.json", [])
        if not paths:
            raise FactoryError("TDD requires bound tests before validation")
        hashes = {}
        for path in sorted(set(paths)):
            if path in existing or not matches(path, ws.config.test_paths) or not matches(path, task.allowed_paths):
                raise FactoryError("TDD evidence references a test outside its approved new test scope")
            if path not in project.inventory or digest(ws.read(path)) != project.inventory[path]:
                raise FactoryError("The bound test changed or was removed before validation")
            hashes[path] = project.inventory[path]
        return hashes

    def _tdd_exception_scope(self, project: Project, task: AgentTask, tests: dict[str, str], reason: str) -> str:
        return fingerprint({"scope": "tdd_exception", "project": project.id, "head": project.head,
                            "task": task.model_dump(), "tests": tests, "reason": reason})

    def tdd_exception_fingerprint(self, project_id: str, reason: str) -> str:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            if project.stage != "red" or not reason.strip():
                raise FactoryError("Document a TDD exception at the red stage before implementation")
            task = self._task_plan(project)[project.task_index]
            ws = Workspace(Path(project.workspace), self.settings.security)
            self._assert_snapshot(project, ws)
            return self._tdd_exception_scope(project, task, self._tdd_test_hashes(project, task, ws), reason)

    def approve_tdd_exception(self, project_id: str, approval: TddException) -> None:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            if project.stage != "red" or project.gate is not None or project.status not in {"ready", "blocked"}:
                raise FactoryError("TDD exception approval is available at the red stage before implementation")
            task = self._task_plan(project)[project.task_index]
            ws = Workspace(Path(project.workspace), self.settings.security)
            self._assert_snapshot(project, ws)
            tests = self._tdd_test_hashes(project, task, ws)
            expected = self._tdd_exception_scope(project, task, tests, approval.reason)
            if (
                not approval.approved or approval.fingerprint != expected or not approval.reason.strip()
                or not approval.actor.strip() or redact(approval.reason) != approval.reason
                or redact(approval.actor) != approval.actor
            ):
                raise FactoryError("The documented TDD exception approval does not match this task and test fingerprint")
            key = f"{task.task_id}-tdd-exception.json"
            self.store.checkpoint(project, "tdd_exception_approved", {"task": task.task_id, "fingerprint": expected},
                                  {key: approval.model_dump()})

    def _tdd_cycle_for_validation(self, project: Project, task: AgentTask, ws: Workspace) -> TddCycle | None:
        entry = self._get(project, self._tdd_artifact(task), None)
        bound = self._get(project, f"{task.task_id}-testing-paths.json", None)
        if entry is None and not (project.candidate and bound is not None):
            return None
        hashes = self._tdd_test_hashes(project, task, ws)
        if entry is not None:
            cycle = TddCycle.model_validate(entry)
            if cycle.test_hashes != hashes:
                raise FactoryError("The test passed to implementation differs from the approved red test binding")
            return cycle
        earlier = self._get(project, f"{task.task_id}-red.json", [])
        receipts = [Validation.model_validate(item) for item in earlier]
        previous = self._get(project, f"_{task.task_id}-red-revision.json", None)
        baseline = fingerprint({"head": project.head, "inventory": project.baseline | hashes})
        exits = {tuple(spec.argv): spec.red_exit_code for spec in ws.config.commands.values()}
        if previous != baseline or not expected_test_failure(receipts, exits, hashes.keys()):
            raise FactoryError("Passing validation requires recorded red evidence or an approved red exception")
        return TddCycle(test_hashes=hashes, red=TddRun(revision=baseline, runs=receipts))

    def _record_tdd_green(
        self, task: AgentTask, cycle: TddCycle | None, run: TddRun
    ) -> dict[str, Any] | None:
        if cycle is None:
            return None
        first = cycle.green or run
        value = cycle.model_copy(update={"green": first, "refactor": run, "refactored": run.revision != first.revision})
        return {
            self._tdd_artifact(task): value.model_dump(),
            f"{task.task_id}-tdd-{run.revision}.json": value.model_dump(),
        }

    def _validate(self, project: Project, task: AgentTask, ws: Workspace) -> None:
        red = project.stage == "red"
        red_hashes = self._tdd_test_hashes(project, task, ws) if red else {}
        tdd = None if red else self._tdd_cycle_for_validation(project, task, ws)
        results: list[Validation] = []
        selected = None if red else self._profile_for(project)
        operator_review = isinstance(project, Project) and (project.supervised or project.autonomous)
        if not red and (selected or operator_review) and not self._profile_operator_review(project, task, ws):
            return
        revision = self._revision(project)
        profile_artifact = f"{task.task_id}-profile-validation-{revision}.json"
        checks = [self._profile_integrity(project, task, ws, profile_artifact)] if selected else []
        integrity_ok = all(check.result.passed for check in checks)
        profiles = {tuple(item.argv): item for item in ws.config.commands.values()}
        with ExitStack() as stack:
            target = ws
            if red and project.test_replay:
                directory = stack.enter_context(TemporaryDirectory(prefix="factory-red-replay-"))
                target = Workspace(Path(directory).resolve(), ws.config)
                for path in project.inventory:
                    if matches(path, ws.config.test_paths):
                        file = target.path(path)
                        file.parent.mkdir(parents=True, exist_ok=True)
                        file.write_bytes(ws.read(path))
            for command in task.validation_commands if integrity_ok else []:
                if red and profiles[tuple(command)].red_exit_code is None:
                    continue
                result = self.runner.run(target, command, "run_tests")
                results.append(result)
                self.store.log(
                    project.id,
                    "validation",
                    task=task.task_id,
                    phase=project.stage,
                    test_replay=project.test_replay,
                    result=result.model_dump(),
                )
        if selected and integrity_ok:
            checks.extend(run_validation_profile(self.runner, ws, selected[1], profile_artifact))
            checks[0] = self._profile_integrity(project, task, ws, profile_artifact)
        results.extend(check.result for check in checks if check.mandatory)
        key = f"{task.task_id}-{project.stage}.json"
        record = {key: [result.model_dump() for result in results]}
        if selected:
            report = ProfileValidation(profile=selected[0], revision=revision, checks=checks).model_dump()
            record[f"{task.task_id}-profile-validation.json"] = report
            record[profile_artifact] = report
        latest = f"_{key.removesuffix('.json')}-revision.json"
        prior_revision = self._get(project, latest, None)
        if prior_revision and prior_revision != revision:
            archive = f"{task.task_id}-{project.stage}-{prior_revision}.json"
            record[archive] = self.store.artifact(project.id, key)
        record[latest] = revision
        if not red and "EXECUTION_TRACE.json" in self.store.artifact_names(project.id):
            record.update(self._revision_verdict(project, task, "validation", record[key]))
            record[f"{task.task_id}-source-{revision}.json"] = self._execution_source_changes(project)
        self.store.checkpoint(
            project, "validation_recorded", {"task": task.task_id, "revision": revision}, record
        )
        if red:
            exits = {command: spec.red_exit_code for command, spec in profiles.items()}
            exception = None
            if not expected_test_failure(results, exits, red_hashes.keys()):
                approved = self._get(project, f"{task.task_id}-tdd-exception.json", None)
                if approved and results and all(run.passed for run in results):
                    candidate = TddException.model_validate(approved)
                    if candidate.approved and candidate.fingerprint == self._tdd_exception_scope(
                        project, task, red_hashes, candidate.reason
                    ):
                        exception = candidate
                if exception is None:
                    raise FactoryError("Required red evidence must show an assertion failure in a new test")
            cycle = TddCycle(test_hashes=red_hashes, red=TddRun(revision=revision, runs=results),
                             exception=exception)
            self._move(project, "validation" if project.test_replay else "coding", {
                self._tdd_artifact(task): cycle.model_dump(),
                f"{task.task_id}-tdd-{revision}.json": cycle.model_dump(),
            })
            return
        if not integrity_ok or any(check.mandatory and not check.result.passed for check in checks):
            self._repair_validation(project, task)
        elif project.candidate or all(item.passed for item in results):
            if tdd is not None and results and all(item.passed for item in results):
                tdd_artifacts = self._record_tdd_green(task, tdd, TddRun(revision=revision, runs=results))
                self._move(project, "review", tdd_artifacts)
            else:
                self._move(project, "review")
        else:
            self._repair_validation(project, task)

    def _begin_recovery(self, project: Project, task: AgentTask, failure: RecoverableFailure) -> bool:
        if not project.candidate or project.gate or project.status != "ready" or project.stage not in RECOVERABLE_STAGES:
            return False
        origin = project.stage
        key = f"{task.task_id}-recovery.json"
        revision = self._revision(project)
        prior = self._get(project, key, None)
        if prior and prior["revision"] == revision and prior["origin"] == origin:
            state = RecoveryState.model_validate(prior)
        else:
            role = TEST_STAGES.get(origin, task.agent_id)
            rounds = min(task.retry_limit, self.settings.router.routing.max_retries,
                         self.settings.agents.agents[role].retries)
            state = RecoveryState(revision=revision, origin=origin, evidence=failure.evidence,
                                  limit=6 if rounds else 0)
        self._move(project, "recovery", {key: state.model_dump()})
        self.store.log(project.id, "failure_classified", task=task.task_id, failure=state.evidence.model_dump())
        return True

    async def _recover(self, project: Project, ws: Workspace) -> None:
        task = self._task_plan(project)[project.task_index]
        key = f"{task.task_id}-recovery.json"
        state = RecoveryState.model_validate(self.store.artifact(project.id, key))
        if state.origin not in RECOVERABLE_STAGES or state.revision != self._revision(project) or project.gate:
            raise FactoryError("Recovery does not match the authorized task revision")
        self.store.apply_control(project)
        if project.status != "ready":
            return
        if state.in_flight:
            interrupted = state.in_flight
            state.in_flight = None
            self.store.checkpoint(project, "recovery_interrupted", {"task": task.task_id, "step": interrupted},
                                  {key: state.model_dump()})
        if state.position >= len(RECOVERY_STEPS):
            raise FactoryError("Bounded recovery is awaiting operator intervention")
        step = RECOVERY_STEPS[state.position] if state.position < state.limit else "human"
        state.position = len(RECOVERY_STEPS) if step == "human" else state.position + 1
        details = {"task": task.task_id, "step": step, "position": state.position, "revision": state.revision}
        if step not in {"deterministic", "human"} and (
            state.origin not in TEST_STAGES or self._recovery_route(project, task, state.evidence, step, origin=state.origin) is None
        ):
            self.store.checkpoint(project, "recovery_skipped", details, {key: state.model_dump()})
            return
        state.in_flight = step
        self.store.checkpoint(project, "recovery_started", details, {key: state.model_dump()})
        if step == "human":
            project.status = "blocked"
            project.stop_reason = "Bounded recovery is awaiting operator intervention"
            state.in_flight = None
            self.store.checkpoint(project, "recovery_escalated", details, {key: state.model_dump()})
            return
        try:
            recovered = await self._attempt_recovery(project, task, ws, state, step)
        except (RecoverableFailure, ProviderError) as exc:
            recovered = False
            details["reason"] = redact(str(exc))
        self.store.apply_control(project)
        state.in_flight = None
        if project.status != "ready" or not recovered:
            self.store.checkpoint(project, "recovery_unresolved", details, {key: state.model_dump()})
            return
        artifacts: dict[str, Any] = {key: state.model_dump()}
        if isinstance(recovered, list):
            journal = f"_journal-{task.task_id}-{state.origin}-{project.repairs}"
            if state.origin == "testing" and project.test_replay:
                journal += f"-replay-{project.test_replay}"
            if journal in self.store.artifact_names(project.id):
                raise FactoryError("A recovery proposal cannot replace an authorized edit journal")
            artifacts[journal] = [change.model_dump() for change in recovered]
        self._move(project, state.origin, artifacts)
        self.store.log(project.id, "recovery_succeeded", **details)

    def _recovery_route(
        self, project: Project, task: AgentTask, evidence: FailureEvidence, step: RecoveryStep,
        *, origin: str = "coding",
    ) -> RecoveryRoute | None:
        if step in {"deterministic", "human"} or evidence.kind in {
            "infrastructure_failure", "missing_capability", "unresolved_requirement"
        }:
            return None
        role = TEST_STAGES[origin]
        config = self.settings.router
        effort = config.agents[role]
        adaptive = config.adaptive_effort.get(role)
        order = ("minimal", "low", "medium", "high", "maximum")
        if (step != "higher_local_effort" and adaptive and adaptive.enabled
                and not order.index(adaptive.minimum) <= order.index(effort) <= order.index(adaptive.maximum)):
            return None
        if step in {"local_qwen", "higher_local_effort"}:
            model = "qwen-local"
            if step == "higher_local_effort":
                if (evidence.kind != "insufficient_reasoning" or not evidence.reasoning_justification
                        or not adaptive or not adaptive.enabled):
                    return None
                minimum = max(order.index(effort) + 1, order.index(adaptive.minimum))
                effort = next((name for name in order[minimum:order.index(adaptive.maximum) + 1]
                               if name in config.effort_profiles), None)
                if effort is None:
                    return None
        else:
            if not project.external_models:
                return None
            providers = (("codex_cli", "claude_cli") if project.subscription_mode
                         else ("codex_adapter", "anthropic"))
            provider = providers[0 if step == "codex_diagnosis" else 1]
            model = next((name for name, spec in self.settings.models.models.items()
                          if spec.provider == provider and spec.structured and name in self.router.adapters), None)
            if model is None:
                return None
        spec = self.settings.models.models.get(model)
        if not spec or not spec.structured or model not in self.router.adapters:
            return None
        if step in {"local_qwen", "higher_local_effort"} and spec.commercial:
            return None
        if spec.subscription and sum(self.store.subscription_calls(project.id).values()) >= project.subscription_call_limit:
            return None
        return RecoveryRoute(step=step, model=model, effort=effort, evidence=evidence)

    def _recovery_context(
        self, ws: Workspace, task: AgentTask, evidence: FailureEvidence, budget: int,
    ) -> dict[str, str]:
        if evidence.kind != "missing_context" or budget <= 0:
            return {}
        files: dict[str, str] = {}
        for path in dict.fromkeys(evidence.missing_context):
            if not matches(path, task.allowed_paths):
                continue
            try:
                text = redact(ws.read(path).decode("utf-8"))
            except (FactoryError, OSError, UnicodeError):
                continue
            if len(encode({**files, path: text}).encode("utf-8")) <= budget:
                files[path] = text
        return files

    async def _attempt_recovery(
        self, project: Project, task: AgentTask, ws: Workspace, state: RecoveryState, step: RecoveryStep,
    ) -> bool | list[FileChange]:
        if step == "deterministic":
            if state.evidence.kind == "infrastructure_failure" and state.origin in {"testing", "red", "validation"}:
                self.runner.check(ws)
                return True
            return False
        route = self._recovery_route(project, task, state.evidence, step, origin=state.origin)
        if route is None:
            return False
        role = TEST_STAGES[state.origin]
        evidence = self._evidence(project, task, ws)
        limits = self.settings.router.effort_profiles[route.effort]
        evidence["identified_context"] = self._recovery_context(ws, task, state.evidence, limits.max_input_tokens)
        objective = f"{task.objective} Address the recorded {route.evidence.kind} using {route.evidence.action}."
        result = await self._invoke(project, ws, role, objective, evidence, task, recovery=route)
        if result is None or not result.changes:
            return False
        self._check_changes(project, task, ws, role, result.changes)
        return result.changes

    def _repair_validation(self, project: Project, task: AgentTask, *, cause: str = "validation") -> None:
        limit = min(task.retry_limit, self.settings.router.routing.max_retries)
        evidence = {
            "task": task.task_id, "revision": self._revision(project), "cause": cause,
            "repairs": project.repairs, "limit": limit,
        }
        if project.repairs >= limit:
            escalation = {**evidence, "state": TaskState.ESCALATED.value}
            name = f"{task.task_id}-correction-escalation.json"
            if self._get(project, name, None) != escalation:
                self.store.checkpoint(project, "correction_escalated", escalation, {name: escalation})
            message = ("Independent review reported blocking findings" if cause == "review"
                       else "Mandatory validation failed after bounded repairs")
            raise FactoryError(message)
        project.repairs += 1
        if cause == "validation":
            self._move(project, "debugging")
            return
        self._move(project, "debugging", {
            "_correction-transition.json": {
                **evidence, "repairs": project.repairs,
                "source": TaskState.CHANGES_REQUESTED.value, "target": TaskState.RETRYING.value,
            },
        })

    def _revision(self, project: Project) -> str:
        return fingerprint({"head": project.head, "inventory": project.inventory})

    def _execution_source_changes(self, project: Project) -> dict[str, str | None]:
        return {
            path: project.inventory.get(path)
            for path in sorted(project.baseline.keys() | project.inventory.keys())
            if project.baseline.get(path) != project.inventory.get(path)
        }

    def _revision_verdict(
        self, project: Project, task: AgentTask, phase: str, value: dict[str, Any] | list[dict[str, Any]]
    ) -> dict[str, Any]:
        key = f"{task.task_id}-{phase}"
        record: dict[str, Any] = {f"{key}.json": value}
        if project.candidate or "EXECUTION_TRACE.json" in self.store.artifact_names(project.id):
            revision = self._revision(project)
            record[f"_{key}-revision.json"] = revision
            record[f"{key}-{revision}.json"] = value
        return record

    def _current_validation(self, project: Project, task: AgentTask) -> list[Validation]:
        self._require_evidence_revision(project, task, "validation")
        return [
            Validation.model_validate(item)
            for item in self.store.artifact(project.id, f"{task.task_id}-validation.json")
        ]

    def _require_evidence_revision(self, project: Project, task: AgentTask, phase: str) -> None:
        marker = self._get(project, f"_{task.task_id}-{phase}-revision.json", None)
        if marker != self._revision(project):
            raise FactoryError(f"Candidate {phase} evidence does not match the current revision")

    async def _review_task(self, project: Project, task: AgentTask, ws: Workspace) -> None:
        validation = self._current_validation(project, task) if project.candidate else None
        evidence = self._evidence(project, task, ws)
        result = await self._invoke(
            project, ws, "reviewer", "Independently review the task.", evidence, task
        )
        if result is None:
            return
        review = Review.model_validate(result.payload)
        self.store.checkpoint(
            project, "review",
            {"task": task.task_id, "agent": "reviewer", "passed": not blocked(review),
             "findings": [item.model_dump() for item in review.findings]},
            artifacts=self._revision_verdict(project, task, "review", result.payload),
        )
        if validation is not None and (
            not validation or not all(run.passed for run in validation)
        ):
            self._repair_validation(project, task)
            return
        if blocked(review):
            self._repair_validation(project, task, cause="review")
            if review.recovery:
                observation = review.recovery
                self._begin_recovery(project, task, RecoverableFailure(
                    observation.kind, observation.detail, missing_context=observation.missing_context,
                    reasoning_justification=observation.reasoning_justification,
                ))
            return
        self._move(project, "evaluation")

    def _evaluator_receipt_key(self, task: AgentTask, role: str) -> str:
        return f"_{task.task_id}-{role}-receipt.json"

    def _evaluator_receipt_required(self, project: Project, task: AgentTask) -> bool:
        return self._get(project, f"_{task.task_id}-evaluator-receipts.json", None) == self._revision(project)

    def _evaluator_receipt_value(
        self, project: Project, task: AgentTask, role: str, verdict: dict[str, Any]
    ) -> dict[str, Any]:
        evidence = {}
        for phase in ("red", "validation", "review"):
            key = f"{task.task_id}-{phase}.json"
            value = self._get(project, key, None)
            if value is not None:
                evidence[key] = fingerprint(value)
        return {
            "role": role,
            "task_id": task.task_id,
            "revision": self._revision(project),
            "verdict": verdict,
            "evidence": evidence,
        }

    def evaluator_receipt(self, project: Project, task: AgentTask, role: str) -> dict[str, Any]:
        if role not in EVALUATORS:
            raise FactoryError("Only an independent evaluator can be attributed to an evaluation receipt")
        receipt = self.store.artifact(project.id, self._evaluator_receipt_key(task, role))
        verdict = self.store.artifact(project.id, f"{task.task_id}-{role}.json")
        if receipt != self._evaluator_receipt_value(project, task, role, verdict):
            raise FactoryError(f"Candidate {role} receipt does not match the current revision or evidence")
        return receipt

    def execution_audit(self, project: Project, task: AgentTask) -> dict[str, Any]:
        """Inspect a task's recorded execution without changing run state."""
        records = self.store.records(project.id)
        start = max((entry.sequence for entry in records if entry.kind in {"stage", "task_transition"}
                     and entry.data.get("stage") == "testing"
                     and entry.data.get("task_index") == project.task_index), default=0)
        events = [entry for entry in records if entry.sequence >= start
                  and entry.data.get("task") in {None, task.task_id}]
        findings = []
        evidence = []

        def event_ref(entry):
            return f"audit:{entry.sequence}:{entry.kind}"

        def issue(category, summary, *references):
            findings.append({"category": category, "summary": summary, "evidence": list(references)})

        edits = [entry for entry in events if entry.kind == "file_edit" and entry.data.get("task") == task.task_id]
        checks = [entry for entry in events if entry.kind == "validation" and entry.data.get("task") == task.task_id]
        red = [entry for entry in checks if entry.data.get("phase") == "red"
               and entry.data.get("result", {}).get("exit_code") == 1
               and not entry.data["result"].get("timed_out")]
        tracked_tests = [entry for entry in edits if entry.data.get("agent") == "tester"]
        source = [entry for entry in edits if entry.data.get("agent") in {"coder", "debugger"}]
        red_key = f"{task.task_id}-red.json"
        tdd_key = self._tdd_artifact(task)
        tdd = self._get(project, tdd_key, None)
        exception = TddCycle.model_validate(tdd).exception if tdd else None
        if not red and exception is None:
            issue("evidence", "No recorded test-first failure or TDD exception is available", f"missing:{red_key}")
        elif red:
            evidence.append(event_ref(red[0]))
            if not any(entry.sequence < red[0].sequence for entry in tracked_tests):
                issue("workflow", "The recorded failing run has no preceding test edit", event_ref(red[0]))
            for entry in source:
                if entry.sequence < red[0].sequence:
                    issue("workflow", "Source changed before the failing run", event_ref(entry), event_ref(red[0]))
            for entry in tracked_tests:
                if any(check.sequence < entry.sequence for check in checks if check.data.get("phase") == "validation"):
                    issue("workflow", "Tests changed after a recorded mandatory run", event_ref(entry))
        else:
            evidence.append(tdd_key)

        for entry in events:
            data = entry.data
            if entry.kind == "tool":
                if not start and data.get("task") != task.task_id:
                    continue
                spec = self.settings.agents.agents.get(data.get("agent"))
                if spec is None or data.get("tool") not in spec.tools:
                    issue("permissions", "Recorded tool use is outside the assigned role", event_ref(entry))
            if entry.kind == "caveman_invocation" and data.get("task") == task.task_id:
                pin = self.settings.skills.skills.get("caveman")
                if (pin is None or data.get("pin") != pin.revision or data.get("agent") not in {"coder", "debugger"}
                        or (not data.get("applied") and not data.get("reason"))):
                    issue("skill", "Caveman invocation disagrees with its registered role, pin or disposition", event_ref(entry))

        for role in {entry.data["agent"] for entry in source}:
            invocations = [entry for entry in events if entry.kind == "agent" and entry.data.get("agent") == role
                           and entry.data.get("task") == task.task_id]
            if invocations and not any(entry.kind == "caveman_invocation" and entry.data.get("agent") == role
                                       and entry.data.get("task") == task.task_id for entry in events):
                issue("skill", "Source-producing agent has no recorded Caveman disposition",
                      event_ref(invocations[0]), "missing:caveman_invocation")

        validation_key = f"{task.task_id}-validation.json"
        current = self._get(project, validation_key, [])
        mandatory = [Validation.model_validate(value) for value in current]
        if not mandatory:
            issue("evidence", "Mandatory validation evidence is missing", f"missing:{validation_key}")
        elif (not all(run.passed for run in mandatory)
              or any(command not in [run.command for run in mandatory] for command in task.validation_commands)):
            issue("validation", "A mandatory check failed or an approved command is missing", validation_key)
        else:
            evidence.append(validation_key)
        if project.candidate:
            for phase in ("validation", "review"):
                key = f"_{task.task_id}-{phase}-revision.json"
                if self._get(project, key, None) != self._revision(project):
                    issue("evidence", f"Recorded {phase} does not identify the current revision", key)

        limit = min(task.retry_limit, self.settings.router.routing.max_retries)
        if project.repairs > limit:
            issue("retry", "The task exceeded its approved repair limit", "project.repairs")
        for gate in ("prd", "plan"):
            key = f"approval-{gate}.json"
            approval = self._get(project, key, None)
            recorded = next((entry for entry in reversed(records) if entry.kind == "approval"
                             and entry.data.get("gate") == gate), None)
            if (not approval or not approval.get("approved") or not approval.get("actor")
                    or not approval.get("fingerprint") or recorded is None
                    or any(recorded.data.get(field) != approval[field] for field in ("approved", "actor", "fingerprint"))):
                issue("approvals", f"The current {gate} approval is missing or disagrees with the audit log",
                      key, event_ref(recorded) if recorded else "missing:approval")
            else:
                evidence.append(event_ref(recorded))

        if self.store.spent(project.id) > project.budget_microusd:
            issue("budget", "Recorded spend exceeds the approved project budget", "project.budget_microusd", "ledger:spend")
        if project.subscription_mode and sum(self.store.subscription_calls(project.id).values()) > project.subscription_call_limit:
            issue("budget", "Recorded subscription calls exceed the approved ceiling",
                  "project.subscription_call_limit", "ledger:subscription_calls")
        return {"task_id": task.task_id, "revision": self._revision(project), "passed": not findings,
                "findings": findings, "evidence": evidence}

    async def _evaluate(self, project: Project, task: AgentTask, ws: Workspace) -> None:
        role = EVALUATORS[project.eval_index]
        if project.candidate:
            self._require_green_review(project, task)
            for completed_role in EVALUATORS[: project.eval_index]:
                self._require_evidence_revision(project, task, completed_role)
                if self._evaluator_receipt_required(project, task):
                    self.evaluator_receipt(project, task, completed_role)
            if project.eval_index == 0:
                for supporting_role in ("integrator", "documentation"):
                    if not await self._candidate_support(project, task, ws, supporting_role):
                        return
        evidence = self._evidence(project, task, ws)
        objective = (
            "Evaluate readiness before the human checkpoint. Checkpoint approval is expected "
            "only after evaluation. Identify actual gaps and report verified requirement IDs."
        )
        if role == "execution_evaluator" and project.candidate and isinstance(self.store, Store):
            audit = self.execution_audit(project, task)
            objective += " Recorded execution audit: " + encode(audit)
        task_key = task.task_id
        supplemental = self._get(project, f"{task_key}-operator-verification.json", None)
        if supplemental and supplemental.get("candidate_inventory") == project.inventory:
            review = Review.model_validate(evidence["review"])
            models = {
                record.data["agent"]: record.data["model"]
                for record in self.store.records(project.id)
                if record.kind == "model"
                and record.data.get("agent") in {"tester", "coder", "reviewer"}
            }
            facts = {
                "red": supplemental["red_replay"],
                "green": [
                    {
                        "command": run["command"],
                        "environment": run["environment"],
                        "exit_code": run["exit_code"],
                        "summary": run["stdout"].strip().split("\n")[-1],
                    }
                    for run in self.store.artifact(project.id, f"{task_key}-validation.json")
                ],
                "public_cli": {
                    case["requirement"]: case["passed"] for case in supplemental["public_cli"]
                },
                "runner": [
                    supplemental["image_tag"],
                    supplemental["image_id"],
                    supplemental["python"],
                    supplemental["pytest"],
                ],
                "bytecode": supplemental["app_bytecode_after_public_cli_runs"],
                "changed_files": sorted(
                    path
                    for path, value in project.inventory.items()
                    if project.baseline.get(path) != value
                ),
                "allowed_paths": task.allowed_paths,
                "review": {
                    "approved": review.approved,
                    "blocking_findings": blocked(review),
                    "summary": review.summary,
                },
                "models": models,
                "approved_prd_and_plan": evidence["approvals"],
                "current_git_head": project.head,
                "transcript_artifact": f"{task_key}-operator-verification.json",
            }
            if role in {
                "functional_evaluator",
                "user_simulator",
                "bug_detector",
                "regression_evaluator",
            }:
                facts = {
                    name: facts[name]
                    for name in ("green", "public_cli", "bytecode", "transcript_artifact")
                }
            objective += " Verified evidence: " + encode(facts)
        result = await self._invoke(project, ws, role, objective, evidence, task)
        if not result:
            return
        evaluation = Evaluation.model_validate(result.payload)
        record = self._revision_verdict(project, task, role, result.payload)
        if project.eval_index == 0 or self._evaluator_receipt_required(project, task):
            record[f"_{task.task_id}-evaluator-receipts.json"] = self._revision(project)
            record[self._evaluator_receipt_key(task, role)] = self._evaluator_receipt_value(
                project, task, role, result.payload
            )
        self.store.checkpoint(
            project, "evaluated",
            {"role": role, "task": task.task_id, "passed": not blocked(evaluation),
             "findings": [item.model_dump() for item in evaluation.findings]},
            record,
        )
        self._require_passing_evaluation(task, role, evaluation)
        if role == "final_evaluator":
            checkpoint = self._checkpoint_value(project, task)
            project.stage = "checkpoint"
            self._gate(project, "checkpoint", checkpoint)
        else:
            project.eval_index += 1
            self._move(project, "evaluation")

    def _require_passing_evaluation(
        self, task: AgentTask, role: str, evaluation: Evaluation
    ) -> None:
        covered = set(evaluation.covered_requirements)
        required = set(task.requirement_ids)
        if (
            blocked(evaluation)
            or covered - required
            or (role in {"functional_evaluator", "final_evaluator"} and covered != required)
        ):
            raise FactoryError(f"{role} reported a blocking result or incomplete traceability")

    def _require_green_review(self, project: Project, task: AgentTask) -> None:
        validation = self._current_validation(project, task)
        if not validation or not all(run.passed for run in validation):
            raise FactoryError("Candidate revision has no passing mandatory checks")
        tdd = self._get(project, self._tdd_artifact(task), None)
        if tdd is not None:
            cycle = TddCycle.model_validate(tdd)
            if (cycle.green is None or cycle.refactor is None or cycle.refactor.revision != self._revision(project)
                    or any(project.inventory.get(path) != sha for path, sha in cycle.test_hashes.items())):
                raise FactoryError("Candidate revision lacks matching TDD regression evidence")
        self._require_evidence_revision(project, task, "review")
        review = Review.model_validate(self.store.artifact(project.id, f"{task.task_id}-review.json"))
        if blocked(review):
            raise FactoryError("Candidate revision has no passing independent review")

    def _checkpoint_value(self, project: Project, task: AgentTask) -> dict[str, Any]:
        if isinstance(project, Project) and project.status == "complete":
            self._require_managed_release_evaluation(self.store.get(project.id))
        if project.candidate:
            self._require_green_review(project, task)
            for role in EVALUATORS:
                self._require_evidence_revision(project, task, role)
        evaluations = {
            role: self.store.artifact(project.id, f"{task.task_id}-{role}.json")
            for role in EVALUATORS
        }
        if project.candidate:
            for role, evidence in evaluations.items():
                self._require_passing_evaluation(task, role, Evaluation.model_validate(evidence))
        value = {
            "task": task.task_id,
            "inventory": project.inventory,
            "head": project.head,
            "validation": self.store.artifact(project.id, f"{task.task_id}-validation.json"),
            "review": self.store.artifact(project.id, f"{task.task_id}-review.json"),
            "final": evaluations["final_evaluator"],
            "evaluation": [evaluations[role] for role in EVALUATORS[:-1]],
        }
        if self._evaluator_receipt_required(project, task):
            value["evaluator_receipts"] = {
                role: self.evaluator_receipt(project, task, role) for role in EVALUATORS
            }
        tdd = self._get(project, self._tdd_artifact(task), None)
        if tdd is not None:
            value["tdd"] = tdd
        supplemental = self._get(project, f"{task.task_id}-operator-verification.json", None)
        if supplemental and supplemental.get("candidate_inventory") == project.inventory:
            value["operator_verification"] = supplemental
        return value

    def _commit(
        self, project: Project, task: AgentTask, tasks: list[AgentTask], ws: Workspace
    ) -> None:
        value = self._checkpoint_value(project, task)
        self._approval(project, "checkpoint", value)
        if ws.snapshot() != project.inventory:
            raise FactoryError("Workspace changed after the checkpoint was approved")
        git = Git(ws.root)
        branch, head = git.identity()
        changes = sorted(
            path for path, sha in project.inventory.items() if project.baseline.get(path) != sha
        )
        message = f"Factory task {task.task_id}\n\nFactory-Approval: {fingerprint(value)}"
        if (branch, head) == (project.branch, project.head):
            commit = git.checkpoint(ws, project.branch, project.head, changes, message)
        else:
            if branch != project.branch or head is None:
                raise FactoryError("Git workspace moved after checkpoint approval")
            parents = git.call("show", "-s", "--format=%P", head).decode().strip()
            recorded = git.call("show", "-s", "--format=%B", head).decode().strip()
            if (
                parents != (project.head or "")
                or recorded != message
                or any(
                    digest(git.call("show", f"{head}:{path}")) != project.inventory[path]
                    for path in changes
                )
            ):
                raise FactoryError("The branch advanced outside the approved Git checkpoint")
            commit = head
        artifacts: dict[str, Any] = {f"{task.task_id}-checkpoint.json": {"commit": commit}}
        if "EXECUTION_TRACE.json" in self.store.artifact_names(project.id):
            revision = self._revision(project)
            phases = {
                "source": self._execution_source_changes(project),
                "validation": value["validation"],
                "review": value["review"],
                **dict(zip(EVALUATORS[:-1], value["evaluation"], strict=True)),
                "final_evaluator": value["final"],
            }
            artifacts.update({f"{task.task_id}-{phase}-{revision}.json": receipt for phase, receipt in phases.items()})
            artifacts[f"_{task.task_id}-execution-checkpoint.json"] = {
                "commit": commit, "revision": revision,
                "evidence": {phase: fingerprint(receipt) for phase, receipt in phases.items()},
            }
        project.head = commit
        project.baseline = project.inventory.copy()
        project.task_index += 1
        project.repairs = 0
        project.test_replay = 0
        project.eval_index = 0
        if project.candidate:
            next_stage = "checkpoint_architecture"
        elif project.task_index == len(tasks):
            project.status = "complete"
            next_stage = "checkpoint"
        else:
            next_stage = "testing"
        if project.candidate and project.task_index == len(tasks):
            from factory.handoff import RELEASE_ARTIFACT, release_candidate

            artifacts[RELEASE_ARTIFACT] = release_candidate(project, task, commit, value).model_dump()
        self._move(project, next_stage, artifacts)
