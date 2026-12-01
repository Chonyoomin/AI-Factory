from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from factory.agents import OUTPUTS, Agent
from factory.config import FactoryError, Settings
from factory.documents import load_sections
from factory.execution import DockerRunner
from factory.github_push import PUSH_ARTIFACT, GitHubPushAgent, github_repository
from factory.models import Router
from factory.persistence import Busy, Project, Store, encode, fingerprint, redact
from factory.schemas import (
    AgentContext,
    AgentResult,
    AgentTask,
    Approval,
    Evaluation,
    FileChange,
    Ingestion,
    Plan,
    PRDValidation,
    Review,
    SourceSection,
    Validation,
)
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
STAGES = (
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
)


class GraphState(TypedDict):
    stage: str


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
    ):
        self.settings = settings
        self.store = store
        self.runner = runner or DockerRunner()
        self.router = router or Router(settings, store)

    def register(
        self,
        project_id: str,
        directory: Path,
        *,
        prd: Path | None = None,
        references: list[Path] | None = None,
        prompt: str | None = None,
        external_models: bool = False,
        budget_microusd: int = 0,
        subscription_call_limit: int = 0,
        candidate: bool = False,
    ) -> Project:
        if prd is not None and prompt is not None:
            raise FactoryError("Choose either a PRD or a product prompt")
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
        if prompt:
            artifacts["request"] = redact(prompt)
        project = Project(
            id=project_id,
            workspace=str(root),
            branch=branch,
            head=head,
            stage="prd" if prd else ("intent" if prompt else "source"),
            external_models=external_models,
            budget_microusd=budget_microusd,
            subscription_call_limit=subscription_call_limit,
            subscription_mode=self.settings.subscriptions,
            candidate=candidate,
            baseline=inventory,
            inventory=inventory,
        )
        with self.store.lock(f"workspace:{root}"):
            self.store.register(project, artifacts)
        return project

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

    async def run(self, project_id: str, *, planning_only: bool = False) -> Project:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            self.store.apply_control(project)
            if project.stage == "source":
                raise FactoryError("Attach a PRD before planning this registration")
            if project.status == "complete" and not planning_only:
                with self.store.lock(f"workspace:{project.workspace}"):
                    self._publish_complete(project)
                return project
            if project.status != "ready":
                return project
            if planning_only and project.stage in STAGES[5:]:
                return project
            workspace = Workspace(Path(project.workspace), self.settings.security)
            with self.store.lock(f"workspace:{workspace.root}"):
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
                    if project.status != "ready":
                        break
                    if planning_only and project.stage in STAGES[5:]:
                        break
                    try:
                        await compiled.ainvoke({"stage": project.stage})
                    except (FactoryError, OSError) as exc:
                        project = self.store.get(project_id)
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
                if project.status == "complete" and not planning_only:
                    self._publish_complete(project)
            return project

    def enable_github_push(self, project_id: str, repository: str) -> None:
        destination = github_repository(repository)
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            previous = self.github_push_status(project_id)
            if previous:
                if previous["repository"] != destination:
                    raise FactoryError("A different GitHub repository is already authorized")
                return
            record = {"repository": destination, "status": "pending"}
            self.store.checkpoint(project, "github_push_enabled", record, {PUSH_ARTIFACT: record})

    def github_push_status(self, project_id: str) -> dict[str, Any] | None:
        if PUSH_ARTIFACT not in self.store.artifact_names(project_id):
            return None
        return self.store.artifact(project_id, PUSH_ARTIFACT)

    def publish_github_checkpoint(self, project_id: str) -> dict[str, Any]:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            self._check_billing_mode(project)
            record = self.github_push_status(project_id)
            if record is None:
                raise FactoryError("Authorize a GitHub repository before publishing")
            if project.status != "complete":
                return record
            with self.store.lock(f"workspace:{project.workspace}"):
                self._publish_complete(project)
            return self.store.artifact(project_id, PUSH_ARTIFACT)

    def _publish_complete(self, project: Project) -> None:
        previous = self.github_push_status(project.id)
        if not previous or previous["status"] == "pushed":
            return
        repository = previous["repository"]
        try:
            record: dict[str, Any] = GitHubPushAgent(self.settings, self.store).publish(
                project, repository
            )
        except (FactoryError, OSError, ValueError) as exc:
            reason = (
                redact(str(exc))
                if isinstance(exc, FactoryError)
                else "Could not verify the GitHub push"
            )
            record = {
                "repository": repository,
                "status": "blocked",
                "reason": reason,
                "commit": project.head,
            }
        self.store.checkpoint(project, "github_push_result", record, {PUSH_ARTIFACT: record})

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
            if action == "pause" and project.status == "ready":
                project.status = "paused"
            elif action == "resume" and project.status in {"paused", "blocked"}:
                project.status = "waiting" if project.gate else "ready"
                project.stop_reason = None
            elif action == "cancel" and project.status not in {"complete", "cancelled"}:
                project.status = "cancelled"
            else:
                raise FactoryError(f"Cannot {action} a project in state {project.status}")
            self.store.checkpoint(project, action)
            return project

    def answer(self, project_id: str, text: str) -> Project:
        with self.store.lock(project_id):
            project = self.store.get(project_id)
            if project.status != "waiting" or not project.question:
                raise FactoryError("No agent question is awaiting an answer")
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
            if (
                project.status != "waiting"
                or project.gate != approval.gate
                or project.pending_fingerprint != approval.fingerprint
            ):
                raise FactoryError("Approval does not match the active gate and fingerprint")
            project.status = "ready" if approval.approved else "blocked"
            project.stop_reason = None if approval.approved else "Human rejected the approval"
            if approval.approved:
                project.stage = {"prd": "ingestion", "plan": "testing", "checkpoint": "checkpoint"}[
                    approval.gate
                ]
                project.gate = None
                project.pending_fingerprint = None
                project.section_index = 0
            self.store.checkpoint(
                project,
                "approval",
                approval.model_dump(),
                {f"approval-{approval.gate}.json": approval.model_dump()},
            )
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
    ) -> AgentResult | None:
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
        if result.question and not detached:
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
        self.store.checkpoint(
            project, "stage", {"stage": stage, "task_index": project.task_index}, artifacts
        )

    def _gate(
        self, project: Project, label: str, value: Any, artifacts: dict[str, Any] | None = None
    ) -> None:
        project.gate = label
        project.pending_fingerprint = fingerprint(value)
        project.status = "waiting"
        self.store.checkpoint(
            project,
            "approval_required",
            {
                "gate": label,
                "fingerprint": project.pending_fingerprint,
            },
            artifacts,
        )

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
        if stage not in {*TEST_STAGES, "checkpoint"}:
            self._assert_snapshot(project, ws)
        if stage == "intent":
            await self._intent(project, ws)
        elif stage == "prd":
            await self._prd(project, ws)
        elif stage == "ingestion":
            await self._ingest(project, ws)
        elif stage == "architecture":
            await self._architecture(project, ws)
        elif stage == "planning":
            await self._planning(project, ws)
        else:
            await self._task_step(project, ws)

    async def _intent(self, project: Project, ws: Workspace) -> None:
        intent = await self._invoke(
            project,
            ws,
            "intent",
            "Confirm the initial product intent.",
            {"source": self.store.artifact(project.id, "request")},
        )
        if intent:
            self._move(
                project,
                "prd",
                {"INTENT.md": intent.payload["markdown"], "intent.json": intent.payload},
            )

    async def _prd(self, project: Project, ws: Workspace) -> None:
        sections = self._get(project, "source", [])
        if not sections:
            generated = await self._invoke(
                project,
                ws,
                "prd",
                "Generate a complete PRD from approved intent.",
                {"intent": self.store.artifact(project.id, "INTENT.md")},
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
            "Validate this section of the supplied PRD.",
            self._source_input(part) | {"reference": reference},
        )
        if result is None:
            return
        reports = self._get(project, "PRD_VALIDATION.json", [])
        reports.append({"source": source_ref(part), **result.payload})
        if index + 1 == len(sections):
            self._gate(project, "prd", sections, {"PRD_VALIDATION.json": reports})
        else:
            project.section_index += 1
            self.store.checkpoint(
                project,
                "prd_section",
                {"section": source_ref(part)},
                {"PRD_VALIDATION.json": reports},
            )

    async def _ingest(self, project: Project, ws: Workspace) -> None:
        sections = self._sections(project)
        self._approval(project, "prd", [section.model_dump() for section in sections])
        index = project.section_index
        part = sections[index]
        result = await self._invoke(
            project,
            ws,
            "ingestion",
            "Derive vertical issues for this approved PRD section.",
            self._source_input(part),
        )
        if result is None:
            return
        batch = Ingestion.model_validate(result.payload)
        prefix = f"S{index + 1}-"
        for req in batch.requirements:
            if req.sources != [source_ref(part)]:
                raise FactoryError("Ingestion returned an unverified source reference")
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
        }
        if index + 1 == len(sections):
            project.section_index = 0
            self._move(project, "architecture", artifacts)
        else:
            project.section_index += 1
            self.store.checkpoint(
                project, "ingested_section", {"section": source_ref(part)}, artifacts
            )

    async def _architecture(self, project: Project, ws: Workspace) -> None:
        requirements = self.store.artifact(project.id, "REQUIREMENTS.json")
        result = await self._invoke(
            project,
            ws,
            "architect",
            "Design a bootstrap-compatible candidate.",
            {"requirements": requirements, "workspace": sorted(project.inventory)},
        )
        if result:
            self._move(
                project,
                "planning",
                {
                    "architecture.json": result.payload,
                    "ARCHITECTURE.md": result.payload["markdown"],
                    "ARCHITECTURE_REVIEW.md": result.payload["review"],
                    "architecture-decisions.json": result.payload["decisions"],
                },
            )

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
                        }
                        for item in batch.issues
                    ],
                },
                "commands": commands,
                "architecture": architecture["decisions"],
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
        prior = self._get(project, "TASKS.json", [])
        for task in plan.ordered():
            validate_task(task, ws)
            task.task_id = prefix + task.task_id
            task.dependencies = [prefix + key for key in task.dependencies]
            if prior and not task.dependencies:
                task.dependencies = [prior[-1]["task_id"]]
            prior.append(task.model_dump())
        combined = Plan.model_validate({"tasks": prior})
        if index + 1 == len(self._sections(project)):
            self._gate(
                project, "plan", self._plan_fingerprint(project, combined), {"TASKS.json": prior}
            )
        else:
            project.section_index += 1
            self.store.checkpoint(
                project, "planned_section", {"index": index}, {"TASKS.json": prior}
            )

    def _plan_fingerprint(self, project: Project, plan: Plan) -> dict[str, Any]:
        return {
            "tasks": plan.model_dump(),
            "source": self.store.artifact(project.id, "source"),
            "architecture": self.store.artifact(project.id, "architecture.json"),
            "security": self.settings.security.model_dump(),
            "agents": self.settings.agents.model_dump(),
        }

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
            "repair": self._get(project, f"{key}-validation.json", []),
            "review": self._get(project, f"{key}-review.json", {}),
            "evaluations": {
                role: self._get(project, f"{key}-{role}.json", {})
                for role in EVALUATORS[: project.eval_index]
            },
            "approvals": {"prd": True, "plan": True, "checkpoint": False},
        }

    async def _task_step(self, project: Project, ws: Workspace) -> None:
        tasks = self._task_plan(project)
        task = tasks[project.task_index]
        validate_task(task, ws)
        stage = project.stage
        if stage in TEST_STAGES:
            await self._mutate(project, task, ws)
        elif stage in {"red", "validation"}:
            self._validate(project, task, ws)
        elif stage == "review":
            evidence = self._evidence(project, task, ws)
            result = await self._invoke(
                project, ws, "reviewer", "Independently review the task.", evidence, task
            )
            if result:
                self.store.checkpoint(
                    project, "review", artifacts={f"{task.task_id}-review.json": result.payload}
                )
                if blocked(Review.model_validate(result.payload)):
                    raise FactoryError("Independent review reported blocking findings")
                self._move(project, "evaluation")
        elif stage == "evaluation":
            await self._evaluate(project, task, ws)
        elif stage == "checkpoint":
            self._commit(project, task, tasks, ws)
        else:
            raise FactoryError("Unknown workflow stage")

    async def _mutate(self, project: Project, task: AgentTask, ws: Workspace) -> None:
        stage = project.stage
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

    def _validate(self, project: Project, task: AgentTask, ws: Workspace) -> None:
        red = project.stage == "red"
        results: list[Validation] = []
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
            for command in task.validation_commands:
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
        key = f"{task.task_id}-{project.stage}.json"
        record = {key: [result.model_dump() for result in results]}
        self.store.checkpoint(project, "validation_recorded", {"task": task.task_id}, record)
        if red:
            test_paths = self.store.artifact(project.id, f"{task.task_id}-testing-paths.json")
            if not all(
                not item.timed_out
                and item.exit_code == profiles[tuple(item.command)].red_exit_code
                and any(f"FAILED {path}::" in item.stdout for path in test_paths)
                for item in results
            ):
                raise FactoryError(
                    "Required red evidence must show an assertion failure in a new test"
                )
            self._move(project, "validation" if project.test_replay else "coding")
            return
        if all(item.passed for item in results):
            self._move(project, "review")
        elif project.repairs < min(task.retry_limit, self.settings.router.routing.max_retries):
            project.repairs += 1
            self._move(project, "debugging")
        else:
            raise FactoryError("Mandatory validation failed after bounded repairs")

    async def _evaluate(self, project: Project, task: AgentTask, ws: Workspace) -> None:
        role = EVALUATORS[project.eval_index]
        evidence = self._evidence(project, task, ws)
        objective = (
            "Evaluate readiness before the human checkpoint. Checkpoint approval is expected "
            "only after evaluation. Identify actual gaps and report verified requirement IDs."
        )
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
        record = {f"{task.task_id}-{role}.json": result.payload}
        self.store.checkpoint(project, "evaluated", {"role": role, "task": task.task_id}, record)
        covered = set(evaluation.covered_requirements)
        required = set(task.requirement_ids)
        if (
            blocked(evaluation)
            or covered - required
            or (role in {"functional_evaluator", "final_evaluator"} and covered != required)
        ):
            raise FactoryError(f"{role} reported a blocking result or incomplete traceability")
        if role == "final_evaluator":
            project.stage = "checkpoint"
            self._gate(project, "checkpoint", self._checkpoint_value(project, task))
        else:
            project.eval_index += 1
            self._move(project, "evaluation")

    def _checkpoint_value(self, project: Project, task: AgentTask) -> dict[str, Any]:
        value = {
            "task": task.task_id,
            "inventory": project.inventory,
            "head": project.head,
            "validation": self.store.artifact(project.id, f"{task.task_id}-validation.json"),
            "review": self.store.artifact(project.id, f"{task.task_id}-review.json"),
            "final": self.store.artifact(project.id, f"{task.task_id}-final_evaluator.json"),
            "evaluation": [
                self.store.artifact(project.id, f"{task.task_id}-{role}.json")
                for role in EVALUATORS[:-1]
            ],
        }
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
        project.head = commit
        project.baseline = project.inventory.copy()
        project.task_index += 1
        project.repairs = 0
        project.test_replay = 0
        project.eval_index = 0
        if project.task_index == len(tasks):
            project.status = "complete"
        self._move(
            project,
            "testing" if project.status == "ready" else "checkpoint",
            {f"{task.task_id}-checkpoint.json": {"commit": commit}},
        )
