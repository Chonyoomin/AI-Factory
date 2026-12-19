import argparse
import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from factory import __version__
from factory.config import ConfigurationRegistry, FactoryError, env_value
from factory.doctor import doctor
from factory.handoff import prepare_handoff
from factory.optimizer import (
    optimize_factory,
    profile_execution,
    record_optimization,
    record_regression_test,
    review_optimization,
)
from factory.orchestration import Workflow
from factory.persistence import Store
from factory.models import dispatch_model_id
from factory.subscription_profiles import NATIVE_EFFORT
from factory.schemas import Approval
from factory.skills import Skills


def defaults() -> tuple[Path, Path]:
    checkout = Path(__file__).resolve().parents[2]
    if not (checkout / "MODELS.md").is_file():
        checkout = Path.cwd()
    root = Path(os.getenv("FACTORY_CONFIG_ROOT", str(checkout)))
    state = Path(os.getenv("FACTORY_STATE", str(root / ".factory")))
    return root, state


def project_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("id")
    workspace = parser.add_mutually_exclusive_group(required=True)
    workspace.add_argument("--workspace", type=Path, help="Use an explicit Git workspace")
    workspace.add_argument("--project-folder", metavar="NAME", help="Use a sibling Projects/NAME checkout")
    parser.add_argument("--reference-prd", type=Path, action="append", default=[])
    parser.add_argument("--external-models", action="store_true")
    parser.add_argument("--budget-microusd", type=int, default=0)
    parser.add_argument("--subscription-call-limit", type=int, default=0)


def handoff_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--verified-project", required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--external-models", action="store_true")
    parser.add_argument("--budget-microusd", type=int, default=0)
    parser.add_argument("--subscription-call-limit", type=int, default=0)


def parser() -> argparse.ArgumentParser:
    root, state = defaults()
    cli = argparse.ArgumentParser(prog="factory", description="AI Software Factory bootstrap")
    cli.add_argument("--version", action="version", version=f"factory {__version__}")
    cli.add_argument("--config-root", type=Path, default=root)
    cli.add_argument("--state", type=Path, default=state)
    cli.add_argument("--subscriptions", action="store_true", help="Use the signed-in provider CLIs")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    configuration = commands.add_parser("config").add_subparsers(dest="action", required=True)
    configuration.add_parser("reload")
    configuration.add_parser("status")
    report = commands.add_parser("doctor")
    report.add_argument("--probe", action="store_true")
    report.add_argument("--benchmark-local", action="store_true")
    report.add_argument("--benchmark-subscriptions", action="store_true")
    for name in ("agents", "models", "skills"):
        commands.add_parser(name).add_subparsers(required=True).add_parser("list")
    projects = commands.add_parser("project").add_subparsers(dest="action", required=True)
    project_flags(projects.add_parser("register"))
    create = projects.add_parser("create")
    project_flags(create)
    choice = create.add_mutually_exclusive_group(required=True)
    choice.add_argument("--prd", type=Path)
    choice.add_argument("--prompt")
    create.add_argument("--supplement")
    attach = projects.add_parser("attach")
    attach.add_argument("id")
    attach.add_argument("--prd", type=Path, required=True)
    attach.add_argument("--reference-prd", type=Path, action="append", default=[])
    run_agent = commands.add_parser("agent").add_subparsers(required=True).add_parser("run")
    run_agent.add_argument("id")
    run_agent.add_argument("agent")
    run_agent.add_argument(
        "--objective", default="Read the inputs and return the configured role result."
    )
    run_agent.add_argument("--input", type=Path, action="append", default=[])
    for name in ("plan", "run", "status", "pause", "resume", "cancel", "report"):
        commands.add_parser(name).add_argument("id")
    approve = commands.add_parser("approve")
    approve.add_argument("id")
    approve.add_argument("--gate", choices=["prd", "plan", "checkpoint"], required=True)
    approve.add_argument("--fingerprint", required=True)
    approve.add_argument("--actor", required=True)
    approve.add_argument("--reject", action="store_true")
    answer = commands.add_parser("answer")
    answer.add_argument("id")
    answer.add_argument("text")
    retest = commands.add_parser("retest")
    retest.add_argument("id")
    retest.add_argument("--reason", required=True)
    artifact = commands.add_parser("artifact")
    artifact.add_argument("id")
    artifact.add_argument("name")
    handoff_flags(commands.add_parser("handoff"))
    self_commands = commands.add_parser("self").add_subparsers(dest="action", required=True)
    handoff_flags(self_commands.add_parser("plan"))
    optimization = self_commands.add_parser("optimize", help="Measure factory performance and propose improvements")
    optimization.add_argument("--rows", type=int, default=20_000)
    optimization.add_argument("--repeats", type=int, default=7)
    optimization.add_argument("--target", type=float, default=100)
    optimization.add_argument("--project", help="Record the optimization in a matching candidate project")
    optimization.add_argument("--profile-project", help="Include a project’s measured runtime latency")
    optimization_review = self_commands.add_parser("optimize-review")
    optimization_review.add_argument("id")
    optimization_review.add_argument("report")
    optimization_review.add_argument("--task", required=True)
    optimization_review.add_argument("--actor", required=True)
    regression = self_commands.add_parser("regression-test", help="Generate a test from a reproduced defect")
    regression.add_argument("id")
    regression.add_argument("evidence")
    regression.add_argument("--module", required=True)
    regression.add_argument("--function", required=True)
    return cli


async def dispatch(args: argparse.Namespace) -> Any:
    command = args.command
    registry = ConfigurationRegistry(args.config_root, args.state, subscriptions=args.subscriptions)
    if command == "config":
        if args.action == "status":
            return registry.status()
        result = registry.reload()
        if result["status"] == "rejected":
            return {**result, "status": "blocked", "reload_status": "rejected"}
        return result
    if command == "doctor":
        diagnostic = registry.diagnose()
        if not diagnostic["valid"]:
            return {"status": "blocked", "configuration": diagnostic}
    settings = registry.active()
    if command == "doctor":
        if args.benchmark_subscriptions and not args.subscriptions:
            raise FactoryError("Select --subscriptions to benchmark the subscription adapters")
        report = await doctor(
            settings,
            probe=args.probe or args.benchmark_local or args.benchmark_subscriptions,
            benchmark_local=args.benchmark_local,
            benchmark_subscriptions=args.benchmark_subscriptions,
        )
        return {**report, "configuration": diagnostic}
    if command == "agents":
        return {
            name: spec.model_dump()
            | {
                "model": settings.models.agents[name],
                "effort": settings.router.agents[name],
                "subscription_models": {
                    key: {"model": dispatch_model_id(model, name),
                          "effort": NATIVE_EFFORT[settings.router.agents[name]]}
                    for key, model in settings.models.models.items() if model.subscription
                },
                "skills": skills,
            }
            for name, spec in settings.agents.agents.items()
            for skills in [Skills(settings).assigned(name)]
        }
    if command == "models":
        return {
            name: spec.model_dump()
            | {
                "resolved_model": env_value(spec.model),
                "resolved_context_tokens": env_value(spec.context_tokens),
                "credential_set": bool(spec.credential_env and os.getenv(spec.credential_env)),
            }
            for name, spec in settings.models.models.items()
        }
    if command == "skills":
        Skills(settings).verify()
        return {name: spec.model_dump() for name, spec in settings.skills.skills.items()}
    store = Store(args.state)
    if command == "init":
        return {"state": str(store.db), "config_root": str(settings.root)}
    if command == "handoff" or (command == "self" and args.action == "plan"):
        return await prepare_handoff(
            settings,
            store,
            args.verified_project,
            args.base,
            external_models=args.external_models,
            budget_microusd=args.budget_microusd,
            subscription_call_limit=args.subscription_call_limit,
        )
    workflow = Workflow(settings, store)
    if command == "self" and args.action == "optimize":
        if args.project and args.profile_project and args.project != args.profile_project:
            raise FactoryError("Recording and profiling must use the same project")
        if args.project:
            return record_optimization(workflow, args.project, rows=args.rows, repeats=args.repeats,
                                       target=args.target, profile=True)
        report = optimize_factory(Path(__file__).resolve().parents[2], rows=args.rows,
                                  repeats=args.repeats, target=args.target)
        if args.profile_project:
            store.get(args.profile_project)
            report["runtime_profile"] = profile_execution(store.records(args.profile_project))
        return report
    if command == "self" and args.action == "optimize-review":
        return await review_optimization(workflow, args.id, args.report, task_id=args.task, actor=args.actor)
    if command == "self" and args.action == "regression-test":
        return record_regression_test(workflow, args.id, args.evidence,
                                      module=args.module, function=args.function)
    if command == "project":
        if args.action == "attach":
            return workflow.attach(args.id, args.prd, args.reference_prd).model_dump()
        workspace = (args.workspace if args.project_folder is None
                     else settings.project_workspace(args.project_folder))
        return workflow.register(
            args.id,
            workspace,
            prd=getattr(args, "prd", None),
            prompt=getattr(args, "prompt", None),
            supplement=getattr(args, "supplement", None),
            references=args.reference_prd,
            external_models=args.external_models,
            budget_microusd=args.budget_microusd,
            subscription_call_limit=args.subscription_call_limit,
        ).model_dump()
    if command == "agent":
        return await workflow.standalone(args.id, args.agent, args.objective, args.input)
    if command in {"plan", "run"}:
        return (await workflow.run(args.id, planning_only=command == "plan")).model_dump()
    if command == "status":
        return store.get(args.id).model_dump()
    if command in {"pause", "cancel", "resume"}:
        project = workflow.set_status(args.id, command)
        if command == "resume" and project.status == "ready":
            project = await workflow.run(args.id)
        return project.model_dump()
    if command == "approve":
        return workflow.approve(
            args.id,
            Approval(
                gate=args.gate,
                fingerprint=args.fingerprint,
                actor=args.actor,
                approved=not args.reject,
            ),
        ).model_dump()
    if command == "answer":
        return workflow.answer(args.id, args.text).model_dump()
    if command == "retest":
        return workflow.retry_tests(args.id, args.reason).model_dump()
    if command == "artifact":
        if args.name.startswith("_"):
            raise FactoryError("Internal journals are reserved")
        return store.artifact(args.id, args.name)
    project = store.get(args.id)
    return {
        "project": project.model_dump(),
        "artifacts": [name for name in store.artifact_names(args.id) if not name.startswith("_")],
        "commercial_accounted_microusd": store.spent(args.id),
        "subscription_calls": store.subscription_calls(args.id),
        "execution": [item.model_dump() for item in store.records(args.id)],
    }


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        result = asyncio.run(dispatch(args))
    except FactoryError as exc:
        print(f"factory: {exc}", file=sys.stderr)
        return 1
    except ValidationError as exc:
        locations = ", ".join(
            ".".join(map(str, error["loc"])) for error in exc.errors(include_input=False)[:8]
        )
        print(f"factory: invalid configuration or input ({locations})", file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error, yaml.YAMLError) as exc:
        print(f"factory: {type(exc).__name__} while loading local inputs or state", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 1 if isinstance(result, dict) and result.get("status") == "blocked" else 0
