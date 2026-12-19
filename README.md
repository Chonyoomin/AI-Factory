# AI Factory

## What it is

AI Factory is a supervised software generator for Git projects. It turns a product idea or a product requirements document (PRD) into an ordered task plan, then uses specialized AI agents to write tests, implement changes, and review the results. You approve the requirements, the plan, and each Git checkpoint. The CLI records decisions, test results, and reviewer findings in SQLite so you can inspect or resume a run.

## Where to use it

Use AI Factory from your development machine against a separate Git repository. It is suited to starting a small Python project from a specification or making scoped changes to an existing project where you want test evidence before each commit. The supplied Docker runner is set up for Python CLI projects and pytest. For other stacks, prepare a trusted runner image and configure the allowed commands and file paths in [the workspace policy](configs/security.yaml).

## How to use it

### 1. Set up the Factory

Install Python 3.12 or later, Git, and Docker with a Linux engine. From the Factory checkout, create and activate a virtual environment, then run the following commands.

```sh
python -m pip install -e ".[dev]"
docker build -t ai-factory-runner:0.1 docker
factory init
```

Start a local model server that supports structured JSON output and set `LOCAL_MODEL_ENDPOINT`, `LOCAL_MODEL_ID`, and `LOCAL_CONTEXT_TOKENS` in your shell. The default configuration uses local Qwen for coding and testing. This walkthrough uses Claude Code and Codex sign-ins for the roles assigned to those providers. Usage-billed API fallback is disabled in subscription mode. See [environment variables](.env.example) and the [model registry](MODELS.md) for configuration, including the usage-billed API option.

```sh
codex login
claude auth login --claudeai
factory --subscriptions doctor --benchmark-local --benchmark-subscriptions
```

Each agent has a model assignment for both subscriptions and an independent effort profile. Inspect them with `factory --subscriptions agents list`. Set `FACTORY_SUBSCRIPTION_PROVIDER` to `claude` or `codex` to use only that subscription across all agent roles, or leave it at `hybrid` for the default routing. Run `factory --subscriptions config reload` when switching an active configuration.

### 2. Register a project and approve the plan

Use a clean Git checkout outside the Factory checkout and its state directory. Work on a dedicated branch. Replace `../demo` and `../demo-spec.md` with your project and PRD paths. PRDs can be Markdown, plain text, or PDF. To start from an idea, use `--prompt "Describe what to build"` in place of `--prd ../demo-spec.md`. Set the subscription call limit for your run.

```sh
factory --subscriptions project create demo --workspace ../demo --prd ../demo-spec.md --external-models --subscription-call-limit 100
factory --subscriptions plan demo
factory --subscriptions artifact demo PRD_VALIDATION.json
factory --subscriptions status demo
factory --subscriptions approve demo --gate prd --fingerprint PRD_FINGERPRINT --actor "Your Name"
factory --subscriptions plan demo
factory --subscriptions artifact demo TASKS.json
factory --subscriptions status demo
factory --subscriptions approve demo --gate plan --fingerprint PLAN_FINGERPRINT --actor "Your Name"
```

Use the `pending_fingerprint` from `status` for the active approval gate. If an agent asks a question, use `factory --subscriptions answer demo "Your answer"`, then rerun `plan` or `run`.

### 3. Run tasks and approve checkpoints

```sh
factory --subscriptions run demo
factory --subscriptions report demo
factory --subscriptions status demo
factory --subscriptions approve demo --gate checkpoint --fingerprint CHECKPOINT_FINGERPRINT --actor "Your Name"
factory --subscriptions run demo
```

Repeat at each checkpoint until the project is complete. Use `factory --subscriptions pause demo` and `factory --subscriptions resume demo` to stop and pick up a run. Keep the same billing profile and state directory when resuming. Use `factory --help` to see all commands.

GitHub publishing is optional. Add `--publish-github OWNER/REPO` to `run` to publish the final approved checkpoint, or add `--publish-each-task` to publish after each approved task. The repository must match the project's GitHub `origin`. The configured split-repository setup can also publish an allowlisted snapshot to public `main` after the merge and base checks. Keep private PRDs and credentials out of public exports. See the [publishing policy](GITHUB_PUSH.md).

## Configuration documents

- [AGENTS.md](AGENTS.md) defines agent responsibilities and tool permissions.
- [MODELS.md](MODELS.md) defines model assignments and provider settings.
- [ROUTER.md](ROUTER.md) defines effort profiles and resource allocation.
- [SKILLS.md](SKILLS.md) defines skill assignments.
- [EVALUATION.md](EVALUATION.md) defines evaluation gates.

## Self-optimization

Measure factory performance with `factory self optimize`. Factory checkpoints record runtime timing, and the workflow uses reviewed findings to propose scoped improvements and regression tests. See the [self-optimization guide](docs/self-optimization.md).

## Pipeline flow

### Requirements and planning

```mermaid
flowchart TD
    IDEA[Product idea] --> INTENT[Clarify intent and draft a PRD]
    PRD[Existing PRD] --> VALIDATE[Validate the PRD]
    INTENT --> VALIDATE
    VALIDATE --> PRD_GATE{Human approves PRD}
    PRD_GATE --> INGEST[Break requirements into issues]
    INGEST --> ARCH[Design the architecture]
    ARCH --> PLAN[Sequence tasks with acceptance criteria]
    PLAN --> PLAN_GATE{Human approves plan}
    PLAN_GATE --> TASK[Run the first task]
```

### Task delivery and publishing

```mermaid
flowchart TD
    START[Approved task] --> TESTER[Tester writes behavioral tests]
    TESTER --> RED{New test fails as expected in Docker}
    RED -->|Yes| CODER[Coder implements the change]
    RED -->|No| STOP[Stop for operator review]
    CODER --> GREEN{Mandatory Docker tests pass}
    GREEN -->|Retry available| DEBUG[Debugger revises the code]
    DEBUG --> GREEN
    GREEN -->|Retries exhausted| STOP
    GREEN -->|Pass| REVIEW[Independent code review]
    REVIEW -->|Pass| EVAL[Independent evaluation]
    REVIEW -->|Blocking finding| STOP
    EVAL -->|Pass| APPROVE{Human approves checkpoint}
    EVAL -->|Blocking finding| STOP
    APPROVE --> COMMIT[Commit to the registered Git branch]
    COMMIT -->|More tasks| START
    COMMIT -->|Last task| DONE[Project complete]
    COMMIT -. Optional publishing .-> PUSH[Scan outgoing changes and push the candidate branch]
    PUSH -. Configured public mirror .-> PUBLIC[Scan the allowlisted snapshot and merge it to public main if checks pass]
```
