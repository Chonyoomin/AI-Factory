# AI Software Factory bootstrap

Bootstrap v0.1 is a supervised Python CLI for turning an approved PRD into scoped tasks, then recording test, review, evaluation and approval evidence before committing changes to a registered Git workspace.

Maintained by [@Chonyoomin](https://github.com/Chonyoomin).

- [Environment verification](docs/environment.md)
- [Bootstrap evaluation and handoff readiness](docs/readiness.md)

## Install

Use Python 3.12 or later, Git and a Linux Docker daemon. Run these commands from the repository root in an activated virtual environment.

```sh
python -m pip install -e ".[dev]"
docker build -t ai-factory-runner:0.1 docker
factory init
factory doctor --benchmark-local
```

Set the model IDs and supported context lengths in the shell using the variable names in [.env.example](.env.example). For LM Studio, load the configured local model and serve its OpenAI-compatible API on `http://127.0.0.1:1234/v1`. The configured model must support JSON Schema output. The benchmark probes local discovery, structured generation, timing, and model metadata when LM Studio supplies it.

Claude uses the Anthropic Messages API. Codex uses a compatible Codex model through the OpenAI Responses API. Set their API credentials independently. Configure their published token prices in [MODELS.md](MODELS.md) in microdollars per token, rounding fractional rates up. A commercial model can run only for a project registered with `--external-models` and a sufficient `--budget-microusd`. You can change an agent’s model alias in the registry. Start another CLI invocation for the new mapping to take effect.

The provider calls use structured outputs and the factory mediates tool requests. Provider-native tools are disabled. Enable optional reasoning controls only after confirming your configured model supports them. The default reasoning setting reports unsupported effort controls and still enforces the token limits in [ROUTER.md](ROUTER.md).

## Use existing subscriptions

Sign in to the official Codex and Claude Code CLIs on the machine running the factory. The `--subscriptions` profile routes supervisory roles through those CLIs and keeps coding on local Qwen. For Ollama, set `LOCAL_MODEL_ENDPOINT` to `http://127.0.0.1:11434/v1` and set `LOCAL_MODEL_REASONING` to `ollama_disabled` if your model supports disabling thinking.

```sh
codex login
claude auth login --claudeai
factory --subscriptions doctor --benchmark-subscriptions
factory --subscriptions project create demo --workspace PATH --prd PATH_TO_SPEC --external-models --subscription-call-limit CALL_LIMIT
factory --subscriptions plan demo
```

The doctor command checks both sign-ins and sends one synthetic prompt per active subscription adapter. Add `--subscriptions` when resuming or handing off a project created with this profile. The project allowance counts CLI invocations, including failed attempts. The providers enforce account limits. The factory supplies no API keys to these CLI processes and disables usage-billed API fallback in subscription mode.

Each CLI starts in an empty temporary directory with its local command, file, and network tools restricted. Review, workspace changes, Git checkpoints, and human approvals remain controlled by the factory. Claude Code accepts an output-token setting. Codex CLI reports generated usage after the turn and the factory discards responses over the configured output limit.

## Run a project

Register a clean Git workspace outside this repository and its runtime state. Use a dedicated branch and keep it available to the same operator while a project runs. Exact command vectors and permitted source and test scopes are defined in [configs/security.yaml](configs/security.yaml). The supplied image supports a small Python CLI and its pytest tests. Configure the allowlist and prepare a trusted image before registering a project with additional dependencies.

```sh
factory project create demo --workspace PATH --prd PATH_TO_SPEC --external-models --budget-microusd BUDGET
factory plan demo
factory artifact demo PRD_VALIDATION.json
factory status demo
factory approve demo --gate prd --fingerprint FINGERPRINT --actor NAME
factory plan demo
factory artifact demo TASKS.json
factory approve demo --gate plan --fingerprint FINGERPRINT --actor NAME
factory run demo
factory report demo
factory approve demo --gate checkpoint --fingerprint FINGERPRINT --actor NAME
factory run demo
```

Use the active gate and fingerprint printed by `factory status`. Use `factory answer demo "ANSWER"` for a question checkpoint, then continue with `factory plan demo` or `factory run demo`. The CLI can also register a workspace before a PRD is ready with `factory project register`, attach a PRD with `factory project attach`, or begin with `factory project create --prompt`. SQLite stores artifacts, usage accounting and progress. Use `--state PATH` or `FACTORY_STATE` to select another state directory. Run `factory --help` for the remaining operations.

Agent edits require an approved task and authorized paths. The runner uses bounded, disposable Docker containers with a read-only source snapshot and network disabled. Tester changes precede coding and a failed behavioral test must appear in the red run. The coder and debugger cannot write to test paths. Mandatory green validation, independent findings and the human checkpoint gate all apply before Git records a task.

To publish after the final approved checkpoint, run `factory run PROJECT --publish-github OWNER/REPOSITORY` from a registered candidate branch. The push agent verifies GitHub `origin`, checks whether the branch can merge cleanly with `main`, and screens outgoing history using [GITHUB_PUSH.md](GITHUB_PUSH.md). `factory report PROJECT` includes the push result, merge conflict status, and GitHub comparison link.

For a blocked first task on an empty baseline, `factory retest demo --reason "CORRECTION"` can return the task to the tester when an assertion contradicts the approved criteria. The factory records the reason and replays red with only the corrected tests before validating the candidate again.

## Read the factory PRD

Supply your own requirements documents as read-only inputs through an existing registration. Use the ignored `PRD/` directory for private copies.

```sh
factory agent run PROJECT_ID prd --input PRD/PRD-01-BOOTSTRAP.pdf --input PRD/PRD-02-FACTORY.pdf
factory artifact PROJECT_ID standalone-prd.json
```

To plan the factory build, use the factory PRD as the primary input and the bootstrap PRD as a reference. For the gated `factory handoff` command, place the two inputs at the paths shown above. Once a live benchmark, provider checks and a verified Git revision are available, the command prepares a separate bootstrap snapshot, candidate Git worktree and candidate runtime state. It copies the PRDs into the private runtime snapshot without adding them to Git. See the [readiness report](docs/readiness.md) for the current verification status.
