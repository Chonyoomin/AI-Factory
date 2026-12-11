# Bootstrap verification and self-development readiness

The bootstrap implementation is available in this repository. The original PDFs are in `PRD/`. The workflow accepts the factory PRD as its primary input and the bootstrap PRD as a reference.

## Verification

The synthetic CLI benchmark drives approvals, persistent state recovery, two dependent tasks, red and green behavioral runs, independent review, an actual CLI interaction, a bounded repair, and Git checkpoints. Its agents use a scripted inference fixture. With `FACTORY_TEST_DOCKER=1`, the benchmark uses the production Docker runner for every candidate test and CLI call.

The Docker-enabled suite passed all 11 tests. Ruff lint and formatting checks and mypy also passed. Python 3.14 emitted a deprecation warning from the transitive LangSmith dependency.

| Acceptance area | Evidence |
| --- | --- |
| 19 agents and six skills | Registry, output schema, individual prompt, and vendor integrity checks |
| Configurable routing | Environment model IDs, swappable aliases, effort limits, fixed endpoint policies and commercial budget tests |
| Provider interfaces | HTTP transport tests for LM Studio, Claude and the Codex Responses adapter |
| Task cycle and persistence | Synthetic multi-task integration test with human answers, approvals, workflow recreation and Git history |
| Scope and validation | Traversal and link rejection, role-specific test protection, exact command allowlists and dependency cycle tests. The Docker test checks a network-disabled, read-only mount with an unprivileged user and no host credentials, Git control files or Docker socket. |
| PRD handoff | Both unchanged PDFs are in the PRD folder and parse to page-linked inputs. A live PRD 2 plan has not been generated or approved. |

## Handoff

Live readiness remains pending. The local model endpoint and commercial model settings were unavailable. A complete provider-backed run, local model benchmark and independent approval are required before a verified freeze and handoff.

The handoff command prepares three sibling directories from a clean, committed bootstrap and completed live benchmark.

- `factory-bootstrap/` contains the archived revision and its file manifest.
- `factory-development/` is a separate candidate Git worktree and branch.
- `factory-candidate-runtime/` contains dedicated SQLite state. Candidate software commands use disposable Docker snapshots.

After a successful handoff, run the frozen checkout with its own config root and candidate state. Use `factory plan factory-v1` to validate and plan the factory PRD through the approval gates. Promotion and rollback are part of the follow-on factory lifecycle. Candidate source edits never change the running checkout or authorize promotion.

The bootstrap’s trust boundary is the local operator and the registered Git metadata. The operator configures the trusted runner image and exact command vectors. Commercial egress is opt-in per project. Docker evidence is required for the live readiness gate.

## Release evidence

The last Git checkpoint records `RELEASE_CANDIDATE.json` for a candidate project. The manifest identifies the commit and fingerprints the deterministic validation, independent review, observed functionality, and final evaluator recommendation. The workflow must finish before the bootstrap accepts the handoff.

The trusted operator can call `Workflow.handoff_release` with the completed workflow and an explicit `ReleaseApproval` tied to the candidate commit and the manifest fingerprint. It rechecks the current checkout, Git checkpoint approval, revision-bound verdicts, exact validation commands, and approved Docker image before returning the verified manifest. A successful check records a `RELEASE_HANDOFF.json` receipt tied to that approval. The operator's deployment process can use the recorded commit for activation.

## Approved intake and bootstrap compatibility

Document, prompt, and document-plus-supplement intake share the PRD approval, planning, evaluation, and checkpoint gates. A material supplement produces a proposed revision for approval. The ingestion record retains the original inputs and the exact approved revision.

The bootstrap handoff records the frozen baseline identity when it creates a candidate. Release verification compares the registry, adapter contracts, and pinned skills with that baseline and records `BOOTSTRAP_COMPATIBILITY.json` with both revisions and the manifest digest. A missing or changed declared baseline blocks this verification.

## Paired Caveman benchmark

Run `Agent.benchmark_caveman` for an approved coding or debugging task with a fixed model and a common quality assessor. It produces proposal-only responses in two runs with the same task, workspace and rubric. The report records provider-reported input and output tokens, signed token savings, and the quality checks for both runs.

Use fixture runs to exercise report arithmetic. Use provider-tagged reports for measured results. The project store retains the report with the task, workspace fingerprint and pinned skill revision.
