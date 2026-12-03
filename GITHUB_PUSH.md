# GitHub push agent

Use these publishing commands from the trusted operator checkout.

The orchestrator invokes this deterministic agent after the last human-approved task checkpoint by default. Enable it with `factory run PROJECT --publish-github OWNER/REPOSITORY`. Add `--publish-each-task` to publish after each approved task checkpoint. The repository must be the project's `origin` on GitHub. The agent checks the separate candidate branch against live `main`, pushes the approved commit to the candidate branch and records a comparison link. Merging the private candidate requires a separate GitHub action.

The report records the target commit and reports `conflict_free`, `conflicts`, or `already_in_target`. A conflict can be reviewed on the published branch. The check uses Git's merge engine. GitHub still enforces branch protection, reviews, and status checks when the branch is submitted for merge.

The split-repository publisher scans the public snapshot of each approved checkpoint and publishes it on a separate public branch. It then fast-forwards public `main` if the branch can merge cleanly and the base has stayed current. Only paths selected by the trusted public file list can be exported.

The agent reads this policy from the trusted bootstrap configuration, never from the candidate worktree. It checks each outgoing commit, including files removed by later commits, and rejects ignored paths, credentials, private markers, unsupported Git entries, and binaries without a reviewed hash. Git ignore rules keep local artifacts out of routine staging. Forced staging still triggers the publishing check.

Keep private requirements under the ignored `PRD/` directory. The policy blocks that directory and `PRD-*.pdf` files even if an operator approves a binary hash. The guard also blocks email addresses with non-reserved domains in outgoing Git metadata, paths, and file content. The public mirror permits the approved GitHub `noreply` identity only in the snapshot's author field. Private factory checkpoints use a local identity.

Use a private marker on its own line, optionally prefixed with a comment marker. Keep private files under `private/` or a protected directory below. Review binary content separately before adding its exact repository-relative path and SHA-256 to `approved_binaries` in the trusted configuration. Hash approval applies only to that exact content. Built-in credential checks are always active.

```yaml
version: 1
protected_branches: [main, master]
merge_target: main
private_components:
  - .env
  - .env.*
  - .envrc
  - .netrc
  - .npmrc
  - .pypirc
  - .ssh
  - .aws
  - .azure
  - .kube
  - .factory
  - .bootstrap-work
  - .codex
  - .claude
  - .agents
  - .venv
  - .terraform
  - '*.tfstate'
  - '*.tfstate.*'
  - credentials
  - secrets
  - private
  - PRD
  - 'PRD-*.pdf'
  - factory-bootstrap
  - factory-development
  - factory-candidate-runtime
  - id_rsa*
  - id_ed25519*
  - '*.pem'
  - '*.key'
  - '*.p12'
  - '*.pfx'
  - '*.kdbx'
  - '*.sqlite'
  - '*.sqlite-*'
  - '*.sqlite3'
  - '*.sqlite3-*'
  - '*.db'
  - '*.db-*'
  - '*.log'
private_markers: [FACTORY_PRIVATE, INTERNAL_ONLY, DO_NOT_PUBLISH]
approved_binaries: {}
```

If a push is blocked, `factory report PROJECT` includes the publishing result. Resolve the finding and rerun `factory run PROJECT`. Failed publication leaves the approved local checkpoint available. If a secret was committed, deleting it in a later commit will still block the push. Remove the exposure from the outgoing history through the operator's Git workflow.

For a pipeline supervised by a previous frozen bootstrap, run `factory github-push PROJECT --repository OWNER/REPOSITORY --each-task` from the updated operator checkout with the pipeline's existing state directory. This records the cadence and publishes the latest approved checkpoint, if one exists.
