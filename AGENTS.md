# Agents

The bootstrap uses this registry to load each model agent’s instructions and enforce its tool permissions. The orchestrator owns approvals, Git checkpoints and workflow transitions. After the final approved checkpoint, it can invoke the deterministic GitHub push agent using the operator policy in [GITHUB_PUSH.md](GITHUB_PUSH.md).

```yaml
version: 1
agents:
  intent:
    responsibility: "Interpret user intent and resolve consequential ambiguity."
    prompt: prompts/intent.md
    output: intent
    context: [source, answers]
    tools: [load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  prd:
    responsibility: "Generate or validate a PRD."
    prompt: prompts/prd.md
    output: prd
    context: [source, reference, intent, answers]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  ingestion:
    responsibility: "Convert approved requirements into vertical issues."
    prompt: prompts/ingestion.md
    output: ingestion
    context: [source, answers]
    tools: [load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  architect:
    responsibility: "Design architecture and evaluate module boundaries."
    prompt: prompts/architect.md
    output: architecture
    context: [requirements, workspace, answers]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  planner:
    responsibility: "Turn approved issues into ordered, executable tasks."
    prompt: prompts/planner.md
    output: plan
    context: [requirements, architecture, commands, workspace, answers]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  coder:
    responsibility: "Implement approved source changes."
    prompt: prompts/coder.md
    output: implementation
    context: [workspace, red, repair, task, tools]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact, create_file, apply_patch, execute_command, run_tests]
    timeout_seconds: 120
    retries: 2
    escalation: human
  tester:
    responsibility: "Build behavioral tests for approved acceptance criteria."
    prompt: prompts/tester.md
    output: implementation
    context: [workspace, task, tools]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact, create_file, apply_patch, run_tests]
    timeout_seconds: 120
    retries: 2
    escalation: human
  debugger:
    responsibility: "Diagnose a failed validation and fix the source."
    prompt: prompts/debugger.md
    output: implementation
    context: [workspace, repair, red, task, tools]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact, create_file, apply_patch, run_tests]
    timeout_seconds: 120
    retries: 2
    escalation: human
  documentation:
    responsibility: "Document verified project behavior."
    prompt: prompts/documentation.md
    output: documentation
    context: [validation, task, workspace]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact, create_file, apply_patch, store_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  reviewer:
    responsibility: "Independently review changes and mandatory validation."
    prompt: prompts/reviewer.md
    output: review
    context: [changes, validation, red, task, tools]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  integrator:
    responsibility: "Verify cross-component interfaces."
    prompt: prompts/integrator.md
    output: review
    context: [changes, validation, architecture, task, tools]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  overseer:
    responsibility: "Assess progress, repeated failure and architecture risks."
    prompt: prompts/overseer.md
    output: review
    context: [repair, validation, architecture, task]
    tools: [load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  execution_evaluator:
    responsibility: "Audit workflow compliance and authorization evidence."
    prompt: prompts/execution_evaluator.md
    output: evaluation
    context: [validation, red, review, task, approvals]
    tools: [load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  functional_evaluator:
    responsibility: "Evaluate tested functionality against requirements."
    prompt: prompts/functional_evaluator.md
    output: evaluation
    context: [validation, task, tools]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact, run_tests]
    timeout_seconds: 120
    retries: 2
    escalation: human
  user_simulator:
    responsibility: "Operate an authorized public CLI and assess usability."
    prompt: prompts/user_simulator.md
    output: evaluation
    context: [commands, validation, task, tools]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact, launch_application]
    timeout_seconds: 120
    retries: 2
    escalation: human
  bug_detector:
    responsibility: "Identify behavior defects in the candidate."
    prompt: prompts/bug_detector.md
    output: evaluation
    context: [changes, validation, task, tools]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  regression_evaluator:
    responsibility: "Assess regression evidence for accepted work."
    prompt: prompts/regression_evaluator.md
    output: evaluation
    context: [validation, task, tools]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact, run_tests]
    timeout_seconds: 120
    retries: 2
    escalation: human
  security_evaluator:
    responsibility: "Perform defensive review of candidate isolation and permissions."
    prompt: prompts/security_evaluator.md
    output: evaluation
    context: [changes, validation, task, approvals]
    tools: [read_file, list_directory, search_files, search_symbols, git_status, git_diff, load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
  final_evaluator:
    responsibility: "Assess readiness using independent evidence."
    prompt: prompts/final_evaluator.md
    output: evaluation
    context: [validation, review, evaluations, task, approvals]
    tools: [load_artifact]
    timeout_seconds: 120
    retries: 2
    escalation: human
```
