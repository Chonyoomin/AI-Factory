# Models

Model names are configured through environment variables. Usage-billed API providers require API credentials, an explicit project opt-in and token rates. Rates are denominated in microdollars per token. Set verified model context lengths before use.

With `--subscriptions`, the listed alternatives use native CLI sign-in. Subscription projects need an explicit external-model opt-in and a call allowance. A subscription model value of `default` uses the agent's model assignment below. An explicit subscription model environment value overrides that assignment. Older registries without an agent assignment delegate to the native CLI.

The native CLIs add their own instructions. `managed_input_tokens` reserves context for this overhead. The factory still bounds the payload separately and checks total input usage when it is reported.

```yaml
version: 1
models:
  qwen-local:
    provider: openai_compatible
    endpoint: ${LOCAL_MODEL_ENDPOINT:-http://127.0.0.1:1234/v1}
    model: ${LOCAL_MODEL_ID}
    context_tokens: ${LOCAL_CONTEXT_TOKENS}
    credential_env: LM_STUDIO_API_TOKEN
    concurrency: 1
    reasoning: ${LOCAL_MODEL_REASONING:-none}
  claude:
    provider: anthropic
    model: ${CLAUDE_MODEL_ID}
    context_tokens: ${CLAUDE_CONTEXT_TOKENS}
    credential_env: ANTHROPIC_API_KEY
    input_microusd_per_token: null
    output_microusd_per_token: null
    reasoning: none
  codex:
    provider: codex_adapter
    model: ${CODEX_MODEL_ID}
    context_tokens: ${CODEX_CONTEXT_TOKENS}
    credential_env: OPENAI_API_KEY
    input_microusd_per_token: null
    output_microusd_per_token: null
    reasoning: none
  claude-subscription:
    provider: claude_cli
    model: ${CLAUDE_SUBSCRIPTION_MODEL_ID:-default}
    context_tokens: ${CLAUDE_SUBSCRIPTION_CONTEXT_TOKENS:-32768}
    concurrency: 1
    managed_input_tokens: 2048
    agent_models:
      intent: sonnet
      prd: opus
      ingestion: haiku
      architect: opus
      planner: sonnet
      coder: sonnet
      tester: sonnet
      debugger: sonnet
      documentation: haiku
      reviewer: opus
      integrator: sonnet
      overseer: opus
      execution_evaluator: opus
      functional_evaluator: sonnet
      user_simulator: sonnet
      bug_detector: sonnet
      regression_evaluator: sonnet
      security_evaluator: opus
      final_evaluator: opus
  codex-subscription:
    provider: codex_cli
    model: ${CODEX_SUBSCRIPTION_MODEL_ID:-default}
    context_tokens: ${CODEX_SUBSCRIPTION_CONTEXT_TOKENS:-32768}
    concurrency: 1
    managed_input_tokens: 12000
    agent_models:
      intent: gpt-6.2-sol
      prd: gpt-6.3-astra
      ingestion: gpt-6-luna
      architect: gpt-6.3-astra
      planner: gpt-6.2-sol
      coder: gpt-6.2-sol
      tester: gpt-6.2-sol
      debugger: gpt-6.2-sol
      documentation: gpt-6-luna
      reviewer: gpt-6.3-astra
      integrator: gpt-6.2-sol
      overseer: gpt-6.3-astra
      execution_evaluator: gpt-6.3-astra
      functional_evaluator: gpt-6.2-sol
      user_simulator: gpt-6.2-sol
      bug_detector: gpt-6.2-sol
      regression_evaluator: gpt-6.2-sol
      security_evaluator: gpt-6.3-astra
      final_evaluator: gpt-6.3-astra
subscription_alternatives:
  claude: claude-subscription
  codex: codex-subscription
agents:
  intent: claude
  prd: claude
  ingestion: codex
  architect: claude
  planner: codex
  coder: qwen-local
  tester: qwen-local
  debugger: qwen-local
  documentation: qwen-local
  reviewer: codex
  integrator: codex
  overseer: claude
  execution_evaluator: codex
  functional_evaluator: qwen-local
  user_simulator: qwen-local
  bug_detector: qwen-local
  regression_evaluator: qwen-local
  security_evaluator: codex
  final_evaluator: claude
```
