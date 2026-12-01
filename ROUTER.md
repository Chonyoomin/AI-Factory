# Router

The bootstrap selects static effort profiles from this registry. The router applies conservative input sizing, provider context and output limits, concurrency limits and bounded retries. Unknown usage stays unknown. Failures with unknown usage retain their commercial reservation.

```yaml
version: 1
effort_profiles:
  minimal: {max_input_tokens: 2000, max_output_tokens: 1024}
  low: {max_input_tokens: 4000, max_output_tokens: 2048}
  medium: {max_input_tokens: 8000, max_output_tokens: 4096}
  high: {max_input_tokens: 16000, max_output_tokens: 8192}
  maximum: {max_input_tokens: 32000, max_output_tokens: 16384}
agents:
  intent: medium
  prd: high
  ingestion: medium
  architect: high
  planner: medium
  coder: medium
  tester: medium
  debugger: medium
  documentation: low
  reviewer: high
  integrator: medium
  overseer: high
  execution_evaluator: high
  functional_evaluator: medium
  user_simulator: medium
  bug_detector: medium
  regression_evaluator: medium
  security_evaluator: high
  final_evaluator: high
routing:
  allow_commercial_fallback: false
  max_retries: 3
```
