# Environment verification

Observed on the implementation host on November 28, 2026.

| Check | Observation |
| --- | --- |
| Python | 3.14.4, within the supported 3.12+ range |
| Git | 2.53.0.windows.2 |
| CPU and RAM | 12 logical processors and approximately 31.1 GiB RAM |
| GPU | NVIDIA GeForce RTX 3080 with 10,240 MiB VRAM |
| Docker | CLI 29.9.2. Docker Desktop started successfully, and the Linux daemon built the Python 3.12 runner image and executed the synthetic workflow. |
| Local inference | LM Studio at 127.0.0.1:1234 refused the connection. Model ID, quantization, usable context, memory fit and inference performance remain unverified. |
| Claude | Messages API request/response tested with a transport fixture. Live credentials and a model ID were unavailable. |
| Codex | Installed CLI exposes noninteractive execution and structured output. The bootstrap uses the OpenAI Responses API to set hard response token caps and avoid granting the provider a shell. The Responses interface was tested with a transport fixture. Live credentials and a model ID were unavailable. |
| Skills | Six upstream pins, licenses and file hashes verified locally. The historical PRD skills come from the last revision before their removal and include the upstream MIT license. |

The bootstrap installed as an editable package. Verification used LangGraph 1.2.24, Pydantic 2.14.4, PyYAML 6.0.4, HTTPX 0.29.0, pypdf 6.10.2, pytest 9.0.3, Ruff 0.17.6 and mypy 2.4.1.

Set the actual loaded model ID and verified context limit before running local jobs. The observed VRAM does not establish how much of any specific quantization can be offloaded or how fast it runs. Use `factory doctor --benchmark-local` to collect a structured generation sample and model metadata from the running endpoint.

Adapter request formats follow the upstream [LM Studio structured output reference](https://lmstudio.ai/docs/developer/openai-compat/structured-output), [Claude structured output reference](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) and [OpenAI Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create). The workflow uses the [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api).

## Standalone product handoff

From the trusted operator process, use `factory.handoff.export_product_handoff` with the completed project ID, its matching `ReleaseApproval`, and a new output directory outside the candidate, factory runtime, and state directories. Pass the product's committed runtime files, dependency declarations, and any installer files in `artifacts`. Supply the product's `install` and `run` commands as argument tuples. Use an empty installation tuple for products that run directly from the delivered files.

The destination contains the selected files and `DELIVERY.json`, which records the approved Git revision, file SHA-256 hashes, and installation and run commands in argument order. Run both commands from the directory containing `DELIVERY.json`. If installation puts the product in another directory, include its path in the run command. The representative Python CLI is verified with site packages disabled after installation to a separate directory.

The exporter writes a local bundle and records the existing release verification receipt. The operator retains control of installation, execution, and publication.
