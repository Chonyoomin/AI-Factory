import asyncio
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from factory.config import FactoryError, ModelSpec
from factory.models import ProviderError, capacity, integer, model_id
from factory.schemas import ModelRequest, ModelResponse, Usage
from factory.subscription_profiles import assigned_model, NATIVE_EFFORT

MAX_OUTPUT_BYTES = 256_000
PLATFORM_ENV = {
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "USERPROFILE",
    "HOME",
    "HOMEDRIVE",
    "HOMEPATH",
    "USER",
    "USERNAME",
    "LOGNAME",
    "TMP",
    "TEMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "SHELL",
}
CODEX_POLICY = (
    "-a",
    "never",
    "--disable",
    "shell_tool",
    "--disable",
    "view_image",
    "--disable",
    "apps",
    "--disable",
    "plugins",
    "--disable",
    "hooks",
    "--disable",
    "computer_use",
    "--disable",
    "multi_agent_v2",
    "--disable",
    "code_mode",
    "--disable",
    "code_mode_host",
    "-c",
    'web_search="disabled"',
    "-c",
    "mcp_servers={}",
    "-c",
    "tools.update_plan.enabled=false",
    "-c",
    'forced_login_method="chatgpt"',
)
CLAUDE_POLICY = (
    "--print",
    "--restricted",
    "--safe-mode",
    "--strict-mcp-config",
    "--no-chrome",
    "--tools=",
    "--disallowedTools=mcp__*",
    "--allowedTools=StructuredOutput",
    "--permission-mode",
    "dontAsk",
    "--disable-slash-commands",
    "--no-session-persistence",
    "--max-turns",
    "2",
    "--output-format",
    "json",
)


def cli_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key.upper() in PLATFORM_ENV}


async def collect(
    reader: asyncio.StreamReader, event: Callable[[bytes], None] | None = None
) -> bytes:
    data = bytearray()
    while chunk := await (reader.readline() if event else reader.read(8192)):
        data.extend(chunk)
        if len(data) > MAX_OUTPUT_BYTES:
            raise ProviderError("Subscription CLI exceeded its output capture limit")
        if event:
            event(chunk)
    return bytes(data)


async def run_cli(
    executable: str,
    args: list[str],
    cwd: Path,
    *,
    payload: str = "",
    env: dict[str, str] | None = None,
    event: Callable[[bytes], None] | None = None,
) -> tuple[int, bytes, bytes]:
    path = shutil.which(executable + (".exe" if os.name == "nt" else ""))
    if not path:
        raise FactoryError(f"The {executable} CLI is unavailable")
    try:
        process = await asyncio.create_subprocess_exec(
            path,
            *args,
            cwd=cwd,
            env=cli_env() | (env or {}),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=MAX_OUTPUT_BYTES,
        )
    except OSError:
        raise ProviderError(f"The {executable} CLI did not start") from None
    stdin, stdout_reader, stderr_reader = process.stdin, process.stdout, process.stderr
    assert stdin and stdout_reader and stderr_reader

    async def send() -> None:
        try:
            stdin.write(payload.encode("utf-8"))
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            stdin.close()

    send_task = asyncio.create_task(send())
    stdout_task = asyncio.create_task(collect(stdout_reader, event))
    stderr_task = asyncio.create_task(collect(stderr_reader))
    tasks = (send_task, stdout_task, stderr_task)
    try:
        _, stdout, stderr = await asyncio.gather(send_task, stdout_task, stderr_task)
        return await process.wait(), stdout, stderr
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await process.wait()


def json_object(data: bytes) -> dict[str, Any]:
    try:
        message = json.loads(data)
    except (UnicodeError, ValueError):
        raise ProviderError("Subscription CLI returned invalid JSON") from None
    if not isinstance(message, dict):
        raise ProviderError("Subscription CLI did not return a JSON object")
    return message


def provider_failure(provider: str, stdout: bytes, stderr: bytes) -> ProviderError:
    output = (stdout + b"\n" + stderr).lower()
    if any(
        word in output
        for word in (
            b"usage limit",
            b"rate limit",
            b"quota exceeded",
            b"extra usage",
            b"credits",
        )
    ):
        return ProviderError(f"{provider} subscription allowance or rate limit was reached")
    if any(word in output for word in (b"not logged in", b"unauthorized", b"authentication")):
        return ProviderError(f"{provider} subscription sign-in is required")
    return ProviderError(f"{provider} subscription generation failed")


def codex_usage(data: dict[str, Any]) -> Usage:
    return Usage(
        input_tokens=integer(data, "input_tokens"),
        output_tokens=integer(data, "output_tokens"),
        cached_tokens=integer(data, "cached_input_tokens"),
        reasoning_tokens=integer(data, "reasoning_output_tokens"),
    )


class CodexEvents:
    def __init__(self) -> None:
        self.message: str | None = None
        self.usage: Usage | None = None

    def __call__(self, line: bytes) -> None:
        if not line.strip():
            return
        event = json_object(line)
        kind = event.get("type")
        if kind in {"item.started", "item.updated", "item.completed"}:
            item = event.get("item") or {}
            if (
                kind == "item.completed"
                and item.get("type") == "error"
                and str(item.get("message", "")).startswith(
                    "Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed;"
                )
            ):
                return
            if item.get("type") not in {"reasoning", "agent_message"}:
                raise ProviderError("Codex attempted an unexpected native tool or action")
            if kind == "item.completed" and item["type"] == "agent_message":
                content = item.get("text")
                if not isinstance(content, str) or self.message is not None:
                    raise ProviderError("Codex returned an unexpected agent message")
                self.message = content
        elif kind == "turn.completed":
            self.usage = codex_usage(event.get("usage") or {})
        elif kind not in {"thread.started", "turn.started", "turn.failed", "error"}:
            raise ProviderError("Codex returned an unrecognized subscription event")


class SubscriptionAdapter:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.codex = spec.provider == "codex_cli"
        self.executable = "codex" if self.codex else "claude"

    async def health(self) -> None:
        model_id(self.spec)
        capacity(self.spec)
        with tempfile.TemporaryDirectory(prefix="factory-subscription-") as directory:
            await self.check_login(Path(directory))

    async def check_login(self, cwd: Path) -> None:
        args = ["login", "status"] if self.codex else ["auth", "status"]
        code, output, errors = await run_cli(self.executable, args, cwd)
        if self.codex:
            authorized = code == 0 and b"logged in using chatgpt" in (output + errors).lower()
        else:
            authorized = False
            if code == 0:
                data = json_object(output)
                method = str(data.get("authMethod", "")).casefold()
                authorized = (
                    data.get("loggedIn") is True
                    and data.get("apiProvider") == "firstParty"
                    and method in {"claude.ai", "claudeai", "claude", "oauth"}
                )
        if not authorized:
            raise FactoryError(
                f"Sign in to the {self.executable} CLI with its subscription account"
            )

    async def generate(self, request: ModelRequest) -> ModelResponse:
        model = model_id(self.spec)
        if request.agent is not None:
            model = assigned_model(request.agent, model, self.spec.agent_models)
        with tempfile.TemporaryDirectory(prefix="factory-subscription-") as directory:
            root = Path(directory)
            await self.check_login(root)
            schema = json.dumps(request.schema_, ensure_ascii=True, separators=(",", ":"))
            if self.codex:
                response = await self.generate_codex(root, model, schema, request)
            else:
                response = await self.generate_claude(root, model, schema, request)
        if response.usage.output_tokens is None:
            raise ProviderError("Subscription CLI did not report output token usage")
        if response.usage.output_tokens > request.max_output_tokens:
            raise ProviderError("Subscription CLI exceeded the requested output token allowance")
        response.effective_controls["model_id"] = model
        return response

    async def generate_codex(
        self, root: Path, model: str, schema: str, request: ModelRequest
    ) -> ModelResponse:
        schema_path = root / "schema.json"
        schema_path.write_text(schema, encoding="utf-8")
        instructions_path = root / "instructions.md"
        instructions_path.write_text(request.instructions, encoding="utf-8")
        args = [
            *CODEX_POLICY,
            "-c",
            f"model_instructions_file={json.dumps(instructions_path.as_posix())}",
        ]
        reasoning = "provider_default"
        if request.agent is not None:
            reasoning = NATIVE_EFFORT[request.effort]
            args.extend(("-c", f"model_reasoning_effort={json.dumps(reasoning)}"))
        elif self.spec.reasoning == "openai":
            reasoning = {
                "minimal": "low",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "maximum": "high",
            }[request.effort]
            args.extend(("-c", f"model_reasoning_effort={json.dumps(reasoning)}"))
        args.extend(
            (
                "exec",
                "--ignore-user-config",
                "--ignore-rules",
                "--strict-config",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--ephemeral",
                "--json",
                "--output-schema",
                str(schema_path),
            )
        )
        if model != "default":
            args.extend(("--model", model))
        events = CodexEvents()
        code, output, errors = await run_cli(
            "codex",
            [*args, "-"],
            root,
            payload=request.prompt,
            event=events,
        )
        if code != 0:
            raise provider_failure("Codex", output, errors)
        if events.message is None or events.usage is None:
            raise ProviderError("Codex did not complete a structured turn with usage")
        return ModelResponse(
            content=events.message,
            usage=events.usage,
            effective_controls={
                "billing": "subscription",
                "native_tool_policy": "restricted",
                "reasoning": reasoning,
                "provider_output_cap_supported": False,
                "reported_output_cap": request.max_output_tokens,
            },
        )

    async def generate_claude(
        self, root: Path, model: str, schema: str, request: ModelRequest
    ) -> ModelResponse:
        instructions_path = root / "instructions.md"
        instructions_path.write_text(request.instructions, encoding="utf-8")
        args = [
            *CLAUDE_POLICY,
            "--system-prompt-file",
            str(instructions_path),
            "--json-schema",
            schema,
        ]
        if model != "default":
            args.extend(("--model", model))
        reasoning = "provider_default"
        if request.agent is not None:
            reasoning = NATIVE_EFFORT[request.effort]
            args.extend(("--effort", reasoning))
        env = {
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(request.max_output_tokens),
            "MAX_STRUCTURED_OUTPUT_RETRIES": "1",
            "CLAUDE_CODE_MAX_RETRIES": "0",
            "DISABLE_EXTRA_USAGE_COMMAND": "1",
        }
        code, output, errors = await run_cli("claude", args, root, payload=request.prompt, env=env)
        if code != 0:
            raise provider_failure("Claude Code", output, errors)
        result = json_object(output)
        if (
            result.get("type") != "result"
            or result.get("subtype") != "success"
            or result.get("is_error")
        ):
            raise provider_failure("Claude Code", output, errors)
        data = result.get("structured_output")
        if not isinstance(data, dict):
            raise ProviderError("Claude Code did not return structured output")
        usage = result.get("usage") or {}
        input_count = integer(usage, "input_tokens")
        if input_count is not None:
            input_count += integer(usage, "cache_read_input_tokens") or 0
            input_count += integer(usage, "cache_creation_input_tokens") or 0
        return ModelResponse(
            content=json.dumps(data, ensure_ascii=False),
            usage=Usage(
                input_tokens=input_count,
                output_tokens=integer(usage, "output_tokens"),
                cached_tokens=integer(usage, "cache_read_input_tokens"),
                reasoning_tokens=integer(
                    usage.get("output_tokens_details") or {}, "thinking_tokens"
                ),
            ),
            effective_controls={
                "billing": "subscription",
                "native_tool_policy": "disabled",
                "reasoning": reasoning,
                "provider_output_cap_supported": True,
                "max_output_tokens": request.max_output_tokens,
            },
        )
