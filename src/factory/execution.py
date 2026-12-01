import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import BinaryIO

from factory.config import FactoryError
from factory.persistence import redact
from factory.schemas import Tool, Validation
from factory.security import Workspace

OUTPUT_LIMIT = 12_000


def bounded_read(stream: BinaryIO, data: bytearray) -> None:
    with stream:
        while chunk := stream.read(4096):
            data.extend(chunk[: max(0, OUTPUT_LIMIT - len(data))])


class DockerRunner:
    def check(self, workspace: Workspace) -> str:
        try:
            server = subprocess.run(
                ["docker", "info", "--format", "{{.OSType}}"],
                capture_output=True,
                timeout=12,
                check=False,
            )
            if server.returncode or server.stdout.strip() != b"linux":
                raise FactoryError("A reachable Linux Docker daemon is required")
            image = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", workspace.config.image],
                capture_output=True,
                timeout=12,
                check=False,
                text=True,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise FactoryError("Docker or its daemon is unavailable") from exc
        identifier = image.stdout.strip()
        if image.returncode or not identifier.startswith("sha256:"):
            raise FactoryError("Build or load the configured runner image before executing")
        return identifier

    def run(self, workspace: Workspace, command: list[str], tool: Tool) -> Validation:
        config = workspace.config
        if not any(
            command == spec.argv and tool in spec.tools for spec in config.commands.values()
        ):
            raise FactoryError("Command and arguments are outside the tool allowlist")
        image = self.check(workspace)
        with tempfile.TemporaryDirectory(prefix="factory-run-") as name:
            snapshot = Path(name) / "source"
            snapshot.mkdir(mode=0o755)
            workspace.snapshot(snapshot)
            mount_source = str(snapshot)
            if "," in mount_source:
                raise FactoryError("Docker snapshot path cannot contain a comma")
            container = f"ai-factory-{uuid.uuid4().hex}"
            args = [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--name",
                container,
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--user=65534:65534",
                "--log-driver=none",
                f"--cpus={config.cpus}",
                f"--memory={config.memory}",
                f"--memory-swap={config.memory}",
                f"--pids-limit={config.pids}",
                "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m",
                "--workdir=/project",
                "--env=HOME=/tmp",
                "--env=PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
                "--mount",
                f"type=bind,src={mount_source},dst=/project,readonly",
                "--entrypoint",
                command[0],
                image,
                *command[1:],
            ]
            start = time.monotonic()
            try:
                process = subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
            except OSError as exc:
                raise FactoryError("Docker could not launch the isolated command") from exc
            assert process.stdout is not None and process.stderr is not None
            stdout, stderr = bytearray(), bytearray()
            readers = [
                threading.Thread(target=bounded_read, args=(stream, data), daemon=True)
                for stream, data in ((process.stdout, stdout), (process.stderr, stderr))
            ]
            for reader in readers:
                reader.start()
            timed_out = False
            try:
                code = process.wait(timeout=config.timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                code = 124
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                    try:
                        subprocess.run(
                            ["docker", "rm", "--force", container],
                            capture_output=True,
                            timeout=10,
                            check=False,
                        )
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        raise FactoryError(
                            "Timed-out Docker container cleanup could not be verified"
                        ) from exc
                for reader in readers:
                    reader.join(timeout=5)
            return Validation(
                command=command,
                environment=f"docker:{image}",
                exit_code=code,
                stdout=redact(stdout.decode(errors="replace")),
                stderr=redact(stderr.decode(errors="replace")),
                duration_ms=round((time.monotonic() - start) * 1000),
                timed_out=timed_out,
            )
