"""Startup, health checks and shutdown for the service's single CPU model."""

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from openjev.backends.llamacpp import LlamaBackend
from openjev.config import Settings
from openjev.profiles import PROFILES

from .inference import Engine


_PROFILE = PROFILES["balanced"]
_WEIGHTS, _PROJECTOR = _PROFILE.artifacts()
_DIGESTS = {
    _WEIGHTS.filename: _WEIGHTS.sha256,
    _PROJECTOR.filename: _PROJECTOR.sha256,
    "ggml-base.bin": "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
}


def doctor(root: Path) -> dict[str, bool]:
    checks = {"ffmpeg": shutil.which("ffmpeg") is not None}
    for name in ("llama-server", "whisper-cli"):
        path = root / "bin" / name
        checks[name] = path.is_file() and os.access(path, os.X_OK)
    for name, digest in _DIGESTS.items():
        path = root / "models" / name
        try:
            with path.open("rb") as source:
                checks[name] = hashlib.file_digest(source, "sha256").hexdigest() == digest
        except OSError:
            checks[name] = False
    return checks


def _settings(root: Path, profile: str, threads: int | None, batch_size: int | None) -> tuple[int, int]:
    if profile == "default":
        if threads is None and batch_size is None:
            return 4, 512
    elif profile == "latitude-3420" and threads is None and batch_size is None:
        from .benchmark import _CONFIGS

        try:
            data = json.loads((root / "latitude-3420.json").read_text(encoding="utf-8"))
            threads, batch_size = data["threads"], data["batch_size"]
            if set(data) != {"threads", "batch_size"} or (threads, batch_size) not in _CONFIGS:
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError("Missing or invalid latitude-3420 profile") from None
    else:
        raise ValueError("Invalid CPU profile or override")
    if type(threads) is not int or threads < 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected positive integer threads and batch_size")
    return threads, batch_size


async def _start(backend: LlamaBackend, socket: str, process: subprocess.Popen) -> None:
    # The stock OpenJev transport is TCP. Replace it before the first request: b9670
    # can listen on a Unix socket, inaccessible outside its private directory.
    await backend.close()
    backend.client = httpx.AsyncClient(
        base_url=backend.settings.backend_url, transport=httpx.AsyncHTTPTransport(uds=socket),
        trust_env=False, timeout=httpx.Timeout(backend.settings.request_timeout, connect=3),
    )
    async with asyncio.timeout(300):
        while not await backend.ready():
            if process.poll() is not None:
                raise RuntimeError("llama-server exited during startup")
            await asyncio.sleep(0.2)
        await backend.initialize()
        if not backend.vision:
            raise RuntimeError("llama-server did not load the vision projector")


@contextmanager
def running(root: Path, profile: str, *, threads: int | None = None,
            batch_size: int | None = None) -> Iterator[Engine]:
    threads, batch_size = _settings(root, profile, threads, batch_size)
    missing = [name for name, valid in doctor(root).items() if not valid]
    if missing:
        raise RuntimeError("Missing or invalid dependencies: " + ", ".join(missing))
    settings = Settings(
        _env_file=None, backend_url="http://localhost", model_name=_PROFILE.model,
        request_timeout=300, max_input_tokens=16384, image_token_budget=512,
    )
    # Use a short private directory, independent of the Linux socket path length limit.
    with TemporaryDirectory(dir="/tmp", prefix="intelligence-") as temp, asyncio.Runner() as runner:
        socket = str(Path(temp) / "llama.sock")
        command = [
            root / "bin/llama-server", "--host", socket, "--no-ui", "--no-slots",
            "--model", root / "models" / _WEIGHTS.filename, "--alias", _PROFILE.model,
            "--mmproj", root / "models" / _PROJECTOR.filename, "--no-mmproj-offload",
            "--device", "none", "--n-gpu-layers", "0", "--fit", "off",
            "--threads", str(threads), "--threads-batch", str(threads),
            "--batch-size", str(batch_size), "--ubatch-size", str(batch_size),
            "--parallel", "1", "--cache-ram", "0", "--no-context-shift",
            "--ctx-size", str(settings.max_input_tokens),
            "--image-max-tokens", str(settings.image_token_budget),
            "--jinja", "--reasoning", "off", "--chat-template-kwargs", '{"enable_thinking":false}',
        ]
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={"PATH": os.defpath, "HOME": str(root)},
        )
        try:
            backend = LlamaBackend(settings)
            try:
                runner.run(_start(backend, socket, process))
                yield Engine(root, threads, backend, runner)
            finally:
                runner.run(backend.close())
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
