"""Managed local ``llama-server`` inference backend.

Decouples local GGUF inference from in-process ``llama-cpp-python`` by
spawning upstream ``llama.cpp``'s ``llama-server`` binary on a free
loopback port and speaking OpenAI-compatible HTTP/SSE via
:class:`natshell.inference.remote.RemoteEngine`.

Benefits over ``llama-cpp-python``:
* Immediate support for new model architectures (Qwen3.5, Gemma 4, etc.),
  native ``--jinja`` tool-calling templates, Flash Attention, and KV-cache
  quantization without waiting for Python wheel rebuilds.
* True process isolation — a native crash or OOM in ``llama-server`` does
  not take down the NatShell TUI.
* Native SSE token streaming through :class:`RemoteEngine.stream_completion`.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from natshell.inference.engine import CompletionResult, EngineInfo, StreamChunk
from natshell.inference.local import _infer_context_size
from natshell.inference.remote import RemoteEngine

logger = logging.getLogger(__name__)

_DEFAULT_STARTUP_TIMEOUT = 120.0
_HEALTH_POLL_INTERVAL = 0.25


def find_llama_server(binary: str = "") -> str | None:
    """Locate the ``llama-server`` executable on PATH or via explicit path."""
    if binary:
        expanded = str(Path(binary).expanduser())
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        return shutil.which(binary)
    return shutil.which("llama-server")


def _pick_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral loopback port and return its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def build_llama_server_argv(
    binary: str,
    model_path: str,
    *,
    host: str = "127.0.0.1",
    port: int,
    n_ctx: int,
    n_threads: int = 0,
    n_gpu_layers: int = -1,
    main_gpu: int = -1,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Construct the ``llama-server`` command-line arguments."""
    argv: list[str] = [
        binary,
        "-m", str(model_path),
        "--host", host,
        "--port", str(port),
        "-c", str(n_ctx),
        "--jinja",
    ]
    if n_threads > 0:
        argv.extend(["-t", str(n_threads)])
    if n_gpu_layers != 0:
        # llama-server uses 999 or -1 for all layers depending on build;
        # -ngl 999 is universally accepted across llama.cpp versions.
        ngl = 999 if n_gpu_layers < 0 else n_gpu_layers
        argv.extend(["-ngl", str(ngl)])
    else:
        argv.extend(["-ngl", "0"])
    if main_gpu >= 0:
        argv.extend(["-mg", str(main_gpu)])
    if extra_args:
        argv.extend(extra_args)
    return argv


class LlamaServerEngine:
    """Local inference engine backed by a managed ``llama-server`` subprocess."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 0,
        n_threads: int = 0,
        n_gpu_layers: int = -1,
        main_gpu: int = -1,
        binary: str = "",
        extra_args: list[str] | None = None,
        startup_timeout: float = _DEFAULT_STARTUP_TIMEOUT,
    ) -> None:
        resolved_bin = find_llama_server(binary)
        if resolved_bin is None:
            raise FileNotFoundError(
                "Could not find 'llama-server' executable. Install llama.cpp or "
                "set [model] llama_server_bin in ~/.config/natshell/config.toml."
            )

        if n_ctx <= 0:
            n_ctx = _infer_context_size(model_path)

        self.model_path = model_path
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.main_gpu = main_gpu
        self.binary = resolved_bin
        self.host = "127.0.0.1"
        self.port = _pick_free_port(self.host)
        self._startup_timeout = startup_timeout
        self._proc: subprocess.Popen[bytes] | None = None

        argv = build_llama_server_argv(
            resolved_bin,
            model_path,
            host=self.host,
            port=self.port,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            main_gpu=main_gpu,
            extra_args=extra_args,
        )
        logger.info("Starting llama-server: %s", " ".join(argv))
        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        atexit.register(self._terminate_sync)

        try:
            self._wait_for_health_sync(startup_timeout)
        except Exception:
            self._terminate_sync()
            raise

        self._remote = RemoteEngine(
            base_url=f"http://{self.host}:{self.port}/v1",
            model=Path(model_path).name,
            api_key="",
            n_ctx=n_ctx,
        )

    def _wait_for_health_sync(self, timeout: float) -> None:
        """Poll ``/health`` until llama-server reports ready or exits."""
        url = f"http://{self.host}:{self.port}/health"
        deadline = time.monotonic() + timeout
        with httpx.Client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._proc is not None and self._proc.poll() is not None:
                    stderr_out = ""
                    if self._proc.stderr is not None:
                        try:
                            stderr_out = self._proc.stderr.read().decode(
                                "utf-8", errors="replace"
                            )[-500:]
                        except Exception:
                            pass
                    raise RuntimeError(
                        f"llama-server exited prematurely (code {self._proc.returncode}): "
                        f"{stderr_out.strip()}"
                    )
                try:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        logger.info(
                            "llama-server ready on %s:%d (ctx=%d)",
                            self.host,
                            self.port,
                            self.n_ctx,
                        )
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(_HEALTH_POLL_INTERVAL)
        raise TimeoutError(
            f"llama-server did not become healthy within {timeout:.0f}s on port {self.port}"
        )

    def engine_info(self) -> EngineInfo:
        return EngineInfo(
            engine_type="local",
            model_name=Path(self.model_path).name,
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
            main_gpu=self.main_gpu,
            resolved_main_gpu=max(0, self.main_gpu),
        )

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> CompletionResult:
        return await self._remote.chat_completion(
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def stream_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> AsyncIterator[StreamChunk | CompletionResult]:
        async for item in self._remote.stream_completion(
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            yield item

    def _terminate_sync(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass

    async def close(self) -> None:
        """Close the HTTP client and terminate the managed llama-server."""
        try:
            await self._remote.close()
        finally:
            await asyncio.to_thread(self._terminate_sync)
