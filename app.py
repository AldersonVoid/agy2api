#!/usr/bin/env python3
"""OpenAI-compatible HTTP API bridge for Google Antigravity CLI (agy) via persistent ACP daemon."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HOME_DIR = Path(os.environ.get("HOME") or Path.home())
AGY_BIN = os.environ.get("AGY_BIN", str(HOME_DIR / ".local/bin/agy"))
DEFAULT_MODEL = os.environ.get("AGY_DEFAULT_MODEL", "gemini-4-neon-medium")
API_WORKSPACE = Path(os.environ.get("AGY2API_WORKSPACE", "/opt/agy2api/workspace"))
AGENT_WORKSPACE = Path(os.environ.get("AGY2API_AGENT_WORKSPACE", str(HOME_DIR)))
UPLOAD_DIR = Path(os.environ.get("AGY2API_UPLOAD_DIR", "/opt/agy2api/uploads"))
GENERATED_DIR = Path(os.environ.get("AGY2API_GENERATED_DIR", "/opt/agy2api/generated"))
PUBLIC_BASE_URL = os.environ.get("AGY2API_PUBLIC_URL", "http://127.0.0.1:8085").rstrip("/")
MAX_CONCURRENCY = int(os.environ.get("AGY2API_MAX_CONCURRENCY", "8"))
REQUEST_TIMEOUT = int(os.environ.get("AGY2API_TIMEOUT", "600"))
_RAW_FALLBACK = os.environ.get(
    "AGY2API_FALLBACK_CHAIN",
    "gemini-4-neon-medium,gemini-4-hydrogen-medium,gemini-3.8-flash-medium",
).strip()
FALLBACK_CHAIN: list[str] = [m.strip() for m in _RAW_FALLBACK.split(",") if m.strip()]
EMBED_MODEL_NAME = os.environ.get("AGY2API_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_IDLE_UNLOAD_SEC = int(os.environ.get("AGY2API_EMBED_IDLE_UNLOAD", "900"))

_RAW_KEYS = os.environ.get("AGY2API_API_KEYS", "").strip()
API_KEYS: set[str] = {k.strip() for k in _RAW_KEYS.split(",") if k.strip()}

MODEL_ALIASES: dict[str, str] = {
    "default": DEFAULT_MODEL,
    "auto": DEFAULT_MODEL,
    "gpt-4o": "gemini-4-neon-medium",
    "gpt-4o-mini": "gemini-3.8-flash-medium",
    "gpt-4": "gemini-4-neon-high",
    "gpt-4-turbo": "gemini-4-neon-medium",
    "gpt-4.1": "gemini-4-neon-high",
    "gpt-4.1-mini": "gemini-3.8-flash-medium",
    "gpt-3.5-turbo": "gemini-3.8-flash-low",
    "o1": "gemini-4-neon-high",
    "o3": "gemini-4-neon-xhigh",
    "o3-mini": "gemini-4-carbon-medium",
    "claude-3-5-sonnet": "claude-sonnet-5-5-medium",
    "claude-3-5-sonnet-latest": "claude-sonnet-5-5-medium",
    "claude-3-5-sonnet-20241022": "claude-sonnet-5-5-medium",
    "claude-3-5-sonnet-20240620": "claude-sonnet-5-5-medium",
    "claude-3-7-sonnet": "claude-sonnet-5-5-high",
    "claude-3-7-sonnet-latest": "claude-sonnet-5-5-high",
    "claude-3-7-sonnet-20250219": "claude-sonnet-5-5-high",
    "claude-sonnet-4": "claude-sonnet-5-5-medium",
    "claude-sonnet-4-0": "claude-sonnet-5-5-medium",
    "claude-sonnet-4-20250514": "claude-sonnet-5-5-medium",
    "claude-sonnet-4-5": "claude-sonnet-5-5-high",
    "claude-sonnet-4-5-20250929": "claude-sonnet-5-5-high",
    "claude-sonnet": "claude-sonnet-5-5-medium",
    "claude-opus-4": "claude-opus-5-5-high",
    "claude-opus-4-0": "claude-opus-5-5-high",
    "claude-opus-4-20250514": "claude-opus-5-5-high",
    "claude-opus-4-5": "claude-opus-5-5-high",
    "claude-opus-4-1": "claude-opus-5-5-high",
    "claude-opus": "claude-opus-5-5-high",
    "claude-3-5-haiku": "gemini-3.8-flash-medium",
    "claude-3-5-haiku-latest": "gemini-3.8-flash-medium",
    "claude-3-5-haiku-20241022": "gemini-3.8-flash-medium",
    "claude-haiku-4-5": "gemini-3.8-flash-medium",
    "claude-haiku": "gemini-3.8-flash-low",
}

FALLBACK_MODELS: list[dict[str, str]] = [
    {"id": "gemini-4-neon-high", "name": "Gemini 4 Neon (High)"},
    {"id": "gemini-4-neon-xhigh", "name": "Gemini 4 Neon (XHigh)"},
    {"id": "gemini-4-neon-medium", "name": "Gemini 4 Neon (Medium)"},
    {"id": "gemini-4-neon-low", "name": "Gemini 4 Neon (Low)"},
    {"id": "gemini-4-carbon-medium", "name": "Gemini 4 Carbon (Medium)"},
    {"id": "gemini-4-carbon-high", "name": "Gemini 4 Carbon (High)"},
    {"id": "gemini-4-carbon-low", "name": "Gemini 4 Carbon (Low)"},
    {"id": "gemini-4-argon-medium", "name": "Gemini 4 Argon (Medium)"},
    {"id": "gemini-4-argon-high", "name": "Gemini 4 Argon (High)"},
    {"id": "gemini-4-argon-low", "name": "Gemini 4 Argon (Low)"},
    {"id": "gemini-4-hydrogen-high", "name": "Gemini 4 Hydrogen (High)"},
    {"id": "gemini-4-hydrogen-xhigh", "name": "Gemini 4 Hydrogen (XHigh)"},
    {"id": "gemini-4-hydrogen-medium", "name": "Gemini 4 Hydrogen (Medium)"},
    {"id": "gemini-4-hydrogen-low", "name": "Gemini 4 Hydrogen (Low)"},
    {"id": "gemini-3.8-flash-high", "name": "Gemini 3.8 Flash (High)"},
    {"id": "gemini-3.8-flash-medium", "name": "Gemini 3.8 Flash (Medium)"},
    {"id": "gemini-3.8-flash-low", "name": "Gemini 3.8 Flash (Low)"},
    {"id": "claude-opus-5-5-low", "name": "Claude Opus 5.5 (Low)"},
    {"id": "claude-opus-5-5-medium", "name": "Claude Opus 5.5 (Medium)"},
    {"id": "claude-opus-5-5-high", "name": "Claude Opus 5.5 (High)"},
    {"id": "claude-sonnet-5-5-low", "name": "Claude Sonnet 5.5 (Low)"},
    {"id": "claude-sonnet-5-5-medium", "name": "Claude Sonnet 5.5 (Medium)"},
    {"id": "claude-sonnet-5-5-high", "name": "Claude Sonnet 5.5 (High)"},
    {"id": "gpt-oss-120b-medium", "name": "GPT-OSS 120B (Medium)"},
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("agy2api")

API_WORKSPACE.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
GENERATED_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Persistent Warm ACP Daemon Client
# ---------------------------------------------------------------------------
def _agy_env() -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(HOME_DIR)
    env["PATH"] = f"{HOME_DIR}/.local/bin:/usr/local/bin:/usr/bin:/bin:{env.get('PATH', '')}"
    env["AGY_CHANNEL"] = "openai-api"
    return env


EPHEMERAL_APP_DATA_NAME = os.environ.get("AGY2API_APP_DATA_DIR", "agy2api-ephemeral")
EPHEMERAL_APP_DATA_PATH = HOME_DIR / ".gemini" / EPHEMERAL_APP_DATA_NAME
MAIN_APP_DATA_PATH = HOME_DIR / ".gemini/antigravity-cli"


def _prepare_ephemeral_app_data(*, wipe_existing: bool = False) -> None:
    """Set up an isolated agy app-data dir sharing only OAuth/config/binaries via symlinks
    so API messages NEVER pollute /root/.gemini/antigravity-cli/ and can be wiped cleanly.
    """
    EPHEMERAL_APP_DATA_PATH.mkdir(parents=True, exist_ok=True)
    if wipe_existing:
        for sub in ("conversations", "brain", "annotations", "implicit", "log"):
            p = EPHEMERAL_APP_DATA_PATH / sub
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p, ignore_errors=True)
        for fname in (
            "history.jsonl",
            "conversation_summaries.db",
            "conversation_summaries.db-shm",
            "conversation_summaries.db-wal",
            "jetbox_summaries_proto.pb",
        ):
            fp = EPHEMERAL_APP_DATA_PATH / fname
            if fp.exists() and not fp.is_symlink():
                fp.unlink(missing_ok=True)
    for item in ("antigravity-oauth-token", "bin", "builtin", "installation_id", "settings.json"):
        src = MAIN_APP_DATA_PATH / item
        dst = EPHEMERAL_APP_DATA_PATH / item
        if src.exists():
            if dst.is_symlink() or dst.exists():
                try:
                    if dst.is_symlink() and dst.resolve() == src.resolve():
                        continue
                    dst.unlink()
                except Exception:
                    continue
            try:
                dst.symlink_to(src)
            except Exception:
                pass


def _purge_ephemeral_session_files(sid: str) -> None:
    """Immediately delete any on-disk trace of a closed/evicted ephemeral API session."""
    if not sid or "/" in sid or ".." in sid:
        return
    try:
        brain_dir = EPHEMERAL_APP_DATA_PATH / "brain" / sid
        if brain_dir.is_dir():
            shutil.rmtree(brain_dir, ignore_errors=True)
        conv_dir = EPHEMERAL_APP_DATA_PATH / "conversations"
        if conv_dir.is_dir():
            for p in conv_dir.glob(f"{sid}*"):
                p.unlink(missing_ok=True)
        ann_dir = EPHEMERAL_APP_DATA_PATH / "annotations"
        if ann_dir.is_dir():
            for p in ann_dir.glob(f"{sid}*"):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
    except Exception:
        pass


class ACPDaemon:
    """Manages a single warm persistent `agy acp` JSON-RPC 2.0 process with multiplexed sessions."""

    def __init__(self, *, allow_tools: bool = False, cwd: Path = API_WORKSPACE) -> None:
        self.allow_tools = allow_tools
        self.cwd = cwd
        self.proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._start_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._session_queues: dict[str, asyncio.Queue[dict[str, Any]]] = {}
        self._models: list[dict[str, str]] = []
        self._ready = False

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None and self._ready

    async def ensure_started(self) -> None:
        if self.is_alive():
            return
        async with self._start_lock:
            if self.is_alive():
                return
            await self._start_locked()

    async def _start_locked(self) -> None:
        await self._cleanup_proc()
        _prepare_ephemeral_app_data(wipe_existing=False)
        args = [AGY_BIN, "acp", "--app-data-dir", EPHEMERAL_APP_DATA_NAME]
        if self.allow_tools:
            args.append("--dangerously-skip-permissions")
        logger.info("Starting warm agy acp daemon (allow_tools=%s, cwd=%s, ephemeral=%s)...", self.allow_tools, self.cwd, EPHEMERAL_APP_DATA_NAME)
        self.proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_agy_env(),
            cwd=str(self.cwd),
            limit=16 * 1024 * 1024,  # 16MB line buffer for large tool/context payloads
        )
        self._pending.clear()
        self._reader_task = asyncio.create_task(self._read_loop())
        self._stderr_task = asyncio.create_task(self._stderr_loop())

        # Initialize ACP protocol
        init_res = await self.rpc(
            "initialize",
            {"protocolVersion": 1, "clientCapabilities": {}},
            timeout=30,
        )
        logger.info("ACP initialized: protocolVersion=%s", init_res.get("protocolVersion"))

        # Warm up backend + cache available models via one quick session/new + session/close
        try:
            warm = await self.rpc(
                "session/new",
                {"cwd": str(self.cwd), "mcpServers": []},
                timeout=30,
            )
            avail = (warm.get("models") or {}).get("availableModels") or []
            if avail:
                self._models = [
                    {"id": m["modelId"], "name": m.get("name", m["modelId"])}
                    for m in avail
                    if m.get("modelId")
                ]
            sid = warm.get("sessionId")
            if sid:
                await self.close_session(sid)
            logger.info("ACP daemon warmed up (%d models cached).", len(self._models))
        except Exception as exc:
            logger.warning("ACP warmup session/new failed: %s", exc)

        self._ready = True

    async def _cleanup_proc(self) -> None:
        self._ready = False
        if self._reader_task and not self._reader_task.done():
            self._reader_task.cancel()
        if self._stderr_task and not self._stderr_task.done():
            self._stderr_task.cancel()
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.terminate()
                await asyncio.wait_for(self.proc.wait(), timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(RuntimeError("ACP daemon disconnected"))
        self._pending.clear()
        for q in list(self._session_queues.values()):
            q.put_nowait({"_internal": "eof"})

    async def stop(self) -> None:
        async with self._start_lock:
            await self._cleanup_proc()

    async def _stderr_loop(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        try:
            while True:
                line = await self.proc.stderr.readline()
                if not line:
                    break
                msg = line.decode("utf-8", errors="replace").strip()
                if msg:
                    logger.debug("acp stderr: %s", msg[:300])
        except asyncio.CancelledError:
            pass

    async def _read_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            while True:
                line_b = await self.proc.stdout.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("Non-JSON ACP stdout: %s", line[:200])
                    continue

                # 1. Server-initiated JSON-RPC request (e.g., session/request_permission)
                if "method" in msg and "id" in msg:
                    asyncio.create_task(self._handle_server_request(msg))
                    continue

                # 2. JSON-RPC response to our request
                if "id" in msg and ("result" in msg or "error" in msg):
                    req_id = msg["id"]
                    fut = self._pending.pop(req_id, None)
                    if fut and not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            fut.set_exception(RuntimeError(json.dumps(msg["error"])))
                        else:
                            fut.set_result(msg.get("result") or {})
                    continue

                # 3. JSON-RPC notification (session/update)
                if msg.get("method") == "session/update":
                    params = msg.get("params") or {}
                    sid = params.get("sessionId")
                    q = self._session_queues.get(sid)
                    if q is not None:
                        q.put_nowait(params.get("update") or {})
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("ACP read loop crashed: %s", exc)
        finally:
            self._ready = False
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(RuntimeError("ACP daemon exited unexpectedly"))
            self._pending.clear()
            for q in list(self._session_queues.values()):
                q.put_nowait({"_internal": "eof"})

    async def _handle_server_request(self, msg: dict[str, Any]) -> None:
        """Handle server-initiated requests like session/request_permission.
        In stateless API mode, we immediately reject local tool execution so agy never hangs
        and delegates tool calls back to the OpenAI API client (Hermes/OpenClaw/Rakazo).
        """
        req_id = msg["id"]
        method = msg.get("method", "")
        params = msg.get("params") or {}
        if method == "session/request_permission":
            if self.allow_tools:
                options = params.get("options") or []
                allow_id = next(
                    (o.get("optionId") for o in options if o.get("kind") in ("allow_once", "allow_always")),
                    None,
                )
                if allow_id:
                    await self._send_raw({"jsonrpc": "2.0", "id": req_id, "result": {"outcome": {"outcome": "selected", "optionId": allow_id}}})
                    return
            # Reject / cancel so the model doesn't execute local tools in API mode
            options = params.get("options") or []
            reject_id = next(
                (o.get("optionId") for o in options if o.get("kind") in ("reject_once", "reject_always")),
                None,
            )
            if reject_id:
                result = {"outcome": {"outcome": "selected", "optionId": reject_id}}
            else:
                result = {"outcome": {"outcome": "cancelled"}}
            await self._send_raw({"jsonrpc": "2.0", "id": req_id, "result": result})
        else:
            await self._send_raw(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not supported by API bridge: {method}"},
                }
            )

    async def _send_raw(self, payload: dict[str, Any]) -> None:
        if not self.proc or not self.proc.stdin:
            raise RuntimeError("ACP daemon is not running")
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            self.proc.stdin.write(data)
            await self.proc.stdin.drain()

    async def rpc(self, method: str, params: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        try:
            await self._send_raw({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(req_id, None)

    async def get_models(self) -> list[dict[str, str]]:
        await self.ensure_started()
        if self._models:
            return self._models
        return FALLBACK_MODELS

    async def create_session(self, *, model: str, cwd: Path | None = None) -> str:
        await self.ensure_started()
        res = await self.rpc(
            "session/new",
            {"cwd": str(cwd or self.cwd), "mcpServers": []},
            timeout=30,
        )
        sid = res.get("sessionId")
        if not sid:
            raise RuntimeError(f"session/new did not return sessionId: {res}")
        avail = (res.get("models") or {}).get("availableModels") or []
        if avail and not self._models:
            self._models = [
                {"id": m["modelId"], "name": m.get("name", m["modelId"])}
                for m in avail
                if m.get("modelId")
            ]
        # Switch to requested model (~10ms)
        try:
            await self.rpc("session/set_model", {"sessionId": sid, "modelId": model}, timeout=15)
        except Exception as exc:
            logger.warning("session/set_model(%s) failed: %s", model, exc)
        return sid

    async def close_session(self, sid: str) -> None:
        try:
            if self.proc and self.proc.returncode is None:
                await self.rpc("session/close", {"sessionId": sid}, timeout=10)
        except Exception:
            pass
        finally:
            _purge_ephemeral_session_files(sid)

    async def run_prompt_stream(
        self,
        *,
        model: str,
        prompt_blocks: list[dict[str, Any]],
        conversation_id: str | None = None,
        cwd: Path | None = None,
        keep_alive: bool = False,
        enable_fallback: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield normalized events with automatic model fallback & daemon recovery if an attempt
        fails before any output has been emitted.
        """
        candidates = [model]
        if enable_fallback:
            for fb in FALLBACK_CHAIN:
                if fb not in candidates:
                    candidates.append(fb)
            candidates = candidates[:3]

        last_exc: Exception | None = None
        for attempt_idx, attempt_model in enumerate(candidates):
            emitted_output = False
            try:
                async for ev in self._run_single_prompt(
                    model=attempt_model,
                    prompt_blocks=prompt_blocks,
                    conversation_id=conversation_id if attempt_idx == 0 else None,
                    cwd=cwd,
                    keep_alive=keep_alive,
                ):
                    if ev.get("type") in ("text", "thought"):
                        emitted_output = True
                    yield ev
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if emitted_output or attempt_idx >= len(candidates) - 1:
                    raise
                next_model = candidates[attempt_idx + 1]
                logger.warning(
                    "Model '%s' failed before output (%s); auto-falling back to '%s'",
                    attempt_model,
                    exc,
                    next_model,
                )
                # Ensure daemon is healthy before retry
                if not self.is_alive():
                    await self.ensure_started()
        if last_exc:
            raise last_exc

    async def _run_single_prompt(
        self,
        *,
        model: str,
        prompt_blocks: list[dict[str, Any]],
        conversation_id: str | None = None,
        cwd: Path | None = None,
        keep_alive: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Execute a single ACP session/prompt attempt."""
        await self.ensure_started()
        created_ephemeral = False
        sid = conversation_id
        if not sid:
            sid = await self.create_session(model=model, cwd=cwd)
            created_ephemeral = True
        else:
            try:
                await self.rpc("session/set_model", {"sessionId": sid, "modelId": model}, timeout=15)
            except Exception:
                pass

        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._session_queues[sid] = q

        prompt_task = asyncio.create_task(
            self.rpc(
                "session/prompt",
                {"sessionId": sid, "prompt": prompt_blocks},
                timeout=REQUEST_TIMEOUT,
            )
        )

        def _on_done(_t: asyncio.Task[Any]) -> None:
            q.put_nowait({"_internal": "prompt_finished"})

        prompt_task.add_done_callback(_on_done)

        try:
            yield {"type": "init", "session_id": sid}
            while True:
                upd = await asyncio.wait_for(q.get(), timeout=REQUEST_TIMEOUT)
                if upd.get("_internal") == "eof":
                    raise RuntimeError("ACP daemon disconnected mid-stream")
                if upd.get("_internal") == "prompt_finished":
                    # Drain any remaining queued updates first
                    while not q.empty():
                        rem = q.get_nowait()
                        ev = self._translate_update(rem)
                        if ev:
                            yield ev
                    result = prompt_task.result()  # raises if RPC failed
                    yield {
                        "type": "done",
                        "session_id": sid,
                        "stop_reason": result.get("stopReason", "end_turn"),
                        "usage": result.get("usage") or {},
                    }
                    break
                ev = self._translate_update(upd)
                if ev:
                    yield ev
        except asyncio.CancelledError:
            if not prompt_task.done():
                prompt_task.cancel()
                try:
                    await self.rpc("session/cancel", {"sessionId": sid}, timeout=5)
                except Exception:
                    pass
            raise
        finally:
            self._session_queues.pop(sid, None)
            if not prompt_task.done():
                prompt_task.cancel()
            if created_ephemeral and not keep_alive:
                asyncio.create_task(self.close_session(sid))

    @staticmethod
    def _translate_update(upd: dict[str, Any]) -> dict[str, Any] | None:
        kind = upd.get("sessionUpdate")
        if kind == "agent_message_chunk":
            content = upd.get("content") or {}
            if content.get("type") == "text" and content.get("text"):
                return {"type": "text", "text": content["text"]}
        elif kind == "agent_thought_chunk":
            content = upd.get("content") or {}
            if content.get("type") == "text" and content.get("text"):
                return {"type": "thought", "text": content["text"]}
        return None


_CONCURRENCY_SEM = asyncio.Semaphore(MAX_CONCURRENCY)
api_daemon = ACPDaemon(allow_tools=False, cwd=API_WORKSPACE)
agent_daemon = ACPDaemon(allow_tools=True, cwd=AGENT_WORKSPACE)


# ---------------------------------------------------------------------------
# FastAPI App & Lifecycle
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AGY2API — OpenAI-Compatible Bridge for Google Antigravity",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup() -> None:
    _prepare_ephemeral_app_data(wipe_existing=True)
    # Pre-warm the main API ACP daemon in the background so first request is instant
    asyncio.create_task(api_daemon.ensure_started())


@app.on_event("shutdown")
async def on_shutdown() -> None:
    await api_daemon.stop()
    await agent_daemon.stop()
    _prepare_ephemeral_app_data(wipe_existing=True)


def openai_error(
    message: str,
    status_code: int = 400,
    err_type: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": param,
                "code": code,
            }
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict) and "error" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    code = "invalid_api_key" if exc.status_code == 401 else None
    err_type = "authentication_error" if exc.status_code == 401 else "invalid_request_error"
    return openai_error(str(exc.detail), status_code=exc.status_code, err_type=err_type, code=code)


async def verify_api_key(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> str:
    if not API_KEYS:
        return "open"
    token = ""
    if authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
        else:
            token = authorization.strip()
    elif x_api_key:
        token = x_api_key.strip()

    if not token or not any(secrets.compare_digest(token, k) for k in API_KEYS):
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "Invalid or missing API key. Provide 'Authorization: Bearer <key>' or 'X-API-Key: <key>'.",
                    "type": "authentication_error",
                    "param": None,
                    "code": "invalid_api_key",
                }
            },
        )
    return token


# ---------------------------------------------------------------------------
# Prompt, Multimodal & Tool-Calling Helpers
# ---------------------------------------------------------------------------
def _to_anthropic_model_id(mid: str) -> str:
    """Convert non-Claude model IDs to Claude-safe IDs without 'gemini' or 'gpt' substrings."""
    low = mid.lower()
    if low.startswith("claude-"):
        return mid
    if low.startswith("gemini-"):
        return "claude-agy-" + mid[len("gemini-") :]
    if low.startswith("gpt-"):
        return "claude-agy-" + mid[len("gpt-") :]
    return "claude-agy-" + mid


def resolve_model(requested: str | None) -> str:
    if not requested:
        return DEFAULT_MODEL
    cleaned = re.sub(r"\[1m\]$", "", requested.strip(), flags=re.IGNORECASE).strip()
    if cleaned in MODEL_ALIASES:
        return MODEL_ALIASES[cleaned]
    low = cleaned.lower()
    # Unwrap Anthropic-safe IDs (claude-agy-4-neon-medium -> gemini-4-neon-medium, claude-agy-oss-120b-medium -> gpt-oss-120b-medium)
    if low.startswith("claude-agy-"):
        rest = cleaned[len("claude-agy-") :]
        rlow = rest.lower()
        if rlow.startswith(("gemini-", "gpt-")):
            return rest
        if rlow.startswith("oss-"):
            return "gpt-" + rest
        return "gemini-" + rest
    if low.startswith("claude-gemini-"):
        return cleaned[len("claude-") :]
    if low.startswith("claude-gpt-"):
        return cleaned[len("claude-") :]
    if low.startswith("claude-opus-") and not low.startswith("claude-opus-5-5-"):
        return "claude-opus-5-5-high"
    if low.startswith("claude-sonnet-") and not low.startswith("claude-sonnet-5-5-"):
        return "claude-sonnet-5-5-medium"
    if low.startswith("claude-haiku-") or "haiku" in low:
        return "gemini-3.8-flash-medium"
    return cleaned


def _fetch_image_as_acp_block(url: str) -> dict[str, Any] | None:
    try:
        if url.startswith("data:"):
            header, b64data = url.split(",", 1)
            mime = header.split(";")[0].removeprefix("data:") or "image/png"
            return {"type": "image", "data": b64data, "mimeType": mime}
        if url.startswith(("http://", "https://")):
            req = urllib.request.Request(url, headers={"User-Agent": "agy2api/2.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                ctype = resp.headers.get("Content-Type", "image/png").split(";")[0].strip()
                raw = resp.read()
                return {"type": "image", "data": base64.b64encode(raw).decode("ascii"), "mimeType": ctype}
    except Exception as exc:
        logger.warning("Failed to load image URL: %s", exc)
    return None


def _extract_content(content: Any, image_blocks: list[dict[str, Any]]) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type", "")
            if itype in ("text", "input_text", "output_text"):
                parts.append(str(item.get("text", "")))
            elif itype in ("image_url", "input_image"):
                img_obj = item.get("image_url")
                url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or item.get("url", ""))
                if url:
                    blk = _fetch_image_as_acp_block(url)
                    if blk:
                        image_blocks.append(blk)
                        parts.append(f"[Image #{len(image_blocks)} attached]")
                    else:
                        parts.append(f"[Image URL: {url[:120]}]")
            elif itype == "input_audio":
                aud = item.get("input_audio") or {}
                b64 = aud.get("data")
                fmt = aud.get("format", "wav")
                if b64:
                    dest = UPLOAD_DIR / f"audio_{uuid.uuid4().hex[:12]}.{fmt}"
                    try:
                        dest.write_bytes(base64.b64decode(b64))
                        parts.append(f"[Attached audio file saved at: {dest} — inspect with read_file]")
                    except Exception:
                        parts.append("[Attached audio content]")
                else:
                    parts.append("[Attached audio content]")
            elif itype in ("file", "document"):
                src = item.get("file") or item.get("source") or item
                b64 = src.get("file_data") or src.get("data")
                fname = src.get("filename") or f"doc_{uuid.uuid4().hex[:12]}.pdf"
                if b64:
                    if isinstance(b64, str) and b64.startswith("data:"):
                        b64 = b64.split(",", 1)[1]
                    dest = UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{Path(fname).name}"
                    try:
                        dest.write_bytes(base64.b64decode(b64))
                        parts.append(f"[Attached document saved at: {dest} — inspect with read_file]")
                    except Exception:
                        parts.append(f"[Attached document: {fname}]")
                elif src.get("url"):
                    parts.append(f"[Attached document URL: {src['url']}]")
        return "\n".join(p for p in parts if p)
    return json.dumps(content, ensure_ascii=False)


def normalize_tools(body: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, Any]:
    """Normalize both modern `tools`/`tool_choice` and legacy `functions`/`function_call`."""
    tools = body.get("tools")
    tool_choice = body.get("tool_choice")
    if not tools and body.get("functions"):
        tools = [{"type": "function", "function": fn} for fn in body["functions"] if isinstance(fn, dict)]
        fc = body.get("function_call")
        if isinstance(fc, dict) and fc.get("name"):
            tool_choice = {"type": "function", "function": {"name": fc["name"]}}
        elif isinstance(fc, str):
            tool_choice = fc
    return tools, tool_choice


MAX_PROMPT_CHARS = int(os.environ.get("AGY2API_MAX_PROMPT_CHARS", "28000"))
MAX_SYSTEM_CHARS = int(os.environ.get("AGY2API_MAX_SYSTEM_CHARS", "6000"))
MAX_TOOLS_CHARS = int(os.environ.get("AGY2API_MAX_TOOLS_CHARS", "6000"))
SESSION_CACHE_TTL = int(os.environ.get("AGY2API_SESSION_CACHE_TTL", "1200"))  # 20 min
SESSION_CACHE_MAX = int(os.environ.get("AGY2API_SESSION_CACHE_MAX", "24"))


class SessionContinuationCache:
    """Maps (daemon_id, model, system_hash, tools_hash, msg_prefix_hash) -> warm ACP sessionId.
    Allows multi-turn agent loops (Claude Code, OpenClaw, Hermes, Rakazo) to reuse the SAME
    native 1M-context ACP session and send only the new turn delta, preventing context loss!
    """

    def __init__(self, max_size: int = SESSION_CACHE_MAX, ttl: int = SESSION_CACHE_TTL) -> None:
        self.max_size = max_size
        self.ttl = ttl
        self._entries: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _canonical_msg_sig(msg: dict[str, Any]) -> str:
        role = (msg.get("role") or "").lower()
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    t = item.get("type", "")
                    if t in ("text", "input_text", "output_text"):
                        parts.append(str(item.get("text", "")))
                    elif t in ("image_url", "input_image"):
                        parts.append("[IMG]")
                elif isinstance(item, str):
                    parts.append(item)
            c_str = "\n".join(parts)
        else:
            c_str = str(content or "")
        tc = msg.get("tool_calls") or []
        tc_sig = ""
        if tc:
            tc_sig = "|".join(
                f"{(x.get('function') or {}).get('name', '')}:{(x.get('function') or {}).get('arguments', '')}"
                for x in tc
                if isinstance(x, dict)
            )
        tc_id = str(msg.get("tool_call_id") or "")
        return f"{role}:{tc_id}:{c_str}:{tc_sig}"

    @classmethod
    def make_key(
        cls,
        *,
        daemon_tag: str,
        model: str,
        system_sig: str,
        tools_sig: str,
        convo_messages: list[dict[str, Any]],
    ) -> str:
        h = hashlib.sha256()
        h.update(f"{daemon_tag}|{model}|{system_sig}|{tools_sig}\n".encode("utf-8"))
        for m in convo_messages:
            h.update(cls._canonical_msg_sig(m).encode("utf-8", errors="ignore"))
            h.update(b"\x1e")
        return h.hexdigest()

    async def claim_for_continuation(
        self,
        *,
        daemon: ACPDaemon,
        daemon_tag: str,
        model: str,
        system_sig: str,
        tools_sig: str,
        convo_messages: list[dict[str, Any]],
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """If a prefix of convo_messages (right before an assistant reply) matches a cached session,
        claim that session and return (sid, delta_messages_after_assistant).
        """
        if len(convo_messages) < 3:
            return None, convo_messages
        now = time.monotonic()
        async with self._lock:
            await self._evict_expired_locked(now)
            # Search from longest prefix backwards for an assistant boundary matching a cached turn
            for idx in range(len(convo_messages) - 1, 0, -1):
                if (convo_messages[idx].get("role") or "").lower() != "assistant":
                    continue
                delta = convo_messages[idx + 1 :]
                if not delta:
                    continue
                key = self.make_key(
                    daemon_tag=daemon_tag,
                    model=model,
                    system_sig=system_sig,
                    tools_sig=tools_sig,
                    convo_messages=convo_messages[:idx],
                )
                entry = self._entries.pop(key, None)
                if entry and entry["daemon"] is daemon:
                    logger.info(
                        "ACP session cache HIT: reusing sid=%s (skipping %d prior msgs, sending %d delta msgs)",
                        entry["sid"][:8],
                        idx + 1,
                        len(delta),
                    )
                    return entry["sid"], delta
        return None, convo_messages

    async def store(
        self,
        *,
        daemon: ACPDaemon,
        daemon_tag: str,
        model: str,
        system_sig: str,
        tools_sig: str,
        convo_messages: list[dict[str, Any]],
        sid: str,
    ) -> None:
        key = self.make_key(
            daemon_tag=daemon_tag,
            model=model,
            system_sig=system_sig,
            tools_sig=tools_sig,
            convo_messages=convo_messages,
        )
        now = time.monotonic()
        async with self._lock:
            await self._evict_expired_locked(now)
            if len(self._entries) >= self.max_size:
                oldest_k = min(self._entries, key=lambda k: self._entries[k]["ts"])
                old = self._entries.pop(oldest_k)
                asyncio.create_task(old["daemon"].close_session(old["sid"]))
            self._entries[key] = {"sid": sid, "daemon": daemon, "ts": now}

    async def _evict_expired_locked(self, now: float) -> None:
        expired = [k for k, v in self._entries.items() if now - v["ts"] > self.ttl]
        for k in expired:
            old = self._entries.pop(k)
            asyncio.create_task(old["daemon"].close_session(old["sid"]))


session_cache = SessionContinuationCache()


def _compact_param_type(prop: dict[str, Any]) -> str:
    if not isinstance(prop, dict):
        return "any"
    if "enum" in prop and isinstance(prop["enum"], list):
        vals = "|".join(str(v) for v in prop["enum"][:8])
        return f"enum[{vals}]"
    t = prop.get("type")
    if isinstance(t, list):
        return "|".join(str(x) for x in t)
    if t == "array":
        items = prop.get("items")
        if isinstance(items, dict) and items.get("type"):
            return f"{items['type']}[]"
        return "array"
    return str(t or "any")


def _format_compact_tools(active_tools: list[dict[str, Any]]) -> tuple[str, set[str]]:
    """Serialize OpenAI/Anthropic tools into an ultra-compact signature list (~15-20x smaller than raw JSON)."""
    allowed: set[str] = set()
    lines: list[str] = []
    for t in active_tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not name or not isinstance(name, str):
            continue
        allowed.add(name)
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        req = set(params.get("required") or []) if isinstance(params.get("required"), list) else set()

        arg_parts: list[str] = []
        for pname, pspec in props.items():
            star = "*" if pname in req else ""
            ptype = _compact_param_type(pspec)
            arg_parts.append(f"{pname}{star}:{ptype}")
        sig = ", ".join(arg_parts)

        raw_desc = str(fn.get("description") or "").strip()
        first_line = raw_desc.splitlines()[0].strip() if raw_desc else ""
        if len(first_line) > 100:
            first_line = first_line[:97].rstrip() + "..."
        if first_line:
            lines.append(f"- {name}({sig}): {first_line}")
        else:
            lines.append(f"- {name}({sig})")

    text = "\n".join(lines)
    if len(text) > MAX_TOOLS_CHARS:
        text = text[:MAX_TOOLS_CHARS] + "\n... (additional tools omitted for brevity)"
    return text, allowed


def _fit_conversation_to_budget(convo_parts: list[str], budget: int) -> str:
    """Fit conversation into budget while ALWAYS preserving Turn 1 (original goal)
    and the most recent turns, compressing older bulky tool outputs first.
    """
    full = "\n\n".join(convo_parts)
    if len(full) <= budget or budget <= 0:
        return full

    # Pass 1: Compress older bulky Tool Result blocks (keep the latest 2 parts untouched)
    compressed = list(convo_parts)
    for i in range(max(0, len(compressed) - 2)):
        p = compressed[i]
        if p.startswith("Tool Result") and len(p) > 700:
            compressed[i] = p[:420].rstrip() + "\n... [earlier tool output condensed] ...\n" + p[-200:].lstrip()
        elif len(p) > 1500 and i > 0:
            compressed[i] = p[:900].rstrip() + "\n... [earlier message condensed] ...\n" + p[-300:].lstrip()

    full_comp = "\n\n".join(compressed)
    if len(full_comp) <= budget:
        return full_comp

    # Pass 2: Always pin the first User message (original goal!) + keep as many newest turns as fit
    first_part = compressed[0]
    if len(first_part) > 2500:
        first_part = first_part[:2400].rstrip() + "\n... [goal condensed]"
    rem_budget = max(2000, budget - len(first_part) - 120)

    kept_tail: list[str] = []
    used = 0
    for part in reversed(compressed[1:]):
        if len(part) > rem_budget - 200 and not kept_tail:
            # Even if the single newest tool result is huge, keep head+tail so goal + context stay intact
            half = max(1000, (rem_budget - 200) // 2)
            part = part[:half].rstrip() + "\n... [large tool output middle trimmed] ...\n" + part[-half:].lstrip()
        cost = len(part) + (2 if kept_tail else 0)
        if kept_tail and used + cost > rem_budget:
            break
        kept_tail.append(part)
        used += cost
    kept_tail.reverse()

    omitted = len(compressed) - 1 - len(kept_tail)
    pieces = [first_part]
    if omitted > 0:
        pieces.append(f"[{omitted} middle turn(s) omitted; original goal above and latest turns below are intact]")
    pieces.extend(kept_tail)
    return "\n\n".join(pieces)


def build_prompt_blocks(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    response_format: dict[str, Any] | None = None,
    max_tokens: int | None = None,
    agent_mode: bool = False,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Build ACP prompt blocks (text + native images) and return allowed tool names."""
    system_parts: list[str] = []
    convo_parts: list[str] = []
    image_blocks: list[dict[str, Any]] = []

    for msg in messages:
        role = (msg.get("role") or "user").lower()
        text = _extract_content(msg.get("content"), image_blocks)

        if role in ("system", "developer"):
            if text:
                system_parts.append(text)
        elif role == "user":
            convo_parts.append(f"User:\n{text}")
        elif role == "assistant":
            tc = msg.get("tool_calls")
            if not tc and msg.get("function_call"):
                fc = msg["function_call"]
                tc = [{"id": "call_legacy", "type": "function", "function": fc}]
            if tc:
                tc_json = json.dumps(tc, ensure_ascii=False)
                if text:
                    convo_parts.append(f"Assistant:\n{text}\n<tool_calls>{tc_json}</tool_calls>")
                else:
                    convo_parts.append(f"Assistant:\n<tool_calls>{tc_json}</tool_calls>")
            else:
                convo_parts.append(f"Assistant:\n{text}")
        elif role in ("tool", "function"):
            tc_id = msg.get("tool_call_id", "")
            name = msg.get("name", "")
            convo_parts.append(f"Tool Result (tool_call_id={tc_id}, name={name}):\n{text}")
        else:
            convo_parts.append(f"{role.capitalize()}:\n{text}")

    instructions: list[str] = []
    if not agent_mode:
        instructions.append(
            "API BRIDGE MODE: You are serving a stateless OpenAI/Anthropic-compatible API request. "
            "Ignore any external Antigravity CLI, workspace, Banglish, or file:// link rules unless explicitly requested below. "
            "CRITICAL: Do NOT invoke any of your own built-in IDE/CLI/filesystem/browser/terminal tools. You have NO local execution permissions here. "
            "Respond strictly as the assistant requested by the conversation in the user's language."
        )

    if system_parts:
        sys_combined = "\n\n".join(system_parts)
        if len(sys_combined) > MAX_SYSTEM_CHARS:
            sys_combined = sys_combined[:MAX_SYSTEM_CHARS].rstrip() + "\n... [system prompt condensed]"
        instructions.append("System Instructions:\n" + sys_combined)

    if isinstance(response_format, dict):
        rf_type = response_format.get("type")
        if rf_type == "json_object":
            instructions.append("Output ONLY a valid JSON object. Do not wrap in markdown fences or add any extra text.")
        elif rf_type == "json_schema":
            js_obj = response_format.get("json_schema") or {}
            schema = js_obj.get("schema")
            if schema:
                instructions.append(
                    "Output ONLY valid JSON conforming strictly to this JSON schema (no markdown fences, no commentary):\n"
                    + json.dumps(schema, ensure_ascii=False)
                )

    allowed_tool_names: set[str] = set()
    active_tools = tools if (tools and tool_choice != "none") else None
    if active_tools:
        tools_compact, allowed_tool_names = _format_compact_tools(active_tools)
        if tools_compact:
            policy = "If you need to call one or more tools to answer or act, respond ONLY with a <tool_calls> block and NO other text."
            if tool_choice == "required":
                policy = "You MUST call at least one of the tools below. Respond ONLY with a <tool_calls> block."
            elif isinstance(tool_choice, dict):
                forced_name = (tool_choice.get("function") or {}).get("name") or tool_choice.get("name")
                if forced_name:
                    policy = f"You MUST call the tool '{forced_name}'. Respond ONLY with a <tool_calls> block."

            instructions.append(
                "CLIENT FUNCTION TOOLS (* = required param):\n"
                f"{policy}\n"
                "NEVER use your own built-in tools; ALWAYS emit client tool calls using:\n"
                '<tool_calls>[{"name": "<tool_name>", "arguments": {<json_arguments>}}]</tool_calls>\n'
                f"{tools_compact}"
            )

    if max_tokens and max_tokens > 0:
        instructions.append(f"Keep your response concise (target under ~{max_tokens} tokens).")

    header = "\n\n".join(instructions)
    convo_budget = max(4000, MAX_PROMPT_CHARS - len(header) - 100)
    body = _fit_conversation_to_budget(convo_parts, convo_budget)

    if len(convo_parts) == 1 and convo_parts[0].startswith("User:\n"):
        user_only = body.removeprefix("User:\n")
        prompt_text = f"{header}\n\n---\nUser:\n{user_only}" if header else user_only
    else:
        prompt_text = f"{header}\n\n---\nConversation:\n{body}\n\nRespond as Assistant:" if header else body

    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    blocks.extend(image_blocks)
    return blocks, allowed_tool_names


async def prepare_session_prompt(
    messages: list[dict[str, Any]],
    *,
    daemon: ACPDaemon,
    daemon_tag: str,
    model: str,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    response_format: dict[str, Any] | None = None,
    max_tokens: int | None = None,
    agent_mode: bool = False,
    explicit_conversation_id: str | None = None,
) -> tuple[str | None, list[dict[str, Any]], set[str], Any]:
    """Use warm ACP session continuation cache for multi-turn agent loops so `agy` retains
    its full native 1M-token context across 30+ turns without re-sending or truncating history.
    """
    sys_parts: list[str] = []
    convo_msgs: list[dict[str, Any]] = []
    for m in messages:
        r = (m.get("role") or "user").lower()
        if r in ("system", "developer"):
            sys_parts.append(str(m.get("content") or ""))
        else:
            convo_msgs.append(m)

    sys_sig = hashlib.sha256("\n".join(sys_parts).encode("utf-8", errors="ignore")).hexdigest()[:16]
    active_tools = tools if (tools and tool_choice != "none") else None
    tools_compact, allowed_tool_names = _format_compact_tools(active_tools) if active_tools else ("", set())
    tools_sig = hashlib.sha256(tools_compact.encode("utf-8", errors="ignore")).hexdigest()[:16]

    cached_sid: str | None = None
    delta_msgs = convo_msgs
    if not explicit_conversation_id:
        cached_sid, delta_msgs = await session_cache.claim_for_continuation(
            daemon=daemon,
            daemon_tag=daemon_tag,
            model=model,
            system_sig=sys_sig,
            tools_sig=tools_sig,
            convo_messages=convo_msgs,
        )

    if cached_sid:
        # Build a lightweight delta prompt containing ONLY the new turn(s) since last assistant reply!
        delta_parts: list[str] = []
        delta_images: list[dict[str, Any]] = []
        for m in delta_msgs:
            role = (m.get("role") or "user").lower()
            text = _extract_content(m.get("content"), delta_images)
            if role in ("tool", "function"):
                tc_id = m.get("tool_call_id", "")
                name = m.get("name", "")
                delta_parts.append(f"Tool Result (tool_call_id={tc_id}, name={name}):\n{text}")
            elif role == "user":
                delta_parts.append(f"User:\n{text}")
            else:
                delta_parts.append(f"{role.capitalize()}:\n{text}")
        delta_text = _fit_conversation_to_budget(delta_parts, MAX_PROMPT_CHARS - 500)
        if allowed_tool_names:
            delta_text += (
                "\n\n[Reminder: Use ONLY <tool_calls>[{\"name\": \"...\", \"arguments\": {...}}]</tool_calls> "
                "if calling client tools; never invoke built-in IDE/CLI tools.]"
            )
        prompt_blocks: list[dict[str, Any]] = [{"type": "text", "text": delta_text}]
        prompt_blocks.extend(delta_images)
        active_sid = cached_sid
    else:
        prompt_blocks, allowed_tool_names = build_prompt_blocks(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            max_tokens=max_tokens,
            agent_mode=agent_mode,
        )
        active_sid = explicit_conversation_id

    async def store_session(sid: str | None) -> None:
        if sid and not explicit_conversation_id:
            await session_cache.store(
                daemon=daemon,
                daemon_tag=daemon_tag,
                model=model,
                system_sig=sys_sig,
                tools_sig=tools_sig,
                convo_messages=convo_msgs,
                sid=sid,
            )

    return active_sid, prompt_blocks, allowed_tool_names, store_session


TOOL_CALLS_RE = re.compile(r"<tool_calls>\s*(.*?)\s*</tool_calls>", re.DOTALL)
FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _strip_json_fences(raw: str) -> str:
    s = raw.strip()
    m = FENCE_RE.match(s)
    return m.group(1).strip() if m else s


def parse_tool_calls(text: str, allowed_names: set[str]) -> tuple[str | None, list[dict[str, Any]] | None]:
    matches = list(TOOL_CALLS_RE.finditer(text))
    if not matches:
        return text, None

    calls: list[dict[str, Any]] = []
    for m in matches:
        inner = _strip_json_fences(m.group(1))
        try:
            parsed = json.loads(inner)
        except json.JSONDecodeError:
            continue
        items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
        for item in items:
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = fn.get("name")
            if not name or not isinstance(name, str):
                continue
            if allowed_names and name not in allowed_names:
                logger.warning("Ignoring unknown tool call '%s' not in client tools", name)
                continue
            args = fn.get("arguments", {})
            if isinstance(args, str):
                # Validate JSON string; if valid keep as-is, else wrap
                try:
                    json.loads(args)
                    args_str = args
                except json.JSONDecodeError:
                    args_str = json.dumps({"raw": args}, ensure_ascii=False)
            else:
                args_str = json.dumps(args if args is not None else {}, ensure_ascii=False)
            calls.append(
                {
                    "id": item.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                }
            )

    if not calls:
        return text, None

    remaining = TOOL_CALLS_RE.sub("", text).strip()
    return (remaining or None), calls


def apply_stop_sequences(text: str, stop: str | list[str] | None) -> tuple[str, bool]:
    if not stop:
        return text, False
    stops = [stop] if isinstance(stop, str) else [s for s in stop if isinstance(s, str) and s]
    earliest: int | None = None
    for s in stops:
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], True
    return text, False


def map_usage(raw_usage: dict[str, Any] | None) -> dict[str, Any]:
    u = raw_usage or {}
    prompt_tokens = int(u.get("inputTokens") or u.get("input_tokens") or 0)
    completion_tokens = int(u.get("outputTokens") or u.get("output_tokens") or 0)
    thinking_tokens = int(u.get("thoughtTokens") or u.get("thinking_tokens") or 0)
    cache_read = int(u.get("cachedReadTokens") or u.get("cache_read_tokens") or 0)
    total_tokens = int(u.get("totalTokens") or u.get("total_tokens") or (prompt_tokens + completion_tokens))
    out: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    if cache_read:
        out["prompt_tokens_details"] = {"cached_tokens": cache_read}
    if thinking_tokens:
        out["completion_tokens_details"] = {"reasoning_tokens": thinking_tokens}
    return out


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "service": "agy2api",
        "version": "2.0.0",
        "backend": "agy-acp-warm-daemon",
        "status": "ok",
        "daemon_warm": api_daemon.is_alive(),
        "default_model": DEFAULT_MODEL,
        "endpoints": [
            "GET /health",
            "GET /v1/models",
            "GET /v1/models/{model_id}",
            "POST /v1/chat/completions",
            "POST /v1/completions",
            "POST /v1/responses",
            "POST /v1/messages",
            "POST /v1/messages/count_tokens",
            "POST /v1/images/generations",
            "POST /v1/images/edits",
            "POST /v1/embeddings",
            "POST /v1/audio/speech",
            "POST /v1/audio/transcriptions",
            "POST /v1/audio/translations",
            "POST /v1/web/search",
            "POST /v1/agy/agent",
            "POST /v1/agy/browser",
            "GET /v1/agy/capabilities",
            "GET /generated/{filename}",
        ],
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "backend": "agy-acp-warm-daemon",
        "daemon_warm": api_daemon.is_alive(),
        "default_model": DEFAULT_MODEL,
    }


@app.api_route("/api/hello", methods=["GET", "HEAD"])
async def api_hello() -> JSONResponse:
    return JSONResponse(content={"status": "ok", "service": "agy2api"})


def _is_anthropic_client(request: Request) -> bool:
    ua = (request.headers.get("user-agent") or "").lower()
    return bool(request.headers.get("anthropic-version")) or ("claude" in ua) or ("anthropic" in ua)


def _make_model_entry(model_id: str, display_name: str, created: int, created_iso: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "type": "model",
        "created": created,
        "created_at": created_iso,
        "owned_by": "antigravity",
        "display_name": display_name,
        "name": display_name,
        "tier": "pro",
        "supports_tools": True,
        "supports_reasoning": True,
        "context_window": 200000,
        "max_input_tokens": 200000,
        "max_output_tokens": 32768,
        "max_tokens": 32768,
        "capabilities": ["vision", "reasoning", "tools", "streaming", "json_mode"],
        "reasoning_levels": ["low", "medium", "high"],
    }


@app.get("/v1/models")
@app.get("/models")
async def list_models(request: Request, _key: str = Depends(verify_api_key)) -> dict[str, Any]:
    models = await api_daemon.get_models()
    created = int(time.time())
    created_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(created))
    is_anth = _is_anthropic_client(request)

    data: list[dict[str, Any]] = []
    for m in models:
        mid = _to_anthropic_model_id(m["id"]) if is_anth else m["id"]
        dname = m["name"]
        data.append(_make_model_entry(mid, dname, created, created_iso))

    return {
        "object": "list",
        "data": data,
        "has_more": False,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
    }


@app.get("/v1/models/{model_id:path}")
@app.get("/models/{model_id:path}")
async def get_model(model_id: str, request: Request, _key: str = Depends(verify_api_key)) -> JSONResponse:
    models = await api_daemon.get_models()
    resolved = resolve_model(model_id)
    created = int(time.time())
    created_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(created))
    for m in models:
        if m["id"] == model_id or m["id"] == resolved:
            return JSONResponse(content=_make_model_entry(model_id, m["name"], created, created_iso))
    return openai_error(
        f"The model '{model_id}' does not exist.",
        status_code=404,
        err_type="invalid_request_error",
        code="model_not_found",
        param="model",
    )


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(
    request: Request,
    _key: str = Depends(verify_api_key),
    x_agy_agent_mode: str | None = Header(default=None),
    x_agy_conversation_id: str | None = Header(default=None),
) -> Any:
    try:
        body = await request.json()
    except Exception:
        return openai_error("Invalid JSON request body.", status_code=400)

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return openai_error("'messages' must be a non-empty list.", status_code=400, param="messages")

    resolved_model = resolve_model(body.get("model") or DEFAULT_MODEL)
    stream = bool(body.get("stream", False))
    stream_options = body.get("stream_options") or {}
    include_usage = bool(stream_options.get("include_usage", False))
    tools, tool_choice = normalize_tools(body)
    response_format = body.get("response_format")
    stop = body.get("stop")
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
    agent_mode = bool(body.get("agent_mode")) or (str(x_agy_agent_mode or "").lower() in ("1", "true", "yes"))
    conversation_id = body.get("conversation_id") or x_agy_conversation_id

    daemon = agent_daemon if agent_mode else api_daemon
    daemon_tag = "agent" if agent_mode else "api"
    active_sid, prompt_blocks, allowed_tool_names, store_session = await prepare_session_prompt(
        messages,
        daemon=daemon,
        daemon_tag=daemon_tag,
        model=resolved_model,
        tools=tools,
        tool_choice=tool_choice,
        response_format=response_format,
        max_tokens=max_tokens,
        agent_mode=agent_mode,
        explicit_conversation_id=conversation_id,
    )

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    expect_json = isinstance(response_format, dict) and response_format.get("type") in ("json_object", "json_schema")
    has_active_tools = bool(allowed_tool_names)

    # Real-time streaming when no client tools are attached (and not strict JSON cleanup)
    if stream and not has_active_tools:
        async def sse_generator() -> AsyncIterator[str]:
            init_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": resolved_model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(init_chunk, ensure_ascii=False)}\n\n"

            final_usage: dict[str, Any] | None = None
            accumulated = ""
            stream_sid: str | None = active_sid

            try:
                async with _CONCURRENCY_SEM:
                    async for ev in daemon.run_prompt_stream(
                        model=resolved_model,
                        prompt_blocks=prompt_blocks,
                        conversation_id=active_sid,
                        keep_alive=True,
                    ):
                        etype = ev.get("type")
                        if etype == "init":
                            stream_sid = ev.get("session_id") or stream_sid
                        elif etype == "thought":
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": resolved_model,
                                "choices": [
                                    {"index": 0, "delta": {"reasoning_content": ev["text"]}, "finish_reason": None}
                                ],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif etype == "text":
                            td = ev["text"]
                            accumulated += td
                            if stop:
                                trimmed, hit_stop = apply_stop_sequences(accumulated, stop)
                                if hit_stop:
                                    extra = trimmed[len(accumulated) - len(td) :]
                                    if extra:
                                        chunk = {
                                            "id": completion_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": resolved_model,
                                            "choices": [
                                                {"index": 0, "delta": {"content": extra}, "finish_reason": None}
                                            ],
                                        }
                                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                                    break
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": resolved_model,
                                "choices": [{"index": 0, "delta": {"content": td}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif etype == "done":
                            stream_sid = ev.get("session_id") or stream_sid
                            final_usage = map_usage(ev.get("usage"))
                            await store_session(stream_sid)
            except Exception as exc:
                logger.exception("Stream error: %s", exc)
                err_chunk = {"error": {"message": str(exc), "type": "server_error", "code": "acp_error"}}
                yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                return

            done_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": resolved_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n"

            if include_usage and final_usage:
                usage_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resolved_model,
                    "choices": [],
                    "usage": final_usage,
                }
                yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            sse_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Buffered execution (non-streaming OR streaming with client tool_calls)
    text_parts: list[str] = []
    thought_parts: list[str] = []
    final_usage = map_usage(None)
    result_sid: str | None = None

    try:
        async with _CONCURRENCY_SEM:
            async for ev in daemon.run_prompt_stream(
                model=resolved_model,
                prompt_blocks=prompt_blocks,
                conversation_id=active_sid,
                keep_alive=True,
            ):
                etype = ev.get("type")
                if etype == "init":
                    result_sid = ev.get("session_id")
                elif etype == "thought":
                    thought_parts.append(ev["text"])
                elif etype == "text":
                    text_parts.append(ev["text"])
                elif etype == "done":
                    result_sid = ev.get("session_id") or result_sid
                    final_usage = map_usage(ev.get("usage"))
                    await store_session(result_sid)
    except asyncio.TimeoutError:
        return openai_error(
            f"Request timed out after {REQUEST_TIMEOUT}s.",
            status_code=504,
            err_type="timeout_error",
            code="timeout",
        )
    except Exception as exc:
        logger.exception("ACP execution error: %s", exc)
        return openai_error(
            f"Antigravity backend error: {exc}",
            status_code=502,
            err_type="server_error",
            code="acp_error",
        )

    full_text = "".join(text_parts).rstrip("\n")
    full_text, _ = apply_stop_sequences(full_text, stop)

    finish_reason = "stop"
    tool_calls = None
    content_out: str | None = full_text

    if has_active_tools:
        content_out, tool_calls = parse_tool_calls(full_text, allowed_tool_names)
        if tool_calls:
            finish_reason = "tool_calls"
    elif expect_json and content_out:
        content_out = _strip_json_fences(content_out)

    # OpenAI-spec compliant SSE streaming for tool-calling agents (Hermes, OpenClaw, Rakazo, Vercel AI SDK, OpenAI SDK)
    if stream:
        async def tool_aware_sse() -> AsyncIterator[str]:
            # 1. Initial assistant role chunk
            yield f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': resolved_model, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': None if tool_calls and not content_out else ''}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"

            # 2. Optional reasoning chunk
            if thought_parts:
                yield f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': resolved_model, 'choices': [{'index': 0, 'delta': {'reasoning_content': ''.join(thought_parts)}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"

            # 3. Text content if present
            if content_out:
                yield f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': resolved_model, 'choices': [{'index': 0, 'delta': {'content': content_out}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"

            # 4. Structured OpenAI streaming tool_calls deltas (name/id chunk -> arguments chunk)
            if tool_calls:
                for idx, tc in enumerate(tool_calls):
                    head_delta = {
                        "tool_calls": [
                            {
                                "index": idx,
                                "id": tc["id"],
                                "type": "function",
                                "function": {"name": tc["function"]["name"], "arguments": ""},
                            }
                        ]
                    }
                    yield f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': resolved_model, 'choices': [{'index': 0, 'delta': head_delta, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"

                    args_delta = {
                        "tool_calls": [
                            {
                                "index": idx,
                                "function": {"arguments": tc["function"]["arguments"]},
                            }
                        ]
                    }
                    yield f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': resolved_model, 'choices': [{'index': 0, 'delta': args_delta, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"

            # 5. Finish chunk
            yield f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': resolved_model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish_reason}]}, ensure_ascii=False)}\n\n"

            if include_usage:
                yield f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': resolved_model, 'choices': [], 'usage': final_usage}, ensure_ascii=False)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            tool_aware_sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    message_obj: dict[str, Any] = {"role": "assistant", "content": content_out}
    if thought_parts:
        message_obj["reasoning_content"] = "".join(thought_parts)
    if tool_calls:
        message_obj["tool_calls"] = tool_calls

    resp_headers = {}
    if result_sid and conversation_id:
        resp_headers["X-AGY-Conversation-ID"] = result_sid

    return JSONResponse(
        content={
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": resolved_model,
            "choices": [
                {
                    "index": 0,
                    "message": message_obj,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": final_usage,
        },
        headers=resp_headers,
    )


@app.post("/v1/completions")
@app.post("/completions")
async def legacy_completions(request: Request, _key: str = Depends(verify_api_key)) -> Any:
    try:
        body = await request.json()
    except Exception:
        return openai_error("Invalid JSON request body.", status_code=400)

    raw_prompt = body.get("prompt")
    if isinstance(raw_prompt, list):
        prompt_str = "\n".join(str(p) for p in raw_prompt)
    elif isinstance(raw_prompt, str):
        prompt_str = raw_prompt
    else:
        return openai_error("'prompt' must be a string or list of strings.", status_code=400, param="prompt")

    resolved_model = resolve_model(body.get("model") or DEFAULT_MODEL)
    stream = bool(body.get("stream", False))
    stop = body.get("stop")
    max_tokens = body.get("max_tokens")

    prompt_blocks, _ = build_prompt_blocks(
        [{"role": "user", "content": prompt_str}],
        max_tokens=max_tokens,
    )
    comp_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if stream:
        async def sse_gen() -> AsyncIterator[str]:
            async with _CONCURRENCY_SEM:
                async for ev in api_daemon.run_prompt_stream(model=resolved_model, prompt_blocks=prompt_blocks):
                    if ev.get("type") == "text":
                        chunk = {
                            "id": comp_id,
                            "object": "text_completion",
                            "created": created,
                            "model": resolved_model,
                            "choices": [{"text": ev["text"], "index": 0, "logprobs": None, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            done = {
                "id": comp_id,
                "object": "text_completion",
                "created": created,
                "model": resolved_model,
                "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            sse_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    text_parts: list[str] = []
    final_usage = map_usage(None)
    async with _CONCURRENCY_SEM:
        async for ev in api_daemon.run_prompt_stream(model=resolved_model, prompt_blocks=prompt_blocks):
            if ev.get("type") == "text":
                text_parts.append(ev["text"])
            elif ev.get("type") == "done":
                final_usage = map_usage(ev.get("usage"))

    final_text, _ = apply_stop_sequences("".join(text_parts).rstrip("\n"), stop)
    return JSONResponse(
        content={
            "id": comp_id,
            "object": "text_completion",
            "created": created,
            "model": resolved_model,
            "choices": [{"text": final_text, "index": 0, "logprobs": None, "finish_reason": "stop"}],
            "usage": final_usage,
        }
    )


@app.post("/v1/responses")
@app.post("/responses")
async def responses_api(request: Request, _key: str = Depends(verify_api_key)) -> Any:
    """OpenAI Responses API compatibility endpoint."""
    try:
        body = await request.json()
    except Exception:
        return openai_error("Invalid JSON request body.", status_code=400)

    resolved_model = resolve_model(body.get("model") or DEFAULT_MODEL)
    raw_input = body.get("input")
    instructions = body.get("instructions")

    messages: list[dict[str, Any]] = []
    if instructions:
        messages.append({"role": "system", "content": str(instructions)})

    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                messages.append({"role": item.get("role", "user"), "content": item.get("content", "")})
    else:
        return openai_error("'input' is required.", status_code=400, param="input")

    prompt_blocks, _ = build_prompt_blocks(messages)
    resp_id = f"resp_{uuid.uuid4().hex[:24]}"
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    text_parts: list[str] = []
    raw_usage: dict[str, Any] = {}
    async with _CONCURRENCY_SEM:
        async for ev in api_daemon.run_prompt_stream(model=resolved_model, prompt_blocks=prompt_blocks):
            if ev.get("type") == "text":
                text_parts.append(ev["text"])
            elif ev.get("type") == "done":
                raw_usage = ev.get("usage") or {}

    final_text = "".join(text_parts).rstrip("\n")
    in_tok = int(raw_usage.get("inputTokens") or 0)
    out_tok = int(raw_usage.get("outputTokens") or 0)
    tot_tok = int(raw_usage.get("totalTokens") or (in_tok + out_tok))

    return JSONResponse(
        content={
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": "completed",
            "model": resolved_model,
            "output_text": final_text,
            "output": [
                {
                    "id": msg_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": final_text, "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": tot_tok,
            },
        }
    )


# ---------------------------------------------------------------------------
# Anthropic Messages API Compatibility (/v1/messages & /v1/messages/count_tokens)
# ---------------------------------------------------------------------------
def anthropic_error(
    message: str,
    status_code: int = 400,
    err_type: str = "invalid_request_error",
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"type": "error", "error": {"type": err_type, "message": message}},
    )


def _anthropic_sse(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _anthropic_system_to_text(system: Any) -> str:
    if not system:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for blk in system:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(str(blk.get("text", "")))
        return "\n\n".join(p for p in parts if p)
    return str(system)


def _anthropic_messages_to_openai(
    system: Any,
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert Anthropic messages + system into OpenAI-style messages for our unified prompt builder."""
    out: list[dict[str, Any]] = []
    sys_text = _anthropic_system_to_text(system)
    if sys_text:
        out.append({"role": "system", "content": sys_text})

    for msg in messages:
        role = (msg.get("role") or "user").lower()
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            out.append({"role": role, "content": str(content or "")})
            continue

        # Anthropic user messages can contain mixed text, image, and tool_result blocks
        # Anthropic assistant messages can contain mixed thinking, text, and tool_use blocks
        text_and_img_parts: list[dict[str, Any]] = []
        assistant_tool_calls: list[dict[str, Any]] = []
        tool_result_msgs: list[dict[str, Any]] = []

        for blk in content:
            if isinstance(blk, str):
                text_and_img_parts.append({"type": "text", "text": blk})
                continue
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type", "")
            if btype == "text":
                text_and_img_parts.append({"type": "text", "text": str(blk.get("text", ""))})
            elif btype == "image":
                src = blk.get("source") or {}
                stype = src.get("type")
                if stype == "base64" and src.get("data"):
                    media_type = src.get("media_type", "image/png")
                    text_and_img_parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{src['data']}"}}
                    )
                elif stype == "url" and src.get("url"):
                    text_and_img_parts.append({"type": "image_url", "image_url": {"url": src["url"]}})
            elif btype == "tool_use":
                tid = blk.get("id") or f"toolu_{uuid.uuid4().hex[:24]}"
                tname = blk.get("name", "")
                tinput = blk.get("input", {})
                assistant_tool_calls.append(
                    {
                        "id": tid,
                        "type": "function",
                        "function": {
                            "name": tname,
                            "arguments": json.dumps(tinput, ensure_ascii=False) if not isinstance(tinput, str) else tinput,
                        },
                    }
                )
            elif btype == "tool_result":
                tuid = blk.get("tool_use_id", "")
                is_err = bool(blk.get("is_error", False))
                raw_tr = blk.get("content", "")
                if isinstance(raw_tr, list):
                    tr_parts = []
                    for sub in raw_tr:
                        if isinstance(sub, str):
                            tr_parts.append(sub)
                        elif isinstance(sub, dict) and sub.get("type") == "text":
                            tr_parts.append(str(sub.get("text", "")))
                    tr_text = "\n".join(tr_parts)
                else:
                    tr_text = str(raw_tr)
                if is_err:
                    tr_text = f"[ERROR] {tr_text}"
                tool_result_msgs.append({"role": "tool", "tool_call_id": tuid, "name": "", "content": tr_text})
            elif btype == "thinking":
                # Skip historical thinking blocks to keep prompt clean
                continue

        if role == "assistant":
            msg_obj: dict[str, Any] = {"role": "assistant", "content": text_and_img_parts or ""}
            if assistant_tool_calls:
                msg_obj["tool_calls"] = assistant_tool_calls
            out.append(msg_obj)
        else:
            # Emit tool_result blocks first (as role=tool), then any user text/images
            out.extend(tool_result_msgs)
            if text_and_img_parts:
                out.append({"role": role, "content": text_and_img_parts})

    return out


def _anthropic_tools_to_openai(
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
) -> tuple[list[dict[str, Any]] | None, Any]:
    if not tools:
        return None, None
    oa_tools: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        oa_tools.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    oa_choice: Any = "auto"
    if isinstance(tool_choice, dict):
        ctype = tool_choice.get("type")
        if ctype == "auto":
            oa_choice = "auto"
        elif ctype == "any":
            oa_choice = "required"
        elif ctype == "none":
            oa_choice = "none"
        elif ctype == "tool" and tool_choice.get("name"):
            oa_choice = {"type": "function", "function": {"name": tool_choice["name"]}}
    elif isinstance(tool_choice, str):
        oa_choice = tool_choice
    return (oa_tools or None), oa_choice


@app.post("/v1/messages/count_tokens")
@app.post("/messages/count_tokens")
async def anthropic_count_tokens(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return anthropic_error("Invalid JSON request body.", status_code=400)

    payload_str = json.dumps(
        {
            "system": body.get("system"),
            "messages": body.get("messages"),
            "tools": body.get("tools"),
        },
        ensure_ascii=False,
    )
    est_tokens = max(1, len(payload_str) // 4)
    return JSONResponse(content={"input_tokens": est_tokens})


@app.post("/v1/messages")
@app.post("/messages")
async def anthropic_messages(
    request: Request,
    _key: str = Depends(verify_api_key),
    x_agy_agent_mode: str | None = Header(default=None),
    x_agy_conversation_id: str | None = Header(default=None),
) -> Any:
    try:
        body = await request.json()
    except Exception:
        return anthropic_error("Invalid JSON request body.", status_code=400)

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        return anthropic_error("'messages' must be a non-empty list.", status_code=400)

    requested_model = body.get("model") or DEFAULT_MODEL
    resolved_model = resolve_model(requested_model)
    stream = bool(body.get("stream", False))
    max_tokens = body.get("max_tokens")
    stop_sequences = body.get("stop_sequences")
    agent_mode = bool(body.get("agent_mode")) or (str(x_agy_agent_mode or "").lower() in ("1", "true", "yes"))
    conversation_id = body.get("conversation_id") or x_agy_conversation_id

    oa_messages = _anthropic_messages_to_openai(body.get("system"), raw_messages)
    oa_tools, oa_tool_choice = _anthropic_tools_to_openai(body.get("tools"), body.get("tool_choice"))

    daemon = agent_daemon if agent_mode else api_daemon
    daemon_tag = "agent" if agent_mode else "api"
    active_sid, prompt_blocks, allowed_tool_names, store_session = await prepare_session_prompt(
        oa_messages,
        daemon=daemon,
        daemon_tag=daemon_tag,
        model=resolved_model,
        tools=oa_tools,
        tool_choice=oa_tool_choice,
        max_tokens=max_tokens,
        agent_mode=agent_mode,
        explicit_conversation_id=conversation_id,
    )

    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    has_active_tools = bool(allowed_tool_names)

    # Real-time Anthropic SSE streaming when no client tools are attached
    if stream and not has_active_tools:
        async def anth_sse_stream() -> AsyncIterator[str]:
            yield _anthropic_sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": requested_model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                },
            )

            block_index = 0
            text_block_open = False
            thought_block_open = False
            accumulated = ""
            stop_reason = "end_turn"
            hit_stop_seq: str | None = None
            out_tokens = 0
            stream_sid: str | None = active_sid

            try:
                async with _CONCURRENCY_SEM:
                    async for ev in daemon.run_prompt_stream(
                        model=resolved_model,
                        prompt_blocks=prompt_blocks,
                        conversation_id=active_sid,
                        keep_alive=True,
                    ):
                        etype = ev.get("type")
                        if etype == "init":
                            stream_sid = ev.get("session_id") or stream_sid
                        elif etype == "thought":
                            if not thought_block_open:
                                thought_block_open = True
                                yield _anthropic_sse(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": block_index,
                                        "content_block": {"type": "thinking", "thinking": ""},
                                    },
                                )
                            yield _anthropic_sse(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": block_index,
                                    "delta": {"type": "thinking_delta", "thinking": ev["text"]},
                                },
                            )
                        elif etype == "text":
                            if thought_block_open:
                                yield _anthropic_sse(
                                    "content_block_stop",
                                    {"type": "content_block_stop", "index": block_index},
                                )
                                thought_block_open = False
                                block_index += 1
                            if not text_block_open:
                                text_block_open = True
                                yield _anthropic_sse(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": block_index,
                                        "content_block": {"type": "text", "text": ""},
                                    },
                                )
                            td = ev["text"]
                            accumulated += td
                            if stop_sequences:
                                trimmed, hit_stop = apply_stop_sequences(accumulated, stop_sequences)
                                if hit_stop:
                                    extra = trimmed[len(accumulated) - len(td) :]
                                    if extra:
                                        yield _anthropic_sse(
                                            "content_block_delta",
                                            {
                                                "type": "content_block_delta",
                                                "index": block_index,
                                                "delta": {"type": "text_delta", "text": extra},
                                            },
                                        )
                                    stop_reason = "stop_sequence"
                                    break
                            yield _anthropic_sse(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": block_index,
                                    "delta": {"type": "text_delta", "text": td},
                                },
                            )
                        elif etype == "done":
                            stream_sid = ev.get("session_id") or stream_sid
                            u = ev.get("usage") or {}
                            out_tokens = int(u.get("outputTokens") or u.get("output_tokens") or 0)
                            await store_session(stream_sid)
            except Exception as exc:
                logger.exception("Anthropic stream error: %s", exc)
                yield _anthropic_sse(
                    "error",
                    {"type": "error", "error": {"type": "api_error", "message": str(exc)}},
                )
                return

            if thought_block_open:
                yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_index})
                block_index += 1
            if text_block_open:
                yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_index})
                block_index += 1

            yield _anthropic_sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": hit_stop_seq},
                    "usage": {"output_tokens": out_tokens},
                },
            )
            yield _anthropic_sse("message_stop", {"type": "message_stop"})

        return StreamingResponse(
            anth_sse_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Buffered execution (non-streaming OR streaming with tool_use)
    text_parts: list[str] = []
    thought_parts: list[str] = []
    raw_usage: dict[str, Any] = {}
    result_sid: str | None = active_sid

    try:
        async with _CONCURRENCY_SEM:
            async for ev in daemon.run_prompt_stream(
                model=resolved_model,
                prompt_blocks=prompt_blocks,
                conversation_id=active_sid,
                keep_alive=True,
            ):
                etype = ev.get("type")
                if etype == "init":
                    result_sid = ev.get("session_id") or result_sid
                elif etype == "thought":
                    thought_parts.append(ev["text"])
                elif etype == "text":
                    text_parts.append(ev["text"])
                elif etype == "done":
                    result_sid = ev.get("session_id") or result_sid
                    raw_usage = ev.get("usage") or {}
                    await store_session(result_sid)
    except asyncio.TimeoutError:
        return anthropic_error(f"Request timed out after {REQUEST_TIMEOUT}s.", status_code=504, err_type="api_error")
    except Exception as exc:
        logger.exception("Anthropic ACP error: %s", exc)
        return anthropic_error(f"Antigravity backend error: {exc}", status_code=502, err_type="api_error")

    full_text = "".join(text_parts).rstrip("\n")
    full_text, hit_stop = apply_stop_sequences(full_text, stop_sequences)

    content_blocks: list[dict[str, Any]] = []
    if thought_parts:
        content_blocks.append({"type": "thinking", "thinking": "".join(thought_parts)})

    stop_reason = "stop_sequence" if hit_stop else "end_turn"
    if has_active_tools:
        text_rem, tool_calls = parse_tool_calls(full_text, allowed_tool_names)
        if text_rem:
            content_blocks.append({"type": "text", "text": text_rem})
        if tool_calls:
            stop_reason = "tool_use"
            for tc in tool_calls:
                try:
                    inp_obj = json.loads(tc["function"]["arguments"])
                except Exception:
                    inp_obj = {"raw": tc["function"]["arguments"]}
                tid = tc["id"]
                if tid.startswith("call_"):
                    tid = "toolu_" + tid.removeprefix("call_")
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": tid,
                        "name": tc["function"]["name"],
                        "input": inp_obj if isinstance(inp_obj, dict) else {"value": inp_obj},
                    }
                )
    else:
        content_blocks.append({"type": "text", "text": full_text})

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    in_tokens = int(raw_usage.get("inputTokens") or raw_usage.get("input_tokens") or 0)
    out_tokens = int(raw_usage.get("outputTokens") or raw_usage.get("output_tokens") or 0)

    if stream:
        async def anth_tool_sse() -> AsyncIterator[str]:
            yield _anthropic_sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": requested_model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": in_tokens, "output_tokens": 0},
                    },
                },
            )

            for idx, blk in enumerate(content_blocks):
                btype = blk["type"]
                if btype == "thinking":
                    yield _anthropic_sse(
                        "content_block_start",
                        {"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}},
                    )
                    yield _anthropic_sse(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": blk["thinking"]}},
                    )
                    yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": idx})
                elif btype == "text":
                    yield _anthropic_sse(
                        "content_block_start",
                        {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}},
                    )
                    yield _anthropic_sse(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": blk["text"]}},
                    )
                    yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": idx})
                elif btype == "tool_use":
                    yield _anthropic_sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": blk["id"],
                                "name": blk["name"],
                                "input": {},
                            },
                        },
                    )
                    yield _anthropic_sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": json.dumps(blk["input"], ensure_ascii=False),
                            },
                        },
                    )
                    yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": idx})

            yield _anthropic_sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": out_tokens},
                },
            )
            yield _anthropic_sse("message_stop", {"type": "message_stop"})

        return StreamingResponse(
            anth_tool_sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return JSONResponse(
        content={
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": requested_model,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
            },
        }
    )


# ---------------------------------------------------------------------------
# Extended AGY Capabilities: Images, Web Search, Browser, Agent & Discovery
# ---------------------------------------------------------------------------
IMAGE_PATH_RE = re.compile(r"(/[^\s\"'<>`\]\)]+\.(?:png|jpg|jpeg|webp))", re.IGNORECASE)


def _find_generated_images(text: str, expected_dir: Path, since_ts: float) -> list[Path]:
    """Find newly created image files referenced in agent output or created in expected_dir."""
    found: list[Path] = []
    seen: set[str] = set()

    # 1. Explicit paths mentioned in agent reply
    for m in IMAGE_PATH_RE.finditer(text):
        p = Path(m.group(1).removeprefix("file://"))
        if p.is_file() and str(p) not in seen:
            seen.add(str(p))
            found.append(p)

    # 2. Newly created files in expected_dir
    if expected_dir.exists():
        for p in sorted(expected_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                if p.stat().st_mtime >= since_ts - 2 and str(p) not in seen:
                    seen.add(str(p))
                    found.append(p)

    return found


def _publish_generated_file(src: Path) -> tuple[str, Path]:
    """Ensure file lives in GENERATED_DIR with a clean web-safe filename."""
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    if src.parent.resolve() == GENERATED_DIR.resolve():
        return src.name, src
    ext = src.suffix.lower() or ".png"
    fname = f"img_{uuid.uuid4().hex[:16]}{ext}"
    dest = GENERATED_DIR / fname
    dest.write_bytes(src.read_bytes())
    return fname, dest


@app.api_route("/generated/{filename}", methods=["GET", "HEAD"])
@app.api_route("/v1/files/generated/{filename}", methods=["GET", "HEAD"])
async def serve_generated_file(filename: str) -> Any:
    safe_name = Path(filename).name
    target = GENERATED_DIR / safe_name
    if not target.is_file():
        return openai_error("Generated file not found.", status_code=404, code="not_found")
    media_type = mimetypes.guess_type(str(target))[0] or "image/png"
    return FileResponse(str(target), media_type=media_type)


@app.post("/v1/images/generations")
@app.post("/images/generations")
async def images_generations(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> Any:
    """OpenAI-compatible Image Generation API backed by agy's native image generator."""
    try:
        body = await request.json()
    except Exception:
        return openai_error("Invalid JSON request body.", status_code=400)

    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        return openai_error("'prompt' is required.", status_code=400, param="prompt")

    n = max(1, min(int(body.get("n") or 1), 4))
    size = str(body.get("size") or "1024x1024")
    quality = str(body.get("quality") or "standard")
    response_format = str(body.get("response_format") or "url").lower()
    model = resolve_model(body.get("agy_model") or "gemini-3.8-flash-medium")

    out_paths = [GENERATED_DIR / f"gen_{uuid.uuid4().hex[:16]}.png" for _ in range(n)]
    paths_str = "\n".join(f"- {p}" for p in out_paths)
    since_ts = time.time()

    gen_prompt = (
        f"Generate {n} high-quality image(s) using your built-in image generation tool (generate_image or image-generator).\n"
        f"Prompt: {prompt}\n"
        f"Target size/aspect: {size} (quality: {quality}).\n"
        f"Save or copy the generated image file(s) to these exact absolute path(s):\n{paths_str}\n"
        "After saving, reply ONLY with the absolute file path(s), one per line."
    )

    text_parts: list[str] = []
    try:
        async with _CONCURRENCY_SEM:
            async for ev in agent_daemon.run_prompt_stream(
                model=model,
                prompt_blocks=[{"type": "text", "text": gen_prompt}],
                cwd=AGENT_WORKSPACE,
            ):
                if ev.get("type") == "text":
                    text_parts.append(ev["text"])
    except Exception as exc:
        logger.exception("Image generation error: %s", exc)
        return openai_error(f"Image generation failed: {exc}", status_code=502, err_type="server_error")

    reply_text = "".join(text_parts).strip()
    found_files = _find_generated_images(reply_text, GENERATED_DIR, since_ts)
    if not found_files:
        return openai_error(
            f"Image generation did not produce an image file. Agent reply: {reply_text[:400]}",
            status_code=502,
            err_type="server_error",
        )

    data_items: list[dict[str, Any]] = []
    for fpath in found_files[:n]:
        fname, pub_path = _publish_generated_file(fpath)
        item: dict[str, Any] = {"revised_prompt": prompt}
        if response_format == "b64_json":
            item["b64_json"] = base64.b64encode(pub_path.read_bytes()).decode("ascii")
        else:
            item["url"] = f"{PUBLIC_BASE_URL}/generated/{fname}"
            item["b64_json"] = base64.b64encode(pub_path.read_bytes()).decode("ascii")
        data_items.append(item)

    return JSONResponse(content={"created": int(time.time()), "data": data_items})


@app.post("/v1/images/edits")
@app.post("/images/edits")
async def images_edits(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> Any:
    """OpenAI-compatible Image Edit API (accepts multipart/form-data or JSON)."""
    ctype = (request.headers.get("content-type") or "").lower()
    src_path: Path | None = None
    prompt = ""
    size = "1024x1024"
    response_format = "url"

    try:
        if "multipart/form-data" in ctype:
            form = await request.form()
            prompt = str(form.get("prompt") or "").strip()
            size = str(form.get("size") or "1024x1024")
            response_format = str(form.get("response_format") or "url").lower()
            img_file = form.get("image")
            if img_file is not None and hasattr(img_file, "read"):
                raw = await img_file.read()
                ext = Path(getattr(img_file, "filename", "input.png") or "input.png").suffix or ".png"
                src_path = UPLOAD_DIR / f"edit_in_{uuid.uuid4().hex[:12]}{ext}"
                src_path.write_bytes(raw)
        else:
            body = await request.json()
            prompt = str(body.get("prompt") or "").strip()
            size = str(body.get("size") or "1024x1024")
            response_format = str(body.get("response_format") or "url").lower()
            img_val = str(body.get("image") or body.get("image_url") or "")
            if img_val.startswith("data:"):
                b64 = img_val.split(",", 1)[1]
                src_path = UPLOAD_DIR / f"edit_in_{uuid.uuid4().hex[:12]}.png"
                src_path.write_bytes(base64.b64decode(b64))
            elif img_val.startswith(("http://", "https://")):
                req_u = urllib.request.Request(img_val, headers={"User-Agent": "agy2api/2.0"})
                with urllib.request.urlopen(req_u, timeout=20) as resp:
                    src_path = UPLOAD_DIR / f"edit_in_{uuid.uuid4().hex[:12]}.png"
                    src_path.write_bytes(resp.read())
    except Exception as exc:
        return openai_error(f"Failed to parse image edit request: {exc}", status_code=400)

    if not prompt or not src_path:
        return openai_error("Both 'image' and 'prompt' are required.", status_code=400)

    out_path = GENERATED_DIR / f"edit_out_{uuid.uuid4().hex[:16]}.png"
    since_ts = time.time()
    edit_prompt = (
        f"Edit the image located at `{src_path}` using your built-in image generation/editing tool.\n"
        f"Edit instruction: {prompt}\n"
        f"Target size: {size}.\n"
        f"Save the edited image to this exact path: `{out_path}`\n"
        "After saving, reply ONLY with the absolute output file path."
    )

    text_parts: list[str] = []
    try:
        async with _CONCURRENCY_SEM:
            async for ev in agent_daemon.run_prompt_stream(
                model="gemini-3.8-flash-medium",
                prompt_blocks=[{"type": "text", "text": edit_prompt}],
                cwd=AGENT_WORKSPACE,
            ):
                if ev.get("type") == "text":
                    text_parts.append(ev["text"])
    finally:
        try:
            src_path.unlink(missing_ok=True)
        except Exception:
            pass

    reply_text = "".join(text_parts).strip()
    found_files = _find_generated_images(reply_text, GENERATED_DIR, since_ts)
    if not found_files:
        return openai_error(f"Image edit failed. Reply: {reply_text[:400]}", status_code=502, err_type="server_error")

    fname, pub_path = _publish_generated_file(found_files[0])
    item: dict[str, Any] = {"revised_prompt": prompt}
    if response_format == "b64_json":
        item["b64_json"] = base64.b64encode(pub_path.read_bytes()).decode("ascii")
    else:
        item["url"] = f"{PUBLIC_BASE_URL}/generated/{fname}"
        item["b64_json"] = base64.b64encode(pub_path.read_bytes()).decode("ascii")
    return JSONResponse(content={"created": int(time.time()), "data": [item]})


@app.post("/v1/web/search")
@app.post("/web/search")
async def web_search_api(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> Any:
    """Live web search endpoint backed by agy's native search_web tool."""
    try:
        body = await request.json()
    except Exception:
        return openai_error("Invalid JSON request body.", status_code=400)

    query = str(body.get("query") or "").strip()
    if not query:
        return openai_error("'query' is required.", status_code=400, param="query")

    domain = str(body.get("domain") or "").strip()
    max_results = max(1, min(int(body.get("max_results") or 5), 10))
    model = resolve_model(body.get("model") or "gemini-3.8-flash-low")

    domain_hint = f" Prioritize domain: {domain}." if domain else ""
    search_prompt = (
        f"Use your built-in `search_web` tool to search the live web for: {query}.{domain_hint}\n"
        f"Return ONLY valid JSON (no markdown fences) with this exact structure:\n"
        f'{{"query": "{query}", "summary": "<concise factual summary in English>", '
        f'"results": [{{"title": "...", "url": "https://...", "snippet": "..."}}]}} '
        f"(up to {max_results} results)."
    )

    text_parts: list[str] = []
    usage_raw: dict[str, Any] = {}
    async with _CONCURRENCY_SEM:
        async for ev in agent_daemon.run_prompt_stream(
            model=model,
            prompt_blocks=[{"type": "text", "text": search_prompt}],
            cwd=API_WORKSPACE,
        ):
            if ev.get("type") == "text":
                text_parts.append(ev["text"])
            elif ev.get("type") == "done":
                usage_raw = ev.get("usage") or {}

    cleaned = _strip_json_fences("".join(text_parts).strip())
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            parsed["usage"] = map_usage(usage_raw)
            return JSONResponse(content=parsed)
    except Exception:
        pass
    return JSONResponse(
        content={"query": query, "summary": cleaned, "results": [], "usage": map_usage(usage_raw)}
    )


@app.post("/v1/agy/agent")
async def agy_agent_api(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> Any:
    """Full autonomous Google Antigravity agent endpoint (coding, shell, files, skills, MCP, /goal, /boost, /swarm)."""
    try:
        body = await request.json()
    except Exception:
        return openai_error("Invalid JSON request body.", status_code=400)

    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        return openai_error("'prompt' is required.", status_code=400, param="prompt")

    model = resolve_model(body.get("model") or DEFAULT_MODEL)
    workspace = Path(str(body.get("workspace") or AGENT_WORKSPACE))
    conversation_id = body.get("conversation_id")
    stream = bool(body.get("stream", False))

    if stream:
        async def agent_sse() -> AsyncIterator[str]:
            async with _CONCURRENCY_SEM:
                async for ev in agent_daemon.run_prompt_stream(
                    model=model,
                    prompt_blocks=[{"type": "text", "text": prompt}],
                    conversation_id=conversation_id,
                    cwd=workspace,
                    keep_alive=bool(conversation_id),
                ):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            agent_sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    text_parts: list[str] = []
    thought_parts: list[str] = []
    result_sid: str | None = conversation_id
    raw_usage: dict[str, Any] = {}

    async with _CONCURRENCY_SEM:
        async for ev in agent_daemon.run_prompt_stream(
            model=model,
            prompt_blocks=[{"type": "text", "text": prompt}],
            conversation_id=conversation_id,
            cwd=workspace,
            keep_alive=True,
        ):
            et = ev.get("type")
            if et == "init":
                result_sid = ev.get("session_id") or result_sid
            elif et == "thought":
                thought_parts.append(ev["text"])
            elif et == "text":
                text_parts.append(ev["text"])
            elif et == "done":
                result_sid = ev.get("session_id") or result_sid
                raw_usage = ev.get("usage") or {}

    return JSONResponse(
        content={
            "object": "agy.agent.response",
            "model": model,
            "workspace": str(workspace),
            "conversation_id": result_sid,
            "response": "".join(text_parts).strip(),
            "reasoning": "".join(thought_parts).strip() or None,
            "usage": map_usage(raw_usage),
        }
    )


@app.post("/v1/agy/browser")
async def agy_browser_api(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> Any:
    """Browser automation endpoint backed by agy's native browser tools."""
    try:
        body = await request.json()
    except Exception:
        return openai_error("Invalid JSON request body.", status_code=400)

    task = str(body.get("task") or "").strip()
    url = str(body.get("url") or "").strip()
    if not task and not url:
        return openai_error("'task' or 'url' is required.", status_code=400)

    want_screenshot = bool(body.get("screenshot", False))
    model = resolve_model(body.get("model") or "gemini-3.8-flash-medium")
    shot_path = GENERATED_DIR / f"shot_{uuid.uuid4().hex[:16]}.png"
    since_ts = time.time()

    parts = ["Use your built-in browser tools to complete this task."]
    if url:
        parts.append(f"Start URL: {url}")
    if task:
        parts.append(f"Task: {task}")
    if want_screenshot:
        parts.append(f"Capture a screenshot and save/copy it to `{shot_path}`.")
    parts.append("Respond concisely in English with the result.")

    text_parts: list[str] = []
    raw_usage: dict[str, Any] = {}
    async with _CONCURRENCY_SEM:
        async for ev in agent_daemon.run_prompt_stream(
            model=model,
            prompt_blocks=[{"type": "text", "text": "\n".join(parts)}],
            cwd=AGENT_WORKSPACE,
        ):
            if ev.get("type") == "text":
                text_parts.append(ev["text"])
            elif ev.get("type") == "done":
                raw_usage = ev.get("usage") or {}

    reply_text = "".join(text_parts).strip()
    resp: dict[str, Any] = {
        "object": "agy.browser.response",
        "model": model,
        "result": reply_text,
        "usage": map_usage(raw_usage),
    }
    if want_screenshot:
        shots = _find_generated_images(reply_text, GENERATED_DIR, since_ts)
        if shots:
            fname, pub_path = _publish_generated_file(shots[0])
            resp["screenshot_url"] = f"{PUBLIC_BASE_URL}/generated/{fname}"
            resp["screenshot_b64"] = base64.b64encode(pub_path.read_bytes()).decode("ascii")
    return JSONResponse(content=resp)


@app.get("/v1/agy/capabilities")
async def agy_capabilities(_key: str = Depends(verify_api_key)) -> JSONResponse:
    """Report live agy capabilities: models, skills, MCP servers, plugins, and warm daemons."""
    models = await api_daemon.get_models()

    skills: list[str] = []
    for sdir in (MAIN_APP_DATA_PATH / "builtin/skills", HOME_DIR / ".agents/skills"):
        if sdir.exists():
            skills.extend(sorted(d.name for d in sdir.iterdir() if d.is_dir()))

    async def _quick_cli(*cli_args: str) -> str:
        try:
            proc = await asyncio.create_subprocess_exec(
                AGY_BIN,
                *cli_args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=_agy_env(),
                cwd=str(API_WORKSPACE),
            )
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=15)
            return (out_b or err_b).decode("utf-8", errors="replace").strip()
        except Exception as exc:
            return f"error: {exc}"

    mcp_out, plugin_out = await asyncio.gather(_quick_cli("mcp", "list"), _quick_cli("plugin", "list"))

    return JSONResponse(
        content={
            "service": "agy2api",
            "version": "3.1.0",
            "fallback_chain": FALLBACK_CHAIN,
            "daemons": {
                "api_daemon_warm": api_daemon.is_alive(),
                "agent_daemon_warm": agent_daemon.is_alive(),
            },
            "models_count": len(models),
            "skills": sorted(set(skills)),
            "mcp_servers": mcp_out,
            "plugins": plugin_out,
            "protocols": {
                "openai": [
                    "GET /v1/models",
                    "POST /v1/chat/completions",
                    "POST /v1/completions",
                    "POST /v1/responses",
                    "POST /v1/images/generations",
                    "POST /v1/images/edits",
                    "POST /v1/embeddings",
                    "POST /v1/audio/speech",
                    "POST /v1/audio/transcriptions",
                    "POST /v1/audio/translations",
                ],
                "anthropic": [
                    "GET /v1/models (claude-agy-* auto-mapped)",
                    "POST /v1/messages",
                    "POST /v1/messages/count_tokens",
                ],
                "agy_native": [
                    "POST /v1/web/search",
                    "POST /v1/agy/agent",
                    "POST /v1/agy/browser",
                    "GET /v1/agy/capabilities",
                ],
            },
        }
    )


# ---------------------------------------------------------------------------
# Feature 5: OpenAI Embeddings (/v1/embeddings) & Audio (/v1/audio/*)
# ---------------------------------------------------------------------------
import gc
import shutil
import struct

_EMBED_ENGINE: Any = None
_EMBED_LAST_USED: float = 0.0
_EMBED_LOCK = asyncio.Lock()


def _load_and_embed_sync(texts: list[str]) -> list[list[float]]:
    global _EMBED_ENGINE, _EMBED_LAST_USED
    if _EMBED_ENGINE is None:
        from fastembed import TextEmbedding

        logger.info("Lazy-loading fastembed model '%s'...", EMBED_MODEL_NAME)
        _EMBED_ENGINE = TextEmbedding(model_name=EMBED_MODEL_NAME)
    _EMBED_LAST_USED = time.monotonic()
    return [vec.tolist() for vec in _EMBED_ENGINE.embed(texts)]


async def _embed_idle_reaper() -> None:
    """Unload local ONNX embedding model after idle period to keep VPS RAM lean."""
    global _EMBED_ENGINE
    while True:
        await asyncio.sleep(120)
        if _EMBED_ENGINE is not None and (time.monotonic() - _EMBED_LAST_USED > EMBED_IDLE_UNLOAD_SEC):
            async with _EMBED_LOCK:
                if _EMBED_ENGINE is not None and (time.monotonic() - _EMBED_LAST_USED > EMBED_IDLE_UNLOAD_SEC):
                    logger.info("Unloading idle fastembed model to free RAM")
                    _EMBED_ENGINE = None
                    gc.collect()


@app.on_event("startup")
async def _start_embed_reaper() -> None:
    asyncio.create_task(_embed_idle_reaper())


@app.post("/v1/embeddings")
@app.post("/embeddings")
async def create_embeddings(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> Any:
    """OpenAI-compatible Embeddings API backed by lazy-loaded local fastembed (ONNX)."""
    try:
        body = await request.json()
    except Exception:
        return openai_error("Invalid JSON request body.", status_code=400)

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        texts = [raw_input]
    elif isinstance(raw_input, list) and raw_input:
        texts = [str(x) for x in raw_input]
    else:
        return openai_error("'input' must be a string or non-empty list of strings.", status_code=400, param="input")

    requested_model = str(body.get("model") or "text-embedding-3-small")
    encoding_format = str(body.get("encoding_format") or "float").lower()
    dimensions = body.get("dimensions")

    try:
        async with _EMBED_LOCK:
            vectors = await asyncio.to_thread(_load_and_embed_sync, texts)
    except Exception as exc:
        logger.exception("Embedding generation error: %s", exc)
        return openai_error(f"Embedding generation failed: {exc}", status_code=500, err_type="server_error")

    data_items: list[dict[str, Any]] = []
    for idx, vec in enumerate(vectors):
        if isinstance(dimensions, int) and dimensions > 0:
            if len(vec) > dimensions:
                vec = vec[:dimensions]
            elif len(vec) < dimensions:
                vec = vec + [0.0] * (dimensions - len(vec))
        if encoding_format == "base64":
            packed = struct.pack(f"<{len(vec)}f", *vec)
            emb_val: Any = base64.b64encode(packed).decode("ascii")
        else:
            emb_val = vec
        data_items.append({"object": "embedding", "index": idx, "embedding": emb_val})

    est_tokens = max(1, sum(len(t) for t in texts) // 4)
    return JSONResponse(
        content={
            "object": "list",
            "data": data_items,
            "model": requested_model,
            "usage": {"prompt_tokens": est_tokens, "total_tokens": est_tokens},
        }
    )


OPENAI_VOICE_MAP: dict[str, str] = {
    "alloy": "en-US-AriaNeural",
    "echo": "en-US-GuyNeural",
    "fable": "en-GB-SoniaNeural",
    "onyx": "en-US-ChristopherNeural",
    "nova": "en-US-JennyNeural",
    "shimmer": "en-US-EmmaNeural",
    "ash": "en-US-AndrewNeural",
    "coral": "en-US-AvaNeural",
    "sage": "en-GB-LibbyNeural",
}
BENGALI_RE = re.compile(r"[\u0980-\u09FF]")


@app.post("/v1/audio/speech")
@app.post("/audio/speech")
async def audio_speech(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> Any:
    """OpenAI-compatible Text-to-Speech API backed by Microsoft Edge Neural TTS (edge-tts)."""
    try:
        body = await request.json()
    except Exception:
        return openai_error("Invalid JSON request body.", status_code=400)

    text = str(body.get("input") or "").strip()
    if not text:
        return openai_error("'input' text is required.", status_code=400, param="input")

    voice_req = str(body.get("voice") or "alloy").strip()
    speed = float(body.get("speed") or 1.0)
    speed = max(0.25, min(speed, 4.0))
    rate_pct = int(round((speed - 1.0) * 100))
    rate_str = f"{rate_pct:+d}%"

    # Map OpenAI voices -> Edge Neural voices, auto-switching to Bengali neural voice for Bengali text
    if voice_req.lower() in OPENAI_VOICE_MAP:
        if BENGALI_RE.search(text):
            edge_voice = "bn-BD-PradeepNeural" if voice_req.lower() in ("echo", "onyx", "ash") else "bn-BD-NabanitaNeural"
        else:
            edge_voice = OPENAI_VOICE_MAP[voice_req.lower()]
    else:
        edge_voice = voice_req

    try:
        import edge_tts

        comm = edge_tts.Communicate(text=text, voice=edge_voice, rate=rate_str)
        audio_buf = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                audio_buf.extend(chunk["data"])
        if not audio_buf:
            return openai_error("TTS engine returned empty audio.", status_code=502, err_type="server_error")
        return Response(content=bytes(audio_buf), media_type="audio/mpeg")
    except Exception as exc:
        logger.exception("TTS error: %s", exc)
        return openai_error(f"Text-to-speech failed: {exc}", status_code=502, err_type="server_error")


async def _handle_audio_stt(request: Request, *, translate_to_english: bool = False) -> Any:
    """OpenAI Whisper-compatible audio transcription/translation backed by agy multimodal audio reading."""
    try:
        form = await request.form()
    except Exception as exc:
        return openai_error(f"Expected multipart/form-data: {exc}", status_code=400)

    audio_file = form.get("file")
    if audio_file is None or not hasattr(audio_file, "read"):
        return openai_error("'file' audio upload is required.", status_code=400, param="file")

    language = str(form.get("language") or "").strip()
    hint_prompt = str(form.get("prompt") or "").strip()
    response_format = str(form.get("response_format") or "json").lower()

    raw_bytes = await audio_file.read()
    if not raw_bytes:
        return openai_error("Uploaded audio file is empty.", status_code=400, param="file")

    orig_name = getattr(audio_file, "filename", "audio.mp3") or "audio.mp3"
    ext = Path(orig_name).suffix.lower() or ".mp3"
    temp_audio = UPLOAD_DIR / f"stt_{uuid.uuid4().hex[:14]}{ext}"
    temp_audio.write_bytes(raw_bytes)

    try:
        if translate_to_english:
            task_line = "Listen to the audio file and translate all spoken content accurately into English."
        else:
            lang_hint = f" The spoken language is '{language}'." if language else ""
            task_line = f"Listen to the audio file and transcribe all spoken words verbatim in the original language.{lang_hint}"
        if hint_prompt:
            task_line += f" Context/terminology hint: {hint_prompt}"

        stt_prompt = (
            f"Use your `read_file` tool to inspect the audio file at `{temp_audio}`.\n"
            f"{task_line}\n"
            "Output ONLY the transcribed text with no commentary, no timestamps, no quotes, and no markdown."
        )

        text_parts: list[str] = []
        async with _CONCURRENCY_SEM:
            async for ev in agent_daemon.run_prompt_stream(
                model="gemini-3.8-flash-low",
                prompt_blocks=[{"type": "text", "text": stt_prompt}],
                cwd=AGENT_WORKSPACE,
            ):
                if ev.get("type") == "text":
                    text_parts.append(ev["text"])
        transcript = "".join(text_parts).strip()
    except Exception as exc:
        logger.exception("Audio STT error: %s", exc)
        return openai_error(f"Audio transcription failed: {exc}", status_code=502, err_type="server_error")
    finally:
        try:
            temp_audio.unlink(missing_ok=True)
        except Exception:
            pass

    if response_format == "text":
        return PlainTextResponse(content=transcript)
    if response_format == "srt":
        return PlainTextResponse(content=f"1\n00:00:00,000 --> 00:00:30,000\n{transcript}\n")
    if response_format == "vtt":
        return PlainTextResponse(content=f"WEBVTT\n\n00:00:00.000 --> 00:00:30.000\n{transcript}\n")
    if response_format == "verbose_json":
        return JSONResponse(
            content={
                "task": "translate" if translate_to_english else "transcribe",
                "language": "english" if translate_to_english else (language or "auto"),
                "text": transcript,
                "segments": [],
            }
        )
    return JSONResponse(content={"text": transcript})


@app.post("/v1/audio/transcriptions")
@app.post("/audio/transcriptions")
async def audio_transcriptions(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> Any:
    return await _handle_audio_stt(request, translate_to_english=False)


@app.post("/v1/audio/translations")
@app.post("/audio/translations")
async def audio_translations(
    request: Request,
    _key: str = Depends(verify_api_key),
) -> Any:
    return await _handle_audio_stt(request, translate_to_english=True)
