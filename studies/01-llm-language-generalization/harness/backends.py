"""Local CLI LLM backends (`agy` and `codex`) and model registry for PotetoBench evaluation.

Zero-tool purity guarantees:
  - Both CLIs execute inside a dedicated empty sandbox directory (`/tmp/poteto_eval_sandbox`).
  - `agy` runs with `--disable-slash-commands --output-format json --project /tmp/poteto_eval_sandbox`.
    `used_tools` is flagged True whenever `num_turns > 1`.
  - `codex` runs with `exec --ephemeral --skip-git-repo-check --json -C /tmp/poteto_eval_sandbox -s read-only -`
    with the prompt piped via stdin. `used_tools` is flagged True whenever any NDJSON item has a type
    other than `"agent_message"` or `"reasoning"`.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import shutil

AGY_BIN = os.environ.get("AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
CODEX_BIN = os.environ.get("CODEX_BIN") or shutil.which("codex") or str(Path.home() / ".local/bin/codex")
SANDBOX_DIR = os.environ.get("POTETO_SANDBOX_DIR") or "/tmp/poteto_eval_sandbox"

# Canonical model metadata per family before expanding across efforts.
_MODEL_FAMILIES: dict[str, dict[str, Any]] = {
    # Google (via agy)
    "gemini-4-neon": {
        "provider": "agy",
        "lab": "Google",
        "tier": "flagship",
        "efforts": ("low", "medium", "high", "xhigh"),
    },
    "gemini-4-carbon": {
        "provider": "agy",
        "lab": "Google",
        "tier": "mid",
        "efforts": ("low", "medium", "high"),
    },
    "gemini-4-hydrogen": {
        "provider": "agy",
        "lab": "Google",
        "tier": "compact",
        "efforts": ("low", "medium", "high", "xhigh"),
    },
    # Anthropic (via agy)
    "claude-opus-5-5": {
        "provider": "agy",
        "lab": "Anthropic",
        "tier": "flagship",
        "efforts": ("low", "medium", "high"),
    },
    "claude-sonnet-5-5": {
        "provider": "agy",
        "lab": "Anthropic",
        "tier": "mid",
        "efforts": ("low", "medium", "high"),
    },
    # OpenAI (via codex)
    "gpt-6.2-sol": {
        "provider": "codex",
        "lab": "OpenAI",
        "tier": "flagship",
        "efforts": ("low", "medium", "high", "xhigh"),
    },
    "gpt-6.1-terra": {
        "provider": "codex",
        "lab": "OpenAI",
        "tier": "mid",
        "efforts": ("low", "medium", "high", "xhigh"),
    },
    "gpt-6-sol": {
        "provider": "codex",
        "lab": "OpenAI",
        "tier": "mid",
        "efforts": ("low", "medium", "high", "xhigh"),
    },
    "gpt-6.2-astra": {
        "provider": "codex",
        "lab": "OpenAI",
        "tier": "mid",
        "efforts": ("low", "medium", "high", "xhigh"),
    },
    "gpt-6-luna": {
        "provider": "codex",
        "lab": "OpenAI",
        "tier": "compact",
        "efforts": ("low", "medium", "high", "xhigh"),
    },
    "gpt-5.6-luna": {
        "provider": "codex",
        "lab": "OpenAI",
        "tier": "compact",
        "efforts": ("low", "medium", "high", "xhigh"),
    },
}


def _build_registry() -> dict[tuple[str, str], dict[str, str]]:
    reg: dict[tuple[str, str], dict[str, str]] = {}
    for family, meta in _MODEL_FAMILIES.items():
        provider = meta["provider"]
        for eff in meta["efforts"]:
            cli_model = f"{family}-{eff}" if provider == "agy" else family
            reg[(family, eff)] = {
                "provider": provider,
                "lab": meta["lab"],
                "tier": meta["tier"],
                "cli_model": cli_model,
                "effort": eff,
            }
    return reg


MODEL_REGISTRY: dict[tuple[str, str], dict[str, str]] = _build_registry()
ALL_MODELS: tuple[str, ...] = tuple(_MODEL_FAMILIES.keys())


@dataclass
class ModelResponse:
    ok: bool
    text: str
    duration_seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    used_tools: bool = False
    error: str | None = None
    raw_meta: dict[str, Any] = field(default_factory=dict)


def get_model_spec(model_name: str, effort: str) -> dict[str, str]:
    key = (model_name, effort)
    if key not in MODEL_REGISTRY:
        valid_efforts = _MODEL_FAMILIES.get(model_name, {}).get("efforts")
        if valid_efforts is None:
            raise ValueError(
                f"Unknown model {model_name!r}. Valid models: {list(ALL_MODELS)}"
            )
        raise ValueError(
            f"Unsupported effort {effort!r} for model {model_name!r}. "
            f"Valid efforts: {list(valid_efforts)}"
        )
    return dict(MODEL_REGISTRY[key])


def get_provider(model_name: str, effort: str = "medium") -> str:
    return get_model_spec(model_name, effort)["provider"]


def ensure_empty_sandbox(sandbox_dir: str = SANDBOX_DIR) -> str:
    path = Path(sandbox_dir)
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def _safe_int(val: Any) -> int:
    if val is None:
        return 0
    try:
        return int(val)
    except (TypeError, ValueError):
        return 0


def _parse_agy_json(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("Empty stdout from agy")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: scan lines from the end for a valid JSON object (in case CLI printed notices).
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    # Fallback: find last top-level '{' and attempt decode.
    idx = text.rfind("{")
    while idx != -1:
        try:
            parsed = json.loads(text[idx:])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        idx = text.rfind("{", 0, idx)

    raise ValueError(f"Could not parse JSON from agy output: {text[:300]!r}")


def _extract_codex_text(item: dict[str, Any]) -> str:
    text = item.get("text")
    if isinstance(text, str):
        return text
    content = item.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                t = block.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return "".join(parts)
    return ""


def _call_agy(
    cli_model: str,
    prompt: str,
    timeout: int,
    sandbox_dir: str,
) -> ModelResponse:
    cmd = [
        AGY_BIN,
        "--model",
        cli_model,
        "--disable-slash-commands",
        "--output-format",
        "json",
        "--project",
        sandbox_dir,
        "-p",
        prompt,
    ]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=sandbox_dir,
            env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - t0
        return ModelResponse(
            ok=False,
            text="",
            duration_seconds=elapsed,
            error=f"agy timeout after {timeout}s",
            raw_meta={"provider": "agy", "cli_model": cli_model, "timeout": True},
        )

    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        err_detail = (proc.stderr or proc.stdout or "").strip()[:500]
        return ModelResponse(
            ok=False,
            text="",
            duration_seconds=elapsed,
            error=f"agy exited with code {proc.returncode}: {err_detail}",
            raw_meta={
                "provider": "agy",
                "cli_model": cli_model,
                "returncode": proc.returncode,
                "stderr": (proc.stderr or "")[:500],
            },
        )

    try:
        data = _parse_agy_json(proc.stdout)
    except ValueError as exc:
        return ModelResponse(
            ok=False,
            text="",
            duration_seconds=elapsed,
            error=str(exc),
            raw_meta={
                "provider": "agy",
                "cli_model": cli_model,
                "stdout_snippet": (proc.stdout or "")[:500],
                "stderr": (proc.stderr or "")[:500],
            },
        )

    status = str(data.get("status", ""))
    response_text = data.get("response")
    if not isinstance(response_text, str):
        response_text = "" if response_text is None else str(response_text)

    num_turns = _safe_int(data.get("num_turns", 1))
    used_tools = num_turns > 1
    usage = data.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}

    duration = data.get("duration_seconds")
    try:
        duration_f = float(duration) if duration is not None else elapsed
    except (TypeError, ValueError):
        duration_f = elapsed

    raw_meta = {
        "provider": "agy",
        "cli_model": cli_model,
        "conversation_id": data.get("conversation_id"),
        "status": status,
        "num_turns": num_turns,
        "cache_read_tokens": _safe_int(usage.get("cache_read_tokens")),
        "total_tokens": _safe_int(usage.get("total_tokens")),
    }

    ok = status.upper() == "SUCCESS" and bool(response_text.strip())
    err = None
    if not ok:
        err = (
            f"agy status={status!r}"
            if status.upper() != "SUCCESS"
            else "agy returned empty response"
        )
        if data.get("error"):
            err = f"{err}: {data['error']}"

    return ModelResponse(
        ok=ok,
        text=response_text,
        duration_seconds=duration_f,
        input_tokens=_safe_int(usage.get("input_tokens")),
        output_tokens=_safe_int(usage.get("output_tokens")),
        thinking_tokens=_safe_int(usage.get("thinking_tokens")),
        used_tools=used_tools,
        error=err,
        raw_meta=raw_meta,
    )


def _call_codex(
    cli_model: str,
    effort: str,
    prompt: str,
    timeout: int,
    sandbox_dir: str,
) -> ModelResponse:
    cmd = [
        CODEX_BIN,
        "exec",
        "-m",
        cli_model,
        "-c",
        f"model_reasoning_effort={effort}",
        "--ephemeral",
        "--skip-git-repo-check",
        "--json",
        "-C",
        sandbox_dir,
        "-s",
        "read-only",
        "-",
    ]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=sandbox_dir,
            env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - t0
        return ModelResponse(
            ok=False,
            text="",
            duration_seconds=elapsed,
            error=f"codex timeout after {timeout}s",
            raw_meta={
                "provider": "codex",
                "cli_model": cli_model,
                "effort": effort,
                "timeout": True,
            },
        )

    elapsed = time.monotonic() - t0
    agent_messages: list[str] = []
    item_types: list[str] = []
    used_tools = False
    errors: list[str] = []
    thread_id: str | None = None

    input_tokens = 0
    cached_input_tokens = 0
    output_tokens = 0
    thinking_tokens = 0
    parse_errors = 0

    for raw_line in (proc.stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            parse_errors += 1
            continue
        if not isinstance(ev, dict):
            continue

        ev_type = str(ev.get("type", ""))
        if ev_type == "thread.started":
            tid = ev.get("thread_id")
            if isinstance(tid, str):
                thread_id = tid
        elif ev_type in ("item.completed", "item.started", "item.updated"):
            item = ev.get("item")
            if isinstance(item, dict):
                itype = str(item.get("type", ""))
                if itype:
                    item_types.append(itype)
                    if itype not in ("agent_message", "reasoning"):
                        used_tools = True
                if ev_type == "item.completed" and itype == "agent_message":
                    msg_text = _extract_codex_text(item)
                    if msg_text:
                        agent_messages.append(msg_text)
        elif ev_type == "turn.completed":
            usage = ev.get("usage")
            if isinstance(usage, dict):
                input_tokens += _safe_int(usage.get("input_tokens"))
                cached_input_tokens += _safe_int(usage.get("cached_input_tokens"))
                output_tokens += _safe_int(usage.get("output_tokens"))
                thinking_tokens += _safe_int(
                    usage.get("reasoning_output_tokens")
                    or usage.get("thinking_tokens")
                )
        elif ev_type in ("error", "turn.failed"):
            err_msg = ev.get("message") or ev.get("error") or str(ev)
            errors.append(str(err_msg))

    final_text = agent_messages[-1] if agent_messages else ""
    raw_meta = {
        "provider": "codex",
        "cli_model": cli_model,
        "effort": effort,
        "thread_id": thread_id,
        "returncode": proc.returncode,
        "item_types": sorted(set(item_types)),
        "agent_message_count": len(agent_messages),
        "cached_input_tokens": cached_input_tokens,
        "ndjson_parse_errors": parse_errors,
    }

    if proc.returncode != 0:
        err_detail = "; ".join(errors) if errors else (proc.stderr or "").strip()[:500]
        return ModelResponse(
            ok=False,
            text=final_text,
            duration_seconds=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            used_tools=used_tools,
            error=f"codex exited with code {proc.returncode}: {err_detail}",
            raw_meta=raw_meta,
        )

    if not final_text.strip():
        err_detail = (
            "; ".join(errors)
            if errors
            else f"codex produced no agent_message (stderr={(proc.stderr or '').strip()[:300]})"
        )
        return ModelResponse(
            ok=False,
            text="",
            duration_seconds=elapsed,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            used_tools=used_tools,
            error=err_detail,
            raw_meta=raw_meta,
        )

    return ModelResponse(
        ok=True,
        text=final_text,
        duration_seconds=elapsed,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking_tokens,
        used_tools=used_tools,
        error=None,
        raw_meta=raw_meta,
    )


def call_model(
    model_name: str,
    effort: str,
    prompt: str,
    timeout: int = 180,
    max_retries: int = 3,
) -> ModelResponse:
    """Invoke a registered model via its local CLI backend with exponential backoff."""
    spec = get_model_spec(model_name, effort)
    provider = spec["provider"]
    cli_model = spec["cli_model"]
    sandbox_dir = ensure_empty_sandbox(SANDBOX_DIR)

    if max_retries < 1:
        max_retries = 1

    last_resp: ModelResponse | None = None
    for attempt in range(max_retries):
        if provider == "agy":
            resp = _call_agy(cli_model, prompt, timeout, sandbox_dir)
        elif provider == "codex":
            resp = _call_codex(cli_model, effort, prompt, timeout, sandbox_dir)
        else:
            raise ValueError(f"Unsupported provider {provider!r}")

        resp.raw_meta["attempts"] = attempt + 1
        if resp.ok:
            return resp

        last_resp = resp
        if attempt + 1 < max_retries:
            backoff = min(30.0, (2.0 * (2 ** attempt)) + random.uniform(0.0, 0.75))
            time.sleep(backoff)

    assert last_resp is not None
    return last_resp
