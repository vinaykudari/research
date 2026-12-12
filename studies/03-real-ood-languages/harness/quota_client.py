"""Quota-aware, zero-tool-verified CLI LLM client for Study 02 (agy + codex).

Key features:
  - Immediate structured `QuotaExhaustedError` detection with parsed reset countdown (no retry storms!).
  - Isolated empty sandbox working directory (`/tmp/poteto_eval_sandbox`) + `used_tools` auditing.
  - Lightweight `probe_model_quota()` for checking whether Anthropic/OpenAI/Google windows have reset.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

AGY_BIN = os.environ.get("AGY_BIN") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
CODEX_BIN = os.environ.get("CODEX_BIN") or shutil.which("codex") or str(Path.home() / ".local/bin/codex")
SANDBOX_DIR = os.environ.get("POTETO_SANDBOX_DIR") or "/tmp/poteto_eval_sandbox"

MODEL_SPECS: dict[str, dict[str, str]] = {
    "gpt-6.3-astra": {"provider": "codex", "quota_bucket": "openai", "lab": "OpenAI", "tier": "flagship"},
    "gemini-4-neon": {"provider": "agy", "quota_bucket": "google", "lab": "Google", "tier": "flagship"},
    "gemini-4-carbon": {"provider": "agy", "quota_bucket": "google", "lab": "Google", "tier": "mid"},
    "gemini-4-hydrogen": {"provider": "agy", "quota_bucket": "google", "lab": "Google", "tier": "compact"},
    "claude-opus-5-5": {"provider": "agy", "quota_bucket": "anthropic", "lab": "Anthropic", "tier": "flagship"},
    "claude-sonnet-5-5": {"provider": "agy", "quota_bucket": "anthropic", "lab": "Anthropic", "tier": "mid"},
    "gpt-6.2-sol": {"provider": "codex", "quota_bucket": "openai", "lab": "OpenAI", "tier": "flagship"},
    "gpt-6.2-astra": {"provider": "codex", "quota_bucket": "openai", "lab": "OpenAI", "tier": "flagship"},
    "gpt-6.1-terra": {"provider": "codex", "quota_bucket": "openai", "lab": "OpenAI", "tier": "mid"},
    "gpt-6-sol": {"provider": "codex", "quota_bucket": "openai", "lab": "OpenAI", "tier": "mid"},
    "gpt-6-luna": {"provider": "codex", "quota_bucket": "openai", "lab": "OpenAI", "tier": "compact"},
    "gpt-5.6-luna": {"provider": "codex", "quota_bucket": "openai", "lab": "OpenAI", "tier": "compact"},
}


class QuotaExhaustedError(RuntimeError):
    def __init__(self, quota_bucket: str, reset_seconds: int | None, message: str):
        super().__init__(message)
        self.quota_bucket = quota_bucket
        self.reset_seconds = reset_seconds
        self.raw_message = message


@dataclass
class LLMResult:
    ok: bool
    text: str
    duration_seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    used_tools: bool = False
    error: str = ""
    quota_exhausted: bool = False
    reset_seconds: int | None = None
    raw_meta: dict[str, Any] = field(default_factory=dict)


def _ensure_empty_sandbox() -> str:
    p = Path(SANDBOX_DIR)
    p.mkdir(parents=True, exist_ok=True)
    if any(p.iterdir()):
        raise RuntimeError("Expected an empty evaluation directory")
    return str(p)


def parse_quota_error(err_text: str) -> tuple[bool, int | None]:
    """Detect quota exhaustion and parse reset seconds if stated."""
    low = err_text.lower()
    is_quota = any(
        needle in low
        for needle in (
            "resource_exhausted",
            "individual quota reached",
            "usage limit",
            "code 429",
            "rate limit exceeded",
            "quota exceeded",
        )
    )
    if not is_quota:
        return (False, None)

    # Pattern 1: "Resets in 4h6m46s" or "Resets in 25m10s"
    m = re.search(r"resets?\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", low)
    if m and any(m.groups()):
        h = int(m.group(1) or 0)
        mins = int(m.group(2) or 0)
        secs = int(m.group(3) or 0)
        return (True, h * 3600 + mins * 60 + secs)

    # Pattern 2: "try again at 11:26 PM"
    m2 = re.search(r"try again at\s+(\d{1,2}):(\d{2})\s*([ap]m)", low)
    if m2:
        hr = int(m2.group(1))
        mn = int(m2.group(2))
        ampm = m2.group(3)
        if ampm == "pm" and hr != 12:
            hr += 12
        elif ampm == "am" and hr == 12:
            hr = 0
        now = datetime.now()
        target = now.replace(hour=hr, minute=mn, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        return (True, max(60, int((target - now).total_seconds())))

    return (True, None)


def _extract_last_json_obj(raw: str) -> dict[str, Any] | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for line in reversed(raw.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def call_llm(
    model: str,
    effort: str,
    prompt: str,
    *,
    timeout: int = 180,
    max_retries: int = 2,
    raise_on_quota: bool = True,
) -> LLMResult:
    if model not in MODEL_SPECS:
        raise ValueError(f"Unknown model: {model}")
    spec = MODEL_SPECS[model]
    provider = spec["provider"]
    bucket = spec["quota_bucket"]
    sandbox = _ensure_empty_sandbox()

    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.monotonic()
        try:
            if provider == "agy":
                cli_model = f"{model}-{effort}"
                cmd = [
                    AGY_BIN,
                    "--model",
                    cli_model,
                    "--sandbox",
                    "--disable-slash-commands",
                    "--output-format",
                    "json",
                    "--project",
                    sandbox,
                    "-p",
                    prompt,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
                dur = time.monotonic() - t0
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                is_q, reset_s = parse_quota_error(combined)
                if is_q:
                    msg = f"agy quota exhausted ({cli_model}): {combined.strip()[:300]}"
                    if raise_on_quota:
                        raise QuotaExhaustedError(bucket, reset_s, msg)
                    return LLMResult(ok=False, text="", duration_seconds=dur, error=msg, quota_exhausted=True, reset_seconds=reset_s)
                if proc.returncode != 0:
                    last_err = f"agy rc={proc.returncode}: {combined.strip()[:300]}"
                else:
                    data = _extract_last_json_obj(proc.stdout or "")
                    if data and data.get("status") == "SUCCESS":
                        usage = data.get("usage") or {}
                        num_turns = int(data.get("num_turns") or 1)
                        return LLMResult(
                            ok=True,
                            text=str(data.get("response") or ""),
                            duration_seconds=float(data.get("duration_seconds") or dur),
                            input_tokens=int(usage.get("input_tokens") or 0),
                            output_tokens=int(usage.get("output_tokens") or 0),
                            thinking_tokens=int(usage.get("thinking_tokens") or 0),
                            used_tools=(num_turns > 1),
                            raw_meta={"provider": "agy", "cli_model": cli_model, "num_turns": num_turns, "attempts": attempt},
                        )
                    last_err = f"agy invalid json: {combined.strip()[:260]}"
            else:
                cmd = [
                    CODEX_BIN,
                    "exec",
                    "-m",
                    model,
                    "-c",
                    f"model_reasoning_effort={effort}",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--json",
                    "-C",
                    sandbox,
                    "-s",
                    "read-only",
                    "-",
                ]
                proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, check=False)
                dur = time.monotonic() - t0
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                is_q, reset_s = parse_quota_error(combined)
                if is_q:
                    msg = f"codex quota exhausted ({model}): {combined.strip()[:300]}"
                    if raise_on_quota:
                        raise QuotaExhaustedError(bucket, reset_s, msg)
                    return LLMResult(ok=False, text="", duration_seconds=dur, error=msg, quota_exhausted=True, reset_seconds=reset_s)
                if proc.returncode != 0:
                    last_err = f"codex rc={proc.returncode}: {combined.strip()[:300]}"
                else:
                    msgs: list[str] = []
                    used_tools = False
                    in_tok = out_tok = thk_tok = 0
                    for line in (proc.stdout or "").splitlines():
                        line = line.strip()
                        if not line.startswith("{"):
                            continue
                        try:
                            ev = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        etype = ev.get("type")
                        if etype == "item.started":
                            if (ev.get("item") or {}).get("type") not in ("agent_message", "reasoning"):
                                used_tools = True
                        elif etype == "item.completed":
                            item = ev.get("item") or {}
                            itype = item.get("type")
                            if itype == "agent_message":
                                msgs.append(str(item.get("text") or ""))
                            elif itype != "reasoning":
                                used_tools = True
                        elif etype == "turn.completed":
                            u = ev.get("usage") or {}
                            in_tok += int(u.get("input_tokens") or 0)
                            out_tok += int(u.get("output_tokens") or 0)
                            thk_tok += int(u.get("reasoning_output_tokens") or 0)
                    if msgs:
                        return LLMResult(
                            ok=True,
                            text=msgs[-1],
                            duration_seconds=dur,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            thinking_tokens=thk_tok,
                            used_tools=used_tools,
                            raw_meta={"provider": "codex", "cli_model": model, "effort": effort, "attempts": attempt},
                        )
                    last_err = f"codex empty agent_message: {combined.strip()[:260]}"
        except subprocess.TimeoutExpired:
            dur = time.monotonic() - t0
            return LLMResult(
                ok=False,
                text="",
                duration_seconds=dur,
                error=f"{provider} timeout after {timeout}s",
            )

        if attempt < max_retries:
            time.sleep(min(12.0, (2 ** attempt) + random.uniform(0.2, 1.0)))

    return LLMResult(ok=False, text="", duration_seconds=0.0, error=last_err)


def probe_model_quota(model: str, effort: str = "low") -> dict[str, Any]:
    """Minimal 1-token availability & quota probe."""
    res = call_llm(
        model,
        effort,
        "Reply with ONLY the word OK. Do not call any tools.",
        timeout=35,
        max_retries=1,
        raise_on_quota=False,
    )
    return {
        "model": model,
        "ok": res.ok,
        "quota_exhausted": res.quota_exhausted,
        "reset_seconds": res.reset_seconds,
        "duration_s": round(res.duration_seconds, 2),
        "error": res.error[:180],
    }
