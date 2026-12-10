"""Sandboxed subprocess runner for baseline Python 3 solutions.

Executes untrusted Python code in an isolated child interpreter (`sys.executable -I`)
with a wall-clock timeout and returns the exact evaluation dictionary schema used by
`potetothon.evaluate_tests` and `potetolang.evaluate_tests`:

  {
    "passed": bool,
    "num_passed": int,
    "num_total": int,
    "error_type": str | None,
    "error_message": str | None,
    "first_failure": dict | None,
  }
"""

from __future__ import annotations

import json
import math
import pickle
import subprocess
import sys
import tempfile
from typing import Any, Sequence


def strict_equal(a: Any, b: Any) -> bool:
    """Strict bool-aware structural equality (True != 1, False != 0, list != tuple)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        if math.isnan(a) or math.isnan(b):
            return False
        if math.isinf(a) or math.isinf(b):
            return a == b
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        b_items = list(b.items())
        used = [False] * len(b_items)
        for ak, av in a.items():
            matched = False
            for idx, (bk, bv) in enumerate(b_items):
                if not used[idx] and strict_equal(ak, bk):
                    if not strict_equal(av, bv):
                        return False
                    used[idx] = True
                    matched = True
                    break
            if not matched:
                return False
        return True
    return bool(a == b)


_WORKER_SCRIPT = r"""
import copy
import io
import json
import math
import pickle
import sys


def strict_equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        if math.isnan(a) or math.isnan(b):
            return False
        if math.isinf(a) or math.isinf(b):
            return a == b
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    if type(a) is not type(b):
        return False
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        b_items = list(b.items())
        used = [False] * len(b_items)
        for ak, av in a.items():
            matched = False
            for idx, (bk, bv) in enumerate(b_items):
                if not used[idx] and strict_equal(ak, bk):
                    if not strict_equal(av, bv):
                        return False
                    used[idx] = True
                    matched = True
                    break
            if not matched:
                return False
        return True
    return bool(a == b)


def json_safe(val, depth=0):
    if depth > 20:
        return repr(val)
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return repr(val)
        return val
    if isinstance(val, list):
        return [json_safe(x, depth + 1) for x in val]
    if isinstance(val, tuple):
        return [json_safe(x, depth + 1) for x in val]
    if isinstance(val, dict):
        out = {}
        for k, v in val.items():
            if isinstance(k, str):
                out[k] = json_safe(v, depth + 1)
            else:
                return repr(val)
        return out
    return repr(val)


def main():
    raw_in = sys.stdin.buffer.read()
    real_out = sys.stdout.buffer
    sys.stdin = io.StringIO("")
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()

    payload = pickle.loads(raw_in)
    source = payload["source"]
    tests = payload["tests"]
    func_name = payload["func_name"]
    num_total = len(tests)

    def emit(obj):
        data = json.dumps(obj).encode("utf-8")
        real_out.write(data)
        real_out.flush()

    try:
        code = compile(source, "<solution>", "exec")
    except BaseException as exc:
        err_type = type(exc).__name__
        err_msg = str(exc)
        emit({
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "error_type": err_type,
            "error_message": err_msg,
            "first_failure": {
                "test_index": 0,
                "has_test_meta": False,
                "actual": None,
                "error_type": err_type,
                "error_message": err_msg,
            },
        })
        return

    if num_total == 0:
        try:
            ns = {"__name__": "__main__"}
            exec(code, ns, ns)
            if func_name not in ns:
                raise NameError(f"Function '{func_name}' is not defined")
            if not callable(ns[func_name]):
                raise TypeError(f"'{func_name}' is not callable")
        except BaseException as exc:
            err_type = type(exc).__name__
            err_msg = str(exc)
            emit({
                "passed": False,
                "num_passed": 0,
                "num_total": 0,
                "error_type": err_type,
                "error_message": err_msg,
                "first_failure": {
                    "test_index": 0,
                    "has_test_meta": False,
                    "actual": None,
                    "error_type": err_type,
                    "error_message": err_msg,
                },
            })
            return
        emit({
            "passed": True,
            "num_passed": 0,
            "num_total": 0,
            "error_type": None,
            "error_message": None,
            "first_failure": None,
        })
        return

    num_passed = 0
    first_failure = None

    for idx, (args, expected) in enumerate(tests):
        try:
            ns = {"__name__": "__main__"}
            exec(code, ns, ns)
            if func_name not in ns:
                raise NameError(f"Function '{func_name}' is not defined")
            fn = ns[func_name]
            if not callable(fn):
                raise TypeError(f"'{func_name}' is not callable")
            actual = fn(*copy.deepcopy(args))
        except BaseException as exc:
            if first_failure is None:
                first_failure = {
                    "test_index": idx,
                    "has_test_meta": True,
                    "actual": None,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            continue

        if strict_equal(actual, expected):
            num_passed += 1
        elif first_failure is None:
            first_failure = {
                "test_index": idx,
                "has_test_meta": True,
                "actual": json_safe(actual),
                "error_type": "WrongAnswer",
                "error_message": f"Expected {expected!r}, got {actual!r}",
            }

    passed = num_passed == num_total
    emit({
        "passed": passed,
        "num_passed": num_passed,
        "num_total": num_total,
        "error_type": None if passed else first_failure["error_type"],
        "error_message": None if passed else first_failure["error_message"],
        "first_failure": first_failure,
    })


if __name__ == "__main__":
    main()
"""


def evaluate_tests(
    source: str,
    tests: Sequence[tuple[tuple[Any, ...], Any]],
    func_name: str = "solve",
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Run untrusted Python source in an isolated subprocess against all test cases."""
    test_list = list(tests)
    num_total = len(test_list)
    payload = pickle.dumps(
        {"source": source, "tests": test_list, "func_name": func_name},
        protocol=pickle.HIGHEST_PROTOCOL,
    )

    with tempfile.TemporaryDirectory(prefix="py_runner_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _WORKER_SCRIPT],
                input=payload,
                capture_output=True,
                timeout=timeout,
                cwd=tmpdir,
            )
        except subprocess.TimeoutExpired:
            msg = f"Execution timed out after {timeout}s"
            return {
                "passed": False,
                "num_passed": 0,
                "num_total": num_total,
                "error_type": "TimeoutError",
                "error_message": msg,
                "first_failure": {
                    "test_index": 0,
                    "args": None,
                    "expected": None,
                    "actual": None,
                    "error_type": "TimeoutError",
                    "error_message": msg,
                },
            }

    stdout_text = proc.stdout.decode("utf-8", errors="replace").strip()
    if not stdout_text:
        stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
        msg = stderr_text or f"Subprocess exited with code {proc.returncode} without output"
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "error_type": "RuntimeError",
            "error_message": msg,
            "first_failure": {
                "test_index": 0,
                "args": None,
                "expected": None,
                "actual": None,
                "error_type": "RuntimeError",
                "error_message": msg,
            },
        }

    try:
        result = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        msg = f"Malformed worker output: {exc}"
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": num_total,
            "error_type": "RuntimeError",
            "error_message": msg,
            "first_failure": {
                "test_index": 0,
                "args": None,
                "expected": None,
                "actual": None,
                "error_type": "RuntimeError",
                "error_message": msg,
            },
        }

    ff = result.get("first_failure")
    if isinstance(ff, dict):
        has_meta = ff.pop("has_test_meta", False)
        idx = ff.get("test_index", 0)
        if has_meta and isinstance(idx, int) and 0 <= idx < num_total:
            ff["args"] = test_list[idx][0]
            ff["expected"] = test_list[idx][1]
        else:
            ff["args"] = None
            ff["expected"] = None

    return result


__all__ = [
    "evaluate_tests",
    "strict_equal",
]
