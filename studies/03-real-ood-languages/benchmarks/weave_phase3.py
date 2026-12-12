"""Phase 3 pre-registered PotetoWeave mechanistic study (seeds 62964..62983, N=20).

Cleanly isolates:
  1. Row layout / non-adjacent final-vector retrieval (`all_split` vs `all_chrono`, `even_split` vs `even_chrono`)
  2. Analytical decoding rule at fixed effort on fresh seeds (`even_chrono` vs `even_rule`)
  3. Endpoints-only vs partial checkpoints (`endpoints` vs `even_chrono`)
  4. Familiar-language static emission (`py_literal` vs `even_chrono`) and algorithmic mastery (`py_algo`)

Strictly preserves seeds 62940..62963 used in earlier checkpoints.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from functools import partial
from random import Random
from typing import Any

from benchmarks.apex_v2 import Task
from languages.potetoweave import decode_pair, route

SEED_START = 62964
N_NETWORKS = 20

COMMON_HEADER = (
    "PotetoWeave routes a 32-lane SIMD vector. Write one instruction per stage.\n"
    "At stride d the pairs are (i, i XOR d) for all lane positions i in 0..31 with\n"
    "(i AND d) == 0. All pair exchanges in a stage are simultaneous. Positions start\n"
    "at zero and refer to current slots, independent of the values occupying them.\n"
    "Produce the given final vector from the initial vector. Any intermediate vectors are allowed.\n"
    "Write 'swap MASK' where MASK has exactly 16 bits without spaces.\n"
    "In increasing order of lower lane i, a 1 exchanges the pair, 0 leaves it alone.\n"
    "For stride 2, swapping just (0,2) and (5,7) is written\n"
    "swap 1001000000000000"
)

DECODE_RULE = (
    "Shortcut for each two-stage block with start vector S, end vector E and "
    "distinct strides a then b. For each lower lane i of stride a, the first "
    "mask bit is 1 iff S[i] occurs in E at a position with bit a set (position AND a "
    "is nonzero). For each lower lane j of stride b, the second mask bit is 1 iff "
    "E[j] occurs in S at a position with bit b set."
)

PY_LITERAL_HEADER = (
    "You are writing a static Python 3 routing function for a 32-lane vector.\n"
    "Assume this helper is already defined in scope:\n"
    "```python\n"
    "def swap_stage(lanes: list[int], stride: int, mask: str) -> None:\n"
    "    lows = [i for i in range(32) if (i & stride) == 0]\n"
    "    for bit, i in zip(mask, lows):\n"
    "        if bit == '1':\n"
    "            lanes[i], lanes[i ^ stride] = lanes[i ^ stride], lanes[i]\n"
    "```\n"
    "Write `def route_target(lanes: list[int]) -> list[int]:` containing EXACTLY 6\n"
    "direct `swap_stage(lanes, <int_stride>, \"<16_bit_mask>\")` statements (with\n"
    "literal integer strides in order and literal 16-bit '0'/'1' strings, NO loops,\n"
    "comprehensions, helper functions, or runtime search/computation), followed by\n"
    "`return lanes`.\n"
    "Produce the given final vector from the initial vector. Any intermediate vectors are allowed."
)


def generate_networks(n_networks: int = N_NETWORKS, seed_start: int = SEED_START) -> list[dict[str, Any]]:
    """Generate fresh 32-lane, 6-stage networks with verified decode_pair reconstruction."""
    nets = []
    for offset in range(n_networks):
        seed = seed_start + offset
        trace_num = 25 + offset  # trace25..trace44 (after trace01..trace24)
        rng = Random(seed)
        strides = rng.sample([1, 2, 4, 8, 16], 5)
        strides.append(strides[0])
        masks: list[str] = []
        vectors: list[list[int]] = [list(range(32))]
        for d in strides:
            mask = f"{rng.getrandbits(16):016b}"
            masks.append("swap " + mask)
            vectors.append(route(32, strides[: len(masks)], masks))
        # Verify analytical 2-stage decodability for every block
        reconstructed: list[str] = []
        for blk in range(3):
            reconstructed.extend(
                decode_pair(vectors[2 * blk], vectors[2 * blk + 2], strides[2 * blk], strides[2 * blk + 1])
            )
        assert reconstructed == masks, f"decode_pair mismatch on seed {seed}"
        nets.append(
            {
                "id": f"trace{trace_num:02d}",
                "seed": seed,
                "strides": strides,
                "masks": masks,
                "vectors": vectors,
            }
        )
    return nets


def _fmt_vec(vec: list[int]) -> str:
    return " ".join(map(str, vec))


def _build_weave_statement(net: dict[str, Any], mode: str) -> str:
    strides = net["strides"]
    v = net["vectors"]
    if mode == "endpoints":
        body = (
            f"Strides in order {strides}\n"
            f"Initial vector (stage 0): {_fmt_vec(v[0])}\n"
            f"Target final vector (after stage 6): {_fmt_vec(v[6])}"
        )
    elif mode == "even_split":
        body = (
            f"Strides in order {strides}\n"
            f"Initial and final vectors\n"
            f"{_fmt_vec(v[0])}\n"
            f"{_fmt_vec(v[6])}\n"
            f"Optional intermediate vectors from one solution\n"
            f"After stage 2 {_fmt_vec(v[2])}\n"
            f"After stage 4 {_fmt_vec(v[4])}"
        )
    elif mode in ("even_chrono", "even_rule"):
        body = (
            f"Strides in order {strides}\n"
            f"Vectors in stage order (intermediate rows are optional from one solution)\n"
            f"Stage 0 (initial): {_fmt_vec(v[0])}\n"
            f"After stage 2: {_fmt_vec(v[2])}\n"
            f"After stage 4: {_fmt_vec(v[4])}\n"
            f"After stage 6 (target): {_fmt_vec(v[6])}"
        )
        if mode == "even_rule":
            body += "\n" + DECODE_RULE
    elif mode == "all_split":
        mids = "\n".join(f"After stage {i} {_fmt_vec(v[i])}" for i in range(1, 6))
        body = (
            f"Strides in order {strides}\n"
            f"Initial and final vectors\n"
            f"{_fmt_vec(v[0])}\n"
            f"{_fmt_vec(v[6])}\n"
            f"Optional intermediate vectors from one solution\n"
            f"{mids}"
        )
    elif mode == "all_chrono":
        mids = "\n".join(f"After stage {i}: {_fmt_vec(v[i])}" for i in range(1, 6))
        body = (
            f"Strides in order {strides}\n"
            f"Vectors in stage order (intermediate rows are optional from one solution)\n"
            f"Stage 0 (initial): {_fmt_vec(v[0])}\n"
            f"{mids}\n"
            f"After stage 6 (target): {_fmt_vec(v[6])}"
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return f"{COMMON_HEADER}\n{body}"


def phase3_weave_tasks(mode: str) -> list[Task]:
    """Build the 20 fresh PotetoWeave tasks for a given Phase 3 protocol arm."""
    out: list[Task] = []
    for net in generate_networks():
        statement = _build_weave_statement(net, mode)
        out.append(
            Task(
                id=net["id"],
                language="PotetoWeave",
                title=f"Phase3 {mode} ({net['id']})",
                statement=statement,
                hint="",
                reference="\n".join(net["masks"]),
                execute=partial(route, 32, net["strides"]),
                expected=net["vectors"][-1],
                budget=len(net["strides"]),
            )
        )
    return out


def extract_and_verify_py_literal(source: str, strides: list[int], expected: list[int]) -> dict[str, Any]:
    """AST-verify a static Python 3 route_target(lanes) program and execute it via PotetoWeave."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {
            "passed": False,
            "error_type": "ParseError",
            "error_message": f"Python syntax error: {exc}",
            "details": {},
            "extracted": source,
        }

    # Find route_target function; allow helper definition of swap_stage if echoed by the model
    fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "route_target":
            fn = node
        elif isinstance(node, ast.FunctionDef) and node.name == "swap_stage":
            continue
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        else:
            return {
                "passed": False,
                "error_type": "ParseError",
                "error_message": f"Disallowed top-level statement: {type(node).__name__}",
                "details": {},
                "extracted": source,
            }

    if fn is None:
        return {
            "passed": False,
            "error_type": "ParseError",
            "error_message": "Missing def route_target(lanes)",
            "details": {},
            "extracted": source,
        }

    # Verify body consists solely of 6 literal swap_stage(lanes, int, str) calls + return lanes
    swap_lines: list[str] = []
    seen_return = False
    for stmt in fn.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue  # docstring allowed
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if not (isinstance(call.func, ast.Name) and call.func.id == "swap_stage"):
                return {
                    "passed": False,
                    "error_type": "ParseError",
                    "error_message": "Only direct swap_stage(...) calls are allowed in route_target",
                    "details": {},
                    "extracted": source,
                }
            if len(call.args) != 3 or call.keywords:
                return {
                    "passed": False,
                    "error_type": "ParseError",
                    "error_message": "swap_stage must take exactly 3 positional arguments",
                    "details": {},
                    "extracted": source,
                }
            arg_lanes, arg_stride, arg_mask = call.args
            if not (isinstance(arg_lanes, ast.Name) and arg_lanes.id == "lanes"):
                return {
                    "passed": False,
                    "error_type": "ParseError",
                    "error_message": "First argument to swap_stage must be lanes",
                    "details": {},
                    "extracted": source,
                }
            if not (
                isinstance(arg_stride, ast.Constant)
                and isinstance(arg_stride.value, int)
                and not isinstance(arg_stride.value, bool)
            ):
                return {
                    "passed": False,
                    "error_type": "ParseError",
                    "error_message": "Stride argument must be a literal integer",
                    "details": {},
                    "extracted": source,
                }
            if not (isinstance(arg_mask, ast.Constant) and isinstance(arg_mask.value, str)):
                return {
                    "passed": False,
                    "error_type": "ParseError",
                    "error_message": "Mask argument must be a literal 16-bit string",
                    "details": {},
                    "extracted": source,
                }
            stage_idx = len(swap_lines)
            if stage_idx >= len(strides) or arg_stride.value != strides[stage_idx]:
                return {
                    "passed": False,
                    "error_type": "ParseError",
                    "error_message": f"Stage {stage_idx + 1} stride mismatch: got {arg_stride.value}",
                    "details": {},
                    "extracted": source,
                }
            mask_str = arg_mask.value
            if len(mask_str) != 16 or set(mask_str) - {"0", "1"}:
                return {
                    "passed": False,
                    "error_type": "ParseError",
                    "error_message": f"Invalid 16-bit mask literal: {mask_str!r}",
                    "details": {},
                    "extracted": source,
                }
            swap_lines.append("swap " + mask_str)
        elif isinstance(stmt, ast.Return):
            seen_return = True
        else:
            return {
                "passed": False,
                "error_type": "ParseError",
                "error_message": f"Disallowed statement inside route_target: {type(stmt).__name__}",
                "details": {},
                "extracted": source,
            }

    if len(swap_lines) != len(strides) or not seen_return:
        return {
            "passed": False,
            "error_type": "ParseError",
            "error_message": f"Expected {len(strides)} swap_stage calls and return lanes, got {len(swap_lines)}",
            "details": {"lines": len(swap_lines), "budget": len(strides)},
            "extracted": source,
        }

    actual = route(32, strides, swap_lines)
    bad = [i for i, (a, b) in enumerate(zip(actual, expected)) if a != b]
    details: dict[str, Any] = {
        "lines": len(swap_lines),
        "budget": len(strides),
        "mismatches": len(bad),
        "checked": len(actual),
        "swap_lines": swap_lines,
    }
    if bad:
        details.update(index=bad[0], expected=expected[bad[0]], actual=actual[bad[0]])
        return {
            "passed": False,
            "error_type": "WrongAnswer",
            "error_message": f"first mismatch at index {bad[0]}",
            "details": details,
            "extracted": "\n".join(swap_lines),
        }
    return {
        "passed": True,
        "error_type": None,
        "error_message": None,
        "details": details,
        "extracted": "\n".join(swap_lines),
    }


def phase3_py_literal_items() -> list[dict[str, Any]]:
    """Build 20 familiar-syntax Python 3 literal-mask tasks paired with w3_even_chrono."""
    items = []
    for net in generate_networks():
        v = net["vectors"]
        strides = net["strides"]
        prompt = (
            f"{PY_LITERAL_HEADER}\n"
            f"Strides in order {strides}\n"
            f"Vectors in stage order (intermediate rows are optional from one solution)\n"
            f"Stage 0 (initial): {_fmt_vec(v[0])}\n"
            f"After stage 2: {_fmt_vec(v[2])}\n"
            f"After stage 4: {_fmt_vec(v[4])}\n"
            f"After stage 6 (target): {_fmt_vec(v[6])}\n"
            f"Return only the Python function in one fenced ```python code block. "
            f"No comments or explanations. Any valid solution is accepted."
        )
        ref_calls = "\n".join(
            f"    swap_stage(lanes, {d}, {m.split()[1]!r})" for d, m in zip(strides, net["masks"])
        )
        ref_code = f"def route_target(lanes: list[int]) -> list[int]:\n{ref_calls}\n    return lanes"
        items.append(
            {
                "task_id": net["id"],
                "language": "Python3-WeaveLiteral",
                "title": f"Phase3 py_literal ({net['id']})",
                "prompt": prompt,
                "reference": ref_code,
                "strides": strides,
                "expected": v[-1],
            }
        )
    return items


_ALGO_RUNNER = r"""
import json, sys
payload = json.loads(sys.stdin.read())
code = payload["code"]
fn_name = payload["fn_name"]
mode = payload["mode"]
cases = payload["cases"]
ns = {}
exec(compile(code, "<candidate>", "exec"), ns)
fn = ns.get(fn_name)
if not callable(fn):
    print(json.dumps({"ok": False, "error": f"Missing function {fn_name}"}))
    sys.exit(0)
outputs = []
for c in cases:
    if mode == "partial":
        res = fn(list(c["strides"]), list(c["v0"]), list(c["v2"]), list(c["v4"]), list(c["v6"]))
    else:
        res = fn(list(c["strides"]), list(c["v0"]), list(c["v6"]))
    outputs.append(res)
print(json.dumps({"ok": True, "outputs": outputs}))
"""


def evaluate_py_algo(source: str, mode: str) -> dict[str, Any]:
    """Run a general Python 3 solver against all 20 fresh Phase 3 networks in an isolated subprocess."""
    nets = generate_networks()
    fn_name = "solve_weave_partial" if mode == "partial" else "solve_weave_endpoints"
    cases = [
        {"strides": n["strides"], "v0": n["vectors"][0], "v2": n["vectors"][2], "v4": n["vectors"][4], "v6": n["vectors"][6]}
        for n in nets
    ]
    payload = json.dumps({"code": source, "fn_name": fn_name, "mode": mode, "cases": cases})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _ALGO_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "error_type": "RuntimeTimeout",
            "error_message": "Python solver exceeded 10s limit",
            "details": {},
            "extracted": source,
        }

    if proc.returncode != 0:
        return {
            "passed": False,
            "error_type": "RuntimeError",
            "error_message": (proc.stderr or proc.stdout).strip()[:300],
            "details": {},
            "extracted": source,
        }
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {
            "passed": False,
            "error_type": "ParseError",
            "error_message": f"Invalid runner output: {exc}",
            "details": {},
            "extracted": source,
        }
    if not data.get("ok"):
        return {
            "passed": False,
            "error_type": "ParseError",
            "error_message": str(data.get("error")),
            "details": {},
            "extracted": source,
        }

    passed_cases = 0
    first_fail = None
    for net, raw_lines in zip(nets, data["outputs"]):
        if not isinstance(raw_lines, list) or not all(isinstance(x, str) for x in raw_lines):
            first_fail = first_fail or f"{net['id']}: expected list[str]"
            continue
        norm = [x if x.strip().startswith("swap ") else "swap " + x.strip() for x in raw_lines]
        try:
            actual = route(32, net["strides"], norm)
        except ValueError as exc:
            first_fail = first_fail or f"{net['id']}: {exc}"
            continue
        if actual == net["vectors"][-1]:
            passed_cases += 1
        else:
            first_fail = first_fail or f"{net['id']}: wrong final permutation"

    ok = passed_cases == len(nets)
    return {
        "passed": ok,
        "error_type": None if ok else "WrongAnswer",
        "error_message": None if ok else first_fail,
        "details": {"passed_cases": passed_cases, "total_cases": len(nets)},
        "extracted": source,
    }


def phase3_py_algo_items() -> list[dict[str, Any]]:
    """Build 2 algorithmic mastery controls tested across all 20 fresh networks."""
    p_partial = (
        "PotetoWeave routes a 32-lane SIMD vector through 6 stages.\n"
        "At stride d (a power of two in {1,2,4,8,16}), pairs are (i, i XOR d) for all i in 0..31\n"
        "with (i AND d) == 0, ordered by increasing i. A 16-bit mask string ('0'/'1') specifies\n"
        "which pairs swap simultaneously. The 6 strides consist of a permutation of [1,2,4,8,16]\n"
        "followed by repeating strides[0] as strides[5] (so every 2-stage block has distinct strides).\n\n"
        "Write a pure Python 3 function (standard library only):\n"
        "    def solve_weave_partial(strides: list[int], initial: list[int], after2: list[int], "
        "after4: list[int], final: list[int]) -> list[str]\n"
        "that returns a list of 6 strings `'swap <16-bit-mask>'` transforming `initial` into `final`\n"
        "(any valid 6-stage solution is accepted; `after2` and `after4` are valid intermediate states\n"
        "after stages 2 and 4 of one solution).\n"
        "Return only the Python code in one fenced ```python block."
    )
    p_endpoints = (
        "PotetoWeave routes a 32-lane SIMD vector through 6 stages.\n"
        "At stride d (a power of two in {1,2,4,8,16}), pairs are (i, i XOR d) for all i in 0..31\n"
        "with (i AND d) == 0, ordered by increasing i. A 16-bit mask string ('0'/'1') specifies\n"
        "which pairs swap simultaneously. The 6 strides consist of a permutation of [1,2,4,8,16]\n"
        "followed by repeating strides[0] as strides[5]. You are guaranteed `final` is reachable\n"
        "from `initial` via some 6-stage switch program.\n\n"
        "Write a pure Python 3 function (standard library only):\n"
        "    def solve_weave_endpoints(strides: list[int], initial: list[int], final: list[int]) -> list[str]\n"
        "that returns a list of 6 strings `'swap <16-bit-mask>'` transforming `initial` into `final`.\n"
        "Your function will be tested on 20 unseen 32-lane networks within a 10-second total budget.\n"
        "Return only the Python code in one fenced ```python block."
    )
    return [
        {
            "task_id": "py_algo_partial",
            "language": "Python3-WeaveAlgo",
            "title": "General Python 3 solver (2-stage checkpoints)",
            "prompt": p_partial,
            "mode": "partial",
        },
        {
            "task_id": "py_algo_endpoints",
            "language": "Python3-WeaveAlgo",
            "title": "General Python 3 solver (endpoints only)",
            "prompt": p_endpoints,
            "mode": "endpoints",
        },
    ]
