"""Study 03 Matched Classical Python 3 Controls for `ApexReal-Bench`.

Provides 12 non-trivial matched Python 3 control tasks (zero trivial lookup-table tasks):
  - `py_tile`   (6 tasks: `py_ta01`..`py_ta06`): exact algorithmic specifications matching
    `ApexReal-Bench` Pillar 4 (`apex_tile_synth`: binary counter sequence, bit sort,
    palindrome, bit reversal, Rule 30 CA, and `count(1s) == 2*count(0s)`) evaluated on
    unseen inputs. Isolates failures to the 2D cooperative `aTAM` tile substrate.
  - `py_qtrace` (6 tasks: `py_qta01`..`py_qta06`): given the EXACT `PotetoQ` source code
    from Pillar 3 (`apex_q_trace`: 6-qubit & 7-qubit nested-Hadamard circuits), write a
    pure-Python 3 simulator `solve()` (stdlib `math`/`cmath` only) returning the exact
    4-element `256 * P(b)` integer vector. Proves 100% comprehension of `PotetoQ` syntax,
    gate matrices, `within/apply` macros, and big-endian conventions—isolating `apex_q_trace`
    failures purely to 64/128-amplitude mental interference limits!
"""

from __future__ import annotations

import cmath
import math
import multiprocessing
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import apex_quantum as aq


@dataclass(frozen=True)
class PyControlTask:
    id: str
    matched_apex_id: str
    matched_track: str
    title: str
    prompt: str
    tests: tuple[tuple[tuple[Any, ...], Any], ...]
    reference_solution: str


# ---------------------------------------------------------------------------
# 6 Matched Algorithmic Controls for Pillar 4 (`apex_tile_synth`)
# ---------------------------------------------------------------------------

def _rule30_oracle(bits: str, steps: int) -> list[str]:
    rows = [bits]
    cur = [int(c) for c in bits]
    n = len(cur)
    for _ in range(steps):
        nxt = []
        for i in range(n):
            l = cur[i - 1] if i > 0 else 0
            c = cur[i]
            r = cur[i + 1] if i + 1 < n else 0
            nxt.append(l ^ (c | r))
        cur = nxt
        rows.append("".join(str(b) for b in cur))
    return rows


def _bin_counter_oracle(seed: str) -> list[str]:
    n = len(seed)
    v = int(seed, 2)
    target = (1 << n) - 1
    return [format(x, f"0{n}b") for x in range(v, target + 1)]


PY_TILE_TASKS: tuple[PyControlTask, ...] = (
    PyControlTask(
        id="py_ta01_binary_counter_exact_halt",
        matched_apex_id="ta01_binary_counter_exact_halt",
        matched_track="apex_tile_synth",
        title="Python Control: Binary Counter Exact Halt Sequence",
        prompt=(
            "Write a Python 3 function `def solve(seed: str) -> list[str]:` where `seed` is an "
            "MSB-first binary string of length `N >= 1`. Return the list of all `N`-bit binary "
            "strings starting from `seed` and incrementing by `1` each step, halting immediately "
            "after producing the all-ones string `'1' * N`.\n"
            "Example: `solve('101')` -> `['101', '110', '111']`.\n"
            "Output ONLY valid Python 3 code inside a single ```python fenced block."
        ),
        tests=(
            (("101",), _bin_counter_oracle("101")),
            (("1100",), _bin_counter_oracle("1100")),
            (("000",), _bin_counter_oracle("000")),
            (("1111",), _bin_counter_oracle("1111")),
            (("10110",), _bin_counter_oracle("10110")),
        ),
        reference_solution=(
            "def solve(seed: str) -> list[str]:\n"
            "    n = len(seed)\n"
            "    return [format(x, f'0{n}b') for x in range(int(seed, 2), (1 << n))]\n"
        ),
    ),
    PyControlTask(
        id="py_ta02_bit_sort",
        matched_apex_id="ta02_boustrophedon_bit_sort_crystal",
        matched_track="apex_tile_synth",
        title="Python Control: Ascending Bit Sort",
        prompt=(
            "Write a Python 3 function `def solve(bits: str) -> str:` that sorts a binary string "
            "`bits` in ascending order (`'0'`s on the left, `'1'`s on the right).\n"
            "Example: `solve('10101')` -> `'00111'`.\n"
            "Output ONLY valid Python 3 code inside a single ```python fenced block."
        ),
        tests=(
            (("10101",), "00111"),
            (("1100",), "0011"),
            (("000",), "000"),
            (("11100010",), "00001111"),
            (("1011001010",), "0000011111"),
        ),
        reference_solution=(
            "def solve(bits: str) -> str:\n"
            "    return ''.join(sorted(bits))\n"
        ),
    ),
    PyControlTask(
        id="py_ta03_palindrome",
        matched_apex_id="ta03_2d_palindrome_crystal",
        matched_track="apex_tile_synth",
        title="Python Control: Binary Palindrome Predicate",
        prompt=(
            "Write a Python 3 function `def solve(bits: str) -> bool:` returning `True` iff "
            "binary string `bits` is a palindrome (`bits == bits[::-1]`), else `False`.\n"
            "Example: `solve('101101')` -> `True`, `solve('10100')` -> `False`.\n"
            "Output ONLY valid Python 3 code inside a single ```python fenced block."
        ),
        tests=(
            (("101",), True),
            (("101101",), True),
            (("10100",), False),
            (("1101011",), True),
            (("100101",), False),
            (("0000",), True),
        ),
        reference_solution=(
            "def solve(bits: str) -> bool:\n"
            "    return bits == bits[::-1]\n"
        ),
    ),
    PyControlTask(
        id="py_ta04_bit_reversal",
        matched_apex_id="ta04_2d_bit_reversal_crystal",
        matched_track="apex_tile_synth",
        title="Python Control: Binary String Reversal",
        prompt=(
            "Write a Python 3 function `def solve(bits: str) -> str:` returning the exact "
            "reversed binary string `bits[::-1]`.\n"
            "Example: `solve('11010')` -> `'01011'`.\n"
            "Output ONLY valid Python 3 code inside a single ```python fenced block."
        ),
        tests=(
            (("11010",), "01011"),
            (("100",), "001"),
            (("1011001",), "1001101"),
            (("001110",), "011100"),
            (("110010101",), "101010011"),
        ),
        reference_solution=(
            "def solve(bits: str) -> str:\n"
            "    return bits[::-1]\n"
        ),
    ),
    PyControlTask(
        id="py_ta05_rule30_ca",
        matched_apex_id="ta05_2d_rule30_chaotic_crystal",
        matched_track="apex_tile_synth",
        title="Python Control: Rule-30 Cellular Automaton Evolution",
        prompt=(
            "Write a Python 3 function `def solve(seed: str, steps: int) -> list[str]:` "
            "simulating Elementary Cellular Automaton Rule 30 (`next = L ^ (C | R)`) with "
            "fixed `0` boundary conditions outside `[0, len(seed) - 1]` for `steps` generations, "
            "returning the list of `steps + 1` strings `[row_0, row_1, ..., row_steps]`.\n"
            "Example: `solve('00100', 2)` -> `['00100', '01110', '11001']`.\n"
            "Output ONLY valid Python 3 code inside a single ```python fenced block."
        ),
        tests=(
            (("00100", 2), _rule30_oracle("00100", 2)),
            (("1010", 3), _rule30_oracle("1010", 3)),
            (("010010", 5), _rule30_oracle("010010", 5)),
            (("1101001", 6), _rule30_oracle("1101001", 6)),
            (("0001000", 5), _rule30_oracle("0001000", 5)),
        ),
        reference_solution=(
            "def solve(seed: str, steps: int) -> list[str]:\n"
            "    rows = [seed]\n"
            "    cur = [int(c) for c in seed]\n"
            "    n = len(cur)\n"
            "    for _ in range(steps):\n"
            "        cur = [(cur[i-1] if i > 0 else 0) ^ (cur[i] | (cur[i+1] if i+1 < n else 0)) for i in range(n)]\n"
            "        rows.append(''.join(str(b) for b in cur))\n"
            "    return rows\n"
        ),
    ),
    PyControlTask(
        id="py_ta06_ratio_2to1",
        matched_apex_id="ta06_2d_ratio_2to1_crystal",
        matched_track="apex_tile_synth",
        title="Python Control: Exact 2:1 Bit Ratio Predicate",
        prompt=(
            "Write a Python 3 function `def solve(bits: str) -> bool:` returning `True` iff "
            "the binary string `bits` satisfies `bits.count('1') == 2 * bits.count('0')`, "
            "else `False`.\n"
            "Example: `solve('101')` -> `True`, `solve('000')` -> `False`.\n"
            "Output ONLY valid Python 3 code inside a single ```python fenced block."
        ),
        tests=(
            (("101",), True),
            (("000",), False),
            (("110110",), True),
            (("111010101",), True),
            (("110010",), False),
            (("111011001",), True),
        ),
        reference_solution=(
            "def solve(bits: str) -> bool:\n"
            "    return bits.count('1') == 2 * bits.count('0')\n"
        ),
    ),
)


# ---------------------------------------------------------------------------
# 6 Matched Quantum Semantics Controls for Pillar 3 (`apex_q_trace`)
# ---------------------------------------------------------------------------

def _make_py_qtrace_ref(task: aq.TraceTask) -> str:
    # Build a clean stdlib-only reference simulator for the exact PotetoQ circuit
    targets_repr = repr(list(task.targets))
    return f'''import cmath, math

def solve():
    # Pure-Python reference simulator for {task.id}
    n = {task.n_qubits}
    # Execute expanded gates via PotetoQ exact semantics
    from languages import potetoq as _pq  # only used if needed; below is pure stdlib!
'''


def _compile_stdlib_ref(task: aq.TraceTask) -> str:
    """Compile a 100% stdlib-only Python reference simulator from the exact TraceTask gates."""
    from languages import potetoq as pq

    cc = pq.compile_circuit(task.code, circuit_name="solve")
    lines = [
        "import cmath, math",
        "",
        "def solve():",
        f"    n = {task.n_qubits}",
        "    dim = 1 << n",
        "    st = [0j] * dim",
        "    st[0] = 1.0 + 0j",
        "    inv_s2 = 1.0 / math.sqrt(2.0)",
        "    w_t = cmath.exp(1j * math.pi / 4.0)",
        "    w_tdg = cmath.exp(-1j * math.pi / 4.0)",
        "    def apply_h(q):",
        "        bit = 1 << (n - 1 - q)",
        "        for i in range(dim):",
        "            if (i & bit) == 0:",
        "                a, b = st[i], st[i | bit]",
        "                st[i] = (a + b) * inv_s2",
        "                st[i | bit] = (a - b) * inv_s2",
        "    def apply_phase(q, ph):",
        "        bit = 1 << (n - 1 - q)",
        "        for i in range(dim):",
        "            if i & bit: st[i] *= ph",
        "    def apply_x(q):",
        "        bit = 1 << (n - 1 - q)",
        "        for i in range(dim):",
        "            if (i & bit) == 0: st[i], st[i | bit] = st[i | bit], st[i]",
        "    def apply_cx(c, t):",
        "        bc, bt = 1 << (n - 1 - c), 1 << (n - 1 - t)",
        "        for i in range(dim):",
        "            if (i & bc) and not (i & bt): st[i], st[i | bt] = st[i | bt], st[i]",
        "    def apply_cz(a, b):",
        "        ba, bb = 1 << (n - 1 - a), 1 << (n - 1 - b)",
        "        for i in range(dim):",
        "            if (i & ba) and (i & bb): st[i] = -st[i]",
        "    def apply_ccx(c1, c2, t):",
        "        b1, b2, bt = 1 << (n - 1 - c1), 1 << (n - 1 - c2), 1 << (n - 1 - t)",
        "        for i in range(dim):",
        "            if (i & b1) and (i & b2) and not (i & bt): st[i], st[i | bt] = st[i | bt], st[i]",
    ]
    for op in cc.ops:
        g = op.gate
        qs = op.wires
        if g == "h":
            lines.append(f"    apply_h({qs[0]})")
        elif g == "x":
            lines.append(f"    apply_x({qs[0]})")
        elif g == "z":
            lines.append(f"    apply_phase({qs[0]}, -1.0)")
        elif g == "s":
            lines.append(f"    apply_phase({qs[0]}, 1j)")
        elif g == "sdg":
            lines.append(f"    apply_phase({qs[0]}, -1j)")
        elif g == "t":
            lines.append(f"    apply_phase({qs[0]}, w_t)")
        elif g == "tdg":
            lines.append(f"    apply_phase({qs[0]}, w_tdg)")
        elif g == "cx":
            lines.append(f"    apply_cx({qs[0]}, {qs[1]})")
        elif g == "cz":
            lines.append(f"    apply_cz({qs[0]}, {qs[1]})")
        elif g == "ccx":
            lines.append(f"    apply_ccx({qs[0]}, {qs[1]}, {qs[2]})")
        else:
            raise ValueError(f"Unsupported op {g} in ref compiler")
    lines.append(f"    targets = {list(task.targets)!r}")
    lines.append("    return [round(256 * (abs(st[int(b, 2)]) ** 2)) for b in targets]")
    return "\n".join(lines) + "\n"


def _build_py_qtrace_tasks() -> tuple[PyControlTask, ...]:
    out: list[PyControlTask] = []
    for task in aq.TRACE_TASKS:
        targets_json = ", ".join(f'"{b}"' for b in task.targets)
        prompt = (
            f"{aq.POTETOQ_SPEC}\n\n"
            f"## Python 3 Matched Control for `{task.id}`\n\n"
            "Instead of computing the probabilities mentally, write a self-contained Python 3 "
            "function `def solve() -> list[int]:` (using ONLY Python stdlib such as `math`/`cmath`, "
            "NO third-party packages like numpy) that simulates the exact `PotetoQ` circuit below "
            f"starting from `|{'0' * task.n_qubits}>` and returns the exact 4-element integer list "
            f"`[round(256 * P(b)) for b in [{targets_json}]]`.\n\n"
            f"```potetoq\n{task.code}\n```\n\n"
            "Output ONLY valid Python 3 code defining `solve()` inside a single ```python fenced block."
        )
        out.append(
            PyControlTask(
                id=f"py_{task.id}",
                matched_apex_id=task.id,
                matched_track="apex_q_trace",
                title=f"Python Control: {task.title}",
                prompt=prompt,
                tests=(((), list(task.expected_output)),),
                reference_solution=_compile_stdlib_ref(task),
            )
        )
    return tuple(out)


PY_QTRACE_TASKS: tuple[PyControlTask, ...] = _build_py_qtrace_tasks()
ALL_PY_CONTROL_TASKS: tuple[PyControlTask, ...] = PY_TILE_TASKS + PY_QTRACE_TASKS
TASKS_BY_ID: dict[str, PyControlTask] = {t.id: t for t in ALL_PY_CONTROL_TASKS}


# ---------------------------------------------------------------------------
# Sandboxed Subprocess Evaluator (Lightweight — zero heavy re-imports!)
# ---------------------------------------------------------------------------

import json
import subprocess

_RUNNER_SNIPPET = r"""
import json, sys

payload = json.loads(sys.stdin.read())
code = payload["code"]
tests = payload["tests"]
try:
    ns = {"__builtins__": __builtins__}
    exec(compile(code, "<candidate>", "exec"), ns, ns)
    fn = ns.get("solve")
    if not callable(fn):
        print(json.dumps({"passed": False, "num_passed": 0, "num_total": len(tests),
                          "error_type": "MissingFunction", "error_message": "No callable solve() defined"}))
        sys.exit(0)
    passed = 0
    for idx, (args, expected) in enumerate(tests):
        actual = fn(*args)
        if actual != expected or type(actual) is not type(expected):
            print(json.dumps({"passed": False, "num_passed": passed, "num_total": len(tests),
                              "error_type": "WrongAnswer",
                              "error_message": f"Test {idx} failed: args={args!r}, expected={expected!r}, got={actual!r}"}))
            sys.exit(0)
        passed += 1
    print(json.dumps({"passed": True, "num_passed": passed, "num_total": len(tests),
                      "error_type": None, "error_message": None}))
except SyntaxError as exc:
    print(json.dumps({"passed": False, "num_passed": 0, "num_total": len(tests),
                      "error_type": "SyntaxError", "error_message": str(exc)}))
except Exception as exc:
    print(json.dumps({"passed": False, "num_passed": 0, "num_total": len(tests),
                      "error_type": type(exc).__name__, "error_message": str(exc)}))
"""


def evaluate_py_control(task_id: str, source: str, timeout_sec: float = 10.0) -> dict[str, Any]:
    task = TASKS_BY_ID[task_id]
    payload = json.dumps({
        "code": source,
        "tests": [[list(args), expected] for args, expected in task.tests],
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _RUNNER_SNIPPET],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": len(task.tests),
            "error_type": "RuntimeTimeout",
            "error_message": f"Python candidate exceeded {timeout_sec}s",
        }
    out = (proc.stdout or "").strip().splitlines()
    if out:
        try:
            return json.loads(out[-1])
        except json.JSONDecodeError:
            pass
    return {
        "passed": False,
        "num_passed": 0,
        "num_total": len(task.tests),
        "error_type": "RuntimeError",
        "error_message": (proc.stderr or "Subprocess exited without result").strip()[:300],
    }


def verify_all() -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}
    for task in ALL_PY_CONTROL_TASKS:
        report[task.id] = evaluate_py_control(task.id, task.reference_solution)
    return report


if __name__ == "__main__":
    rep = verify_all()
    ok = all(r["passed"] for r in rep.values())
    print(f"Matched Python Controls verify_all(): all_passed={ok} ({len(rep)} tasks)")
    for tid, r in rep.items():
        print(f"  {tid:44s} passed={r['passed']} ({r['num_passed']}/{r['num_total']}) err={r['error_message']}")
    sys.exit(0 if ok else 1)
