"""Unit tests for Phase 3 PotetoWeave controlled arms and Python controls."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.weave_phase3 import (
    DECODE_RULE,
    N_NETWORKS,
    SEED_START,
    evaluate_py_algo,
    extract_and_verify_py_literal,
    generate_networks,
    phase3_py_algo_items,
    phase3_py_literal_items,
    phase3_weave_tasks,
)
from benchmarks.weave_trace import trace_tasks
from harness.study3_runner import TRACK_LOADERS
from languages.potetoweave import decode_pair


class TestPhase3Weave(unittest.TestCase):
    def test_seed_disjointness_and_decode_pair(self):
        archived_targets = {
            tuple(t.expected)
            for mode in ("endpoint", "even")
            for t in trace_tasks(mode)
        }
        archived_refs = {
            t.reference
            for mode in ("endpoint", "even")
            for t in trace_tasks(mode)
        }
        nets = generate_networks()
        self.assertEqual(len(nets), N_NETWORKS)
        self.assertEqual([n["seed"] for n in nets], list(range(SEED_START, SEED_START + N_NETWORKS)))
        self.assertEqual([n["id"] for n in nets], [f"trace{i:02d}" for i in range(25, 25 + N_NETWORKS)])
        for n in nets:
            self.assertNotIn(tuple(n["vectors"][-1]), archived_targets)
            self.assertNotIn("\n".join(n["masks"]), archived_refs)
            # Re-verify decode_pair independently
            rec = []
            for blk in range(3):
                rec.extend(
                    decode_pair(n["vectors"][2 * blk], n["vectors"][2 * blk + 2], n["strides"][2 * blk], n["strides"][2 * blk + 1])
                )
            self.assertEqual(rec, n["masks"])

    def test_exact_prompt_isolation_between_paired_arms(self):
        even_chrono = phase3_weave_tasks("even_chrono")
        even_rule = phase3_weave_tasks("even_rule")
        all_split = phase3_weave_tasks("all_split")
        all_chrono = phase3_weave_tasks("all_chrono")
        for c, r in zip(even_chrono, even_rule, strict=True):
            self.assertEqual(c.id, r.id)
            self.assertEqual(c.reference, r.reference)
            self.assertEqual(c.expected, r.expected)
            self.assertEqual(c.statement + "\n" + DECODE_RULE, r.statement)
            self.assertTrue(c.evaluate(c.reference)["passed"])
            self.assertTrue(r.evaluate(r.reference)["passed"])
        for s, ch in zip(all_split, all_chrono, strict=True):
            self.assertEqual(s.id, ch.id)
            self.assertEqual(s.reference, ch.reference)
            self.assertEqual(s.expected, ch.expected)
            self.assertIn("Initial and final vectors", s.statement)
            self.assertIn("Vectors in stage order", ch.statement)
            self.assertTrue(s.evaluate(s.reference)["passed"])
            self.assertTrue(ch.evaluate(ch.reference)["passed"])

    def test_py_literal_ast_guard_and_verification(self):
        items = phase3_py_literal_items()
        self.assertEqual(len(items), N_NETWORKS)
        it0 = items[0]
        res = extract_and_verify_py_literal(it0["reference"], it0["strides"], it0["expected"])
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["details"]["mismatches"], 0)

        # Flip 1 bit -> WrongAnswer
        bad_code = it0["reference"].replace("'0", "'1", 1) if "'0" in it0["reference"] else it0["reference"].replace("'1", "'0", 1)
        res_bad = extract_and_verify_py_literal(bad_code, it0["strides"], it0["expected"])
        self.assertFalse(res_bad["passed"])
        self.assertEqual(res_bad["error_type"], "WrongAnswer")

        # Disallow runtime loop / dynamic computation
        cheat_code = (
            "def route_target(lanes):\n"
            "    for d in [1,2,4,8,16,1]:\n"
            "        swap_stage(lanes, d, '0'*16)\n"
            "    return lanes\n"
        )
        res_cheat = extract_and_verify_py_literal(cheat_code, it0["strides"], it0["expected"])
        self.assertFalse(res_cheat["passed"])
        self.assertEqual(res_cheat["error_type"], "ParseError")

    def test_py_algo_reference_solvers(self):
        partial_ref = """
def solve_weave_partial(strides, initial, after2, after4, final):
    rows = [initial, after2, after4, final]
    out = []
    for k in range(3):
        s, e = rows[k], rows[k + 1]
        a, b = strides[2 * k], strides[2 * k + 1]
        m1 = "".join("1" if e.index(x) & a else "0" for i, x in enumerate(s) if not (i & a))
        m2 = "".join("1" if s.index(x) & b else "0" for j, x in enumerate(e) if not (j & b))
        out.append("swap " + m1)
        out.append("swap " + m2)
    return out
"""
        res = evaluate_py_algo(partial_ref, "partial")
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["details"]["passed_cases"], N_NETWORKS)

        # Endpoints-only 2-coloring Benes/butterfly solver for 6 stages (perm of 5 bits + repeat first)
        endpoints_ref = """
def solve_weave_endpoints(strides, initial, final):
    d0 = strides[0]
    mids = strides[1:5]
    # Value v starts at p0 = initial.index(v) and ends at p6 = final.index(v).
    # Stage 0 can flip bit d0; stages 1..4 flip unique bits mids; stage 5 can flip bit d0.
    # For each value v, stages 1..4 uniquely route its remaining 4 bits once stage-0 bit d0 is chosen!
    # Collision constraint: two values sharing the same remaining-4-bit address at any intermediate stage
    # must have OPPOSITE d0 bit! Specifically, after stage 0, two items in the same pair (i, i^d0) must
    # take opposite d0 bits; before stage 5, two items ending in the same pair (j, j^d0) must arrive with
    # opposite d0 bits! That is a 2-regular bipartite graph -> exact 2-coloring!
    pos0 = {v: i for i, v in enumerate(initial)}
    pos6 = {v: i for i, v in enumerate(final)}
    n = 32
    adj = {i: set() for i in range(n)}
    # At every boundary k=0..4 (after stage 0 and after each of stages 1..4),
    # a value's 4 non-d0 address bits are uniquely fixed by p0 and p6:
    # bits in mids[:k] already equal p6, bits in mids[k:] still equal p0.
    # Any two values sharing those 4 bits at any boundary k must occupy opposite d0 planes!
    done_mask = 0
    for k in range(5):
        buckets = {}
        for v in range(n):
            p0, p6 = pos0[v], pos6[v]
            addr = ((p6 & done_mask) | (p0 & ~done_mask)) & ~d0
            buckets.setdefault(addr, []).append(v)
        for grp in buckets.values():
            if len(grp) == 2:
                a, b = grp
                adj[a].add(b)
                adj[b].add(a)
        if k < 4:
            done_mask |= mids[k]
    color = {}
    for v in range(n):
        if v in color:
            continue
        color[v] = 0
        stack = [v]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb not in color:
                    color[nb] = 1 - color[cur]
                    stack.append(nb)
    # Apply stage 0 so each value v moves to lane with bit d0 == color[v]
    lanes = list(initial)
    def apply_mask(d, m):
        lows = [i for i in range(n) if not (i & d)]
        for bit, i in zip(m, lows):
            if bit == "1":
                lanes[i], lanes[i ^ d] = lanes[i ^ d], lanes[i]
    m0 = []
    for i in range(n):
        if not (i & d0):
            want = color[lanes[i]]
            m0.append("1" if want == 1 else "0")
    m0_s = "".join(m0)
    apply_mask(d0, m0_s)
    out = ["swap " + m0_s]
    # Stages 1..4: each flips a unique bit d in mids; greedily route each value to match pos6[v] on bit d!
    for d in mids:
        ms = []
        for i in range(n):
            if not (i & d):
                v = lanes[i]
                want_bit = 1 if (pos6[v] & d) else 0
                ms.append("1" if want_bit == 1 else "0")
        ms_s = "".join(ms)
        apply_mask(d, ms_s)
        out.append("swap " + ms_s)
    # Stage 5 (stride d0): align remaining d0 bit to pos6
    m5 = []
    for i in range(n):
        if not (i & d0):
            v = lanes[i]
            want_bit = 1 if (pos6[v] & d0) else 0
            m5.append("1" if want_bit == 1 else "0")
    m5_s = "".join(m5)
    apply_mask(d0, m5_s)
    out.append("swap " + m5_s)
    return out
"""
        res2 = evaluate_py_algo(endpoints_ref, "endpoints")
        self.assertTrue(res2["passed"], res2)
        self.assertEqual(res2["details"]["passed_cases"], N_NETWORKS)

    def test_runner_tracks_registered(self):
        for tr in ("w3_endpoints", "w3_even_split", "w3_even_chrono", "w3_even_rule",
                   "w3_all_split", "w3_all_chrono", "w3_py_literal", "w3_py_algo"):
            self.assertIn(tr, TRACK_LOADERS)
            items = TRACK_LOADERS[tr]()
            expected_len = 2 if tr == "w3_py_algo" else N_NETWORKS
            self.assertEqual(len(items), expected_len, tr)

    def test_phase3_logs_audit_and_replay(self):
        from analysis.phase3_stats import load_and_audit_phase3

        rows, audit = load_and_audit_phase3()
        self.assertGreaterEqual(audit["total_records"], 359)
        self.assertEqual(audit["tool_violations"], 0)
        self.assertEqual(audit["prompt_hash_checked"], audit["total_records"])
        self.assertEqual(audit["replayed_ok"] + audit["timeouts"], audit["total_records"])
        self.assertEqual(len(rows), audit["total_records"])


if __name__ == "__main__":
    unittest.main()
