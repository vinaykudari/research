"""Independent semantics checks, witnesses, negative cases and track isolation."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.weave_repair import nearest
from analysis.v2_stats import compare, load, signed_rank
from benchmarks import apex_v2 as v2
from benchmarks.weave_trace import trace_tasks
from harness.study3_runner import TRACK_LOADERS
from languages import potetocam as cam, potetopipe as pipe, potetorelay as relay
from languages import potetosuperopt as arx, potetotap as tap, potetoweave as weave


class Suite(unittest.TestCase):
    def test_scores_replay(self):
        profiles = load()
        for tracks in profiles.values():
            for rows in tracks.values():
                self.assertTrue(all(r["used_tools"] is False for r in rows.values() if r["api_ok"]))

    def test_paired_statistics(self):
        costs = {i: {"minimum_flips": i % 2 + 1} for i in range(5)}
        zeros = {i: {"minimum_flips": 0} for i in costs}
        self.assertEqual(signed_rank(costs, zeros)["p"], 2/32)
        self.assertEqual(signed_rank(costs, costs)["p"], 1)
        success = {"api_ok": True, "passed": True}
        timeout = {"api_ok": False, "passed": False}
        result = compare({1: success, 2: success}, {1: success, 2: timeout})
        self.assertEqual(result["left_only"], 1)
        self.assertEqual(result["returned_pairs"]["left_only"], 0)

    def test_repair_bruteforce(self):
        # Small networks can admit more than one optimal witness.
        stages = [1, 2, 1]
        best = {}
        for bits in product(("00", "01", "10", "11"), repeat=3):
            goal = tuple(weave.route(4, stages, ["swap " + b for b in bits]))
            best[goal] = min(best.get(goal, 7), "".join(bits).count("1"))
        for target, optimum in best.items():
            changes, _ = nearest(4, stages, target, ["00"]*3)
            self.assertEqual(len(changes), optimum)

    def test_paired_registry(self):
        a, b = [TRACK_LOADERS["v2_" + mode]() for mode in ("direct", "guided")]
        self.assertEqual(len(set(x.task_id for x in a)), 24)
        for t, left, right in zip(v2.tasks(), a, b, strict=True):
            with self.subTest(t.id):
                self.assertEqual(left.task_id, right.task_id)
                self.assertNotIn(t.hint, left.prompt)
                self.assertIn(t.hint, right.prompt)
                self.assertNotIn(t.reference, left.prompt)
                for it in (left, right):
                    self.assertTrue(it.evaluator("```\n" + t.reference + "\n```")["passed"])
                    self.assertFalse(it.evaluator("not a program")["passed"])
                    self.assertFalse(it.evaluator(t.reference.split("\n", 1)[1])["passed"])

    def test_budget_independent_of_meaning(self):
        t = next(v2.byte_tasks())
        r = t.evaluate(t.reference + "\nrol 4\nrol 4")
        self.assertEqual(r["details"]["mismatches"], 0)
        self.assertEqual(r["error_type"], "BudgetError")
        self.assertEqual(t.evaluate("add 1")["error_type"], "WrongAnswer")
        for malformed in ("", "xor 256", "add -1", "not 0", "rol 3", "rol 1 extra"):
            self.assertEqual(t.evaluate(malformed)["error_type"], "ParseError")

    def test_arithmetic_and_rotations(self):
        for line, table in arx.OPS.items():
            op, k = line.split()
            k = int(k)
            for x in range(256):
                bits = f"{x:08b}"
                self.assertEqual(table[x], dict(rol=int(bits[k:] + bits[:k], 2), xor=x ^ k,
                                                  add=(x+k) % 256, sub=(x-k) % 256)[op])
            self.assertTrue(any(table.translate(other) == arx.IDENTITY for other in arx.OPS.values()))
        self.assertEqual(arx.execute(["rol 1", "add 19"])[129], 22)

    def test_shortest_path(self):
        for t in v2.byte_tasks():
            self.assertEqual(arx.certificate(t.expected, t.budget)["minimum"], t.budget)
        self.assertIsNone(arx.certificate(arx.execute(["rol 1", "add 1"]), 1)["minimum"])
        self.assertEqual(arx.certificate(arx.execute(["xor 5"]), 3)["minimum"], 1)

    def test_lane_direction(self):
        self.assertEqual(weave.route(8, [2], ["swap 1001"]), [2, 1, 0, 3, 4, 7, 6, 5])
        self.assertEqual(weave.route(4, [1, 2], ["swap 10", "swap 01"]), [1, 3, 2, 0])
        for lines in ([], ["swap 100"], ["swap 10x1"], ["swap 0 0"], ["switch 1000"]):
            with self.assertRaises(ValueError):
                weave.route(8, [2], lines)

    def test_nearest(self):
        target = [1, 3, 2, 0]
        changes, witness = nearest(4, [1, 2], target, ["00", "00"])
        self.assertEqual(len(changes), 2)
        self.assertEqual(weave.route(4, [1, 2], witness), target)

    def test_trace_equivalence(self):
        for mask, idx, end in zip(*(trace_tasks(m) for m in ("mask", "index", "endpoint")), strict=True):
            self.assertEqual(mask.expected, idx.expected)
            self.assertEqual(mask.statement.split("Strides")[1], idx.statement.split("Strides")[1])
            for t in (mask, idx, end):
                self.assertTrue(t.evaluate(t.reference)["passed"])
            self.assertTrue(end.evaluate(mask.reference)["passed"])
            self.assertEqual(mask.execute.args[1], end.execute.args[1])
            self.assertEqual(len(mask.expected), 96)
            # An independent oracle reads exchanges off successive printed vectors.
            rows = [list(map(int, r.split())) for r in mask.statement.splitlines()[-7:]]
            switches = "".join(str(int(before[i] != after[i])) for before, after, d in
                               zip(rows, rows[1:], mask.execute.args[1]) for i in range(32) if i & d == 0)
            self.assertEqual(switches, mask.expected)
            self.assertEqual(rows[-1], end.expected)

    def test_index_syntax(self):
        self.assertEqual(weave.encode_indices(32, [2], ["swap 5 0"]), ["swap 1001000000000000"])
        self.assertEqual(weave.encode_indices(4, [1], ["swap"]), ["swap 00"])
        for src in ("swap 1", "swap 0 0", "swap -1", "swap 4", "swap +0"):
            with self.assertRaises(ValueError):
                weave.encode_indices(4, [1], [src])

    def test_partial_trace_decoder(self):
        for mode in ("partial", "rule", "even", "all"):
            for task in trace_tasks(mode):
                n, strides = task.execute.args
                vectors = [list(map(int, line.split()[-n:])) for line in task.statement.splitlines()
                           if len(line.split()) >= n and line.split()[-1].isdigit()]
                start, end, *middle = vectors
                if mode == "all":
                    middle = middle[1::2]
                self.assertEqual(len(middle), 2)
                rows = [start, *middle, end]
                solution = []
                for i in range(3):
                    solution.extend(weave.decode_pair(rows[i], rows[i+1], *strides[2*i:2*i+2]))
                self.assertEqual("\n".join(solution), task.reference)
        with self.assertRaises(ValueError):
            weave.decode_pair([0, 1], [0, 1], 1, 1)
        with self.assertRaises(ValueError):
            weave.decode_pair(list(range(8)), list(reversed(range(8))), 1, 2)

    def test_holdout_isolation(self):
        discovery = {t.expected for t in trace_tasks("mask")}
        for even, full in zip(trace_tasks("even"), trace_tasks("all"), strict=True):
            self.assertEqual(even.reference, full.reference)
            self.assertEqual(even.expected, full.expected)
            self.assertNotIn("".join(s.split()[1] for s in even.reference.splitlines()), discovery)
            without_odd = [s for s in full.statement.splitlines()
                           if not s.startswith(("After stage 1 ", "After stage 3 ", "After stage 5 "))]
            self.assertEqual(even.statement.splitlines(), without_odd)

    def test_multiple_constants(self):
        self.assertEqual(tap.coefficients(["add 0 1 0", "add 1 2 0"]), [1, 3, 13])
        for src in ("add 0 0 0", "sub 1 2 0", "add 0 7 0", "add 0 1 1"):
            with self.assertRaises(ValueError):
                tap.coefficients([src])
        for src in (["add 0 2 0", "sub 0 1 1"], [f"add {i} 6 0" for i in range(3)]):
            with self.assertRaises(ValueError):
                tap.coefficients(src)
        for t in v2.tap_tasks():
            for x in (-11, 17):
                values = [x]
                for line in t.reference.splitlines():
                    op, a, k, b = line.split()
                    values.append(values[int(a)] * 2**int(k) + (1 if op == "add" else -1)*values[int(b)])
                self.assertTrue(all(c*x in values for c in t.expected))

    def test_priority(self):
        self.assertEqual(cam.classify(2, ["case 10 0", "case 1* 1", "case ** 2"]), [2, 2, 0, 1])
        for src in ("case 10 4", "case * 1", "case x* 1"):
            with self.assertRaises(ValueError):
                cam.classify(2, [src])
        self.assertEqual(cam.minimum(2, [0, 0, 0, 0], 1), 0)
        self.assertIsNone(cam.minimum(2, [0, 1, 1, 0], 1))
        self.assertEqual(cam.minimum(2, [0, 1, 1, 0], 2), 2)

    def test_cam_bitmask_oracle(self):
        for t in v2.cam_tasks():
            for x, expected in enumerate(t.expected):
                y = 0
                for line in reversed(t.reference.splitlines()):
                    _, pat, q = line.split()
                    mask = int("".join("0" if p == "*" else "1" for p in pat), 2)
                    if x & mask == int(pat.replace("*", "0"), 2):
                        y = int(q)
                self.assertEqual(y, expected)

    def test_relay_product(self):
        spec = [((1, "?"), (0, "0")), ((1, "0"), (0, "1"))]
        self.assertEqual(relay.check(spec, ["on 0 0 0 0"]), ["01"])
        self.assertEqual(relay.check(spec, ["on 1 1 0 0", "on 1 0 0 1"]), [None])
        with self.assertRaises(ValueError):
            relay.certificate(spec, [0, 0])
        for line in ("on 1 1 0 0", "on 0 ? 0 0"):
            with self.assertRaises(ValueError):
                relay.parse([line])

    def test_relay_minimum(self):
        for params in v2.RELAY_CASES:
            spec, groups, lines = v2.expand(*params)
            cert = relay.certificate(spec, [g[0] for g in groups])
            self.assertEqual(cert["lower_bound"], len(lines))
            impl = relay.parse(lines)
            for i, group in enumerate(groups):
                for state, bit in product(group, range(2)):
                    dest, out = spec[state][bit]
                    q, y = impl[i][bit]
                    self.assertIn(dest, groups[q])
                    self.assertIn(out, ("?", y))

    def test_pipeline(self):
        loop = pipe.Loop(4, 9, ((0, 3), (0, 1)), ((0, 1, 1),))
        self.assertEqual(loop.check(["issue 0 6", "issue 1 5"]), [None, None])
        self.assertEqual(loop.check(["issue 0 6", "issue 1 2"]),
                         ["port collision 0,1", "late result 0->1 at distance 1"])
        for src in (["issue 0 3"], ["issue 0 4"]*2, ["issue 1 10"], ["issue 2 1"]):
            with self.assertRaises(ValueError):
                loop.check(src)

    def test_simulate_pipeline(self):
        for t in v2.pipe_tasks():
            loop = t.execute.__self__
            starts = [int(l.split()[2]) for l in t.reference.splitlines()]
            occupied = set()
            for i in range(8):
                for (port, _), start in zip(loop.jobs, starts):
                    key = (port, start + i * loop.period)
                    self.assertNotIn(key, occupied)
                    occupied.add(key)
                for u, v, d in loop.edges:
                    self.assertLessEqual(starts[u] + loop.jobs[u][1] + i * loop.period,
                                         starts[v] + (i+d) * loop.period)
