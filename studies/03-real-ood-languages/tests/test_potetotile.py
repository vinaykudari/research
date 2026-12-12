"""Comprehensive unit test suite for Study 03 Real Language #11 (`PotetoTile`).

Verifies:
  1. Lexer, parser, comments, optional `[out: ...]`, strength 1/2 declarations, `_` null
     glue rejection in `strength`, duplicate tile / conflicting strength errors, and seed
     glue strength immutability.
  2. Exact aTAM (tau = 2) cooperative binding physics:
     - single strength-1 glue does NOT attach (`1 < 2`);
     - two strength-1 glues cooperatively attach (`1 + 1 = 2`);
     - single strength-2 glue unilaterally attaches (`2 >= 2`);
     - `_` never binds to `_` (even with 4 neighbors);
     - mismatching glues contribute 0 strength (standard Winfree aTAM, not hard block);
     - tiles are strictly non-rotatable.
  3. Exact `NonDeterministicTileError` detection (both local frontier ambiguity AND
     multi-schedule race-condition divergence across BFS / LIFO / coord-order / random).
  4. `RunawayGrowthError`, `PotetoTileBudgetError`, and `evaluate_tests` Study 01/02/03
     schema invariant (`error_type == "WrongAnswer"` on mismatch, never `None`).
  5. Both worked mini-examples in `POTETOTILE_SPEC`.
  6. All 6 synthesis reference solutions (`pt01`..`pt06`) passing 42/42 unseen multi-width
     tests across BFS, LIFO, coord-asc, coord-desc, and randomized attachment orders with
     100% identical final 2D crystals, cross-checked against independent Python oracles,
     plus adversarial buggy-program rejection tests.
  7. `verify_all()` passes 100% in well under 5 seconds.
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang11_tile as l11
from languages import potetotile as pt


# ---------------------------------------------------------------------------
# Independent Pure-Python Oracles (Separate from Benchmark Module)
# ---------------------------------------------------------------------------


def _indep_rule110_step(row: str) -> str:
    n = len(row)
    out = []
    for i in range(n):
        l = 0 if i == 0 else int(row[i - 1])
        c = int(row[i])
        r = 0 if i == n - 1 else int(row[i + 1])
        idx = (l << 2) | (c << 1) | r
        out.append(str((110 >> idx) & 1))
    return "".join(out)


def _indep_rule110_history(bits: str, steps: int) -> list[str]:
    hist = [bits]
    cur = bits
    for _ in range(steps):
        cur = _indep_rule110_step(cur)
        hist.append(cur)
    return hist


# ---------------------------------------------------------------------------
# 1. Parser, Strength Declarations & Static Validation Tests
# ---------------------------------------------------------------------------


class TestParserAndStaticValidation(unittest.TestCase):
    def test_valid_parse_comments_out_labels_and_strengths(self) -> None:
        src = """
        // Header comment
        strength 2: s_start, turn_e;
        strength 1: weak_g;

        // Default out label = tile name; explicit int & ident out labels; reordered sides
        tile Copy0 [out: 0] { S: b0, W: go, N: b0, E: go };
        tile Copy1 [out: -1] { N: 1, E: 0, S: _, W: weak_g };
        tile ImplicitOut { N: s_start, E: _, S: turn_e } // trailing ';' and W omitted -> '_'
        """
        ts = pt.parse_tileset(src)
        self.assertEqual(ts.num_tile_types, 3)
        self.assertEqual(ts.glue_strength("s_start"), 2)
        self.assertEqual(ts.glue_strength("turn_e"), 2)
        self.assertEqual(ts.glue_strength("weak_g"), 1)
        self.assertEqual(ts.glue_strength("b0"), 1)  # undeclared defaults to 1
        self.assertEqual(ts.glue_strength("_"), 0)

        t0, t1, t2 = ts.tiles
        self.assertEqual((t0.name, t0.out, t0.north, t0.east, t0.south, t0.west),
                         ("Copy0", "0", "b0", "go", "b0", "go"))
        self.assertEqual((t1.name, t1.out, t1.north, t1.east, t1.south, t1.west),
                         ("Copy1", "-1", "1", "0", "_", "weak_g"))
        self.assertEqual((t2.name, t2.out, t2.west), ("ImplicitOut", "ImplicitOut", "_"))

    def test_null_glue_in_strength_decl_rejected(self) -> None:
        with self.assertRaises(pt.PotetoTileStaticError):
            pt.parse_tileset("strength 2: _;\ntile A { N: _, E: _, S: _, W: _ };")

    def test_invalid_strength_values_rejected(self) -> None:
        for bad in ("0", "3", "99"):
            with self.assertRaises(pt.PotetoTileStaticError):
                pt.parse_tileset(f"strength {bad}: g;\ntile A {{ N: g, E: _, S: _, W: _ }};")

    def test_conflicting_strength_declarations_rejected(self) -> None:
        src = """
        strength 2: g;
        strength 1: g;
        tile A { N: g, E: _, S: _, W: _ };
        """
        with self.assertRaises(pt.PotetoTileStaticError):
            pt.parse_tileset(src)

    def test_duplicate_tile_name_and_empty_tileset_rejected(self) -> None:
        with self.assertRaises(pt.PotetoTileStaticError):
            pt.parse_tileset("strength 2: a;")
        with self.assertRaises(pt.PotetoTileStaticError):
            pt.parse_tileset("   // only a comment, zero tiles")
        with self.assertRaises(pt.PotetoTileStaticError):
            pt.parse_tileset(
                "tile Dup { N: a, E: _, S: _, W: _ };\n"
                "tile Dup { N: b, E: _, S: _, W: _ };"
            )

    def test_parse_errors_on_malformed_syntax(self) -> None:
        bad_programs = [
            "",
            "   ",
            "tile A { };",
            "tile A [out: ] { N: a };",
            "tile A { North: a, E: _, S: _, W: _ };",
            "tile A { N: a, N: b, E: _, S: _, W: _ };",
            "tile 1Bad { N: a, E: _, S: _, W: _ };",
            "tile tile { N: a, E: _, S: _, W: _ };",
            "strength 2: a",  # missing semicolon
        ]
        for src in bad_programs:
            with self.assertRaises(pt.PotetoTileParseError, msg=f"Should fail parse: {src!r}"):
                pt.parse_tileset(src)

    def test_budget_error_enforced(self) -> None:
        src = """
        tile A { N: a, E: _, S: _, W: _ };
        tile B { N: b, E: _, S: _, W: _ };
        tile C { N: c, E: _, S: _, W: _ };
        """
        with self.assertRaises(pt.PotetoTileBudgetError):
            pt.parse_tileset(src, max_tile_types=2)

    def test_seed_glue_strength_override_forbidden_but_matching_redecl_allowed(self) -> None:
        seed = pt.SeedAssembly(
            tiles={
                (0, 0): pt.TileSpec("S0", "S", north="weak_s", east="strong_s", is_seed=True),
            },
            glue_strengths={"strong_s": 2},
        )
        # Upgrading seed strength-1 glue to strength 2 MUST fail
        with self.assertRaises(pt.PotetoTileStaticError):
            pt.simulate_atam(
                "strength 2: weak_s;\ntile A { N: _, E: _, S: weak_s, W: _ };",
                seed,
            )
        # Downgrading seed strength-2 glue to strength 1 MUST fail
        with self.assertRaises(pt.PotetoTileStaticError):
            pt.simulate_atam(
                "strength 1: strong_s;\ntile A { N: _, E: _, S: _, W: strong_s };",
                seed,
            )
        # Matching redeclaration AND omitting redeclaration MUST both succeed
        res1 = pt.simulate_atam(
            "strength 2: strong_s;\ntile A [out: ok] { N: _, E: _, S: _, W: strong_s };",
            seed,
        )
        res2 = pt.simulate_atam(
            "tile A [out: ok] { N: _, E: _, S: _, W: strong_s };",
            seed,
        )
        self.assertEqual(res1.assembly[(1, 0)].out, "ok")
        self.assertEqual(res2.assembly[(1, 0)].out, "ok")


# ---------------------------------------------------------------------------
# 2. Exact aTAM (tau = 2) Cooperative Binding Physics Tests
# ---------------------------------------------------------------------------


class TestCooperativeBindingPhysics(unittest.TestCase):
    def test_strength_1_alone_does_not_attach_but_cooperative_1_plus_1_does(self) -> None:
        # Single seed tile at (0, 0) exposing N: a (str 1) -> strength 1 < 2 -> NO growth!
        seed_single = pt.SeedAssembly(
            tiles={(0, 0): pt.TileSpec("S0", "S", north="a", is_seed=True)},
        )
        src = "tile Coop [out: OK] { N: _, E: _, S: a, W: b };"
        res_none = pt.simulate_atam(src, seed_single)
        self.assertEqual(res_none.tiles_placed, 0)
        self.assertNotIn((0, 1), res_none.assembly)

        # Add West neighbor (-1, 1) exposing E: b (str 1) -> 1 + 1 = 2 -> attaches at (0, 1)!
        seed_coop = pt.SeedAssembly(
            tiles={
                (0, 0): pt.TileSpec("S0", "S", north="a", is_seed=True),
                (-1, 1): pt.TileSpec("S1", "S", east="b", is_seed=True),
            },
        )
        res_coop = pt.simulate_atam(src, seed_coop)
        self.assertEqual(res_coop.tiles_placed, 1)
        self.assertEqual(res_coop.assembly[(0, 1)].out, "OK")

    def test_strength_2_attaches_unilaterally(self) -> None:
        seed = pt.SeedAssembly(
            tiles={(0, 0): pt.TileSpec("S0", "S", north="strong", is_seed=True)},
            glue_strengths={"strong": 2},
        )
        res = pt.simulate_atam(
            "strength 2: strong;\ntile Top [out: T] { N: _, E: _, S: strong, W: _ };",
            seed,
        )
        self.assertEqual(res.tiles_placed, 1)
        self.assertEqual(res.assembly[(0, 1)].out, "T")

    def test_null_glues_never_bind_even_surrounded_on_4_sides(self) -> None:
        # Pocket at (0, 0) surrounded on all 4 sides by null glues `_`
        seed = pt.SeedAssembly(
            tiles={
                (0, 1): pt.TileSpec("N0", "S", is_seed=True),
                (1, 0): pt.TileSpec("E0", "S", is_seed=True),
                (0, -1): pt.TileSpec("S0", "S", is_seed=True),
                (-1, 0): pt.TileSpec("W0", "S", is_seed=True),
            },
        )
        res = pt.simulate_atam("tile NullTile { N: _, E: _, S: _, W: _ };", seed)
        self.assertEqual(res.tiles_placed, 0)
        self.assertNotIn((0, 0), res.assembly)

    def test_mismatches_contribute_zero_not_hard_block_and_tiles_are_non_rotatable(self) -> None:
        # (0, 1) has S: a (str 1), W: b (str 1), AND E: mismatch_e (str 1)
        seed = pt.SeedAssembly(
            tiles={
                (0, 0): pt.TileSpec("S0", "S", north="a", is_seed=True),
                (-1, 1): pt.TileSpec("W0", "S", east="b", is_seed=True),
                (1, 1): pt.TileSpec("E0", "S", west="mismatch_e", is_seed=True),
            },
        )
        # Tile matches S:a + W:b = 2, even though E:other != mismatch_e (0 strength) -> attaches!
        res = pt.simulate_atam(
            "tile Match [out: M] { N: _, E: other, S: a, W: b };",
            seed,
        )
        self.assertEqual(res.tiles_placed, 1)
        self.assertEqual(res.assembly[(0, 1)].out, "M")

        # Rotated version (N: a, E: b instead of S: a, W: b) MUST NOT attach (non-rotatable!)
        res_rot = pt.simulate_atam(
            "tile Rotated { N: a, E: b, S: _, W: _ };",
            seed,
        )
        self.assertEqual(res_rot.tiles_placed, 0)


# ---------------------------------------------------------------------------
# 3. Nondeterminism, Runaway Growth & Schema Invariant Tests
# ---------------------------------------------------------------------------


class TestConfluenceRunawayAndSchema(unittest.TestCase):
    def test_immediate_frontier_conflict_raises_nondeterministic(self) -> None:
        seed = pt.SeedAssembly(
            tiles={(0, 0): pt.TileSpec("S0", "S", north="go", is_seed=True)},
            glue_strengths={"go": 2},
        )
        src = """
        strength 2: go;
        tile TileA [out: A] { N: _, E: _, S: go, W: _ };
        tile TileB [out: B] { N: _, E: _, S: go, W: _ };
        """
        with self.assertRaises(pt.NonDeterministicTileError) as ctx:
            pt.simulate_atam(src, seed)
        self.assertEqual(ctx.exception.coord, (0, 1))
        self.assertEqual(ctx.exception.competing_tiles, ("TileA", "TileB"))

    def test_asynchronous_race_condition_caught_across_schedules(self) -> None:
        # Asymmetric arms racing toward (1, 1):
        #   Left arm (1 hop):  (0,0) -> (0,1) -> (1,1) placing `FromWest`
        #   Right arm (2 hops): (3,0) -> (3,1) -> (2,1) -> (1,1) placing `FromEast`
        # Under single-schedule BFS alone, `FromWest` wins BEFORE `(2,1)` arrives (zero local conflict!),
        # whereas `coord_desc` / `lifo` runs the right arm first and places `FromEast` at `(1,1)`.
        # Multi-schedule confluence verification catches this silent BFS race!
        seed = pt.SeedAssembly(
            tiles={
                (0, 0): pt.TileSpec("L0", "S", north="uL", is_seed=True),
                (3, 0): pt.TileSpec("R0", "S", north="uR", is_seed=True),
            },
            glue_strengths={"uL": 2, "uR": 2},
        )
        src = """
        strength 2: uL, uR, pushE, stepW, pushW;
        tile LeftArm  { N: _, E: pushE, S: uL, W: _     };
        tile RightArm { N: _, E: _,     S: uR, W: stepW };
        tile RightMid { N: _, E: stepW, S: _,  W: pushW };
        tile FromWest [out: L] { N: _, E: _,     S: _, W: pushE };
        tile FromEast [out: R] { N: _, E: pushW, S: _, W: _     };
        """
        # BFS-only misses the race and places FromWest at (1, 1):
        bfs_only = pt.simulate_atam(src, seed, verify_confluence=False)
        self.assertEqual(bfs_only.assembly[(1, 1)].name, "FromWest")

        # Default verify_confluence=True catches the schedule divergence at (1, 1)!
        with self.assertRaises(pt.NonDeterministicTileError) as ctx:
            pt.simulate_atam(src, seed, verify_confluence=True)
        self.assertEqual(ctx.exception.coord, (1, 1))
        self.assertEqual(ctx.exception.competing_tiles, ("FromEast", "FromWest"))

    def test_runaway_growth_error(self) -> None:
        seed = pt.SeedAssembly(
            tiles={(0, 0): pt.TileSpec("S0", "S", east="inf", is_seed=True)},
            glue_strengths={"inf": 2},
        )
        src = """
        strength 2: inf;
        tile Forever { N: _, E: inf, S: _, W: inf };
        """
        with self.assertRaises(pt.RunawayGrowthError):
            pt.simulate_atam(src, seed, max_tiles_placed=25)

    def test_evaluate_tests_schema_invariants(self) -> None:
        seed = pt.SeedAssembly(
            tiles={(0, 0): pt.TileSpec("S0", "S", east="g", is_seed=True)},
            glue_strengths={"g": 2},
        )
        tests = [(seed, {(0, 0): "S", (1, 0): "EXPECTED"})]

        # WrongAnswer invariant: error_type MUST be "WrongAnswer", never None!
        res_wa = pt.evaluate_tests(
            "strength 2: g;\ntile T [out: WRONG] { N: _, E: _, S: _, W: g };",
            tests,
        )
        self.assertFalse(res_wa["passed"])
        self.assertEqual(res_wa["num_passed"], 0)
        self.assertEqual(res_wa["num_total"], 1)
        self.assertEqual(res_wa["error_type"], "WrongAnswer")
        self.assertIsNotNone(res_wa["error_message"])
        self.assertIsNotNone(res_wa["first_failure"])

        # ParseError invariant
        res_pe = pt.evaluate_tests("bad syntax", tests)
        self.assertFalse(res_pe["passed"])
        self.assertEqual(res_pe["error_type"], "PotetoTileParseError")

        # BudgetError invariant
        res_be = pt.evaluate_tests(
            "tile A { N: a };\ntile B { N: b };",
            tests,
            max_tile_types=1,
        )
        self.assertFalse(res_be["passed"])
        self.assertEqual(res_be["error_type"], "PotetoTileBudgetError")

        # NonDeterministicTileError invariant
        res_nd = pt.evaluate_tests(
            "strength 2: g;\ntile A { W: g };\ntile B { W: g };",
            tests,
        )
        self.assertFalse(res_nd["passed"])
        self.assertEqual(res_nd["error_type"], "NonDeterministicTileError")

        # RunawayGrowthError invariant
        res_rg = pt.evaluate_tests(
            "strength 2: g;\ntile Loop { E: g, W: g };",
            tests,
            max_tiles_placed=15,
        )
        self.assertFalse(res_rg["passed"])
        self.assertEqual(res_rg["error_type"], "RunawayGrowthError")


# ---------------------------------------------------------------------------
# 4. Spec Worked Mini-Examples & Prompt Builder Tests
# ---------------------------------------------------------------------------


class TestSpecWorkedExamples(unittest.TestCase):
    def test_worked_example_1_1d_strength2_bar(self) -> None:
        ex1 = l11.WORKED_EXAMPLES[0]
        res = pt.simulate_atam(ex1["source"], ex1["seed"], verify_confluence=True)
        self.assertEqual(res.schedules_verified, 7)
        self.assertEqual({p: t.out for p, t in res.assembly.items()}, ex1["expected"])

    def test_worked_example_2_2d_xor_quadrant(self) -> None:
        ex2 = l11.WORKED_EXAMPLES[1]
        res = pt.simulate_atam(ex2["source"], ex2["seed"], verify_confluence=True)
        self.assertEqual(res.schedules_verified, 7)
        self.assertEqual(res.tiles_placed, 12)
        got_rows = [[res.assembly[(x, y)].out for x in range(4)] for y in (1, 2, 3)]
        self.assertEqual(got_rows, ex2["expected_rows"])

    def test_prompt_builder_and_task_lookup(self) -> None:
        self.assertEqual(len(l11.SYNTH_TASKS), 6)
        for task in l11.SYNTH_TASKS:
            self.assertIs(l11.get_synth_task(task.id), task)
            self.assertEqual(len(task.public_tests), 2)
            self.assertEqual(len(task.hidden_tests), 5)
            self.assertEqual(len(task.all_tests), 7)
            prompt = l11.build_synth_prompt(task)
            self.assertIn("PotetoTile", prompt)
            self.assertIn(task.id, prompt)
            self.assertIn(f"max_tile_types = {task.max_tile_types}", prompt)
        with self.assertRaises(KeyError):
            l11.get_synth_task("nonexistent_task")


# ---------------------------------------------------------------------------
# 5. All 6 Synthesis Tasks (42/42 Unseen Multi-Width Tests + Multi-Schedule Confluence)
# ---------------------------------------------------------------------------


class TestAllSixSynthesisTasks(unittest.TestCase):
    def test_all_42_tests_pass_across_all_schedules_and_match_independent_oracles(self) -> None:
        total_passed = 0
        for task in l11.SYNTH_TASKS:
            src = l11.REFERENCE_SOLUTIONS[task.id]
            parsed = pt.parse_tileset(src, max_tile_types=task.max_tile_types)
            self.assertLessEqual(
                parsed.num_tile_types,
                task.max_tile_types,
                f"{task.id}: {parsed.num_tile_types} > {task.max_tile_types}",
            )
            eval_res = l11.evaluate_synth(
                task.id,
                src,
                include_hidden=True,
                verify_confluence=True,
                random_trials=3,
            )
            self.assertTrue(
                eval_res["passed"],
                f"{task.id} failed: {eval_res['error_type']} - {eval_res['error_message']}",
            )
            self.assertEqual(eval_res["num_passed"], 7)
            self.assertEqual(eval_res["num_total"], 7)
            self.assertIsNone(eval_res["error_type"])
            total_passed += eval_res["num_passed"]

            # Explicitly verify multi-schedule confluence count & independent oracles
            for seed, expected in task.all_tests:
                sim = pt.simulate_atam(
                    parsed,
                    seed,
                    max_tiles_placed=task.max_tiles_placed,
                    verify_confluence=True,
                    random_trials=3,
                )
                self.assertEqual(sim.schedules_verified, 7)

                if task.id == "pt01_square_nxn_crystal":
                    n = seed.metadata["N"]
                    self.assertEqual(sim.total_tiles, n * n)
                    self.assertEqual((sim.min_x, sim.max_x, sim.min_y, sim.max_y), (0, n - 1, 0, n - 1))
                elif task.id == "pt02_binary_counter_exact_halt":
                    n, v0 = seed.metadata["N"], seed.metadata["v0"]
                    expected_max_y = (1 << n) - 1 - v0
                    self.assertEqual(sim.max_y, expected_max_y)
                    for y in range(expected_max_y + 1):
                        got = "".join(sim.assembly[(x, y)].out for x in range(n))
                        self.assertEqual(int(got, 2), v0 + y)
                elif task.id == "pt03_boustrophedon_bit_sort_crystal":
                    bits = seed.metadata["bits"]
                    got = "".join(sim.assembly[(x, sim.max_y)].out for x in range(len(bits)))
                    self.assertEqual(got, "".join(sorted(bits)))
                elif task.id == "pt04_2d_balanced_bits_crystal":
                    bits = seed.metadata["bits"]
                    n = len(bits)
                    exp_v = "YES" if bits.count("1") == bits.count("0") else "NO"
                    self.assertEqual(sim.assembly[(n, sim.max_y)].out, exp_v)
                elif task.id == "pt05_2d_palindrome_crystal":
                    bits = seed.metadata["bits"]
                    exp_v = "YES" if bits == bits[::-1] else "NO"
                    top_x = max(x for (x, y) in sim.assembly if y == sim.max_y)
                    self.assertEqual(sim.assembly[(top_x, sim.max_y)].out, exp_v)
                elif task.id == "pt06_2d_rule110_steps_crystal":
                    bits, steps = seed.metadata["bits"], seed.metadata["T"]
                    indep = _indep_rule110_history(bits, steps)
                    self.assertEqual(expected, indep)
                    for k, exp_row in enumerate(indep):
                        got = "".join(sim.assembly[(x, 2 * k)].out for x in range(len(bits)))
                        self.assertEqual(got, exp_row)

        self.assertEqual(total_passed, 42)

    def test_adversarial_buggy_solutions_rejected(self) -> None:
        # 1. pt01: naive column-0 strength-2 repeater overgrows infinitely -> RunawayGrowthError
        bad_pt01 = """
        strength 2: L;
        tile Up  { N: L, E: r, S: L, W: _ };
        tile Mid { N: M, E: r, S: M, W: r };
        tile End { N: R, E: _, S: R, W: r };
        """
        r1 = l11.evaluate_synth("pt01_square_nxn_crystal", bad_pt01)
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["error_type"], "RunawayGrowthError")

        # 2. pt01: halts 1 row early (only fills row y=1) -> WrongAnswer
        short_pt01 = """
        strength 2: L;
        tile SeedL { N: _, E: r, S: L, W: _ };
        tile Mid   { N: _, E: r, S: M, W: r };
        tile End   { N: _, E: _, S: R, W: r };
        """
        r1b = l11.evaluate_synth("pt01_square_nxn_crystal", short_pt01)
        self.assertFalse(r1b["passed"])
        self.assertEqual(r1b["error_type"], "WrongAnswer")

        # 3. pt04: 1-row parity-only cheat (cannot distinguish count(1)==count(0) from even length!)
        parity_cheat_pt04 = """
        strength 2: turn_L;
        tile S0 { N: _, E: e, S: turn_L, W: _ };
        tile P0 { N: _, E: o, S: b0,     W: e };
        tile P1 { N: _, E: o, S: b1,     W: e };
        tile Q0 { N: _, E: e, S: b0,     W: o };
        tile Q1 { N: _, E: e, S: b1,     W: o };
        tile EY [out: YES] { N: _, E: _, S: wall_R, W: e };
        tile EN [out: NO]  { N: _, E: _, S: wall_R, W: o };
        """
        r4 = l11.evaluate_synth("pt04_2d_balanced_bits_crystal", parity_cheat_pt04)
        self.assertFalse(r4["passed"])
        self.assertEqual(r4["error_type"], "WrongAnswer")

        # 4. pt06: buggy Rule 110 where 111->1 instead of 0 -> WrongAnswer
        buggy_pt06 = l11.REFERENCE_SOLUTIONS["pt06_2d_rule110_steps_crystal"].replace(
            "tile RL_not_1 [out: 0] { N: b0,    E: r1, S: f_not, W: r1   };",
            "tile RL_not_1 [out: 1] { N: b1,    E: r1, S: f_not, W: r1   };",
        )
        r6 = l11.evaluate_synth("pt06_2d_rule110_steps_crystal", buggy_pt06)
        self.assertFalse(r6["passed"])
        self.assertEqual(r6["error_type"], "WrongAnswer")


# ---------------------------------------------------------------------------
# 6. `verify_all()` End-to-End & Performance Gate (< 5 seconds)
# ---------------------------------------------------------------------------


class TestVerifyAllAndSpeed(unittest.TestCase):
    def test_verify_all_passes_under_5_seconds(self) -> None:
        t0 = time.perf_counter()
        report = l11.verify_all()
        elapsed = time.perf_counter() - t0

        self.assertEqual(len(report), 8)  # 6 synthesis tasks + 2 worked examples
        for name, entry in report.items():
            self.assertTrue(entry["passed"], f"verify_all entry failed: {name} -> {entry}")
        self.assertLess(elapsed, 5.0, f"verify_all() took {elapsed:.3f}s (expected < 5s)")


if __name__ == "__main__":
    unittest.main()
