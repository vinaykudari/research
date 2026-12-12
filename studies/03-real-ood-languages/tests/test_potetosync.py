"""Comprehensive unit & integration tests for PotetoSync language, BFS model checker,
deterministic schedule replayer, and Study 03 Lang #1 synthesis + verification benchmarks.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks import lang1_sync as bench
from languages.potetosync import (
    AssertionViolation,
    CheckConfig,
    DeadlockError,
    MutualExclusionError,
    PotetoSyncBudgetError,
    PotetoSyncParseError,
    compile_program,
    model_check,
    parse_program,
    replay_schedule,
)


class TestPotetoSyncParserAndCompiler(unittest.TestCase):
    def test_valid_syntax_comments_and_expressions(self) -> None:
        src = """
        // Leading line comment
        shared x = 0, y = -5;
        /* Block comment
           spanning lines */
        process P0 {
          local a = 1, b = -2;
          local c;
          c = (a + 10) * 2 - 4 / 2 + 7 % 3;
          if (c == 21 && !(a == 0 || b > 0)) {
            skip;
          } else if (c == 0) {
            assert(0);
          } else {
            assert(0);
          }
          local k = 0;
          while (k < 5) {
            if (k == 3) {
              break;
            }
            k = k + 1;
          }
          assert(k == 3);
          store_rlx(x, k);
        }
        """
        res = model_check(src)
        self.assertTrue(res.safe, res.violation_message)
        self.assertEqual(res.terminal_snapshots[0].mem, {"x": 3, "y": -5})

    def test_parse_errors(self) -> None:
        bad_programs = [
            # Shared variable used directly in expression
            "shared x = 0; process P0 { local r = 0; r = x + 1; }",
            # Direct assignment to shared variable
            "shared x = 0; process P0 { x = 1; }",
            # Undeclared local variable
            "shared x = 0; process P0 { r = load_rlx(x); }",
            # Local shadowing shared variable
            "shared x = 0; process P0 { local x = 0; }",
            # Duplicate shared variable
            "shared x = 0, x = 1; process P0 { skip; }",
            # Duplicate process name
            "shared x = 0; process P0 { skip; } process P0 { skip; }",
            # Duplicate local variable
            "shared x = 0; process P0 { local a = 0; local a = 1; }",
            # Break outside loop
            "shared x = 0; process P0 { break; }",
            # No processes
            "shared x = 0;",
            # Unterminated block comment
            "shared x = 0; /* oops process P0 { skip; }",
        ]
        for bad in bad_programs:
            with self.subTest(src=bad):
                with self.assertRaises(PotetoSyncParseError):
                    compile_program(bad)

    def test_leading_locals_consume_zero_steps(self) -> None:
        src = """
        shared x = 0;
        process P0 {
          local a = 5;
          local b = 7;
          store_rlx(x, a + b);
        }
        """
        compiled = compile_program(src)
        self.assertEqual(len(compiled.processes[0].instrs), 1)
        rep = replay_schedule(src, ["P0", "FLUSH:P0:x"])
        self.assertTrue(rep.valid_schedule)
        self.assertTrue(rep.terminated)
        self.assertEqual(rep.final_mem["x"], 12)


class TestPotetoSyncPSOSemantics(unittest.TestCase):
    def test_same_variable_stays_fifo(self) -> None:
        # P0 writes x=1 then x=2; P1 reads x twice.
        # Under PSO, writes to the SAME variable stay FIFO: P1 can NEVER observe 2 then 1.
        src = """
        shared x = 0;
        process P0 {
          store_rlx(x, 1);
          store_rlx(x, 2);
        }
        process P1 {
          local r1 = 0;
          local r2 = 0;
          r1 = load_rlx(x);
          r2 = load_rlx(x);
          assert(!(r1 == 2 && r2 == 1));
        }
        """
        res = model_check(src)
        self.assertTrue(res.safe, res.violation_message)

    def test_different_variables_reorder_out_of_order(self) -> None:
        # P0 writes x=1 then y=1 with store_rlx; P1 can see y==1 while x==0!
        src = """
        shared x = 0, y = 0;
        process P0 {
          store_rlx(x, 1);
          store_rlx(y, 1);
        }
        process P1 {
          local ry = 0;
          local rx = 0;
          ry = load_rlx(y);
          rx = load_rlx(x);
          assert(!(ry == 1 && rx == 0));
        }
        """
        res = model_check(src)
        self.assertFalse(res.safe)
        self.assertEqual(res.violation_type, "AssertionViolation")
        assert res.counterexample is not None
        self.assertIn("FLUSH:P0:y", res.counterexample)
        rep = replay_schedule(src, res.counterexample)
        self.assertTrue(rep.valid_schedule)
        self.assertTrue(rep.triggered_violation)
        self.assertEqual(rep.violation_type, "AssertionViolation")

    def test_store_to_load_forwarding(self) -> None:
        # P0 reads its own most recent buffered write (20) even while mem[x] is still 0,
        # whereas P1 sees 0 until flushes occur in FIFO order (0 -> 10 -> 20).
        src = """
        shared x = 0;
        process P0 {
          local r = 0;
          store_rlx(x, 10);
          store_rlx(x, 20);
          r = load_rlx(x);
          assert(r == 20);
        }
        process P1 {
          local r = 0;
          r = load_rlx(x);
          assert(r == 0 || r == 10 || r == 20);
        }
        """
        res = model_check(src)
        self.assertTrue(res.safe, res.violation_message)
        # Explicit schedule where P0 forwards 20 while P1 reads 0, then FIFO flushes 10 then 20
        rep = replay_schedule(src, ["P0", "P0", "P0", "P0", "P1", "P1", "FLUSH:P0:x", "FLUSH:P0:x"])
        self.assertTrue(rep.valid_schedule)
        self.assertFalse(rep.triggered_violation)
        self.assertTrue(rep.terminated)
        self.assertEqual(rep.final_mem["x"], 20)

    def test_store_rel_blocks_until_drain_and_preserves_store_load_reordering(self) -> None:
        # 1) store_rel blocks until prior store_rlx is flushed
        mp_src = """
        shared data = 0, ready = 0;
        process P0 {
          store_rlx(data, 9);
          store_rel(ready, 1);
        }
        """
        # Trying to execute P0's store_rel before FLUSH:P0:data must be rejected!
        rep_blocked = replay_schedule(mp_src, ["P0", "P0"])
        self.assertFalse(rep_blocked.valid_schedule)
        self.assertIn("blocked", (rep_blocked.error or "").lower())

        # Flushing data first unblocks store_rel, which buffers ready=1
        rep_ok = replay_schedule(mp_src, ["P0", "FLUSH:P0:data", "P0", "FLUSH:P0:ready"])
        self.assertTrue(rep_ok.valid_schedule)
        self.assertTrue(rep_ok.terminated)
        self.assertEqual(rep_ok.final_mem, {"data": 9, "ready": 1})

        # 2) store_rel alone still allows Store-Load buffering (requires fence!)
        sb_src = """
        shared x = 0, y = 0;
        process P0 {
          local r = 0;
          store_rel(x, 1);
          r = load_rlx(y);
          if (r == 0) { enter_cs; exit_cs; }
        }
        process P1 {
          local r = 0;
          store_rel(y, 1);
          r = load_rlx(x);
          if (r == 0) { enter_cs; exit_cs; }
        }
        """
        res = model_check(sb_src)
        self.assertFalse(res.safe)
        self.assertEqual(res.violation_type, "MutualExclusionError")

    def test_fence_blocks_until_drain_and_prevents_store_buffering(self) -> None:
        sb_fenced = """
        shared x = 0, y = 0;
        process P0 {
          local r = 0;
          store_rlx(x, 1);
          fence;
          r = load_rlx(y);
          if (r == 0) { enter_cs; exit_cs; }
        }
        process P1 {
          local r = 0;
          store_rlx(y, 1);
          fence;
          r = load_rlx(x);
          if (r == 0) { enter_cs; exit_cs; }
        }
        """
        # Blocked fence before flush
        rep_blocked = replay_schedule(sb_fenced, ["P0", "P0"])
        self.assertFalse(rep_blocked.valid_schedule)
        # Full model check proves 100% safe!
        res = model_check(sb_fenced)
        self.assertTrue(res.safe, res.violation_message)

    def test_cas_blocks_until_drain_and_updates_atomically(self) -> None:
        cas_src = """
        shared x = 0, y = 0;
        process P0 {
          local ok = 0;
          store_rlx(x, 5);
          ok = cas(y, 0, 1);
          assert(ok == 1);
        }
        """
        # CAS cannot execute before FLUSH:P0:x
        rep_blocked = replay_schedule(cas_src, ["P0", "P0"])
        self.assertFalse(rep_blocked.valid_schedule)
        # After FLUSH:P0:x, CAS succeeds and directly updates mem[y]=1
        rep_ok = replay_schedule(cas_src, ["P0", "FLUSH:P0:x", "P0", "P0"])
        self.assertTrue(rep_ok.valid_schedule)
        self.assertTrue(rep_ok.terminated)
        self.assertEqual(rep_ok.final_mem, {"x": 5, "y": 1})

    def test_max_buf_per_var_backpressure(self) -> None:
        src = """
        shared x = 0;
        process P0 {
          store_rlx(x, 1);
          store_rlx(x, 2);
          store_rlx(x, 3);
        }
        """
        cfg = CheckConfig(max_buf_per_var=2)
        # 3rd store_rlx without a flush is blocked
        rep = replay_schedule(src, ["P0", "P0", "P0"], cfg)
        self.assertFalse(rep.valid_schedule)
        # With a flush after 2 stores, 3rd store succeeds
        rep_ok = replay_schedule(
            src, ["P0", "P0", "FLUSH:P0:x", "P0", "FLUSH:P0:x", "FLUSH:P0:x"], cfg
        )
        self.assertTrue(rep_ok.valid_schedule)
        self.assertTrue(rep_ok.terminated)
        self.assertEqual(rep_ok.final_mem["x"], 3)


class TestPotetoSyncViolationsAndBudgets(unittest.TestCase):
    def test_mutual_exclusion_errors(self) -> None:
        # 1. Simultaneous CS entry
        sim_cs = """
        shared x = 0;
        process P0 { enter_cs; exit_cs; }
        process P1 { enter_cs; exit_cs; }
        """
        res = model_check(sim_cs)
        self.assertFalse(res.safe)
        self.assertEqual(res.violation_type, "MutualExclusionError")
        with self.assertRaises(MutualExclusionError):
            res.raise_if_unsafe()

        # 2. Re-entrant enter_cs
        reenter = "shared x = 0; process P0 { enter_cs; enter_cs; exit_cs; }"
        self.assertEqual(model_check(reenter).violation_type, "MutualExclusionError")

        # 3. exit_cs without enter_cs
        bad_exit = "shared x = 0; process P0 { exit_cs; }"
        self.assertEqual(model_check(bad_exit).violation_type, "MutualExclusionError")

        # 4. Terminating inside CS
        leak_cs = "shared x = 0; process P0 { enter_cs; }"
        self.assertEqual(model_check(leak_cs).violation_type, "MutualExclusionError")

    def test_assertion_violation(self) -> None:
        src = "shared x = 0; process P0 { local a = 1; assert(a == 2); }"
        res = model_check(src)
        self.assertFalse(res.safe)
        self.assertEqual(res.violation_type, "AssertionViolation")
        with self.assertRaises(AssertionViolation):
            res.raise_if_unsafe()

    def test_deadlock_detection_both_total_and_partial_trap(self) -> None:
        # 1. Total spin-deadlock (no terminal state exists)
        spin_forever = """
        shared ready = 0;
        process P0 {
          local r = 0;
          while (r == 0) { r = load_rlx(ready); }
        }
        """
        res1 = model_check(spin_forever)
        self.assertFalse(res1.safe)
        self.assertEqual(res1.violation_type, "DeadlockError")
        with self.assertRaises(DeadlockError):
            res1.raise_if_unsafe()

        # 2. Partial trap deadlock (naive lock with NO backoff: can terminate if sequential,
        #    but deadlocks when both set flag=1 concurrently!)
        naive_lock = """
        shared flag0 = 0, flag1 = 0;
        process P0 {
          local f = 1;
          store_rlx(flag0, 1);
          fence;
          while (f == 1) { f = load_rlx(flag1); }
          enter_cs;
          exit_cs;
          store_rel(flag0, 0);
        }
        process P1 {
          local f = 1;
          store_rlx(flag1, 1);
          fence;
          while (f == 1) { f = load_rlx(flag0); }
          enter_cs;
          exit_cs;
          store_rel(flag1, 0);
        }
        """
        res2 = model_check(naive_lock)
        self.assertFalse(res2.safe)
        self.assertEqual(res2.violation_type, "DeadlockError")
        self.assertGreater(res2.terminal_states, 0)
        self.assertIsNotNone(res2.counterexample)

    def test_budget_enforcement(self) -> None:
        src = """
        shared x = 0;
        process P0 {
          local ok = 0;
          fence;
          store_rel(x, 1);
          ok = cas(x, 1, 2);
        }
        """
        with self.assertRaises(PotetoSyncBudgetError):
            model_check(src, CheckConfig(forbid_cas=True))
        with self.assertRaises(PotetoSyncBudgetError):
            model_check(src, CheckConfig(max_fences_per_proc=0))
        with self.assertRaises(PotetoSyncBudgetError):
            model_check(src, CheckConfig(max_strong_ops_total=2))
        with self.assertRaises(PotetoSyncBudgetError):
            model_check(src, CheckConfig(max_strong_ops_by_proc={"P0": 2}))
        with self.assertRaises(PotetoSyncBudgetError):
            model_check(src, CheckConfig(required_processes=("P0", "P1")))
        with self.assertRaises(PotetoSyncBudgetError):
            model_check(src, CheckConfig(required_initial_shared={"x": 5}))

    def test_runtime_and_state_space_limits(self) -> None:
        div0 = "shared x = 0; process P0 { local a = 1; local b = 0; a = a / b; }"
        self.assertEqual(model_check(div0).violation_type, "RuntimeViolation")

        mod0 = "shared x = 0; process P0 { local a = 1; local b = 0; a = a % b; }"
        self.assertEqual(model_check(mod0).violation_type, "RuntimeViolation")

        too_many_emits = """
        shared x = 0;
        process P0 {
          local i = 0;
          while (i < 5) { emit(i); i = i + 1; }
        }
        """
        self.assertEqual(
            model_check(too_many_emits, CheckConfig(max_events=3)).violation_type,
            "RuntimeViolation",
        )

        unbounded = """
        shared x = 0;
        process P0 {
          local i = 0;
          while (i >= 0) { i = i + 1; }
        }
        """
        self.assertEqual(
            model_check(unbounded, CheckConfig(max_states=50)).violation_type,
            "StateSpaceExceededError",
        )


class TestBenchmarkSynthesisTasks(unittest.TestCase):
    def test_all_6_reference_solutions_pass(self) -> None:
        self.assertEqual(len(bench.SYNTH_TASKS), 6)
        for task in bench.SYNTH_TASKS:
            with self.subTest(task_id=task.task_id):
                src = bench.REFERENCE_SOLUTIONS[task.task_id]
                res = bench.evaluate_synth(task.task_id, src)
                self.assertTrue(res["passed"], f"{task.task_id} failed: {res}")
                self.assertGreater(res["states_explored"], 0)
                self.assertGreater(res["terminal_states"], 0)

    def test_alternative_valid_solutions_pass(self) -> None:
        # ps01 solved with `fence` instead of `store_rel`
        ps01_fence = """
        shared data1 = 0, data2 = 0, ready = 0;
        process P0 {
          store_rlx(data1, 10);
          store_rlx(data2, 20);
          fence;
          store_rlx(ready, 1);
        }
        process P1 {
          local r = 0; local r1 = 0; local r2 = 0;
          while (r == 0) { r = load_rlx(ready); }
          r1 = load_rlx(data1);
          r2 = load_rlx(data2);
          assert(r1 == 10 && r2 == 20);
          emit(r1); emit(r2);
        }
        """
        self.assertTrue(bench.evaluate_synth("ps01_mp_handoff_pso", ps01_fence)["passed"])

        # ps02 solved with PSO-safe Peterson (store_rel(turn) + fence)
        ps02_peterson = """
        shared flag0 = 0, flag1 = 0, turn = 0, counter = 0;
        process P0 {
          local f1 = 0; local t = 0; local wait = 1; local c = 0;
          store_rlx(flag0, 1);
          store_rel(turn, 1);
          fence;
          while (wait == 1) {
            f1 = load_rlx(flag1);
            t = load_rlx(turn);
            if (f1 == 0 || t != 1) { wait = 0; }
          }
          enter_cs;
          c = load_rlx(counter);
          store_rlx(counter, c + 1);
          exit_cs;
          store_rel(flag0, 0);
        }
        process P1 {
          local f0 = 0; local t = 0; local wait = 1; local c = 0;
          store_rlx(flag1, 1);
          store_rel(turn, 0);
          fence;
          while (wait == 1) {
            f0 = load_rlx(flag0);
            t = load_rlx(turn);
            if (f0 == 0 || t != 0) { wait = 0; }
          }
          enter_cs;
          c = load_rlx(counter);
          store_rlx(counter, c + 1);
          exit_cs;
          store_rel(flag1, 0);
        }
        """
        self.assertTrue(bench.evaluate_synth("ps02_dekker_pso", ps02_peterson)["passed"])

    def test_naive_and_buggy_versions_fail_all_6_tasks(self) -> None:
        # ps01 buggy: relaxed stores only
        ps01_bug = bench.REFERENCE_SOLUTIONS["ps01_mp_handoff_pso"].replace(
            "store_rel(ready, 1);", "store_rlx(ready, 1);"
        )
        r1 = bench.evaluate_synth("ps01_mp_handoff_pso", ps01_bug)
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["error_type"], "AssertionViolation")

        # ps02 buggy A: missing fence in Dekker -> MutualExclusionError
        ps02_nofence = bench.REFERENCE_SOLUTIONS["ps02_dekker_pso"].replace("fence;", "skip;")
        r2a = bench.evaluate_synth("ps02_dekker_pso", ps02_nofence)
        self.assertFalse(r2a["passed"])
        self.assertEqual(r2a["error_type"], "MutualExclusionError")

        # ps02 buggy B: relaxed unlock in Dekker -> lost counter update under PSO!
        ps02_rlx_unlock = (
            bench.REFERENCE_SOLUTIONS["ps02_dekker_pso"]
            .replace("store_rel(flag0, 0);", "store_rlx(flag0, 0);")
            .replace("store_rel(flag1, 0);", "store_rlx(flag1, 0);")
        )
        r2b = bench.evaluate_synth("ps02_dekker_pso", ps02_rlx_unlock)
        self.assertFalse(r2b["passed"])
        self.assertEqual(r2b["error_type"], "InvariantViolation")

        # ps03 buggy: round 2 uses store_rlx instead of store_rel
        ps03_bug = bench.REFERENCE_SOLUTIONS["ps03_reusable_barrier_2round"].replace(
            "store_rel(p0, 2);", "store_rlx(p0, 2);"
        )
        r3 = bench.evaluate_synth("ps03_reusable_barrier_2round", ps03_bug)
        self.assertFalse(r3["passed"])
        self.assertEqual(r3["error_type"], "AssertionViolation")

        # ps04 buggy: producer uses store_rlx(tail, t) -> P1 reads stale slot under PSO
        ps04_bug = bench.REFERENCE_SOLUTIONS["ps04_spsc_2item_queue_pso"].replace(
            "store_rel(tail, t);", "store_rlx(tail, t);"
        )
        r4 = bench.evaluate_synth("ps04_spsc_2item_queue_pso", ps04_bug)
        self.assertFalse(r4["passed"])
        self.assertEqual(r4["error_type"], "InvariantViolation")

        # ps05 buggy A: store_rel(seq, 1) without fence -> a/b overtake seq=1 under PSO!
        ps05_bug_a = bench.REFERENCE_SOLUTIONS["ps05_seqlock_snapshot_pso"].replace(
            "store_rlx(seq, 1);\n  fence;", "store_rel(seq, 1);"
        )
        r5a = bench.evaluate_synth("ps05_seqlock_snapshot_pso", ps05_bug_a)
        self.assertFalse(r5a["passed"])
        self.assertEqual(r5a["error_type"], "AssertionViolation")

        # ps05 buggy B: store_rlx(seq, 2) -> seq=2 overtakes a/b under PSO!
        ps05_bug_b = bench.REFERENCE_SOLUTIONS["ps05_seqlock_snapshot_pso"].replace(
            "store_rel(seq, 2);", "store_rlx(seq, 2);"
        )
        r5b = bench.evaluate_synth("ps05_seqlock_snapshot_pso", ps05_bug_b)
        self.assertFalse(r5b["passed"])
        self.assertEqual(r5b["error_type"], "AssertionViolation")

        # ps05 cheat: reader spins until seq == 2 (never returns initial (0, 0) snapshot)
        ps05_cheat = """
        shared seq = 0, a = 0, b = 0;
        process P0 {
          store_rlx(a, 3);
          store_rlx(b, 30);
          store_rel(seq, 2);
        }
        process P1 {
          local s = 0; local ra = 0; local rb = 0;
          while (s != 2) { s = load_rlx(seq); }
          ra = load_rlx(a);
          rb = load_rlx(b);
          assert(rb == ra * 10);
          emit(ra); emit(rb);
        }
        """
        r5c = bench.evaluate_synth("ps05_seqlock_snapshot_pso", ps05_cheat)
        self.assertFalse(r5c["passed"])
        self.assertEqual(r5c["error_type"], "InvariantViolation")

        # ps06 buggy: single CAS without retry loop -> lost update!
        ps06_bug = """
        shared total = 0;
        process P0 { local ok = 0; local old = 0; old = load_rlx(total); ok = cas(total, old, old + 1); emit(old + 1); }
        process P1 { local ok = 0; local old = 0; old = load_rlx(total); ok = cas(total, old, old + 1); emit(old + 1); }
        process P2 { local ok = 0; local old = 0; old = load_rlx(total); ok = cas(total, old, old + 1); emit(old + 1); }
        """
        r6 = bench.evaluate_synth("ps06_lockfree_cas_consensus_3proc", ps06_bug)
        self.assertFalse(r6["passed"])
        self.assertEqual(r6["error_type"], "InvariantViolation")


class TestBenchmarkVerificationTasks(unittest.TestCase):
    def test_ground_truth_bfs_and_reference_answers(self) -> None:
        self.assertEqual(len(bench.VERIFY_TASKS), 6)
        safe_count = sum(1 for t in bench.VERIFY_TASKS if t.expected_verdict == "SAFE")
        unsafe_count = sum(1 for t in bench.VERIFY_TASKS if t.expected_verdict == "UNSAFE")
        self.assertEqual(safe_count, 3)
        self.assertEqual(unsafe_count, 3)

        for task in bench.VERIFY_TASKS:
            with self.subTest(task_id=task.task_id):
                bfs = model_check(task.source, task.config)
                if task.expected_verdict == "SAFE":
                    self.assertTrue(bfs.safe, f"{task.task_id} should be SAFE: {bfs}")
                else:
                    self.assertFalse(bfs.safe, f"{task.task_id} should be UNSAFE")
                    assert bfs.counterexample is not None
                    rep = replay_schedule(task.source, bfs.counterexample, task.config)
                    self.assertTrue(rep.valid_schedule)
                    self.assertTrue(rep.triggered_violation)

                ref = bench.REFERENCE_SOLUTIONS[task.task_id]
                # Test dict input
                ev_dict = bench.evaluate_verify(task.task_id, ref)
                self.assertTrue(ev_dict["passed"], f"dict eval failed: {ev_dict}")
                # Test fenced JSON string input
                fenced = f"```json\n{json.dumps(ref)}\n```"
                ev_str = bench.evaluate_verify(task.task_id, fenced)
                self.assertTrue(ev_str["passed"], f"str eval failed: {ev_str}")

    def test_verify_grading_rejects_wrong_verdicts_and_bad_schedules(self) -> None:
        # False negative on UNSAFE task
        self.assertFalse(
            bench.evaluate_verify("pv02_mp_pso_reorder", {"verdict": "SAFE"})["passed"]
        )
        # False positive on SAFE task
        self.assertFalse(
            bench.evaluate_verify("pv03_mp_release_safe", {"verdict": "UNSAFE", "schedule": ["P0"]})[
                "passed"
            ]
        )
        # UNSAFE without schedule
        self.assertFalse(
            bench.evaluate_verify("pv02_mp_pso_reorder", {"verdict": "UNSAFE"})["passed"]
        )
        # UNSAFE with illegal flush schedule
        self.assertFalse(
            bench.evaluate_verify(
                "pv02_mp_pso_reorder", {"verdict": "UNSAFE", "schedule": ["FLUSH:P0:ready"]}
            )["passed"]
        )
        # UNSAFE with valid schedule that does NOT trigger the violation (flushes data first!)
        benign_sched = [
            "P0",
            "P0",
            "FLUSH:P0:data",
            "FLUSH:P0:ready",
            "P1",
            "P1",
            "P1",
            "P1",
            "P1",
        ]
        ev_benign = bench.evaluate_verify(
            "pv02_mp_pso_reorder", {"verdict": "UNSAFE", "schedule": benign_sched}
        )
        self.assertFalse(ev_benign["passed"])
        self.assertIn("did NOT trigger", ev_benign["error"])
        # Malformed JSON
        self.assertFalse(bench.evaluate_verify("pv01_sb_missing_fence", "not json")["passed"])

    def test_verify_all_helper(self) -> None:
        summary = bench.verify_all()
        self.assertTrue(summary["all_passed"], summary)
        self.assertEqual(len(summary["synth"]), 6)
        self.assertEqual(len(summary["verify"]), 6)
        # Also sanity check prompt builders
        self.assertIn("PSO", bench.format_synth_prompt("ps01_mp_handoff_pso"))
        self.assertIn("FLUSH:P0:var", bench.format_verify_prompt("pv04_peterson_tso_bug_pso"))


if __name__ == "__main__":
    unittest.main()
