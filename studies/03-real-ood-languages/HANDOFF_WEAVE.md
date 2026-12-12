# Study 03 handover | After the Astra 6.3 routing experiments

> **Phase 3 Update:** All recommended next experiments below (fresh seeds `62964–62983`, fixed `medium` effort `decode_pair` rule test, chronological vs split row layout, cross-lab replication on `gemini-4-neon:medium`, dual Python 3 controls, complete 6-model `ApexReal-Bench`, and `gemini-4-neon:high` wall probes — `359` new SHA-256-audited evals) have now been completed and synthesized in [RESEARCH_REPORT.md](RESEARCH_REPORT.md), [results/phase3_summary.json](results/phase3_summary.json), [fig5](figures/fig5_weave_mechanistic_crosslab.png), and [fig6](figures/fig6_two_regime_crosslab_wall.png). The original Phase 2 handover notes are preserved below.

Start with the [research report](RESEARCH_REPORT.md), [per-network figure](figures/fig4_weave.png) and [reproduction commands](README.md#reproduce-the-continuation-offline). The [earlier Astra handoff](HANDOFF_ASTRA_6_3.md) describes the first 11 languages and the original model matrix.

## Where the study stands

The [extension](benchmarks/apex_v2.py) adds PotetoSuperopt, PotetoWeave, PotetoTap, PotetoCAM, PotetoRelay and PotetoPipe. Each has four synthesis problems with direct and guided prompts. The new [audit](results/v2_summary.json) covers 144 attempts. All 140 returned responses replayed with zero recorded tool violations. Four timeouts have unknown tool use.

* Astra 6.3 low solved 13/24 direct and 16/24 guided. Among pairs that returned both answers, each prompt won three. Neon low ran only the third task per language. The original cross-lab sweep remains incomplete.
* The clearest lead is PotetoWeave. On the first 12 follow-up networks Astra low solved 0/12 with every second stage visible, 7/12 with those rows plus a decoding rule, and 12/12 with every stage visible in either encoding. The full-trace prompt also changed the instructions and row layout.
* On the [fresh paired test](benchmarks/WEAVE_HOLDOUT.md), Astra medium solved 1/12 with two optional rows and 6/12 with five. All answers were executable. The primary accuracy comparison was inconclusive (exact McNemar p = 0.125, BH q = 0.20). The exploratory and fresh batches cannot establish an effort effect.

## Recommended next experiment

Test whether the decoding rule helps on fresh networks at a fixed effort. The [generator](benchmarks/weave_trace.py) has already used seeds 62940 through 62963. Reserve a new range starting at 62964. Record the sample size, primary comparison and timeout before starting.

1. Keep the same 32 lanes, six stages, bit-mask syntax and final-permutation verifier. Pair every network with and without the rule while showing the same two intermediate vectors. Randomize dispatch order within pairs. Test row placement separately.
2. Verify that [decode_pair](languages/potetoweave.py) recovers each reference from the supplied checkpoints. Accept any correct final permutation. Keep exact success primary and [minimum switch repairs](analysis/weave_repair.py) secondary.
3. Register distinct tracks in [the runner](harness/study3_runner.py). Use a fresh JSONL filename per new protocol. Resume skips completed model, effort, track and task keys even when prompt text changes. The [published audit](analysis/v2_stats.py) deliberately enforces fixed coverage and prompt hashes. Keep new cohorts separate from the archived logs.
4. Report paired wins, timeouts, tool telemetry and uncertainty. Preserve the 180-second cap for comparisons with this checkpoint. A larger sample and independent replication would help distinguish a reliable effect from prompt sensitivity.

## Before running models

Run the offline tests and audit from the study directory. Python 3.13 passed all 337 tests. Two older PotetoZK tests enforce three-second wall-clock limits and can fail under load. The [model commands](README.md#run-model-evaluations) resume the seven saved logs with zero pending calls. Fresh runs consume provider quota.
