# Study 03 — Real-World OOD Programming Languages & `ApexReal-Bench`

**Research Question:** Can we invent **actual, usable, real-world programming languages** (not esoteric puzzles) grounded in Transformer attention and 1D autoregressive decoding blindspots where even frontier reasoning models genuinely fail to generalize?

## Continuation with Astra 6.3

[Handover and next experiment](HANDOFF_WEAVE.md) · [Research report](RESEARCH_REPORT.md) · [Audited results](results/v2_summary.json) · [Routing figure](figures/fig4_weave.png)

Six new executable languages bring Study 03 to 17. The [24-task extension](benchmarks/apex_v2.py) pairs direct and guided synthesis. Astra 6.3 low solved 13/24 direct and 16/24 guided. Gemini 4 Neon low ran a six-task subset. In a [fresh routing test](benchmarks/WEAVE_HOLDOUT.md), Astra 6.3 medium solved 1/12 with every second stage supplied and 6/12 with all stages supplied. All 24 calls returned executable programs. The paired accuracy difference remains uncertain.

The [original handoff](HANDOFF_ASTRA_6_3.md) and its results are preserved separately. The continuation has 144 attempts, including four timeouts. The offline audit replays 140 answers and checks their prompt hashes.

### Reproduce the continuation offline

From this study directory, use Python 3.13 for the full suite. The original performance tests have wall-clock thresholds and are sensitive to concurrent load.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests
.venv/bin/python analysis/v2_stats.py
.venv/bin/python analysis/v2_plot.py
```

The audit checks the published sample, including coverage, paired keys and exact outcomes. It computes the shortest byte programs, controller bounds and optimal repairs. A solver may return a different witness when multiple repairs tie.

### Run model evaluations

These commands require configured Codex and Antigravity CLIs and consume model quota. They resume the shipped logs and skip completed keys, including timeouts. For independent runs, use a fresh output directory and preserve the original files. The original Astra pilot ran in batches by language with two to four workers. This consolidated command schedules the same tasks.

```bash
run_study_three() {
  .venv/bin/python harness/study3_runner.py --models "$1" --tracks "$2" \
    --output "results/$3.jsonl" --timeout 180 --concurrency "$4" --tasks "${5:-}"
}
run_study_three gpt-6.3-astra:low v2 v2_pilot 4
run_study_three gemini-4-neon:low v2 v2_neon 3 arx03,wv03,tap03,cam03,rl03,pi03
run_study_three gpt-6.3-astra:low weave_trace weave_trace 4
run_study_three gpt-6.3-astra:low weave_endpoint weave_endpoints 3
run_study_three gpt-6.3-astra:low weave_partial weave_partial 3
run_study_three gpt-6.3-astra:low weave_rule weave_rule 3
run_study_three gpt-6.3-astra:medium weave_holdout weave_holdout 4
```

The next experiment is to randomize row placement and test the decoding rule at a fixed effort on unseen seeds. Keep the final permutation checker identical in all arms.

## Original checkpoint (429 evaluations, 317 tests)

1. **Compositional Real-World OOD Languages Saturate at 100% (`228/228` in Rounds 1–2):**
   Across **8 brand-new, formally verified real-world languages** — `PotetoSync` (PSO weak-memory BFS), `PotetoProof` (zero-SMT dependent type kernel), `PotetoEffect` (multi-shot algebraic effects), `PotetoFlux` (multi-clock Lustre dataflow), `PotetoNet` (Lafont Interaction Nets), `PotetoQ` (4-qubit quantum uncomputation), `PotetoChem` (Tarjan-SCC Population Protocols & CRNs), and `PotetoSystolic` (parameterized 2D spatial mesh HDL) — plus `PotetoZK` (R1CS soundness over $\mathbb{F}_p$), both flagship `gemini-4-neon` and compact `gemini-4-hydrogen` achieved **100% Pass@1 zero-shot**.
2. **The Non-Decomposable Substrate Wall (`ApexReal-Bench`, 24 Tasks Across 4 Real Pillars):**
   Eliminating private scratch namespaces and forcing global non-Abelian / non-linear coupling under strict resource minimality (`PotetoQ-Apex` 0-ancilla 4q/5q reversible S-boxes & Clifford+T unitaries, `PotetoMPC-Apex` opaque scrambled 4/5/6-bit minimal-`AND` FHE S-boxes, `PotetoQTrace-Apex` 6q/7q nested-Hadamard interference, and `PotetoTile-Apex` Winfree 2D DNA tile self-assembly) breaks every frontier lab:
   - **`gpt-6.2-astra:medium` (OpenAI):** `23/24 (95.8%)`, med `1,468` output tokens — breaks on `qa02_rev_sbox_4q_12g` (`0/6` across all models!) and takes `552.7s` on `qa03`.
   - **`gemini-4-neon:medium` (Google):** `19/24 (79.2%)` overall, **`7/12 (58.3%)`** on non-decomposable Q+MPC synthesis (`med 27,380` output tokens, **`20.98×`** more than Astra, Wilcoxon $p = 3.81 \times 10^{-6}$).
   - **`claude-opus-5-5:medium` (Anthropic):** `15/24 (62.5%)` overall, **`5/12 (41.7%)`** on Q+MPC synthesis (McNemar vs Astra $p = 0.007812$, `10.64×` tokens, $p = 6.10 \times 10^{-5}$).
   - **`claude-sonnet-5-5:medium` (Anthropic):** `12/24 (50.0%)` overall, **`4/12 (33.3%)`** on Q+MPC synthesis (McNemar vs Astra $p = 0.000977$, `16.87×` tokens).
3. **Matched Classical Python 3 Controls (`30/30 = 100.0%`):**
   `gpt-6.2-astra` (`12/12`), `gemini-4-neon` (`12/12`), and `claude-opus-5-5` (`6/6`) score **100%** on matched Python 3 implementations of the exact same algorithms and quantum circuit semantics (`3.05×–153.4×` OOD compute tax), isolating failures cleanly to the non-decomposable real-world substrates.

## Figures
- [fig1_11lang_escalation_ladder.png](figures/fig1_11lang_escalation_ladder.png) — 11-language Pass@1 & token explosion ladder (`3.2k` -> `91.6k` tokens)
- [fig2_apex_crosslab_breakdown.png](figures/fig2_apex_crosslab_breakdown.png) — 3-lab `ApexReal-Bench` leaderboard & per-pillar heatmap
- [fig3_compute_pareto_and_errors.png](figures/fig3_compute_pareto_and_errors.png) — Compute-efficiency frontier & task-level failure profile

## Original analysis from the repository root
```bash
# Run all study tests, including the continuation
python3 -m unittest discover -s studies/03-real-ood-languages/tests -v

# Recompute statistics and figures from saved JSONL results
python3 studies/03-real-ood-languages/analysis/stats.py
python3 studies/03-real-ood-languages/analysis/plots.py
```
