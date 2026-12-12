# Study 03 — Real-World OOD Programming Languages & `ApexReal-Bench`

**Research Question:** Can we invent **actual, usable, real-world programming languages** (not esoteric puzzles) grounded in Transformer attention and 1D autoregressive decoding blindspots where even frontier reasoning models genuinely fail to generalize?

> **Active Research Checkpoint:** Read [HANDOFF_ASTRA_6_3.md](HANDOFF_ASTRA_6_3.md) for the complete empirical narrative, statistical tables, architectural hypotheses, and step-by-step continuation roadmap for Astra 6.3.

## Headline Findings (429 Zero-Tool Evaluations, `0` Tool Violations, `317/317` Unit Tests Passing)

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

## Quickstart
```bash
# Run all 317 unit tests across all 11 real languages + ApexReal-Bench + Python controls
python3 -m unittest discover -s studies/03-real-ood-languages/tests -v

# Recompute statistics and figures from saved JSONL results
python3 studies/03-real-ood-languages/analysis/stats.py
python3 studies/03-real-ood-languages/analysis/plots.py
```
