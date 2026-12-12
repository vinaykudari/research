# Study 03 — Real-World OOD Programming Languages & `ApexReal-Bench`

**Research Question:** Can we invent **actual, usable, real-world programming languages** (not esoteric puzzles) where frontier reasoning models genuinely fail to generalize — and isolate *why* they fail across labs?

## Unified Results Across 17 Real Languages & 932 Audited Zero-Tool Evals

Read the full synthesis in [RESEARCH_REPORT.md](RESEARCH_REPORT.md) and inspect the three audited summary files ([Phase 1](results/study3_summary.json) · [Phase 2 / Astra 6.3](results/v2_summary.json) · [Phase 3 Cross-Lab](results/phase3_summary.json)).

1. **Compositional Real-World OOD Languages Saturate (`240/240 = 100%`):**
   Across 9 compositional real-world formalisms (`PotetoSync`, `PotetoProof`, `PotetoEffect`, `PotetoFlux`, `PotetoNet`, `PotetoQ`, `PotetoChem`, `PotetoSystolic`, `PotetoZK`), both flagship (`gemini-4-neon`) and compact (`gemini-4-hydrogen`) models hit **100% zero-shot**.
2. **Regime 1 — Short-CoT Premature Commitment & the Partial-Hint Trap (Model-Specific):**
   - Pre-registered Phase 3 `PotetoWeave` study ([WEAVE_PHASE3_DESIGN.md](benchmarks/WEAVE_PHASE3_DESIGN.md), fresh seeds `62964–62983`, `N = 20` on `gpt-6.3-astra:medium`, `N = 10` shared on `gemini-4-neon:medium`, `180s` cap):
     - Both models pass **`2/2 (100%)`** writing general Python 3 solvers (`w3_py_algo`, verified on `20/20` unseen networks!).
     - On `gpt-6.3-astra:medium`: chronological all-stage rows restore **`20/20 (100%)`** vs `15/20 (75%)` when target is placed at top (`5–0`, $p = 0.0625$); adding the analytical `decode_pair` rule at fixed `medium` effort lifts `5/20 (25%) → 14/20 (70%)` (McNemar $p = 0.0352$, MILP repair flips $p = 0.0044$, BH $q = 0.0311$); **no hints (`11/20 = 55%`, `1,549` tok) beats valid 2-stage checkpoints (`3/20 = 15%`, `499` tok; $p = 0.0215$)**; static Python 3 literals (`w3_py_literal`) still fail **55% (`9/20`)**.
     - On **`gemini-4-neon:medium`**: **`60/60 (100.0%)` across all 6 arms** (`10/10` vs Astra 6.3's `2/10` on `w3_even_chrono`, McNemar $p = 0.0078$, BH $q = 0.0469$), with hints monotonically saving compute (`20.4k → 13.9k → 10.5k → 8.2k` tokens).
   - Same double dissociation on Astra 6.3's 6 new synthesis languages (`v2`, `24` paired tasks): hints lift `gemini-4-neon:medium` `16/24 → 23/24 (95.8%)` ($p = 0.0156$, 0 `WrongAnswer`s), while `gpt-6.3-astra:medium` stays at `17/24 → 17/24` (slashing tokens `4.32×`, regressing on `PotetoPipe`, `PotetoWeave`, and `PotetoCAM`; cross-lab guided $p = 0.0313$).
3. **Regime 2 — The Universal Non-Decomposable Synthesis Wall (Cross-Lab, Persists at `gemini-4-neon:high`):**
   - Complete 6-model, 3-lab `ApexReal-Bench` (`N = 24`, `600s` cap): `gpt-6.2-astra` **`23/24 (95.8%)`**, `gemini-4-neon` **`19/24 (79.2%)`**, `gpt-6.3-astra` **`16/24 (66.7%)`** (McNemar vs `6.2-astra` $p = 0.0156$), `gemini-4-carbon` **`16/24 (66.7%)`**, `claude-opus-5-5` **`15/24 (62.5%)`**, `claude-sonnet-5-5` **`12/24 (50.0%)`**.
   - Even at **`gemini-4-neon:high`** (`600s`/`300s` caps, `4/13` rescued: `qa03`, `cam03`, `tap03`, `pi04`), **9/13 universal wall tasks still defeat max-effort reasoning**: **`qa02_rev_sbox_4q_12g` (`0/8` across all models & efforts!)**, **`ma03`/`ma04`/`ma06`** (`0/3` at `600s`), **`arx02`/`arx03`/`arx04`** (`0/3` at `300s`), **`tap04`**, and **`wv04`**.
   - Matched Python 3 controls pass **`46/46 (100.0%)`** across all tested models.

## Figures
- [fig1_11lang_escalation_ladder.png](figures/fig1_11lang_escalation_ladder.png) — 11-language Pass@1 & token explosion ladder (`3.2k → 91.6k` tok)
- [fig2_apex_crosslab_breakdown.png](figures/fig2_apex_crosslab_breakdown.png) — Phase 1 3-lab `ApexReal-Bench` leaderboard & pillar heatmap
- [fig3_compute_pareto_and_errors.png](figures/fig3_compute_pareto_and_errors.png) — Phase 1 compute-efficiency frontier & failure profile
- [fig4_weave.png](figures/fig4_weave.png) — Phase 2 (Astra 6.3) per-network `PotetoWeave` outcomes & MILP minimum switch repairs
- [fig5_weave_mechanistic_crosslab.png](figures/fig5_weave_mechanistic_crosslab.png) — Phase 3 `PotetoWeave` pre-registered controlled arms, dual Python controls & 13×–53× cross-lab compute chasm
- [fig6_two_regime_crosslab_wall.png](figures/fig6_two_regime_crosslab_wall.png) — Complete 6-model 3-lab `ApexReal-Bench` leaderboard & cross-lab double dissociation across Astra 6.3's 6 new synthesis languages

## Reproduce All Audits, Tests, and Figures Offline

From `studies/03-real-ood-languages/` (Python 3.13 recommended):

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# Run all 343 unit tests (including Phase 1 engines, Phase 2 replay audit, and Phase 3 SHA-256 replay audit)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests

# Recompute all three summary JSONs and all six figures offline
.venv/bin/python analysis/stats.py
.venv/bin/python analysis/plots.py
.venv/bin/python analysis/v2_stats.py
.venv/bin/python analysis/v2_plot.py
.venv/bin/python analysis/phase3_stats.py
.venv/bin/python analysis/phase3_plots.py
```

## Archived Handoff & Design Docs
- [HANDOFF_ASTRA_6_3.md](HANDOFF_ASTRA_6_3.md) — Phase 1 → Phase 2 handoff (original 11 languages & 429 evals)
- [HANDOFF_WEAVE.md](HANDOFF_WEAVE.md) & [benchmarks/WEAVE_HOLDOUT.md](benchmarks/WEAVE_HOLDOUT.md) — Phase 2 (Astra 6.3) 6-language continuation & routing holdout
- [benchmarks/WEAVE_PHASE3_DESIGN.md](benchmarks/WEAVE_PHASE3_DESIGN.md) — Phase 3 pre-registered cross-lab controlled protocol (seeds `62964–62983`)
