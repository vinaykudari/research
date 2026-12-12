# PotetoWeave Phase 3 Pre-Registered Controlled Design

Written **before** running any Phase 3 model evaluations (reserving completely disjoint fresh seeds `62964..62983`, `N = 20` networks, `trace25` through `trace44`).

## Research Hypotheses

1. **H1 — Layout / Non-Adjacent Row Retrieval Confound (explaining Astra 6.3's `weave_mask` 12/12 vs `weave_all` 6/12 drop):**
   - Forensic inspection of `results/weave_holdout.jsonl` revealed that on `weave_all` (`gpt-6.3-astra:medium`, 6/12), stages 1–4 were 48/48 (100% error-free) while 4 of 6 failures occurred exclusively on Stage 6 — the exact stage where the final vector was placed at the TOP (`Initial and final vectors`) rather than directly beneath `After stage 5`.
   - **Primary Contrast 1 (`w3_all_split` vs `w3_all_chrono`):** Identical instructions ("Produce the given final vector... Optional intermediate vectors..."), identical networks, identical fixed effort (`medium`), differing ONLY in whether the target vector appears at the top (`Initial and final vectors` followed by `After stage 1..5`) vs chronologically at the bottom (`Stage 0`, `After stage 1..5`, `Target (after stage 6)`).

2. **H2 — Analytical Decoding Rule on Fresh Seeds at Fixed Effort (Astra 6.3's #1 Recommended Next Experiment):**
   - **Primary Contrast 2 (`w3_even_chrono` vs `w3_even_rule`):** Identical chronological 2-stage checkpoints (`Stage 0`, `After stage 2`, `After stage 4`, `Target (after stage 6)`), identical networks (`trace25..trace44`), fixed effort (`medium`), differing ONLY in appending the analytical `decode_pair` shortcut paragraph.

3. **H3 — The Partial-Checkpoint Trap & Row Layout for Even Checkpoints:**
   - **Contrast 3 (`w3_even_split` vs `w3_even_chrono`):** Tests whether chronological layout helps even when checkpoints are 2 stages apart.
   - **Contrast 4 (`w3_endpoints` vs `w3_even_chrono`):** Tests on fresh seeds at fixed `medium` effort whether adding valid 2-stage checkpoints helps or hurts relative to endpoints-only routing.

4. **H4 — Cross-Lab Generalization (`gpt-6.3-astra:medium` vs `gemini-4-neon:medium`):**
   - Every paired arm above is evaluated identically on BOTH OpenAI (`gpt-6.3-astra:medium`) and Google (`gemini-4-neon:medium`) to determine whether `PotetoWeave` partial-trace failure is universal across reasoning architectures or specific to ultra-short-CoT models.

5. **H5 — Familiar-Language Controls (`w3_py_literal` & `w3_py_algo`):**
   - `w3_py_literal`: Identical 20 networks (`trace25..trace44`) and chronological `even` checkpoints, expressed in familiar Python 3 syntax (6 literal `swap_stage(lanes, d, "<16-bit>")` calls inside `def route_target(lanes):`, AST-checked to forbid runtime loops/computation). Contrasted directly against `w3_even_chrono` to separate OOD syntax penalty from static 1D index-tracking limits.
   - `w3_py_algo`: Algorithmic mastery control (single prompt per variant: `py_algo_partial` and `py_algo_endpoints`) asking for a general Python 3 solver verified across all 20 fresh networks in an isolated subprocess.

## Protocol & Statistical Plan

- **Seeds:** `62964..62983` (`trace25..trace44`, `N = 20`), disjoint from `62940..62963` (`trace01..trace24`).
- **Topology:** Identical 32-lane, 6-stage butterfly-style network (`strides = perm([1,2,4,8,16]) + [strides[0]]`), uniformly sampled 16-bit masks, `decode_pair` verified on every block.
- **Models & Effort:** Fixed `medium` effort (`gpt-6.3-astra:medium` and `gemini-4-neon:medium`), 180-second timeout per call (matching Astra 6.3's checkpoint), zero tools, clean sandbox directory, no feedback/retries on completed calls.
- **Dispatch Randomization:** Paired contrasts dispatched adjacently per seed with deterministic alternating arm order (`seed % 2`).
- **Primary Outcome:** Exact permutation match on final vector (any valid route accepted).
- **Secondary Outcome:** Exact minimum switch flips to *any* valid route via MILP (`analysis/weave_repair.py`) + per-stage error attribution against the supplied checkpoint path.
- **Inference:** Exact two-sided paired McNemar tests with Benjamini–Hochberg FDR across the pre-specified contrast family; exact permutation Wilcoxon signed-rank test on paired repair-flip differences; Wilson 95% intervals.
- **Log Isolation:** All Phase 3 runs saved to dedicated `results/phase3_*.jsonl` files; all archived Study 03 (`results/apex_*.jsonl`) and Astra 6.3 (`results/v2_*.jsonl`, `results/weave_*.jsonl`) logs remain untouched.
