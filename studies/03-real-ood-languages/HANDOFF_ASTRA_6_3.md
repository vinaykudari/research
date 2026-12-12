# Study 03 Research Handoff & Continuation Guide (For Astra 6.3 & Collaborators)

> **Continuation available.** Start with the [new handover](HANDOFF_WEAVE.md) and [research report](RESEARCH_REPORT.md) for six new languages, the Astra 6.3 experiments and a fresh routing test. The original handoff follows.

> **Status:** Active Breakthrough Checkpoint (All 11 real-world OOD language engines + `ApexReal-Bench` + Matched Python 3 Controls implemented and **317/317 unit tests passing**; **429 unique zero-tool evaluations** completed with `0` tool violations; 3 publication figures generated and verified; ready for Astra 6.3 to complete the remaining cross-lab/effort sweep, harden `ApexReal-Bench v2` to break Astra 6.2/6.3 below 50%, and finalize `RESEARCH_REPORT.md`.)

---

## 1. Research Mission & How Study 03 Extends Studies 01–02

Across this repository we are rigorously testing **out-of-distribution (OOD) programming language generalization** in frontier reasoning LLMs:

1. **Study 01 (`studies/01-llm-language-generalization/`):** Tested novel syntax (`PotetoLang`) and inverted Python semantics (`PotetoThon`) across 10 models (1,874 evals). **Finding:** Frontier models generalize cleanly to novel syntax (`~95–100%`), while negative-transfer semantic inversion hurts weaker models and imposes a massive reasoning-token tax.
2. **Study 02 (`studies/02-frontier-stress-benchmark/`):** Screened 10 increasingly exotic paradigms (`PotetoStack`, `PotetoArray`, `PotetoLogic`, `PotetoReversible`, `PotetoSubleq`, `PotetoFractran`, `PotetoGrid2D`, `PotetoMarkov`, `PotetoCA-Sync`, `PotetoThon-Deep-XXL`) across 681 evals. **Finding (*Local Modular Transpilability Law*):** Every paradigm admitting local modular macros/wrappers saturated at `100%`; only non-local spatial/global-rewrite substrates (`PotetoCA-Sync`, `PotetoMarkov-Boss`) cracked apex models (`gpt-6.2-astra` still hit `32/32` on core `FrontierLang-Bench` and `5/6` on Boss).
3. **Study 03 (`studies/03-real-ood-languages/` — THIS STUDY):** The user posed the ultimate challenge:
   > *"Can we invent **actual, usable, real-world programming languages** (NOT esolangs like Brainfuck/Malbolge), engineered directly around how Transformers and attention work, where frontier models genuinely **fail** to generalize — producing a publishable breakthrough benchmark for the community?"*

---

## 2. Everything We Tried in Study 03 — The 11-Language Escalation Ladder

Rather than guessing what breaks frontier LLMs, we systematically built, unit-tested, and screened **11 brand-new, formally verified, real-world programming languages** across 4 iterative rounds against `gemini-4-neon:medium` (and `gemini-4-hydrogen:medium` / `gemini-4-neon:low`), before launching a 3-lab cross-lab sweep on the final hardened **`ApexReal-Bench`** suite.

![Study 03 11-Language Escalation Ladder](figures/fig1_11lang_escalation_ladder.png)

### Complete Inventory of All 11 Real-World Languages Built & Screened

| Round | Language | Real-World PL Lineage | Verifier (Zero Finite-Test Cheating) | `Neon:med` Pass@1 | `Neon:med` Med / Max Tok | `Hydro:med` Pass@1 | Key Outcome |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **R1** | **`PotetoSync`** (`lang1_sync.py`) | PSO weak-memory concurrency (SPARC/C11/TLA+) | Exact explicit-state BFS over 100% of schedules + counterexample replay (`6` synth + `6` verify) | **12/12 (100%)** | `5.0k / 8.1k` | **12/12 (100%)** | Saturated (textbook protocols memorized) |
| **R1** | **`PotetoProof`** (`lang2_proof.py`) | Zero-SMT constructive dependent types (`Agda`/`Idris`/`Lean`) | Trusted $\beta\iota$-kernel, `Vec(n)`, `subst`, `j_elim`, termination + exhaustiveness (`6` theorems) | **6/6 (100%)** | `6.5k / 11.7k` | **6/6 (100%)** | Saturated (maps Agda/Lean priors) |
| **R1** | **`PotetoEffect`** (`lang3_effect.py`) | Multi-shot deep & shallow algebraic effects (`Koka`/`OCaml 5`) | Trampolined CEK delimited-continuation machine + AST handler check (`6` synth + `6` trace) | **12/12 (100%)** | `6.0k / 9.2k` | **12/12 (100%)** | Saturated (compositional handlers) |
| **R1** | **`PotetoFlux`** (`lang4_flux.py`) | Synchronous multi-clock dataflow (`Lustre`/`SCADE`) | Static dependent clock unification, causality cycles, 2-bit init, anti-bypass live-clock depth (`6` synth + `6` trace) | **12/12 (100%)** | `4.2k / 8.0k` | **12/12 (100%)** | Saturated (short 10-tick CoT trace) |
| **R2** | **`PotetoNet`** (`lang5_net.py`) | Lafont Interaction Nets (`HVM`/`Bend` GPU core) | Static strict 2-endpoint linearity, strong-confluence FIFO/LIFO check, zero-garbage NF (`6` synth + `6` trace) | **12/12 (100%)** | `5.6k / 9.1k` | **12/12 (100%)** | Saturated (private agent namespaces) |
| **R2** | **`PotetoQ`** (`lang6_quantum.py`) | Entanglement-safe quantum PL (`Silq`/`Q#`/Clifford+T) | Exact $2^n \times 2^n$ complex unitary fidelity + $\|\psi_{\text{anc}\neq 0}\|^2 = 0$ cleanliness (`6` synth + `6` trace) | **12/12 (100%)** | `7.3k / 13.7k` | **12/12 (100%)** | Compute rising (`13.7k` on 4q trace) |
| **R2** | **`PotetoChem`** (`lang7_chem.py`) | Angluin Population Protocols & Rate-Independent CRNs | Exact multiset-BFS + iterative Tarjan-SCC stable consensus over 100% of schedules (`6` synth + `6` verify) | **12/12 (100%)** | `5.3k / 15.4k` | **12/12 (100%)** | Compute cliff starting (`Hydro` burned **`34.7k`** on `pc02`!) |
| **R2** | **`PotetoSystolic`** (`lang8_systolic.py`) | 2D Spatial Mesh / Systolic HDL (`Cerebras CSL`/`AMD AIE`) | Parameterized multi-grid $(R, C)$ homogeneous tile sim, zero global memory/coords (`6` synth + `6` trace) | **12/12 (100%)** | `7.5k / 12.8k` | **12/12 (100%)** | Saturated (unbounded integer `if/else` per tile) |
| **R2/3** | **`PotetoZK`** (`lang9_zk.py`) | Soundness-verified R1CS Zero-Knowledge circuits (`Circom`/`Noir`) | Exact finite-field completeness + zero-forgery soundness solver (Tonelli-Shanks + RREF + GAC; `6` synth + `6` audit) | **12/12 (100%)** | `3.3k / 10.6k` | *untested* | Saturated (`zk05` `10.6k`; clean gadget decomposition) |
| **R3** | **`PotetoChem-Hard`** (`lang7_chem_hard.py`) | Compound 3-color plurality (`a>b & a>c`), `2a==3b`, 3-way sort CRN | Same exact Tarjan-SCC BFS + multi-output CRN (`6` synth) | **6/6 (100%)** | `9.2k / 16.4k` | *untested* | Strong compute pressure (`16.4k` on 3-color plurality) |
| **R3** | **`PotetoTile`** (`lang11_tile.py`) | Winfree 2D DNA Tile Self-Assembly (`aTAM`, $\tau=2$) | Cooperative binding $\ge 2$ verified across **7 attachment schedules** (`6` synth) | **6/6 (100%)** | `16.9k / 23.3k` | *untested* | **High baseline difficulty** (`13.5k–23.3k` across all 6!) |
| **R3** | **`PotetoMPC`** (`lang10_mpc.py`) | Free-XOR MPC / FHE minimal-`AND` Boolean circuits (Boyar-Peralta) | Exact $2^n$ bit-parallel verifier + strict `max_and` & `max_depth` (`6` synth) | **6/6 (100%)** | `17.8k / 76.6k` | **6/6** (`78.6k` max!) | **CLIFF FOUND!** `mpc04` (`GF(16)` inv, `5 AND d3`) burned **`76.6k`** (`Neon`) & **`78.6k`** (`Hydro`) and **broke `Neon:low` (`540s` timeout!)** |
| **R3** | **`PotetoQ-Hard`** (`lang6_quantum_hard.py`) | 0-ancilla 4q reversible S-boxes (`{x,cx,ccx}`), 8q mult, 5–6q traces | Exact $2^n \times 2^n$ unitary + 100% single-gate-sensitive `64*P(b)` (`6` synth + `6` trace) | **12/12 (100%)** | `16.1k / 91.5k` | *untested* | **EXACT BREAKING EDGE FOUND!** `pqh01` (9g) = **`69.7k`**, `pqh02` (12g ref, max 14) = **`91.5k` (551.5s)** & Neon only found a 14-gate circuit! |

### Headline Discovery #1: The Semantic-Isomorphism Generalization Barrier
> **228 out of 228 (100.0%)** across `gemini-4-neon:medium`, `gemini-4-neon:low`, and `gemini-4-hydrogen:medium` on Rounds 1–2 (8 completely novel real-world languages!). Even with zero training exposure to our syntax and strict formal verifiers (exact BFS model checking, zero-SMT dependent proof kernels, multi-shot continuations, multi-clock unification, Interaction Nets, Tarjan-SCC Population Protocols, R1CS soundness solvers), modern reasoning LLMs generalize cleanly **whenever the language allows compositional local decomposition or maps onto established PL theory.**

---

## 3. The Breakthrough: `ApexReal-Bench` (24 Tasks, 4 Non-Decomposable Pillars)

Using the exact cliff discovered in Round 3 (`pqh01/02` at `70k–92k` tokens, `mpc04` at `76.6k` tokens, `PotetoTile` at `17k–23k` tokens, 6q interference tracing at `22.6k` tokens), we built **`ApexReal-Bench`** (`benchmarks/apex_quantum.py` + `benchmarks/apex_mpc_tile.py`) across 4 non-decomposable real-world pillars:

1. **Pillar 1 — `apex_q_synth` (`PotetoQ-Apex`, 6 tasks `qa01`..`qa06`):** Zero-ancilla 4-qubit (`9g`/`12g`/`15g`) and 5-qubit (`12g`/`16g`, all degree-4 outputs!) nonlinear cryptographic S-box synthesis in `{x, cx, ccx}` (navigating non-Abelian $A_{16}$ and $A_{32}$ with zero scratch qubits!) + a maximally entangled 3-qubit non-diagonal Clifford+T unitary (`qa06`, exact $8\times 8$ symbolic matrix, $T_{\min} \ge 4$).
2. **Pillar 2 — `apex_mpc_synth` (`PotetoMPC-Apex`, 6 tasks `ma01`..`ma06`):** Optimal-`AND` FHE/MPC synthesis on **opaque, freshly linearly-scrambled, never-published** 4-bit rank-4 (`5 AND, d3`), 5-bit degree-3 (`5 AND`), 5-bit ALL-degree-4 (`6 AND, d3`, provably impossible in $\le 5$ ANDs), 6-bit depth-1 (`6 AND, d1`), and 6-bit degree-4/5 (`6 AND`) bijective S-boxes. Prompts leak zero hint of the hidden $GL(n, \mathbb{F}_2)$ decomposition.
3. **Pillar 3 — `apex_q_trace` (`PotetoQ-Apex`, 6 tasks `qta01`..`qta06`):** 6-qubit (`64`-state) and 7-qubit (`128`-state) 34–39 gate circuits with **TWO nested full Hadamard interference layers** (impossible to collapse to a single diagonal phase polynomial!), 100% single-gate removal sensitivity, exact integer `256 * P(b)` targets.
4. **Pillar 4 — `apex_tile_synth` (`PotetoTile-Apex`, 6 tasks `ta01`..`ta06`):** 2D cooperative DNA tile self-assembly (`aTAM`, $\tau=2$, verified across 7 attachment schedules): halting binary counter, boustrophedon bit sort, inverted-pyramid palindrome, strict-width bit reversal, non-collapsing 4-function Rule 30 CA, and non-regular `count(1s) == 2 * count(0s)` triple-cancellation crystal.

### Exact Cross-Lab Results (from `results/study3_summary.json`, `timeout = 600s`, `0` tool violations)

![ApexReal-Bench Cross-Lab Breakdown](figures/fig2_apex_crosslab_breakdown.png)

| Model (`medium` effort) | Lab | Status | `PotetoQ` Synth (6) | `PotetoMPC` Synth (6) | `PotetoQ` Trace (6) | `PotetoTile` Synth (6) | **Non-Decomp Synth (12)** | **Overall (24)** [95% Wilson CI] | Med Out Tok (Passed) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gpt-6.2-astra`** | OpenAI | **24/24** | **5/6 (83.3%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **11/12 (91.7%)** | **23/24 (95.8%)** `[79.8, 99.3]` | **1,468** |
| **`gemini-4-neon`** | Google | **24/24** | **4/6 (66.7%)** | **3/6 (50.0%)** | **6/6 (100.0%)** | **6/6 (100.0%)** | **7/12 (58.3%)** | **19/24 (79.2%)** `[59.5, 90.8]` | **27,380** |
| **`claude-opus-5-5`** | Anthropic | **24/24** | **2/6 (33.3%)** | **3/6 (50.0%)** | **5/6 (83.3%)** | **5/6 (83.3%)** | **5/12 (41.7%)** | **15/24 (62.5%)** `[42.7, 78.8]` | **13,808** |
| **`claude-sonnet-5-5`** | Anthropic | **24/24** | **1/6 (16.7%)** | **3/6 (50.0%)** | **5/6 (83.3%)** | **3/6 (50.0%)** | **4/12 (33.3%)** | **12/24 (50.0%)** `[31.4, 68.6]` | **19,914** |
| *`gpt-6.2-sol`* | OpenAI | *7/24 (quota)* | *4/6 (66.7%)* | *1/1 (100%)* | *—* | *—* | *5/7 (71.4%)* | *5/7 (71.4%)* | *10,675* |
| *`gemini-4-carbon`* | Google | *14/24 (quota)* | *2/6 (33.3%)* | *3/6 (50.0%)* | *1/2 (50.0%)* | *—* | *5/12 (41.7%)* | *6/14 (42.9%)* | *48,400* |

![Compute-Efficiency Frontier & Hardest Tasks](figures/fig3_compute_pareto_and_errors.png)

### Key Verified Statistical Findings (`results/study3_summary.json`)
1. **All Three Frontier Flagships Broke:**
   - **`qa02_rev_sbox_4q_12g` (`max_gates = 13`)**: **`0 / 6` across EVERY model tested** (`Astra`, `Sol`, `Neon`, `Carbon`, `Opus 5.5`, `Sonnet 5.5`).
   - **`ma03`, `ma04`, `ma06`** (opaque scrambled 5-bit & 6-bit degree-3/4/5 FHE S-boxes): **`0 / 4`** across `Neon`, `Carbon`, `Opus 5.5`, and `Sonnet 5.5` — ONLY `gpt-6.2-astra` passed (requiring `310.6s` on `ma04` and `357.8s` on `ma06`).
   - **`qa03_rev_sbox_4q_15g`**: broke `Neon`, `Carbon`, `Opus 5.5`, `Sonnet 5.5`; `Astra` barely scraped in at `552.7s` (`19,524` tok).
2. **Statistically Significant Cross-Lab Separation (Complete $N = 24$ Models):**
   - `gpt-6.2-astra` vs `claude-opus-5-5`: **McNemar exact $p = 0.007812$** (`8` Astra-only wins vs `0` Opus-only); **10.64× fewer output tokens** on co-passed tasks (Wilcoxon $p = 6.10 \times 10^{-5}$).
   - `gpt-6.2-astra` vs `claude-sonnet-5-5`: **McNemar exact $p = 0.000977$** (`11` vs `0`); **16.87× fewer output tokens** (Wilcoxon $p = 4.88 \times 10^{-4}$).
   - `gpt-6.2-astra` vs `gemini-4-neon`: McNemar $p = 0.125$ (`4` vs `0`); **20.98× fewer output tokens** (`1,305` vs `27,380` on 19 co-passed tasks, Wilcoxon $p = 3.81 \times 10^{-6}$).
   - `gemini-4-neon` vs `claude-sonnet-5-5`: **McNemar exact $p = 0.015625$** (`7` vs `0`).
3. **Matched Classical Python 3 Controls (`results/apex_python_control.jsonl`):**
   - **`30 / 30 (100.0%)`** across all three labs (`gpt-6.2-astra` `12/12`, `gemini-4-neon` `12/12`, `claude-opus-5-5` `6/6` before Anthropic's weekly quota hit!).
   - Proves models understand **100%** of the algorithms (`py_ta01..06`) and **100%** of `PotetoQ`'s syntax, gate matrices, `within/apply` macros, and big-endian conventions (`py_qta01..06`) — with a massive statistically significant OOD compute tax (`Neon`: `3,230` -> `23,903` tok, **`7.40×`**, Wilcoxon $p = 4.88 \times 10^{-4}$; `Astra`: `319` -> `974` tok, **`3.05×`**, $p = 4.88 \times 10^{-4}$; `Opus 5.5` on `py_tile`: `90` -> `13,808` tok, **`153.4×`**).
4. **Error Taxonomy Across All 37 `ApexReal-Bench` Failures (`117` evals):**
   - `TimeoutError` (`600s` reasoning-search exhaustion): **31**
   - `WrongAnswer` (7-qubit nested-Hadamard interference miscalculation on `qta05` / `qta06` by `Opus 5.5` and `Sonnet 5.5`): **2**
   - `PotetoMPCParseError` (on `ma04`/`ma06` by `Sonnet 5.5`): **2**
   - `NonDeterministicTileError` (cooperative 2D attachment race caught across 7 schedules on `ta03`/`ta06` by `Sonnet 5.5`): **2**

---

## 4. Candid Architectural Thoughts & Hypotheses (Why This Works — and What's Missing!)

This is my honest synthesis of what we actually learned from **23 languages across Studies 01–03** — use this directly as the theoretical compass for Phase 2:

### A. Why Almost Every "Normal" Real PL Paradigm Failed to Break Frontier Models
I honestly expected `PotetoProof` (zero-SMT dependent types with `subst`/`j_elim`), `PotetoSync` (exact PSO BFS concurrency), `PotetoChem` (zero-test-free Population Protocols), and `PotetoNet` (Lafont Interaction Nets) to drop `Neon` to 50–70%. **I was wrong — even compact `gemini-4-hydrogen:medium` got 100% on all 8!**

Why? Because a modern reasoning Transformer with 5k–15k CoT tokens is a remarkably strong **compositional compiler**:
- As long as a language lets you **factor a problem into named, non-interfering local sub-goals** (helper lemmas, private Interaction Net agents, auxiliary chemical species, per-tile integer registers, R1CS gadget wires), the model solves one sub-goal per paragraph of CoT and stitches them cleanly in 1D.
- **Implication for `@poteto`'s X/Twitter thesis:** `@poteto` is **empirically right** for almost all conventional, compositional, human-ergonomic DSLs — frontier models really *do* generalize near-100% zero-shot to novel compositional languages.

### B. The True Breaking Principle: **The Non-Decomposable Substrate Law**
Generalization collapses **only** when a real-world language enforces **ALL THREE** properties simultaneously:
1. **No Private Scratch Namespace:** Computation happens *in-place* on a tiny shared substrate (`0` ancillas in `PotetoQ-Apex`, exact minimal `AND` wires in `PotetoMPC-Apex`, finite 2D tile glues in `PotetoTile-Apex`).
2. **Global Non-Abelian / Non-Linear Coupling:** Every primitive step (`ccx a,b,c`, `u & v`, cooperative 2D glue binding) mutates all $2^n$ truth-table rows or global crystal geometry simultaneously.
3. **No Monotonic Local Progress Signal:** You cannot greedily fix one output bit or truth-table row without destroying already-fixed rows. Forward autoregressive CoT must perform deep non-backtracking search in an exponentially branching space ($|A_{16}| \approx 10^{13}$, $|A_{32}| \approx 10^{35}$), causing **exponential token blowup** (`70k–92k+` tokens -> search exhaustion / timeout).

### C. Two Subtle Scientific Questions Astra 6.3 Should Investigate Immediately
1. **Why is `gpt-6.2-astra` `10.6×–21.0×` more token-efficient AND still `95.8%` (`23/24`) on `ApexReal-Bench`?**
   - Even with `used_tools=False` and single-turn `input_tokens ≈ 19.5k` verified on every row, `gpt-6.2-astra` cracked `qta04` (7-qubit 34-gate nested-Hadamard circuit) in **`730` reasoning tokens (`22s`)**, whereas `Opus 5.5` used `~10k` and `Neon` used `~27k`!
   - **Hypothesis to test:** Either `Astra` performs genuinely compressed algebraic/Clifford+T simplification in fewer tokens (consistent with Study 02's `14.9×–20.6×` efficiency gap!), OR `codex` reports compressed reasoning summaries while doing hidden latent/compute work. **Check wall-clock time too:** on `qa03`, `Astra` took **`552.7s`** (nearly 10 minutes!) for `19,524` tokens (`~35 tok/s`), and on `qa02` it timed out at `600s` — so wall-clock search time IS real and hitting the exact same exponential wall, just shifted ~1.5 difficulty notches higher than `Neon` and ~2.5 notches higher than `Opus 5.5`!
2. **Reviewer Critique — `TimeoutError` Dominance (`31/37` failures):**
   - At `medium` effort with a `600s` wall-clock cap, `Neon`, `Carbon`, `Opus 5.5`, and `Astra` mostly fail by *running out of search time* (`TimeoutError`) rather than emitting a wrong circuit.
   - **CRITICAL EXPERIMENT FOR ASTRA 6.3:** Run **`low` effort** (where models emit answers quickly in `< 60s`) AND **`high` effort** (or `timeout = 900s` on a subset) on `ApexReal-Bench`! At `low` effort, models will emit concrete `WrongAnswer` / `PotetoQBudgetError` / `PotetoMPCBudgetError` circuits, proving these failures are genuine **representational/search failures**, not harness timeout quirks!

---

## 5. Concrete Next Steps & Research Roadmap for Astra 6.3

### Priority 1 — Complete the Existing `ApexReal-Bench` Cross-Lab & Effort Matrix (Ready to Run Now!)
Note on quotas as of `2026-12-11 17:20 PST`:
- **Google (`gemini-4-neon`, `gemini-4-carbon`, `gemini-4-hydrogen`)**: **OPEN NOW** (reset at ~14:32 PST).
- **OpenAI (`gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-sol`, `gpt-6-luna`)**: **OPEN NOW** (reset at 17:02 PST).
- **Anthropic (`claude-opus-5-5`, `claude-sonnet-5-5`)**: Hit 7-day weekly cap at 17:17 PST (resets in `~142h`; we ALREADY have **24/24 `Opus 5.5`**, **24/24 `Sonnet 5.5`**, and **6/6 `Opus 5.5` Python controls** safely saved!).

Run these exact checkpoint-resumable commands (they automatically skip completed rows!):
```bash
PY=/path/to/poteto-venv/bin/python  # Python 3.13 venv with numpy, scipy, matplotlib

# 1. Finish partial Carbon (10 left) + Hydrogen (24) + partial Sol (17 left) + Terra (24) + GPT-6-Sol (24) + Luna (24)
$PY studies/03-real-ood-languages/harness/study3_runner.py \
  --models gemini-4-carbon:medium,gemini-4-hydrogen:medium,gpt-6.2-sol:medium,gpt-6.1-terra:medium,gpt-6-sol:medium,gpt-6-luna:medium \
  --tracks apex \
  --output studies/03-real-ood-languages/results/apex_crosslab.jsonl \
  --concurrency 4 --timeout 600

# 2. Effort Ablation (low vs medium vs high — crucial for eliciting non-timeout errors & compute scaling curves!)
$PY studies/03-real-ood-languages/harness/study3_runner.py \
  --models gemini-4-neon:low,gpt-6.2-astra:low \
  --tracks apex \
  --output studies/03-real-ood-languages/results/apex_effort_ablation.jsonl \
  --concurrency 4 --timeout 480

# 3. Cross-Lab Round 1/2 Compositional Baseline Check on OpenAI (proves Astra also hits ~100% on R1/R2!)
$PY studies/03-real-ood-languages/harness/study3_runner.py \
  --models gpt-6.2-astra:medium \
  --tracks sync_synth,proof,effect_synth,flux_synth,net_synth,chem_synth,sys_synth,zk_synth \
  --tasks ps02_dekker_pso,pr03_vec_rev_and_sum,ef06_lazy_same_fringe_shallow,fl03_nested_2level_sensor_filter,in06_peano_insertion_sort,pc06_pop_abs_diff_ge_2,sy05_2d_systolic_lcs_cardinal,zk05_exact_3sort_f17 \
  --output studies/03-real-ood-languages/results/r12_crosslab_control.jsonl \
  --concurrency 4 --timeout 360
```

### Priority 2 — Push `ApexReal-Bench v2` to Break **Even `gpt-6.2-astra` & `Astra 6.3` Below 50% Pass@1!**
Right now `gpt-6.2-astra:medium` is `23/24 (95.8%)` (only failing `qa02`), though it was pushed to the brink on `qa03` (`552.7s`), `qa01` (`354.8s`), `ma06` (`357.8s`), and `ma04` (`310.6s`). You are **one clean step away** from dropping even `Astra 6.2` / `Astra 6.3` into `15%–45%` Pass@1 on 100% real-world languages! High-leverage ideas:

1. **`PotetoQ-Apex v2` (Zero-Ancilla Reversible & Clifford+T Synthesis):**
   - Notice why `qa02` broke ALL 6 models (`0/6`) while `qa04`/`qa05` passed `Astra`: `qa02` had tight `max_gates = 13` (only +1 slack over a provably deep 12-gate 4-bit S-box with high algebraic entanglement!).
   - Build **4-qubit 16–20 gate** and **5-qubit 18–22 gate** irreducible zero-ancilla S-boxes with **zero or +1 slack** (`max_gates = ref` or `ref + 1`), AND **4-qubit non-diagonal Clifford+T unitaries** (`16×16` exact symbolic unitary in $\mathbb{Z}[i, 1/\sqrt{2}]/8$, $T_{\min} \ge 7$)!
2. **`PotetoMPC-Apex v2` (FHE/MPC Minimal-`AND` & Minimal-Depth Synthesis):**
   - `ma04` (5-bit deg-4, `6 AND, d3`) took Astra `310.6s` and `ma06` (6-bit deg-4/5, `6 AND`) took Astra `357.8s`!
   - Escalate to **6-bit degree-4/5 (`7 AND, depth 3`)**, **7-bit scrambled degree-3 (`7 AND`)**, and **8-bit scrambled depth-1 / depth-2 FHE S-boxes (`8 AND, depth 2`)** — 100% guaranteed solvable by construction, zero textbook shortcuts!
3. **New Real-World Non-Decomposable Language #12 — `PotetoSuperopt` (Branchless Register-Machine / ARX Superoptimization — Massalin / STOKE / LLVM Souper):**
   - Minimal 8-bit register ISA `{XOR, ADD, SUB, ROL, AND, NOT}` (zero branches, zero lookup tables), exact bit-exact verification across all 256 inputs, tight exact instruction budget `<= K` on **freshly synthesized irreducible 8-bit ARX bijections** (`8–14` instructions)! Just like `PotetoQ`, every `ADD` and `ROL` couples all 8 bits nonlinearly in-place with zero local decomposition!
4. **New Real-World Non-Decomposable Language #13 — `PotetoDRAT` (Zero-Tactic Minimal Resolution / DRAT UNSAT Proof Synthesis) OR `PotetoAIG` (Jointly Area- & Depth-Optimal 2-Input NAND Gate Synthesis):**
   - Minimal-length resolution refutations of small structured UNSAT CNF formulas (pigeonhole `PHP(4,3)`, Tseitin parity on Petersen/3-regular graphs) with strict clause-count budgets — verified in milliseconds by a 50-line exact resolution kernel!
5. **Interactive Oracle-Feedback Ablation (`Pass@1` vs `Pass@5` with Verifier Counterexamples):**
   - Feed exact verifier counterexamples (e.g., failing S-box input bits, ancilla leakage state, `NonDeterministicTileError` coordinate `(x, y)`) back to the model for up to 5 turns! Measure whether frontier models can actually **hill-climb** non-decomposable substrates with feedback, or stay trapped in local optima (this directly tests the agentic-loop defense!).

### Priority 3 — Finalize Publication Report & Artifact
Once Priority 1 & Priority 2 complete:
1. Re-run `analysis/stats.py` and `analysis/plots.py` (extending figures with effort-ablation curves, feedback-recovery curves, and `Astra 6.3` results!).
2. Write publication-grade `studies/03-real-ood-languages/RESEARCH_REPORT.md` following the exact rigor of Study 01 and Study 02 (relative links only, zero local machine paths or secrets, every figure visually inspected!).

---

## 6. Study 03 File Map & Verification Commands

```text
studies/03-real-ood-languages/
├── HANDOFF_ASTRA_6_3.md            # This handoff & research continuation guide
├── README.md                       # Study 03 overview & quickstart
├── requirements.txt                # numpy, scipy, matplotlib
├── languages/                      # 11 standalone verified language engines & formal verifiers
│   ├── potetosync.py               # #1 PSO weak-memory concurrency + exact BFS model checker
│   ├── potetoproof.py              # #2 Zero-SMT dependent-type constructive proof kernel
│   ├── potetoeffect.py             # #3 Multi-shot deep/shallow algebraic effects (CEK trampoline)
│   ├── potetoflux.py               # #4 Multi-clock Lustre dataflow + static clock/causality/init
│   ├── potetonet.py                # #5 Lafont Interaction Nets (linear port-graph + confluence)
│   ├── potetoq.py                  # #6 Entanglement-safe quantum simulator (2^n unitary + ancilla check)
│   ├── potetochem.py               # #7 Population Protocols & CRNs (multiset-BFS + Tarjan-SCC)
│   ├── potetosystolic.py           # #8 Parameterized R x C 2D spatial mesh / systolic HDL
│   ├── potetozk.py                 # #9 R1CS over F_p + exact completeness/soundness forgery solver
│   ├── potetompc.py                # #10 Free-XOR MPC/FHE minimal-AND + AND-depth bit-parallel verifier
│   └── potetotile.py               # #11 Winfree aTAM (tau=2) 2D DNA tile self-assembly (7 schedules)
├── benchmarks/                     # All Round 1-3 + ApexReal-Bench + Matched Python 3 Controls
│   ├── lang1_sync.py ... lang11_tile.py
│   ├── lang6_quantum_hard.py       # Round 3 hardened PotetoQ-Hard (12 tasks)
│   ├── lang7_chem_hard.py          # Round 3 hardened PotetoChem-Hard (6 tasks)
│   ├── apex_quantum.py             # ApexReal-Bench Pillars 1 & 3 (qa01..qa06, qta01..qta06)
│   ├── apex_mpc_tile.py            # ApexReal-Bench Pillars 2 & 4 (ma01..ma06, ta01..ta06)
│   └── apex_python_control.py      # 12 Matched Classical Python 3 Controls (py_ta01..06, py_qta01..06)
├── harness/
│   ├── quota_client.py             # Zero-tool sandboxed CLI wrapper (agy + codex) with QuotaExhaustedError
│   └── study3_runner.py            # Checkpointed, per-provider concurrent eval runner (27 tracks!)
├── results/                        # Append-only JSONL logs + study3_summary.json (429 unique evals)
├── analysis/
│   ├── stats.py                    # Wilson CIs, exact McNemar, paired Wilcoxon, JSON summary
│   └── plots.py                    # Generates figures/fig1..fig3
├── figures/                        # Visually QA'd PNG charts
└── tests/                          # 13 unittest modules (317/317 tests passing!)
```

### Quick Verification Command
```bash
python3 -m unittest discover -s studies/03-real-ood-languages/tests -v   # 317/317 OK
python3 studies/03-real-ood-languages/analysis/stats.py
python3 studies/03-real-ood-languages/analysis/plots.py
```

### Guardrails for Continuation
- Always keep `used_tools == False` on zero-tool tracks (enforced by `/tmp/poteto_eval_sandbox` + `study3_runner.py`).
- Cross-lab compute comparisons MUST use `output_tokens` (Anthropic folds thinking tokens into `output_tokens`, leaving `thinking_tokens == 0`).
- Never commit secrets, OAuth tokens, host usernames, or `file:///` links into this public repository; use relative paths only.
- Visually inspect every generated figure before committing, and read `results/study3_summary.json` directly before citing any statistics.
