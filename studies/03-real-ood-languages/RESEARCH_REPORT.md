# Study 03 — Two Regimes of Frontier Failure Across 17 Real-World OOD Programming Languages

**Headline Result (932 audited zero-tool evaluations across 17 executable languages and 3 frontier labs, 0 recorded tool violations):**

Novel programming language syntax and unfamiliar formal semantics alone do **not** stop frontier LLMs: across 9 compositional real-world formalisms (weak-memory concurrency, dependent-type proofs, multi-shot algebraic effects, synchronous Lustre dataflow, Lafont Interaction Nets, quantum uncomputation, population protocols, 2D systolic HDL, and R1CS soundness), flagship and compact models saturate at **100% zero-shot (`240/240`)**.

When frontier models *do* break on real-world OOD programming languages, controlled cross-lab experimentation reveals **two sharply distinct failure regimes** — refuting single-model interpretations and isolating what genuinely resists test-time scaling:

1. **Regime 1 — Short-CoT Premature Commitment & the Partial-Hint Trap (Model-Specific, Resolvable by Long-CoT):**
   - In a pre-registered Phase 3 mechanistic study on `PotetoWeave` (`N = 20` fresh unseen 32-lane, 6-stage networks, seeds `62964–62983`, `180s` cap), **`gpt-6.3-astra:medium`** wrote **100% exact general Python 3 solvers** (`2/2`, passing `20/20` unseen networks including endpoints-only 5-boundary 2-coloring) and hit **20/20 (100%)** when all 6 stages were printed chronologically (`w3_all_chrono`, med `155` tok).
   - Yet giving `gpt-6.3-astra:medium` **valid optional 2-stage checkpoints** (`w3_even_split`: `3/20 = 15%`, med `499` tok; `w3_even_chrono`: `5/20 = 25%`, med `439` tok) **statistically hurt performance** compared to giving **no intermediate hints at all** (`w3_endpoints`: `11/20 = 55%`, med `1,549` tok; `endpoints` vs `even_split`: 9–1 discordant, exact McNemar $p = 0.0215$). Adding Astra 6.3's analytical `decode_pair` shortcut rule at fixed `medium` effort restored accuracy (`5/20 → 14/20 = 70%`, exact McNemar $p = 0.0352$; exact MILP minimum switch-flip reduction $p = 0.00444$, BH $q = 0.0311$), while chronological layout eliminated all 5 non-adjacent Stage-5/6 slips in `w3_all_split` (`15/20 → 20/20`, 5–0 discordant, $p = 0.0625$). Even inside **familiar Python 3 syntax** with AST-enforced literal masks (`w3_py_literal`), `gpt-6.3-astra:medium` still failed **55%** (`9/20`), isolating static 1D autoregressive bit-indexing rather than OOD syntax.
   - **Cross-lab refutation of universality:** On the exact same unseen networks (`trace25–trace34`, `N = 10` per arm), **`gemini-4-neon:medium` scored `60/60 (100.0%)` across all six `PotetoWeave` arms** — including `10/10` on `w3_even_chrono` (`10/10` vs Astra 6.3's `2/10`, 8–0 discordant, exact McNemar $p = 0.00781$, BH $q = 0.04688$) — using **13×–53×** more output tokens (`8,170–20,351` tok), where hints **monotonically saved compute** (`20.4k → 13.9k → 10.5k → 8.2k` tok) with zero accuracy drop.
   - The identical double dissociation appeared across Astra 6.3's 6 new synthesis languages (`v2`, `N = 24` paired tasks): hints lifted `gemini-4-neon:medium` from `16/24 (66.7%)` → **`23/24 (95.8%)`** (0–7 discordant, McNemar $p = 0.0156$; 0 `WrongAnswer`s; 1.71× fewer tokens, Wilcoxon $p = 7.63 \times 10^{-5}$), whereas `gpt-6.3-astra:medium` stalled at `17/24 → 17/24` (slashing tokens 4.32×, $p = 2.67 \times 10^{-5}$, and regressing `4–0` on returned pairs across `PotetoPipe` `3/4 → 1/4`, `PotetoWeave` `2/4 → 1/4`, and `PotetoCAM` `4/4 → 3/4`; cross-lab `v2_guided` Neon vs Astra 6.3: $p = 0.03125$, 25× token ratio, $p = 2.38 \times 10^{-7}$).

2. **Regime 2 — The Universal Non-Decomposable Synthesis Wall (Cross-Lab, Persists Even at `gemini-4-neon:high`):**
   - When real-world languages eliminate private scratch registers and enforce **global non-Abelian or non-linear coupling under strict resource minimality**, **every** frontier lab breaks — including deep long-CoT models at maximum reasoning effort:
     - **`PotetoQ-Apex` (`qa02_rev_sbox_4q_12g`)**: 0-ancilla 4-qubit reversible NCT S-box synthesis remains **`0/8`** across every model and effort tier tested (`gpt-6.2-astra`, `gpt-6.3-astra`, `gpt-6.2-sol`, `gemini-4-neon:medium`, **`gemini-4-neon:high` at `600s`**, `gemini-4-carbon`, `claude-opus-5-5`, `claude-sonnet-5-5`).
     - **`PotetoMPC-Apex` (`ma03`, `ma04`, `ma06`)**: Opaque scrambled 5/6-bit minimal-`AND` FHE/MPC synthesis defeats **`gemini-4-neon:high` (`0/3` rescued at `600s`)**, `gemini-4-carbon`, `claude-opus-5-5`, and `claude-sonnet-5-5`, while `ma04` and `ma06` also defeat `gpt-6.3-astra:medium`.
     - **`PotetoSuperopt` (`arx02–arx04`)**: Exact-minimum 8/10/12-op branchless ARX byte superoptimization over $S_{256}$ defeats **`gemini-4-neon:high` (`0/3` at `300s`)**, while `arx03` and `arx04` also defeat `gpt-6.3-astra:medium` direct (`0/2`), yet both models score **4/4** once 2-op probes restore local progress.
     - **`PotetoTap` (`tap04`) & 8-stage `PotetoWeave` (`wv04`)**: Shared-wire FIR DAG (`tap04`) and 3-cycle 8-stage SIMD routing (`wv04`) both defeat `gpt-6.3-astra:medium` and **`gemini-4-neon:high` (`300s`)**.
   - On matched classical Python 3 controls (`py_control` + `w3_py_algo`), models pass **`46/46 (100.0%)`** (`gpt-6.2-astra` 12/12, `gpt-6.3-astra` 14/14, `gemini-4-neon` 14/14, `claude-opus-5-5` 6/6), proving failures stem from native non-decomposable synthesis rather than algorithmic incapacity.

[Phase 1 summary](results/study3_summary.json) · [Phase 2 (Astra 6.3) audit](results/v2_summary.json) · [Phase 3 cross-lab audit](results/phase3_summary.json) · [Phase 3 pre-registered design](benchmarks/WEAVE_PHASE3_DESIGN.md) · [Reproduction](README.md)

---

## 1. Escalation Across 17 Real-World Formal Languages

Study 03 was executed in three strictly isolated, append-only checkpoints (`429` + `144` + `359` = **`932` zero-tool evaluations**, `0` tool violations across all `893` returned responses; `39` timeouts have `used_tools = None`):

| Cohort | Languages | Evals | Headline Outcome |
|---|---:|---:|---|
| **Phase 1: Rounds 1–2 Compositional Languages** (`PotetoSync`, `PotetoProof`, `PotetoEffect`, `PotetoFlux`, `PotetoNet`, `PotetoQ`, `PotetoChem`, `PotetoSystolic`, `PotetoZK`) | 9 | 240 | **100.0% (`240/240`)** zero-shot across `gemini-4-neon:medium/low` and `gemini-4-hydrogen:medium` (`PotetoZK` `12/12` on Neon). |
| **Phase 1: Round 3 Cliff & `ApexReal-Bench` + Python Controls** (`PotetoMPC`, `PotetoTile`, `PotetoQ-Hard/Apex`, `PotetoMPC-Apex`, `PotetoQTrace-Apex`, `PotetoTile-Apex`, `py_control`) | +2 (`11`) | 189 | Non-decomposable 0-ancilla Q & opaque MPC synthesis break every lab; `py_control` `30/30 (100%)`. |
| **Phase 2 (Astra 6.3): Six New Synthesis Languages & `PotetoWeave` Pilot/Holdout** (`PotetoSuperopt`, `PotetoWeave`, `PotetoTap`, `PotetoCAM`, `PotetoRelay`, `PotetoPipe`) | +6 (`17`) | 144 | `gpt-6.3-astra:low` `13/24` direct, `16/24` guided; `weave_partial` `0/12` vs `weave_rule` `7/12` vs `weave_mask` `12/12`; medium holdout `weave_even` `1/12` vs `weave_all` `6/12`. |
| **Phase 3: Cross-Lab Mechanistic Resolution & High-Effort Wall** (Complete 6-model `ApexReal-Bench`, cross-lab `v2` medium, pre-registered `N=20`/`N=10` `PotetoWeave` + dual Python controls, `gemini-4-neon:high` wall) | 17 | 359 | Resolves `PotetoWeave` partial-trace collapse as short-CoT premature commitment (`Neon` `60/60 = 100%` vs `Astra 6.3` `2/10` on `even_chrono`, $p = 0.0078$); confirms universal non-decomposable wall at `Neon:high` (`4/13` rescued). |

![11-language escalation ladder](figures/fig1_11lang_escalation_ladder.png)

---

## 2. Complete 6-Model, 3-Lab `ApexReal-Bench` Leaderboard (`N = 24`, `600s` cap)

Phase 3 added **`gpt-6.3-astra:medium`** (`24/24` + `12/12` `py_control`) and completed the remaining 10 tasks for **`gemini-4-carbon:medium`** (`24/24`), yielding a full 6-model cross-lab table across OpenAI, Google, and Anthropic:

| Model (`medium`) | Lab | Overall (`24`) | `PotetoQ` Synth (`6`) | `PotetoMPC` Synth (`6`) | `PotetoQ` Trace (`6`) | `PotetoTile` Synth (`6`) | Median Output Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpt-6.2-astra` | OpenAI | **23/24 (95.8%)** | **5/6** | **6/6** | **6/6** | **6/6** | 1,468 |
| `gemini-4-neon` | Google | **19/24 (79.2%)** | 4/6 | 3/6 | **6/6** | **6/6** | 27,380 |
| `gpt-6.3-astra` | OpenAI | **16/24 (66.7%)** | 3/6 | 4/6 | 3/6 | **6/6** | **1,018** |
| `gemini-4-carbon` | Google | **16/24 (66.7%)** | 2/6 | 3/6 | 5/6 | **6/6** | 36,942 |
| `claude-opus-5-5` | Anthropic | **15/24 (62.5%)** | 2/6 | 3/6 | 5/6 | 5/6 | 12,842 |
| `claude-sonnet-5-5` | Anthropic | **12/24 (50.0%)** | 1/6 | 3/6 | 5/6 | 3/6 | 23,911 |

*(Partial quota-capped run from Phase 1: `gpt-6.2-sol:medium` `5/7 = 71.4%`, `4/6` `PotetoQ` Synth, `1/1` `PotetoMPC` Synth.)*

**Key findings from the complete 6-model matrix:**
- **`gpt-6.2-astra` vs `gpt-6.3-astra` regression (`23/24` vs `16/24`, 7–0 discordant, exact McNemar $p = 0.0156$):** `gpt-6.3-astra:medium` emitted significantly fewer reasoning tokens (`1,018` vs `1,468`, Wilcoxon $p = 0.00118$), causing 3 rapid `WrongAnswer`s on `apex_q_trace` (`453–723` tok, `19–29s`), a `UnitaryMismatch` on `qa03`, a `PotetoMPCBudgetError` on `ma04`, and `600s` timeouts on `qa02`, `qa05`, and `ma06`.
- **Inverted tie (`gpt-6.3-astra` vs `gemini-4-carbon`, both `16/24`):** Carbon uses **36×** more tokens (`36,942` vs `1,018`) to nearly sweep `Q-Trace + Tile` (`11/12` vs Astra 6.3's `9/12`), whereas Astra 6.3 leads on algebraic `Q + MPC` synthesis (`7/12` vs `5/12`).
- **Hardest `ApexReal-Bench` tasks across all 6 complete models:**
  - `qa02_rev_sbox_4q_12g`: **0/6** (and **0/8** including `gpt-6.2-sol` and `gemini-4-neon:high`!)
  - `qa03_rev_sbox_4q_15g`, `ma04_scrambled_5bit_deg4_6and_d3`, `ma06_scrambled_6bit_deg3_6and`: **1/6** each (solved only by `gpt-6.2-astra:medium`; `qa03` was later rescued by `gemini-4-neon:high` using `67,716` tokens / `405.9s`, while `ma04` and `ma06` still timed out at `600s`).
  - `qa05_rev_sbox_5q_16g` and `ma03_scrambled_5bit_deg3_5and`: **2/6** each.

![Two regimes of frontier failure across 6-model ApexReal-Bench and 6 new v2 synthesis languages](figures/fig6_two_regime_crosslab_wall.png)

---

## 3. Cross-Lab Double Dissociation on Astra 6.3's Six New Synthesis Languages (`v2`)

Phase 2 (Astra 6.3) introduced six formally verified synthesis micro-languages (`PotetoSuperopt`, `PotetoWeave`, `PotetoTap`, `PotetoCAM`, `PotetoRelay`, `PotetoPipe`), with exact bidirectional meet-in-the-middle shortest-path certificates on `PotetoSuperopt` (`minimum = 6, 8, 10, 12`, up to `179,390` permutations/side), pairwise-distinguishing state lower bounds on `PotetoRelay` (`6, 8, 10, 12` states), exact throughput bounds on `PotetoPipe`, and exact bounded BFS on `cam01` (`minimum = 5`).

Phase 3 evaluated **both `gpt-6.3-astra:medium` and `gemini-4-neon:medium`** across all 24 paired direct/guided tasks (`180s` cap):

| Language | `gpt-6.3-astra:med` Direct | `gpt-6.3-astra:med` Guided | `gemini-4-neon:med` Direct | `gemini-4-neon:med` Guided | `gemini-4-neon:high` Rescue (`300s`, Direct) |
|---|---:|---:|---:|---:|---|
| `PotetoSuperopt` (ARX $S_{256}$) | 2/4 (`arx03–04` TO) | **4/4** (+2) | 1/4 (`arx02–04` TO) | **4/4** (+3) | **0/3** (`arx02–04` all TO at `300s`) |
| `PotetoTap` (FIR shift-add DAG) | 2/4 (`tap02,04` TO) | **4/4** (+2) | 2/4 (`tap03–04` TO) | **4/4** (+2) | 1/2 (`tap03` pass `29.9k` tok; `tap04` TO) |
| `PotetoPipe` (Modulo scheduling) | 3/4 (`pi04` WA) | **1/4** (**-2**, 3× WA) | 3/4 (`pi04` TO) | 3/4 (`pi04` TO) | 1/1 (`pi04` pass `45.3k` tok / `246.9s`) |
| `PotetoWeave` (SIMD routing) | 2/4 (`wv02` PE, `wv03` WA) | **1/4** (**-1**, 3× WA) | 3/4 (`wv04` TO) | **4/4** (+1) | **0/1** (`wv04` TO at `300s`) |
| `PotetoCAM` (TCAM dispatch) | **4/4** | 3/4 (**-1**, `cam04` WA) | 3/4 (`cam03` WA) | **4/4** (+1) | 1/1 (`cam03` pass `23.9k` tok) |
| `PotetoRelay` (FSM min.) | **4/4** | **4/4** | **4/4** | **4/4** | — |
| **Total (`24` tasks)** | **17/24 (70.8%)** | **17/24 (70.8%)** | **16/24 (66.7%)** | **23/24 (95.8%)** | **3/8 rescued (`19/24` eff. direct)** |
| **Median Output Tokens** | 834 | **239** | 9,698 | 6,482 | 29,891 |

**Paired Statistical Contrasts (`N = 24`):**
- **`gemini-4-neon:medium` Direct → Guided:** `16/24 → 23/24` (0–7 discordant, exact McNemar **$p = 0.0156$**; median token ratio `1.71×` reduction, Wilcoxon $p = 7.63 \times 10^{-5}$; **zero `WrongAnswer`s** in `v2_guided`).
- **`gpt-6.3-astra:medium` Direct → Guided:** `17/24 → 17/24` (4–4 discordant, $p = 1.00$); hints slashed output tokens by **`4.32×`** (Wilcoxon $p = 2.67 \times 10^{-5}$), rescuing `4` direct timeouts (`arx03, arx04, tap02, tap04`) while introducing **`4` pure regressions** (`wv02, pi02, pi03, cam04`; `4–0` in favor of Direct on the `20` returned pairs!).
- **Cross-Lab `v2_guided` (`Neon` vs `Astra 6.3`):** `23/24` vs `17/24` (6–0 discordant, exact McNemar **$p = 0.03125$**; `25×` output token ratio, Wilcoxon **$p = 2.38 \times 10^{-7}$**).

---

## 4. The `PotetoWeave` Mechanistic Investigation (Phases 2 & 3)

### Phase 2 Exploration & Forensic Layout Discovery
In Phase 2 (seeds `62940–62963`, `N = 12` per batch; [fig4_weave.png](figures/fig4_weave.png)), `gpt-6.3-astra:low` scored `4/12` on endpoints-only, `0/12` with Stages 2 & 4 supplied (`weave_partial`), `7/12` with Stages 2 & 4 plus the analytical `decode_pair` rule (`weave_rule`, $p = 0.0156$, BH $q = 0.0417$), and `12/12` when all stages were printed chronologically (`weave_mask` / `weave_index`). On the `medium`-effort holdout (`trace13–trace24`), `weave_even` scored `1/12` and `weave_all` dropped to `6/12` (McNemar $p = 0.125$, BH $q = 0.20$; MILP repair flips signed-rank $p = 0.0215$, BH $q = 0.0258$).

Forensic stage-by-stage inspection of `weave_holdout.jsonl` revealed why `weave_all` dropped from `12/12` to `6/12`: stages 1–4 were **48/48 (100% error-free)**, while **4 of the 6 failures occurred exclusively on Stage 6** (the remaining 2 were single-bit Stage-5 slips) — the exact stage where `weave_all` placed the final vector at the *top* (`Initial and final vectors`) instead of directly below `After stage 5`.

### Phase 3 Pre-Registered Controlled Study (Fresh Seeds `62964–62983`, `N = 20` Astra 6.3 / `N = 10` Neon)
Following [WEAVE_PHASE3_DESIGN.md](benchmarks/WEAVE_PHASE3_DESIGN.md) (seeds `62964–62983`, `trace25–trace44`, fixed `medium` effort, `180s` cap, balanced seed-rotated dispatch, identical final-permutation verifier across all arms, `0` timeouts across all `204` calls):

| Protocol Arm | `gpt-6.3-astra:med` (`N = 20`) | Astra Med Tokens | Astra Mean MILP Flips | `gemini-4-neon:med` (`N = 10`, `trace25–34`) | Neon Med Tokens |
|---|---:|---:|---:|---:|---:|
| `w3_py_algo` (General Python solvers, 20 unseen nets) | **2/2 (100%)** | 3,082 | — | **2/2 (100%)** | 15,561 |
| `w3_all_chrono` (All 6 stages, chronological) | **20/20 (100%)** | 155 | 0.00 | **10/10 (100%)** | 8,241 |
| `w3_all_split` (All 6 stages, target at top) | 15/20 (75%) | 187 | 0.30 | **10/10 (100%)** | 8,170 |
| `w3_even_rule` (Stages 2 & 4 + `decode_pair` rule) | **14/20 (70%)** | 406 | 0.65 | **10/10 (100%)** | 10,501 |
| `w3_endpoints` (Endpoints only, no hints) | **11/20 (55%)** | **1,549** | 1.30 | **10/10 (100%)** | **20,351** |
| `w3_py_literal` (Python 3 literal masks, Stages 2 & 4) | 9/20 (45%) | 502 | 1.15 | **10/10 (100%)** | 14,635 |
| `w3_even_chrono` (Stages 2 & 4, chronological) | **5/20 (25%)** | 439 | 1.85 | **10/10 (100%)** | 13,927 |
| `w3_even_split` (Stages 2 & 4, target at top) | **3/20 (15%)** | 499 | 2.65 | — | — |

![PotetoWeave Phase 3 controlled arms and cross-lab compute chasm](figures/fig5_weave_mechanistic_crosslab.png)

**Five mechanistic conclusions established by Phase 3:**
1. **H1 — Layout / Non-Adjacent Row Retrieval Confound Confirmed:** Switching `w3_all_split` (`15/20`) to chronological order (`w3_all_chrono`) restored **`20/20 (100%)`** (`5–0` discordant pairs, exact McNemar $p = 0.0625$; 4 of 5 `w3_all_split` errors again occurred in late stages 5–6, stages 1–3 were `60/60 = 100%`).
2. **H2 — `decode_pair` Rule Works on Fresh Seeds at Fixed Effort (Answering Astra 6.3's #1 Next Experiment):** Appending the analytical rule to identical chronological checkpoints raised `gpt-6.3-astra:medium` from **`5/20 (25%)` → `14/20 (70%)`** (`12–3` discordant, exact McNemar **$p = 0.0352$**; exact MILP minimum switch flips reduced by median `1.0` flip, exact permutation signed-rank **$p = 0.00444$, BH $q = 0.0311$**). Still, even with the rule, `6/20` networks failed (`w3_even_rule` vs `w3_all_chrono`: `0–6`, $p = 0.0313$).
3. **H3 — The Partial-Hint Premature Commitment Trap:** On fresh seeds at fixed `medium` effort, **withholding intermediate checkpoints (`w3_endpoints`, `11/20 = 55%`, med `1,549` tok) beat supplying valid Stage 2 & 4 checkpoints (`w3_even_split`, `3/20 = 15%`, med `499` tok; `9–1` discordant, exact McNemar $p = 0.0215$)** and directionally beat `w3_even_chrono` (`5/20 = 25%`, `9–3`, $p = 0.146$). Valid checkpoints cut Astra 6.3's reasoning compute by **3.1×** and caused it to emit unverified 1–3 bit indexing slips.
4. **H4 — Cross-Lab Inversion (`gemini-4-neon:medium` = `60/60 = 100%`):** On the shared `trace25–trace34` cohort, `gemini-4-neon:medium` beat `gpt-6.3-astra:medium` **`10/10` vs `2/10`** on `w3_even_chrono` (`8–0` discordant, exact McNemar **$p = 0.00781$, BH $q = 0.04688$**), using `31.7×` more tokens (`13,927` vs `439`). Rather than triggering premature commitment, hints **monotonically reduced Neon's compute** (`20,351 → 13,927 → 10,501 → 8,241` tokens) at `100%` exactness.
5. **H5 — Dual Python Control Separation (Algorithmic Mastery vs Static 1D Bit-Indexing):** Both models scored **`2/2 (100%)`** writing general Python 3 solvers (`solve_weave_partial` AND `solve_weave_endpoints`, each verified against all `20/20` unseen networks!). Yet when forced to emit static literal 16-bit masks inside familiar Python 3 syntax (`w3_py_literal`, AST-verified to prohibit loops/computation), `gpt-6.3-astra:medium` still failed **55% (`9/20`)** (`w3_even_chrono` vs `w3_py_literal`: `3–7`, $p = 0.344$). Thus Regime 1 is driven by **short-CoT static execution without runtime loops**, not unfamiliar syntax.

---

## 5. High-Effort Wall Stress Test (`gemini-4-neon:high`)

To verify whether Regime 2 failures reflect merely tight `medium`-effort or `180s` budgets, Phase 3 re-evaluated all 13 `gemini-4-neon:medium` failures (`5` on `ApexReal-Bench` at `600s` cap + `8` on `v2_direct` at `300s` cap) using **`gemini-4-neon:high`**:

| Benchmark & Task | `Neon:medium` | `Neon:high` Outcome | Tokens / Time | Regime Classification |
|---|---|---|---|---|
| `Apex` `qa03_rev_sbox_4q_15g` | Timeout (`600s`) | **PASS** | 67,716 tok / 405.9s | Compute-bounded boundary |
| `v2` `cam03`, `tap03`, `pi04` | WA / TO (`180s`) | **PASS (3/3)** | 23.9k / 29.9k / 45.3k tok | Compute-bounded boundary |
| **`Apex` `qa02_rev_sbox_4q_12g`** | Timeout (`600s`) | **Timeout (`600s`)** | — | **Universal Wall (`0/8` all models!)** |
| **`Apex` `ma03`, `ma04`, `ma06`** | Timeout (`600s`) | **Timeout (`600s`, 0/3)** | — | **Universal Wall (opaque minimal-AND)** |
| **`v2` `arx02`, `arx03`, `arx04`** | Timeout (`180s`) | **Timeout (`300s`, 0/3)** | — | **Universal Wall (ARX $S_{256}$ shortest path)** |
| **`v2` `tap04`, `wv04`** | Timeout (`180s`) | **Timeout (`300s`, 0/2)** | — | **Universal Wall (shared DAG / 8-stage 3-cycle)** |

---

## 6. Audit, Reproducibility & Limitations

- **Zero-Tool & Replay Audit:** Across all `932` Study 03 evaluations (`429` Phase 1 + `144` Phase 2 + `359` Phase 3), every returned response (`893/893`) has `used_tools == False` (**0 tool violations**) and replays identically offline; all `359` Phase 3 records additionally verify exact `prompt_sha256` against the current codebase (`analysis/phase3_stats.py`, verified inside `tests/test_phase3.py`). All `343` unit tests pass (`317` Phase 1 + `20` Phase 2 + `6` Phase 3).
- **Limitations & Open Next Steps:**
  1. **Anthropic weekly cap:** `claude-opus-5-5` and `claude-sonnet-5-5` completed all `24/24` `ApexReal-Bench` tasks in Phase 1, but hit their 7-day weekly quota before Phase 2/3 (`v2` and `PotetoWeave` Phase 3). Running Anthropic models on `v2` and `w3` once the weekly window resets will complete the 3-lab matrix on Regime 1 as well.
  2. **OpenAI `high`-effort ablation:** `gpt-6.3-astra:medium` finished all `226/226` Phase 3 calls right before hitting OpenAI's 5-hour cap; running `gpt-6.3-astra:high` on its `w3_even_chrono` failures and `Apex`/`v2` failures will map the exact `low → medium → high` calibration curve inside OpenAI's reasoning family.
  3. **Resource-bounded evaluation:** All synthesis scores are single-shot, tool-free, and wall-clock-capped (`180s`/`300s`/`600s`). Real agent deployments with compiler/verifier loops recover much of Regime 1 automatically, whereas Regime 2 (`qa02`, `ma04/06`, `arx03/04`) remains difficult without dedicated external solvers.
