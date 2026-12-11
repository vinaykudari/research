# FrontierLang-Bench (Study 02): Stress-Testing Out-of-Distribution Programming Language Generalization Across Frontier Reasoning Models

**Date:** December 11, 2026  
**Repository Study:** `studies/02-frontier-stress-benchmark/`  
**Follow-Up To:** [Study 01 — Do LLMs Generalize to New Programming Languages?](../01-llm-language-generalization/RESEARCH_REPORT.md)

---

## Executive Summary

In Study 01, frontier reasoning models (`Gemini 4 Neon`, `Gemini 4 Carbon`, and `GPT-6.2-Sol`) saturated at **97%–100% Pass@1** on imperative out-of-distribution (OOD) languages (`PotetoLang` and `PotetoThon`) because both languages remained locally transpilable from latent Python plans and used short, single-file imperative algorithms. Study 02 asks a sharper question: **where does OOD programming-language generalization genuinely break for frontier reasoning models—and is that boundary driven by representational capacity or by test-time compute?**

To answer this rigorously without cheap syntax gimmicks, we engineered **10 novel programming-language interpreters** across **4 iterative escalation rounds** (22 candidate suites, `130` zero-tool screening evaluations on `gemini-4-neon:medium`) until we found non-transpilable computational paradigms that broke or severely stressed `Neon`. We then distilled the four highest-signal orthogonal paradigms into **`FrontierLang-Bench`**—a 32-task, 4-pillar benchmark paired with **22 matched Python 3 algorithmic controls**—and evaluated **10 distinct models across Google, Anthropic, and OpenAI** (`13` complete `32/32` model-effort profiles, `527` FrontierLang-Bench + Python control runs, and `24` Boss-tier apex probes; **0 tool calls across all evaluations**).

### Headline Findings

1. **No Cheap Tricks Needed — True Non-Transpilable Paradigms Produce Full 0%–100% Frontier Separation:**  
   Across the 9 primary `medium`-effort models on `FrontierLang-Bench`, Pass@1 spans the full dynamic range from **`0.0%` (`gpt-6-luna`, `0/32`)** and **`21.9%` (`gpt-6.1-terra`, `7/32`)** through **`37.5%` (`gpt-6-sol`, `12/32`)**, **`62.5%` (`gemini-4-hydrogen`, `20/32`)**, **`75.0%` (`gpt-6.2-sol`, `24/32`)**, **`87.5%` (`gemini-4-neon`, `28/32`)**, **`93.8%` (`claude-opus-5-5`, `30/32`)**, **`96.9%` (`gemini-4-carbon`, `31/32`)**, up to **`100.0%` (`gpt-6.2-astra`, `32/32`)**.
2. **Every Single Apex Flagship Breaks Under Global Priority Complexity (`PotetoMarkov-Boss`):**  
   When global unscoped string-rewriting rules scale to 143–303 interacting priority rules (`PotetoMarkov-Boss`, 6 tasks), **every tested apex model breaks**: `gpt-6.2-astra:medium` drops from `100%` to **`83.3%` (`5/6`)** (failing `mb06_base3_expr_to_base2`), `gemini-4-carbon:medium` drops to **`83.3%` (`5/6`)** (failing `mb05_binary_rpn_divmod_expr` despite burning `41,577` thinking tokens), `gemini-4-neon:medium` scores **`83.3%` (`5/6`)**, and `gpt-6.2-sol:medium` drops to **`66.7%` (`4/6`)**.
3. **100.0% Matched Python Control Proves Failures & 12×–54× Token Inflation Are Purely Paradigm-Driven:**  
   On the **exact same 22 algorithms** written in standard Python 3 (identical public + hidden test suites), every tested model—including compact `gemini-4-hydrogen:medium`—achieved **`100.0%` Pass@1 (`100/100` runs across 5 models)**. Yet on the paired OOD languages, `gemini-4-hydrogen:medium` dropped to **`59.1%` (`13/22`, exact McNemar $p = 0.00391$)**, and even on **solved pairs**, models paid a massive **Cognitive Compute Tax**: median **`41.8×`** total output tokens (`56.1×` thinking tokens) on `gemini-4-carbon:medium` ($p = 9.54 \times 10^{-7}$), **`20.5×`** on `gemini-4-neon:medium` ($p = 7.63 \times 10^{-6}$), **`27.6×`** on `gpt-6.2-sol:medium` ($p = 9.77 \times 10^{-4}$), and **`12.0×`** on `gpt-6.2-astra:medium` ($p = 4.77 \times 10^{-7}$).
4. **A 9×–21× Cross-Lab Compute Efficiency Gap (Pareto Dominance of `GPT-6.2-Astra`):**  
   Across all 32 paired OOD tasks, `gpt-6.2-astra:medium` solved `32/32` at a median of **`1,478` total output tokens**, whereas `claude-opus-5-5:medium` (`30/32`) required **`9.42×`** more tokens (`13,305`, Wilcoxon $W = 0, p = 4.66 \times 10^{-10}$), `gemini-4-neon:medium` (`28/32`) required **`14.9×`** more (`20,780`, $p = 4.66 \times 10^{-10}$), and `gemini-4-carbon:medium` (`31/32`) required **`20.6×`** more (`29,598`, $p = 4.66 \times 10^{-10}$).
5. **Double Dissociation Across Paradigms & The Compute-Bounded Generalization Law:**  
   At `medium` effort, `gpt-6.2-sol` beat `gemini-4-neon` on `PotetoMarkov` (`7/8` vs `4/8`), while `gemini-4-neon` beat `gpt-6.2-sol` on `PotetoGrid2D` (`8/8` vs `3/8`, exact McNemar $p = 0.0625$). Scaling test-time compute dramatically shifts these walls:
   - `gemini-4-neon` on `PotetoMarkov`: **`4/8 (50.0%)`** at `medium` $\to$ **`8/8 (100.0%)`** at `high` (spending up to **`50,244` thinking tokens** on `u04_binary_infix_eval`).
   - `gpt-6.2-sol` overall: **`24/32 (75.0%)`** at `low`/`medium` $\to$ **`29/32 (90.6%)`** at `high` (rescuing `PotetoGrid2D` from `3/8` to `7/8` and `PotetoThon-Deep-XXL` from `4/8` $\to$ `6/8` $\to$ `8/8`).
   - `gemini-4-carbon`: **`13/32 (40.6%)`** at `low` $\to$ **`31/32 (96.9%)`** at `medium` (**+56.3 pp**, exact McNemar $p = 4.0 \times 10^{-5}$).
6. **Discovery of "Specification-Boundary Shortcut Exploitation":**  
   Exhaustive out-of-range audits revealed that apex LLMs exploit finite upper bounds in task specs via lookup tables: on our initial draft of `sync05_prime_length_ca` (`N <= 20`), `gemini-4-neon` hardcoded a 20-state lookup chain (`a..t`) that failed 100% for `N >= 21`; raising the bound to `N = 53 > MAX_STATES = 48` caused a **6.6× thinking-token jump** (`6,181` $\to$ `40,965`) and forced synthesis of a genuinely general `59/59` prime-sieve CA. Similarly, on `mb02_binary_prime_factors` (`N <= 63`), `gpt-6.2-astra` (`3/12` unseen `N=64..127`) and `gemini-4-neon` (`0/12` unseen) wrote range-bound lookup tables, whereas `gemini-4-carbon` synthesized trial division generalizing to `11/12` unseen inputs (failing only `121 = 11^2`).

---

## 1. Methodology: Iterative Adversarial Screening Against `Gemini 4 Neon`

Rather than guessing what might challenge frontier models, we used an **iterative 4-round screening protocol** against `gemini-4-neon:medium` (which had achieved 100% on Study 01's imperative tasks), building **10 verified programming-language interpreters** and **22 candidate suites** (`130` screening evaluations, `100%` reference-verified with independent Python oracles, `0` tool calls):

| Round | Candidate Suite | Paradigm / Stress Axis | Neon-med Pass@1 | Med. Thinking Tokens | Peak Thinking Tokens | Disposition |
|---|---|---|---:|---:|---:|---|
| R1 | `PotetoArray` | Loop-free, index-free NumPy/APL SSA DAG | 6/6 (100%) | 2,260 | 3,084 | Pruned (saturated) |
| R1 | `PotetoStack` | Pure postfix concatenative dual-stack | 6/6 (100%) | 4,027 | 5,269 | Pruned (saturated) |
| R1 | `PotetoLogic` | Pure Horn-clause SLD unification + `cut` | 6/6 (100%) | 4,349 | 9,684 | Pruned (saturated) |
| R1 | `PotetoThon-Deep` Synth | Non-local Anti-Python (D1–D5 synthesis) | 6/6 (100%) | 4,358 | 6,617 | Pruned (saturated) |
| R1 | `PotetoThon-Deep` Trace | Non-local forward execution (25 lines) | 6/6 (100%) | 4,917 | 6,394 | Escalated $\to$ R2 XL |
| R1 | `Active REPL Induction` | Zero-spec black-box REPL (10 probes $\times$ 4 dialects) | 4/4 (100%)* | 56,265 | 59,767 | Documented (12/12 subtasks!) |
| R2 | `PotetoMarkov` Base | Ordered priority string rewriting | 6/6 (100%) | 6,416 | 13,915 | Escalated $\to$ R3 Hard |
| R2 | `PotetoReversible` | Bijective Janus + automatic `uncall` check | 6/6 (100%) | 7,686 | 10,493 | Escalated $\to$ R3 Hard |
| R2 | `PotetoGrid2D` Trace | Dense 2D toroidal grid tracing (`16x32`) | 6/6 (100%) | 8,230 | 12,391 | Pruned (saturated) |
| R2 | `PotetoGrid2D` Synth | 2D toroidal ASCII control-flow synthesis | 6/6 (100%) | 9,809 | 15,141 | Escalated $\to$ R3 Hard |
| R2 | `PotetoThon-Deep-XL` | Non-local tracing (57–73 lines, ~1.3k steps) | 6/6 (100%) | 13,917 | 17,956 | Escalated $\to$ R4 XXL |
| R3 | `PotetoSubleq` | One-Instruction-Set Computer (`SUBLEQ` OISC) | 6/6 (100%) | 5,278 | 11,237 | Pruned (1D macros) |
| R3 | `PotetoReversible-Hard` | Bennett DP/BFS/ModExp + `uncall` verification | 6/6 (100%) | 6,905 | 10,772 | Pruned (`uncall` escape hatch) |
| R3 | **`PotetoMarkov-Hard`** | Binary mul/div/GCD/sort in pure Markov rules | **5/6 (83%)** | **15,848** | **23,502** | **First blood (`k03`) $\to$ Selected** |
| R3 | `PotetoGrid2D-Hard` | BFS/Knapsack/Life/Bytecode VM on 2D torus | 6/6 (100%) | 16,527 | 21,714 | Escalated $\to$ R4 Ultra |
| R4 | `PotetoFractran` | Symbolic factored FRACTRAN multiset rewriting | 6/6 (100%) | 5,197 | 7,677 | Pruned (small FSMs) |
| R4 | `PotetoCA` | 1D lockstep synchronous parallel CA | 6/6 (100%) | 6,656 | 30,859 | Escalated $\to$ `CA-Sync` |
| R4 | **`PotetoCA-Sync`** | FSSP, Generalized FSSP, Prime CA (`N<=53`), RT $a^nb^nc^n$ | **6/6 (100%)** | **21,045** | **40,965** | **Selected (Pillar 2)** |
| R4 | **`PotetoGrid2D-Ultra`** | Dijkstra, Kahn Toposort, Shunting-Yard, N-Queens | **6/6 (100%)** | **21,268** | **24,354** | **Selected (Pillar 3)** |
| R4 | **`PotetoThon-Deep-XXL`** | Non-local tracing (90–108 lines, ~3.5k steps) | **6/6 (100%)** | **22,619** | **26,588** | **Selected (Pillar 4)** |
| R4 | **`PotetoMarkov-Ultra`** | Lex word sort, binary RPN/infix, Roman-to-bin | **3/6 (50%)** | **20,256** | **28,438** | **Selected (Pillar 1 — Neon Breaker!)** |
| Boss | **`PotetoMarkov-Boss`** | 143–303 rule multi-phase Markov synthesis | **5/6 (83%)** | **22,671** | **38,900** | **Apex Stress Probe (All 4 Break!)** |

*\*Multi-turn Active REPL Induction solved 12/12 held-out tasks across 4 totally undocumented mystery dialects (`md01_arctic`, `md02_ember`, `md03_zephyr`, `md04_quasar`) with zero specification, autonomously discovering 2-based indexing, reversed `expr = target` assignment, swapped arithmetic operators, APL right-to-left precedence, and value-copy lists via scientific probing.*

![Iterative Screening Ladder on Gemini 4 Neon](figures/fig1_screening_ladder.png)

### Why Some Alien Paradigms Saturated While Four Pillars Succeeded

- **Why `PotetoReversible` saturated (`6,905` med thk):** Although strictly bijective Janus programming bans destructive assignment, `call`/`uncall` plus local scratch arrays provide a clean universal compilation pattern (**Bennett's Compute–Copy–Uncompute trick**), which `Neon` mastered once and applied systematically even to reversible 0/1 Knapsack and BFS.
- **Why `PotetoSubleq` (`5,278` thk) and `PotetoFractran` (`5,197` thk) saturated:** Both still permit modular 1D macro decomposition (symbolic labels in `SUBLEQ`; disjoint phase tokens in `PotetoFractran`), keeping cross-rule interference local.
- **Why our 4 Selected Pillars stress frontier models (`20k–41k` thinking tokens on `Neon`):**
  1. **`PotetoMarkov` (Global Unscoped Priority Rewriting):** Zero scopes, zero variables, zero memory addresses—every rule competes globally by top-to-bottom priority across 100–300 rules, so a single subtle ordering interaction triggers silent corruption or runaway length expansion.
  2. **`PotetoCA-Sync` (1D Lockstep Synchronous Parallel Cellular Automata):** Zero instruction pointer and zero sequential control flow; tasks such as **Firing Squad Synchronization (FSSP)**, **Generalized FSSP**, **linear-time $a^k b^k c^k$** (`<= 3N + 4` ticks), and **general prime-length recognition (`N <= 53 > 48` states)** forbid sequential Turing-machine cursors and force exact space-time wave-collision synchronization.
  3. **`PotetoGrid2D` (2D Spatial Toroidal Control Flow):** Autoregressive 1D token generation must maintain exact `(row, col)` column alignment across up to `25x60` grids of crossing horizontal/vertical/mirror/branch tracks while implementing complex multi-stage algorithms (Dijkstra, Kahn's lex-min toposort, Shunting-Yard infix evaluation, blocked N-Queens backtracking).
  4. **`PotetoThon-Deep-XXL` (Long-Horizon Non-Local Forward Execution):** Zero-tool mental execution of 60–108 line, 6-function programs (`1,356–3,928` steps, 100% branch coverage) simultaneously combining right-to-left zero-precedence arithmetic (`D1`), pure dynamic scoping (`D2`), Call-by-Name lazy argument thunks (`D3`), value-copy collections with 1-based inclusive slicing (`D4`), and inverted `if`/`while` + reverse `for` (`D5`).

---

## 2. `FrontierLang-Bench` Cross-Lab Results

We assembled **32 stratified tasks** (`8` per pillar across `PotetoMarkov`, `PotetoCA-Sync`, `PotetoGrid2D`, and `PotetoThon-Deep-XXL`) plus **22 matched Python 3 algorithmic controls** (identical public + hidden tests for all 8 `markov`, 6 fixed-point `ca_sync`, and 8 `grid2d` tasks). All models ran in an isolated empty sandbox directory (`/tmp/poteto_eval_sandbox`) with `used_tools` auditing (**0 tool calls across all 527 runs**).

### Complete Cross-Lab Leaderboard (13 Complete `32/32` Model-Effort Profiles)

| Model : Effort | Lab | Tier | Overall Pass@1 (32) | Wilson 95% CI | Markov (8) | CA-Sync (8) | Grid2D (8) | Deep-Trace (8) | Med. Out Tokens | Python Ctrl |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`gpt-6.2-astra:medium`** | OpenAI | Apex | **32/32 (100.0%)** | [89.3%, 100.0%] | 8/8 | 8/8 | 8/8 | 8/8 | **1,478** | 22/22 (100%) |
| **`gemini-4-carbon:medium`** | Google | Mid | **31/32 (96.9%)** | [84.3%, 99.4%] | 7/8 | 8/8 | 8/8 | 8/8 | 29,598 | 22/22 (100%) |
| **`claude-opus-5-5:medium`** | Anthropic | Flagship | **30/32 (93.8%)** | [79.9%, 98.3%] | 8/8 | 8/8 | 7/8 | 7/8 | 13,305 | —* |
| **`gpt-6.2-sol:high`** | OpenAI | Flagship | **29/32 (90.6%)** | [75.8%, 96.8%] | 6/8 | 8/8 | 7/8 | 8/8 | 3,584 | — |
| **`gemini-4-neon:low`** | Google | Flagship | **28/32 (87.5%)** | [71.9%, 95.0%] | 5/8 | 8/8 | 7/8 | 8/8 | 12,511 | — |
| **`gemini-4-neon:medium`** | Google | Flagship | **28/32 (87.5%)** | [71.9%, 95.0%] | 4/8 | 8/8 | 8/8 | 8/8 | 20,780 | 22/22 (100%) |
| **`gpt-6.2-sol:low`** | OpenAI | Flagship | **24/32 (75.0%)** | [57.9%, 86.7%] | 7/8 | 8/8 | 5/8 | 4/8 | 1,720 | — |
| **`gpt-6.2-sol:medium`** | OpenAI | Flagship | **24/32 (75.0%)** | [57.9%, 86.7%] | 7/8 | 8/8 | 3/8 | 6/8 | 2,666 | 12/12 (100%)* |
| **`gemini-4-hydrogen:medium`** | Google | Compact | **20/32 (62.5%)** | [45.3%, 77.1%] | 3/8 | 6/8 | 6/8 | 5/8 | 20,360 | 22/22 (100%) |
| **`gemini-4-carbon:low`** | Google | Mid | **13/32 (40.6%)** | [25.5%, 57.7%] | 5/8 | 4/8 | 2/8 | 2/8 | 16,280 | — |
| **`gpt-6-sol:medium`** | OpenAI | Mid | **12/32 (37.5%)** | [22.9%, 54.7%] | 2/8 | 6/8 | 2/8 | 2/8 | 5,623 | — |
| **`gpt-6.1-terra:medium`** | OpenAI | Mid | **7/32 (21.9%)** | [11.0%, 38.8%] | 2/8 | 3/8 | 1/8 | 1/8 | 1,522 | — |
| **`gpt-6-luna:medium`** | OpenAI | Compact | **0/32 (0.0%)** | [0.0%, 10.7%] | 0/8 | 0/8 | 0/8 | 0/8 | 81 | — |

*\*Additional partial / targeted runs recorded cleanly in `results/frontier_eval.jsonl`: `gemini-4-neon:high` ran all 8 `PotetoMarkov` tasks and scored **`8/8 (100.0%)`** (median `24,627` output tokens, peak `51,332`); `claude-sonnet-5-5:medium` completed `2/3 (66.7%)` on `PotetoMarkov` before Anthropic's 5-hour quota paused; `gpt-6.2-sol:medium` completed `12/12 (100.0%)` Python controls before OpenAI's 5-hour quota paused.*

![Cross-Lab Leaderboard and Per-Pillar Heatmap](figures/fig2_crosslab_leaderboard.png)

### Aggregate Pillar Difficulty (Across 9 Core `medium`-Effort Models, $n = 72$/pillar)

- **`PotetoMarkov` (Global Priority Rewriting):** **`56.9%`** (`41/72`, 95% CI `[45.4%, 67.7%]`) — hardest overall pillar.
- **`PotetoGrid2D` (2D Spatial Control Flow):** **`59.7%`** (`43/72`, 95% CI `[48.2%, 70.3%]`) — highest median output token demand (`8,696`).
- **`PotetoThon-Deep-XXL` (Non-Local Execution):** **`62.5%`** (`45/72`, 95% CI `[51.0%, 72.8%]`).
- **`PotetoCA-Sync` (Parallel Synchronization CA):** **`76.4%`** (`55/72`, 95% CI `[65.4%, 84.7%]`) — highest peak token demand (`48,763` tokens on `gemini-4-hydrogen` / `45,319` on `gemini-4-carbon`).

### Cross-Lab Pareto Frontier & Double Dissociation

Figure 3 reveals a dramatic **9×–21× cross-lab compute-efficiency gap** (note: `output_tokens` is used as the unified cross-lab metric because Anthropic folds thinking tokens into `output_tokens` in CLI telemetry):

- **`gpt-6.2-astra:medium`** achieved **`32/32 (100.0%)`** at a median of **`1,478` output tokens**.
- Compared on the exact same 32 tasks (paired Wilcoxon signed-rank test, $W = 0, p = 4.66 \times 10^{-10}$ for all three contrasts):
  - `claude-opus-5-5:medium` (`30/32`) used **`9.42×`** more tokens (`9.45×` on solved pairs).
  - `gemini-4-neon:medium` (`28/32`) used **`14.88×`** more tokens (`15.07×` on solved pairs).
  - `gemini-4-carbon:medium` (`31/32`) used **`20.60×`** more tokens (`20.74×` on solved pairs).
- Within labs, **architecture/generation jumps are massive**: `gpt-6.2-astra` beat `gpt-6.2-sol` (`32/32` vs `24/32`, exact McNemar $p = 0.00781$) while using **half as many tokens** (`0.514×`, Wilcoxon $p = 2.50 \times 10^{-7}$); `gpt-6.2-sol` beat `gpt-6-sol` (`24/32` vs `12/32`, $p = 0.0118$) using `0.336×` as many tokens ($p = 7.87 \times 10^{-8}$); and `gemini-4-neon` beat `gemini-4-hydrogen` (`28/32` vs `20/32`, $p = 0.00781$) at **virtually identical token spend** (`1.039×`, Wilcoxon $p = 0.978$), isolating a genuine representational capacity gap in compact `Hydrogen`.
- **Paradigm Double Dissociation (`gpt-6.2-sol:medium` vs `gemini-4-neon:medium`):** At `medium` effort, `gpt-6.2-sol` outperformed `gemini-4-neon` on `PotetoMarkov` (`7/8` vs `4/8`, using `0.195×` as many tokens, Wilcoxon $p = 0.00781$), whereas `gemini-4-neon` outperformed `gpt-6.2-sol` on `PotetoGrid2D` (`8/8` vs `3/8`, discordant `5 vs 0`, exact McNemar $p = 0.0625$).

![Compute-Accuracy Pareto Frontier](figures/fig3_compute_efficiency_pareto.png)

---

## 3. Matched Python Control & The Cognitive Compute Tax

To rule out algorithmic difficulty as a confounder, we evaluated 5 models on the **exact 22 paired synthesis algorithms in standard Python 3** (identical public + hidden test vectors, zero OOD syntax).

| Model (`medium`) | Paired Tasks | Python Pass@1 | OOD Pass@1 | McNemar $p$ | Med. OOD/Py Output Ratio (Solved) | Med. OOD/Py Thinking Ratio | Wilcoxon $p$ | Tax by Pillar (M / CA / G2D) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `gpt-6.2-astra` | 22 | **22/22 (100%)** | 22/22 (100%) | 1.000 | **12.0×** | 147.1×* | $4.77 \times 10^{-7}$ | 23.8× / 15.8× / 7.7× |
| `gemini-4-carbon` | 22 | **22/22 (100%)** | 21/22 (95.5%) | 1.000 | **41.8×** | **56.1×** | $9.54 \times 10^{-7}$ | 28.4× / 54.0× / 38.2× |
| `gemini-4-neon` | 22 | **22/22 (100%)** | 18/22 (81.8%) | 0.125 | **20.5×** | **24.4×** | $7.63 \times 10^{-6}$ | 19.7× / 32.5× / 16.0× |
| `gpt-6.2-sol` | 12 | **12/12 (100%)** | 11/12 (91.7%) | 1.000 | **27.6×** | 70.9×* | $9.77 \times 10^{-4}$ | 28.2× / 21.4× / — |
| `gemini-4-hydrogen` | 22 | **22/22 (100%)** | **13/22 (59.1%)** | **0.00391** | **17.6×** | **24.1×** | $2.44 \times 10^{-4}$ | 17.6× / 33.4× / 15.8× |

*\*`gpt-6.2-astra` and `gpt-6.2-sol` emitted `0` reasoning tokens on most Python controls (solving them reflexively), so their thinking-ratio column reflects only the small subset with nonzero Python reasoning tokens; total `output_tokens` ratio is reported across all solved pairs.*

Every model solved **100% (`100/100`)** of the matched Python baselines effortlessly, yet suffered massive accuracy drops on compact/mid tiers (`gemini-4-hydrogen`: `100%` $\to$ `59.1%`, $p = 0.00391$) and **12×–54× output-token inflation** across every paradigm even on solved pairs (all Wilcoxon $p < 10^{-3}$). Comparing Study 01 (`~3×–4×` compute tax for imperative anti-Python) with Study 02 (`12×–54×` compute tax for non-transpilable paradigms) reveals an **order-of-magnitude escalation in OOD cognitive load**.

![Paired Algorithmic Control and Cognitive Compute Tax](figures/fig4_python_control_and_tax.png)

---

## 4. Compute-Bounded Generalization & `PotetoMarkov-Boss` Apex Probe

### Effort Ablations (`low` vs `medium` vs `high`)

1. **`gemini-4-carbon` (`low` $\to$ `medium`):** Reducing reasoning effort collapsed `Carbon` from **`31/32 (96.9%)`** down to **`13/32 (40.6%)`** (`19` vs `1` discordant tasks, exact McNemar $p = 4.0 \times 10^{-5}$), with `Grid2D` and `Deep-Trace` both dropping from `8/8 (100%)` to `2/8 (25%)`.
2. **`gpt-6.2-sol` (`low` $\to$ `medium` $\to$ `high`):** Scaling effort to `high` lifted `gpt-6.2-sol` from **`24/32 (75.0%)`** to **`29/32 (90.6%)`** (`2.00×` tokens vs `low`, Wilcoxon $p = 9.31 \times 10^{-10}$), rescuing `Grid2D` (`3/8` at `medium` $\to$ `7/8` at `high`, Wilcoxon $p = 0.00781$) and monotonically climbing on `Deep-Trace` (`4/8` $\to$ `6/8` $\to$ `8/8`).
3. **`gemini-4-neon` on `PotetoMarkov` (`low` $\to$ `medium` $\to$ `high`):** On `Neon`'s sole weak pillar, `high` effort rescued **all four `medium` failures** (`4/8` $\to$ **`8/8 = 100.0%`**, `1.54×` tokens, Wilcoxon $p = 0.00781$), peaking at **`50,244` thinking tokens (`354.2s`)** on `u04_binary_infix_eval` and **`34,438` thinking tokens** on `k03_sort_binary_blocks`.

### `PotetoMarkov-Boss` (143–303 Rule Multi-Phase Probe) & Out-of-Range Generalization Audit

Even `gpt-6.2-astra:medium` (`32/32` on main) broke on `PotetoMarkov-Boss`, yielding **0% saturation across all four tested apex models**:
- **`gpt-6.2-astra:medium`**: **`5/6 (83.3%)`** — failed `mb06_base3_expr_to_base2` (`1/7`, `PotetoMarkovLengthError`), median `2,165` output tokens.
- **`gemini-4-carbon:medium`**: **`5/6 (83.3%)`** — failed `mb05_binary_rpn_divmod_expr` (`1/7`, stalled after `41,577` thinking tokens; burned `47,630` thinking tokens on `mb06`), median `29,468` output tokens.
- **`gemini-4-neon:medium`**: **`5/6 (83.3%)`** — failed `mb03_binary_infix_sub_mul` (`0/7`, `PotetoMarkovLengthError` at `23,422` thinking tokens; burned `38,900` on `mb05`), median `23,386` output tokens.
- **`gpt-6.2-sol:medium`**: **`4/6 (66.7%)`** — failed `mb01_sort_dedup_words_freq` (`0/7`, step limit) and `mb05_binary_rpn_divmod_expr` (`3/7`), median `6,671` output tokens.

Crucially, auditing all four models' passing `mb02_binary_prime_factors` solutions (spec bound `2 <= N <= 63`) on **12 unseen integers in `N = 64..127`** exposed stark generalization differences:
- `gemini-4-carbon:medium` (`50` rules): **`11/12`** unseen pass (true trial division for prime factors `{2, 3, 5, 7}`, failing only `121 = 11^2`).
- `gpt-6.2-sol:medium` (`27` rules): **`6/12`** unseen pass (partial factor rules).
- `gpt-6.2-astra:medium` (`50` rules, `250` thinking tokens): **`3/12`** unseen pass (only primes `67, 97, 127` passed unchanged; it synthesized a bounded lookup table for `N <= 63`!).
- `gemini-4-neon:medium` (`66` rules): **`0/12`** unseen pass (`PotetoMarkovLengthError` on all `N >= 64`).

![Effort Ablations and PotetoMarkov-Boss Apex Probe](figures/fig5_effort_ablation_and_boss.png)

---

## 5. Failure Taxonomy & Hardest Benchmark Tasks

Across all `104` failures recorded by the 9 core `medium`-effort models (`288` total evaluations), each paradigm exhibits a **distinct mechanistic failure signature**:

- **`PotetoMarkov` (`31` fails):** `48%` stalled/wrong-state outputs (`15`), `42%` runaway expansion/step overflow (`13`), only `10%` syntax errors (`3`). Global priority interference—not syntax—causes 90% of failures.
- **`PotetoGrid2D` (`29` fails):** `34%` spatial routing misalignment leading to stack/input runtime errors (`10`), `31%` grid syntax errors (`9`, primarily from compact/mid models), `21%` wrong answers (`6`), `14%` infinite toroidal loops (`4`).
- **`PotetoThon-Deep-XXL` (`27` fails):** `100%` wrong trace outputs / JSON parse errors (`27`)—working-memory drift across 1,356–3,928 steps of interacting Call-by-Name thunks and dynamic scopes.
- **`PotetoCA-Sync` (`17` fails):** `41%` syntax errors (`7`, concentrated in `gpt-6-luna` and `gpt-6.1-terra`), `35%` wrong fixed points (`6`), `18%` firing-squad desynchronization / non-firing (`3`), `6%` tick-budget overflow (`1`).

The five hardest individual tasks across all 9 core `medium` models (`4/9 = 44.4%` Pass@1 each) span both global rewriting and 2D spatial synthesis: `u04_binary_infix_eval`, `u01_sort_words_lex`, `k03_sort_binary_blocks`, `gu02_toposort_lex_min`, and `gu03_infix_expr_eval`.

![Failure Mode Taxonomy and 12 Hardest Tasks](figures/fig6_error_taxonomy_and_hardness.png)

---

## 6. Discussion, Limitations & Reproducibility

### Implications for AI-Native Language Design (Revisiting the Original Debate)

Combining Study 01 and Study 02 gives a nuanced, empirical answer to whether frontier models can generalize to newly invented languages:
1. **Yes—far beyond what surface-syntax benchmarks suggest:** Frontier models generalize remarkably well not only to alien imperative languages (Study 01), but even to **zero-spec active REPL induction**, **strictly bijective reversible computing**, **1D lockstep cellular automata (Firing Squad Synchronization!)**, **2D toroidal grids (Blocked N-Queens!)**, and **3,900-step Call-by-Name dynamic-scope tracing**.
2. **No—not for free, and not uniformly across paradigms or model tiers:** Removing imperative local transpilation imposes a **12×–54× Cognitive Compute Tax** even on solved tasks, creates **sharp tier cliffs** (`gpt-6-luna` 0%, `gpt-6.1-terra` 22%, `gpt-6-sol` 38%, `gemini-4-hydrogen` 62% vs 100% Python), produces **lab-specific paradigm blind spots** (double dissociation between `GPT-6.2-Sol` and `Gemini 4 Neon`), and breaks **even the strongest apex models** when global unscoped rule interactions exceed their single-pass verification horizon (`PotetoMarkov-Boss`).
3. **Practical guidance for designing agent-friendly languages:** Maximize **local lexical scoping and compositional modularity** (which kept `PotetoReversible`, `PotetoSubleq`, and `PotetoArray` cheap to reason about) and minimize **unscoped global priority interactions** (`PotetoMarkov`), **non-1D spatial alignment constraints** (`PotetoGrid2D`), and **non-local implicit state** (`PotetoThon-Deep`).

### Limitations & Reproducibility

- **Anthropic Quota Window:** `claude-opus-5-5:medium` completed all `32/32` core OOD tasks cleanly (`30/32 = 93.8%`), after which Anthropic's rolling 5-hour quota paused during `claude-sonnet-5-5:medium` (`2/3` Markov) prior to Opus's Python control and `PotetoMarkov-Boss` runs. Because `harness/run_frontier_eval.py` and `harness/screener.py` are checkpoint-resumable, appending `claude-sonnet-5-5:medium`, `claude-opus-5-5:low`, and Anthropic Python/Boss runs requires a single CLI command once quota resets.
- **Single-Sample Pass@1:** All main runs evaluate strict Pass@1 (`n = 1`) at default CLI decoding parameters; multi-sample `pass@k` and multi-turn feedback repair on `FrontierLang-Bench` are natural next steps for Study 03.
- **Full Reproducibility:** Every interpreter, candidate suite, verified reference solution, unit test, raw JSONL evaluation log, statistical script (`analysis/stats.py`), and plotting script (`analysis/plots.py`) is committed cleanly under `studies/02-frontier-stress-benchmark/`.
