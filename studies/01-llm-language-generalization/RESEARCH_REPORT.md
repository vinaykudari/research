# Alien Syntax Beats Anti-Python: Out-of-Distribution Generalization vs. Pretraining Prior Interference in Frontier LLMs

**Date:** December 9, 2026  
**Study Directory:** [`studies/01-llm-language-generalization`](.)  
**Scope:** 1,874 controlled LLM evaluations (1,873 valid completions, 0 tool calls) across 10 models from Google, Anthropic, and OpenAI; 3 full languages + 2 surgical ablation dialects; 38 verified tasks (296 public + hidden test cases); 6 experimental suites.

---

## Abstract & Executive Summary

A central debate in AI-native software engineering asks whether engineers can invent bespoke programming languages designed specifically to constrain and amplify AI agents—or whether out-of-distribution (OOD) languages inevitably degrade LLM performance due to zero pretraining representation. To rigorously disentangle **pure OOD language acquisition** from **negative transfer (proactive interference from pretraining priors)**, we invent, implement, and unit-test two clean, Turing-complete programming languages:

1. **`PotetoLang`** (*Orthogonal OOD Alien Language*): Zero infix operators, value-first rightward assignment with enforced mutability (`=>`, `=>>`, `:=>`), `|` separators, `~` statement terminators, `<< >>` blocks, curly-brace lists `{1 | 2}`, strict boolean typing (`yay`/`nay`), guard branching (`when`), explicit `call`/`yield`, and 1-based indexing—structurally distant from all mainstream languages.
2. **`PotetoThon`** (*Adversarial Anti-Python*): Visually identical to Python (`def`, indentation, `if`/`elif`/`else`, `while`, `for`, `[]`, `{}`), but governed by **7 orthogonal, non-canceling semantic and syntactic inversions** (`P1`: 1-based inclusive indexing/slicing/`range`; `P2`: falsy-triggered `if`/`elif`/`while`; `P3`: left-to-right `expr = target` assignment; `P4`: swapped `/`↔`//` and `%`↔`**`; `P5`: front-inserting `.append`/`.pop` and descending `sorted`; `P6`: reverse `for` iteration; `P7`: reversed sequence `+` concatenation), plus two surgical sub-dialects (`SyntaxOnly` and `SemanticsOnly`).

Evaluating **10 models across 3 frontier labs** (**Google Gemini 4**: `Neon`, `Carbon`, `Hydrogen`; **Anthropic Claude 5.5**: `Opus 5.5`, `Sonnet 5.5`; **OpenAI GPT-6/5.6**: `GPT-6.2-Sol`, `GPT-6.1-Terra`, `GPT-6-Sol`, `GPT-6-Luna`, `GPT-5.6-Luna`) on **PotetoBench-30** (30 stratified tasks across 3 tiers) and an 8-task **Tier-4 long-horizon multi-function stress test** yields six statistically decisive findings:

> [!IMPORTANT]
> **Headline Verdict:** Both sides of the AI-native language debate capture half of a deeper cognitive law. Frontier LLMs *do* generalize remarkably well out-of-distribution to an alien, never-seen language (`PotetoLang`: **89.7%** overall; **100.0%** across 7 of 10 models). However, **surface familiarity with altered semantics (`PotetoThon`) is strictly harder, more error-prone, and computationally costlier than a completely alien language**—inducing a measurable **"LLM Stroop Effect"** across accuracy, deliberation compute, and agentic error recovery.

| Key Finding | Primary Metric | Statistical Evidence |
| :--- | :--- | :--- |
| **1. OOD Generalization Has a Sharp Capability Threshold** | `Python`: **99.3%** vs. `PotetoLang`: **89.7%** (7/10 models at **100%**, compact `Luna` models drop to **33–67%**) | Exact McNemar $p = 2.98 \times 10^{-8}$; GEE flagship vs. compact OR $= 68.3$ ($p = 6.14 \times 10^{-15}$) |
| **2. Proactive Interference Strictly Dominates Alien Syntax** | `PotetoLang`: **89.7%** (`269/300`) vs. `PotetoThon`: **77.7%** (`233/300`); **0 of 10 models** beat `PotetoLang` on `PotetoThon` | Exact McNemar $p = 1.49 \times 10^{-9}$ ($38$ vs. $2$ discordant pairs, Cohen's $g = +0.45$); Cochran's $Q = 93.56, p < 10^{-20}$ |
| **3. Massive Hidden Cognitive Compute Tax on Solved Tasks** | Restricted to $N = 231$ pairs passing **all 3** languages: `PotetoThon` uses **4.15×** Python tokens and **3.26×** `PotetoLang` tokens/char (`1.77` vs. `0.54`) | Paired Wilcoxon $p = 6.33 \times 10^{-39}$ (vs. Python), $p = 4.46 \times 10^{-34}$ (tok/char vs. `PotetoLang`) |
| **4. Compiler Feedback Rescues Alien Syntax 2.3× Better Than Prior Interference** | ≤2 turns of public-test feedback recover **74.2%** (`23/31`) of `PotetoLang` failures vs. **32.2%** (`19/59`) on `PotetoThon` (0 hidden-test overfitting) | Fisher exact OR $= 6.05$, $p = 0.00030$; `GPT-6-Luna` recovers `33% → 73%` on `PotetoLang` vs. **`0% → 0%`** on `PotetoThon` |
| **5. Silent Semantic Inversions Drive the Compute Tax ("Syntactic Speed-Bump")** | On Gemini 4 ($N=60$/dialect): `SemanticsOnly` (5 rules, Python syntax) costs **2,648.5** thinking tokens—**2.08×** `SyntaxOnly` (`1,273`) and **1.41×** `PotetoLang` (`1,884`) | Paired Wilcoxon $p = 1.71 \times 10^{-11}$ (vs. `SyntaxOnly`), $p = 1.94 \times 10^{-7}$ (vs. `PotetoLang`), $p = 0.71$ (vs. all 7 rules `Full`) |
| **6. Multi-Function Scale & Few-Shot Relief** | Tier-4 ~100-line systems tasks (Exp 6, $N=24$/lang): `100%` pass on Gemini 4, yet `PotetoThon` costs **4.25×** Python thinking tokens & **1.92×** `PotetoLang` tok/char; 3-shot examples cut thinking tokens **-17.6%** (`PL`) / **-11.3%** (`PT`) | Exp 6 Wilcoxon $W = 0.0, p = 1.19 \times 10^{-7}$; Exp 2 Wilcoxon $p = 9.78 \times 10^{-6}$ (`PL`), $p = 2.09 \times 10^{-5}$ (`PT`) |

---

## 1. Motivation & Experimental Paradigm

When designing a programming language for AI agents, two opposing cognitive mechanisms govern performance:

1. **In-Context Formal Rule Acquisition (OOD Distance):** Learning brand-new grammar, lexical tokens, type rules, and control-flow structures purely from an in-context specification with zero prior examples in pretraining weights.
2. **Proactive Interference / Negative Transfer (The "LLM Stroop Effect"):** Inhibiting deeply ingrained statistical habits from high-frequency pretraining corpora (such as Python's `target = expr`, 0-based indexing, truthy `if`, forward `for`, and `.append()`) when surface syntax closely mimics a familiar language.

If we only evaluate a single novel language, these two effects are confounded. By contrasting **`Python`** (in-distribution control) against **`PotetoLang`** (maximally distant OOD syntax & lexicon, zero deceptive traps) and **`PotetoThon`** (Python-identical surface with 7 inverted rules), plus isolating syntactic vs. semantic inversions inside `PotetoThon`, we cleanly separate **in-context rule learning** from **prior suppression**.

---

## 2. Language Specifications & Benchmark Engineering

### 2.1 Structural Comparison of the Three Languages

| Dimension | Python 3 (Control) | `PotetoLang` (OOD Alien) | `PotetoThon` (Anti-Python) |
| :--- | :--- | :--- | :--- |
| **Block Structure** | Indentation + `:` | Explicit `<< ... >>` | Indentation + `:` (Python-identical) |
| **Statement End & Arg Sep** | Newline, `,` | `~` terminator, `\|` separator | Newline, `,` |
| **Variable Assignment** | `x = expr` | `expr => x ~` (const), `=>>` (mut), `:=>` (reassign) | **`expr = x`** (left-to-right, no `+=`) **(P3)** |
| **Operators** | Infix `+`, `//`, `%`, `**` | **Zero infix**; prefix `add[a \| b]`, `div`, `rem`, `pow` | **`/`=floor, `//`=float, `%`=pow, `**`=mod** **(P4)** |
| **Indexing / Slice / `range`** | 0-based, exclusive end | **1-based**, inclusive `slice` & `range` | **1-based**, inclusive `s[a:b]` & `range` **(P1)** |
| **Conditionals & Loops** | Truthy `if`/`while`; forward `for` | Strict bool (`yay`/`nay`); `when`, `spin`, `walk xs => x` | **Falsy `if`/`elif`/`while` (P2); reverse `for` (P6)** |
| **Collections & Concat** | `[1, 2]`, `.append()` back, `sorted()` asc, `a+b` forward | `{1 \| 2}`, `%{k => v}`, `push`, `sort` asc, `glue` | **`.append()`/`.pop()` front, `sorted()` desc (P5); `a+b` reversed (P7)** |
| **Functions** | `def f(a, b):`, `f(x, y)`, `return` | `craft f [a \| b] << >>`, **`call f[x \| y]`**, `yield` | `def f(a, b):`, `f(x, y)`, `return` |

Every rule in `PotetoThon` (`P1`–`P7`) was audited for **zero double-negation cancellation** (e.g., comparison operators `<`, `==`, `and`, `or`, `not` retain standard mathematical truth values so slipping on `P2` cannot accidentally cancel with inverted comparisons).

### 2.2 Side-by-Side Example (`t01_collatz_steps`)

```python
# Python 3 (Baseline Control)
def solve(n):
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps = steps + 1
    return steps
```

```text
;; PotetoLang (Orthogonal OOD Alien)
craft solve [n] <<
    n =>> cur ~
    0 =>> steps ~
    spin [neq[cur | 1]] <<
        when <<
            eq[rem[cur | 2] | 0] ? <<
                div[cur | 2] :=> cur ~
            >>
            _ ? <<
                add[mul[3 | cur] | 1] :=> cur ~
            >>
        >>
        add[steps | 1] :=> steps ~
    >>
    yield steps ~
>>
```

```python
# PotetoThon (Adversarial Anti-Python: P2, P3, P4 active)
def solve(n):
    0 = steps
    while n == 1:          # P2: loops while falsy (until n == 1)
        if n ** 2 != 0:    # P2 + P4: ** is modulo; runs when even
            n / 2 = n      # P3 + P4: / is floor div; value -> target
        else:
            3 * n + 1 = n
        steps + 1 = steps
    return steps
```

### 2.3 Interpreters, Benchmark Suites, and Verification Rigor

- **Interpreters & Unit Tests:** Both custom interpreters ([`potetolang.py`](languages/potetolang.py) and [`potetothon.py`](languages/potetothon.py) supporting `full`, `syntax_only`, and `semantics_only` modes) implement full lexers, recursive-descent parsers, strict bool-aware equality (`True != 1`), step budgets (`300,000` steps), recursion limits (`500`), and deep-copied test inputs. Unit tests pass **78/78** for `PotetoLang` ([`test_potetolang.py`](tests/test_potetolang.py)) and **89/89** for `PotetoThon` + sandboxed [`python_runner.py`](languages/python_runner.py) ([`test_potetothon.py`](tests/test_potetothon.py)).
- **PotetoBench-30 & Tier-4 Stress Suite:** [`tasks.py`](benchmark/tasks.py) defines 30 deterministic tasks across **Tier 1 (Fundamentals, 10)**, **Tier 2 (Data Structures & Algorithms, 10)**, and **Tier 3 (Algorithmic Reasoning & DP/Graphs, 10)**—each with **2 public** and **6 hidden** test cases (240 tests total). All **90/90 reference solutions** (30 Python + 30 `PotetoLang` + 30 `PotetoThon`) pass **720/720** test executions ([`test_tasks_reference.py`](tests/test_tasks_reference.py)). [`tasks_tier4.py`](benchmark/tasks_tier4.py) adds **8 multi-function systems tasks** (recursive-descent arithmetic parser, LRU cache, Dijkstra, lexicographic topological sort, glob wildcard DP, full text justification, stateful mini-interpreter, Conway's Game of Life; 56 verified tests).
- **Zero-Tool Experimental Purity:** Every LLM evaluation ran inside an isolated empty sandbox directory (`/tmp/poteto_eval_sandbox`) with explicit zero-tool directives and programmatic telemetry auditing (`num_turns == 1` on `agy`; only `agent_message`/`reasoning` NDJSON items on `codex`). Across all **1,874 model evaluations**, `used_tools = 0` (**100.0% zero-tool purity**) and API completion rate was **99.95%** (`1,873/1,874`, with 0 API errors across Exp 1, 2, 3, 5, and 6).

---

## 3. Experiment 1: Cross-Model Generalization Benchmark ($N = 900$)

All 10 models across Google, Anthropic, and OpenAI were evaluated at `medium` reasoning effort on all 30 tasks × 3 languages (`spec_only`, 0 worked examples, single turn).

![Experiment 1 Main Comparison](results/figures/fig1_main_comparison.png)

### 3.1 Per-Model Accuracy & Compute Telemetry Table

| Lab | Model | Tier | Python Pass@1 (95% CI) | `PotetoLang` Pass@1 (95% CI) | `PotetoThon` Pass@1 (95% CI) | Δ (PL − PT) | Med Out Tok (Py / PL / PT) | Med Tok/Char (Py / PL / PT) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Google** | Gemini 4 Neon | Flagship | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | `0.0 pp` | `626 / 2394 / 3078` | `2.51 / 4.51 / 9.61` |
| **Google** | Gemini 4 Carbon | Mid | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | `0.0 pp` | `454 / 2122 / 2909` | `1.51 / 3.39 / 9.39` |
| **Google** | Gemini 4 Hydrogen | Compact | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | `0.0 pp` | `590 / 1848 / 2194` | `2.31 / 3.63 / 6.81` |
| **Anthropic** | Claude Opus 5.5 | Flagship | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | **90.0%** `[74.4, 96.5]` | **`+10.0 pp`** | `126 / 268 / 422` | `0.43 / 0.49 / 1.15` |
| **Anthropic** | Claude Sonnet 5.5 | Mid | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | **83.3%** `[66.4, 92.7]` | **`+16.7 pp`** | `122 / 296 / 705` | `0.43 / 0.48 / 2.20` |
| **OpenAI** | GPT-6.2-Sol | Flagship | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | `0.0 pp` | `84 / 168 / 123` | `0.30 / 0.32 / 0.38` |
| **OpenAI** | GPT-6.1-Terra | Mid | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | **100.0%** `[88.6, 100]` | `0.0 pp` | `72 / 162 / 120` | `0.31 / 0.30 / 0.36` |
| **OpenAI** | GPT-6-Sol | Mid | **100.0%** `[88.6, 100]` | **96.7%** `[83.3, 99.4]` | **93.3%** `[78.7, 98.2]` | **`+3.3 pp`** | `78 / 310 / 324` | `0.32 / 0.59 / 0.95` |
| **OpenAI** | GPT-5.6-Luna | Compact | **96.7%** `[83.3, 99.4]` | **66.7%** `[48.8, 80.8]` | **10.0%** `[3.5, 25.6]` | **`+56.7 pp`** | `98 / 668 / 616` | `0.33 / 0.94 / 1.48` |
| **OpenAI** | GPT-6-Luna | Compact | **96.7%** `[83.3, 99.4]` | **33.3%** `[19.2, 51.2]` | **0.0%** `[0.0, 11.4]` | **`+33.3 pp`** | `79 / 206 / 106` | `0.31 / 0.32 / 0.28` |
| **OVERALL** | **All 10 Models ($N = 300$/lang)** | — | **99.3%** `[97.6, 99.8]` | **89.7%** `[85.7, 92.6]` | **77.7%** `[72.6, 82.0]` | **`+12.0 pp`** | `124 / 350 / 494` | `0.41 / 0.54 / 1.34` |

*(Note: Anthropic folds internal extended thinking into `output_tokens` while reporting `thinking_tokens=0`; OpenAI's Codex CLI exposes `reasoning_output_tokens` on `GPT-6-Sol` and `GPT-5.6-Luna` but reports `0` on `GPT-6.2-Sol`/`GPT-6.1-Terra`/`GPT-6-Luna` even when latency doubles—e.g., `GPT-6-Luna` median latency doubles from `18.2s` on Python to `37.0s` on `PotetoThon`.)*

### 3.2 Hypothesis Tests & Clustered Regression

1. **Omnibus Repeated-Measures Effect:** Cochran's $Q$ across `(Python, PotetoLang, PotetoThon)` ($N = 300$ paired blocks) yields **$Q = 93.56, \text{df} = 2, p < 10^{-20}$**.
2. **Paired Exact McNemar Tests ($N = 300$ pairs):**
   - `Python` vs. `PotetoLang`: `99.3%` vs. `89.7%` ($30$ Python-only passes vs. $1$ `PotetoLang`-only pass; **$p = 2.98 \times 10^{-8}$**, Cohen's $g = +0.47$).
   - `Python` vs. `PotetoThon`: `99.3%` vs. `77.7%` ($65$ vs. $0$ discordant pairs; **$p = 5.42 \times 10^{-20}$**, Cohen's $g = +0.50$).
   - **`PotetoLang` vs. `PotetoThon`**: `89.7%` vs. `77.7%` (**$38$ `PotetoLang`-only passes vs. only $2$ `PotetoThon`-only passes; exact two-sided $p = 1.49 \times 10^{-9}$, Cohen's $g = +0.45$**).
3. **Per-Model Exact McNemar (with Benjamini-Hochberg FDR across 10 models):**
   - `GPT-5.6-Luna`: `66.7%` vs. `10.0%` ($18$ vs. $1$, $p = 7.63 \times 10^{-5}$, **$q_{\text{BH}} = 0.00076$**).
   - `GPT-6-Luna`: `33.3%` vs. `0.0%` ($10$ vs. $0$, $p = 0.00195$, **$q_{\text{BH}} = 0.0098$**).
   - `Claude Sonnet 5.5`: `100.0%` vs. `83.3%` ($5$ vs. $0$, $p = 0.0625$, $g = +0.50$); `Claude Opus 5.5`: `100.0%` vs. `90.0%` ($3$ vs. $0$, $p = 0.25$, $g = +0.50$). Combined Anthropic Claude 5.5 ($N = 60$): **`100.0%` vs. `86.7%`** ($8$ vs. $0$ discordant pairs, exact McNemar **$p = 0.0078$**!).
4. **Task-Clustered GEE Logistic Regression** (`passed ~ language + task_tier + model_tier`, exchangeable correlation within `task_id`, $N = 900$):
   - `PotetoLang` vs. `Python`: $\beta = -3.08$ ($\text{OR} = 0.046$, robust $\text{SE} = 1.02$, $z = -3.03$, **$p = 0.0025$**).
   - `PotetoThon` vs. `Python`: $\beta = -4.45$ ($\text{OR} = 0.012$, robust $\text{SE} = 0.98$, $z = -4.53$, **$p = 6.03 \times 10^{-6}$**).
   - Model Tier (`mid` vs. `compact`): $\beta = +3.51$ ($\text{OR} = 33.5$, $z = +11.77$, **$p = 5.69 \times 10^{-32}$**); (`flagship` vs. `compact`): $\beta = +4.22$ ($\text{OR} = 68.3$, $z = +7.80$, **$p = 6.14 \times 10^{-15}$**).
   - Task Difficulty Tier (`Tier 2` vs. `Tier 1`: $p = 0.68$; `Tier 3` vs. `Tier 1`: $p = 0.99$): **Strikingly, language interference is nearly flat across task difficulty tiers** (`PotetoThon`: `79% / 76% / 78%`; `PotetoLang`: `89% / 92% / 88%`), proving that failures stem from **per-line rule interference**, not algorithmic difficulty!

![Difficulty Tier and Interference Scatter](results/figures/fig2_difficulty_and_interference.png)

---

## 4. Failure Taxonomy & Qualitative Case Studies

Automated classification across all 900 Exp 1 trials exposes two sharply different failure signatures:

![Error Taxonomy and Root Cause Attribution](results/figures/fig3_error_taxonomy.png)

- **`PotetoThon` Failures (`67/300` = 22.3%):** Overwhelmingly **Syntax Errors (`56/67` = 83.6%)**, with **`57/67` (85.1%)** caused by **`P3_PYTHON_ASSIGN_ORDER`**—models writing standard Python `target = expr` assignments! Even frontier Anthropic models suffer **isolated single-line muscle-memory lapses** on hyper-frequent Python idioms (`res = []`, `n = len(s)`) in the middle of otherwise flawless `PotetoThon` programs. The remaining failures are silent semantic slips (`P6_REVERSE_FOR_SLIP`: 3, `P2_INVERTED_BRANCH_SLIP`: 1, `P1_ZERO_OR_NEG_INDEX`: 1, general logic: 5).
- **`PotetoLang` Failures (`31/300` = 10.3%):** More evenly distributed across minor syntax omissions (**`MISSING_TILDE`**: `12/31`), algorithmic/logic slips (`12/31`), same-block variable redeclaration (**`REDECLARE_ERROR`**: `4/31`—violating PotetoLang's intentional language constraint), and 0-based bounds slips (**`ZERO_BASED_BOUNDS_ERROR`**: `3/31`). Remarkably, **zero models leaked infix `+`/`-`/`*` operators or comma separators** once in `PotetoLang` mode!

### Concrete Failure Case Studies (Verbatim Model Outputs)

1. **Claude Opus 5.5 — Single-Line Python Reflex (`t29_longest_palindrome_substr`, `PotetoThon`):**
   Opus wrote 18 of 19 assignments in perfect left-to-right `PotetoThon` order (`l = lo`, `lo - 1 = lo`, `len(s) = n`, `1 = beststart`), correctly inverted `while`/`if`/`for`, and still tripped on one deeply habitual Python line:
   ```python
   def expand(s, n, l, r):
       l = lo                                          # ✓ Correct P3
       r = hi                                          # ✓ Correct P3
       while not (lo >= 1 and hi <= n and s[lo] == s[hi]):
           lo - 1 = lo                                 # ✓ Correct P3
           hi + 1 = hi                                 # ✓ Correct P3
       res = []                                        # ✗ Single-line Python muscle-memory slip!
   ```
2. **Claude Sonnet 5.5 — Hyper-Frequent Idiom Slip (`t09_run_length_encode`, `PotetoThon`):**
   Sonnet nailed inverted `if n:`, 1-based `s[1]`, reversed `for i in reversed(range(2, n)):`, and **doubly reversed string concatenation** (`str(cnt) + cur = piece`; `piece + out = out`)—yet wrote `n = len(s)` on line 2 (`PTParseError: P3_ASSIGN_ORDER`), the single most frequent line in competitive Python!
3. **Claude Opus 5.5 — Silent Semantic Slip (`t18_kadane_max_subarray`, `PotetoThon`, 6/8 tests passed):**
   Opus omitted `reversed(...)` in `for i in range(2, len(nums)):`, causing Kadane's algorithm to initialize with `nums[1]` and then sweep backwards from `nums[n]` down to `nums[2]`! It passed 6 of 8 tests (including standard LeetCode examples) before failing on `[2, -10, 3, 4, -2, 5]` (returning `12` instead of `10` by bridging the ends).
4. **GPT-6-Luna — Rule Over-Generalization (`t02_fizzbuzz_list`, `PotetoThon`):**
   Alongside slipping on `result = []` and failing to invert `if`, `GPT-6-Luna` cross-contaminated Rule `P3` onto method calls, hallucinating `"FizzBuzz" = result.push` instead of `result.push("FizzBuzz")`.

---

## 5. The Hidden Cognitive Compute Tax & Mechanistic Code Analysis

Even when frontier models achieve **100% accuracy**, measuring accuracy alone hides an enormous computational penalty paid to suppress pretraining priors. Restricting strictly to the **$N = 231$ paired `(model, task)` trials where the exact same model passed ALL THREE languages**:

![Hidden Cognitive Compute Tax](results/figures/fig7_cognitive_compute_tax.png)

| Compute Metric ($N = 231$ All-3-Passing Pairs) | Python | `PotetoLang` | `PotetoThon` | `PotetoThon / Python` | `PotetoThon / PotetoLang` | Paired Wilcoxon $p$ (`PT vs PL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Median Output+Thinking Tokens** | `150.0` | `374.0` | **`622.0`** | **4.15×** ($p = 6.3 \times 10^{-39}$) | **1.66×** | **$1.60 \times 10^{-12}$** |
| **Median Tokens per Code Char** | `0.46` | `0.54` | **`1.77`** | **3.87×** ($p = 2.4 \times 10^{-34}$) | **3.26×** | **$4.46 \times 10^{-34}$** |
| **Mean Wall-Clock Latency (s)** | `7.50s` (med) | `11.62s` (med) | **`11.70s`** (med; mean `2.00×` Py) | **2.00×** mean ($p = 4.6 \times 10^{-32}$) | **1.22×** mean | **$3.77 \times 10^{-9}$** |

Look closely at the per-model contrast between **`PotetoLang`** and **`PotetoThon`** on tokens per character of emitted code:
- **Anthropic Claude Sonnet 5.5**: `0.43` (Python) → `0.48` (`PotetoLang`, barely **1.12×**!) → **`2.20` (`PotetoThon`, 5.1× Python and 4.6× `PotetoLang`!)**, while still dropping to `83.3%` accuracy.
- **Anthropic Claude Opus 5.5**: `0.43` (Python) → `0.49` (`PotetoLang`, **1.14×**) → **`1.15` (`PotetoThon`, 2.7× Python and 2.3× `PotetoLang`)**.
- **Google Gemini 4 (`Neon` / `Carbon` / `Hydrogen`)**: Across all three tiers, `PotetoThon` consumes **`6.81–9.61` tokens/char** (`1.9×–2.8×` higher than `PotetoLang`'s `3.39–4.51` and `2.9×–6.2×` higher than Python's `1.51–2.51`).

### Mechanistic Check: Native Predicate Inversion vs. Macro-Wrapping

Did frontier models "cheat" Rule `P2` by mechanically wrapping every Python condition in `if not (...)`? Analyzing all 300 `PotetoThon` programs in Exp 1 ([`mechanistic_summary.json`](results/mechanistic_summary.json)) **falsifies** the trivial macro-hack hypothesis:
- Passing programs wrapped only **`12.1%`** of `if`/`elif`/`while` conditions in `not (...)` vs. **`11.1%`** for failing programs (Mann-Whitney $p = 0.67$, Fisher OR $= 0.79, p = 0.57$; `Gemini 4 Neon` used `not` wrapping on only **5.3%** of conditionals!).
- Instead, frontier models performed **genuine native relational predicate inversion** (`==` ↔ `!=`, `<` ↔ `>=`, `<=` ↔ `>`) on **~88%** of all conditionals, and selectively used `reversed(...)` on `49–61%` of `for` loops (frequently exploiting native reverse `for` natively on order-insensitive loops or backward traversals!).

---

## 6. Ablation Studies (Experiments 2–6)

### 6.1 Experiment 2: In-Context Few-Shot Scaling (`0-Shot Spec` vs. `3-Shot Worked Examples`, $N = 180$)

Evaluating all three Google Gemini 4 tiers (`Neon`, `Carbon`, `Hydrogen`) with 3 strictly disjoint worked examples (`factorial`, `filter_even_squares`, `char_freq_top`) shows that even at a 100% accuracy ceiling, **in-context examples significantly reduce internal deliberation compute and wall-clock latency**:

- **`PotetoLang` ($N = 90$ pairs):** Median thinking tokens drop **`-17.6%`** (`1,865.5 → 1,537.5`, paired Wilcoxon **$p = 9.78 \times 10^{-6}$**); median latency drops `16.5s → 13.8s` (**$p = 5.88 \times 10^{-5}$**). Strongest effect on `Gemini 4 Carbon`: `1,865.5 → 1,363.5` (`-26.9%`, $p = 0.00038$).
- **`PotetoThon` ($N = 90$ pairs):** Median thinking tokens drop **`-11.3%`** (`2,632.0 → 2,333.5`, paired Wilcoxon **$p = 2.09 \times 10^{-5}$**); median latency drops `21.3s → 17.8s` (**$p = 0.013$**).
- Notice the asymmetry: 3-shot demonstrations save more relative thinking compute on **unfamiliar OOD syntax (`-17.6%`)** than on **entrenched prior suppression (`-11.3%`)**.

### 6.2 Experiment 3: Test-Time Reasoning Effort Scaling (`Low` / `Medium` / `High`, $N = 720$)

![Few-Shot and Reasoning Effort Ablations](results/figures/fig4_fewshot_and_effort.png)

Across all three Gemini 4 models (`low` on all 3 languages; `medium` & `high` on both novel languages), every configuration maintained **`100.0%` (`90/90`)** accuracy while scaling thinking compute sharply—with the **`PotetoThon` > `PotetoLang` > `Python` tax invariant across every effort tier**:
- **`Low` Effort:** `Python` `213` → `PotetoLang` `594` (**2.79×**) → `PotetoThon` **`923`** (**4.33×** Python, **1.55×** `PotetoLang`).
- **`Medium` Effort:** `Python` `452` → `PotetoLang` `1,866` (**4.13×**) → `PotetoThon` **`2,632`** (**5.82×** Python, **1.41×** `PotetoLang`).
- **`High` Effort:** `PotetoLang` `3,795` → `PotetoThon` **`5,608`** (**1.48×** `PotetoLang`; `Gemini 4 Carbon (high)` averaged **`10,637`** thinking tokens per `PotetoThon` problem!).
- **Single-Pass Surprise (`Gemini 4 Carbon` at `low` effort):** Remarkably, `Gemini 4 Carbon (low)` solved **30/30 `PotetoLang`** and **30/30 `PotetoThon`** with **0 thinking tokens** (`135.7` mean output tokens, ~5–7s latency on Tier-3 Edit Distance, Spiral Matrix, and Longest Palindromic Substring)—demonstrating that frontier weights can execute inverted in-context semantics in a single forward pass without explicit CoT scratchpads, whereas our `low`-effort pilot probe on `Claude Opus 5.5` (`t29_longest_palindrome_substr`) showed Opus passing `PotetoLang` (`8/8`) while failing `PotetoThon` (`1/8`) when thinking compute was constrained.

### 6.3 Experiment 4: Closed-Loop Compiler & Public-Test Feedback (`Turn 1 → Turn 2 → Turn 3`, $N = 90$ Failure Chains)

Directly testing the agentic language-design thesis—where an agent receives deterministic interpreter/compiler errors and public sample test failures (never seeing the 6 hidden tests!) across up to 2 repair turns—uncovered one of the study's sharpest asymmetries:

![Closed-Loop Feedback Recovery](results/figures/fig5_feedback_recovery.png)

| Model | Language | Turn 1 Pass | Turn 2 Pass | Turn 3 Pass | Turn-1 Failures Recovered | Recovery Rate | Public-Only Overfit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-5.6-Luna** | `PotetoLang` | `66.7%` (`20/30`) | `93.3%` (`28/30`) | **`100.0%` (`30/30`)** | `10 / 10` | **100.0%** | `0` |
| **GPT-5.6-Luna** | `PotetoThon` | `10.0%` (`3/30`) | `40.0%` (`12/30`) | **`66.7%` (`20/30`)** | `17 / 27` | **63.0%** | `0` |
| **GPT-6-Luna** | `PotetoLang` | `33.3%` (`10/30`) | `63.3%` (`19/30`) | **`73.3%` (`22/30`)** | `12 / 20` | **60.0%** | `0` |
| **GPT-6-Luna** | `PotetoThon` | `0.0%` (`0/30`) | `0.0%` (`0/30`) | **`0.0%` (`0/30`)** | `0 / 30` | **0.0%** | `0` |
| **GPT-6-Sol** | `PotetoLang` | `96.7%` (`29/30`) | `100.0%` (`30/30`) | **`100.0%` (`30/30`)** | `1 / 1` | **100.0%** | `0` |
| **GPT-6-Sol** | `PotetoThon` | `93.3%` (`28/30`) | `96.7%` (`29/30`) | **`100.0%` (`30/30`)** | `2 / 2` | **100.0%** | `0` |
| **AGGREGATE** | **`PotetoLang`** | **`65.6%`** (`59/90`) | **`85.6%`** (`77/90`) | **`91.1%`** (`82/90`) | **`23 / 31`** | **`74.2%`** | **`0`** |
| **AGGREGATE** | **`PotetoThon`** | **`34.4%`** (`31/90`) | **`45.6%`** (`41/90`) | **`55.6%`** (`50/90`) | **`19 / 59`** | **`32.2%`** | **`0`** |

- **Statistical Significance:** Closed-loop feedback significantly improves both languages (McNemar Turn 3 vs. Turn 1: `PotetoLang` **$p = 2.38 \times 10^{-7}$**; `PotetoThon` **$p = 3.81 \times 10^{-6}$**), **but `PotetoLang` recovers at 6.05× higher odds than `PotetoThon` (Fisher exact $p = 0.00030$, `74.2%` vs. `32.2%`)**!
- **Zero Hidden-Test Overfitting (`0 / 90`):** Every single repaired program that passed the 2 public tests also passed all 6 held-out hidden tests—confirming that compiler feedback repaired genuine language-rule errors rather than overfitting to sample cases.
- **Unbreakable Habit Trap (`GPT-6-Luna`):** Even when the interpreter explicitly pinpointed the exact line and rule violation (`[P3_ASSIGN_ORDER] requires 'expr = target'`), `GPT-6-Luna` recovered `60.0%` of its `PotetoLang` failures (`33.3% → 73.3%`) while remaining stuck at **`0/30 (0.0%)` across all 3 turns** on `PotetoThon`.

### 6.4 Experiment 5: Surgical Rule Isolation — Disentangling Syntactic Cues vs. Silent Semantic Interference ($N = 300$ Paired)

Evaluating all three Gemini 4 models on 20 stratified tasks across the 5-dialect spectrum (`Python` → `PotetoThon-SyntaxOnly [P3+P4]` → `PotetoLang [Alien OOD]` → `PotetoThon-Full [All 7]` → `PotetoThon-SemanticsOnly [5 Semantic Rules, 100% Python Syntax]`) isolates *what* actually causes the cognitive tax:

![Rule Isolation Spectrum and Tier-4 Long-Horizon Stress Test](results/figures/fig6_rule_isolation_spectrum.png)

| Dialect ($N = 60$ paired across Gemini 4 Neon/Carbon/Hydrogen) | Active Inversions | Pass@1 | Median Thinking Tokens | Ratio vs. Python | Paired Wilcoxon vs. `SemanticsOnly` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Python`** | 0 | `60/60` (`100%`) | `474.5` | `1.00×` | $W = 0.0, p = 1.63 \times 10^{-11}$ |
| **`PotetoThon-SyntaxOnly`** | 2 (`P3`, `P4`) | `60/60` (`100%`) | `1,273.0` | `2.68×` | $W = 1.0, p = 1.71 \times 10^{-11}$ |
| **`PotetoLang` (OOD Alien)** | Full alien grammar | `60/60` (`100%`) | `1,884.0` | `3.97×` | $W = 208.0, p = 1.94 \times 10^{-7}$ |
| **`PotetoThon-Full`** | **All 7** (`P1`–`P7`) | `60/60` (`100%`) | `2,656.5` | `5.60×` | $W = 865.0, p = 0.713$ *(n.s.!)* |
| **`PotetoThon-SemanticsOnly`** | **5** (`P1,P2,P5–P7`; Py syntax) | `59/60` (`98.3%`) | **`2,648.5`** | **`5.58×`** | — |

> [!TIP]
> **The Syntactic Speed-Bump Paradox:** Removing the 2 syntactic/operator inversions (`P3`, `P4`) from `PotetoThon-Full` reduces the rule count from 7 to 5—yet yields **zero reduction** in aggregate thinking compute (`2,656.5` vs. `2,648.5`, $p = 0.713$). Even more strikingly, on **both `Gemini 4 Neon`** (`2,920 → 3,292`, **+12.8%**) and **`Gemini 4 Hydrogen`** (`2,076 → 2,377`, **+14.5%**), making the language *look* 100% like Python **increased** thinking tokens! Meanwhile, `Gemini 4 Carbon` suffered its **only failure across all 612 Gemini 4 evaluations** (`59/60`, an indentation slip on `t08_reverse_words`) in `SemanticsOnly`. Visible syntactic differences act as per-line cognitive speed-bumps that help inhibit Python autopilot; **silent semantic drift beneath familiar syntax is the single most expensive failure regime for LLMs.**

### 6.5 Experiment 6: Tier-4 Long-Horizon Multi-Function Stress Test ($N = 72$)

To verify whether frontier OOD generalization breaks down on realistic multi-function stateful programs (recursive-descent parser, LRU cache, Dijkstra, lexicographic topological sort, glob DP, text justification, mini-interpreter, Conway's Game of Life), we evaluated all three Gemini 4 models across all 3 languages (Panel B of Figure 6):

- **Accuracy:** **72 / 72 (`100.0%`)** across `Python` (`~42` median lines), `PotetoLang` (`~100.5` median lines), and `PotetoThon` (`~50.0` median lines)—confirming that frontier OOD generalization holds even on ~100-line multi-function programs.
- **Compounding Compute Tax ($N = 24$ paired trials):**
  - `PotetoThon` vs. `Python`: **`5,260.5` vs. `1,237.0` median thinking tokens (`4.25×`, Wilcoxon $W = 0.0, p = 1.19 \times 10^{-7}$)**; `39.9s` vs. `11.8s` latency (`3.37×`, $W = 0.0, p = 1.19 \times 10^{-7}$).
  - **`PotetoThon` vs. `PotetoLang`**: Even though `PotetoLang` programs are **2.0× longer in lines (`100.5` vs. `50.0`)**, `PotetoThon` STILL consumes **`1.16×` more raw thinking tokens** (`5,260.5` vs. `4,529.0`, $W = 62.0, p = 0.0105$), **`1.14×` longer latency** ($p = 0.029$), and **`1.92×` higher tokens per code character (`4.46` vs. `2.32`, $W = 0.0, p = 1.19 \times 10^{-7}$ — strictly higher on 24 out of 24 pairs!)**. On `Gemini 4 Carbon`, median `PotetoThon` thinking surged to **`7,363` tokens (`8.5×` Python, `74.1s`)**.

---

## 7. Synthesis: Five Empirical Rules for Designing AI-Native Languages

Returning directly to the debate that motivated this research (Lauren `@poteto` vs. Vinay `@kudarivinay`):

1. **Frontier LLMs genuinely generalize out-of-distribution—you do NOT need pretraining coverage to ship a bespoke agent language**, *provided* you target frontier/mid-tier reasoning models (7/10 models scored 100% zero-shot on `PotetoLang`, and Gemini 4 stayed 100% even on 100-line multi-function systems programs).
2. **Never build a "false friend" language (familiar syntax + subtly altered semantics).** Making a custom DSL look like Python/TypeScript while altering indexing, mutability, truthiness, iteration order, or operator semantics triggers severe proactive interference (`-12.0 pp` overall accuracy, `-16.7 pp` on `Claude Sonnet 5.5`, `3.26×` tokens/char tax, and `2.3×` worse compiler-feedback recovery).
3. **Use distinct surface syntax as an attentional firewall.** When you must break mainstream semantics (e.g., 1-based indexing, immutable-by-default bindings, strict booleans), pair the semantic divergence with unmistakable lexical/syntactic cues (like `PotetoLang`'s `=>`/`=>>`/`:=>` or `<< >>`). Exp 5 proves that silent semantic divergence under Python-identical syntax is the worst of all worlds.
4. **Pair OOD languages with strict, deterministic compiler/type diagnostics.** On clean alien syntax (`PotetoLang`), a crisp parser and static/runtime error checker in a 2-turn feedback loop lifts even weaker compact models from `33–67%` to `73–100%` with **0%** test overfitting—validating the vertical-integration thesis of language-level agent constraints.
5. **Budget for the hidden inference-cost multiplier—and include 3–5 canonical idioms in the system prompt.** Even at 100% accuracy, an OOD language incurs a `~2–4×` thinking-token tax relative to Python; providing just 3 disjoint worked examples cuts that deliberation tax by **11–18%** ($p < 10^{-5}$).

---

## 8. Limitations, Threats to Validity & Reproducibility

- **Subscription Quota Boundaries:** All 10 models (including both Anthropic `Claude Opus 5.5` and `Claude Sonnet 5.5`) completed **100% of Experiment 1 (`900/900`, 0 errors)**, and OpenAI Codex completed **100% of Experiment 1 + Experiment 4 (`90/90` feedback chains)** before hitting individual subscription quotas (`agy` Anthropic 429 after Exp 1; Codex usage cap during Exp 2). Consequently, Ablations 2, 3, 5, and 6 were completed in fully balanced form across all three Google Gemini 4 tiers (`Neon`, `Carbon`, `Hydrogen`), while Exp 4 reflects OpenAI's Turn-1 failure distribution.
- **Provider Telemetry Differences:** Google's `agy` endpoint separates `thinking_tokens` from visible code tokens; Anthropic folds extended thinking into `output_tokens`; OpenAI's Codex CLI exposes `reasoning_output_tokens` on `GPT-6-Sol` and `GPT-5.6-Luna` but reports `0` on `GPT-6.2-Sol`/`GPT-6.1-Terra`/`GPT-6-Luna`. All cross-lab compute-tax tests therefore use **total `output_tokens`**, **`tokens_per_code_char`**, and **wall-clock `duration_seconds`**, with `thinking_tokens` analyzed specifically on Google Gemini 4 where it is cleanly instrumented.
- **Scope:** Even our Tier-4 tasks are single-file 40–120 line programs rather than multi-file repositories with package ecosystems and concurrency; multi-file OOD generalization remains an important frontier for future work.
- **Full Reproducibility:** Every specification, interpreter, unit test (167 tests), reference solution (90 solutions), raw JSONL evaluation log (`1,874` records), statistical summary ([`summary_stats.json`](results/summary_stats.json), [`mechanistic_summary.json`](results/mechanistic_summary.json)), and figure script resides in [`studies/01-llm-language-generalization`](.). Re-verify all unit tests and reference solutions with:
  ```bash
  cd studies/01-llm-language-generalization
  .venv/bin/python -m unittest discover -s tests -v
  PYTHONPATH=. .venv/bin/python analysis/stats.py && PYTHONPATH=. .venv/bin/python analysis/plots.py
  ```
