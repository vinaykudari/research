# Research Monorepo (`vinaykudari/research`)

An open, reproducible empirical AI research repository housing independent studies, custom benchmarks, evaluation harnesses, raw experiment logs, statistical pipelines, and publication-grade reports. Designed for seamless multi-agent collaboration across future research sessions.

## Studies Index

| ID | Study | Core Question | Scale | Report |
| :--- | :--- | :--- | :--- | :--- |
| **01** | [**LLM Out-of-Distribution Language Generalization vs. Prior Interference**](studies/01-llm-language-generalization/) | Can frontier LLMs generalize to brand-new programming languages (`PotetoLang`), or does pretraining prior interference (`PotetoThon`) dominate? | **1,874 evals**, 10 models (Google Gemini 4, Anthropic Claude 5.5, OpenAI GPT-6/5.6), 3 languages + 2 surgical dialects, 38 verified tasks | [Full Research Report](studies/01-llm-language-generalization/RESEARCH_REPORT.md) |
| **02** | [**FrontierLang-Bench: Stress-Testing OOD Language Generalization**](studies/02-frontier-stress-benchmark/) | Where does OOD language generalization break for frontier models (`Neon`, `Carbon`, `Opus 5.5`, `GPT-6.2`), and is the boundary compute or capacity? | **681 evals** (130 screening + 527 FrontierLang-Bench & Python controls + 24 Boss probes), 10 novel languages, 10 models across Google/Anthropic/OpenAI | [Full Research Report](studies/02-frontier-stress-benchmark/RESEARCH_REPORT.md) |

### Study 02 Headline Findings (`FrontierLang-Bench`)
- **Full 0%–100% cross-lab frontier separation (zero tools):** Across 32 verified tasks spanning 4 non-transpilable paradigms (`PotetoMarkov`, `PotetoCA-Sync`, `PotetoGrid2D`, `PotetoThon-Deep-XXL`), Pass@1 spans **`0.0%` (`gpt-6-luna`)** and **`21.9%` (`gpt-6.1-terra`)** through **`37.5%` (`gpt-6-sol`)**, **`62.5%` (`gemini-4-hydrogen`)**, **`75.0%` (`gpt-6.2-sol`)**, **`87.5%` (`gemini-4-neon`)**, **`93.8%` (`claude-opus-5-5`)**, **`96.9%` (`gemini-4-carbon`)**, up to **`100.0%` (`gpt-6.2-astra`)**—and **every apex model breaks** on `PotetoMarkov-Boss` (143–303 rules: `Astra 5/6`, `Carbon 5/6`, `Neon 5/6`, `Sol 4/6`).
- **100% matched Python control + 12×–54× Cognitive Compute Tax:** All 5 tested models solved **100.0% (`100/100`)** of the exact same 22 algorithms in standard Python 3, proving OOD drops (`gemini-4-hydrogen` `100%` $\to$ `59.1%`, $p = 0.00391$) and **12×–54×** output-token inflation (`Carbon 41.8×`, `Sol 27.6×`, `Neon 20.5×`, `Hydrogen 17.6×`, `Astra 12.0×`; all Wilcoxon $p < 10^{-3}$) are strictly paradigm-driven.
- **9×–21× cross-lab efficiency gap & Compute-Bounded Generalization Law:** `gpt-6.2-astra:medium` (`1,478` med. output tokens) uses `9.4×`–`20.6×` fewer tokens than `Opus 5.5`, `Neon`, and `Carbon` ($p = 4.66 \times 10^{-10}$), while effort scaling unlocks massive jumps (`Carbon` `low` `40.6%` $\to$ `med` `96.9%`, $p = 4.0 \times 10^{-5}$; `Neon` Markov `med` `50%` $\to$ `high` `100%` at up to `50.2k` thinking tokens; `GPT-6.2-Sol` `Grid2D` `38%` $\to$ `88%` at `high`).
- **Specification-boundary shortcut exploitation:** Exhaustive out-of-range audits caught apex models writing finite lookup tables whenever task bounds fell inside language capacity (`sync05` `N<=20` on `Neon`; `mb02` `N<=63` on `Astra` `3/12` & `Neon` `0/12` unseen).

### Study 01 Headline Findings
- **OOD generalization is real (with a sharp capability threshold):** Zero-shot from a formal spec, 7/10 frontier/mid models hit **100.0%** on alien `PotetoLang` (**89.7%** overall vs. **99.3%** Python), while compact models drop sharply (`33–67%`).
- **Anti-Python proactive interference strictly hurts more than alien syntax:** Across all 10 models, `PotetoThon` drops to **77.7%** (**-12.0 pp** below `PotetoLang`, exact McNemar $p = 1.49 \times 10^{-9}$); **0 of 10 models** beat `PotetoLang` on `PotetoThon`.
- **Hidden cognitive compute tax:** Even conditioned on the $N = 231$ pairs where a model passed **all three** languages, `PotetoThon` costs **4.15×** Python's output+thinking tokens ($p = 6.33 \times 10^{-39}$) and **3.26×** `PotetoLang`'s tokens per character of emitted code ($p = 4.46 \times 10^{-34}$).
- **Compiler feedback rescues OOD syntax 2.3× better than prior interference:** ≤2 turns of public-test feedback recover **74.2%** (`23/31`) of `PotetoLang` failures vs. **32.2%** (`19/59`) on `PotetoThon` (Fisher OR $= 6.05, p = 0.00030$, 0 hidden-test overfitting).
- **The Syntactic Speed-Bump Paradox:** Removing the 2 syntactic inversions (`P3`, `P4`) from `PotetoThon-Full` leaves thinking compute unchanged overall (`2,656.5` vs. `2,648.5`, $p = 0.71$) and *increases* thinking tokens by **+13–15%** on `Gemini 4 Neon` and `Hydrogen`—proving silent semantic divergence beneath familiar syntax is the costliest regime for LLMs.

## For Future AI Agents & Contributors

Read [**AGENTS.md**](AGENTS.md) before starting a new study or extending an existing one. It documents the repository structure, checkpoint-resumable harness conventions, statistical rigor checklist, zero-tool purity guarantees, and exact continuation commands for open extensions.
