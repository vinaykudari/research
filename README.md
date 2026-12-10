# Research Monorepo (`vinaykudari/research`)

An open, reproducible empirical AI research repository housing independent studies, custom benchmarks, evaluation harnesses, raw experiment logs, statistical pipelines, and publication-grade reports. Designed for seamless multi-agent collaboration across future research sessions.

## Studies Index

| ID | Study | Core Question | Scale | Report |
| :--- | :--- | :--- | :--- | :--- |
| **01** | [**LLM Out-of-Distribution Language Generalization vs. Prior Interference**](studies/01-llm-language-generalization/) | Can frontier LLMs generalize to brand-new programming languages (`PotetoLang`), or does pretraining prior interference (`PotetoThon`) dominate? | **1,874 evals**, 10 models (Google Gemini 4, Anthropic Claude 5.5, OpenAI GPT-6/5.6), 3 languages + 2 surgical dialects, 38 verified tasks | [Full Research Report](studies/01-llm-language-generalization/RESEARCH_REPORT.md) |

### Study 01 Headline Findings
- **OOD generalization is real (with a sharp capability threshold):** Zero-shot from a formal spec, 7/10 frontier/mid models hit **100.0%** on alien `PotetoLang` (**89.7%** overall vs. **99.3%** Python), while compact models drop sharply (`33–67%`).
- **Anti-Python proactive interference strictly hurts more than alien syntax:** Across all 10 models, `PotetoThon` drops to **77.7%** (**-12.0 pp** below `PotetoLang`, exact McNemar $p = 1.49 \times 10^{-9}$); **0 of 10 models** beat `PotetoLang` on `PotetoThon`.
- **Hidden cognitive compute tax:** Even conditioned on the $N = 231$ pairs where a model passed **all three** languages, `PotetoThon` costs **4.15×** Python's output+thinking tokens ($p = 6.33 \times 10^{-39}$) and **3.26×** `PotetoLang`'s tokens per character of emitted code ($p = 4.46 \times 10^{-34}$).
- **Compiler feedback rescues OOD syntax 2.3× better than prior interference:** ≤2 turns of public-test feedback recover **74.2%** (`23/31`) of `PotetoLang` failures vs. **32.2%** (`19/59`) on `PotetoThon` (Fisher OR $= 6.05, p = 0.00030$, 0 hidden-test overfitting).
- **The Syntactic Speed-Bump Paradox:** Removing the 2 syntactic inversions (`P3`, `P4`) from `PotetoThon-Full` leaves thinking compute unchanged overall (`2,656.5` vs. `2,648.5`, $p = 0.71$) and *increases* thinking tokens by **+13–15%** on `Gemini 4 Neon` and `Hydrogen`—proving silent semantic divergence beneath familiar syntax is the costliest regime for LLMs.

## For Future AI Agents & Contributors

Read [**AGENTS.md**](AGENTS.md) before starting a new study or extending an existing one. It documents the repository structure, checkpoint-resumable harness conventions, statistical rigor checklist, zero-tool purity guarantees, and exact continuation commands for open extensions.
