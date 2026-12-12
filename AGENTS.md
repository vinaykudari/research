# Agent Handoff & Research Operating Guide (`vinaykudari/research`)

This repository is a multi-study empirical AI research monorepo maintained by Vinay Kudari and collaborative AI agents (Antigravity, Codex, Claude). Read this guide before continuing an existing study or adding a new one.

## 1. Repository Layout & Conventions

- Every self-contained investigation lives under `studies/<NN>-<slug>/` (e.g., `studies/01-llm-language-generalization/`).
- Each study directory MUST be self-contained and portable (use `Path(__file__).resolve().parents[1]`, never hardcode `/home/<user>/...` paths):
  - `README.md`: Study overview, exact reproduction commands, and open continuation tasks.
  - `RESEARCH_REPORT.md`: Publication-grade report using **relative Markdown links** (`results/figures/...`, `languages/...`) so it renders cleanly on GitHub.
  - `requirements.txt` (or `pyproject.toml`): Exact Python dependencies.
  - `specs/` / `languages/` / `benchmark/` / `harness/` / `tests/` / `analysis/`: Cleanly separated source, unit tests, reference solutions, and statistical/plotting scripts.
  - `results/`: Raw checkpointed `.jsonl` logs, aggregated `.json` summaries, and publication-grade PNG figures (`results/figures/`).
- **Public repo hygiene:** `vinaykudari/research` is **PUBLIC**. NEVER commit `.env` files, API keys, OAuth tokens, credentials, private host configs, or personal screenshots. Always run a path/secret scan before committing.

## 2. Scientific & Engineering Standards

1. **Zero-Tool Purity for Non-Agentic Baselines:** When evaluating via agentic CLIs (`agy`, `codex`), always execute inside a clean empty sandbox directory (`/tmp/poteto_eval_sandbox`), disable slash commands, use read-only/ephemeral modes, and programmatically log `used_tools` (`num_turns > 1` on `agy`; non-`agent_message`/`reasoning` items on `codex`) so contamination is audited on every row.
2. **Public vs. Hidden Test Separation:** Keep public sample tests strictly separated from held-out hidden evaluation tests. In iterative feedback/repair ablations, NEVER leak hidden test cases into repair prompts; report public-pass/hidden-fail overfitting explicitly.
3. **Checkpoint-Resumable JSONL Harnesses:** Write one atomic JSON object per line keyed by `(model, effort, language, condition, task_id)` so interrupted runs or quota resets resume with zero duplicate calls. Use separate per-provider `ThreadPoolExecutor` pools so slow or rate-limited endpoints on one provider never head-of-line block another.
4. **Statistical Rigor:** Report 95% Wilson score confidence intervals for proportions, exact paired tests (McNemar, Cochran's Q, paired Wilcoxon signed-rank, Fisher exact), Benjamini-Hochberg FDR adjustments for multi-model families, and task-clustered logistic regression (GEE) without quasi-complete separation. Never fabricate or extrapolate numbers—read every figure directly from generated `summary_stats.json`.
5. **Visual QA:** Always inspect every generated figure image for clipped annotations, overlapping labels, or legend collisions before committing.

## 3. Immediate Continuation Roadmap for Study 01 (`01-llm-language-generalization`)

Study 01 already has **1,874 verified evaluations** (0 tool calls, 99.95% API success) and a complete report. Because Anthropic Claude 5.5 hit individual subscription quota right after finishing 100% of Exp 1 (`180/180`) and OpenAI Codex hit its usage limit right after finishing 100% of Exp 1 + Exp 4 (`540` evals + `90` repair chains), future agents can immediately extend Study 01 using the existing checkpointed JSONL files (which automatically skip already-completed keys):

1. **Extend Exp 2 (3-shot), Exp 3 (`low`/`high` effort), Exp 4 (feedback on Claude's 8 Turn-1 failures), and Exp 5 (`SyntaxOnly` vs. `SemanticsOnly`) to `claude-opus-5-5` and `claude-sonnet-5-5`** once Anthropic `agy` quota resets:
   - Especially high-value: `claude-sonnet-5-5` & `claude-opus-5-5` on **Exp 5** (accuracy separation between `SyntaxOnly` vs `SemanticsOnly`) and **Exp 3 (`low` vs `high`)** (testing whether Claude's System-1 `low` effort collapses selectively on `PotetoThon`).
2. **Extend Exp 2 (3-shot), Exp 3 (`low`/`high` effort), Exp 5 (`SyntaxOnly` vs. `SemanticsOnly`), and Exp 6 (Tier-4) to OpenAI Codex (`gpt-6.2-sol`, `gpt-6-luna`, `gpt-5.6-luna`)** once Codex usage limits reset:
   - Especially high-value: testing whether `3-shot` or `high` effort breaks `gpt-6-luna`'s `0/30` `PotetoThon` deadlock, and measuring `gpt-5.6-luna` / `gpt-6-luna` accuracy across `SyntaxOnly` vs `SemanticsOnly` in Exp 5.
3. **Add Open-Weight Models (via Colab GPU / vLLM / API):** Evaluate open-weight families (e.g., Qwen3, DeepSeek, Llama 4) across 7B–70B+ parameter scales on the exact same `PotetoBench-30` suite to map the exact parameter-scale phase transition for OOD generalization vs. proactive interference.
4. **Multi-File / Multi-Module OOD Benchmark (Study 01b or Study 02):** Extend `PotetoLang` with module imports and evaluate agentic multi-file repositories to test whether OOD language constraints improve long-horizon agent reliability over Python/TypeScript.

After adding new rows to `results/exp*.jsonl`, simply re-run:
```bash
cd studies/01-llm-language-generalization
PYTHONPATH=. .venv/bin/python analysis/stats.py
PYTHONPATH=. .venv/bin/python analysis/mechanistic.py
PYTHONPATH=. .venv/bin/python analysis/plots.py
```
and update `RESEARCH_REPORT.md` with the refreshed statistics and figures.

## 4. Immediate Continuation Roadmap for Study 02 (`02-frontier-stress-benchmark`)

Study 02 (`FrontierLang-Bench`) ships **10 verified OOD language interpreters**, **22 candidate screening suites**, **32 core tasks + 22 matched Python controls + 6 Boss-tier Markov tasks**, `13` complete `32/32` cross-lab model-effort profiles (including `claude-opus-5-5:medium` at `30/32`), and **681 total zero-tool evaluations**. Natural next extensions once Anthropic/OpenAI quotas reset:
1. **Complete Anthropic mid-tier & controls:** Append `claude-sonnet-5-5:medium`, `claude-opus-5-5:low`, `claude-opus-5-5:medium` Python controls (`--python-ctrl-only`), and `claude-opus-5-5:medium` on `cand_t_markov_boss` (`results/boss_markov_eval.jsonl`).
2. **Finish OpenAI `gpt-6.2-sol` remaining 10 Python controls + `gpt-6.2-astra:low` effort curve:** Run `python3 harness/run_frontier_eval.py --specs gpt-6.2-sol:medium --python-ctrl-only` and `--specs gpt-6.2-astra:low` to test whether `Astra` also exhibits a compute-bounded cliff at `low` effort.
3. **Add Open-Weight Models & Multi-Turn Feedback Repair:** Evaluate open-weight reasoning models on `FrontierLang-Bench` and measure closed-loop compiler-feedback recovery across `PotetoMarkov`, `PotetoCA-Sync`, and `PotetoGrid2D`.
4. **Harden `mb02_binary_prime_factors` (Study 03 candidate):** Extend `mb02` hidden tests past `N = 63` (e.g., `N <= 127` with larger prime factors) to eliminate the bounded lookup-table shortcut discovered in our out-of-range audit.

After appending any new rows, re-run `python3 analysis/stats.py` and `python3 analysis/plots.py` from `studies/02-frontier-stress-benchmark/` and refresh `RESEARCH_REPORT.md`.

## 5. Immediate Continuation Roadmap for Study 03 (`03-real-ood-languages` — Astra 6.3 Handoff)

Study 03 ships **11 real-world, formally verified OOD programming languages** (`317/317` unit tests passing), **429 zero-tool evaluations (`0` violations)**, the 24-task **`ApexReal-Bench`** suite (4 complete 24/24 cross-lab profiles: `gpt-6.2-astra 95.8%`, `gemini-4-neon 79.2%`, `claude-opus-5-5 62.5%`, `claude-sonnet-5-5 50.0%`, plus partial `gemini-4-carbon` and `gpt-6.2-sol`), **30/30 (100%) matched Python 3 controls**, and 3 visually QA'd figures.

**Read `studies/03-real-ood-languages/HANDOFF_ASTRA_6_3.md` first** for the full empirical breakdown, exact CLI commands, and Phase 2 ideas:
1. Finish the remaining `ApexReal-Bench` cross-lab matrix (`gemini-4-carbon`, `gemini-4-hydrogen`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-sol`, `gpt-6-luna`) plus `low`/`high` effort ablations (`gemini-4-neon:low`, `gpt-6.2-astra:low`) to elicit explicit non-timeout failure distributions and compute-scaling curves.
2. Build **`ApexReal-Bench v2`** pushing even `gpt-6.2-astra` / `Astra 6.3` below 50% Pass@1 via deeper zero-ancilla reversible S-boxes (`16–22` gates / 4q Clifford+T unitaries), 6–7 bit degree-4/5 FHE/MPC S-boxes, a new real-world branchless ARX superoptimization language (`PotetoSuperopt`), and multi-turn oracle-feedback ablations.
3. Re-run `analysis/stats.py` and `analysis/plots.py` and write `studies/03-real-ood-languages/RESEARCH_REPORT.md`.

## 6. Local Agent Environment Notes

- Standard local checkout path: `~/code/research` (remote: `https://github.com/vinaykudari/research.git`, branch `main`).
- Local CLI backends (resolved dynamically in `harness/backends.py` via `AGY_BIN` / `CODEX_BIN` / `$PATH`): `agy` (Google Gemini 4 & Anthropic Claude 5.5) and `codex` (OpenAI GPT-6/5.6). Check `agy models` and Codex's model list for current model slugs.
- If running on a host with shared agent memory, record major new studies or datasets in shared memory (`projects/research-repo`) so cross-agent sessions stay current.
