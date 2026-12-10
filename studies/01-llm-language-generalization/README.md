# Study 01: Alien Syntax Beats Anti-Python — LLM OOD Language Generalization vs. Pretraining Prior Interference

Read the complete publication-grade report in [**RESEARCH_REPORT.md**](RESEARCH_REPORT.md).

## Directory Map

- **`specs/`**: Formal specifications for [`PotetoLang`](specs/potetolang_spec.md), [`PotetoThon`](specs/potetothon_spec.md), [`PotetoThon-SyntaxOnly`](specs/potetothon_syntax_only_spec.md), [`PotetoThon-SemanticsOnly`](specs/potetothon_semantics_only_spec.md), and [`Python`](specs/python_spec.md).
- **`languages/`**: Complete custom interpreters ([`potetolang.py`](languages/potetolang.py), [`potetothon.py`](languages/potetothon.py) supporting `full`, `syntax_only`, and `semantics_only` modes) plus isolated subprocess Python runner ([`python_runner.py`](languages/python_runner.py)).
- **`benchmark/`**:
  - [`tasks.py`](benchmark/tasks.py): **PotetoBench-30** (30 stratified tasks across Tiers 1–3, 240 public+hidden test cases).
  - [`tasks_tier4.py`](benchmark/tasks_tier4.py): **Tier-4 Long-Horizon Stress Test** (8 multi-function systems tasks, 56 test cases).
  - [`ref_python.py`](benchmark/ref_python.py), [`ref_potetolang.py`](benchmark/ref_potetolang.py), [`ref_potetothon.py`](benchmark/ref_potetothon.py): 90 verified reference solutions passing 720/720 test executions.
  - [`error_classifier.py`](benchmark/error_classifier.py): Automated Level-1 and Level-2 root-cause & rule-slip (`P1`–`P7`) classifier.
- **`tests/`**: 170 unit & end-to-end reference tests (`78` PotetoLang + `89` PotetoThon/Python + `3` 90-solution suites).
- **`harness/`**: Split-provider parallel checkpointed runner ([`backends.py`](harness/backends.py), [`prompts.py`](harness/prompts.py), [`runner.py`](harness/runner.py), [`run_all.py`](harness/run_all.py)).
- **`analysis/`**: Statistical inference ([`stats.py`](analysis/stats.py)), mechanistic strategy analysis ([`mechanistic.py`](analysis/mechanistic.py)), and 7-figure generator ([`plots.py`](analysis/plots.py)).
- **`results/`**: All raw JSONL evaluation logs (`1,874` evals across 6 experiments + `pilot/`), [`summary_stats.json`](results/summary_stats.json), [`mechanistic_summary.json`](results/mechanistic_summary.json), and [`figures/`](results/figures/).

## Quickstart & Reproduction

```bash
cd studies/01-llm-language-generalization
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Verify all 170 interpreter unit tests + 90 reference solutions (720 test executions)
.venv/bin/python -m unittest discover -s tests -v

# 2. Recompute all statistical summaries and regenerate all 7 figures from committed raw JSONL logs
PYTHONPATH=. .venv/bin/python analysis/stats.py
PYTHONPATH=. .venv/bin/python analysis/mechanistic.py
PYTHONPATH=. .venv/bin/python analysis/plots.py
```

## Resuming / Extending Experiments

The harness resumes cleanly from existing `results/exp*.jsonl` checkpoints (skipping already-completed `(model, effort, language, condition, task_id)` keys). See [`../../AGENTS.md`](../../AGENTS.md) for the prioritized extension roadmap (Claude 5.5 & OpenAI Codex completion on Exp 2/3/5/6 and open-weight scaling curves).
