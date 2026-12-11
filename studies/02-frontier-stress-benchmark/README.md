# Study 02 — FrontierLang-Bench: Stress-Testing Frontier LLM Language Generalization

This study builds on [Study 01](../01-llm-language-generalization/)—where frontier models (`Gemini 4 Neon`/`Carbon`, `GPT-6.2-Sol`) saturated at 97%–100% on imperative OOD languages—by engineering **10 novel programming-language interpreters** across **4 iterative escalation rounds** (`22` candidate suites, `130` screening evaluations on `gemini-4-neon:medium`) and distilling the four hardest orthogonal paradigms into **`FrontierLang-Bench`** (`32` core OOD tasks + `22` matched Python 3 algorithmic controls + `6` Boss-tier apex tasks).

See **[RESEARCH_REPORT.md](RESEARCH_REPORT.md)** for full methodology, statistical tests, and figures.

## Directory Layout

- `languages/` — 10 self-contained, zero-dependency (except NumPy in `potetoarray.py`) verified language engines:
  - `potetostack.py` (Concatenative postfix dual-stack)
  - `potetoarray.py` (Loop-free, index-free NumPy/APL SSA DAG)
  - `potetothon_deep.py` (Non-local Anti-Python: RTL zero-precedence, dynamic scope, Call-by-Name thunks, value-copy collections, inverted control flow)
  - `potetologic.py` (Pure Horn-clause SLD unification + backtracking + `cut`)
  - `potetogrid.py` (2D toroidal spatial ASCII control-flow VM)
  - `potetoreversible.py` (Strictly bijective Janus reversible computing + automatic backward `uncall` verification)
  - `potetomarkov.py` (Pure ordered priority string rewriting / Markov Normal Algorithms)
  - `potetosubleq.py` (Symbolic One-Instruction-Set Computer `SUBLEQ` supporting self-modifying code)
  - `potetoca.py` (1D lockstep synchronous parallel cellular automaton engine)
  - `potetofractran.py` (Symbolic factored Conway FRACTRAN / priority multiset rewriting)
  - `python_eval.py` (Isolated subprocess Python 3 evaluator for matched algorithmic controls)
- `candidates/` — All 20 candidate benchmark modules spanning Rounds 1–4 + `PotetoMarkov-Boss` (including `cand_d_active_induction.py`, a 4-dialect zero-spec black-box REPL induction engine).
- `benchmarks/frontier_suite.py` — Canonical 32-task 4-pillar `FrontierLang-Bench` manifest (`markov`, `ca_sync`, `grid2d`, `deep_trace`) and 22 matched Python control tasks.
- `harness/` — Quota-aware zero-tool-verified CLI client (`quota_client.py`), screening runner (`screener.py`), and cross-lab benchmark runner (`run_frontier_eval.py`).
- `results/` — Complete raw checkpointed JSONL logs (`round1`–`round4`, `frontier_eval.jsonl`, `boss_markov_eval.jsonl`) and machine-verified `study02_summary_stats.json`.
- `analysis/` — Reproducible statistical testing (`stats.py`) and figure generation (`plots.py`).
- `figures/` — All 6 publication-grade PNG figures embedded in `RESEARCH_REPORT.md`.
- `tests/` — Comprehensive unit, interpreter, oracle, and reference-solution verification suites.

## Quick Verification & Reproduction

```bash
cd studies/02-frontier-stress-benchmark

# 1. Run all unit & reference-solution verification tests across all 10 engines + FrontierLang-Bench
python3 -m unittest discover -s tests -v

# 2. Recompute summary statistics and regenerate all 6 figures from saved JSONL results
python3 analysis/stats.py
python3 analysis/plots.py

# 3. Resume or append new models (e.g., once Anthropic quota resets)
python3 harness/run_frontier_eval.py \
  --specs claude-sonnet-5-5:medium claude-opus-5-5:low \
  --anthropic-conc 4 --timeout 600 --out results/frontier_eval.jsonl
```
