"""Unified Study 02 Cross-Lab Frontier Evaluation Runner (`FrontierLang-Bench`).

Evaluates the canonical 32-task 4-pillar OOD suite (`markov`, `ca_sync`, `grid2d`,
`deep_trace`) plus optional 22-task matched Python algorithmic controls (`python_ctrl`)
across arbitrary `(model, effort)` pairs with independent per-provider threadpools,
checkpoint resumption, zero-tool verification, and graceful `QuotaExhaustedError` handling.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from benchmarks.frontier_suite import (
    FRONTIER_MANIFEST,
    PILLAR_BY_TASK,
    get_frontier_items,
)
from harness.quota_client import MODEL_SPECS, QuotaExhaustedError
from harness.screener import run_single_item


SCREEN_SOURCE_FILES = [
    # Ordered from older to newer so hardened sync05 overrides the earlier sync05 row.
    "results/round2_neon_hi.jsonl",
    "results/round3_neon_k.jsonl",
    "results/round3_neon_jm.jsonl",
    "results/round4_neon_n.jsonl",
    "results/round4_neon_p.jsonl",
    "results/round4_neon_oq.jsonl",
    "results/round4_neon_r.jsonl",
    "results/round4_neon_sync05_hard.jsonl",
]


def load_completed_keys(out_path: Path) -> set[tuple[str, str, str, str]]:
    done: set[tuple[str, str, str, str]] = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("error_type") == "LLMCallError":
                continue
            done.add((rec["pillar"], rec["task_id"], rec["model"], rec["effort"]))
    return done


def seed_neon_medium_from_screens(out_path: Path) -> int:
    """Import exact byte-for-byte identical gemini-4-neon-medium rows for the 32 core tasks."""
    want_pairs: dict[tuple[str, str], str] = {}
    for pillar, pairs in FRONTIER_MANIFEST.items():
        for cand_id, task_id in pairs:
            want_pairs[(cand_id, task_id)] = pillar

    latest_rows: dict[tuple[str, str], dict[str, Any]] = {}
    for rel in SCREEN_SOURCE_FILES:
        p = STUDY_ROOT / rel
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("model") != "gemini-4-neon" or rec.get("effort") != "medium":
                    continue
                if rec.get("error_type") == "LLMCallError":
                    continue
                pair = (rec.get("candidate", ""), rec.get("task_id", ""))
                if pair in want_pairs:
                    rec_copy = dict(rec)
                    rec_copy["pillar"] = want_pairs[pair]
                    rec_copy["seeded_from"] = rel
                    latest_rows[pair] = rec_copy

    completed = load_completed_keys(out_path)
    added = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for pair, pillar in want_pairs.items():
            rec = latest_rows.get(pair)
            if not rec:
                print(f"[WARN] Missing neon-medium screen record for {pair}")
                continue
            key = (pillar, rec["task_id"], rec["model"], rec["effort"])
            if key in completed:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            completed.add(key)
            added += 1
    return added


def summarize_frontier(out_path: Path) -> None:
    if not out_path.exists():
        print("No results yet.")
        return
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                latest[(r["pillar"], r["task_id"], r["model"], r["effort"])] = r
            except json.JSONDecodeError:
                continue

    by_me: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in latest.values():
        by_me[(r["model"], r["effort"])][r["pillar"]].append(r)

    pillars = ["markov", "ca_sync", "grid2d", "deep_trace", "python_ctrl"]
    print("\n=== FrontierLang-Bench Cross-Lab Summary ===")
    hdr = f"{'Model:Effort':<26} {'OOD_All':<11} {'markov':<9} {'ca_sync':<9} {'grid2d':<9} {'deep_tr':<9} {'py_ctrl':<9} {'MedThk':<8} {'Tools':<5}"
    print(hdr)
    print("-" * len(hdr))
    for (model, effort), pmap in sorted(by_me.items()):
        ood_rows = [r for p in pillars[:4] for r in pmap.get(p, [])]
        ood_p = sum(1 for r in ood_rows if r.get("passed"))
        ood_n = len(ood_rows)
        ood_s = f"{ood_p:>2}/{ood_n:<2} ({100*ood_p/ood_n:4.0f}%)" if ood_n else "-"
        cols = []
        for p in pillars:
            grp = pmap.get(p, [])
            if grp:
                gp = sum(1 for r in grp if r.get("passed"))
                cols.append(f"{gp}/{len(grp)}")
            else:
                cols.append("-")
        thks = sorted(int(r.get("thinking_tokens", 0)) for r in ood_rows)
        med_thk = thks[len(thks) // 2] if thks else 0
        tools = sum(1 for r in ood_rows + pmap.get("python_ctrl", []) if r.get("used_tools"))
        label = f"{model}:{effort}"
        print(
            f"{label:<26} {ood_s:<11} {cols[0]:<9} {cols[1]:<9} {cols[2]:<9} {cols[3]:<9} {cols[4]:<9} {med_thk:<8} {tools:<5}"
        )


def parse_spec(s: str) -> tuple[str, str]:
    if ":" not in s:
        raise ValueError(f"Expected model:effort, got {s!r}")
    m, e = s.split(":", 1)
    if m not in MODEL_SPECS:
        raise ValueError(f"Unknown model {m!r}")
    return (m, e)


def main() -> int:
    ap = argparse.ArgumentParser(description="Study 02 FrontierLang-Bench cross-lab runner")
    ap.add_argument("--specs", nargs="*", default=[], help="List of model:effort pairs")
    ap.add_argument("--pillars", nargs="*", default=None, help="Subset of pillars (default: all 4 OOD)")
    ap.add_argument("--include-python-ctrl", action="store_true", help="Also include 22 matched Python controls")
    ap.add_argument("--python-ctrl-only", action="store_true", help="Run ONLY the 22 matched Python controls")
    ap.add_argument("--seed-neon-screen", action="store_true", help="Seed verified gemini-4-neon:medium 32 core rows")
    ap.add_argument("--out", default="results/frontier_eval.jsonl", help="Output checkpoint JSONL path")
    ap.add_argument("--google-conc", type=int, default=6)
    ap.add_argument("--anthropic-conc", type=int, default=4)
    ap.add_argument("--openai-conc", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=330)
    args = ap.parse_args()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = STUDY_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.seed_neon_screen:
        added = seed_neon_medium_from_screens(out_path)
        print(f"Seeded {added} verified gemini-4-neon:medium core rows into {out_path}.")

    if not args.specs:
        summarize_frontier(out_path)
        return 0

    if args.python_ctrl_only:
        items = get_frontier_items(pillars=["python_ctrl"], include_python_ctrl=False)
    else:
        items = get_frontier_items(pillars=args.pillars, include_python_ctrl=args.include_python_ctrl)

    completed = load_completed_keys(out_path)
    work_by_bucket: dict[str, list[tuple[dict[str, Any], str, str]]] = defaultdict(list)

    for spec in args.specs:
        model, effort = parse_spec(spec)
        bucket = MODEL_SPECS[model]["quota_bucket"]
        for it in items:
            pillar = it.get("pillar") or PILLAR_BY_TASK[it["task_id"]]
            key = (pillar, it["task_id"], model, effort)
            if key in completed:
                continue
            it_copy = dict(it)
            it_copy["pillar"] = pillar
            work_by_bucket[bucket].append((it_copy, model, effort))

    total_todo = sum(len(v) for v in work_by_bucket.values())
    print(f"Loaded {len(completed)} completed records; {total_todo} jobs pending across {dict((k, len(v)) for k, v in work_by_bucket.items())}.")
    if total_todo == 0:
        summarize_frontier(out_path)
        return 0

    conc_map = {
        "google": args.google_conc,
        "anthropic": args.anthropic_conc,
        "openai": args.openai_conc,
    }
    write_lock = threading.Lock()
    quota_hits: dict[str, QuotaExhaustedError] = {}
    stop_events = {b: threading.Event() for b in work_by_bucket}

    def run_bucket(bucket: str, jobs: list[tuple[dict[str, Any], str, str]]) -> None:
        stop_ev = stop_events[bucket]

        def worker(job: tuple[dict[str, Any], str, str]) -> None:
            it, model, effort = job
            if stop_ev.is_set():
                return
            try:
                rec = run_single_item(it, model, effort, args.timeout)
                rec["pillar"] = it["pillar"]
            except QuotaExhaustedError as qerr:
                stop_ev.set()
                with write_lock:
                    if bucket not in quota_hits:
                        quota_hits[bucket] = qerr
                        print(
                            f"\n[QUOTA_HIT] bucket={bucket} reset_seconds={qerr.reset_seconds} :: {qerr.raw_message[:220]}",
                            flush=True,
                        )
                return
            with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                status = "PASS" if rec["passed"] else f"FAIL({rec.get('error_type')})"
                print(
                    f"[{bucket}] {model}:{effort} | {rec['pillar']}::{rec['task_id']} -> {status} "
                    f"({rec['num_passed']}/{rec['num_total']}, thk={rec.get('thinking_tokens',0)}, "
                    f"out={rec.get('output_tokens',0)}, {rec.get('duration_seconds',0):.1f}s)",
                    flush=True,
                )

        max_w = max(1, min(conc_map.get(bucket, 4), len(jobs)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
            futs = [ex.submit(worker, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    threads = [
        threading.Thread(target=run_bucket, args=(b, jobs), daemon=False)
        for b, jobs in work_by_bucket.items()
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    summarize_frontier(out_path)
    if quota_hits:
        print("\n=== QUOTA PAUSE REPORT ===")
        for b, err in quota_hits.items():
            print(json.dumps({"quota_bucket": b, "reset_seconds": err.reset_seconds, "message": err.raw_message[:240]}))
        return 42
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
