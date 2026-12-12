"""Phase 3 offline audit, MILP repair analysis, and cross-lab statistical synthesis.

Replays and SHA-256-verifies all Phase 3 JSONL logs without modifying any archived
Study 03 (`apex_crosslab.jsonl`) or Astra 6.3 (`v2_*.jsonl`, `weave_*.jsonl`) files.
Writes consolidated machine-readable metrics to `results/phase3_summary.json`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

from scipy.stats import false_discovery_control, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.stats import exact_mcnemar_p, wilson_ci
from analysis.weave_repair import nearest
from benchmarks.weave_phase3 import generate_networks
from harness.study3_runner import TRACK_LOADERS

RESULTS = ROOT / "results"

PHASE3_FILES = (
    "phase3_apex_astra63.jsonl",
    "phase3_apex_carbon_rem.jsonl",
    "phase3_v2_astra63_med.jsonl",
    "phase3_v2_neon_med.jsonl",
    "phase3_py_controls_openai.jsonl",
    "phase3_py_controls_google.jsonl",
    "phase3_weave_astra63.jsonl",
    "phase3_weave_neon.jsonl",
    "phase3_neon_high_wall.jsonl",
)

W3_ASTRA_CONTRASTS = [
    ("w3_all_split", "w3_all_chrono"),
    ("w3_even_chrono", "w3_even_rule"),
    ("w3_even_split", "w3_even_chrono"),
    ("w3_endpoints", "w3_even_chrono"),
    ("w3_endpoints", "w3_even_split"),
    ("w3_even_chrono", "w3_py_literal"),
    ("w3_even_rule", "w3_all_chrono"),
]


def _rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_ci(k, n) if n else (0.0, 0.0)
    return {
        "passed": k,
        "n": n,
        "pct": round(100.0 * k / n, 1) if n else 0.0,
        "wilson95": [round(lo, 4), round(hi, 4)],
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(1 for r in rows if r["passed"])
    complete = [r for r in rows if r["api_ok"]]
    errs = dict(Counter(r["error_type"] for r in rows if not r["passed"]))
    return {
        **_rate(passed, len(rows)),
        "returned": _rate(passed, len(complete)),
        "errors": errs,
        "median_seconds_returned": round(median(r["duration_seconds"] for r in complete), 2) if complete else None,
        "median_output_tokens_returned": int(median(r["output_tokens"] for r in complete)) if complete else None,
        "median_thinking_tokens_returned": int(median(r.get("thinking_tokens", 0) for r in complete)) if complete else None,
        "tasks": {r["task_id"]: ("pass" if r["passed"] else (r["error_type"] or "fail")) for r in rows},
    }


def _paired_binary(left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]]) -> dict[str, Any]:
    common = sorted(left.keys() & right.keys())
    pairs = [(left[k], right[k]) for k in common]

    def _tbl(ab: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        l_only = sum(l["passed"] and not r["passed"] for l, r in ab)
        r_only = sum(r["passed"] and not l["passed"] for l, r in ab)
        both = sum(l["passed"] and r["passed"] for l, r in ab)
        neither = len(ab) - l_only - r_only - both
        return {
            "n": len(ab),
            "left_passed": l_only + both,
            "right_passed": r_only + both,
            "left_only": l_only,
            "right_only": r_only,
            "both": both,
            "neither": neither,
            "p": float(exact_mcnemar_p(l_only, r_only)),
        }

    complete = [(l, r) for l, r in pairs if l["api_ok"] and r["api_ok"]]
    res = {**_tbl(pairs), "returned_pairs": _tbl(complete)}
    # Token ratio on returned pairs
    if complete:
        ratios = [
            l["output_tokens"] / max(1, r["output_tokens"])
            for l, r in complete
            if l["output_tokens"] > 0 and r["output_tokens"] > 0
        ]
        if ratios:
            res["median_token_ratio_left_over_right"] = round(median(ratios), 2)
            diffs = [l["output_tokens"] - r["output_tokens"] for l, r in complete]
            if any(d != 0 for d in diffs) and len(diffs) >= 5:
                try:
                    w = wilcoxon(diffs, zero_method="wilcox")
                    res["token_wilcoxon_p"] = float(w.pvalue)
                except ValueError:
                    res["token_wilcoxon_p"] = None
    return res


def _exact_signed_rank(a: dict[str, int], b: dict[str, int]) -> dict[str, Any]:
    keys = sorted(a.keys() & b.keys())
    diffs = [a[k] - b[k] for k in keys]
    nz = [x for x in diffs if x != 0]
    if not nz:
        return {"p": 1.0, "n": len(diffs), "nonzero": 0, "median_left_minus_right": 0.0}
    if len(nz) <= 20:
        ranks = rankdata([abs(x) for x in nz]).tolist()
        observed = abs(sum(w if d > 0 else -w for w, d in zip(ranks, nz)))
        extreme = sum(
            abs(sum(s * w for s, w in zip(signs, ranks))) >= observed - 1e-12
            for signs in product((-1, 1), repeat=len(nz))
        )
        pval = extreme / (2 ** len(nz))
    else:
        pval = float(wilcoxon(nz).pvalue)
    return {
        "p": float(pval),
        "n": len(diffs),
        "nonzero": len(nz),
        "median_left_minus_right": float(median(diffs)),
    }


def load_and_audit_phase3() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load all existing Phase 3 JSONL records, verifying SHA-256 prompts, zero tools, and exact replay."""
    all_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, str, str]] = set()
    track_cache: dict[str, dict[str, Any]] = {}
    audit = {
        "files_present": [],
        "total_records": 0,
        "replayed_ok": 0,
        "timeouts": 0,
        "tool_violations": 0,
        "unknown_tools": 0,
        "prompt_hash_checked": 0,
    }

    for fname in PHASE3_FILES:
        path = RESULTS / fname
        if not path.exists():
            continue
        audit["files_present"].append(fname)
        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            tr, tid = row["track"], row["task_id"]
            if tr not in track_cache:
                track_cache[tr] = {it.task_id: it for it in TRACK_LOADERS[tr]()}
            item = track_cache[tr][tid]

            # Strict prompt hash verification
            if "prompt_sha256" in row:
                expected_sha = hashlib.sha256(item.prompt.encode()).hexdigest()
                if row["prompt_sha256"] != expected_sha:
                    raise ValueError(f"Prompt SHA mismatch in {fname}:{line_no} ({tr}/{tid})")
                audit["prompt_hash_checked"] += 1

            # Zero-tool & replay verification
            if not row["api_ok"]:
                if row["error_type"] != "TimeoutError" or row["passed"]:
                    raise ValueError(f"Unexpected non-timeout API failure in {fname}:{line_no}: {row['error_type']}")
                audit["timeouts"] += 1
                if row["used_tools"] is None:
                    audit["unknown_tools"] += 1
            else:
                if row["used_tools"] is True:
                    audit["tool_violations"] += 1
                    raise ValueError(f"Tool violation in {fname}:{line_no} ({row['model']} {tr}/{tid})")
                if row["used_tools"] is not False:
                    raise ValueError(f"Invalid used_tools={row['used_tools']} in {fname}:{line_no}")
                # Offline replay check (skip slow subprocess for py_control/w3_py_algo? No — run ALL!)
                replayed = item.evaluator(row["raw_response"])
                if replayed["passed"] != row["passed"] or replayed["error_type"] != row["error_type"]:
                    raise ValueError(
                        f"Replay mismatch in {fname}:{line_no} ({tr}/{tid}): "
                        f"saved=({row['passed']},{row['error_type']}) vs replayed=({replayed['passed']},{replayed['error_type']})"
                    )
                audit["replayed_ok"] += 1

            dedup = (fname, row["model"], row["effort"], tr, tid)
            if dedup in seen_keys:
                raise ValueError(f"Duplicate key in {fname}: {dedup}")
            seen_keys.add(dedup)
            row["_source_file"] = fname
            all_rows.append(row)

    audit["total_records"] = len(all_rows)
    return all_rows, audit


def compute_w3_repairs(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute exact MILP minimum switch flips and stage-by-stage diffs for all w3_* routing rows."""
    nets = {n["id"]: n for n in generate_networks()}
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        tr = r["track"]
        if not tr.startswith("w3_") or tr == "w3_py_algo":
            continue
        if not r["api_ok"] or r["error_type"] == "ParseError":
            continue
        prof = f"{r['model']}:{r['effort']}"
        tid = r["task_id"]
        net = nets[tid]
        src = [" ".join(s.split()) for s in r["extracted"].splitlines() if s.strip()]
        if r["passed"]:
            out[prof][tr][tid] = {
                "minimum_flips": 0,
                "lane_errors": 0,
                "stage_diffs_vs_ref": [],
            }
            continue
        masks = [s.split()[1] for s in src]
        changes, witness = nearest(32, net["strides"], net["vectors"][-1], masks)
        # Stage-by-stage diff vs the supplied reference path
        stage_diffs = []
        for idx, (ref_l, got_l) in enumerate(zip(net["masks"], src), 1):
            if ref_l != got_l:
                bit_errs = sum(a != b for a, b in zip(ref_l.split()[1], got_l.split()[1]))
                stage_diffs.append({"stage": idx, "bit_errors": bit_errs})
        out[prof][tr][tid] = {
            "minimum_flips": len(changes),
            "lane_errors": r.get("details", {}).get("mismatches", None),
            "stage_diffs_vs_ref": stage_diffs,
        }
    return {p: {t: dict(v) for t, v in ts.items()} for p, ts in out.items()}


def build_unified_apex_leaderboard(p3_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge archived apex_crosslab.jsonl + Phase 3 apex_astra63 & apex_carbon_rem for complete 6-model table."""
    by_profile: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    archived_path = RESULTS / "apex_crosslab.jsonl"
    if archived_path.exists():
        for raw in archived_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            r = json.loads(raw)
            if r.get("api_ok") or r.get("error_type") == "TimeoutError":
                prof = f"{r['model']}:{r['effort']}"
                by_profile[prof][r["task_id"]] = r

    for r in p3_rows:
        if r["_source_file"] in ("phase3_apex_astra63.jsonl", "phase3_apex_carbon_rem.jsonl"):
            prof = f"{r['model']}:{r['effort']}"
            by_profile[prof][r["task_id"]] = r

    leaderboard = {}
    for prof, tasks_map in sorted(by_profile.items()):
        rows = list(tasks_map.values())
        by_track = defaultdict(list)
        for r in rows:
            by_track[r["track"]].append(r)
        q_mpc = by_track["apex_q_synth"] + by_track["apex_mpc_synth"]
        leaderboard[prof] = {
            "overall": _summarize_rows(rows),
            "q_plus_mpc_synth": _summarize_rows(q_mpc),
            "by_track": {tr: _summarize_rows(rs) for tr, rs in sorted(by_track.items())},
        }

    # Task hardness across all complete 24/24 models
    complete_models = [p for p, d in leaderboard.items() if d["overall"]["n"] == 24]
    task_pass_counts = {}
    all_tids = sorted({tid for p in complete_models for tid in by_profile[p]})
    for tid in all_tids:
        passed_by = [p for p in complete_models if by_profile[p][tid]["passed"]]
        failed_by = [p for p in complete_models if not by_profile[p][tid]["passed"]]
        task_pass_counts[tid] = {
            "passed": len(passed_by),
            "total_complete_models": len(complete_models),
            "passed_by": passed_by,
            "failed_by": failed_by,
        }

    # Pairwise McNemar across complete 24/24 models vs gpt-6.2-astra:medium and gemini-4-neon:medium
    pairwise = {}
    if "gpt-6.2-astra:medium" in by_profile and "gpt-6.3-astra:medium" in by_profile:
        pairwise["gpt-6.2-astra__vs__gpt-6.3-astra"] = _paired_binary(
            by_profile["gpt-6.2-astra:medium"], by_profile["gpt-6.3-astra:medium"]
        )
    if "gemini-4-neon:medium" in by_profile and "gpt-6.3-astra:medium" in by_profile:
        pairwise["gemini-4-neon__vs__gpt-6.3-astra"] = _paired_binary(
            by_profile["gemini-4-neon:medium"], by_profile["gpt-6.3-astra:medium"]
        )
    if "gemini-4-neon:medium" in by_profile and "gemini-4-carbon:medium" in by_profile:
        pairwise["gemini-4-neon__vs__gemini-4-carbon"] = _paired_binary(
            by_profile["gemini-4-neon:medium"], by_profile["gemini-4-carbon:medium"]
        )

    return {
        "complete_24_models": complete_models,
        "leaderboard": leaderboard,
        "task_hardness_complete_models": task_pass_counts,
        "pairwise": pairwise,
    }


def run_analysis() -> dict[str, Any]:
    rows, audit = load_and_audit_phase3()
    repairs = compute_w3_repairs(rows)

    # Organize Phase 3 rows by profile -> track -> task_id
    by_prof: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        prof = f"{r['model']}:{r['effort']}"
        by_prof[prof][r["track"]][r["task_id"]] = r

    # 1. Cross-lab v2 analysis (24 direct + 24 guided across 6 languages)
    v2_section: dict[str, Any] = {"profiles": {}, "comparisons": {}}
    for prof in ("gpt-6.3-astra:medium", "gemini-4-neon:medium"):
        if "v2_direct" in by_prof[prof] and "v2_guided" in by_prof[prof]:
            d_rows = list(by_prof[prof]["v2_direct"].values())
            g_rows = list(by_prof[prof]["v2_guided"].values())
            langs = sorted({r["language"] for r in d_rows})
            v2_section["profiles"][prof] = {
                "v2_direct": _summarize_rows(d_rows),
                "v2_guided": _summarize_rows(g_rows),
                "by_language": {
                    lang: {
                        "direct": _summarize_rows([r for r in d_rows if r["language"] == lang]),
                        "guided": _summarize_rows([r for r in g_rows if r["language"] == lang]),
                    }
                    for lang in langs
                },
                "direct_vs_guided": _paired_binary(by_prof[prof]["v2_direct"], by_prof[prof]["v2_guided"]),
            }
    if "gpt-6.3-astra:medium" in v2_section["profiles"] and "gemini-4-neon:medium" in v2_section["profiles"]:
        for tr in ("v2_direct", "v2_guided"):
            v2_section["comparisons"][f"astra63__vs__neon__{tr}"] = _paired_binary(
                by_prof["gpt-6.3-astra:medium"][tr], by_prof["gemini-4-neon:medium"][tr]
            )

    # 2. Phase 3 PotetoWeave mechanistic analysis
    w3_section: dict[str, Any] = {
        "profiles": {},
        "astra_contrasts": {},
        "cross_lab_contrasts": {},
        "stage_error_attribution": {},
    }
    for prof in ("gpt-6.3-astra:medium", "gemini-4-neon:medium"):
        w3_tracks = {tr: rs for tr, rs in by_prof[prof].items() if tr.startswith("w3_") and tr != "w3_py_algo"}
        if not w3_tracks:
            continue
        prof_summary = {}
        for tr, rs in sorted(w3_tracks.items()):
            s = _summarize_rows(list(rs.values()))
            rep_map = repairs.get(prof, {}).get(tr, {})
            if rep_map:
                s["median_flips"] = float(median(v["minimum_flips"] for v in rep_map.values()))
                s["mean_flips"] = round(sum(v["minimum_flips"] for v in rep_map.values()) / len(rep_map), 2)
                s["max_flips"] = max(v["minimum_flips"] for v in rep_map.values())
                # Stage error counts
                stage_counts = Counter()
                for v in rep_map.values():
                    for sd in v["stage_diffs_vs_ref"]:
                        stage_counts[sd["stage"]] += 1
                if stage_counts:
                    w3_section["stage_error_attribution"].setdefault(prof, {})[tr] = {
                        str(k): stage_counts[k] for k in sorted(stage_counts)
                    }
            prof_summary[tr] = s
        w3_section["profiles"][prof] = prof_summary

    # Astra 6.3 pre-registered contrasts (N=20) with BH FDR
    astra_w3 = by_prof.get("gpt-6.3-astra:medium", {})
    astra_rep = repairs.get("gpt-6.3-astra:medium", {})
    acc_tests = []
    rep_tests = []
    for a, b in W3_ASTRA_CONTRASTS:
        if a in astra_w3 and b in astra_w3:
            c = _paired_binary(astra_w3[a], astra_w3[b])
            if a in astra_rep and b in astra_rep:
                flips_a = {k: v["minimum_flips"] for k, v in astra_rep[a].items()}
                flips_b = {k: v["minimum_flips"] for k, v in astra_rep[b].items()}
                rc = _exact_signed_rank(flips_a, flips_b)
                c["repair_cost"] = rc
                rep_tests.append(rc)
            w3_section["astra_contrasts"][f"{a}__vs__{b}"] = c
            acc_tests.append(c)
    if acc_tests:
        for test, q in zip(acc_tests, false_discovery_control([t["p"] for t in acc_tests], method="bh")):
            test["q_bh"] = float(q)
    if rep_tests:
        for test, q in zip(rep_tests, false_discovery_control([t["p"] for t in rep_tests], method="bh")):
            test["q_bh"] = float(q)

    # Cross-lab PotetoWeave contrasts (shared seeds between Astra 6.3 and Neon)
    neon_w3 = by_prof.get("gemini-4-neon:medium", {})
    neon_rep = repairs.get("gemini-4-neon:medium", {})
    cl_tests = []
    for tr in ("w3_all_split", "w3_all_chrono", "w3_even_chrono", "w3_even_rule", "w3_py_literal", "w3_endpoints"):
        if tr in astra_w3 and tr in neon_w3:
            common = sorted(astra_w3[tr].keys() & neon_w3[tr].keys())
            if common:
                c = _paired_binary(astra_w3[tr], neon_w3[tr])
                if tr in astra_rep and tr in neon_rep:
                    fa = {k: astra_rep[tr][k]["minimum_flips"] for k in common if k in astra_rep[tr] and k in neon_rep[tr]}
                    fb = {k: neon_rep[tr][k]["minimum_flips"] for k in common if k in astra_rep[tr] and k in neon_rep[tr]}
                    if fa:
                        c["repair_cost"] = _exact_signed_rank(fa, fb)
                w3_section["cross_lab_contrasts"][tr] = c
                cl_tests.append(c)
    if cl_tests:
        for test, q in zip(cl_tests, false_discovery_control([t["p"] for t in cl_tests], method="bh")):
            test["q_bh"] = float(q)

    # 3. Python algorithmic & ApexReal controls
    py_controls = {}
    for prof in ("gpt-6.3-astra:medium", "gemini-4-neon:medium"):
        for tr in ("py_control", "w3_py_algo"):
            if tr in by_prof[prof]:
                py_controls.setdefault(prof, {})[tr] = _summarize_rows(list(by_prof[prof][tr].values()))

    # 4. High-effort wall stress test
    high_wall = {}
    if "gemini-4-neon:high" in by_prof:
        for tr, rs in sorted(by_prof["gemini-4-neon:high"].items()):
            high_wall[tr] = _summarize_rows(list(rs.values()))

    summary = {
        "audit": audit,
        "unified_apex": build_unified_apex_leaderboard(rows),
        "v2_crosslab": v2_section,
        "weave_phase3": w3_section,
        "python_controls": py_controls,
        "high_effort_wall": high_wall,
    }
    return summary


if __name__ == "__main__":
    summary = run_analysis()
    out_path = RESULTS / "phase3_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Audit:", summary["audit"])
    print("\n=== Unified ApexReal-Bench Leaderboard (24 tasks) ===")
    for prof, d in summary["unified_apex"]["leaderboard"].items():
        ov = d["overall"]
        qm = d["q_plus_mpc_synth"]
        print(f"  {prof:24s}: {ov['passed']:2d}/{ov['n']:2d} ({ov['pct']:5.1f}%) | Q+MPC={qm['passed']:2d}/{qm['n']:2d} | med_tok={ov['median_output_tokens_returned']}")
    print("\n=== Phase 3 Astra 6.3 PotetoWeave Contrasts (N=20) ===")
    for name, c in summary["weave_phase3"]["astra_contrasts"].items():
        rc = c.get("repair_cost", {})
        rc_s = f" | flips med_diff={rc.get('median_left_minus_right')} p={rc.get('p', 1):.5f} q={rc.get('q_bh', 1):.5f}" if rc else ""
        print(f"  {name:34s}: {c['left_passed']:2d} vs {c['right_passed']:2d} (L_only={c['left_only']:2d} R_only={c['right_only']:2d}) p={c['p']:.5f} q={c.get('q_bh', 1):.5f}{rc_s}")
    if summary["weave_phase3"]["cross_lab_contrasts"]:
        print("\n=== Phase 3 Cross-Lab PotetoWeave (Astra 6.3 vs Neon) ===")
        for tr, c in summary["weave_phase3"]["cross_lab_contrasts"].items():
            print(f"  {tr:16s} (n={c['n']:2d}): Astra={c['left_passed']:2d}/{c['n']} vs Neon={c['right_passed']:2d}/{c['n']} | p={c['p']:.5f} q={c.get('q_bh', 1):.5f} | tok_ratio={c.get('median_token_ratio_left_over_right')}")
