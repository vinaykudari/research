"""Offline audit and paired analysis for the new languages and routing probes."""
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

from scipy.stats import false_discovery_control, rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.stats import exact_mcnemar_p, wilson_ci
from analysis.weave_repair import nearest
from benchmarks import apex_v2 as v2
from benchmarks.weave_trace import trace_tasks
from harness.study3_runner import TRACK_LOADERS

RESULTS = ROOT / "results"
FILES = ("v2_pilot", "v2_neon", "weave_trace", "weave_endpoints", "weave_partial",
         "weave_rule", "weave_holdout")
COMPARISONS = [("v2_direct", "v2_guided"), ("weave_endpoint", "weave_mask"),
               ("weave_endpoint", "weave_partial"), ("weave_partial", "weave_mask"),
               ("weave_mask", "weave_index"), ("weave_partial", "weave_rule"),
               ("weave_even", "weave_all")]


def verify(row, item):
    if hashlib.sha256(item.prompt.encode()).hexdigest() != row["prompt_sha256"]:
        raise ValueError("prompt changed")
    if row["timeout_seconds"] != 180 or row["language"] != item.language:
        raise ValueError("incompatible protocol")
    if not row["api_ok"]:
        if row["error_type"] != "TimeoutError" or row["passed"] or row["used_tools"] is not None:
            raise ValueError("transport error or invalid timeout record")
        return
    cli = row["cli"]
    expected = row["model"] + ("-" + row["effort"] if cli["provider"] == "agy" else "")
    if (row["used_tools"] is not False or cli["cli_model"] != expected
            or cli.get("effort", row["effort"]) != row["effort"] or cli.get("num_turns", 1) != 1):
        raise ValueError("check CLI metadata")
    result = item.evaluator(row["raw_response"])
    if any(result[k] != row[k] for k in result):
        raise ValueError(f"replay differs for {item.task_id}")


def load():
    tracks = {name for pair in COMPARISONS for name in pair}
    index = {(tr, it.task_id): it for tr in tracks for it in TRACK_LOADERS[tr]()}
    models = defaultdict(lambda: defaultdict(dict))
    for filename in FILES:
        for line in (RESULTS / (filename + ".jsonl")).read_text().splitlines():
            row = json.loads(line)
            tr, tid = row["track"], row["task_id"]
            verify(row, index[tr, tid])
            bucket = models[row["model"] + ":" + row["effort"]][tr]
            if tid in bucket:
                raise ValueError(f"duplicate {tid} on {tr}")
            bucket[tid] = row
    astra = "gpt-6.3-astra:"
    expected = {
        astra + "low": {"v2_direct", "v2_guided", "weave_mask", "weave_index",
                        "weave_endpoint", "weave_partial", "weave_rule"},
        astra + "medium": {"weave_even", "weave_all"},
        "gemini-4-neon:low": {"v2_direct", "v2_guided"},
    }
    if {m: set(ts) for m, ts in models.items()} != expected:
        raise ValueError("unexpected or missing profile")
    for m, ts in models.items():
        for tr, rs in ts.items():
            want = {k for t, k in index if t == tr and (m.startswith(astra) or k.endswith("03"))}
            if rs.keys() != want:
                raise ValueError(f"check {m} {tr} coverage")
    return models


def rate(k, n):
    return dict(passed=k, n=n, wilson95=[round(x, 4) for x in wilson_ci(k, n)] if n else None)


def summarize(rows):
    rows = list(rows)
    passed = sum(r["passed"] for r in rows)
    complete = [r for r in rows if r["api_ok"]]
    return dict(**rate(passed, len(rows)), returned=rate(passed, len(complete)),
                errors=dict(Counter(r["error_type"] for r in rows if not r["passed"])),
                median_seconds_returned=median(r["duration_seconds"] for r in complete) if complete else None,
                median_output_tokens_returned=median(r["output_tokens"] for r in complete) if complete else None,
                tasks={r["task_id"]: r["error_type"] or "pass" for r in rows})


def compare(left, right):
    if left.keys() != right.keys():
        raise ValueError("paired experiment incomplete")
    pairs = [(left[k], right[k]) for k in sorted(left)]
    def table(ab):
        a = sum(l["passed"] and not r["passed"] for l, r in ab)
        b = sum(r["passed"] and not l["passed"] for l, r in ab)
        both = sum(l["passed"] and r["passed"] for l, r in ab)
        return dict(n=len(ab), left_only=a, right_only=b, both=both,
                    neither=len(ab)-a-b-both, p=exact_mcnemar_p(a, b))
    complete = [(l, r) for l, r in pairs if l["api_ok"] and r["api_ok"]]
    return dict(**table(pairs), returned_pairs=table(complete))


def certificates():
    out = {}
    for t in v2.tasks():
        if not t.evaluate(t.reference)["passed"]:
            raise ValueError(t.id)
        cert = {"witness_lines": len(t.reference.splitlines()), "budget": t.budget}
        if t.id.startswith("arx"):
            cert.update(v2.arx.certificate(t.expected, t.budget))
        if t.id.startswith("rl"):
            spec, groups, _ = v2.expand(*v2.RELAY_CASES[int(t.id[-1])-1])
            cert.update(v2.relay.certificate(spec, [g[0] for g in groups]))
        if t.id == "cam01":
            cert.update(minimum=v2.cam.minimum(5, t.expected, t.budget))
        if t.id.startswith("pi"):
            loop = t.execute.__self__
            cert.update(period=loop.period, port_lower_bound=max(Counter(p for p, _ in loop.jobs).values()))
        out[t.id] = cert
    return out


def routing_audit(tracks):
    by_id = {t.id: t for t in (*v2.weave_tasks(), *trace_tasks("endpoint"), *trace_tasks("even"))}
    out = defaultdict(dict)
    for tr, rows in tracks.items():
        for tid, row in rows.items():
            if tid not in by_id or "mismatches" not in row.get("details", {}):
                continue
            t = by_id[tid]
            n, strides = t.execute.args
            src = [" ".join(s.split()) for s in row["extracted"].splitlines() if s.strip()]
            if tr == "weave_index":
                src = v2.weave.encode_indices(n, strides, src)
            final = t.evaluate("\n".join(src))
            if tr in ("weave_mask", "weave_index") and final["passed"] != row["passed"]:
                raise ValueError("full trace and endpoint scores differ, reanalyze separately")
            changes, fixed = nearest(n, strides, t.expected, [s.split()[1] for s in src])
            if not t.evaluate("\n".join(fixed))["passed"]:
                raise ValueError("invalid repair witness")
            out[tr][tid] = dict(lane_errors=final["details"]["mismatches"],
                                minimum_flips=len(changes), flips_zero_based=changes)
    return out


def signed_rank(a, b):
    """Exploratory paired repair costs. Enumerate signs with tied midranks."""
    diffs = [a[k]["minimum_flips"] - b[k]["minimum_flips"] for k in sorted(a.keys() & b.keys())]
    nz = [x for x in diffs if x]
    ranks = rankdata([abs(x) for x in nz]).tolist()
    observed = abs(sum(w if d > 0 else -w for w, d in zip(ranks, nz)))
    extreme = sum(abs(sum(s*w for s, w in zip(signs, ranks))) >= observed
                  for signs in product((-1, 1), repeat=len(nz)))
    return dict(p=extreme / 2**len(nz), n=len(diffs), nonzero=len(nz),
                median_left_minus_right=median(diffs))


def analyze(models):
    output = {}
    tests = []
    repair_tests = []
    for model, tracks in models.items():
        summary, languages, comparisons = {}, {}, {}
        for tr, rows in tracks.items():
            summary[tr] = summarize(rows.values())
            if tr.startswith("v2_"):
                languages[tr] = {lang: summarize(r for r in rows.values() if r["language"] == lang)
                                 for lang in sorted({r["language"] for r in rows.values()})}
        for a, b in COMPARISONS:
            if a in tracks and b in tracks:
                result = compare(tracks[a], tracks[b])
                comparisons[a + "__" + b] = result
                tests.append(result)
        routing = routing_audit(tracks)
        for a, b in COMPARISONS:
            if a.startswith("weave_") and a in routing and b in routing:
                test = signed_rank(routing[a], routing[b])
                comparisons[a + "__" + b]["repair_cost"] = test
                repair_tests.append(test)
        for tr, repairs in routing.items():
            if tr.startswith("weave_"):
                summary[tr]["median_flips"] = median(r["minimum_flips"] for r in repairs.values())
                summary[tr]["median_lane_errors"] = median(r["lane_errors"] for r in repairs.values())
        output[model] = dict(tracks=summary, languages=languages, paired=comparisons, routing=routing)
    for family in (tests, repair_tests):
        for test, q in zip(family, false_discovery_control([r["p"] for r in family], method="bh")):
            test["q_bh"] = float(q)
    rows = [r for tracks in models.values() for group in tracks.values() for r in group.values()]
    totals = dict(attempts=len(rows), replayed=sum(r["api_ok"] for r in rows),
                  errors=dict(Counter(r["error_type"] for r in rows if not r["passed"])),
                  violations=sum(r["used_tools"] is True for r in rows),
                  unknown_tools=sum(r["used_tools"] is None for r in rows))
    return dict(totals=totals, profiles=output, certificates=certificates())


if __name__ == "__main__":
    result = analyze(load())
    (RESULTS / "v2_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["totals"])
