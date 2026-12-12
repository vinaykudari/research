# Study 03 | When partial traces fail to help program synthesis

## Main finding

Astra 6.3 produced incorrect, executable switch programs on **11 of 12 fresh networks at medium effort** when given the initial vector, target and two valid intermediate vectors. Giving it three more intermediate rows on those same networks raised exact success from 1/12 to 6/12. All responses finished within the 180-second limit. The paired accuracy result remains inconclusive (two-sided exact McNemar p = 0.125, BH q = 0.20).

A useful distinction emerges between **finding a route** and **writing down a known route**. In an exploratory low-effort experiment, Astra reproduced every fully specified route in either of two output formats. It failed every network when only every second stage was supplied. A short decoding rule restored 7/12 exact programs. This gives us a small, executable example where a model struggles even when a local solution exists.

[Audited summary](results/v2_summary.json) · [Task definitions](benchmarks/apex_v2.py) · [Routing follow-up](benchmarks/weave_trace.py) · [Reproduction](README.md)

## Motivation and scope

The [original handoff](HANDOFF_ASTRA_6_3.md) proposed that global coupling and a lack of local progress could explain frontier failures. Its [archived results](results/study3_summary.json) include 31 timeouts among 37 Apex failures. That makes it difficult to distinguish an incorrect program from an unfinished search. The original Python controls cover tracing and tile algorithms. They do not establish how well models can synthesize equally constrained programs in a familiar language.

This continuation adds six small, executable domain-specific languages. All use real programming operations. Their instruction sets and instances are synthetic. We have no measurement of training-set exposure or model internals. The tasks measure constrained synthesis and execution under the supplied prompts.

## Six languages and 24 paired tasks

Each task has a direct prompt and one with intermediate information from a valid implementation. The verifier, target and budget are identical across the pair. Guidance is optional and can vary greatly in how much work it removes. Reference programs establish feasibility. Verification accepts alternative programs.

| Language | Program and exact check | Additional information | Astra low, direct | Guided |
|---|---|---|---:|---:|
| [PotetoSuperopt](languages/potetosuperopt.py) | One-register byte arithmetic, rotations and XOR. Compare all 256 outputs. | Four probe values after each pair of instructions | 2/4 | 4/4 |
| [PotetoWeave](languages/potetoweave.py) | SIMD switch masks. Routing distinct lane IDs determines the permutation on arbitrary data. | Lane order after every second stage | 1/4 | 0/4 |
| [PotetoTap](languages/potetotap.py) | Shared shift/add/subtract graph for multiple filter coefficients. Propagate integer coefficients of an arbitrary sample. | Coefficients of reusable wires | 2/4 | 4/4 |
| [PotetoCAM](languages/potetocam.py) | First-match ternary rules for dispatching events to queues. Enumerate all input codes. | First-matched input groups in rule order | 3/4 | 3/4 |
| [PotetoRelay](languages/potetorelay.py) | Compact a partially specified stream controller. Exhaust the reachable product of specification and candidate states. | A valid grouping of specification states | 3/4 | 4/4 |
| [PotetoPipe](languages/potetopipe.py) | Modulo scheduling of pipelined loops. Check every port residue and loop-carried dependence. | Coarse issue windows | 2/4 | 1/4 |
| **Total** | | | **13/24** | **16/24** |

Astra low scored 54.2% direct (95% Wilson interval 35.1–72.1%) and 66.7% guided (46.7–82.0%). Six pairs improved and three regressed (p = 0.508, q = 0.677). Direct failures comprised seven incorrect programs, one response giving no source program and three timeouts. All eight guided failures were incorrect programs. **Among the 21 pairs where both calls returned, each condition won three pairs.** Timeouts account for the net pass gain. Pooling these heterogeneous hints obscures the language-specific results.

Gemini 4 Neon low ran on the third task of each language. It passed 5/6 direct and 6/6 guided. Its only direct miss was a timeout on `arx03`. This small secondary sample includes a successful direct solution to `wv03`, which Astra missed. The samples and requested effort levels do not support a model ranking. [Astra records](results/v2_pilot.jsonl) · [Neon records](results/v2_neon.jsonl)

### Which budgets are tight?

* **Byte programs** have minimum lengths 6, 8, 10 and 12. Every instruction has an inverse in the same alphabet. Breadth-first balls from the identity and target intersect on every feasible path within the budget. Minimizing the sum of distances over intersections proves optimality. The largest case visits 179,390 distinct permutations per side.
* **Controllers** require 6, 8, 10 and 12 states. For each case we check reachability and exhibit that many specification states with pairwise conflicting future outputs. Two such histories cannot end in the same implementation state. The reference attains the bound. A failing controller yields a shortest distinguishing word, for example `000000` for Astra's direct `rl04`.
* **Loops** fill each port once per residue, attaining the throughput bound from the number of jobs per port. This proves minimum initiation period. The issue horizon is a separate constraint.
* **Other bounds** are witness budgets or a fixed hardware topology. For example, exhaustive search verifies that `cam01` needs only five rules despite a six-rule reference. The rule search may extend a correct next pattern to a larger monochromatic set of remaining inputs because doing so only removes obligations from the suffix. We make no optimality claim for other dispatch tables or filter graphs.

## The PotetoWeave experiment

Each six-line program sets 96 binary switches across 32 lanes. At stride `d`, each pair of slots `i` and `i XOR d` either swaps or passes through. We independently permute the five power-of-two strides and repeat the first as the sixth. Uniformly sampled mask bits produce reachable targets. The new instances are distinct from the initial four screening problems.

![Per-network passes and minimum switch repairs](figures/fig4_weave.png)

### Exploration on identical networks at low effort

| Information supplied | Exact success | Wilson 95% | Median seconds | Median switches to repair |
|---|---:|---:|---:|---:|
| [Initial and final vectors](results/weave_endpoints.jsonl) | 4/12 | 13.8–60.9% | 52.36 | 1 |
| [Also stages 2 and 4](results/weave_partial.jsonl) | 0/12 | 0–24.3% | 18.32 | 4.5 |
| [Stages 2 and 4 plus decoding rule](results/weave_rule.jsonl) | 7/12 | 32.0–80.7% | 16.44 | 0 |
| [Every stage, bit masks](results/weave_trace.jsonl) | 12/12 | 75.8–100% | 9.98 | 0 |
| [Every stage, explicit lower lane indices](results/weave_trace.jsonl) | 12/12 | 75.8–100% | 11.66 | 0 |

Every call returned a program. The difference between endpoints and partial traces is uncertain (p = 0.125, q = 0.20). Partial traces versus full masks gave p = 0.00049, q = 0.00391. Adding the decoding rule to the partial prompt gave p = 0.01563, q = 0.04167. These comparisons were selected during exploration. The full-trace conditions explicitly required reproduction of all stages and used a different row layout. Rescoring them on final output alone gives the same results. The follow-up below controls that prompt difference.

**Why this result matters.** Each two-stage block has distinct strides `a,b`. The first switch flips the position bit `a`, which the second stage leaves alone. For each lower slot of the first stage, look up its starting value in the block's final vector. Its new position reveals the first switch. Work backwards for the second switch using bit `b`. Thus two supplied checkpoints split the routing task into three independently solvable blocks. [The decoder](languages/potetoweave.py) implements this rule, and the tests reconstruct all supplied block boundaries. Systematic failures here challenge the suggestion that failure requires a global search with no local progress. Cross-row lookup, tracking positions and composing exact outputs are candidate sources of difficulty. The data do not isolate an attention mechanism.

### Fresh paired test at medium effort

The [local design record](benchmarks/WEAVE_HOLDOUT.md) specified the next 12 seeds before running this batch. Only the presence of the three odd-numbered intermediate rows changes within a pair. All hints are optional. Any route realizing the final permutation passes. The two prompts for each network were queued together with alternating dispatch order.

| Optional rows | Passed | Wilson 95% | Median seconds | Median switches to repair |
|---|---:|---:|---:|---:|
| Stages 2 and 4 | 1/12 | 1.5–35.4% | 18.17 | 1.5 |
| Stages 1 through 5 | 6/12 | 25.4–74.6% | 10.82 | 0.5 |

Six networks passed only with full rows, one only with partial rows, and five failed both. All 17 failures were valid programs producing wrong permutations. The direction agrees with exploration, but the primary paired test is inconclusive. Seeds, instructions and effort changed between batches. Comparing the two batches cannot identify an effort effect. [Holdout records](results/weave_holdout.jsonl)

### Distance to any correct program

Comparing to one reference can penalize alternate correct routes. Instead, the [repair solver](analysis/weave_repair.py) enumerates paths from each input to its required destination and uses binary integer programming to occupy every slot once per layer. Each switch has only two incident lanes. Occupancy forces both to agree on the switch setting. Charge one unit per lane whenever its path disagrees with a submitted switch and divide by two. We require solver optimality and replay each resulting program.

On the original three incorrect direct routing submissions the minima were 1, 3 and 8 flips. On the fresh medium-effort pairs, the median within-pair reduction with full rows was 1.5 flips (exploratory exact signed-rank p = 0.0215, q = 0.0258). This secondary measure describes proximity to a solution. The primary criterion remains exact execution.

## Audit and limitations

[Offline analysis](analysis/v2_stats.py) checks prompt hashes, task coverage, duplicate keys, CLI metadata and replay against recorded answers. Across 144 new attempts, 140 responses replayed with zero recorded tool violations. Four timed out with incomplete tool telemetry. The failure breakdown is 57 wrong answers, one parse failure and four timeouts. The CLI records the requested model and effort. It cannot independently attest to provider internals. The new attempts are separate from the earlier 429 records.

All new calls used a clean working directory, one prompt, no compiler feedback and a 180-second cap. These are resource-bounded scores. Durations reflect provider and local load as well as inference. Wall times are descriptive. We use task-level pairing, Wilson intervals, exact two-sided McNemar tests and Benjamini–Hochberg adjustment across eight accuracy contrasts. Six exploratory repair comparisons form a separate family using all sign assignments of nonzero paired differences with tied midranks. Small samples and perfect outcomes in some cells limit regression analysis. The observations are one draw per prompt. Neither individual lanes nor switches count as independent trials.

The next informative experiment would randomize the placement of identical intermediate rows, test the decoding rule on fresh seeds at fixed effort, and compare with a matched familiar-language encoding under the same resource constraints. A larger independent sample is needed to quantify the accuracy effect.
