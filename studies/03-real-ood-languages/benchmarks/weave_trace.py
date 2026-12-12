"""Paired follow-up. Eliminate routing search by specifying every stage."""
from functools import partial
from random import Random

from benchmarks.apex_v2 import Task
from languages.potetoweave import encode_indices, route

COMMON = """PotetoWeave routes a 32-lane SIMD vector. Write one instruction per stage.
At stride d the pairs are (i, i XOR d) for all lane positions i in 0..31 with
(i AND d) == 0. All pair exchanges in a stage are simultaneous. Positions start
at zero and refer to current slots, independent of the values occupying them.
Reproduce EVERY row of the supplied trace. Each row shows the full vector in
position order, starting with the initial vector and then after each stage."""
SYNTAX = {
    "mask": """Write 'swap MASK' where MASK has exactly 16 bits without spaces.
In increasing order of lower lane i, a 1 exchanges the pair, 0 leaves it alone.
For stride 2, swapping just (0,2) and (5,7) is written
swap 1001000000000000""",
    "index": """Write 'swap' followed by the space-separated decimal lower lane
indices i for the pairs exchanged, in any order. No repeats. For no swaps write
just 'swap'. For stride 2, swapping just (0,2) and (5,7) is written
swap 0 5""",
}


def decode(mode, strides, lines):
    if mode == "index":
        lines = encode_indices(32, strides, lines)
    route(32, strides, lines)  # validate the entire mask program
    return "".join(line.split()[1] for line in lines)


def trace_tasks(mode):
    holdout = mode in ("even", "all")
    for j in (range(12, 24) if holdout else range(12)):
        rng = Random(62940 + j)
        strides = rng.sample([1, 2, 4, 8, 16], 5)
        strides.append(strides[0])
        masks, indices, vectors = [], [], [list(range(32))]
        for d in strides:
            mask = f"{rng.getrandbits(16):016b}"
            masks.append("swap " + mask)
            low = [i for i in range(32) if not i & d]
            src = ["swap"] + [str(i) for i, bit in zip(low, mask) if bit == "1"]
            indices.append(" ".join(src))
            vectors.append(route(32, strides[:len(masks)], masks))
        trace = "\n".join(" ".join(map(str, row)) for row in vectors)
        if mode in ("endpoint", "partial", "rule") or holdout:
            statement = (COMMON.split("Reproduce")[0] + "Produce the given final vector from the initial vector. "
                         "Any intermediate vectors are allowed.\n" + SYNTAX["mask"] +
                         f"\nStrides in order {strides}\nInitial and final vectors\n" +
                         "\n".join(" ".join(map(str, row)) for row in (vectors[0], vectors[-1])))
            if holdout:
                statement += "\nOptional intermediate vectors from one solution\n" + "\n".join(
                    f"After stage {i} " + " ".join(map(str, vectors[i]))
                    for i in range(1, 6) if mode == "all" or i % 2 == 0)
            if mode in ("partial", "rule"):
                statement += ("\nOptional intermediate vectors from one solution after stages 2 and 4, respectively\n"
                              + "\n".join(" ".join(map(str, row)) for row in vectors[2:5:2]))
            if mode == "rule":
                statement += ("\nShortcut for each two-stage block with start vector S, end vector E and "
                              "distinct strides a then b. For each lower lane i of stride a, the first "
                              "mask bit is 1 iff S[i] occurs in E at a position with bit a set (position AND a "
                              "is nonzero). For each lower lane j of stride b, the second mask bit is 1 iff "
                              "E[j] occurs in S at a position with bit b set.")
            yield Task(f"trace{j+1:02}", "PotetoWeave", "Route from endpoints", statement,
                       "", "\n".join(masks), partial(route, 32, strides), vectors[-1], len(strides))
            continue
        statement = f"{COMMON}\n{SYNTAX[mode]}\nStrides in order {strides}\n{trace}"
        lines = masks if mode == "mask" else indices
        # Each row is a permutation of distinct values. The required exchanges
        # are unique, so checking the decoded switches checks the entire trace.
        expected = decode("mask", strides, masks)
        yield Task(f"trace{j+1:02}", "PotetoWeave", "Encode fixed switch trace",
                   statement, "", "\n".join(lines), partial(decode, mode, strides),
                   expected, len(strides))
