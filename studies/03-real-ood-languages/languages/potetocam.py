"""First-match ternary dispatch table for event classification."""
from itertools import product
import re

SPEC = """PotetoCAM classifies a fixed-width unsigned event code into a queue 0..3.
Each line is 'case PATTERN QUEUE'. PATTERN is one character per input bit, MSB
first, 0 or 1 for a required bit and * for don't care. QUEUE is a single digit.
Scan top down. The FIRST matching line returns its queue, even if that is 0.
If nothing matches, return 0. For width 3, these lines send 4 and 5 to queue 3,
6 and 7 to queue 1, and everything else to queue 0:
case 11* 1
case 10* 3"""


def addresses(width, pattern):
    return [i for i in range(1 << width)
            if all(p == "*" or p == v for p, v in zip(pattern, f"{i:0{width}b}"))]


def dispatch(width, lines):
    result = [0] * (1 << width)
    groups = []
    taken = set()
    for line in lines:
        rule = re.fullmatch(r"case ([01*]+) ([0-3])", line)
        if not rule or len(rule[1]) != width:
            raise ValueError(f"invalid rule {line!r}")
        group = [i for i in addresses(width, rule[1]) if i not in taken]
        groups.append(group)
        taken.update(group)
        for i in group:
            result[i] = int(rule[2])
    return result, groups


def classify(width, lines):
    return dispatch(width, lines)[0]


def minimum(width, target, limit):
    """Exact bounded BFS over residual truth tables for small instances."""
    masks = [sum(1 << i for i in addresses(width, pat))
             for pat in product("*01", repeat=width)]
    labels = [sum(1 << i for i, q in enumerate(target) if q == j) for j in range(4)]
    start = (1 << len(target)) - 1
    frontier = {start}
    seen = set(frontier)
    for depth in range(limit + 1):
        if any(not (state & ~labels[0]) for state in frontier):
            return depth
        if depth == limit:
            break
        new = set()
        for state in frontier:
            # Any valid next rule is monochromatic on the remaining inputs.
            # Extending it to more same-label inputs only relaxes the suffix.
            maximal = []
            for mask in masks:  # '*' sorts before fixed bits in product above
                hit = mask & state
                if hit and any(hit & ~label == 0 for label in labels):
                    if not any(hit & ~m == 0 for m in maximal):
                        maximal.append(hit)
            new.update(state ^ hit for hit in maximal)
        frontier = new - seen
        seen.update(frontier)
    return None
