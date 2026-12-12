"""SIMD permutation network. Each stage consists of disjoint pair switches."""
SPEC = """PotetoWeave routes arbitrary vectors through a fixed sequence of switch stages.
Start with input lanes numbered 0 through N-1. Write exactly one instruction per
stage, in order: 'swap MASK' where MASK is a string of N/2 bits including leading
zeros. At stride d, form pairs (i, i XOR d) for all i with (i AND d) == 0, in
increasing order of i. Read MASK left to right. A 1 exchanges that pair, 0 leaves
it alone. All pairs act simultaneously on current positions.
For N=8, stride 2, swap 1001 changes 0 1 2 3 4 5 6 7 to 2 1 0 3 4 7 6 5."""


def route(n, strides, lines):
    if len(lines) != len(strides):
        raise ValueError("expected one mask per stage")
    lanes = list(range(n))
    for d, line in zip(strides, lines):
        op, mask = line.split()
        if op != "swap" or len(mask) != n // 2 or set(mask) - set("01"):
            raise ValueError(f"invalid switch instruction {line!r}")
        for bit, i in zip(mask, (i for i in range(n) if not i & d)):
            if bit == "1":
                lanes[i], lanes[i ^ d] = lanes[i ^ d], lanes[i]
    return lanes


def encode_indices(n, strides, lines):
    """Alternative syntax: name exchanged pairs by the lower lane number."""
    if len(strides) != len(lines):
        raise ValueError("expected one instruction per stage")
    masks = []
    for d, line in zip(strides, lines):
        op, *indices = line.split()
        if op != "swap" or any(not (s.isascii() and s.isdecimal()) for s in indices):
            raise ValueError("expected swap followed by decimal indices")
        chosen = set(map(int, indices))
        if len(chosen) != len(indices) or any(i >= n or i & d for i in chosen):
            raise ValueError("invalid or duplicate lower lane")
        masks.append("swap " + "".join("1" if i in chosen else "0" for i in range(n) if not i & d))
    return masks


def decode_pair(start, end, a, b):
    """Decode from the two boundaries without searching or tracking a middle row."""
    if a == b:
        raise ValueError("the two strides must differ")
    first = "".join("1" if end.index(x) & a else "0"
                    for i, x in enumerate(start) if not i & a)
    second = "".join("1" if start.index(x) & b else "0"
                     for j, x in enumerate(end) if not j & b)
    lines = ["swap " + first, "swap " + second]
    if [start[i] for i in route(len(start), [a, b], lines)] != end:
        raise ValueError("unreachable checkpoint")
    return lines
