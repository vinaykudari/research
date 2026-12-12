"""Branchless byte permutation programs and a shortest-path certificate."""
from collections import deque

SPEC = """PotetoSuperopt programs transform a byte in place. Start with x = input.
One instruction per line, executed top to bottom. These are the ONLY instructions:
add 1, add 19, sub 1, sub 19 (arithmetic modulo 256),
xor 5, xor 99 (bitwise XOR), rol 1, rol 4, rol 7 (8-bit circular left rotation).
Operands are decimal. For example, starting at 129, the two lines
rol 1
add 19
give 22. The final x is the output. No other registers or literals."""

IDENTITY = bytes(range(256))


def _tables():
    for k in (1, 19):
        yield f"add {k}", bytes((x + k) % 256 for x in IDENTITY)
        yield f"sub {k}", bytes((x - k) % 256 for x in IDENTITY)
    for k in (5, 99):
        yield f"xor {k}", bytes(x ^ k for x in IDENTITY)
    for k in (1, 4, 7):
        yield f"rol {k}", bytes(((x << k) | (x >> (8 - k))) % 256 for x in IDENTITY)


OPS = dict(_tables())


def execute(lines):
    state = IDENTITY
    for line in lines:
        if line not in OPS:
            raise ValueError(f"illegal instruction {line!r}")
        state = state.translate(OPS[line])
    return state


def ball(start, radius):
    """Full permutations are keys. No probabilistic state merging."""
    distance = {start: 0}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        d = distance[state]
        if d < radius:
            for table in OPS.values():
                new = state.translate(table)
                if new not in distance:
                    distance[new] = d + 1
                    queue.append(new)
    return distance


def certificate(target, limit):
    # Every inverse is in OPS, so all paths of length <= limit have a meeting
    # point inside these two balls, including when the limit is odd.
    left = ball(IDENTITY, limit // 2)
    right = ball(target, limit - limit // 2)
    length = min((left[s] + right[s] for s in left if s in right), default=None)
    return dict(minimum=length, forward_states=len(left), backward_states=len(right))
