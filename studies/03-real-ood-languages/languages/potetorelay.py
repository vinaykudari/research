"""Finite-state stream transducers with a partial output specification."""
from collections import deque
from itertools import combinations
import re

SPEC = """PotetoRelay is a synchronous controller for an arbitrary binary input stream.
Write one line per state, numbered 0,1,... by line order, starting at state 0.
The syntax is 'on A X B Y' with decimal next states A,B and output bits X,Y.
On input 0 emit X and enter A. On input 1 emit Y and enter B. Forward references
are allowed. Example: the program
on 0 0 1 0
on 0 1 1 1
emits the preceding input bit, initially 0.
Implement the following larger specification in fewer states. Its rows are
'state A X B Y' with the same semantics and initial state 0. A ? in the spec
leaves just that output unconstrained. The transition still occurs. Your program
must emit actual bits and meet every specified output on EVERY finite input
sequence. Your state numbering and internal transitions may differ."""


def parse(lines):
    machine = []
    for line in lines:
        match = re.fullmatch(r"on ([0-9]+) ([01]) ([0-9]+) ([01])", line)
        if not match:
            raise ValueError(f"expected 'on A X B Y', got {line!r}")
        a, x, b, y = match.groups()
        if max(int(a), int(b)) >= len(lines):
            raise ValueError("undefined next state")
        machine.append(((int(a), x), (int(b), y)))
    if not machine:
        raise ValueError("machine must have an initial state")
    return machine


def distinguish(left, right, start=(0, 0)):
    """Shortest conflicting input word, or None after product exhaustion."""
    seen = {start}
    queue = deque([(start, "")])
    while queue:
        (p, q), prefix = queue.popleft()
        for bit in (0, 1):
            a, x = left[p][bit]
            b, y = right[q][bit]
            if x != y and "?" not in (x, y):
                return prefix + str(bit)
            if (a, b) not in seen:
                seen.add((a, b))
                queue.append(((a, b), prefix + str(bit)))
    return None


def check(spec, lines):
    return [distinguish(spec, parse(lines))]


def certificate(spec, representatives):
    """Every two reachable representatives force distinct implementation states."""
    access = {0: ""}
    queue = deque([0])
    while queue:
        p = queue.popleft()
        for b, (q, _) in enumerate(spec[p]):
            if q not in access:
                access[q] = access[p] + str(b)
                queue.append(q)
    if len(access) != len(spec):
        raise ValueError("unreachable spec state")
    words = [distinguish(spec, spec, pair) for pair in combinations(representatives, 2)]
    if None in words:
        raise ValueError("compatible representatives")
    return dict(lower_bound=len(representatives), reachable=len(access),
                pairs=len(words), longest_separator=max(map(len, words)))
