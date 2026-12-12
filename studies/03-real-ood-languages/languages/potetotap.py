"""Multiplierless FIR filter banks. Symbolic execution over Z*x."""
import re

SPEC = """PotetoTap computes multiple constant multiples of one arbitrary integer
sample x. Wire 0 is x. Each line adds a new wire, numbered 1,2,... in order.
The ONLY instructions are 'add A K B' and 'sub A K B'. A,B are earlier wire
numbers (can be equal), K is a shift in 1..6, all decimal. The result is
(wire[A] << K) + wire[B] or (wire[A] << K) - wire[B] respectively, with exact
integer arithmetic. Every wire must have a POSITIVE coefficient <= 65535.
All wires stay available for reuse. Each requested coefficient must appear
on some wire, in any order. No output instructions. Example for 3x, 13x:
add 0 1 0
add 1 2 0"""


def coefficients(lines):
    wires = [1]
    for line in lines:
        match = re.fullmatch(r"(add|sub) ([0-9]+) ([1-6]) ([0-9]+)", line)
        if not match:
            raise ValueError(f"invalid tap {line!r}")
        op, a, k, b = match.groups()
        if max(int(a), int(b)) >= len(wires):
            raise ValueError("undefined wire")
        coef = (wires[int(a)] << int(k)) + (1 if op == "add" else -1) * wires[int(b)]
        if not 1 <= coef <= 65535:
            raise ValueError("coefficient out of range")
        wires.append(coef)
    return wires


def outputs(targets, lines):
    have = set(coefficients(lines))
    return [c if c in have else None for c in targets]
