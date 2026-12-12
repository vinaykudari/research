"""Paired synthesis probes. Only prompt() is sent to a model."""
from dataclasses import dataclass
from functools import partial
from random import Random
from typing import Callable, Sequence

from languages import potetosuperopt as arx
from languages import potetotap as tap
from languages import potetoweave as weave
from languages import potetocam as cam
from languages import potetorelay as relay
from languages import potetopipe as pipe


@dataclass(frozen=True)
class Task:
    id: str
    language: str
    title: str
    statement: str
    hint: str
    reference: str
    execute: Callable[[list[str]], Sequence]
    expected: Sequence
    budget: int

    def prompt(self, condition):
        if condition not in ("direct", "guided"):
            raise ValueError(condition)
        guidance = f"\n\nOptional intermediate information from one solution\n{self.hint}" if condition == "guided" else ""
        return (f"{self.statement}\nMaximum {self.budget} nonempty instruction lines."
                f"{guidance}\nReturn only the program in one fenced code block. "
                "No comments, labels or explanations. Any valid solution is accepted.")

    def evaluate(self, source):
        lines = [" ".join(line.split()) for line in source.splitlines() if line.strip()]
        details = dict(lines=len(lines), budget=self.budget)
        error = message = None
        try:
            if not lines or len(lines) > 256 or any(len(s) > 128 for s in lines):
                raise ValueError("Empty or oversized program")
            actual = self.execute(lines)
        except ValueError as exc:
            error, message = "ParseError", str(exc)
        else:
            if len(actual) != len(self.expected):
                raise AssertionError("verifier output shape changed")
            bad = [i for i, want in enumerate(self.expected) if actual[i] != want]
            details.update(mismatches=len(bad), checked=len(actual))
            if bad:
                i = bad[0]
                details.update(index=i, expected=self.expected[i], actual=actual[i])
            if len(lines) > self.budget:
                error, message = "BudgetError", f"{len(lines)} lines exceed {self.budget}"
            elif bad:
                error, message = "WrongAnswer", f"first mismatch at index {bad[0]}"
        return dict(passed=error is None, error_type=error, error_message=message,
                    details=details, extracted=source)


def byte_tasks():
    programs = [
        "sub 19,rol 7,xor 99,add 1,rol 4,sub 19",
        "xor 99,add 1,xor 5,sub 1,rol 1,add 19,xor 5,sub 19",
        "sub 19,xor 99,sub 19,rol 4,add 1,rol 1,sub 19,rol 7,sub 19,xor 5",
        "rol 7,sub 1,rol 1,add 19,xor 5,rol 1,xor 5,add 19,xor 99,rol 4,xor 99,rol 7",
    ]
    for j, program in enumerate(programs, 1):
        lines = program.split(",")
        target = arx.execute(lines)
        statement = (arx.SPEC + "\nSynthesize this permutation. Each row has 16 outputs in decimal."
                     "\nRows in order cover inputs 0..15, 16..31, ..., 240..255.\n" +
                     "\n".join(" ".join(map(str, target[i:i+16])) for i in range(0, 256, 16)))
        probes = [0, 1, 37, 128]
        hint = f"For inputs {probes}, register values after each pair of instructions are\n"
        for i in range(2, len(lines), 2):
            state = arx.execute(lines[:i])
            hint += f"after {i} instructions -> {[state[p] for p in probes]}\n"
        yield Task(f"arx0{j}", "PotetoSuperopt", f"Byte permutation ({len(lines)} ops)",
                   statement, hint.strip(), "\n".join(lines), arx.execute, target, len(lines))


def tasks():
    yield from byte_tasks()
    yield from weave_tasks()
    yield from tap_tasks()
    yield from cam_tasks()
    yield from relay_tasks()
    yield from pipe_tasks()


def weave_tasks():
    for j, (n, stages) in enumerate([
        (16, [1, 2, 4, 8, 4, 2, 1]),
        (16, [2, 8, 1, 4, 2, 8]),
        (32, [1, 2, 4, 8, 16, 8, 4, 2, 1]),
        (32, [4, 16, 1, 8, 2, 4, 1, 16]),
    ], 1):
        rng = Random(30410 + j)
        lines = [f"swap {rng.getrandbits(n//2):0{n//2}b}" for _ in stages]
        route = partial(weave.route, n, stages)
        target = route(lines)
        statement = (weave.SPEC + f"\nN={n}. Stage strides in order are {stages}."
                     f"\nTarget vector in output order (entries are original input indices)\n{target}")
        hint = "\n".join(f"After stage {i} the vector is {weave.route(n, stages[:i], lines[:i])}"
                         for i in range(2, len(lines), 2))
        yield Task(f"wv0{j}", "PotetoWeave", f"Route {n} lanes in {len(lines)} stages",
                   statement, hint, "\n".join(lines), route, target, len(lines))


def tap_tasks():
    programs = [
        (2, "sub 0 3 0,add 1 2 0,sub 1 5 0,sub 2 4 1,add 2 5 1"),
        (3, "add 0 3 0,sub 1 2 0,add 0 6 1,sub 2 4 3,add 3 3 2,sub 3 5 1,sub 2 6 3"),
        (4, "sub 0 5 0,sub 1 2 0,add 0 6 1,add 3 3 2,sub 2 4 1,add 4 2 3,sub 4 3 2,add 2 6 3,sub 3 6 2"),
        (5, "add 0 4 0,sub 1 3 0,sub 2 1 1,add 1 6 2,sub 3 4 4,sub 4 4 3,add 5 2 2,sub 5 3 4,sub 3 6 2,add 4 5 3"),
    ]
    for j, (split, program) in enumerate(programs, 1):
        lines = program.split(",")
        wires = tap.coefficients(lines)
        target = sorted(wires[split+1:])
        statement = tap.SPEC + f"\nRequested output coefficients are {target}."
        hint = f"The first {split} wires after wire 0 have coefficients {wires[1:split+1]} in order."
        yield Task(f"tap0{j}", "PotetoTap", f"Filter bank {target}", statement, hint,
                   "\n".join(lines), partial(tap.outputs, target), target, len(lines))


def cam_tasks():
    programs = [
        "1*1*0 0,*01*0 3,1*1*1 1,01*0* 3,**1*0 2,0**1* 3",
        "0***1* 1,*1*1*1 2,1**1** 0,0**00* 1,*00*1* 1,011*** 2,1*0*** 3,***00* 3",
        "10*11** 3,*1***01 2,0**0*** 3,*0****1 2,1*10**1 0,*1*0*11 1,1*1**** 3,1**1*** 1,*0**1** 1,00***** 3",
        "***0***0 2,*01*0*** 0,0001**1* 1,*1*001*1 1,1*10**01 3,011**11* 0,"
        "1*11**** 3,**1**1** 3,010**10* 0,**011*** 0,******00 2,***10*** 3",
    ]
    for j, program in enumerate(programs, 1):
        lines = ["case " + s for s in program.split(",")]
        width = len(program.split(" ")[0])
        target, groups = cam.dispatch(width, lines)
        statement = (cam.SPEC + f"\nWidth {width}. Synthesize this table. One queue digit per input,"
                     f" in order 0 through {len(target)-1}, grouped by 16.\n" +
                     "\n".join("".join(map(str, target[i:i+16])) for i in range(0, len(target), 16)))
        hint = ("In rule order, each list gives the decimal input codes first matched by that rule."
                " Earlier matches may also fit its pattern.\n" + "\n".join(map(str, groups)))
        yield Task(f"cam0{j}", "PotetoCAM", f"{width}-bit event dispatch", statement,
                   hint, "\n".join(lines), partial(cam.classify, width), target, len(lines))


def expand(n, copies, seed):
    """Split states into aliases, permute successors and hide some outputs."""
    rng = Random(seed)
    ids = [0] + rng.sample(range(1, n * copies), n * copies - 1)
    groups = [ids[i:i+copies] for i in range(0, len(ids), copies)]
    spec = [[None, None] for _ in ids]
    solution = [[] for _ in groups]
    for bit in (0, 1):
        for i, successor in enumerate(rng.sample(range(n), n)):
            value = rng.choice("01")
            solution[i].extend((str(successor), value))
            targets = rng.sample(groups[successor], copies)
            known = rng.sample(groups[i], rng.randint(1, copies - 1))
            for a, b in zip(groups[i], targets):
                spec[a][bit] = (b, value if a in known else "?")
    return spec, groups, ["on " + " ".join(row) for row in solution]


RELAY_CASES = [(6, 3, 119), (8, 3, 122), (10, 4, 125), (12, 4, 127)]


def relay_tasks():
    for j, params in enumerate(RELAY_CASES, 1):
        spec, groups, lines = expand(*params)
        rows = [f"{i} {a} {x} {b} {y}" for i, ((a, x), (b, y)) in enumerate(spec)]
        statement = relay.SPEC + "\n" + "\n".join(rows)
        hint = ("Each group of spec states can share one state in your machine. "
                "Groups are listed in implementation state order.\n" + str(groups))
        yield Task(f"rl0{j}", "PotetoRelay", f"Compress {len(spec)} controller states",
                   statement, hint, "\n".join(lines), partial(relay.check, spec), [None], len(lines))


def make_loop(ports, period, seed):
    rng = Random(seed)
    # Fill each (port, residue) slot once. Hide the offset, then draw edges
    # from feasible dependencies with up to two cycles of slack.
    slots = [(p, r) for p in range(ports) for r in range(period)]
    rng.shuffle(slots)
    starts = [r + period * rng.randrange(3) for p, r in slots]
    jobs = tuple((p, rng.randint(1, 4)) for p, r in slots)
    edges = []
    for v, tv in enumerate(starts):
        feasible = []
        for u, tu in enumerate(starts):
            d = max(0, (tu + jobs[u][1] - tv + period - 1) // period)
            slack = tv + d * period - tu - jobs[u][1]
            if u != v and d <= 2 and slack <= 2:
                feasible.append((u, v, d))
        edges.extend(rng.sample(feasible, min(3, len(feasible))))
    return pipe.Loop(period, period * 3 - 1, jobs, tuple(sorted(edges))), starts


def pipe_tasks():
    for j, (ports, period) in enumerate([(3, 4), (3, 5), (4, 6), (4, 8)], 1):
        loop, starts = make_loop(ports, period, 30990 + j)
        statement = (pipe.SPEC + f"\nP={period}, H={loop.horizon}."
                     f"\nJobs in order from 0 as (port, latency)\n{list(loop.jobs)}"
                     f"\nDependencies (u,v,d)\n{list(loop.edges)}")
        hint = f"In job order, floor(T/P) is {[t // period for t in starts]}."
        source = "\n".join(f"issue {i} {t}" for i, t in enumerate(starts))
        expected = [None for _ in loop.constraints()]
        yield Task(f"pi0{j}", "PotetoPipe", f"{ports} ports at period {period}",
                   statement, hint, source, loop.check, expected, len(starts))
