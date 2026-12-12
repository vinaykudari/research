"""Study 03 Real Language #2 Benchmark Suite: `PotetoProof`.

Dependently-Typed Proof-Carrying Programming with a STRICT ZERO-SMT,
ZERO-TACTIC Constructive Proof Kernel.

All 6 escalating tasks (`pr01`..`pr06`) are verified symbolically for ALL
infinitely many inputs by `languages.potetoproof.evaluate_proof`:
  1. `pr01_add_comm`                    — Commutativity of `Nat` addition
  2. `pr02_bin_add_homomorphism`        — Positive binary addition homomorphism (9 cases + carry)
  3. `pr03_vec_rev_and_sum`             — Dependent `Vec(n)` accumulator reverse (`subst` + `j_elim`) & sum preservation
  4. `pr04_compiler_correctness`        — Verified stack-machine compiler (Hutton's Razor with `Add` & `Mul`)
  5. `pr05_isort_sum_preserving`        — Verified insertion sort sum preservation (`match ... as h`)
  6. `pr06_tree_mirror_and_fast_inorder`— Unified tree mirror & tail-recursive fast inorder equivalence
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STUDY_ROOT = Path(__file__).resolve().parent.parent
if str(STUDY_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDY_ROOT))

from languages import potetoproof as pp

LANGUAGE_ID = "potetoproof"
LANGUAGE_NAME = "PotetoProof"

# ---------------------------------------------------------------------------
# 1-Page Language Specification (for LLM evaluation prompts)
# ---------------------------------------------------------------------------

POTETOPROOF_SPEC = """\
# PotetoProof Language Specification (Zero-SMT Constructive Proof Kernel)

PotetoProof is a minimal dependently-typed proof-carrying programming language.
Every program is a top-to-bottom sequence of `fn` definitions (both computational
functions and constructive proofs use the exact same syntax):

    fn name(p1: T1, p2: T2, ...) -> RetType { expr }

Later parameter types and `RetType` may depend on earlier parameters.
Comments use `// line` or `/* block */`.

## Built-in Inductive Types & Constructors
- `Nat`     : `Z`, `S(n: Nat)`
- `Bool`    : `True`, `False`
- `Bin`     : `One`, `B0(b: Bin)`, `B1(b: Bin)`        // positive binary: One=1, B0(b)=2b, B1(b)=2b+1
- `ListNat` : `Nil`, `Cons(h: Nat, t: ListNat)`
- `Vec(n)`  : `VNil : Vec(Z)`, `VCons(k: Nat, h: Nat, t: Vec(k)) : Vec(S(k))`
- `Expr`    : `EVal(n: Nat)`, `EAdd(e1: Expr, e2: Expr)`, `EMul(e1: Expr, e2: Expr)`
- `Op`      : `OPush(n: Nat)`, `OAdd`, `OMul`
- `ListOp`  : `ONil`, `OCons(op: Op, ops: ListOp)`
- `Tree`    : `Leaf`, `Node(l: Tree, v: Nat, r: Tree)`
- `Eq(T, a, b)` : Propositional equality between `a : T` and `b : T`.
(Zero-arg constructors are written WITHOUT parentheses: `Z`, `Nil`, `VNil`, `True`, etc.)

## Expressions & Proof Combinators (No SMT, No Tactics)
- `let x = e1; e2` or `let x: T = e1; e2` — local definitional binding.
- `match e { Ctor(p1, ...) => body, ... }` — exhaustive pattern match.
  * Matching a free variable `x` refines `x` in each branch's expected type.
  * Matching `xs : Vec(n)` (for free variable `n`) refines `n` to `Z` in `VNil`
    and to `S(k)` in `VCons(k, h, t)`.
  * Optional equality witness: `match e as h { Ctor(...) => body, ... }` binds
    `h : Eq(T, e, Ctor(...))` inside each branch (essential for rewriting stuck
    matches like `match le(x, y)` via `cong(b => ..., h)`!).
- `refl` (checked against `Eq(T, a, b)`) or `refl(a)` (synthesizes `Eq(T, a, a)`):
  succeeds iff `a` and `b` are definitionally equal under beta-iota reduction.
- `sym(p)` : `Eq(T, a, b) -> Eq(T, b, a)`.
- `trans(p, q)` : `Eq(T, a, b)` and `Eq(T, b', c)` (with `b == b'`) -> `Eq(T, a, c)`.
- `chain(p1, p2, ..., pk)` : left-associated `trans` sugar for multi-step proofs.
- `cong(x => body, p)` : given `p : Eq(T, a, b)` and `x: T |- body : U` (where `U`
  does not depend on `x`), produces `Eq(U, body[a/x], body[b/x])`.
- `subst(x => TypeExpr, p, term)` : dependent transport! Given `p : Eq(T, a, b)`
  and `term : TypeExpr[a/x]`, produces `TypeExpr[b/x]`. Reduces `subst(P, refl, t) ~> t`.
- `j_elim(y, q => MotiveType, base, p)` : Paulin-Mohring J-eliminator! Given
  `p : Eq(T, a, b)`, motive `MotiveType` well-formed under `y: T, q: Eq(T, a, y)`,
  and `base : MotiveType[a/y, refl(a)/q]`, produces `MotiveType[b/y, p/q]`.

## Soundness Rules Enforced by the Kernel
1. Top-to-bottom declarations only (no mutual recursion; no redefining prelude functions).
2. Every `match` MUST be exhaustive over all reachable constructors.
3. Every recursive `fn` MUST pass a strictly structurally smaller pattern-bound
   subterm on a parameter (or lexicographic tuple of parameters) at every self-call.
4. Recursive functions unfold definitionally ONLY when their decreasing argument
   reduces to a constructor.

## Worked Mini-Example 1: Inductive Lemma (`add_zero_r`)
```
fn add_zero_r(n: Nat) -> Eq(Nat, add(n, Z), n) {
    match n {
        Z => refl,
        S(k) => cong(r => S(r), add_zero_r(k))
    }
}
```

## Worked Mini-Example 2: Dependent `subst` & `j_elim`
```
fn vcast(a: Nat, b: Nat, p: Eq(Nat, a, b), xs: Vec(a)) -> Vec(b) {
    subst(k => Vec(k), p, xs)
}
fn vsum_subst(a: Nat, b: Nat, p: Eq(Nat, a, b), xs: Vec(a))
    -> Eq(Nat, vsum(b, subst(k => Vec(k), p, xs)), vsum(a, xs)) {
    j_elim(y, q => Eq(Nat, vsum(y, subst(k => Vec(k), q, xs)), vsum(a, xs)), refl, p)
}
```
"""

LANGUAGE_SPEC = POTETOPROOF_SPEC

# ---------------------------------------------------------------------------
# Task Dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    difficulty: int
    description: str
    prelude: str
    target_signatures: tuple[str, ...]
    reference_solution: str

    @property
    def target_signature(self) -> str:
        """Primary target signature (the final theorem, always `solve`)."""
        return self.target_signatures[-1]

    def build_prompt(self) -> str:
        reqs = "\n".join(f"  - `{sig}`" for sig in self.target_signatures)
        return (
            f"Task: {self.title} (`{self.id}`)\n\n"
            f"{self.description}\n\n"
            f"### Immutable Prelude (already in scope; do NOT redefine these functions)\n"
            f"```potetoproof\n{self.prelude.strip()}\n```\n\n"
            f"### Required Definitions / Theorems to Submit\n"
            f"{reqs}\n"
        )


# ---------------------------------------------------------------------------
# The 6 Escalating Zero-SMT Proof-Carrying Tasks (`pr01`..`pr06`)
# ---------------------------------------------------------------------------

TASKS: list[Task] = [
    # -----------------------------------------------------------------------
    # Task 1: Commutativity of Nat Addition
    # -----------------------------------------------------------------------
    Task(
        id="pr01_add_comm",
        title="Commutativity of Natural Number Addition",
        difficulty=1,
        description=(
            "Given recursive Peano addition `add(a: Nat, b: Nat) -> Nat` in the prelude, "
            "prove universally that addition is commutative: for all `n, m : Nat`, "
            "`add(n, m) = add(m, n)`. You will need helper lemmas `add_zero_r` and `add_succ_r`."
        ),
        prelude="""\
fn add(a: Nat, b: Nat) -> Nat {
    match a {
        Z => b,
        S(k) => S(add(k, b))
    }
}
""",
        target_signatures=(
            "fn solve(n: Nat, m: Nat) -> Eq(Nat, add(n, m), add(m, n))",
        ),
        reference_solution="""\
fn add_zero_r(n: Nat) -> Eq(Nat, add(n, Z), n) {
    match n {
        Z => refl,
        S(k) => cong(r => S(r), add_zero_r(k))
    }
}

fn add_succ_r(a: Nat, b: Nat) -> Eq(Nat, add(a, S(b)), S(add(a, b))) {
    match a {
        Z => refl,
        S(k) => cong(r => S(r), add_succ_r(k, b))
    }
}

fn solve(n: Nat, m: Nat) -> Eq(Nat, add(n, m), add(m, n)) {
    match n {
        Z => sym(add_zero_r(m)),
        S(k) => chain(
            cong(r => S(r), solve(k, m)),
            sym(add_succ_r(m, k))
        )
    }
}
""",
    ),
    # -----------------------------------------------------------------------
    # Task 2: Positive Binary Addition Homomorphism
    # -----------------------------------------------------------------------
    Task(
        id="pr02_bin_add_homomorphism",
        title="Positive Binary Addition Homomorphism",
        difficulty=2,
        description=(
            "The prelude defines positive binary numbers `Bin` (`One` = 1, `B0(b)` = 2b, "
            "`B1(b)` = 2b + 1), conversion `to_nat`, successor `inc`, and carry-propagating "
            "binary addition `add_bin`. Prove universally that `to_nat` is a homomorphism "
            "from `(Bin, add_bin)` to `(Nat, add)`: for all `a, b : Bin`, "
            "`to_nat(add_bin(a, b)) = add(to_nat(a), to_nat(b))`."
        ),
        prelude="""\
fn add(a: Nat, b: Nat) -> Nat {
    match a {
        Z => b,
        S(k) => S(add(k, b))
    }
}

fn double(n: Nat) -> Nat {
    add(n, n)
}

fn to_nat(b: Bin) -> Nat {
    match b {
        One => S(Z),
        B0(x) => double(to_nat(x)),
        B1(x) => S(double(to_nat(x)))
    }
}

fn inc(b: Bin) -> Bin {
    match b {
        One => B0(One),
        B0(x) => B1(x),
        B1(x) => B0(inc(x))
    }
}

fn add_bin(a: Bin, b: Bin) -> Bin {
    match a {
        One => inc(b),
        B0(x) => match b {
            One => B1(x),
            B0(y) => B0(add_bin(x, y)),
            B1(y) => B1(add_bin(x, y))
        },
        B1(x) => match b {
            One => B0(inc(x)),
            B0(y) => B1(add_bin(x, y)),
            B1(y) => B0(inc(add_bin(x, y)))
        }
    }
}
""",
        target_signatures=(
            "fn solve(a: Bin, b: Bin) -> Eq(Nat, to_nat(add_bin(a, b)), add(to_nat(a), to_nat(b)))",
        ),
        reference_solution="""\
fn add_zero_r(n: Nat) -> Eq(Nat, add(n, Z), n) {
    match n {
        Z => refl,
        S(k) => cong(r => S(r), add_zero_r(k))
    }
}

fn add_succ_r(a: Nat, b: Nat) -> Eq(Nat, add(a, S(b)), S(add(a, b))) {
    match a {
        Z => refl,
        S(k) => cong(r => S(r), add_succ_r(k, b))
    }
}

fn add_comm(a: Nat, b: Nat) -> Eq(Nat, add(a, b), add(b, a)) {
    match a {
        Z => sym(add_zero_r(b)),
        S(k) => chain(
            cong(r => S(r), add_comm(k, b)),
            sym(add_succ_r(b, k))
        )
    }
}

fn add_assoc(a: Nat, b: Nat, c: Nat) -> Eq(Nat, add(add(a, b), c), add(a, add(b, c))) {
    match a {
        Z => refl,
        S(k) => cong(r => S(r), add_assoc(k, b, c))
    }
}

fn add_one_r(n: Nat) -> Eq(Nat, add(n, S(Z)), S(n)) {
    chain(
        add_succ_r(n, Z),
        cong(r => S(r), add_zero_r(n))
    )
}

fn double_succ(n: Nat) -> Eq(Nat, double(S(n)), S(S(double(n)))) {
    cong(r => S(r), add_succ_r(n, n))
}

fn double_add(n: Nat, m: Nat) -> Eq(Nat, double(add(n, m)), add(double(n), double(m))) {
    chain(
        add_assoc(n, m, add(n, m)),
        cong(
            r => add(n, r),
            chain(
                sym(add_assoc(m, n, m)),
                cong(z => add(z, m), add_comm(m, n)),
                add_assoc(n, m, m)
            )
        ),
        sym(add_assoc(n, n, add(m, m)))
    )
}

fn to_nat_inc(b: Bin) -> Eq(Nat, to_nat(inc(b)), S(to_nat(b))) {
    match b {
        One => refl,
        B0(x) => refl,
        B1(x) => chain(
            cong(r => double(r), to_nat_inc(x)),
            double_succ(to_nat(x))
        )
    }
}

fn solve(a: Bin, b: Bin) -> Eq(Nat, to_nat(add_bin(a, b)), add(to_nat(a), to_nat(b))) {
    match a {
        One => to_nat_inc(b),
        B0(x) => match b {
            One => sym(add_one_r(double(to_nat(x)))),
            B0(y) => chain(
                cong(r => double(r), solve(x, y)),
                double_add(to_nat(x), to_nat(y))
            ),
            B1(y) => chain(
                cong(r => S(double(r)), solve(x, y)),
                cong(r => S(r), double_add(to_nat(x), to_nat(y))),
                sym(add_succ_r(double(to_nat(x)), double(to_nat(y))))
            )
        },
        B1(x) => match b {
            One => chain(
                cong(r => double(r), to_nat_inc(x)),
                double_succ(to_nat(x)),
                cong(r => S(r), sym(add_one_r(double(to_nat(x)))))
            ),
            B0(y) => chain(
                cong(r => S(double(r)), solve(x, y)),
                cong(r => S(r), double_add(to_nat(x), to_nat(y)))
            ),
            B1(y) => chain(
                cong(r => double(r), to_nat_inc(add_bin(x, y))),
                double_succ(to_nat(add_bin(x, y))),
                cong(r => S(S(double(r))), solve(x, y)),
                cong(r => S(S(r)), double_add(to_nat(x), to_nat(y))),
                cong(r => S(r), sym(add_succ_r(double(to_nat(x)), double(to_nat(y)))))
            )
        }
    }
}
""",
    ),
    # -----------------------------------------------------------------------
    # Task 3: Dependent Vec(n) Reverse with Explicit `subst` & `j_elim`
    # -----------------------------------------------------------------------
    Task(
        id="pr03_vec_rev_and_sum",
        title="Dependent Length-Indexed Vector Reverse & Sum Preservation",
        difficulty=3,
        description=(
            "The prelude defines `add`, list `append` & `rev`, vector-to-list projection "
            "`vto_list`, and vector sum `vsum`. Implement length-indexed accumulator vector "
            "reversal `vrev_acc` and `vrev` (using dependent `subst` transport along "
            "`add_succ_r` and `add_zero_r`), prove universally that `vrev_acc` and `vrev` "
            "agree with list reversal (`vrev_acc_spec` and `vrev_spec`, preventing trivial "
            "identity implementations), and prove `solve`: reversing any `Vec(n)` preserves "
            "its `vsum` (using `j_elim` to reason across `subst`)."
        ),
        prelude="""\
fn add(a: Nat, b: Nat) -> Nat {
    match a {
        Z => b,
        S(k) => S(add(k, b))
    }
}

fn append(xs: ListNat, ys: ListNat) -> ListNat {
    match xs {
        Nil => ys,
        Cons(h, t) => Cons(h, append(t, ys))
    }
}

fn rev(xs: ListNat) -> ListNat {
    match xs {
        Nil => Nil,
        Cons(h, t) => append(rev(t), Cons(h, Nil))
    }
}

fn vto_list(n: Nat, xs: Vec(n)) -> ListNat {
    match xs {
        VNil => Nil,
        VCons(k, h, t) => Cons(h, vto_list(k, t))
    }
}

fn vsum(n: Nat, xs: Vec(n)) -> Nat {
    match xs {
        VNil => Z,
        VCons(k, h, t) => add(h, vsum(k, t))
    }
}
""",
        target_signatures=(
            "fn vrev_acc(n: Nat, m: Nat, xs: Vec(n), acc: Vec(m)) -> Vec(add(n, m))",
            "fn vrev(n: Nat, xs: Vec(n)) -> Vec(n)",
            "fn vrev_acc_spec(n: Nat, m: Nat, xs: Vec(n), acc: Vec(m)) -> Eq(ListNat, vto_list(add(n, m), vrev_acc(n, m, xs, acc)), append(rev(vto_list(n, xs)), vto_list(m, acc)))",
            "fn vrev_spec(n: Nat, xs: Vec(n)) -> Eq(ListNat, vto_list(n, vrev(n, xs)), rev(vto_list(n, xs)))",
            "fn solve(n: Nat, xs: Vec(n)) -> Eq(Nat, vsum(n, vrev(n, xs)), vsum(n, xs))",
        ),
        reference_solution="""\
fn add_zero_r(n: Nat) -> Eq(Nat, add(n, Z), n) {
    match n {
        Z => refl,
        S(k) => cong(r => S(r), add_zero_r(k))
    }
}

fn add_succ_r(a: Nat, b: Nat) -> Eq(Nat, add(a, S(b)), S(add(a, b))) {
    match a {
        Z => refl,
        S(k) => cong(r => S(r), add_succ_r(k, b))
    }
}

fn add_comm(a: Nat, b: Nat) -> Eq(Nat, add(a, b), add(b, a)) {
    match a {
        Z => sym(add_zero_r(b)),
        S(k) => chain(
            cong(r => S(r), add_comm(k, b)),
            sym(add_succ_r(b, k))
        )
    }
}

fn add_assoc(a: Nat, b: Nat, c: Nat) -> Eq(Nat, add(add(a, b), c), add(a, add(b, c))) {
    match a {
        Z => refl,
        S(k) => cong(r => S(r), add_assoc(k, b, c))
    }
}

fn append_nil_r(xs: ListNat) -> Eq(ListNat, append(xs, Nil), xs) {
    match xs {
        Nil => refl,
        Cons(h, t) => cong(r => Cons(h, r), append_nil_r(t))
    }
}

fn append_assoc(xs: ListNat, ys: ListNat, zs: ListNat)
    -> Eq(ListNat, append(append(xs, ys), zs), append(xs, append(ys, zs))) {
    match xs {
        Nil => refl,
        Cons(h, t) => cong(r => Cons(h, r), append_assoc(t, ys, zs))
    }
}

fn vrev_acc(n: Nat, m: Nat, xs: Vec(n), acc: Vec(m)) -> Vec(add(n, m)) {
    match xs {
        VNil => acc,
        VCons(k, h, t) =>
            subst(
                r => Vec(r),
                add_succ_r(k, m),
                vrev_acc(k, S(m), t, VCons(m, h, acc))
            )
    }
}

fn vrev(n: Nat, xs: Vec(n)) -> Vec(n) {
    subst(r => Vec(r), add_zero_r(n), vrev_acc(n, Z, xs, VNil))
}

fn vto_list_subst(a: Nat, b: Nat, p: Eq(Nat, a, b), xs: Vec(a))
    -> Eq(ListNat, vto_list(b, subst(k => Vec(k), p, xs)), vto_list(a, xs)) {
    j_elim(
        y, q => Eq(ListNat, vto_list(y, subst(k => Vec(k), q, xs)), vto_list(a, xs)),
        refl,
        p
    )
}

fn vrev_acc_spec(n: Nat, m: Nat, xs: Vec(n), acc: Vec(m))
    -> Eq(ListNat, vto_list(add(n, m), vrev_acc(n, m, xs, acc)), append(rev(vto_list(n, xs)), vto_list(m, acc))) {
    match xs {
        VNil => refl,
        VCons(k, h, t) => chain(
            vto_list_subst(
                add(k, S(m)),
                S(add(k, m)),
                add_succ_r(k, m),
                vrev_acc(k, S(m), t, VCons(m, h, acc))
            ),
            vrev_acc_spec(k, S(m), t, VCons(m, h, acc)),
            sym(append_assoc(rev(vto_list(k, t)), Cons(h, Nil), vto_list(m, acc)))
        )
    }
}

fn vrev_spec(n: Nat, xs: Vec(n))
    -> Eq(ListNat, vto_list(n, vrev(n, xs)), rev(vto_list(n, xs))) {
    chain(
        vto_list_subst(add(n, Z), n, add_zero_r(n), vrev_acc(n, Z, xs, VNil)),
        vrev_acc_spec(n, Z, xs, VNil),
        append_nil_r(rev(vto_list(n, xs)))
    )
}

fn vsum_subst(a: Nat, b: Nat, p: Eq(Nat, a, b), xs: Vec(a))
    -> Eq(Nat, vsum(b, subst(k => Vec(k), p, xs)), vsum(a, xs)) {
    j_elim(
        y, q => Eq(Nat, vsum(y, subst(k => Vec(k), q, xs)), vsum(a, xs)),
        refl,
        p
    )
}

fn vsum_vrev_acc(n: Nat, m: Nat, xs: Vec(n), acc: Vec(m))
    -> Eq(Nat, vsum(add(n, m), vrev_acc(n, m, xs, acc)), add(vsum(n, xs), vsum(m, acc))) {
    match xs {
        VNil => refl,
        VCons(k, h, t) => chain(
            vsum_subst(
                add(k, S(m)),
                S(add(k, m)),
                add_succ_r(k, m),
                vrev_acc(k, S(m), t, VCons(m, h, acc))
            ),
            vsum_vrev_acc(k, S(m), t, VCons(m, h, acc)),
            sym(add_assoc(vsum(k, t), h, vsum(m, acc))),
            cong(z => add(z, vsum(m, acc)), add_comm(vsum(k, t), h))
        )
    }
}

fn solve(n: Nat, xs: Vec(n)) -> Eq(Nat, vsum(n, vrev(n, xs)), vsum(n, xs)) {
    chain(
        vsum_subst(add(n, Z), n, add_zero_r(n), vrev_acc(n, Z, xs, VNil)),
        vsum_vrev_acc(n, Z, xs, VNil),
        add_zero_r(vsum(n, xs))
    )
}
""",
    ),
    # -----------------------------------------------------------------------
    # Task 4: Verified Stack-Machine Compiler (Hutton's Razor + Mul)
    # -----------------------------------------------------------------------
    Task(
        id="pr04_compiler_correctness",
        title="Verified Stack-Machine Compiler (Hutton's Razor with Add & Mul)",
        difficulty=4,
        description=(
            "The prelude defines arithmetic expression evaluation `eval(e: Expr) -> Nat`, "
            "stack-machine compilation `compile(e: Expr) -> ListOp`, and stack-machine "
            "execution `exec(ops: ListOp, stk: ListNat) -> ListNat`. Prove the generalized "
            "compiler correctness theorem `solve`: for ALL expressions `e`, continuation "
            "programs `ops`, and initial stacks `stk`, executing `compile(e)` followed by "
            "`ops` on `stk` produces the exact same stack as pushing `eval(e)` onto `stk` "
            "and executing `ops`."
        ),
        prelude="""\
fn add(a: Nat, b: Nat) -> Nat {
    match a {
        Z => b,
        S(k) => S(add(k, b))
    }
}

fn mul(a: Nat, b: Nat) -> Nat {
    match a {
        Z => Z,
        S(k) => add(b, mul(k, b))
    }
}

fn append_op(xs: ListOp, ys: ListOp) -> ListOp {
    match xs {
        ONil => ys,
        OCons(op, rest) => OCons(op, append_op(rest, ys))
    }
}

fn eval(e: Expr) -> Nat {
    match e {
        EVal(n) => n,
        EAdd(e1, e2) => add(eval(e1), eval(e2)),
        EMul(e1, e2) => mul(eval(e1), eval(e2))
    }
}

fn compile(e: Expr) -> ListOp {
    match e {
        EVal(n) => OCons(OPush(n), ONil),
        EAdd(e1, e2) => append_op(compile(e1), append_op(compile(e2), OCons(OAdd, ONil))),
        EMul(e1, e2) => append_op(compile(e1), append_op(compile(e2), OCons(OMul, ONil)))
    }
}

fn exec(ops: ListOp, stk: ListNat) -> ListNat {
    match ops {
        ONil => stk,
        OCons(op, rest) => match op {
            OPush(n) => exec(rest, Cons(n, stk)),
            OAdd => match stk {
                Nil => Nil,
                Cons(b, s1) => match s1 {
                    Nil => Nil,
                    Cons(a, s2) => exec(rest, Cons(add(a, b), s2))
                }
            },
            OMul => match stk {
                Nil => Nil,
                Cons(b, s1) => match s1 {
                    Nil => Nil,
                    Cons(a, s2) => exec(rest, Cons(mul(a, b), s2))
                }
            }
        }
    }
}
""",
        target_signatures=(
            "fn solve(e: Expr, ops: ListOp, stk: ListNat) -> Eq(ListNat, exec(append_op(compile(e), ops), stk), exec(ops, Cons(eval(e), stk)))",
        ),
        reference_solution="""\
fn append_op_assoc(xs: ListOp, ys: ListOp, zs: ListOp)
    -> Eq(ListOp, append_op(append_op(xs, ys), zs), append_op(xs, append_op(ys, zs))) {
    match xs {
        ONil => refl,
        OCons(op, rest) => cong(r => OCons(op, r), append_op_assoc(rest, ys, zs))
    }
}

fn solve(e: Expr, ops: ListOp, stk: ListNat)
    -> Eq(ListNat, exec(append_op(compile(e), ops), stk), exec(ops, Cons(eval(e), stk))) {
    match e {
        EVal(n) => refl,
        EAdd(e1, e2) => chain(
            cong(
                p => exec(p, stk),
                append_op_assoc(compile(e1), append_op(compile(e2), OCons(OAdd, ONil)), ops)
            ),
            solve(e1, append_op(append_op(compile(e2), OCons(OAdd, ONil)), ops), stk),
            cong(
                p => exec(p, Cons(eval(e1), stk)),
                append_op_assoc(compile(e2), OCons(OAdd, ONil), ops)
            ),
            solve(e2, OCons(OAdd, ops), Cons(eval(e1), stk))
        ),
        EMul(e1, e2) => chain(
            cong(
                p => exec(p, stk),
                append_op_assoc(compile(e1), append_op(compile(e2), OCons(OMul, ONil)), ops)
            ),
            solve(e1, append_op(append_op(compile(e2), OCons(OMul, ONil)), ops), stk),
            cong(
                p => exec(p, Cons(eval(e1), stk)),
                append_op_assoc(compile(e2), OCons(OMul, ONil), ops)
            ),
            solve(e2, OCons(OMul, ops), Cons(eval(e1), stk))
        )
    }
}
""",
    ),
    # -----------------------------------------------------------------------
    # Task 5: Verified Insertion Sort Sum Preservation
    # -----------------------------------------------------------------------
    Task(
        id="pr05_isort_sum_preserving",
        title="Verified Insertion Sort Sum Preservation",
        difficulty=5,
        description=(
            "The prelude defines `add`, comparison `le(a, b) -> Bool`, list `sum`, "
            "ordered insertion `insert(x, xs)` (branching on `match le(x, h)`), and "
            "insertion sort `isort(xs)`. Prove universally that insertion sort preserves "
            "the sum of elements for every `xs : ListNat`: `sum(isort(xs)) = sum(xs)`. "
            "(Hint: prove `insert_sum(x, xs) : Eq(Nat, sum(insert(x, xs)), add(x, sum(xs)))` "
            "using `match le(x, h) as eb { ... }` together with `cong` to rewrite the "
            "stuck conditional match.)"
        ),
        prelude="""\
fn add(a: Nat, b: Nat) -> Nat {
    match a {
        Z => b,
        S(k) => S(add(k, b))
    }
}

fn le(a: Nat, b: Nat) -> Bool {
    match a {
        Z => True,
        S(a1) => match b {
            Z => False,
            S(b1) => le(a1, b1)
        }
    }
}

fn sum(xs: ListNat) -> Nat {
    match xs {
        Nil => Z,
        Cons(h, t) => add(h, sum(t))
    }
}

fn insert(x: Nat, xs: ListNat) -> ListNat {
    match xs {
        Nil => Cons(x, Nil),
        Cons(h, t) => match le(x, h) {
            True => Cons(x, Cons(h, t)),
            False => Cons(h, insert(x, t))
        }
    }
}

fn isort(xs: ListNat) -> ListNat {
    match xs {
        Nil => Nil,
        Cons(h, t) => insert(h, isort(t))
    }
}
""",
        target_signatures=(
            "fn solve(xs: ListNat) -> Eq(Nat, sum(isort(xs)), sum(xs))",
        ),
        reference_solution="""\
fn add_zero_r(n: Nat) -> Eq(Nat, add(n, Z), n) {
    match n {
        Z => refl,
        S(k) => cong(r => S(r), add_zero_r(k))
    }
}

fn add_succ_r(a: Nat, b: Nat) -> Eq(Nat, add(a, S(b)), S(add(a, b))) {
    match a {
        Z => refl,
        S(k) => cong(r => S(r), add_succ_r(k, b))
    }
}

fn add_comm(a: Nat, b: Nat) -> Eq(Nat, add(a, b), add(b, a)) {
    match a {
        Z => sym(add_zero_r(b)),
        S(k) => chain(
            cong(r => S(r), add_comm(k, b)),
            sym(add_succ_r(b, k))
        )
    }
}

fn add_assoc(a: Nat, b: Nat, c: Nat) -> Eq(Nat, add(add(a, b), c), add(a, add(b, c))) {
    match a {
        Z => refl,
        S(k) => cong(r => S(r), add_assoc(k, b, c))
    }
}

fn add_left_comm(a: Nat, b: Nat, c: Nat)
    -> Eq(Nat, add(a, add(b, c)), add(b, add(a, c))) {
    chain(
        sym(add_assoc(a, b, c)),
        cong(z => add(z, c), add_comm(a, b)),
        add_assoc(b, a, c)
    )
}

fn insert_sum(x: Nat, xs: ListNat) -> Eq(Nat, sum(insert(x, xs)), add(x, sum(xs))) {
    match xs {
        Nil => refl,
        Cons(h, t) => match le(x, h) as eb {
            True => cong(
                b => sum(match b {
                    True => Cons(x, Cons(h, t)),
                    False => Cons(h, insert(x, t))
                }),
                eb
            ),
            False => chain(
                cong(
                    b => sum(match b {
                        True => Cons(x, Cons(h, t)),
                        False => Cons(h, insert(x, t))
                    }),
                    eb
                ),
                cong(s => add(h, s), insert_sum(x, t)),
                add_left_comm(h, x, sum(t))
            )
        }
    }
}

fn solve(xs: ListNat) -> Eq(Nat, sum(isort(xs)), sum(xs)) {
    match xs {
        Nil => refl,
        Cons(h, t) => chain(
            insert_sum(h, isort(t)),
            cong(s => add(h, s), solve(t))
        )
    }
}
""",
    ),
    # -----------------------------------------------------------------------
    # Task 6: Unified Tree Mirror & Tail-Recursive Fast Inorder
    # -----------------------------------------------------------------------
    Task(
        id="pr06_tree_mirror_and_fast_inorder",
        title="Tree Mirror & Tail-Recursive Fast Inorder Equivalence",
        difficulty=6,
        description=(
            "The prelude defines list `append` & `rev`, binary tree `mirror(t)`, "
            "naive `inorder(t)`, and accumulator-based linear-time `inorder_acc(t, acc)`. "
            "Prove universally that running fast `inorder_acc` on the mirrored tree with "
            "empty accumulator produces the exact reverse of `inorder(t)`: for all `t : Tree`, "
            "`inorder_acc(mirror(t), Nil) = rev(inorder(t))`."
        ),
        prelude="""\
fn append(xs: ListNat, ys: ListNat) -> ListNat {
    match xs {
        Nil => ys,
        Cons(h, t) => Cons(h, append(t, ys))
    }
}

fn rev(xs: ListNat) -> ListNat {
    match xs {
        Nil => Nil,
        Cons(h, t) => append(rev(t), Cons(h, Nil))
    }
}

fn mirror(t: Tree) -> Tree {
    match t {
        Leaf => Leaf,
        Node(l, v, r) => Node(mirror(r), v, mirror(l))
    }
}

fn inorder(t: Tree) -> ListNat {
    match t {
        Leaf => Nil,
        Node(l, v, r) => append(inorder(l), Cons(v, inorder(r)))
    }
}

fn inorder_acc(t: Tree, acc: ListNat) -> ListNat {
    match t {
        Leaf => acc,
        Node(l, v, r) => inorder_acc(l, Cons(v, inorder_acc(r, acc)))
    }
}
""",
        target_signatures=(
            "fn solve(t: Tree) -> Eq(ListNat, inorder_acc(mirror(t), Nil), rev(inorder(t)))",
        ),
        reference_solution="""\
fn append_nil_r(xs: ListNat) -> Eq(ListNat, append(xs, Nil), xs) {
    match xs {
        Nil => refl,
        Cons(h, t) => cong(r => Cons(h, r), append_nil_r(t))
    }
}

fn append_assoc(xs: ListNat, ys: ListNat, zs: ListNat)
    -> Eq(ListNat, append(append(xs, ys), zs), append(xs, append(ys, zs))) {
    match xs {
        Nil => refl,
        Cons(h, t) => cong(r => Cons(h, r), append_assoc(t, ys, zs))
    }
}

fn rev_append(xs: ListNat, ys: ListNat)
    -> Eq(ListNat, rev(append(xs, ys)), append(rev(ys), rev(xs))) {
    match xs {
        Nil => sym(append_nil_r(rev(ys))),
        Cons(h, t) => chain(
            cong(z => append(z, Cons(h, Nil)), rev_append(t, ys)),
            append_assoc(rev(ys), rev(t), Cons(h, Nil))
        )
    }
}

fn inorder_acc_spec(t: Tree, acc: ListNat)
    -> Eq(ListNat, inorder_acc(t, acc), append(inorder(t), acc)) {
    match t {
        Leaf => refl,
        Node(l, v, r) => chain(
            inorder_acc_spec(l, Cons(v, inorder_acc(r, acc))),
            cong(z => append(inorder(l), Cons(v, z)), inorder_acc_spec(r, acc)),
            sym(append_assoc(inorder(l), Cons(v, inorder(r)), acc))
        )
    }
}

fn inorder_mirror(t: Tree) -> Eq(ListNat, inorder(mirror(t)), rev(inorder(t))) {
    match t {
        Leaf => refl,
        Node(l, v, r) => chain(
            cong(z => append(z, Cons(v, inorder(mirror(l)))), inorder_mirror(r)),
            cong(z => append(rev(inorder(r)), Cons(v, z)), inorder_mirror(l)),
            sym(append_assoc(rev(inorder(r)), Cons(v, Nil), rev(inorder(l)))),
            sym(rev_append(inorder(l), Cons(v, inorder(r))))
        )
    }
}

fn solve(t: Tree) -> Eq(ListNat, inorder_acc(mirror(t), Nil), rev(inorder(t))) {
    chain(
        inorder_acc_spec(mirror(t), Nil),
        append_nil_r(inorder(mirror(t))),
        inorder_mirror(t)
    )
}
""",
    ),
]

REFERENCE_SOLUTIONS: dict[str, str] = {t.id: t.reference_solution for t in TASKS}


def get_task(task_id: str) -> Task:
    """Return a PotetoProof Task by its unique ID."""
    for task in TASKS:
        if task.id == task_id:
            return task
    raise KeyError(f"Unknown PotetoProof task id: {task_id!r}")


def evaluate_task(
    task_id: str,
    source: str,
    max_reductions: int = 50_000,
) -> dict[str, Any]:
    """Verify a submitted PotetoProof solution for `task_id`."""
    task = get_task(task_id)
    return pp.evaluate_proof(
        prelude_source=task.prelude,
        target_signature=task.target_signatures,
        submitted_source=source,
        max_reductions=max_reductions,
    )


def verify_all(max_reductions: int = 50_000) -> dict[str, dict[str, Any]]:
    """Verify every PotetoProof reference solution through the trusted kernel."""
    report: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        t0 = time.perf_counter()
        res = evaluate_task(
            task.id,
            task.reference_solution,
            max_reductions=max_reductions,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        report[task.id] = {
            **res,
            "elapsed_ms": elapsed_ms,
        }
    return report


__all__ = [
    "LANGUAGE_ID",
    "LANGUAGE_NAME",
    "POTETOPROOF_SPEC",
    "LANGUAGE_SPEC",
    "Task",
    "TASKS",
    "REFERENCE_SOLUTIONS",
    "get_task",
    "evaluate_task",
    "verify_all",
]
