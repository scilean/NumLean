/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Machine.Int
public import NumLean.Kernel.Machine.Locals
public import NumLean.Kernel.Machine.Poly
public import NumLean.Kernel.Run.Buffers
public import NumLean.Kernel.IR.Interval

/-!
# The integers of a kernel bounded once: a polynomial in the numbers of a launch

The integers of the kernel language have no bound; a backend runs a kernel with machine integers. This file
bounds the magnitude of every integer a kernel can form, **once per kernel**, by a polynomial with natural
coefficients (`Bound.Poly`, `Machine/Poly.lean`) in the numbers of a launch (`Bound.Atom`: the number of groups,
the extents of the grid, the sizes and extents of the buffers, the magnitudes of the `int` parameters, …). A
launch evaluates the polynomial at its numbers and compares the value with `2 ^ 31` and `2 ^ 63`.

The entry points, after the steps of the analysis:

* `Kernel.bound : Kernel → Option Bound.Poly`: the polynomial (`none`: some integer has no bound, and the kernel
  cannot be run with machine integers);
* `Kernel.atoms`: the numbers of a launch, from its parameters, buffers and grid;
* `Kernel.width`: the test of a launch, one inequality (`Bound.width`): `some .i32` when the value is below
  `2 ^ 31`, `some .i64` below `2 ^ 63`, else `none`;
* `Kernel.launchWidth`: the test with the numbers read from the inputs of a launch on tensors (`Ins`), whose
  buffers of integers carry the proved range of their elements (`Ins.emags`); `AnyBuf.ofInt32Ranged`
  (`Machine/IntRange.lean`) makes a buffer with the exact range of its elements;
* `Kernel.boundAt`, `Kernel.widthAt`, `Kernel.launchWidthAt`: a second analysis, of one launch, with the numbers
  of that launch (`Kernel.launchAt`) in the place of the symbols. The test of a launch on the host
  (`Host.verdict`) does not use it; in NumLean only tests call it.

What they guarantee (`Machine/BoundLemmas.lean`; the proofs are in `Machine/Internal/`): when `Kernel.width`
gives a width for a launch whose calls satisfy their preconditions, every group of the launch issues on machine
integers of that width (`Machine/Int.lean`) exactly the stores of the semantics
(`Kernel.Lemmas.evalGroupW_eq_evalGroup`, `Kernel.Lemmas.storesW_eq_stores`; on tensors
`Kernel.Lemmas.storesW_eq_stores_of_launchWidth`; for the analysis of one launch
`Kernel.Lemmas.storesW_eq_stores_of_widthAt`). A per-element kernel and a store kernel are kernels
(`ElemKernel.toKernel`, `StoreKernel.toKernel`), so this covers them.

What the analysis refuses (`Kernel.bound = none`; the list is under "Limits"): a bound that is too large a
polynomial, an `int` variable that a loop changes otherwise than by adding or subtracting, the result of an
integer primitive whose range depends on a number of the launch, a small array of integers that is a parameter
or is loaded from a buffer, an element loaded from a shared array of integers.

## How the analysis works

The abstract value of an integer expression (`Bound.BV`) is a polynomial that bounds its magnitude:

* `|a + b|`, `|a - b|` by the sum of the bounds, `|a * b|` by the product, a quotient or a remainder (rounding
  toward zero) by the bound of the dividend, `min`, `max` and a choice by the coefficient-wise maximum;
* the position of the group (`Expr.gid`) by the number of groups, its index along the axis `k` of the launch grid
  (`Expr.gaxis r k`) by the extent of that axis (for the first axis, where the semantics takes no remainder, by
  the number of indices along it, `Bound.Atom.gaxis0 r`: the extent of the first axis when the grid has at most
  `r` axes), an extent or a size by its atom, the local index by the size of a work-group (a literal);
* an `int` parameter by its magnitude, an element of a buffer of integers by the proved magnitude of the
  elements of that buffer (`AnyBuf.ints` carries the proof);
* a loop variable, and the counter of a loop of the group, by the bounds of the loop;
* a quotient by a parameter, a size or an extent keeps its dividend and the divisor, and so does a loop variable
  below it: its product with the divisor is bounded by the dividend, as in a blocked loop;
* an `int` variable assigned in a loop by an invariant that is searched for and then checked (`Bound.chooseInv`):
  an index remembered from a loop variable is bounded;
* a counter, an `int` variable that a loop changes only by `x := x + e`, `x := e + x` or `x := x - e`: by
  `init + trips * step`, where `step` bounds what one iteration adds (`Bound.drift`: the sum of the bounds of the
  `e` of a sequence, the maximum over the branches of an `if`) and `trips` the number of iterations
  (`Bound.tripBound`: `hi - lo` between literal ends, else the sum of the magnitudes of the ends);
* a value that is known without the numbers of a launch keeps its sign: a literal, the local index and the
  arithmetic on such values are literal intervals (the field `lit` of `Bound.BV`, with the interval arithmetic
  of `IR/Interval.lean`), so `3 - 5` is `-2` and not at most `8`;
* a small array of integers (`Ty.iarr`) by one bound for all its components: a variable, a choice, the result
  of a primitive;
* the result of an integer primitive by the range that its rule (`Prim.range`) gives for the literal intervals
  of its arguments, and else by the range it gives without knowing the arguments, if it gives one, and else by the
  bounds of the arguments that the result is made of (`Prim.picks`: a component of a small array of integers read
  or stored).

The steps: `Bound.exprBound`, `Bound.stmtBound`, `Prog.bound` bound an expression, a statement and a program,
with the accumulator `Bound.Acc` of every integer seen on the way. `Kernel.boundIn` is the analysis for any
description of the numbers of a launch (`Bound.Launch`); `Kernel.bound` is its use with symbols
(`Kernel.launch`), `Kernel.boundAt` its use with the numbers of one launch (`Kernel.launchAt`).

The polynomial also bounds numbers that the semantics on machine integers does not form but a backend does
(`Kernel.scalars`): the number of work items of the launch, the numbers of scalars of the buffers, of the
outputs and of the shared arrays (the scalar positions a backend addresses), and the strides of the launch grid
that `Expr.gaxis` divides by.

In the analysis of one launch every number is a literal interval: the position of a group is in
`[0, groups - 1]`, a parameter is its value, the elements of a buffer of integers are in its proved range. So
signs are kept everywhere (`gid - 5` is at least `-5`), and the range rule of a primitive is asked with the
intervals of its arguments, whatever they are. It accepts kernels that have no polynomial (the vectors of
integers of `Lib/IVec.lean` built from the position, a primitive such as a maximum of two indices) and launches
that the polynomial refuses. It costs one analysis of the kernel per launch, where the polynomial is evaluated
in a few operations.

## Limits

A kernel that forms one of these has no polynomial (`Kernel.bound = none`):

* an integer whose bound is too large a polynomial: an arithmetic operation is bounded only when the bounds
  of its operands and its result are of bounded size (`Bound.ibinS`, `Bound.Poly.small`: at most `64` terms, of
  degree at most `16`, with coefficients and literal intervals below `2 ^ 64`). A product doubles the degree and
  squares the number of terms, so this is what makes the analysis end quickly on every kernel: in a loop that
  multiplies a variable by something that depends on it, every round of the search for an invariant would square
  the bound (`Tests/Kernel/Machine/Ends.lean`). A bound with a coefficient of `2 ^ 64` gives no machine integers
  anyway;
* an `int` variable that a loop changes otherwise than by adding or subtracting, and for which no invariant is
  found (`x := 2 * x`, `x := x + x`: the step would depend on the variable); a counter that a loop inside the loop
  changes;
* a private `int` variable that a loop of the group (`Prog.forRange`) assigns and that is read afterwards or in
  the next iteration: it has no bound in the loop and after it;
* the result of an integer primitive whose range rule needs the ranges of its arguments, when an argument is
  not a literal interval (it depends on a number of the launch): the rule is a function on intervals of
  integers, the analysis has polynomials, and nothing relates the two for a rule that is given as a function. So
  a vector of integers built from the position (`ivec(gid, …)`) or a component of it has no polynomial. The
  analysis of one launch bounds these (`Kernel.boundAt`);
* a small array of integers that is a parameter or is loaded from a buffer (no number of a launch stands for
  their components; in the analysis of one launch too);
* an element loaded from a shared array of integers (no bound is kept of what a step stores).

And these are bounded, but coarsely:

* in the polynomial, signs are tracked for literal intervals only: a difference with a number of the launch is
  bounded by the sum of the magnitudes, so `i - 1` for `i < n` is bounded by `n + 1` (the analysis of one launch
  keeps the signs);
* a counter is bounded as if every iteration added its greatest step, and the number of iterations of a loop
  whose ends are not literal intervals is bounded by the sum of their magnitudes;
* the conditions of `if` and `select` are not used: both branches are bounded for every value;
* a product of two indices along axes is bounded by the product of their bounds; only a quotient times its own
  divisor (a parameter, a size or an extent) is recognised as bounded by the dividend;
* the polynomial of the kernel is the coefficient-wise maximum of the bounds of its integers, and its value is the
  sum of its terms: the test compares the sum of the distinct monomials with the limit, which may be a small
  factor above the greatest integer.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Bound

/-! ### The steps of the abstract interpretation

The abstract values (`Bound.BV`), the operations on them, and the bound of an expression, of a statement and of a
program. The entry points (`Kernel.bound`, …) come after them. -/

/-- What is known of an integer: `p` bounds its magnitude. Two more facts make a quotient by a number of the
launch exact enough for blocked loops (`for j in [0 : n / P] do … j * P …`):

* `exact = some t`: the magnitude **is** the atom `t` (the value is that parameter, size or extent);
* `quot = some (num, t)`: the magnitude is at most `num / t` (the value is a quotient by something whose magnitude
  is the atom `t`, or a loop variable below such a quotient). Its product with a value that is exactly `t` is
  bounded by `num`.

And one fact keeps the sign of a value that is known without the numbers of a launch:

* `lit = some i`: the value lies in the interval `i` of integers (a literal, the local index, arithmetic on
  such values; in the analysis of one launch, `Kernel.boundAt`, every number of the launch). The range rule of
  an integer primitive (`Prim.range`) is on intervals: it is asked with these.

For a small array of integers (`Ty.iarr`) the facts hold of every component. -/
structure BV where
  p : Poly
  exact : Option Atom := none
  quot : Option (Poly × Atom) := none
  lit : Option Range.Itv := none

/-- The bound `p`, and nothing more. -/
def BV.ofPoly (p : Poly) : BV := { p := p }

/-- A value that is the atom `t`. -/
def BV.ofAtom (t : Atom) : BV := { p := .atom t, exact := some t }

/-- A value of the interval `i`: its magnitude is at most the constant `i.mag`. -/
def BV.ofItv (i : Range.Itv) : BV := { p := .const i.mag, lit := some i }

/-- The bounds of the `int` variables in scope. -/
abbrev AEnv := List (Option BV)

/-- The integers seen so far: whether all of them had a bound, and a bound of all of them. -/
structure Acc where
  ok : Bool := true
  hull : Poly := ⟨[]⟩

/-- The accumulator after one more integer: with a bound it joins the hull, without one nothing is good. -/
def Acc.note (a : Acc) : Option BV → Acc
  | some v => { a with hull := a.hull.cmax v.p }
  | none => { a with ok := false }

/-- A result, noted in the accumulator. -/
def note (r : Option BV) (a : Acc) : Option BV × Acc := (r, a.note r)

/-- A binary operation on bounds that may be unknown. -/
def lift2 (f : BV → BV → BV) : Option BV → Option BV → Option BV
  | some a, some b => some (f a b)
  | _, _ => none

/-- The product: a quotient by `t` times a value that is exactly `t` is bounded by the dividend. -/
def BV.mul (a b : BV) : BV :=
  match a.quot, b.exact, b.quot, a.exact with
  | some (num, t), some t', _, _ => if t = t' then .ofPoly num else .ofPoly (a.p.mul b.p)
  | _, _, some (num, t), some t' => if t = t' then .ofPoly num else .ofPoly (a.p.mul b.p)
  | _, _, _, _ => .ofPoly (a.p.mul b.p)

/-- The quotient (rounding toward zero): at most the dividend; by a value that is exactly `t`, at most the
dividend's bound divided by `t`. -/
def BV.div (a b : BV) : BV :=
  match b.exact with
  | some t => { p := a.p, quot := some (a.p, t) }
  | none => .ofPoly a.p

/-- Either of two values. -/
def BV.join (a b : BV) : BV := { p := a.p.cmax b.p, lit := Range.lift2 Range.Itv.join a.lit b.lit }

/-- The negation: the same magnitude, the interval mirrored. -/
def BV.neg (a : BV) : BV := { a with lit := a.lit.map Range.Itv.neg }

/-- The bound of a binary integer operation from the magnitudes. -/
def ibinMag : IBin → BV → BV → BV
  | .add, a, b => .ofPoly (a.p.add b.p)
  | .sub, a, b => .ofPoly (a.p.add b.p)
  | .mul, a, b => a.mul b
  | .div, a, b => a.div b
  | .mod, a, _ => .ofPoly a.p
  | .min, a, b => a.join b
  | .max, a, b => a.join b

/-- The bound of a binary integer operation: the interval of the result when both operands lie in literal
intervals (`Range.ibin`, which keeps the signs), else from the magnitudes. -/
def ibin (op : IBin) (a b : BV) : BV :=
  match a.lit, b.lit with
  | some i, some j => .ofItv (Range.ibin op i j)
  | _, _ => ibinMag op a b

/-- A bound of bounded size: its polynomial is `Poly.small` and its literal interval, if any, has a magnitude
below `Poly.maxCoeff`. -/
def BV.small (v : BV) : Bool := v.p.small && v.lit.all fun i => decide (i.mag < Poly.maxCoeff)

/-- **The bound of a binary integer operation, kept of bounded size**: `ibin` when both operands and the result
are `BV.small`, else nothing (no bound). This keeps every polynomial the analysis forms small, so the analysis
ends quickly whatever the kernel: a loop that multiplies a variable by something that depends on it would
otherwise double the degree of its bound at every round of the search for an invariant. -/
def ibinS (op : IBin) (a b : BV) : Option BV :=
  if a.small && b.small then
    let r := ibin op a b
    if r.small then some r else none
  else none

/-- The loop variable of `for i in [lo:hi]`: the values `lo, …, hi - 1`. From `0` it is below `hi`, so it keeps
what is known of `hi` as a quotient; between literal intervals it lies in a literal interval. -/
def loopVar : Option BV → Option BV → Option BV
  | some l, some h =>
    some { p := l.p.cmax h.p, quot := if l.p.terms.isEmpty then h.quot else none
           lit := match l.lit, h.lit with
             | some i, some j => some ⟨i.lo, j.hi - 1⟩
             | _, _ => none }
  | _, _ => none

/-- **The result of an integer primitive**, an `int` or a small array of integers (one bound for all its
components): the range that its rule (`Prim.range`) gives for the literal intervals `rs` of the arguments, and
else the range it gives when nothing is known of the arguments; `none` when the rule gives no range. The rule is
on intervals of integers, so an argument that is bounded by a polynomial only counts as unknown to it; when it gives
no range, a primitive whose result is made of some of its arguments (`Prim.picks`) has the join of their bounds and
of `0`. -/
def callBound {args : List Ty} {ret : Ty} (f : Prim args ret) (rs : Fin args.length → Option BV) : Option BV :=
  match f.range fun i => (rs i).bind (·.lit) with
  | some i => some (.ofItv i)
  | none =>
    match f.range fun _ => none with
    | some i => some (.ofItv i)
    | none => f.picks.bind fun js => js.foldl (fun acc j => lift2 BV.join acc (rs j)) (some (.ofItv (.point 0)))

/-- The bounds of the arguments of a call and the accumulator after them: `step j acc` is the bound of the
argument `j` and the accumulator after it. -/
def foldArgs {n : Nat} (step : Fin n → Acc → Option BV × Acc) (l : List (Fin n)) (acc : Acc) :
    (Fin n → Option BV) × Acc :=
  l.foldl (fun s j => let r := step j s.2; (fun i => if i = j then r.1 else s.1 i, r.2)) (fun _ => none, acc)

/-- The numbers a piece of code sees, as bounds in the numbers of a launch. -/
structure Launch where
  /-- The position of the group in the launch. -/
  gid : BV
  /-- The index of the group along the first of `r` axes of the launch grid. -/
  gfirst : Nat → BV
  /-- A literal interval of the index of the group along an axis of the launch grid other than the first, if one
  is known. -/
  gax : Nat → Option Range.Itv := fun _ => none
  /-- The extent of an axis of the launch grid. -/
  odim : Nat → BV
  /-- The number of elements of the readable buffer at a position. -/
  size : Nat → BV
  /-- The extent of an axis of the readable buffer at a position. -/
  dim : Nat → Nat → BV
  /-- What is known of the `int` parameters, by position. -/
  iparams : List (Option BV)
  /-- For a readable buffer of integers: what is known of every element (and of zero, what a load outside the
  buffer gives), by position. -/
  erange : Nat → Option BV

variable {S : Sig}

/-- The bound of the index `Expr.gaxis r k` of the group along an axis of the launch grid: the extent of the
axis, and for the first axis (where the semantics takes no remainder) the number of indices along it. -/
def Launch.gaxis (c : Launch) (r k : Nat) : BV :=
  if k = 0 then c.gfirst r else { p := (c.odim k).p, lit := c.gax k }

/-- The bound of an expression (for an `int`) and the accumulator after every integer subexpression of it. -/
def exprBound (c : Launch) {Γ : List Ty} (ρ : AEnv) : {τ : Ty} → Expr S Γ τ → Acc → Option BV × Acc
  | .int, .var v, acc => note (ρ.getD v.idx none) acc
  | .iarr _, .var v, acc => note (ρ.getD v.idx none) acc
  | .iarr _, .param _, acc => note none acc
  | .iarr _, .load _ i, acc => note none (exprBound c ρ i acc).2
  | .iarr _, .select k a b, acc =>
    let ra := exprBound c ρ a (exprBound c ρ k acc).2
    let rb := exprBound c ρ b ra.2
    note (lift2 BV.join ra.1 rb.1) rb.2
  | .iarr _, .call f xs, acc =>
    let r := foldArgs (fun j acc => exprBound c ρ (xs j) acc) (List.finRange _) acc
    note (callBound f r.1) r.2
  | _, .var _, acc => (none, acc)
  | .int, .param v, acc => note (c.iparams.getD v.idx none) acc
  | _, .param _, acc => (none, acc)
  | _, .gid, acc => note (some c.gid) acc
  | _, .len b, acc => note (some (c.size b.idx)) acc
  | _, .dim b k, acc => note (some (c.dim b.idx k)) acc
  | _, .odim k, acc => note (some (c.odim k)) acc
  -- a backend may compute the index from the position: the stride and the extent are its integers too
  | _, .gaxis r k, acc =>
    let stride := (List.range' (k + 1) (r - (k + 1))).foldl (fun p l => p.mul (c.odim l).p) (.const 1)
    (some (c.gaxis r k),
      acc.note (some (.ofPoly (((c.gid.p.cmax stride).cmax (c.odim k).p).cmax (c.gaxis r k).p))))
  | .int, .load b i, acc =>
    note (c.erange b.idx) (((exprBound c ρ i acc).2).note (some (c.size b.idx)))
  | _, .load b i, acc => (none, ((exprBound c ρ i acc).2).note (some (c.size b.idx)))
  | _, .loadv b n i, acc =>
    let r := exprBound c ρ i acc
    (none, ((r.2.note (r.1.map fun t => .ofPoly (((Poly.const n).mul t.p).add (.const n)))).note
      (some (c.size b.idx))))
  | _, .litInt n, acc => note (some (.ofItv (.point n))) acc
  | _, .litNat _, acc => (none, acc)
  | _, .litSci _ _ _, acc => (none, acc)
  | _, .litBool _, acc => (none, acc)
  | _, .runa _ a, acc => (none, (exprBound c ρ a acc).2)
  | _, .rbin _ a b, acc => (none, (exprBound c ρ b (exprBound c ρ a acc).2).2)
  | _, .ineg a, acc =>
    let r := exprBound c ρ a acc
    note (r.1.map BV.neg) r.2
  | _, .ibin op a b, acc =>
    let ra := exprBound c ρ a acc
    let rb := exprBound c ρ b ra.2
    note (ra.1.bind fun x => rb.1.bind (ibinS op x)) rb.2
  | _, .rcmp _ a b, acc => (none, (exprBound c ρ b (exprBound c ρ a acc).2).2)
  | _, .icmp _ a b, acc => (none, (exprBound c ρ b (exprBound c ρ a acc).2).2)
  | _, .not a, acc => (none, (exprBound c ρ a acc).2)
  | _, .and a b, acc => (none, (exprBound c ρ b (exprBound c ρ a acc).2).2)
  | _, .or a b, acc => (none, (exprBound c ρ b (exprBound c ρ a acc).2).2)
  | .int, .select k a b, acc =>
    let ra := exprBound c ρ a (exprBound c ρ k acc).2
    let rb := exprBound c ρ b ra.2
    note (lift2 BV.join ra.1 rb.1) rb.2
  | _, .select k a b, acc => (none, (exprBound c ρ b (exprBound c ρ a (exprBound c ρ k acc).2).2).2)
  | _, .toReal a, acc => (none, (exprBound c ρ a acc).2)
  | _, .vofFn f, acc => (none, (List.finRange _).foldl (fun acc j => (exprBound c ρ (f j) acc).2) acc)
  | .int, .call f xs, acc =>
    let r := foldArgs (fun j acc => exprBound c ρ (xs j) acc) (List.finRange _) acc
    note (callBound f r.1) r.2
  | _, .call _ xs, acc => (none, (List.finRange _).foldl (fun acc j => (exprBound c ρ (xs j) acc).2) acc)
  | _, .vconst a, acc => (none, (exprBound c ρ a acc).2)
  | _, .vuna _ a, acc => (none, (exprBound c ρ a acc).2)
  | _, .vbin _ a b, acc => (none, (exprBound c ρ b (exprBound c ρ a acc).2).2)
  | _, .comp a k, acc => (none, (exprBound c ρ k (exprBound c ρ a acc).2).2)
  | _, .dot a b, acc => (none, (exprBound c ρ b (exprBound c ρ a acc).2).2)

/-- The pointwise join; a position that only one side has is dropped (nothing is known there). -/
def joinEnv : AEnv → AEnv → AEnv
  | a :: as, b :: bs => lift2 BV.join a b :: joinEnv as bs
  | _, _ => []

/-- Whether the claim "the value lies in `old`" follows from "it lies in `new`": `old` claims nothing, or `new` is
an interval inside it. -/
def litLe : Option Range.Itv → Option Range.Itv → Bool
  | _, none => true
  | none, some _ => false
  | some i, some j => decide (j.lo ≤ i.lo) && decide (i.hi ≤ j.hi)

/-- Whether everything `old` claims follows from `new`: a bound that is no larger, and `old` claims nothing more
(an invariant carries the bound only: `joinEnv` drops the other facts). -/
def entails : AEnv → AEnv → Bool
  | _, [] => true
  | [], o :: os => o.isNone && entails [] os
  | n :: ns, o :: os =>
    (match o, n with
      | none, _ => true
      | some y, some x => x.p.le y.p && y.exact.isNone && y.quot.isNone && litLe x.lit y.lit
      | some _, none => false) && entails ns os

/-- The join of the search for an invariant: as `joinEnv`, and a literal interval is kept only where both sides
have the same one (a growing interval would not settle; the magnitudes do, coefficient by coefficient). -/
def widenEnv : AEnv → AEnv → AEnv
  | a :: as, b :: bs =>
    lift2 (fun x y => { x.join y with lit := match x.lit, y.lit with
      | some i, some j => if i.lo = j.lo ∧ i.hi = j.hi then some i else none
      | _, _ => none }) a b :: widenEnv as bs
  | _, _ => []

/-- The search for an invariant of a loop: join the environment with the one after one more iteration, until
that adds nothing or the fuel is spent. -/
def widen (f : AEnv → AEnv) : Nat → AEnv → AEnv
  | 0, ρ => ρ
  | fuel + 1, ρ =>
    let ρ' := f ρ
    if entails ρ' ρ then ρ else widen f fuel (widenEnv ρ ρ')

/-- The iterations of the invariant search: enough for an index remembered from a loop variable. -/
def widenFuel : Nat := 8

/-- The candidate invariant of a loop: what the search finds if one more iteration adds nothing to it, else "a
variable assigned in the body (`outer`) is unknown". The candidate is checked where it is used. -/
def chooseInv (step : AEnv → AEnv) (ρ : AEnv) (outer : List Nat) : AEnv :=
  let found := widen step widenFuel ρ
  if entails (step found) found then found else outer.foldl (fun ρ j => ρ.set j none) ρ

/-! ### Counters

A variable that a loop adds to has no invariant of the kind above: its bound grows with every iteration. It has
the bound `init + trips * step` when the loop changes it only by adding or subtracting (`x := x + e`,
`x := e + x`, `x := x - e`), where `step` bounds what one iteration adds (`Bound.drift`) and `trips` the number of
iterations (`Bound.tripBound`). -/

/-- Whether the local at the index `j` is an `int`. -/
def isIntAt : List Ty → Nat → Bool
  | .int :: _, 0 => true
  | _ :: Γ, j + 1 => isIntAt Γ j
  | _, _ => false

/-- Whether the expression is the local at the index `j`. -/
def isVar {Γ : List Ty} (j : Nat) : Expr S Γ .int → Bool
  | .var v => v.idx == j
  | _ => false

/-- The bound of the magnitude of an expression analysed on its own: `none` when the expression or one of its
integers has no bound. -/
def exprMag (c : Launch) {Γ : List Ty} (ρ : AEnv) (e : Expr S Γ .int) : Option Poly :=
  let r := exprBound c ρ e {}
  if r.2.ok then r.1.map (·.p) else none

/-- What the assignment `x := e` adds to the local `x` at the index `j`, in magnitude: for `x + e'`, `e' + x`
and `x - e'` the bound of `e'`; `none` for another expression. -/
def incrOf (c : Launch) {Γ : List Ty} (ρ : AEnv) (j : Nat) : Expr S Γ .int → Option Poly
  | .ibin .add a b => if isVar j a then exprMag c ρ b else if isVar j b then exprMag c ρ a else none
  | .ibin .sub a b => if isVar j a then exprMag c ρ b else none
  | _ => none

/-- A bound of the number of iterations of `for i in [lo:hi]`: `hi - lo` between literal intervals, else the sum
of the magnitudes. -/
def tripBound : Option BV → Option BV → Poly
  | some l, some h =>
    match l.lit, h.lit with
    | some i, some j => .const (j.hi - i.lo).toNat
    | _, _ => l.p.add h.p
  | _, _ => ⟨[]⟩

/-- The abstract environment that knows nothing of the counters `cs`. -/
def dropCounters (cs : List (Nat × Poly)) (ρ : AEnv) : AEnv := cs.foldl (fun ρ' jd => ρ'.set jd.1 none) ρ

/-- The bound of a counter in and after its loop is what the analysis may claim: the initial bound `init` plus
`trips` times the step `D`, and nothing more. -/
def counterOK (trips D : Poly) : Option BV → Option BV → Bool
  | some v0, some vh => vh.exact.isNone && vh.quot.isNone && vh.lit.isNone && (v0.p.add (trips.mul D)).le vh.p
  | _, _ => false

/-- **The checks of a loop that the proof uses**, for the bounds `ρ` before the loop, the bounds `ρh` claimed in
and after it, the bounds `after` after one iteration from `ρh`, and the counters `cs` (each with the bound of its
step): but for the counters, `ρh` holds before the loop and again after the body; and a counter is an `int` with
the bound `init + trips * step` at least, that the body changes by its step at most (`dr`: the step of the body
from `ρh`). Without counters this is `entails ρ ρh && entails after ρh`. -/
def loopCheck (ints : Nat → Bool) (trips : Poly) (dr : Nat → Option Poly) (ρ ρh after : AEnv)
    (cs : List (Nat × Poly)) : Bool :=
  entails ρ (dropCounters cs ρh) && entails after (dropCounters cs ρh) &&
    cs.all fun jd => ints jd.1 && counterOK trips jd.2 (ρ.getD jd.1 none) (ρh.getD jd.1 none) &&
      (match dr jd.1 with
        | some D => D.le jd.2
        | none => false)

/-- **The candidate invariant of a loop with its counters**: the invariant of `chooseInv`; and when that leaves
`int` variables unknown that had a bound before the loop and that the body changes only by a step (`dr j ρ'`: the
step of the variable `j` in the body from the bounds `ρ'`), these are counters: the invariant of the other
variables is searched again without them, and each counter gets `init + trips * step`. The candidate is checked
where it is used (`loopCheck`). -/
def loopInv (ints : Nat → Bool) (trips : Poly) (step : AEnv → AEnv) (dr : Nat → AEnv → Option Poly) (ρ : AEnv)
    (outer : List Nat) : AEnv × List (Nat × Poly) :=
  let ρ0 := chooseInv step ρ outer
  -- the candidates, and their steps from bounds in which a candidate counts as zero: a step that depends on a
  -- counter is too small here, and the check of the loop refuses it
  let cand := outer.eraseDups.filter fun j => ints j && (ρ0.getD j none).isNone && (ρ.getD j none).isSome
  let ρc := cand.foldl (fun ρ' j => ρ'.set j (some (.ofPoly ⟨[]⟩))) ρ0
  let cs := cand.filterMap fun j => (dr j ρc).map fun D => (j, D)
  if cs.isEmpty then (ρ0, [])
  else
    let ρx := chooseInv step (dropCounters cs ρ) outer
    (cs.foldl (fun ρ' jd =>
      ρ'.set jd.1 ((ρ.getD jd.1 none).map fun v0 => .ofPoly (v0.p.add (trips.mul jd.2)))) ρx, cs)

mutual

/-- The bounds of the variables after the statement, and the accumulator. -/
def stmtBound (c : Launch) : {Γ : List Ty} → Stmt S Γ → AEnv → Acc → AEnv × Acc
  | _, .skip, ρ, acc => (ρ, acc)
  | _, .seq a b, ρ, acc =>
    let ra := stmtBound c a ρ acc
    stmtBound c b ra.1 ra.2
  | _, .assign v e, ρ, acc =>
    let r := exprBound c ρ e acc
    (ρ.set v.idx r.1, r.2)
  | _, .setComp _ k e, ρ, acc => (ρ, (exprBound c ρ e (exprBound c ρ k acc).2).2)
  | _, .letMut e rest, ρ, acc =>
    let r := exprBound c ρ e acc
    let rr := stmtBound c rest (r.1 :: ρ) r.2
    (rr.1.tail, rr.2)
  | _, .ite k t e, ρ, acc =>
    let rt := stmtBound c t ρ (exprBound c ρ k acc).2
    let re := stmtBound c e ρ rt.2
    (joinEnv rt.1 re.1, re.2)
  | Γ, .forRange lo hi body, ρ, acc =>
    let rl := exprBound c ρ lo acc
    let rh := exprBound c ρ hi rl.2
    -- the loop variable takes the values `lo, …, hi - 1`
    let iv := loopVar rl.1 rh.1
    let li := loopInv (isIntAt Γ) (tripBound rl.1 rh.1)
      (fun ρ' => (stmtBound c body (iv :: ρ') (rh.2.note iv)).1.tail)
      (fun j ρ' => drift c body (j + 1) (iv :: ρ')) ρ
      (body.assigned.filterMap fun j => if j = 0 then none else some (j - 1))
    let rb := stmtBound c body (iv :: li.1) (rh.2.note iv)
    -- the checks the proof uses: the invariant holds before the loop and again after the body, and the
    -- counters change by their steps
    (li.1,
      if loopCheck (isIntAt Γ) (tripBound rl.1 rh.1) (fun j => drift c body (j + 1) (iv :: li.1)) ρ li.1 rb.1.tail li.2
      then rb.2 else { rb.2 with ok := false })
  | _, .store _ i e, ρ, acc => (ρ, (exprBound c ρ e (exprBound c ρ i acc).2).2)

/-- **The step of a variable**: a polynomial that bounds the magnitude of what the statement adds to the `int`
local at the index `j`, from the bounds `ρ` of the locals; `none` when the statement assigns the local otherwise
than by `x := x + e`, `x := e + x`, `x := x - e` (or in a loop of its own), or when a bound is missing on the
way. -/
def drift (c : Launch) : {Γ : List Ty} → Stmt S Γ → Nat → AEnv → Option Poly
  | _, .skip, _, _ => some ⟨[]⟩
  | _, .seq a b, j, ρ =>
    let ra := stmtBound c a ρ {}
    if ra.2.ok then
      match drift c a j ρ, drift c b j ra.1 with
      | some x, some y => some (x.add y)
      | _, _ => none
    else none
  | _, .assign (τ := .int) v e, j, ρ => if v.idx = j then incrOf c ρ j e else some ⟨[]⟩
  | _, .assign v _, j, _ => if v.idx = j then none else some ⟨[]⟩
  | _, .setComp _ _ _, _, _ => some ⟨[]⟩
  | _, .letMut e rest, j, ρ =>
    let r := exprBound c ρ e {}
    if r.2.ok then drift c rest (j + 1) (r.1 :: ρ) else none
  | _, .ite _ t e, j, ρ =>
    match drift c t j ρ, drift c e j ρ with
    | some x, some y => some (x.cmax y)
    | _, _ => none
  | _, .forRange _ _ body, j, _ => if body.assigned.contains (j + 1) then none else some ⟨[]⟩
  | _, .store _ _ _, _, _ => some ⟨[]⟩

end

/-- The polynomial of a good accumulator. -/
def Acc.poly (a : Acc) : Option Poly := if a.ok then some a.hull else none

/-- **The test of a launch**: the narrowest machine integers for the numbers `ν`, by one inequality. -/
def width (p : Poly) (ν : Atom → Nat) : Option IntW := IntW.ofMag (p.eval ν)

/-- The bounds of the parameters from the position `j` on. -/
def paramBoundsFrom (j : Nat) : List Ty → List (Option BV)
  | [] => []
  | .int :: Γ => some (.ofAtom (.param j)) :: paramBoundsFrom (j + 1) Γ
  | _ :: Γ => none :: paramBoundsFrom (j + 1) Γ

/-- The bounds of the parameters of a signature: the magnitude of the `int` parameter `j` is its atom. -/
def paramBounds (params : List Ty) : List (Option BV) := paramBoundsFrom 0 params

/-- The numbers of a launch as the code of a work item sees them (`stepSig`), inside the loops of the group with the
counters `ctr`: the shared arrays, whose sizes are literals, come before the buffers, and the local index, which
is below the size `groupSize` of a work-group, before the counters and the parameters. -/
def wlaunch (shared : List Ty) (sharedSizes : List Nat) (groupSize : Nat) (c : Launch) (ctr : List (Option BV)) : Launch :=
  let ns := shared.length
  { gid := c.gid
    gfirst := c.gfirst
    gax := c.gax
    odim := c.odim
    size := fun b => if b < ns then .ofPoly (.const (sharedSizes.getD b 0)) else c.size (b - ns)
    dim := fun b a =>
      if b < ns then .ofPoly (if a = 0 then .const (sharedSizes.getD b 0) else .const 1) else c.dim (b - ns) a
    erange := fun b => if b < ns then none else c.erange (b - ns)
    iparams := some { p := .const groupSize, lit := some ⟨0, (groupSize : Int) - 1⟩ } :: (ctr ++ c.iparams) }

/-- The numbers of a launch as a uniform expression sees them (`uniformSig`). -/
def ulaunch (c : Launch) (ctr : List (Option BV)) : Launch := { c with iparams := ctr ++ c.iparams }

end Bound

/-- **The bounds of the private variables after a program, and the accumulator**, for the numbers `c` of a launch,
the bounds `ctr` of the counters of the enclosing loops and the bounds `ρ` of the private variables. A private
variable that a loop of the group assigns has no bound in the loop and after it; that this describes the
variables before the loop and again after its body is checked (`Bound.entails`). -/
def Prog.bound {S : Sig} {shared : List Ty} (sharedSizes : List Nat) (groupSize : Nat) (c : Bound.Launch) :
    {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → List (Option Bound.BV) → Bound.AEnv → Bound.Acc →
      Bound.AEnv × Bound.Acc
  | _, _, .skip, _, ρ, acc => (ρ, acc)
  | _, _, .seq a b, ctr, ρ, acc =>
    let ra := a.bound sharedSizes groupSize c ctr ρ acc
    b.bound sharedSizes groupSize c ctr ra.1 ra.2
  | _, _, .step s, ctr, ρ, acc => Bound.stmtBound (Bound.wlaunch shared sharedSizes groupSize c ctr) s ρ acc
  | _, _, .letMut e rest, ctr, ρ, acc =>
    let r := Bound.exprBound (Bound.wlaunch shared sharedSizes groupSize c ctr) ρ e acc
    let rr := rest.bound sharedSizes groupSize c ctr (r.1 :: ρ) r.2
    (rr.1.tail, rr.2)
  | _, _, .forRange lo hi body, ctr, ρ, acc =>
    let rl := Bound.exprBound (Bound.ulaunch c ctr) [] lo acc
    let rh := Bound.exprBound (Bound.ulaunch c ctr) [] hi rl.2
    let iv := Bound.loopVar rl.1 rh.1
    let ρh := body.assigned.foldl (fun ρ j => ρ.set j none) ρ
    let rb := body.bound sharedSizes groupSize c (iv :: ctr) ρh (rh.2.note iv)
    -- the two checks the proof uses: `ρh` holds before the loop, and again after the body
    (ρh, if Bound.entails ρ ρh && Bound.entails rb.1 ρh then rb.2 else { rb.2 with ok := false })

/-- The numbers of a launch of a kernel, as symbols: every number is its atom. -/
def Kernel.launch (k : Kernel) : Bound.Launch where
  gid := .ofPoly (.atom .groups)
  gfirst r := .ofPoly (.atom (.gaxis0 r))
  odim a := .ofAtom (.gdim a)
  size b := .ofAtom (.size b)
  dim b a := .ofAtom (.dim b a)
  iparams := Bound.paramBounds k.sig.params
  erange b := some (.ofPoly (.atom (.erange b)))

/-- What a backend passes and addresses beyond the integers of the code: the number of work items, the number of
groups, the numbers of scalars of the shared arrays, of the buffers and of the outputs; `groups`, `size` and
`osize` are the number of groups and the numbers of elements of the buffers and of the outputs. -/
def Kernel.scalars (k : Kernel) (groups : Bound.Poly) (size osize : Nat → Bound.Poly) : List Bound.Poly :=
  groups.mul (.const k.groupSize) :: groups ::
    ((k.shared.zipIdx.map fun (τ, a) => Bound.Poly.const (k.sharedSizes.getD a 0 * τ.width)) ++
      (k.sig.bufs.zipIdx.map fun (τ, j) => (Bound.Poly.const τ.width).mul (size j)) ++
      (k.sig.outs.zipIdx.map fun (τ, j) => (Bound.Poly.const τ.width).mul (osize j)))

/-- **The bound of every integer of a kernel for the numbers `c` of a launch** (symbols, or the numbers of one
launch), with the bounds `scalars` of what a backend passes and addresses; `none` when some integer has no
bound. -/
def Kernel.boundIn (k : Kernel) (c : Bound.Launch) (scalars : List Bound.Poly) : Option Bound.Poly :=
  let na := k.groupAxes.length
  -- the local indices of a work item along the axes of its group: its first private variables
  let lranges : Bound.AEnv := (List.range na).map fun j =>
    some { p := .const (k.groupAxes.getD j 1), lit := some ⟨0, (k.groupAxes.getD j 1 : Int) - 1⟩ }
  let acc0 : Bound.Acc :=
    { hull := (((c.iparams.filterMap id).map (·.p)) ++ scalars).foldl Bound.Poly.cmax ⟨[]⟩ }
  (k.body.bound k.sharedSizes k.groupSize c [] lranges acc0).2.poly

/-! ### The entry points

`Kernel.bound` (the polynomial of a kernel), `Kernel.atoms` and `Kernel.width` (the test of a launch), then the
analysis of one launch and the tests on tensors (`Kernel.launchWidth`). -/

/-- **The bound of every integer of a kernel**, as a polynomial in the numbers of a launch; `none` when some
integer has no bound. Computed once per kernel. -/
def Kernel.bound (k : Kernel) : Option Bound.Poly :=
  k.boundIn k.launch (k.scalars (.atom .groups) (fun j => .atom (.size j)) (fun j => .atom (.osize j)))

section Atoms

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- **The numbers of a launch of a kernel**, for its polynomial: the number of groups, the extents and the number
of indices along the first axis of the grid `gdims`, the sizes and the extents of the buffers, the sizes `osizes`
of the outputs, the magnitudes of the `int` parameters, and for the buffer of integers at the position `b` the
magnitude `eranges[b]` that bounds its elements; a product and a quotient rounded up of such numbers
(`Bound.Atom.mul`, `Bound.Atom.cdiv`). The symbolic atoms (`Bound.Atom.loc`, `Bound.Atom.gix`) are not numbers of
a launch and get `0`: no polynomial that is evaluated at these numbers has one. -/
def Kernel.atoms (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims osizes eranges : List Nat) : Bound.Atom → Nat
  | .groups => axesSize gdims
  | .gdim j => gdims.getD j 1
  | .gaxis0 r => (axesSize gdims - 1) / axisStride gdims r 0 + 1
  | .size b => bufs.sizeAt b
  | .dim b a => bufs.dimAt b a
  | .osize j => osizes.getD j 0
  | .param j => (params.intAt j).natAbs
  | .erange b => eranges.getD b 0
  | .loc _ => 0
  | .gix _ _ => 0
  | .mul a b => Kernel.atoms k params bufs gdims osizes eranges a * Kernel.atoms k params bufs gdims osizes eranges b
  | .cdiv a c =>
    (Kernel.atoms k params bufs gdims osizes eranges a - 1) / Kernel.atoms k params bufs gdims osizes eranges c + 1

/-- **The machine integers of a launch**: `some .i32` when the polynomial of the kernel at the numbers of the
launch is below `2 ^ 31`, `some .i64` when it is below `2 ^ 63`; `none` when it is not, or when the kernel has no
polynomial. A backend computes `Kernel.bound` once and tests one inequality at a launch (`Bound.width`). -/
def Kernel.width (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims osizes eranges : List Nat) : Option IntW :=
  k.bound.bind fun p => Bound.width p (k.atoms params bufs gdims osizes eranges)

/-! ### The analysis of one launch

The same analysis with the numbers of one launch in the place of the symbols: every number is a literal interval,
so the signs are kept, and the range rule of an integer primitive (`Prim.range`) is asked with the intervals of
its arguments. It bounds more kernels than the polynomial (small arrays of integers that are not literals, the
result of a primitive from its arguments) and it is run once per launch, not once per kernel. -/

/-- The `int` parameters of a launch as literal intervals: each is its value. -/
def Bound.paramLits : {Γ : List Ty} → Env R Γ → List (Option Bound.BV)
  | [], _ => []
  | .int :: _, ρ => some (.ofItv (.point ρ.1)) :: Bound.paramLits ρ.2
  | .real :: _, ρ => none :: Bound.paramLits ρ.2
  | .bool :: _, ρ => none :: Bound.paramLits ρ.2
  | .arr _ :: _, ρ => none :: Bound.paramLits ρ.2
  | .uint _ :: _, ρ => none :: Bound.paramLits ρ.2
  | .iarr _ :: _, ρ => none :: Bound.paramLits ρ.2

/-- **The numbers of one launch of a kernel**, as literal intervals: the position of a group is in
`[0, groups - 1]`, its index along an axis below the extent, a size, an extent and an `int` parameter are their
values, and the elements of the buffer of integers at the position `b` are in `eitvs[b]` (unknown when that is
`none`). -/
def Kernel.launchAt (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims : List Nat) (eitvs : List (Option Range.Itv)) : Bound.Launch where
  gid := .ofItv ⟨0, (axesSize gdims : Int) - 1⟩
  gfirst r := .ofItv ⟨0, (((axesSize gdims - 1) / axisStride gdims r 0 : Nat) : Int)⟩
  gax a := some ⟨0, (gdims.getD a 1 : Int) - 1⟩
  odim a := .ofItv (.point (gdims.getD a 1 : Nat))
  size b := .ofItv (.point (bufs.sizeAt b : Nat))
  dim b a := .ofItv (.point (bufs.dimAt b a : Nat))
  iparams := Bound.paramLits params
  erange b := (eitvs.getD b none).map .ofItv

/-- **The bound of every integer of one launch of a kernel**: a number, from the analysis of the kernel with the
numbers of the launch (`Kernel.launchAt`); `none` when some integer has no bound. `osizes`: the numbers of
elements of the outputs; `eitvs`: for every buffer of integers an interval that holds its elements and zero. -/
def Kernel.boundAt (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims osizes : List Nat) (eitvs : List (Option Range.Itv)) : Option Nat :=
  (k.boundIn (k.launchAt params bufs gdims eitvs)
    (k.scalars (.const (axesSize gdims)) (fun j => .const (bufs.sizeAt j)) (fun j => .const (osizes.getD j 0)))).map
    fun p => p.eval fun _ => 0

/-- **The machine integers of one launch, by the analysis of that launch**: `some .i32` when `Kernel.boundAt` is
below `2 ^ 31`, `some .i64` when it is below `2 ^ 63`, else `none`. It accepts launches that `Kernel.width` does
not (see `Kernel.boundAt`), at the price of one analysis of the kernel per launch. -/
def Kernel.widthAt (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims osizes : List Nat) (eitvs : List (Option Range.Itv)) : Option IntW :=
  (k.boundAt params bufs gdims osizes eitvs).bind IntW.ofMag

end Atoms

/-! ### The launch on tensors

The inputs of a launch (`Ins`, `Run/Buffers.lean`) carry all the numbers of the launch but the grid and the sizes
of the outputs: a buffer of integers comes with a proved range of its elements (`AnyBuf.ints`). -/

section Ins

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- For every buffer of `int`: the magnitude that bounds its elements, from its proved range (`0` for a buffer of
another type). -/
def Ins.emags (Γ : List Ty) (ins : Ins R Γ) : List Nat :=
  (Ins.eranges Γ ins).map fun o => (o.map Range.Itv.mag).getD 0

/-- **The machine integers of a launch on tensors**: `Kernel.width` with the numbers read from the inputs `ins`,
for a grid of `gdims` groups and outputs of `osizes` elements. -/
def Kernel.launchWidth (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims osizes : List Nat) : Option IntW :=
  k.width params (Ins.views k.sig.bufs ins) gdims osizes (Ins.emags k.sig.bufs ins)

/-- **The machine integers of a launch on tensors, by the analysis of that launch**: `Kernel.widthAt` with the
numbers read from the inputs `ins` (a buffer of integers carries the proved range of its elements). -/
def Kernel.launchWidthAt (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims osizes : List Nat) : Option IntW :=
  k.widthAt params (Ins.views k.sig.bufs ins) gdims osizes (Ins.eranges k.sig.bufs ins)

end Ins

end NumLean.KernelLang
