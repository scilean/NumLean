/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Machine.Bound
public import NumLean.Kernel.Machine.GuardedLoads

/-!
# Loads and stores in bounds: conditions on the numbers of a launch, found once

A load outside its buffer is zero and a store outside its output is dropped, so generated code tests every load
and every store. This file answers the question "is every load and every store of this launch inside its
buffer?" **once per kernel**, with the numbers of a launch as symbols (`Bound.Atom`). A launch evaluates a few
polynomials and then runs the code without the tests.

The entry points, after the steps of the analysis:

* `Kernel.boundsWhen : Kernel → (lz : Bool := false) → Option (List (List InBounds.Cond))`: the conditions on the
  numbers of a launch, as alternatives: all the conditions of one list hold (`none`: some load or store has no bounds, and
  the launch keeps its tests). With
  `lz := true` the loads are the ones performed by code that evaluates `select`, `&&` and `||` lazily, as the C
  of the code generator does;
* `Kernel.inBounds`: the test of a launch, the conditions at its numbers `Kernel.atoms` (`Kernel.condsHold`,
  `InBounds.Cond.holds`);
* `Kernel.launchInBounds`: the test with the numbers read from the inputs of a launch on tensors (`Ins`);
* the specification: `Prog.GLoadsInBounds` with its two cases `Prog.LoadsInBounds` and
  `Prog.GuardedLoadsInBounds`, and `Prog.StoresInBounds` (every load and every store of every work item in
  every step of a group), from the loads that a statement performs (`Stmt.GLoads`, `Machine/GuardedLoads.lean`).

What they guarantee (`Machine/InBoundsLemmas.lean`; the proofs are in `Machine/Internal/`): in every launch in
which the conditions hold and whose calls satisfy their preconditions, every load of every work item is inside
its buffer and every store is inside its output or its shared array
(`Kernel.Lemmas.loadsInBounds_of_boundsWhen`, `guardedLoadsInBounds_of_boundsWhen`,
`storesInBounds_of_boundsWhen`; from the test `…_of_inBounds`, and on tensors `…_of_launchInBounds`).

What the analysis refuses (`Kernel.boundsWhen = none`): a load or a store whose index has no bounds. An index
has none when it depends on something the analysis does not follow; the list is under "Limits".

## How the analysis works

* The abstract value of an integer (`InBounds.SV`) is a set of lower bounds and a set of upper bounds, each a
  polynomial with integer coefficients (`InBounds.SPoly`, a difference of two `Bound.Poly`, `Machine/Poly.lean`)
  in the numbers of a launch: the value is at least every lower bound and at most every upper bound. Several
  bounds are kept because a minimum has two upper bounds and neither is the smaller for every launch.
* `+`, `-` and the product with a literal are exact on the bounds. A product of two values needs both to be
  non-negative; what is needed and is not evident from the bounds becomes a condition of the launch
  (`St.need`): "one of these polynomials is non-negative". A quotient or a remainder of non-negative integers is
  between `0` and the dividend; by a positive literal, a literal bound is divided, and a remainder is below the
  literal. A remainder by a literal `c` of an integer that no condition makes non-negative (`gid - 3`) is between
  `1 - c` and `c - 1`: `((gid - 3) % 8 + 8) % 8` is below `8`. A load at a quotient by `c` of an integer that is
  at most `h` is inside a buffer when `h` is below `c` times its size (`quotAlts`; for a table `t`, `x[t[i] / M]`).
* A quotient by `c`, a literal or a polynomial (a parameter, a product of parameters), also keeps that `c`
  times it is at most the dividend (the field `qhi` of `SV`), through sums, products and the variable of a loop
  that it bounds: the vector load at `i * (K / c) + k / c` is inside a buffer of `I * K` scalars, and for
  `j < a / P` the product `j * P` is at most `a - P`. The quotient itself, of an integer below `a` by `c` when
  `a` and `c` are products of numbers of the launch, is below the quotient of these numbers rounded up, which is
  a number of the launch (`Bound.Atom.cdiv`, `SPoly.quotBound`): the index `e / cols` of the entry
  `e < rows * cols` is below `rows`. A remainder by a polynomial `c` in the numbers of the launch is below `c`,
  with the condition `c ≥ 1`.
* A bound may mention the value of a local and the index of the running group, as symbolic atoms
  (`Bound.Atom.loc`, `Bound.Atom.gix`): a local that is evidently non-negative has, besides its bounds, itself as
  a lower and an upper bound (`symVar`), and so has `Expr.gaxis r k`. The lane `p` reads `x[p + j * P]` for
  `j < (n - p + P - 1) / P`: the bound `n - p - 1` of `j * P` and the bound `p` of `p` add to `n - 1`. Such a
  bound holds for the work item that is running with the values its locals have, so the bounds that mention a
  local are dropped when it is assigned and when it goes out of scope (`SV.restrict`), the bounds of the variable
  of a loop mention only locals that the body does not assign, and no symbolic bound is kept from one step of a
  group to the next. A condition of the launch has no symbolic atom (`SPoly.launch`).
* The position of the group (`Expr.gid`) is in `[0, groups)`, its index along the axis `k` of the grid
  (`Expr.gaxis r k`) in `[0, gdim k)` and along the first axis in `[0, gaxis0 r)`; `Expr.odim k` is `gdim k`; the
  local index `lid` is in `[0, groupSize)` and the local indices along the axes of a work-group below the extents
  (literals); the counter of a loop of the group and a loop variable are within the bounds of the loop.
* An `int` parameter is taken as non-negative, which is a condition of the launch (`Cond.param`); its value is
  then its magnitude, the atom `param j`. An element loaded from a buffer of integers is taken as non-negative
  (`Cond.elems`) and is then at most the proved magnitude of the elements of that buffer (the atom `erange b`).
* A load at the index `i` of the buffer `b` adds the conditions `0 ≤ i` and `i < size b`; a store at the index
  `i` of the output `j` the conditions `0 ≤ i` and `i < osize j`. The sizes of the shared arrays are literals of
  the kernel, so a load or a store of a shared array is decided when the kernel is built, or becomes a condition
  on the other numbers.
* Conditions of the kernel are used (`InBounds.Facts`): under `if c` a comparison of `c` between two integer
  expressions bounds each of them by the bounds of the other, for the branch in which it holds; the fact is
  attached to the expression itself (`InBounds.IKey`, a syntactic key), so `if i * K + j < n then … x[i * K + j]`
  is in bounds, and so is a variable compared with a bound (the staged loop of a group, `Stmt.groupFor`), and the
  position of the group itself (`gid`, `Expr.gaxis`): under `1 <= gid` the index `gid - 1` is at least `0`. Facts
  follow the statements of the branch; past one that assigns locals, those stay that mention none of them
  (`InBounds.keepFacts`). They are dropped in the body of a loop.
* Of `min(a, b)` and `max(a, b)`, when a lower bound of one is evidently at least an upper bound of the other
  (`InBounds.SV.geq`), the value is that one, with its bounds and those of the other that hold of it: a subtraction on
  `ℕ`, which `compile_ofFn` writes `max(a - b, 0)`, keeps the bounds of `a - b` where a guard makes it non-negative
  (Lanyon's periodic neighbours
  `if 1 ≤ i then i - 1 else i + n - 1`, `Tests/Kernel/Machine/Neighbours.lean`).
* With `lz := true` the selected side of `select(c, a, b)` and the second operand of `&&` and `||` use the
  condition, and a load there is asked to be in bounds only when it is performed (`Expr.GLoads true`). With
  `lz := false` both sides of a selection count, as in `Expr.Loads`.

The steps: `InBounds.SV`, `InBounds.Cond`, `InBounds.St` are the abstract values, the conditions and the state
of the analysis; `InBounds.exprSV`, `InBounds.stmtSV`, `InBounds.progSV` the walk over expressions, statements
and programs; `InBounds.prune` keeps the conditions without the ones another implies, `InBounds.maxima` the
alternatives of a condition and `InBounds.weakest` the lists of conditions without the ones another makes superfluous.

## Limits

What the analysis does not follow gives no bounds:

* an `int` variable assigned in a loop or in a branch of an `if` (it has no bounds in the loop and after it); a
  private `int` variable assigned in a loop of the group;
* a small array of integers, the result of an integer primitive, an element of a shared array of integers;
* a negative `int` parameter or a buffer of integers with a negative element: the conditions fail; a remainder
  by a parameter that is zero (an axis without indices): the condition `c ≥ 1` fails;
* an upper bound of `select(c, a, b)` or `max(a, b)` that is not evidently at least the other side's: of both only the
  positive part of a bound of each (`upperOfBoth`), and for a selection or a `max` with a literal on the other side the
  bound itself, under a condition of the launch (`upperIf`: `select(j + 1 < ny, j + 1, 0) ≤ ny - 1` when `ny ≥ 1`,
  `max(gid - 1, 0) ≤ groups - 2` when `groups ≥ 2`), or without a literal the bound of one side under the condition
  that it is at least a bound of the other (`upperIfWrap`); likewise a lower bound of `min(a, b)` and of a selection
  (`lowerIf`: `min(max(j, 0), n - 1) ≥ 0` when `n ≥ 1`), unless a lower bound of both is evidently non-negative. When
  such a bound is taken, `Kernel.boundsWhen` also runs the analysis without these bounds, once without those of
  `max` (`St.condMax`), and once with the sides of a selection exchanged, and asks the conditions of one of the runs,
  so that a launch that fails the condition of one run keeps the verdict of another:
  `x[select(gid < p, gid, p - 4)]` is in bounds when `max(groups - 1, p - 4)` is below the size of `x`;
* relations between two integers other than the ones above: a local enters a bound only as itself (not a local
  that may be negative, not a real relation between two locals that are both assigned in a loop), and at most
  three symbolic and three other bounds of a value are kept (`cap`; `upperSums` says which for a sum);
* a bound that is too large a polynomial (`SPoly.small`): an arithmetic operation uses and keeps only the bounds
  of bounded size (`InBounds.ibin`, `SV.trim`), so that a sequence of squarings does not make the analysis
  compute with polynomials of exponential size;
* the quotient of an integer by a polynomial `c` is bounded by a number of the launch only when the dividend is
  below a product of numbers of the launch and `c` is such a product (`SPoly.quotBound`); in a launch in which
  that product is not a multiple of `c` the bound is the quotient rounded up;
* a condition is used only as bounds of the two sides of a comparison (and of the side without an added
  literal); equalities such as `K % v == 0` say nothing about `K / v`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace InBounds

open NumLean.KernelLang.Bound (Atom Mono Poly)

/-! ## The steps of the abstract interpretation

From here to the end of the namespace `InBounds`: the abstract values, the operations on them, the facts that a
condition of the kernel gives, and the walk over expressions, statements and programs. The entry points
(`Kernel.boundsWhen`, …) come after the specification, at the end of the file. -/

/-! ### Abstract values, conditions and the state -/

/-- The different polynomials of a list, in order. -/
def uniq (l : List SPoly) : List SPoly :=
  l.foldl (fun acc p => if acc.any (·.beq p) then acc else acc ++ [p]) []

/-- At most three of the elements of a list that do not satisfy `f`, then at most three of those that do. -/
def capBy {α : Type} (f : α → Bool) (l : List α) : List α :=
  (l.filter fun x => !f x).take 3 ++ (l.filter f).take 3

/-- At most three different symbolic polynomials of a list, then at most three different polynomials in the
numbers of the launch. -/
def cap (l : List SPoly) : List SPoly := capBy SPoly.launch (uniq l)

/-- What is known of an integer: it is at least every polynomial of `lo` and at most every polynomial of `hi`;
and for every `(c, h)` of `qhi`, the polynomial `c` is non-negative and `c` times the integer is at most `h` (the
integer is a quotient by `c`, or a sum or a product with one: `c * (a / c) ≤ a`, which the bounds of `a / c` alone
do not say). A polynomial may have symbolic atoms: the bound then holds for the work item that is running, with
the values its locals have. -/
structure SV where
  lo : List SPoly
  hi : List SPoly
  qhi : List (SPoly × SPoly) := []
  deriving DecidableEq, Repr

/-- At most three symbolic quotient bounds of a list, then at most three in the numbers of the launch. -/
def capQ (l : List (SPoly × SPoly)) : List (SPoly × SPoly) := capBy (fun p => p.1.launch && p.2.launch) l

/-- The polynomial the value is, when its bounds are one polynomial. -/
def SV.point? (v : SV) : Option SPoly :=
  match v.lo, v.hi with
  | [l], [h] => if l = h then some l else none
  | _, _ => none

/-- The bounds of a value that have only atoms that satisfy `f`. -/
def SV.restrict (f : Atom → Bool) (v : SV) : SV :=
  { lo := v.lo.filter (·.allAtoms f), hi := v.hi.filter (·.allAtoms f),
    qhi := v.qhi.filter fun p => p.1.allAtoms f && p.2.allAtoms f }

/-- The value that is the polynomial `p`. -/
def SV.point (p : SPoly) : SV := { lo := [p], hi := [p] }

/-- The literal the value is, when its bounds are one literal. -/
def SV.lit? (v : SV) : Option Int :=
  match v.lo, v.hi with
  | [l], [h] => match l.lit?, h.lit? with
    | some a, some b => if a = b then some a else none
    | _, _ => none
  | _, _ => none

/-- The bounds of a value plus the literal `c`. -/
def SV.shift (c : Int) (v : SV) : SV :=
  { lo := v.lo.map (·.add (SPoly.const c)), hi := v.hi.map (·.add (SPoly.const c)) }

/-- A condition of a launch. -/
inductive Cond where
  /-- One of these polynomials in the numbers of the launch is non-negative. -/
  | any (alts : List SPoly)
  /-- The `int` parameter `j` is non-negative. -/
  | param (j : Nat)
  /-- Every element of the input buffer of integers `b` is non-negative. -/
  | elems (b : Nat)
  deriving Repr, DecidableEq

/-- The condition holds for the numbers `ν` of a launch whose `int` parameter `j` is non-negative when `pos j`
and whose buffer of integers `b` has no negative element when `epos b`. Only a polynomial in the numbers of the
launch counts (`SPoly.launch`; the analysis asks no other). -/
def Cond.holds (ν : Atom → Nat) (pos epos : Nat → Bool) : Cond → Bool
  | .any alts => alts.any fun p => p.launch && decide (0 ≤ p.eval ν)
  | .param j => pos j
  | .elems b => epos b

/-- `c` holds evidently whenever `d` does: for every polynomial of `d` there is one of `c`, in the numbers of the
launch, that is at least it. -/
def Cond.impliedBy (c d : Cond) : Bool :=
  match c, d with
  | .any cs, .any ds => !ds.isEmpty && ds.all fun q => cs.any fun p => p.launch && q.le p
  | .param i, .param j => i == j
  | .elems i, .elems j => i == j
  | _, _ => false

/-- The analysis so far: whether every load and store had bounds, and the conditions of the launch. -/
structure St where
  ok : Bool := true
  conds : List Cond := []
  /-- Whether the bounds under a condition of the launch are taken (`upperIfOn`, `lowerIfOn`). -/
  cond : Bool := true
  /-- Whether `max` takes an upper bound under a condition as a selection does (`upperOfMax`, with `cond`): the condition of
  such a bound of `max(gid - 2, 0)` may fail where the clamp `min(max(gid - 2, 0), n - 1)` needs none, so
  `Kernel.boundsWhen` also runs without them. -/
  condMax : Bool := true
  /-- Whether `upperIfOn` takes the bound of `upperIf` with the sides of the selection exchanged, and the bounds of each in
  the other order: a second run of the analysis, in which the bound of a wrapping neighbour is the one of the first side
  (`Kernel.boundsWhen`). -/
  flip : Bool := false
  /-- Whether such a bound was taken and its condition asked (`Kernel.boundsWhen` then also runs the analysis without those of
  `max`, with the sides of a selection exchanged, and without any of these bounds, so that a launch that fails one
  condition keeps the verdict of another run). -/
  used : Bool := false

/-- The polynomials of a list without the ones that another polynomial of the list is evidently at least. -/
def maxima (l : List SPoly) : List SPoly :=
  l.foldl (fun kept q => if kept.any (q.le ·) then kept else kept.filter (fun p => !p.le q) ++ [q]) []

/-- One of the polynomials `alts` must be non-negative: nothing to ask when one evidently is; otherwise a
condition of the launch, on the ones in the numbers of the launch (without those that another one is evidently at
least: it is non-negative when they are); with no such polynomial, nothing is known. A condition that is asked already is not
stored again: a subterm that occurs often in an index asks the same ones each time, and `St.ask` walks over the list. -/
def St.need (s : St) (alts : List SPoly) : St :=
  if alts.any (·.nonneg) then s
  else
    let l := maxima (alts.filter (·.launch))
    if l.isEmpty then { s with ok := false }
    else if s.conds.contains (.any l) then s
    else { s with conds := .any l :: s.conds }

/-- The state with the mark that a bound under a condition of the launch was taken (`St.used`). -/
def St.mark (s : St) : St := { s with used := true }

/-- Something had no bounds. -/
def St.fail (s : St) : St := { s with ok := false }

/-- The state with the condition `c` asked, unless a condition asked before evidently implies it. -/
def St.ask (s : St) (c : Cond) : St :=
  if s.conds.any (fun d => c.impliedBy d) then s else { s with conds := c :: s.conds }

/-! ### The operations on abstract values -/

/-- A literal lower bound `x` of `u` and a lower bound `y` of `v` in the numbers of the launch, neither evidently at most
the other (`lowerIf`). -/
def lowerIfPick (u v : List SPoly) : Option (SPoly × SPoly) :=
  u.findSome? fun x =>
    if x.lit?.isSome then (v.find? fun y => y.launch && !(x.le y) && !(y.le x)).map fun y => (x, y) else none

/-- **A lower bound of both under a condition of the launch**, the mirror of `upperIf`: a literal lower bound `x` of one
list and a lower bound `y` of the other in the numbers of the launch (`lowerIfPick`), with the condition that some lower
bound of the other is at least `x`, under which `x` is at most both. The clamp `min(max(j, 0), n - 1)` is so at least
`0`, when `n ≥ 1`. At most one. -/
def lowerIf (a b : List SPoly) (s : St) : List SPoly × St :=
  match lowerIfPick a b with
  | some (x, _) => ([x], s.need (b.map (·.sub x)))
  | none =>
    match lowerIfPick b a with
    | some (y, _) => ([y], s.need (a.map (·.sub y)))
    | none => ([], s)

/-- `lowerIf` when the state takes bounds under a condition (`St.cond`), with the mark when it took one (`St.used`);
nothing otherwise. -/
def lowerIfOn (a b : List SPoly) (s : St) : List SPoly × St :=
  if s.cond then
    let u := lowerIf a b s
    (u.1, if u.1.isEmpty then u.2 else u.2.mark)
  else ([], s)

/-- The lower bounds of `a` and `b` that are evidently lower bounds of both, with the one of `lowerIf` and its
condition when none of them is evidently non-negative (a load asks no more of a lower bound); without one evidently of
both, `0`, with the conditions that both are non-negative. -/
def lowerOfBoth (a b : List SPoly) (s : St) : List SPoly × St :=
  let c := (a.filter fun x => b.any fun y => x.le y) ++ (b.filter fun y => a.any fun x => y.le x)
  if c.isEmpty then ([SPoly.const 0], (s.need a).need b)
  else
    let u := if c.any (·.nonneg) then ([], s) else lowerIfOn a b s
    (cap (c ++ u.1), u.2)

/-- The bounds of a list that `upperOfBoth` combines when no bound is evidently one of both: those without subtracted
terms, then those in the numbers of the launch; the first when there is none. -/
def upperPicks (l : List SPoly) : List SPoly :=
  let c := l.filter (·.nonneg) ++ l.filter fun x => x.launch && !x.nonneg
  if c.isEmpty then l.take 1 else c

/-- The upper bounds of `a` and `b` that are evidently upper bounds of both; without one, the coefficient-wise
maxima of the positive parts of a bound of each (`upperPicks`): a bound is at most its positive part, as the atoms are
natural numbers, so `max(gid - 2, 0)` is at most `groups`; `none` when one of the lists is empty. All pairs count: in
`select(gid + 1 < n, gid, 1)` the first side is at most `n - 2` and at most `groups - 1`, and either may be the smaller. -/
def upperOfBoth (a b : List SPoly) : Option (List SPoly) :=
  let c := (a.filter fun x => b.any fun y => y.le x) ++ (b.filter fun y => a.any fun x => x.le y)
  if !c.isEmpty then some (cap c)
  else
    let m := (upperPicks a).flatMap fun x => (upperPicks b).map fun y => (⟨x.pos.cmax y.pos, ⟨[]⟩⟩ : SPoly)
    if m.isEmpty then none else some (cap m)

/-- An upper bound `x` of `u` in the numbers of the launch and a literal upper bound `y` of `v`, neither evidently at least
the other (`upperIf`). -/
def upperIfPick (u v : List SPoly) : Option (SPoly × SPoly) :=
  v.findSome? fun y =>
    if y.lit?.isSome then (u.find? fun x => x.launch && !(y.le x) && !(x.le y)).map fun x => (x, y) else none

/-- For a selection whose sides have no bound without subtracted terms on both (where `upperOfBoth` has only the positive
parts, or bounds of both that a fact made smaller on one side): the first bound `x` of the first side in the numbers of
the launch, with the first `y` of the second side such that neither is evidently at least the other (`upperIf`). The
second side of a neighbour index that wraps is the far end of the axis, `select(0 < j, j - 1, ny - 1)`, which is at least
the first when `ny` is the extent of the axis; in `select(gid < p, gid, p - 4)` the first side is at most `p - 1` (the
fact of the guard), which is of both, and at most `groups - 1`, which with `p - 4` gives the maximum of the two. -/
def upperIfWrap (a b : List SPoly) : Option (SPoly × SPoly) :=
  a.findSome? fun x =>
    if x.launch then (b.find? fun y => y.launch && !(x.le y) && !(y.le x)).map fun y => (y, x) else none

/-- **An upper bound of both under a condition of the launch**: an upper bound `x` of one list in the numbers of the launch
and a literal upper bound `y` of the other (`upperIfPick`), with the condition that `x` is at least some upper bound of
the other, `x - y ≥ 0` for `y` or another one, under which `x` is at least both. The clamp of a neighbour index
`select(j + 1 < ny, j + 1, 0)` is so at most `ny - 1`, when `ny ≥ 1`; no bound of
both without a condition is as small (at `ny = 0` the clamp is `0`, above `ny - 1`, and a load at `i * ny + jn` may
then be outside its buffer). Without a literal, the bound of the second side of a wrapping neighbour (`upperIfWrap`):
`select(0 < j, j - 1, ny - 1) ≤ ny - 1` when `ny - 1 ≥ gdim1 - 2`. At most one such bound. -/
def upperIf (a b : List SPoly) (s : St) : List SPoly × St :=
  match upperIfPick a b with
  | some (x, _) => ([x], s.need (b.map x.sub))
  | none =>
    match upperIfPick b a with
    | some (y, _) => ([y], s.need (a.map y.sub))
    | none =>
      match upperIfWrap a b with
      | some (y, _) => ([y], s.need (a.map y.sub))
      | none => ([], s)

/-- `upperIf` when the state takes bounds under a condition (`St.cond`), of the sides exchanged when `St.flip` (and the
bounds of each reversed, so that the run takes another one of several), with the mark when it took one (`St.used`);
nothing otherwise. -/
def upperIfOn (a b : List SPoly) (s : St) : List SPoly × St :=
  if s.cond then
    let u := if s.flip then upperIf b.reverse a.reverse s else upperIf a b s
    (u.1, if u.1.isEmpty then u.2 else u.2.mark)
  else ([], s)

/-- The upper bounds of both lists (`upperOfBoth`) with the one of `upperIf` and its condition, that one first: it is
smaller than the positive parts of `upperOfBoth`, and a selection around it takes the first bound of a side
(`upperIfWrap`). -/
def upperOfBothIn (a b : List SPoly) (s : St) : Option (List SPoly) × St :=
  match upperOfBoth a b with
  | some h => let u := upperIfOn a b s; (some (cap (u.1 ++ h)), u.2)
  | none => (none, s)

/-- The upper bounds of `max(a, b)`: those of a selection between the two (`upperOfBothIn`), without the one under a
condition when the state takes none for `max` (`St.condMax`). -/
def upperOfMax (a b : List SPoly) (s : St) : Option (List SPoly) × St :=
  if s.condMax then upperOfBothIn a b s else (upperOfBoth a b, s)

/-- `a` is evidently at least `b`: a lower bound of `a` is evidently at least an upper bound of `b`. Then `max(a, b)` is
`a` and `min(a, b)` is `b`: the subtraction on `ℕ`, which `compile_ofFn` writes `max(a - b, 0)`, is `a - b` with its
bounds where a condition makes `a - b` non-negative (`if 1 ≤ i then … i - 1`). -/
def SV.geq (a b : SV) : Bool := a.lo.any fun x => b.hi.any fun y => y.le x

/-- The bounds of `max(a, b)` when the value is `a` (`SV.geq`): those of `a`, the lower bounds of `b`, which are also of
the maximum (`max(q, p - 1)` in a loop over `[0, p)` is `p - 1`, and at least `0` as `q` is), and the upper bounds of `b`
that are evidently at least one of `a`. -/
def SV.maxOf (a b : SV) : SV :=
  { a with lo := cap (a.lo ++ b.lo), hi := cap (a.hi ++ b.hi.filter fun y => a.hi.any fun x => x.le y) }

/-- The bounds of `min(a, b)` when the value is `a` (`SV.geq`), the mirror of `SV.maxOf`. -/
def SV.minOf (a b : SV) : SV :=
  { a with lo := cap (a.lo ++ b.lo.filter fun y => a.lo.any fun x => y.le x), hi := cap (a.hi ++ b.hi) }

/-- The value times the literal `c`. A quotient bound by `c` itself is an upper bound of the product. -/
def SV.scale (c : Int) (v : SV) : SV :=
  let k := SPoly.const c
  if 0 ≤ c then
    { lo := v.lo.map (k.mul ·), hi := (v.qhi.filter (·.1 == k)).map (·.2) ++ v.hi.map (k.mul ·),
      qhi := v.qhi.map fun p => (p.1, k.mul p.2) }
  else { lo := v.hi.map (k.mul ·), hi := v.lo.map (k.mul ·) }

/-- All sums (products, …) of a polynomial of `a` and one of `b`. -/
def pairs (f : SPoly → SPoly → SPoly) (a b : List SPoly) : List SPoly :=
  cap (a.flatMap fun x => b.map fun y => f x y)

/-- The sums of an upper bound of `a` and one of `b`, as `cap` keeps them. With `clamps`, when more than three are in the numbers of
the launch, the sum of the last such bound of `a` and the last one of `b` takes the third place: `InBounds.uppersOfMin` puts the bound
of a clamp last, and a load at `min(i, n - 1) * m + min(j, m - 1)` is in bounds by the bounds of both clamps, which are the last of all
sums. The run without bounds under a condition of the launch (`St.cond`) asks for it: there a clamp is all that bounds the index.

So the last kept bound in the numbers of the launch is always the sum of the last ones of `a` and `b`, and an index over three axes,
a sum of sums, keeps the bound of its three clamps. The shapes this accepts are in `Tests/Kernel/Host/HaloFill/Kernel.lean`: the plain
clamp `u[min(i - 2, n - 1), min(j - 2, m - 1)]`, whose indices have two such bounds each, and halo fills, on two and on three axes. -/
def upperSums (clamps : Bool) (a b : List SPoly) : List SPoly :=
  let sums := a.flatMap fun x => b.map fun y => x.add y
  let la := a.filter (·.launch)
  let lb := b.filter (·.launch)
  if clamps && la.length * lb.length > 3 then
    cap ((sums.filter (·.launch)).take 2 ++ List.zipWith SPoly.add la.getLast?.toList lb.getLast?.toList ++ sums)
  else cap sums

/-- The quotient bounds of a sum: of two quotients by the same `c`, and of a quotient by `c` and a value with an
upper bound. -/
def addQ (a b : SV) : List (SPoly × SPoly) :=
  capQ ((a.qhi.flatMap fun p => (b.qhi.filter (·.1 == p.1)).map fun q => (p.1, p.2.add q.2)) ++
    (a.qhi.flatMap fun p => b.hi.map fun h => (p.1, p.2.add (p.1.mul h))) ++
    (b.qhi.flatMap fun p => a.hi.map fun h => (p.1, (p.1.mul h).add p.2)))

/-- The quotient bounds of a product of non-negative values: an upper bound of one times a quotient bound of the
other. -/
def mulQ (a b : SV) : List (SPoly × SPoly) :=
  capQ ((b.qhi.flatMap fun p => a.hi.map fun h => (p.1, h.mul p.2)) ++
    (a.qhi.flatMap fun p => b.hi.map fun h => (p.1, p.2.mul h)))

/-- The quotient bounds of `a` by the polynomial that `b` is: upper bounds of the product of the two values. -/
def mulFront (a b : SV) : List SPoly :=
  match b.point? with
  | some d => (a.qhi.filter (·.1 == d)).map (·.2)
  | none => []

/-- The upper bounds of `min(a, b)`, from those of `a` and `b`: at most as many as `cap` keeps, one of `b` in the numbers of the
launch among them however many `a` has, as `b` is the bound of a clamp `min(a, n - 1)`. -/
def uppersOfMin (a b : List SPoly) : List SPoly := cap (a.take 2 ++ (b.filter (·.launch)).take 1 ++ a.drop 2 ++ b)

/-- Whether the launch can satisfy the condition that one of `alts` is non-negative, unless its numbers are zero: a polynomial
in the numbers of the launch with a positive part. `-3`, the lower bound of `gid - 3`, has none. -/
def mayHold (alts : List SPoly) : Bool := alts.any fun p => p.launch && !p.pos.terms.isEmpty

/-- The bounds of a binary integer operation from the bounds of its operands, with the conditions it needs
(`InBounds.ibin` is this on the bounds of bounded size). -/
def ibinCore (op : IBin) (a b : SV) (s : St) : Option SV × St :=
  match op with
  | .add => (some { lo := pairs SPoly.add a.lo b.lo, hi := upperSums (!s.cond) a.hi b.hi, qhi := addQ a b }, s)
  | .sub => (some { lo := pairs SPoly.sub a.lo b.hi, hi := pairs SPoly.sub a.hi b.lo }, s)
  | .mul =>
    match a.lit?, b.lit? with
    | some c, _ => (some (b.scale c), s)
    | _, some c => (some (a.scale c), s)
    | none, none =>
      -- both non-negative: the product is between the products of the bounds
      let s := (s.need a.lo).need b.lo
      let los := pairs SPoly.mul (a.lo.filter (·.nonneg)) (b.lo.filter (·.nonneg))
      -- a quotient by the other operand, times it, is at most the dividend
      (some { lo := if los.isEmpty then [SPoly.const 0] else los,
              hi := cap (mulFront a b ++ mulFront b a ++ a.hi.flatMap fun x => b.hi.map fun y => x.mul y),
              qhi := mulQ a b }, s)
  -- a quotient or a remainder of non-negative integers (rounding toward zero; by zero: `0` and the dividend) is
  -- between `0` and the dividend; by a positive literal `c` a literal bound is divided, `c` times the quotient is
  -- at most the dividend, and a remainder is below `c`, and above `-c` for a dividend of any sign
  | .div =>
    match b.lit? with
    | some c =>
      if 0 ≤ c then
        (some { lo := [SPoly.const 0], hi := a.hi.map (SPoly.divLit c), qhi := a.hi.map fun h => (SPoly.const c, h) },
          s.need a.lo)
      else (none, s)
    | none =>
      -- by a polynomial `d` (a parameter, a product of parameters): `d` times the quotient is at most the
      -- dividend, and the quotient is below the quotient of the numbers of the launch (`SPoly.quotBound`)
      match b.point? with
      | some d =>
        (some { lo := [SPoly.const 0], hi := cap (a.hi.filterMap (SPoly.quotBound · d) ++ a.hi),
                qhi := capQ (a.hi.map fun h => (d, h)) }, (s.need a.lo).need b.lo)
      | none => (some { lo := [SPoly.const 0], hi := a.hi }, (s.need a.lo).need b.lo)
  | .mod =>
    match b.lit? with
    | some c =>
      if 0 < c then
        if a.lo.any (·.nonneg) || mayHold a.lo then
          (some { lo := [SPoly.const 0], hi := cap (SPoly.const (c - 1) :: a.hi) }, s.need a.lo)
        -- a dividend that may be negative and that no condition makes non-negative: the remainder has its sign
        else (some { lo := [SPoly.const (1 - c)], hi := [SPoly.const (c - 1)] }, s)
      else if c = 0 then (some a, s) else (none, s)
    | none =>
      -- by a polynomial `d` in the numbers of the launch: below `d`, with the condition that `d` is positive
      match b.point? with
      | some d =>
        if d.launch then
          (some { lo := [SPoly.const 0], hi := cap (d.sub (SPoly.const 1) :: a.hi) },
            ((s.need a.lo).need b.lo).need [d.sub (SPoly.const 1)])
        else (some { lo := [SPoly.const 0], hi := a.hi }, (s.need a.lo).need b.lo)
      | none => (some { lo := [SPoly.const 0], hi := a.hi }, (s.need a.lo).need b.lo)
  -- of two values one of which is evidently the larger, that one, with what the other says of it; else bounds of both
  | .min =>
    if b.geq a then (some (a.minOf b), s) else if a.geq b then (some (b.minOf a), s) else
    let r := lowerOfBoth a.lo b.lo s
    (some { lo := r.1, hi := uppersOfMin a.hi b.hi }, r.2)
  | .max =>
    if a.geq b then (some (a.maxOf b), s) else if b.geq a then (some (b.maxOf a), s) else
    match upperOfMax a.hi b.hi s with
    | (some h, s') => (some { lo := cap (maxima (a.lo ++ b.lo)), hi := h }, s')
    | (none, _) => (none, s)

/-- The bounds of a value that are polynomials of bounded size (`SPoly.small`). -/
def SV.trim (v : SV) : SV :=
  { lo := v.lo.filter (·.small), hi := v.hi.filter (·.small), qhi := v.qhi.filter fun p => p.1.small && p.2.small }

/-- **The bounds of a binary integer operation, kept of bounded size**: `ibinCore` on the bounds of the operands
that are of bounded size, and of its bounds those of bounded size (`SV.trim`). A product doubles the degree of a
bound and squares its number of terms, so a sequence of squarings would otherwise make bounds of exponential
size; with fewer bounds less is known, which is always sound. -/
def ibin (op : IBin) (a b : SV) (s : St) : Option SV × St :=
  let r := ibinCore op a.trim b.trim s
  (r.1.map SV.trim, r.2)

/-- The bounds of the `int` variables in scope, innermost first. -/
abbrev AEnv := List (Option SV)

/-! ### Facts: what a condition of the kernel says about an integer expression -/

/-- **The syntactic key of an integer expression** made of locals, parameters, literals, the numbers of the
launch and arithmetic: two expressions with the same key have the same value. A local and a parameter are named
by their positions. -/
inductive IKey where
  | var (i : Nat)
  | param (i : Nat)
  | gid
  | lit (n : Int)
  | neg (a : IKey)
  | bin (op : IBin) (a b : IKey)
  | gaxis (r k : Nat)
  | odim (k : Nat)
  | len (b : Nat)
  | dim (b k : Nat)
  deriving DecidableEq, Repr

/-- The key under one more local in front: every local moves by one. -/
def IKey.shift : IKey → IKey
  | .var i => .var (i + 1)
  | .neg a => .neg a.shift
  | .bin op a b => .bin op a.shift b.shift
  | k => k

/-- The positions of the locals in the key. -/
def IKey.vars : IKey → List Nat
  | .var i => [i]
  | .neg a => a.vars
  | .bin _ a b => a.vars ++ b.vars
  | _ => []

/-- `some (k', c)` when the key is `k' + c` for a literal `c` (written `k' + c`, `c + k'` or `k' - c`). -/
def IKey.peel : IKey → Option (IKey × Int)
  | .bin .add a (.lit c) => some (a, c)
  | .bin .add (.lit c) a => some (a, c)
  | .bin .sub a (.lit c) => some (a, -c)
  | _ => none

/-- Facts: bounds of the values of the expressions with the given keys, valid where the facts are used. -/
abbrev Facts := List (IKey × SV)

/-- The facts under one more local in front. -/
def shiftFacts (F : Facts) : Facts := F.map fun p => (p.1.shift, p.2)

/-- The bounds `v` of the expression with the key `k`, as facts: of the key itself, and of the key without an
added literal. -/
def factsOf (k : Option IKey) (v : SV) : Facts :=
  match k with
  | none => []
  | some k =>
    (k, v) :: match k.peel with
      | some (k', c) => [(k', v.shift (-c))]
      | none => []

/-- The facts of `a + δ ≤ b`, for expressions with the keys `ka`, `kb` and the bounds `va`, `vb`: `a` is at most
every upper bound of `b` less `δ`, and `b` at least every lower bound of `a` plus `δ`. -/
def leFacts (δ : Int) (ka kb : Option IKey) (va vb : Option SV) : Facts :=
  (match vb with
    | some y => if y.hi.isEmpty then [] else factsOf ka { lo := [], hi := y.hi.map (·.sub (SPoly.const δ)) }
    | none => []) ++
  (match va with
    | some x => if x.lo.isEmpty then [] else factsOf kb { lo := x.lo.map (·.add (SPoly.const δ)), hi := [] }
    | none => [])

/-- The facts of the comparison `a op b` having the truth value `pol`. -/
def cmpFacts (op : Cmp) (pol : Bool) (ka kb : Option IKey) (va vb : Option SV) : Facts :=
  match op, pol with
  | .lt, true => leFacts 1 ka kb va vb
  | .lt, false => leFacts 0 kb ka vb va
  | .le, true => leFacts 0 ka kb va vb
  | .le, false => leFacts 1 kb ka vb va
  | .eq, true => leFacts 0 ka kb va vb ++ leFacts 0 kb ka vb va
  | .ne, false => leFacts 0 ka kb va vb ++ leFacts 0 kb ka vb va
  | _, _ => []

/-- The bounds `r` of the expression with the key `k`, with the bounds that the facts give it in front. -/
def tighten (F : Facts) (k : Option IKey) (r : Option SV) : Option SV :=
  match k with
  | none => r
  | some k =>
    let fs := F.filter fun p => p.1 == k
    if fs.isEmpty then r
    else
      let lo := fs.flatMap (·.2.lo)
      let hi := fs.flatMap (·.2.hi)
      some (match r with
        | some v => { lo := lo ++ v.lo, hi := hi ++ v.hi, qhi := v.qhi }
        | none => { lo := lo, hi := hi })

variable {S : Sig}

/-- The key of an expression, when it is an integer expression made of locals, parameters, literals, the numbers
of the launch and arithmetic. -/
def _root_.NumLean.KernelLang.Expr.key? {Γ : List Ty} : {τ : Ty} → Expr S Γ τ → Option IKey
  | .int, .var v => some (.var v.idx)
  | .int, .param v => some (.param v.idx)
  | _, .gid => some .gid
  | _, .litInt n => some (.lit n)
  | _, .ineg a => a.key?.map .neg
  | _, .ibin op a b =>
    match a.key?, b.key? with
    | some x, some y => some (.bin op x y)
    | _, _ => none
  | _, .gaxis r k => some (.gaxis r k)
  | _, .odim k => some (.odim k)
  | _, .len b => some (.len b.idx)
  | _, .dim b k => some (.dim b.idx k)
  | _, _ => none

/-- The expression is written as a quotient of integers. A sum of a quotient and an offset is none: its bounds are those of the
sum, and the kernels of `Lib/` would get conditions that no launch of them needs. -/
def _root_.NumLean.KernelLang.Expr.isQuot {Γ : List Ty} {τ : Ty} : Expr S Γ τ → Bool
  | .ibin .div _ _ => true
  | _ => false

/-- What the walk knows of the value of an expression: bounds of an integer, or, for a condition, the facts that
hold when it is true and the facts that hold when it is false. -/
inductive AV where
  | none
  | int (v : SV)
  | bool (tt ff : Facts)

/-- The bounds of an integer. -/
def AV.sv? : AV → Option SV
  | .int v => some v
  | _ => Option.none

/-- The facts of a condition that is true. -/
def AV.tt : AV → Facts
  | .bool t _ => t
  | _ => []

/-- The facts of a condition that is false. -/
def AV.ff : AV → Facts
  | .bool _ f => f
  | _ => []

/-- Bounds, if any, as the value of an expression. -/
def AV.ofSV : Option SV → AV
  | some v => .int v
  | Option.none => .none

/-! ### The walk over expressions -/

/-- What a piece of code sees, for the walk: the bounds `pe` of its first `int` parameters, which are not
parameters of the launch (the local index and the counters of the loops of the group; the parameter number
`pe.length + j` is the parameter `j` of the launch); the number `ns` of shared arrays in front of its buffers and
of its outputs, with their sizes `sharedSizes`; and whether a `select`, `&&` and `||` are evaluated lazily (`lz`). -/
structure Cx where
  pe : List (Option SV) := []
  ns : Nat := 0
  sharedSizes : List Nat := []
  lz : Bool := false

/-- The number of elements of the readable buffer at a position: a literal for a shared array, else the atom. -/
def Cx.size (cx : Cx) (b : Nat) : SPoly :=
  if b < cx.ns then .const (cx.sharedSizes.getD b 0 : Nat) else .atom (.size (b - cx.ns))

/-- The extent of an axis of the readable buffer at a position (a shared array has one axis). -/
def Cx.dim (cx : Cx) (b a : Nat) : SPoly :=
  if b < cx.ns then (if a = 0 then .const (cx.sharedSizes.getD b 0 : Nat) else .const 1) else .atom (.dim (b - cx.ns) a)

/-- The number of elements of the writable buffer at a position: a literal for a shared array, else the atom. -/
def Cx.osize (cx : Cx) (j : Nat) : SPoly :=
  if j < cx.ns then .const (cx.sharedSizes.getD j 0 : Nat) else .atom (.osize (j - cx.ns))

/-- The facts that the second part of a guarded expression may use: with lazy evaluation the facts `G` of its
guard too. -/
def Cx.guard (cx : Cx) (G F : Facts) : Facts := if cx.lz then G ++ F else F

/-- The conditions of `checkLoad` from a quotient: for each `(d, h)` with `d` times the index at most `h`, the polynomial
`d * size + d - n * h - d * n - 1`. When it is non-negative, `d` times the scalar after the last one is below `d * (size + 1)`, so the
load is inside; for `n = 1` it is non-negative whenever the greatest quotient is inside. Only for a `d` other than `n` for which `SPoly.quotBound` has no bound of the quotient: a literal, or a dividend
that is not below a product of numbers of the launch (an entry of a table). -/
def quotAlts (size : SPoly) (n : Nat) (qhi : List (SPoly × SPoly)) : List SPoly :=
  (qhi.filter fun p => p.1 != SPoly.const n && p.1.launch && p.2.launch && (SPoly.quotBound p.2 p.1).isNone).map fun p =>
    (((p.1.mul size).add p.1).sub (((SPoly.const n).mul p.2).add (p.1.mul (SPoly.const n)))).sub (SPoly.const 1)

/-- A load of `n` consecutive scalars from the position `n i` of a buffer of `size` elements, the index `i` with
the bounds `r`: the conditions that it is inside the buffer. The last scalar is at `n i + n - 1`, and `n i` is at
most `n` times an upper bound of `i`, or a bound of `n` times `i` (a quotient by `n`). With `quot`,
which the walk gives for an index that is written as a quotient (`Expr.isQuot`), also the conditions of `quotAlts`: `x[gid / 2]` is inside a buffer of at least half as many elements as there are groups. -/
def checkLoad (size : SPoly) (n : Nat) (r : Option SV) (s : St) (quot : Bool := false) : St :=
  match r with
  | none => s.fail
  | some v =>
    (s.need v.lo).need (uniq
      (((v.qhi.filter (·.1 == SPoly.const n)).map fun p => (size.sub p.2).sub (SPoly.const n)) ++
        (v.hi.map fun h => (size.sub ((SPoly.const n).mul h)).sub (SPoly.const n)) ++ (if quot then quotAlts size n v.qhi else [])))

/-- A store at an index with the bounds `r` to a buffer of `size` elements: the conditions that it is inside. -/
def checkStore (size : SPoly) (r : Option SV) (s : St) : St :=
  match r with
  | none => s.fail
  | some v => (s.need v.lo).need (v.hi.map fun h => (size.sub h).sub (SPoly.const 1))

/-- The bounds of an expression with the facts about it, when there are facts. -/
def tightenE {Γ : List Ty} {τ : Ty} (F : Facts) (e : Expr S Γ τ) (r : Option SV) : Option SV :=
  if F.isEmpty then r else tighten F e.key? r

/-- The bounds of a local at the level `l` with its own value in front, as the symbolic atom `Atom.loc l`, when
the local is evidently non-negative (an atom is a natural number). -/
def symVar (l : Nat) : Option SV → Option SV
  | some v =>
    if v.lo.any (·.nonneg) then
      some { lo := SPoly.atom (.loc l) :: v.lo, hi := SPoly.atom (.loc l) :: v.hi, qhi := v.qhi }
    else some v
  | none => none

/-- The bounds of the result of an integer primitive from the range its rule gives without knowing the arguments:
the two literals of the interval. -/
def callSV : Option Range.Itv → Option SV
  | some r => some { lo := [SPoly.const r.lo], hi := [SPoly.const r.hi] }
  | none => none

/-- The value of an expression (`AV`: bounds for an `int`, facts for a condition), and the state after the loads
of the expression. `ρ` are the bounds of the locals and `F` the facts that hold where the expression is
evaluated. -/
def exprSV (cx : Cx) {Γ : List Ty} (ρ : AEnv) : {τ : Ty} → Expr S Γ τ → Facts → St → AV × St
  | .int, .var v, F, s =>
    (.ofSV (tightenE F (Expr.var (S := S) v) (symVar (Γ.length - 1 - v.idx) (ρ.getD v.idx none))), s)
  | _, .var _, _, s => (.none, s)
  | .int, .param v, _, s =>
    if v.idx < cx.pe.length then (.ofSV (cx.pe.getD v.idx none), s)
    else (.int (.point (.atom (.param (v.idx - cx.pe.length)))), s.ask (.param (v.idx - cx.pe.length)))
  | _, .param _, _, s => (.none, s)
  | _, .gid, F, s =>
    (.ofSV (tightenE F (Expr.gid (S := S) (Γ := Γ))
      (some { lo := [SPoly.const 0], hi := [(SPoly.atom .groups).sub (SPoly.const 1)] })), s)
  | _, .len b, _, s => (.int (.point (cx.size b.idx)), s)
  | _, .dim b k, _, s => (.int (.point (cx.dim b.idx k)), s)
  | _, .odim k, _, s => (.int (.point (.atom (.gdim k))), s)
  | _, .gaxis r k, F, s =>
    (.ofSV (tightenE F (Expr.gaxis (S := S) (Γ := Γ) r k)
      (some { lo := [SPoly.atom (.gix r k), SPoly.const 0],
              hi := [SPoly.atom (.gix r k), (SPoly.atom (if k = 0 then .gaxis0 r else .gdim k)).sub (SPoly.const 1)] })),
      s)
  | .int, .load b i, F, s =>
    let r := exprSV cx ρ i F s
    let s' := checkLoad (cx.size b.idx) 1 r.1.sv? r.2 i.isQuot
    -- an element of a buffer of integers of the launch: non-negative (a condition), at most its proved magnitude
    if cx.ns ≤ b.idx then
      (.int { lo := [SPoly.const 0], hi := [SPoly.atom (.erange (b.idx - cx.ns))] },
        s'.ask (.elems (b.idx - cx.ns)))
    else (.none, s')
  | _, .load b i, F, s =>
    let r := exprSV cx ρ i F s
    (.none, checkLoad (cx.size b.idx) 1 r.1.sv? r.2 i.isQuot)
  | _, .loadv b n i, F, s =>
    let r := exprSV cx ρ i F s
    (.none, checkLoad (cx.size b.idx) n r.1.sv? r.2 i.isQuot)
  | _, .litInt n, _, s => (.int (.point (.const n)), s)
  | _, .litNat _, _, s => (.none, s)
  | _, .litSci _ _ _, _, s => (.none, s)
  | _, .litBool _, _, s => (.none, s)
  | _, .runa _ a, F, s => (.none, (exprSV cx ρ a F s).2)
  | _, .rbin _ a b, F, s => (.none, (exprSV cx ρ b F (exprSV cx ρ a F s).2).2)
  | _, .ineg a, F, s =>
    let r := exprSV cx ρ a F s
    (.ofSV (r.1.sv?.map fun v => { lo := v.hi.map SPoly.neg', hi := v.lo.map SPoly.neg' }), r.2)
  | _, .ibin op a b, F, s =>
    let ra := exprSV cx ρ a F s
    let rb := exprSV cx ρ b F ra.2
    match ra.1.sv?, rb.1.sv? with
    | some x, some y =>
      let r := ibin op x y rb.2
      (.ofSV (tightenE F (Expr.ibin op a b) r.1), r.2)
    | _, _ => (.ofSV (tightenE F (Expr.ibin op a b) none), rb.2)
  | _, .rcmp _ a b, F, s => (.none, (exprSV cx ρ b F (exprSV cx ρ a F s).2).2)
  | _, .icmp op a b, F, s =>
    let ra := exprSV cx ρ a F s
    let rb := exprSV cx ρ b F ra.2
    (.bool (cmpFacts op true a.key? b.key? ra.1.sv? rb.1.sv?) (cmpFacts op false a.key? b.key? ra.1.sv? rb.1.sv?),
      rb.2)
  | _, .not a, F, s =>
    let r := exprSV cx ρ a F s
    (.bool r.1.ff r.1.tt, r.2)
  | _, .and a b, F, s =>
    let ra := exprSV cx ρ a F s
    let rb := exprSV cx ρ b (cx.guard ra.1.tt F) ra.2
    (.bool (ra.1.tt ++ rb.1.tt) [], rb.2)
  | _, .or a b, F, s =>
    let ra := exprSV cx ρ a F s
    let rb := exprSV cx ρ b (cx.guard ra.1.ff F) ra.2
    -- a first side that its literals decide to be `false` (a disabled alternative, `↑(0) == 1 || c`): the
    -- disjunction is true exactly when its second side is
    (.bool (if a.constBool? = some false then rb.1.tt else []) (ra.1.ff ++ rb.1.ff), rb.2)
  | .int, .select k a b, F, s =>
    let rk := exprSV cx ρ k F s
    let ra := exprSV cx ρ a (cx.guard rk.1.tt F) rk.2
    let rb := exprSV cx ρ b (cx.guard rk.1.ff F) ra.2
    match ra.1.sv?, rb.1.sv? with
    | some x, some y =>
      let l := lowerOfBoth x.lo y.lo rb.2
      let u := upperOfBothIn x.hi y.hi l.2
      match u.1 with
      | some h => (.int { lo := l.1, hi := h }, u.2)
      | none => (.none, rb.2)
    | _, _ => (.none, rb.2)
  | _, .select k a b, F, s =>
    let rk := exprSV cx ρ k F s
    let ra := exprSV cx ρ a (cx.guard rk.1.tt F) rk.2
    (.none, (exprSV cx ρ b (cx.guard rk.1.ff F) ra.2).2)
  | _, .toReal a, F, s => (.none, (exprSV cx ρ a F s).2)
  | _, .vofFn f, F, s => (.none, (List.finRange _).foldl (fun s j => (exprSV cx ρ (f j) F s).2) s)
  -- an integer primitive whose rule gives a range without knowing the arguments (a literal interval, such as
  -- `floorIn lo hi`, `int(u)`): those constant bounds (sound under the precondition of the call)
  | .int, .call f xs, F, s =>
    (.ofSV (callSV (f.range fun _ => none)), (List.finRange _).foldl (fun s j => (exprSV cx ρ (xs j) F s).2) s)
  | _, .call _ xs, F, s => (.none, (List.finRange _).foldl (fun s j => (exprSV cx ρ (xs j) F s).2) s)
  | _, .vconst a, F, s => (.none, (exprSV cx ρ a F s).2)
  | _, .vuna _ a, F, s => (.none, (exprSV cx ρ a F s).2)
  | _, .vbin _ a b, F, s => (.none, (exprSV cx ρ b F (exprSV cx ρ a F s).2).2)
  | _, .comp a k, F, s => (.none, (exprSV cx ρ k F (exprSV cx ρ a F s).2).2)
  | _, .dot a b, F, s => (.none, (exprSV cx ρ b F (exprSV cx ρ a F s).2).2)

/-! ### The walk over statements -/

/-- The environment with the variables `js` unknown. -/
def forget (ρ : AEnv) (js : List Nat) : AEnv := js.foldl (fun ρ j => ρ.set j none) ρ

/-- The bounds of the variable of a loop from `lo` to `hi`: from the lower bounds of `lo` to the upper bounds of
`hi`, less one. -/
def loopVar : Option SV → Option SV → Option SV
  | some l, some h =>
    some { lo := l.lo, hi := h.hi.map (·.sub (SPoly.const 1)), qhi := h.qhi.map fun p => (p.1, p.2.sub p.1) }
  | _, _ => none

/-- Every bound of `o` is a bound of `n`. -/
def SV.within (o n : SV) : Bool :=
  o.lo.all (n.lo.contains ·) && o.hi.all (n.hi.contains ·) && o.qhi.all (n.qhi.contains ·)

/-- `new` keeps every bound of `old`: at a position where `old` has bounds, `new` has them all. -/
def keeps : AEnv → AEnv → Bool
  | _, [] => true
  | [], o :: os => o.isNone && keeps [] os
  | n :: ns, o :: os =>
    (match o, n with
      | none, _ => true
      | some o, some n => o.within n
      | some _, none => false) && keeps ns os

/-- The atoms other than the values of the locals at the levels `ls`. -/
def notLocIn (ls : List Nat) : Atom → Bool
  | .loc l => !ls.contains l
  | _ => true

/-- The environment with the bounds that have only atoms that satisfy `f`. -/
def restrictEnv (f : Atom → Bool) (ρ : AEnv) : AEnv := ρ.map (Option.map (SV.restrict f))

/-- The facts with the bounds that have only atoms that satisfy `f`. -/
def restrictFacts (f : Atom → Bool) (F : Facts) : Facts := F.map fun p => (p.1, p.2.restrict f)

/-- The levels of the locals at the positions `js` among `n` locals. -/
def levels (n : Nat) (js : List Nat) : List Nat := js.map fun j => n - 1 - j

/-- The facts that still hold after a statement that assigns the locals at the positions `A` among `n`: those whose
keys have none of these locals, with the bounds that do not mention their values. -/
def keepFacts (n : Nat) (A : List Nat) (F : Facts) : Facts :=
  restrictFacts (notLocIn (levels n A)) (F.filter fun p => p.1.vars.all fun i => !A.contains i)

/-- The bounds of the variables after the statement, and the state after its loads and stores. `F` are the facts
that hold where the statement starts. A variable assigned in a branch or in the body of a loop is unknown after
it (and in the loop). That the other variables keep their bounds through the branches and the body is **checked**
(`keeps`), not assumed. The facts of the condition of an `if` hold in its branches; facts pass a statement that
assigns no local (`Stmt.noAssign`), and past one that does, the facts of keys without the locals it assigns
(`keepFacts`), so that a loop that sums into an accumulator keeps what an enclosing `if` says of an index; none
enters the body of a loop.

A bound may mention the value of a local (`Bound.Atom.loc`, by its level: its position from the outermost local,
which no declaration inside changes). Such a bound is dropped where the local changes: at an assignment the
bounds of every variable that mention it, at a declaration and at its end the bounds that mention the level of
the new local, and for a loop and an `if` the bounds that mention a local assigned inside. The bounds of the
variable of a loop keep the atoms of the locals that the body does not assign. -/
def stmtSV (cx : Cx) : {Γ : List Ty} → Stmt S Γ → AEnv → Facts → St → AEnv × St
  | _, .skip, ρ, _, s => (ρ, s)
  | Γ, .seq a b, ρ, F, s =>
    let ra := stmtSV cx a ρ F s
    stmtSV cx b ra.1 (if a.noAssign then F else keepFacts Γ.length a.assigned F) ra.2
  | Γ, .assign v e, ρ, F, s =>
    let r := exprSV cx ρ e F s
    -- the bounds that mention the old value of the variable are dropped
    (restrictEnv (notLocIn [Γ.length - 1 - v.idx]) (ρ.set v.idx r.1.sv?), r.2)
  | _, .setComp _ k e, ρ, F, s => (ρ, (exprSV cx ρ e F (exprSV cx ρ k F s).2).2)
  | Γ, .letMut e rest, ρ, F, s =>
    let r := exprSV cx ρ e F s
    let f := notLocIn [Γ.length]
    let rr := stmtSV cx rest (r.1.sv?.map (SV.restrict f) :: restrictEnv f ρ) (restrictFacts f (shiftFacts F)) r.2
    (restrictEnv f rr.1.tail, rr.2)
  | Γ, .ite k t e, ρ, F, s =>
    let rk := exprSV cx ρ k F s
    let rt := stmtSV cx t ρ (rk.1.tt ++ F) rk.2
    let re := stmtSV cx e ρ (rk.1.ff ++ F) rt.2
    let A := t.assigned ++ e.assigned
    let ρ' := restrictEnv (notLocIn (levels Γ.length A)) (forget ρ A)
    (ρ', if keeps rt.1 ρ' && keeps re.1 ρ' then re.2 else re.2.fail)
  | Γ, .forRange lo hi body, ρ, F, s =>
    let rl := exprSV cx ρ lo F s
    let rh := exprSV cx ρ hi F rl.2
    let A := body.assigned.filterMap fun j => if j = 0 then none else some (j - 1)
    -- the bounds of the loop variable may mention the locals that the body does not assign
    let f := notLocIn (Γ.length :: levels Γ.length A)
    let iv := (loopVar rl.1.sv? rh.1.sv?).map (SV.restrict f)
    let ρh := restrictEnv f (forget ρ A)
    let rb := stmtSV cx body (iv :: ρh) [] rh.2
    (ρh, if keeps rb.1.tail ρh then rb.2 else rb.2.fail)
  | _, .store b i e, ρ, F, s =>
    let ri := exprSV cx ρ i F s
    let re := exprSV cx ρ e F ri.2
    (ρ, checkStore (cx.osize b.idx) ri.1.sv? re.2)

/-! ### The walk over programs -/

/-- What the code of a work item sees (`stepSig`), inside the loops of the group whose counters have the bounds
`ctr`: the local index, which is in `[0, groupSize)`, before the counters and the parameters, and the shared arrays
before the buffers and the outputs. -/
def wcx (shared : List Ty) (sharedSizes : List Nat) (groupSize : Nat) (lz : Bool) (ctr : List (Option SV)) : Cx where
  pe := some { lo := [SPoly.const 0], hi := [SPoly.const ((groupSize : Int) - 1)] } :: ctr
  ns := shared.length
  sharedSizes := sharedSizes
  lz := lz

/-- What a uniform expression sees (`uniformSig`): the counters before the parameters, and no shared array. -/
def ucx (lz : Bool) (ctr : List (Option SV)) : Cx where
  pe := ctr
  lz := lz

/-- **The bounds of the private variables after a program, and the state after its loads and stores**, for the
bounds `ctr` of the counters of the enclosing loops and the bounds `ρ` of the private variables. A private
variable that a loop of the group assigns has no bounds in the loop and after it; that the others keep theirs
through the body is checked (`keeps`). The bounds kept after a step and the bounds of the initial value of a
private variable have no atom of a local (`Bound.Atom.loc`): they hold for every work item of the group. -/
def progSV {shared : List Ty} (sharedSizes : List Nat) (groupSize : Nat) (lz : Bool) :
    {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → List (Option SV) → AEnv → St → AEnv × St
  | _, _, .skip, _, ρ, s => (ρ, s)
  | _, _, .seq a b, ctr, ρ, s =>
    let ra := progSV sharedSizes groupSize lz a ctr ρ s
    progSV sharedSizes groupSize lz b ctr ra.1 ra.2
  | _, _, .step st, ctr, ρ, s =>
    let r := stmtSV (wcx shared sharedSizes groupSize lz ctr) st ρ [] s
    (restrictEnv (fun a => !a.isLoc) r.1, r.2)
  | _, _, .letMut e rest, ctr, ρ, s =>
    let r := exprSV (wcx shared sharedSizes groupSize lz ctr) ρ e [] s
    let rr := progSV sharedSizes groupSize lz rest ctr (r.1.sv?.map (SV.restrict fun a => !a.isLoc) :: ρ) r.2
    (rr.1.tail, rr.2)
  | _, _, .forRange lo hi body, ctr, ρ, s =>
    let rl := exprSV (ucx lz ctr) [] lo [] s
    let rh := exprSV (ucx lz ctr) [] hi [] rl.2
    let iv := loopVar rl.1.sv? rh.1.sv?
    let ρh := forget ρ body.assigned
    let rb := progSV sharedSizes groupSize lz body (iv :: ctr) ρh rh.2
    (ρh, if keeps rb.1 ρh then rb.2 else rb.2.fail)

/-! ### The conditions that are kept -/

/-- The conditions in order, without the ones that a condition kept before them evidently implies. -/
def pruneFwd (cs : List Cond) : List Cond :=
  (cs.foldl (fun kept c => if kept.any (fun d => c.impliedBy d) then kept else c :: kept) []).reverse

/-- The conditions without the ones that another condition of the list evidently implies: a condition is dropped
only for one that is kept (in either direction of the list), so the kept ones imply all of them
(`InBounds.Lemmas.prune_sound`). -/
def prune (cs : List Cond) : List Cond := (pruneFwd (pruneFwd cs).reverse).reverse

/-- All of `ds` hold evidently wherever all of `cs` do: each is implied by one of `cs` (`Cond.impliedBy`). -/
def allImplied (ds cs : List Cond) : Bool := ds.all fun d => cs.any fun c => d.impliedBy c

/-- **The alternatives that are kept**: the lists of conditions without the ones that evidently imply all the
conditions of another list, which holds wherever they do. So one of the kept lists holds exactly when one of all does
(`InBounds.Lemmas.weakest_holds_iff`). -/
def weakest (alts : List (List Cond)) : List (List Cond) :=
  alts.foldl (fun kept cs =>
    if kept.any (allImplied · cs) then kept else kept.filter (fun ds => !allImplied cs ds) ++ [cs]) []

end InBounds

/-! ### What the conditions are for

"Every load that is performed is inside its buffer" and "every store is inside its buffer", as propositions about
the run of a program: the specification of `Kernel.boundsWhen`, from the loads that the run of a statement
performs (`Stmt.GLoads`, `Machine/GuardedLoads.lean`). -/

section Spec

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig}

variable {shared : List Ty}

/-- **Every load performed by the run of a program is inside its buffer**, with lazy guards or without: in every
step, for every work item of the group; in the initialiser of a private variable; in the bounds of a loop of the
group. The shared arrays are buffers of a step (`stepCtx`), so this includes the loads of the shared arrays. -/
def Prog.GLoadsInBounds (lz : Bool) (groupSize : Nat) (gdims : List Nat) (params : Env R S.params)
    (bufs : Bufs R S.bufs) (g : Nat) :
    {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → Env R (counters d) → GroupState R shared S.outs groupSize Γ → Prop
  | _, _, .skip, _, _ => True
  | _, _, .seq a b, δ, st =>
    a.GLoadsInBounds lz groupSize gdims params bufs g δ st ∧
      b.GLoadsInBounds lz groupSize gdims params bufs g δ (a.eval groupSize gdims params bufs g δ st)
  | _, _, .step s, δ, st =>
    ∀ lid : Fin groupSize,
      s.GLoads lz (fun _ {_} b i => (stepCtx gdims params bufs g δ st.sh lid.val).InBuf b i)
        (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid] []
  | _, _, .letMut e rest, δ, st =>
    (∀ lid : Fin groupSize,
      e.GLoads lz (fun {_} b i => (stepCtx gdims params bufs g δ st.sh lid.val).InBuf b i)
        (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid]) ∧
    rest.GLoadsInBounds lz groupSize gdims params bufs g δ
      { st with pv := Vector.ofFn fun lid : Fin groupSize =>
          (e.eval (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid], st.pv[lid]) }
  | _, _, .forRange lo hi body, δ, st =>
    let l : Int := lo.eval (uniformCtx gdims params bufs g δ) ()
    let h : Int := hi.eval (uniformCtx gdims params bufs g δ) ()
    lo.GLoads lz (fun {_} b i => (uniformCtx gdims params bufs g δ).InBuf b i) (uniformCtx gdims params bufs g δ) () ∧
    hi.GLoads lz (fun {_} b i => (uniformCtx gdims params bufs g δ).InBuf b i) (uniformCtx gdims params bufs g δ) () ∧
    ∀ k : Nat, k < (h - l).toNat →
      body.GLoadsInBounds lz groupSize gdims params bufs g (l + k, δ)
        (forLoop l k (fun i st => body.eval groupSize gdims params bufs g (i, δ) st) st)

/-- **Every load evaluated by the run of a program is inside its buffer** (both sides of a selection count, as in
`Stmt.InBounds`: `Stmt.Lemmas.gLoads_false`): `Prog.GLoadsInBounds false`. -/
abbrev Prog.LoadsInBounds (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs)
    (g : Nat) {d : Nat} {Γ : List Ty} (w : Prog S shared d Γ) (δ : Env R (counters d))
    (st : GroupState R shared S.outs groupSize Γ) : Prop :=
  w.GLoadsInBounds false groupSize gdims params bufs g δ st

/-- The loads that the run of a program performs under lazy guards (`select`, `&&`, `||`) are inside their
buffers: `Prog.GLoadsInBounds true`. -/
abbrev Prog.GuardedLoadsInBounds (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs)
    (g : Nat) {d : Nat} {Γ : List Ty} (w : Prog S shared d Γ) (δ : Env R (counters d))
    (st : GroupState R shared S.outs groupSize Γ) : Prop :=
  w.GLoadsInBounds true groupSize gdims params bufs g δ st

/-- The number of elements of the buffer that the code of a work item stores to at a position: a shared array of
the sizes `sharedSizes`, then the outputs of the sizes `osizes`. -/
def storeSize (shared : List Ty) (sharedSizes osizes : List Nat) (j : Nat) : Nat :=
  if j < shared.length then sharedSizes.getD j 0 else osizes.getD (j - shared.length) 0

/-- **Every store issued by the run of a program is inside its buffer**: in every step, every store of every work
item has its index inside the shared array (of the sizes `sharedSizes`) or the output (of the sizes `osizes`) it goes
to. -/
def Prog.StoresInBounds (sharedSizes osizes : List Nat) (groupSize : Nat) (gdims : List Nat) (params : Env R S.params)
    (bufs : Bufs R S.bufs) (g : Nat) :
    {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → Env R (counters d) → GroupState R shared S.outs groupSize Γ → Prop
  | _, _, .skip, _, _ => True
  | _, _, .seq a b, δ, st =>
    a.StoresInBounds sharedSizes osizes groupSize gdims params bufs g δ st ∧
      b.StoresInBounds sharedSizes osizes groupSize gdims params bufs g δ (a.eval groupSize gdims params bufs g δ st)
  | _, _, .step s, δ, st =>
    ∀ lid : Fin groupSize, ∀ w ∈ s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid],
      0 ≤ w.idx ∧ w.idx < (storeSize shared sharedSizes osizes w.target.idx : Nat)
  | _, _, .letMut e rest, δ, st =>
    rest.StoresInBounds sharedSizes osizes groupSize gdims params bufs g δ
      { st with pv := Vector.ofFn fun lid : Fin groupSize =>
          (e.eval (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid], st.pv[lid]) }
  | _, _, .forRange lo hi body, δ, st =>
    let l : Int := lo.eval (uniformCtx gdims params bufs g δ) ()
    let h : Int := hi.eval (uniformCtx gdims params bufs g δ) ()
    ∀ k : Nat, k < (h - l).toNat →
      body.StoresInBounds sharedSizes osizes groupSize gdims params bufs g (l + k, δ)
        (forLoop l k (fun i st => body.eval groupSize gdims params bufs g (i, δ) st) st)

end Spec

/-! ### The entry points: the conditions of a kernel and the test of a launch -/

/-- The state after the analysis of the kernel (`InBounds.progSV`), with the bounds under a condition of the launch
(`cond`, `InBounds.upperIfOn`, `InBounds.lowerIfOn`; of the sides of a selection exchanged when `flip`) or without them. -/
def Kernel.boundsState (k : Kernel) (lz : Bool) (cond flip : Bool) (condMax : Bool := true) : InBounds.St :=
  -- the local indices of a work item along the axes of its group: its first private variables
  let lranges : InBounds.AEnv := (List.range k.groupAxes.length).map fun j =>
    some { lo := [InBounds.SPoly.const 0], hi := [InBounds.SPoly.const ((k.groupAxes.getD j 1 : Nat) - 1)] }
  (InBounds.progSV k.sharedSizes k.groupSize lz k.body [] lranges { cond := cond, flip := flip, condMax := condMax }).2

/-- **The conditions on the numbers of a launch under which every load of the kernel is inside its buffer and every
store inside its output or its shared array**, found once per kernel, as alternatives: the launch is in bounds when
all the conditions of **one** of the lists hold (`Kernel.condsHold`). `none` when some load or store has no bounds
(the launch keeps its tests); `some alts` has a list. With `lz := true` the loads are the ones performed by code that
evaluates `select`, `&&` and `||` lazily (`Prog.GuardedLoadsInBounds`); with `lz := false` every load of the semantics
(`Prog.LoadsInBounds`).

A kernel for which the analysis took no bound under a condition of the launch (`InBounds.St.used`) is analysed once
and has one list. Otherwise there is a list for each of four runs: that one, the one with the sides of a selection
exchanged (`InBounds.St.flip`: the bound of `select(c, a, b)` is the one of `a` under `a ≥ b`, or the one of `b` under
`b ≥ a`, their maximum, when the kernel has one such selection: the run exchanges all of them at once), the one
without the upper bounds of `max` under a condition (`InBounds.St.condMax`), and the one without any such bound;
without the runs that found no bounds and those whose conditions imply the ones of another (`InBounds.weakest`). The
lists are not joined into one: a conjunction equivalent to "one of the lists holds" has a condition for each choice of
one from every list, tens of thousands for a halo fill (`Tests/Kernel/Host/HaloFill.lean`). -/
def Kernel.boundsWhen (k : Kernel) (lz : Bool := false) : Option (List (List InBounds.Cond)) :=
  let s := k.boundsState lz true false
  let runs := if s.used then
      [s, k.boundsState lz true true false, k.boundsState lz true false false, k.boundsState lz false false]
    else [s]
  match InBounds.weakest ((runs.filter (·.ok)).map fun r => InBounds.prune r.conds.reverse) with
  | [] => none
  | alts => some alts

/-- The conditions of a kernel with lazy guards, found once and passed on: the test of a launch (`Host.Plan.of`) and the
code that divides by the parameters they make positive (`Kernel.lowerHost`) both need them, and the analysis takes
longer than the lowering. The proof keeps the conditions of another kernel out. -/
structure Kernel.GuardedConds (k : Kernel) where
  /-- The conditions, as alternatives. -/
  conds : Option (List (List InBounds.Cond))
  /-- They are those of the kernel. -/
  conds_eq : conds = k.boundsWhen true

/-- The conditions of the kernel with lazy guards. It runs the bounds analysis. -/
def Kernel.guardedConds (k : Kernel) : k.GuardedConds := ⟨k.boundsWhen true, rfl⟩

/-- The parameter `j` when the polynomial is `k p_j - c` with `k ≥ 1` and a literal `c ≥ 1`: where it is non-negative, the
magnitude of the parameter `j` is at least `1`. -/
def InBounds.SPoly.paramAtLeastOne? (p : InBounds.SPoly) : Option Nat :=
  match p.pos.terms, p.neg.terms with
  | [([.param j], _)], [([], c)] => if 1 ≤ c then some j else none
  | _, _ => none

/-- The `int` parameters that are at least `1` where all of `cs` hold: those with a condition `k p_j ≥ c`, `c ≥ 1`, and the
condition `p_j ≥ 0`. -/
def InBounds.positiveParams (cs : List InBounds.Cond) : List Nat :=
  (cs.filterMap fun c => match c with
    | .any [p] => (p.paramAtLeastOne?).filter fun j => cs.contains (.param j)
    | _ => none).eraseDups

/-- `Kernel.positiveParams` from the conditions of the kernel. -/
def Kernel.GuardedConds.positiveParams {k : Kernel} (c : k.GuardedConds) : List Nat :=
  match c.conds with
  | none | some [] => []
  | some (cs :: alts) =>
    (InBounds.positiveParams cs).filter fun j => alts.all fun ds => (InBounds.positiveParams ds).contains j

/-- **The `int` parameters that are at least `1` wherever the code without bounds tests runs**: those with a condition
`k p_j ≥ c`, `c ≥ 1`, and the condition `p_j ≥ 0` (`InBounds.positiveParams`), in every list of the conditions of the
kernel with lazy guards (`Kernel.boundsWhen k true`), of which the host tests that one holds before it runs that code
(`Host.verdict`, `Host.Jit.entryPiece`). A residue by a parameter `n` gives the condition `n ≥ 1`
(`InBounds.ibinCore`), and the code divides by such a parameter with C's operators, without the guards for `0` and
`-1` (`Codegen.expr`). That they are at least `1` under these conditions is
`Kernel.Lemmas.one_le_of_mem_positiveParams`. It runs the bounds analysis. -/
def Kernel.positiveParams (k : Kernel) : List Nat :=
  k.guardedConds.positiveParams

section Atoms

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- Whether the conditions `alts` hold for a launch of the kernel, all those of one of the lists: for its numbers
(`Kernel.atoms`), its `int` parameters, and the buffers of integers that `enonneg` says have no negative element. -/
def Kernel.condsHold (k : Kernel) (alts : List (List InBounds.Cond)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims osizes eranges : List Nat) (enonneg : List Bool := []) : Bool :=
  alts.any fun cs => cs.all fun c =>
    c.holds (k.atoms params bufs gdims osizes eranges) (fun j => decide (0 ≤ params.intAt j))
      (fun b => enonneg.getD b false)

/-- **The test of a launch**: whether every load and every store of the launch is inside its buffer, by the
conditions of the kernel at the numbers of the launch (the arguments of `Kernel.width`, and for every buffer of
integers whether it is known to have no negative element; by default none is). `false` also when the kernel has
no conditions (`Kernel.boundsWhen = none`). A backend computes `Kernel.boundsWhen` once and evaluates
`Kernel.condsHold` at a launch. -/
def Kernel.inBounds (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims osizes eranges : List Nat) (enonneg : List Bool := []) (lz : Bool := false) : Bool :=
  match k.boundsWhen lz with
  | none => false
  | some alts => k.condsHold alts params bufs gdims osizes eranges enonneg

end Atoms

section Ins

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- For every buffer of `int`: whether its proved range has no negative number (`false` for a buffer of another
type). -/
def Ins.enonneg (Γ : List Ty) (ins : Ins R Γ) : List Bool :=
  (Ins.eranges Γ ins).map fun o => (o.map fun r => decide (0 ≤ r.lo)).getD false

/-- **The test of a launch on tensors**: `Kernel.inBounds` with the numbers read from the inputs `ins`, for a grid
of `gdims` groups and outputs of `osizes` elements. -/
def Kernel.launchInBounds (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims osizes : List Nat) (lz : Bool := false) : Bool :=
  k.inBounds params (Ins.views k.sig.bufs ins) gdims osizes (Ins.emags k.sig.bufs ins) (Ins.enonneg k.sig.bufs ins) lz

end Ins

end NumLean.KernelLang
