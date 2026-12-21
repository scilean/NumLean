/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Kernel.Machine.InBounds
public meta import Tests.Kernel.Machine.InBounds

/-!
# Periodic and shifted neighbour indices: their conditions, against the brute-force check

The neighbour indices of Lanyon's Burgers stages (`Lanyon/Burgers/Internal/Impl/Kernel.lean`: `prev`, `prev2`,
`next2`) in the form `compile_ofFn` gives them: a subtraction on `ℕ` is `max(a - b, 0)`, the closed numbers `n`,
`2 n` are parameters. For each, the conditions of `Kernel.boundsWhen` (as text, `MachineInBounds.conds`), and the test
of a launch against the brute-force check through the semantics (`MachineInBounds.brute`) over small launches: the
test accepts only launches in bounds, and every launch over `n` cells of a buffer of `n` (the launches `Tensor.ofFnK`
makes) is accepted. What bounds them (`Machine/InBounds.lean`): the facts of a guard bound `gid` itself, `max(a, b)` is
`a` when a lower bound of `a` is evidently at least an upper bound of `b` (`InBounds.SV.geq`), and the bound of one side
of a `max` or a selection under a condition of the launch (`upperIf`), with a run of the analysis without it.
-/

-- the checks below are functions of `Unit`, not constants: a constant is computed when the test program starts
set_option compiler.extract_closed false

@[expose] public section

namespace NumLean.Tests.KernelLang.MachineNeighbours

open NumLean NumLean.Tensor NumLean.KernelLang NumLean.Tests.KernelLang.MachineUtil
open NumLean.Tests.KernelLang.MachineInBounds

/-- `x[i - 1]` on `ℕ`, at `0` the entry `0`. -/
def sub1 : ElemKernel .real := kernel% [x] : real => return x[max(gid - 1, 0)]

/-- `if h : 1 ≤ i then x[i - 1] else 0`. -/
def guard1 : ElemKernel .real := kernel% [x] : real => return select(1 <= gid, x[max(gid - 1, 0)], 0)

/-- Burgers' `prev`: `if 1 ≤ i then i - 1 else i + n - 1`. -/
def prev : ElemKernel .real := kernel% (n : int) [x] : real =>
  return x[select(1 <= gid, max(gid - 1, 0), max(gid + n - 1, 0))]

/-- Burgers' `prev2`: `if 2 ≤ i then i - 2 else if 2 ≤ i + n then i + n - 2 else 0`. -/
def prev2 : ElemKernel .real := kernel% (n : int) [x] : real =>
  return x[select(2 <= gid, max(gid - 2, 0), select(2 <= gid + n, max(gid + n - 2, 0), 0))]

/-- Burgers' `next2`: `if i + 2 < n then i + 2 else if i + 2 < 2 n then i + 2 - n else 0`, with `2 n` a parameter. -/
def next2 : ElemKernel .real := kernel% (n n2 : int) [x] : real =>
  return x[select(gid + 2 < n, gid + 2, select(gid + 2 < n2, max(gid + 2 - n, 0), 0))]

/-- The residue `(i + (n - 1)) % n`, with `n - 1` a parameter. -/
def prevRes : ElemKernel .real := kernel% (n1 n : int) [x] : real => return x[(gid + n1) % n]

/-! ### The conditions found -/

-- `max(gid - 1, 0) ≤ groups - 2` when `groups ≥ 2` (`upperIf`), else `≤ groups` (the positive parts)
#guard conds sub1.toKernel true = some
  ["groups ≤ osize0", "(2 ≤ groups or 1 + groups ≤ size0)", "groups ≤ 1 + size0"]
-- under the guard `1 ≤ gid`, `gid - 1 ≥ 0`, so `max(gid - 1, 0)` is `gid - 1` (`SV.geq`)
#guard conds guard1.toKernel true = some ["groups ≤ 1 + size0", "groups ≤ osize0"]
-- `i - 1` under the guard, `i + n - 1 ≤ n - 1` under its negation `i ≤ 0` when `n ≥ 1`: below `n` when `groups ≤ n + 1`
-- (`upperIfWrap`), or the larger of the two when the runs with the sides exchanged or without these bounds hold
#guard conds prev.toKernel true = some
  ["p0 ≥ 0", "groups ≤ osize0", "(1 ≤ p0 or 2 + p0 ≤ groups or 1 + p0 ≤ size0)",
    "(1 ≤ p0 or groups ≤ 1 + size0 or 1 + p0 ≤ size0)",
    "(2 + p0 ≤ groups or groups ≤ 2 + p0 or 1 + groups + p0 ≤ size0)",
    "(groups ≤ 1 + p0 or 2 + p0 ≤ groups or 1 + p0 ≤ size0)", "(groups ≤ 1 + size0 or groups ≤ 2 + p0)",
    "(groups ≤ 1 + p0 or groups ≤ 1 + size0 or 1 + p0 ≤ size0)", "(p0 ≤ size0 or 2 + p0 ≤ groups)",
    "(p0 ≤ size0 or groups ≤ 1 + size0)"]
#guard conds prev2.toKernel true = some
  ["p0 ≥ 0", "groups ≤ osize0", "(1 ≤ p0 or 3 ≤ groups + p0 or 1 + groups + p0 ≤ size0)",
    "(1 ≤ p0 or 3 + p0 ≤ groups or p0 ≤ 0 or 1 + groups + p0 ≤ size0)", "(1 ≤ p0 or groups ≤ 2 + size0)",
    "(groups ≤ 2 + p0 or 3 ≤ groups + p0 or 1 + groups + p0 ≤ size0)",
    "(groups ≤ 2 + p0 or 3 + p0 ≤ groups or p0 ≤ 0 or 1 + groups + p0 ≤ size0)",
    "(groups ≤ 2 + p0 or groups ≤ 2 + size0)", "(p0 ≤ size0 or 3 + p0 ≤ groups)", "(p0 ≤ size0 or groups ≤ 2 + size0)"]
-- `i + 2 ≤ n - 1` under the guard, `i + 2 - n ≤ n2 - 1 - n` under the second: below `n` when `n2 ≤ 2 n`
#guard conds next2.toKernel true = some
  ["p0 ≥ 0", "p1 ≥ 0", "groups ≤ osize0", "(1 + p0 ≤ p1 or p0 ≤ 1 + groups or 2 + groups ≤ size0)",
    "(1 + p0 ≤ p1 or 1 + p1 ≤ p0 or 2 + groups ≤ 2 p0 or 2 + groups ≤ size0)",
    "(1 + p0 ≤ p1 or p0 ≤ size0 or 2 + groups ≤ size0)",
    "(2 p0 ≤ p1 or 2 + groups + p0 ≤ p1 or p0 ≤ 1 + groups or 2 + groups ≤ size0)",
    "(2 p0 ≤ p1 or 2 + groups + p0 ≤ p1 or 1 + p1 ≤ p0 or 2 + groups ≤ 2 p0 or 2 + groups ≤ size0)",
    "(2 p0 ≤ p1 or 2 + groups + p0 ≤ p1 or p0 ≤ size0 or 2 + groups ≤ size0)",
    "(p1 ≤ size0 + p0 or 2 + groups ≤ size0 or p0 ≤ 1 + groups)",
    "(p1 ≤ size0 + p0 or 2 + groups ≤ size0 or 2 + groups ≤ 2 p0)",
    "(p1 ≤ size0 + p0 or 2 + groups ≤ size0 or p0 ≤ size0)"]
#guard conds prevRes.toKernel true = some
  ["p0 ≥ 0", "p1 ≥ 0", "1 ≤ p1", "(p1 ≤ size0 or groups + p0 ≤ size0)", "groups ≤ osize0"]

/-! ### Against the brute-force check -/

/-- The test of a launch of `k` over `g` cells with the parameters `ps`, a buffer of `sx` scalars and an output of `g`
elements, and the brute-force check. -/
def check (k : ElemKernel .real) (ps : Env Float32 k.toKernel.sig.params) (hb : k.toKernel.sig.bufs = [.real])
    (g sx : Nat) : Bool × Bool :=
  (k.toKernel.inBounds (R := Float32) ps (hb ▸ (rbuf sx, ())) [g] [g] [] (lz := true),
    brute k.toKernel (R := Float32) ps (hb ▸ (rbuf sx, ())) [g] [g] (lz := true))

/-- The launches of the kernels without parameters over `g < 8` cells of `sx < 10` scalars. -/
def launches0 (k : ElemKernel .real) (h : k.toKernel.sig.params = [])
    (hb : k.toKernel.sig.bufs = [.real]) : List (Bool × Bool) :=
  (List.range 8).flatMap fun g => (List.range 10).map fun sx => check k (h ▸ ()) hb g sx

/-- The launches of `prev` and `prev2`: `g < 8` cells, `-1 ≤ n < 9`, `sx < 10` scalars. -/
def launches1 (k : ElemKernel .real) (h : k.toKernel.sig.params = [.int])
    (hb : k.toKernel.sig.bufs = [.real]) : List (Bool × Bool) :=
  (List.range 8).flatMap fun g => (ints (-1) 10).flatMap fun n => (List.range 10).map fun sx =>
    check k (h ▸ (n, ())) hb g sx

/-- The launches of `next2` and `prevRes`: `g < 7` cells, `-1 ≤ a, b < 8`, `sx < 9` scalars. -/
def launches2 (k : ElemKernel .real) (h : k.toKernel.sig.params = [.int, .int])
    (hb : k.toKernel.sig.bufs = [.real]) : List (Bool × Bool) :=
  (List.range 7).flatMap fun g => (ints (-1) 9).flatMap fun a => (ints (-1) 9).flatMap fun b =>
    (List.range 9).map fun sx => check k (h ▸ (a, b, ())) hb g sx

/-- The launches that `Tensor.ofFnK` makes: `n` cells, a buffer of `n`, the parameters of `n`. -/
def ofFnLaunches (n : Nat) : List (Bool × Bool) :=
  [check sub1 () rfl n n, check guard1 () rfl n n, check prev ((n : Int), ()) rfl n n,
    check prev2 ((n : Int), ()) rfl n n, check next2 ((n : Int), 2 * (n : Int), ()) rfl n n,
    check prevRes ((n : Int) - 1, (n : Int), ()) rfl n n]

#guard let l := launches0 sub1 rfl rfl ++ launches0 guard1 rfl rfl; l.length = 160 && sound l && accepted l = 115
#guard let l := launches1 prev rfl rfl ++ launches1 prev2 rfl rfl; l.length = 1600 && sound l && accepted l = 765
#guard let l := launches2 next2 rfl rfl ++ launches2 prevRes rfl rfl; l.length = 10206 && sound l && accepted l = 4522
-- the launches of `Tensor.ofFnK` over `1 ≤ n ≤ 12` cells: each in bounds, and the test accepts each but `x[i - 1]`
-- without a guard over one cell (`max(-1, 0)`: the bound `groups - 2` needs `groups ≥ 2`)
#guard ((List.range 12).flatMap fun n => ofFnLaunches (n + 1)).all (·.2)
#guard ((List.range 12).map fun n => (ofFnLaunches (n + 1)).map (·.1)) ==
  [false, true, true, true, true, true] :: (List.range 11).map fun _ => [true, true, true, true, true, true]

end NumLean.Tests.KernelLang.MachineNeighbours
