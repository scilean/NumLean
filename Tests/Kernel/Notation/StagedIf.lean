/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Util
public meta import Tests.Kernel.Util

/-!
# Staged conditionals: `if%`

`if% c then … else …` is one of its branches, chosen when the kernel is built: `c` is a Lean term (SciLeanAMR's
`NUMLEAN_GAPS.md` 29, one definition per degree). Each kernel below is compared with the twin of the chosen branch,
written by hand: the IR is the same term (`rfl`) and the results agree bit for bit.

* `degK p`: the statement form, a straight-line formula per degree `p`, and the body form (the last statement, each
  branch ending in `return`);
* `exprK p`: the expression form; `exprCallK c`, `stmtCallK c`: a call of a kernel function in a branch, which the
  expression form keeps when the branch is not chosen and the statement form does not;
* `stagedK d`: a condition on the variable of a staged loop (a `Fin d` in the Lean term);
* `pickFn`: a kernel function whose implementation ends in `if%`, with its proof;
* `wgK two`: a work-group program with a `syncgroup` inside one branch.
* `bndK two`: the steps an `if%` with a `syncgroup` ends, in the branch without one too.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.StagedIf

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- A formula per degree: a statement `if%` that sets `w`, and a body `if%` that returns. -/
def degK (p : Nat) : ElemKernel .real := kernel% [u] =>
  let t := u[gid]
  let mut w := 0.0
  if% p == 1 then
    w := 1.0 - t
  else
    w := 0.5 * (1.0 - t) * (1.0 - t)
  if% p < 3 then
    return w + t
  else
    return w

def deg1H : ElemKernel .real := kernel% [u] =>
  let t := u[gid]
  let mut w := 0.0
  w := 1.0 - t
  return w + t

def deg2H : ElemKernel .real := kernel% [u] =>
  let t := u[gid]
  let mut w := 0.0
  w := 0.5 * (1.0 - t) * (1.0 - t)
  return w + t

def deg3H : ElemKernel .real := kernel% [u] =>
  let t := u[gid]
  let mut w := 0.0
  w := 0.5 * (1.0 - t) * (1.0 - t)
  return w

example : (degK 1).body = deg1H.body := rfl
example : (degK 2).body = deg2H.body := rfl
example : (degK 3).body = deg3H.body := rfl

/-- The expression form. -/
def exprK (p : Nat) : ElemKernel .real := kernel% [u] =>
  return u[gid] * (if% p = 0 then 2.0 else u[gid + 1])

def expr0H : ElemKernel .real := kernel% [u] =>
  return u[gid] * 2.0

def expr1H : ElemKernel .real := kernel% [u] =>
  return u[gid] * u[gid + 1]

example : (exprK 0).body = expr0H.body := rfl
example : (exprK 1).body = expr1H.body := rfl

/-- A condition on the variable of a staged loop: the first term is skipped. -/
def stagedK (d : Nat) : ElemKernel .real := kernel% [u] =>
  let mut s := 0.0
  for% a in [0:d] do
    if% a.val ≠ 0 then
      s := s + u[gid + a]
  return s

def staged3H : ElemKernel .real := kernel% [u] =>
  let mut s := 0.0
  s := s + u[gid + 1]
  s := s + u[gid + 2]
  return s

/-- A kernel function that picks a formula when it is built. -/
kernel_fn pickFn {sq : Bool} (x : real) : real where
  spec := if sq then x * x else x + x
  impl :=
    if% sq then
      return x * x
    else
      return x + x
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    cases sq <;> rfl

/-- `pickFn` squaring. -/
def pickSq : KFun [.real] .real := pickFn (sq := true)

def callK : ElemKernel .real := kernel% [u] =>
  return pickSq(u[gid]) + 1.0

def callH : ElemKernel .real := kernel% [u] =>
  return u[gid] * u[gid] + 1.0

/-- A call with a load in a branch of the expression form: it is computed before the choice, in both cases. -/
def exprCallK (c : Bool) : ElemKernel .real := kernel% [u] =>
  return if% c then pickSq(u[gid + 1]) else 2.0

/-- The same choice as a statement: the call is in its branch. -/
def stmtCallK (c : Bool) : ElemKernel .real := kernel% [u] =>
  if% c then
    return pickSq(u[gid + 1])
  else
    return 2.0

def twoH : ElemKernel .real := kernel% [u] =>
  return 2.0

example : (stmtCallK false).body = twoH.body := rfl
#guard (stmtCallK false).toKernel.boundsWhen == twoH.toKernel.boundsWhen
-- the bounds analysis still sees the load of the branch that is not chosen
#guard (exprCallK false).toKernel.boundsWhen != twoH.toKernel.boundsWhen

def N : Nat := 9

def u : Float64^[N] := Tensor.ofFn fun i => 0.25 + Util.g64 7 i.val

def bits {n : Nat} (t : Float64^[n]) : Array UInt64 := t.data.toArray.map (·.toBits)

#guard bits ((degK 1).run () (↑u, ()) (Fin N)) == bits (deg1H.run () (↑u, ()) (Fin N))
#guard bits ((degK 2).run () (↑u, ()) (Fin N)) == bits (deg2H.run () (↑u, ()) (Fin N))
#guard bits ((stagedK 3).run () (↑u, ()) (Fin N)) == bits (staged3H.run () (↑u, ()) (Fin N))
#guard bits (callK.run () (↑u, ()) (Fin N)) == bits (callH.run () (↑u, ()) (Fin N))
#guard bits ((exprK 1).run () (↑u, ()) (Fin N)) == bits (expr1H.run () (↑u, ()) (Fin N))

/-- A work-group program: with `two` the shared array is shifted in a second step, after a `syncgroup`. -/
def wgK (two : Bool) : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  syncgroup
  if% two then
    let v := s[(lid + 1) % 4]
    syncgroup
    s[lid] := v
    syncgroup
  out[gid * 4 + lid] := s[lid]

def wgTwoH : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  syncgroup
  let v := s[(lid + 1) % 4]
  syncgroup
  s[lid] := v
  syncgroup
  out[gid * 4 + lid] := s[lid]

def wgOneH : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  syncgroup
  out[gid * 4 + lid] := s[lid]

def xv : BufView Float64 .real := { size := 8, get := fun j => u.data.toArray.getD j 0 }

#guard ((wgK true).outStores (R := Float64) () (xv, ()) [2] 0).map (fun p => (p.1, p.2.toBits)) ==
  (wgTwoH.outStores (R := Float64) () (xv, ()) [2] 0).map (fun p => (p.1, p.2.toBits))
#guard ((wgK false).outStores (R := Float64) () (xv, ()) [2] 0).map (fun p => (p.1, p.2.toBits)) ==
  (wgOneH.outStores (R := Float64) () (xv, ()) [2] 0).map (fun p => (p.1, p.2.toBits))

/-- An `if%` that holds a `syncgroup` ends the step before it and the step after it, in either branch: `bndK false` is
`bndSyncH`, a `syncgroup` in the place of the `if%`, not `bndNoneH`, where the store and the load share a step (and the
load reads the copy of the array made before the step: zeros). -/
def bndK (two : Bool) : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  if% two then
    syncgroup
    s[lid] := 2.0 * s[lid]
  out[gid * 4 + lid] := s[(lid + 1) % 4]

def bndTwoH : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  syncgroup
  s[lid] := 2.0 * s[lid]
  syncgroup
  out[gid * 4 + lid] := s[(lid + 1) % 4]

def bndSyncH : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  syncgroup
  out[gid * 4 + lid] := s[(lid + 1) % 4]

def bndNoneH : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  out[gid * 4 + lid] := s[(lid + 1) % 4]

/-- The stores of `k` on two groups, by bits. -/
def storesOf (k : Kernel) (params : Env Float64 k.sig.params) (bufs : Bufs Float64 k.sig.bufs) : List (Int × UInt64) :=
  (k.outStores params bufs [2] 0).map (fun p => (p.1, p.2.toBits))

#guard storesOf (bndK true) () (xv, ()) == storesOf bndTwoH () (xv, ())
#guard storesOf (bndK false) () (xv, ()) == storesOf bndSyncH () (xv, ())
#guard storesOf (bndK false) () (xv, ()) != storesOf bndNoneH () (xv, ())
#guard (storesOf bndNoneH () (xv, ())).all (·.2 == (0 : Float64).toBits)
#guard [wgK true, wgK false, bndK true, bndK false, (degK 2).toKernel, (stagedK 3).toKernel].all
  (·.codegenIssues.isEmpty)

/-! ### Errors -/

/-- error: the kernel must end with 'return e': a last 'if%' needs an 'else' -/
#guard_msgs in
example (p : Nat) : ElemKernel .real := kernel% [x] =>
  if% p = 1 then
    return x[gid]

/-- error: type mismatch: this has type a vector, but real is expected -/
#guard_msgs in
example (p : Nat) : ElemKernel .real := kernel% [x] =>
  return if% p = 1 then x[gid] else vec(x[gid], 1.0)

end NumLean.Tests.KernelLang.StagedIf
