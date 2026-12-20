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
# Vector locals declared with `0`

A local `let mut v : real[n] := 0` takes its shape from the declaration (`Expr.zeroOf`/the ascription of the front
end), whatever reads and writes it later: the cases SciLeanAMR met (its `NUMLEAN_GAPS.md` 30, 66, 124 (1), 37 (1)).
Each kernel is run next to a twin written without the vector local (or against plain Lean); the results agree bit
for bit.

* `compoundK`: a compound dimension `real[2 * d]` and `real[(p + 1) ^ d]` (gap 30);
* `acrossLoopK`: `real[4]` updated inside a run-time loop (gap 124 (1));
* `stagedSumK`: `real[d]` filled by a staged loop and read at the staged index inside `sum%` (gap 66);
* `wgVecK`: `real[d]` as a private variable of a work-group program (gap 37 (1)), compiled on the host.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.VecLocals

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- `real[2 * d]` and `real[(p + 1) ^ d]`, written by components and read back. -/
def compoundK (p d : Nat) : ElemKernel .real := kernel% [u] =>
  let mut W : real[2 * d] := 0
  for% a in [0:2 * d] do
    W[a] := u[gid + a]
  let mut Wp : real[(p + 1) ^ d] := 0
  for i in [0:3] do
    Wp[i] := u[gid + i] * 2.0
  return W[0] + W[1] + Wp[1]

/-- The twin of `compoundK 1 2` without vectors. -/
def compoundH : ElemKernel .real := kernel% [u] =>
  return u[gid + 0] + u[gid + 1] + u[gid + 1] * 2.0

/-- `real[4]` accumulated inside a run-time loop. -/
def acrossLoopK : ElemKernel .real := kernel% (ns : int) [u] =>
  let mut v : real[4] := 0
  for s in [0:ns] do
    v[s] := v[s] + u[gid + s]
  return v[0] + v[1] * 2.0 + v[3]

/-- The twin of `acrossLoopK` at `ns = 4`. -/
def acrossLoopH : ElemKernel .real := kernel% [u] =>
  return (0.0 + u[gid + 0]) + (0.0 + u[gid + 1]) * 2.0 + (0.0 + u[gid + 3])

/-- `real[d]` filled by a staged loop and read at the staged index inside `sum%`. -/
def stagedSumK (d : Nat) : ElemKernel .real := kernel% [spos, px] =>
  let mut xs : real[d] := 0
  for% a in [0:d] do
    xs[a] := spos[gid * ↑(d) + a]
  return sum% a in [0:d], (xs[a] - px[a]) * (xs[a] - px[a])

/-- The twin of `stagedSumK`: a load per term. -/
def stagedSumH (d : Nat) : ElemKernel .real := kernel% [spos, px] =>
  return sum% a in [0:d], (spos[gid * ↑(d) + a] - px[a]) * (spos[gid * ↑(d) + a] - px[a])

/-- A private `real[d]` of a work-group program. -/
def wgVecK (d : Nat) : Kernel := kernel% (h : real) [u] -> [out] items 4 =>
  let mut a : real[d] := 0
  for% ax in [0:d] do
    a[ax] := u[gid * 4 + lid] * h + real(ax)
  out[gid * 4 + lid] := a[0] + a[↑(d) - 1]

/-- The twin of `wgVecK 3` without the vector. -/
def wgVecH : Kernel := kernel% (h : real) [u] -> [out] items 4 =>
  out[gid * 4 + lid] := (u[gid * 4 + lid] * h + real(0)) + (u[gid * 4 + lid] * h + real(2))

def N : Nat := 12

def u : Float64^[N] := Tensor.ofFn fun i => 0.25 + Util.g64 3 i.val

def bits {n : Nat} (t : Float64^[n]) : Array UInt64 := t.data.toArray.map (·.toBits)

#guard bits ((compoundK 1 2).run () (↑u, ()) (Fin N)) == bits (compoundH.run () (↑u, ()) (Fin N))
#guard bits (acrossLoopK.run ((4 : Int), ()) (↑u, ()) (Fin N)) == bits (acrossLoopH.run () (↑u, ()) (Fin N))
#guard bits ((stagedSumK 3).run () (↑u, ↑u, ()) (Fin 4)) == bits ((stagedSumH 3).run () (↑u, ↑u, ()) (Fin 4))

def uv : BufView Float64 .real := { size := N, get := fun j => u.data.toArray.getD j 0 }

#guard ((wgVecK 3).outStores (R := Float64) ((0.5 : Float64), ()) (uv, ()) [3] 0).map (fun p => (p.1, p.2.toBits)) ==
  (wgVecH.outStores (R := Float64) ((0.5 : Float64), ()) (uv, ()) [3] 0).map (fun p => (p.1, p.2.toBits))

-- every one of them has compiled code on the host
#guard [(compoundK 1 2).toKernel, acrossLoopK.toKernel, (stagedSumK 3).toKernel, wgVecK 3].all (·.codegenIssues.isEmpty)

end NumLean.Tests.KernelLang.VecLocals
