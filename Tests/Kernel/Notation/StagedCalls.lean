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
# Calls of kernel functions inside `vec%`, `sum%` and `mat%`

A staged expression whose body calls a kernel function is computed by statements in front of the statement it
occurs in: a local vector (a matrix for `mat%`) filled by a staged loop whose body makes the call, and the sum of
its components for `sum%`. Each kernel below is run next to the same kernel with the calls bound by `let`s,
written by hand; the results agree bit for bit.

* `vecK`, `sumK`, `matK`: one call in the body of `vec%`, `sum%`, `mat%` of a per-element kernel; `sumK` also against
  plain Lean, the sum of the calls in the order of `Expr.sumFin` (`sumRef`), since its twin has the form of the lowering;
* `nestedK`: a call inside a `sum%` inside a `vec%`, and a call in the argument of a call in a `vec%`;
* `wgSumK`: a call inside a `sum%` in a store of a work-group program; its hand-written twin `wgSumH` has a private
  variable `v : real[3]` that only components are written to.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.StagedCalls

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- `a * a + b`. -/
kernel_fn sq2 (a b : real) : real where
  spec := a * a + b
  impl := return a * a + b
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    rfl

def vecK : ElemKernel .real := kernel% [u] =>
  let v := vec% k in [0:3] => sq2(u[gid + k], u[gid])
  return v[0] + 2.0 * v[1] + 3.0 * v[2]

def vecH : ElemKernel .real := kernel% [u] =>
  let a0 := sq2(u[gid + 0], u[gid])
  let a1 := sq2(u[gid + 1], u[gid])
  let a2 := sq2(u[gid + 2], u[gid])
  let v := vec(a0, a1, a2)
  return v[0] + 2.0 * v[1] + 3.0 * v[2]

def sumK : ElemKernel .real := kernel% [u] =>
  return sum% k in [0:4], sq2(u[gid + k], 0.5)

def sumH : ElemKernel .real := kernel% [u] =>
  let a0 := sq2(u[gid + 0], 0.5)
  let a1 := sq2(u[gid + 1], 0.5)
  let a2 := sq2(u[gid + 2], 0.5)
  let a3 := sq2(u[gid + 3], 0.5)
  let mut v : real[4] := 0
  v[0] := a0
  v[1] := a1
  v[2] := a2
  v[3] := a3
  return sum% k in [0:4], v[k]

def matK : ElemKernel .real := kernel% [u] =>
  let M := mat% i in [0:2], j in [0:2] => sq2(u[gid + i], u[gid + j])
  return M[0, 0] + 2.0 * M[0, 1] + 3.0 * M[1, 0] + 4.0 * M[1, 1]

def matH : ElemKernel .real := kernel% [u] =>
  let a00 := sq2(u[gid + 0], u[gid + 0])
  let a01 := sq2(u[gid + 0], u[gid + 1])
  let a10 := sq2(u[gid + 1], u[gid + 0])
  let a11 := sq2(u[gid + 1], u[gid + 1])
  let M := [[a00, a01], [a10, a11]]
  return M[0, 0] + 2.0 * M[0, 1] + 3.0 * M[1, 0] + 4.0 * M[1, 1]

def nestedK : ElemKernel .real := kernel% [u] =>
  let v := vec% k in [0:2] => sq2(sum% l in [0:2], sq2(u[gid + k + l], 1.0), sq2(u[gid], u[gid + k]))
  return v[0] - v[1]

def nestedH : ElemKernel .real := kernel% [u] =>
  let s00 := sq2(u[gid + 0 + 0], 1.0)
  let s01 := sq2(u[gid + 0 + 1], 1.0)
  let s10 := sq2(u[gid + 1 + 0], 1.0)
  let s11 := sq2(u[gid + 1 + 1], 1.0)
  let mut w0 : real[2] := 0
  w0[0] := s00
  w0[1] := s01
  let mut w1 : real[2] := 0
  w1[0] := s10
  w1[1] := s11
  let b0 := sq2(u[gid], u[gid + 0])
  let b1 := sq2(u[gid], u[gid + 1])
  let a0 := sq2(sum% l in [0:2], w0[l], b0)
  let a1 := sq2(sum% l in [0:2], w1[l], b1)
  let v := vec(a0, a1)
  return v[0] - v[1]

def wgSumK : Kernel := kernel% [x] -> [out] items 1 =>
  out[gid] := sum% k in [0:3], sq2(x[gid + k], 1.0)

def wgSumH : Kernel := kernel% [x] -> [out] items 1 =>
  let a0 := sq2(x[gid + 0], 1.0)
  let a1 := sq2(x[gid + 1], 1.0)
  let a2 := sq2(x[gid + 2], 1.0)
  let mut v : real[3] := 0
  v[0] := a0
  v[1] := a1
  v[2] := a2
  out[gid] := sum% k in [0:3], v[k]

def N : Nat := 9

def u : Float64^[N] := Tensor.ofFn fun i => 0.25 + Util.g64 5 i.val

def bits (t : Float64^[N]) : Array UInt64 := t.data.toArray.map (·.toBits)

#guard bits (vecK.run () (↑u, ()) (Fin N)) == bits (vecH.run () (↑u, ()) (Fin N))
#guard bits (sumK.run () (↑u, ()) (Fin N)) == bits (sumH.run () (↑u, ()) (Fin N))
/-- `sumK` in plain Lean: the sum of the calls `sq2(u[g + k], 0.5)`, `k < 4`, in the order of `Expr.sumFin`
(`((s 0 + s 1) + s 2) + s 3`); a load past the end is `0`. -/
def sumRef : Float64^[N] := Tensor.ofFn fun g =>
  let ld (j : Nat) : Float64 := if h : j < N then u[(⟨j, h⟩ : Fin N)] else 0
  let s (k : Nat) : Float64 := ld (g.val + k) * ld (g.val + k) + 0.5
  ((s 0 + s 1) + s 2) + s 3

#guard bits (sumK.run () (↑u, ()) (Fin N)) == bits sumRef
#guard bits (matK.run () (↑u, ()) (Fin N)) == bits (matH.run () (↑u, ()) (Fin N))
#guard bits (nestedK.run () (↑u, ()) (Fin N)) == bits (nestedH.run () (↑u, ()) (Fin N))

def xv : BufView Float64 .real := { size := N, get := fun j => u.data.toArray.getD j 0 }

#guard (wgSumK.outStores (R := Float64) () (xv, ()) [N] 0).map (fun p => (p.1, p.2.toBits)) ==
  (wgSumH.outStores (R := Float64) () (xv, ()) [N] 0).map (fun p => (p.1, p.2.toBits))

end NumLean.Tests.KernelLang.StagedCalls
