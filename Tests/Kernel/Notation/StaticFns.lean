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
# Computed components and function arguments of kernel functions

* `U[1 + a]` with `a : int` an argument is the component `1 + a` (`Expr.comp`, zero out of bounds): `momK` is the
  momentum of a cell of the 2D Euler equations along the axis `a`, one function for both axes;
  `momK_spec`: at a literal axis it is the component (`Expr.Lemmas.vcomp_natCast`).
* A static binder of `kernel_fn` may be a kernel function, `{p : KFun [.vec 3] .real}`, called as `p(U)`:
  `speedOfK` is a family of kernel functions, proved once for every `p` (from `p.correct`); `speedPK` is its
  instance at `pressK`, a Lean application; `speedK` a kernel that calls it.
* A kernel built under a binder `(p : KFun …)` calls `p` directly (`speedKOf`); `speedKOf pressK` is a kernel.
* `run` (the group `KernelLang.NotationStaticFns.run`): on the host at `Float64`, `momAtK` at axes in and out of
  range (given at the launch) against the component or zero, and `momK` at the axes 0 and 1 against
  the components written out, and `speedK`, `speedKOf pressK` against the kernel written out, 1000 cells.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.NotationStaticFns

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang
open Std.WP Lean.Order

set_option experimental.vcgen true

/-- The momentum along the axis `a` of a cell `(ρ, m₀, m₁, E)`: a computed component. -/
kernel_fn momK (U : real[4]) (a : int) : real where
  spec := vcomp U (1 + a)
  impl := return U[1 + a]
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval]

/-- At the axis `1` the momentum is the component `2`. -/
theorem momK_spec {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (U : SmallTensor R h(4)) : momK.spec (U, (1, ())) = U[2] := by
  simp only [momK.spec_apply, show (1 : Int) + 1 = ((2 : Nat) : Int) from rfl]
  exact Expr.Lemmas.vcomp_vec U 2

/-- A stand-in for the pressure of a cell `(ρ, m, E)`. -/
kernel_fn pressK (U : real[3]) : real where
  spec := vcomp U 2 - vcomp U 1 * vcomp U 1
  impl := return U[2] - U[1] * U[1]
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval]

/-- The function `p` of a cell plus its density: a kernel function with a function argument. -/
kernel_fn speedOfK {p : KFun [.vec 3] .real} (U : real[3]) : real where
  spec := p.spec (U, ()) + vcomp U 0
  impl := return p(U) + U[0]
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval, p.correct]

/-- The instance at the pressure `pressK`. -/
def speedPK : KFun [.vec 3] .real := speedOfK (p := pressK)

/-- `speedPK` of every cell. -/
def speedK : ElemKernel .real := kernel% [u] =>
  let U := vec(u[3 * gid], u[3 * gid + 1], u[3 * gid + 2])
  return speedPK(U)

/-- The same with the function given to the kernel. -/
def speedKOf (p : KFun [.vec 3] .real) : ElemKernel .real := kernel% [u] =>
  let U := vec(u[3 * gid], u[3 * gid + 1], u[3 * gid + 2])
  return p(U) + U[0]

/-- The speed written out. -/
def speedLongK : ElemKernel .real := kernel% [u] =>
  return (u[3 * gid + 2] - u[3 * gid + 1] * u[3 * gid + 1]) + u[3 * gid]

/-- The momenta along both axes, by `momK`. -/
def momsK : ElemKernel (.vec 2) := kernel% [u] : real[2] =>
  let U := vec(u[4 * gid], u[4 * gid + 1], u[4 * gid + 2], u[4 * gid + 3])
  return vec(momK(U, 0), momK(U, 1))

/-- The momenta written out. -/
def momsLongK : ElemKernel (.vec 2) := kernel% [u] : real[2] =>
  return vec(u[4 * gid + 1], u[4 * gid + 2])

/-- The momentum along an axis given at the launch (not a literal in the C): `U[1 + a]` for every `a`, zero
outside `[0, 4)`. -/
def momAtK : ElemKernel .real := kernel% (a : int) [u] =>
  let U := vec(u[4 * gid], u[4 * gid + 1], u[4 * gid + 2], u[4 * gid + 3])
  return momK(U, a)

/-- `momAtK` at the axis `a` on the host at `Float64`, against `vcomp`: the component `1 + a`, or `0.0` outside
`[0, 4)` (the entries that differ). -/
def mismatchesAt (n : Nat) (a : Int) : Nat :=
  let xs : Array Float64 := Array.ofFn fun i : Fin (4 * n) => 1.0 + Util.g64 17 i.val
  let ins : Ins Float64 [Ty.real] := (v64 xs, ())
  let got := (momAtK.runFlat (a, ()) ins [n]).data.toArray
  let want : Array Float64 := Array.ofFn fun i : Fin n =>
    if 0 ≤ 1 + a ∧ 1 + a < 4 then xs[4 * i.val + (1 + a).toNat]! else 0.0
  mism64 got want

/-- **The value of `speedK` in every model**, by `vcgen`: through `speedPK`, the instance, to `pressK`. -/
@[kernel_body] def speedK' : ElemKernel .real := kernel% [u] =>
  let U := vec(u[3 * gid], u[3 * gid + 1], u[3 * gid + 2])
  return speedPK(U)

theorem speedK'_triple {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    {eposts : EStack⟨⟩} (c : Ctx R speedK'.sig) :
    Triple (Body.At.mk (c := c) speedK'.body) (fun _ => True)
      (fun v _ => v =
        let U := SmallTensor.ofFn1
          ![c.bufs.1.read (3 * c.gid), c.bufs.1.read (3 * c.gid + 1), c.bufs.1.read (3 * c.gid + 2)]
        pressK.spec (U, ()) + vcomp U 0) eposts := by
  rw [speedK'.body_eq]
  vcgen
  simp only [kernel_eval, speedPK, speedOfK.spec_apply] at *
  simp only [*]

/-- The host launches at `Float64`: the entries that differ from the kernels written out. -/
def mismatches (n : Nat) : Nat :=
  let xs : Array Float64 := Array.ofFn fun i : Fin (4 * n) => Util.g64 11 i.val
  let ins : Ins Float64 [Ty.real] := (v64 xs, ())
  let speed := (speedK.runFlat () ins [n]).data.toArray
  let speedOf := ((speedKOf pressK).runFlat () ins [n]).data.toArray
  let speedLong := (speedLongK.runFlat () ins [n]).data.toArray
  let moms := (momsK.runFlat () ins [n]).data.toArray
  let momsLong := (momsLongK.runFlat () ins [n]).data.toArray
  mism64 speed speedLong + mism64 speedOf speedLong + mism64 moms momsLong

def run : IO Unit := do
  for n in [1, 7, 1000] do
    let m := mismatches n
    check (m == 0) s!"NotationStaticFns: n = {n}: {m} entries differ from the kernels written out"
  -- the axis in range and out of it on both sides (the data are in `[1, 4001]`: a zero is the out-of-range value)
  for a in [-3, -2, -1, 0, 1, 2, 3, 5, 100] do
    let m := mismatchesAt 7 a
    check (m == 0) s!"NotationStaticFns: momAtK at the axis {a}: {m} entries differ from the component or 0"

#eval run

end NumLean.Tests.KernelLang.NotationStaticFns
