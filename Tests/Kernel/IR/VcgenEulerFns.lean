/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean

/-!
# The kernels of an Euler 1D stage, for the `vcgen` tests

A reduction of Lanyon's hand-written stage kernels (K5: `Lanyon/Euler/Internal/Impl/StageFns.lean`,
`StageKernel.lean`): the kernel functions of a MUSCL–minmod–Rusanov stage (`minmodSlopeK`, `rusanovK`, `pressureK`,
`fluxK`, `maxSpeedK`), with their specifications over the classes of a kernel model, and two kernels:

* `faceSpeedK`: the larger wave speed of the two face states of the cell `gid - 1`;
* `eulerMinmodK`: the forward-Euler stage `u + τ L(u)` of one cell.

Both read the cells `i - 2 … i + 2` of a buffer of reals with three scalars per cell, through a periodic (`per = 1`)
or an outflow boundary. Their values are proved by `vcgen` in `Tests/Kernel/IR/VcgenEuler.lean`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.VcgenEuler

open NumLean NumLean.KernelLang NumLean.Tensor

section Specs
variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The minmod `max 0 (min a b) + min 0 (max a b)`. -/
def minmodOf (a b : R) : R :=
  ROps.max 0 (ROps.min a b) + ROps.min 0 (ROps.max a b)

/-- The componentwise minmod slope of the cell `b` between `a` and `c`. -/
def minmodSlopeOf {m : ℕ} (a b c : SmallTensor R h(m)) : SmallTensor R h(m) :=
  ⊞ k => minmodOf (b[k] - a[k]) (c[k] - b[k])

/-- The Rusanov flux from the face states `a`, `b`, their fluxes `fa`, `fb` and speeds `sa`, `sb`. -/
def rusanovOf {m : ℕ} (fa fb a b : SmallTensor R h(m)) (sa sb : R) : SmallTensor R h(m) :=
  (1 / 2 : R) • (fa + fb) - (ROps.max sa sb / 2) • (b - a)

/-- The vector `(a, b, c)`. -/
def vec3Of (a b c : R) : SmallTensor R h(3) :=
  ⊞ k => if k.val = 0 then a else if k.val = 1 then b else c

/-- The pressure `(γ - 1)(E - m²/(2ρ))` of `U = (ρ, m, E)`. -/
def pressureOf (γ : R) (U : SmallTensor R h(3)) : R :=
  (γ - (1 : R)) * (U[2] - U[1] * U[1] / (2 * U[0]))

/-- The Euler flux `(m, m u + p, (E + p) u)`. -/
def fluxOf (γ : R) (U : SmallTensor R h(3)) : SmallTensor R h(3) :=
  vec3Of U[1] (U[1] * (U[1] / U[0]) + pressureOf γ U) ((U[2] + pressureOf γ U) * (U[1] / U[0]))

/-- The largest wave speed `|u| + √(γ p/ρ)`. -/
def maxSpeedOf (γ : R) (U : SmallTensor R h(3)) : R :=
  ROps.abs (U[1] / U[0]) + ROps.sqrt (γ * pressureOf γ U / U[0])

omit [ROps R] in
/-- Small vectors with the same components are equal. -/
theorem vec_ext {m : ℕ} {x y : SmallTensor R h(m)} (h : ∀ (k : ℕ) (hk : k < m), x[k] = y[k]) : x = y := by
  ext t
  rw [← show FinHTuple.ix1 (FinHTuple.toFin1 t) = t by
    rw [FinHTuple.Lemmas.toFin1_eq_toFin, FinHTuple.Lemmas.ix1_eq_ofFin, FinHTuple.Lemmas.ofFin_toFin]]
  simpa using h _ (FinHTuple.toFin1 t).2

omit [ROps R] in
theorem getElem_ofFlat1 {m : ℕ} (f : Fin m → R) (k : ℕ) (hk : k < m) :
    (SmallTensor.ofFlat (s := h(m)) f)[k] = f ⟨k, hk⟩ := by
  simp [SmallTensor.ofFlat]
  rfl

theorem vcomp3 (v : SmallTensor R h(3)) : vcomp v 0 = v[0] ∧ vcomp v 1 = v[1] ∧ vcomp v 2 = v[2] :=
  ⟨Expr.Lemmas.vcomp_vec v 0, Expr.Lemmas.vcomp_vec v 1, Expr.Lemmas.vcomp_vec v 2⟩

end Specs

/-- The componentwise minmod slope `minmod(b - a, c - b)`. -/
kernel_fn minmodSlopeK {m : Nat} (a b c : real[m]) : real[m] where
  spec := minmodSlopeOf a b c
  impl :=
    return vec% k in [0:m] => max(0, min(b[k] - a[k], c[k] - b[k])) + min(0, max(b[k] - a[k], c[k] - b[k]))
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    refine Stmt.Lemmas.eval_assign_eq ?_
    rw [Expr.Lemmas.eval_ofFn1]
    unfold minmodSlopeOf
    congr 1
    funext i
    simp [Expr.eval, RBin.eval, minmodOf, Vars.vals, litNatVal, Expr.Lemmas.eval_vecGet]

/-- The Rusanov flux `(fa + fb)/2 - max(sa, sb)/2 (b - a)`. -/
kernel_fn rusanovK {m : Nat} (fa fb a b : real[m]) (sa sb : real) : real[m] where
  spec := rusanovOf fa fb a b sa sb
  impl := return vec% k in [0:m] => 1 / 2 * (fa[k] + fb[k]) - max(sa, sb) / 2 * (b[k] - a[k])
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    refine Stmt.Lemmas.eval_assign_eq ?_
    rw [Expr.Lemmas.eval_ofFn1]
    refine vec_ext fun k hk => ?_
    simp [Expr.eval, RBin.eval, Vars.vals, litNatVal, Expr.Lemmas.eval_vecGet, rusanovOf]

/-- The Euler flux `(m, m u + p, (E + p) u)`. -/
kernel_fn fluxK (γ : real) (U : real[3]) : real[3] where
  spec := fluxOf γ U
  impl :=
    let u := U[1] / U[0]
    let p := (γ - 1) * (U[2] - U[1] * U[1] / (2 * U[0]))
    return vec(U[1], U[1] * u + p, (U[2] + p) * u)
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, Env.set, Env.get, Expr.eval]
    congr 1
    refine vec_ext fun k hk => ?_
    erw [getElem_ofFlat1 _ k hk]
    interval_cases k <;>
      simp [Expr.eval, Env.get, RBin.eval, fluxOf, vec3Of, pressureOf, Vars.vals, litNatVal, vcomp3]

/-- The largest wave speed `|u| + √(γ p/ρ)`. -/
kernel_fn maxSpeedK (γ : real) (U : real[3]) : real where
  spec := maxSpeedOf γ U
  impl := return abs(U[1] / U[0]) + sqrt(γ * ((γ - 1) * (U[2] - U[1] * U[1] / (2 * U[0]))) / U[0])
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    refine Stmt.Lemmas.eval_assign_eq ?_
    simp only [Expr.eval, RBin.eval, RUn.eval, (vcomp3 _).1, (vcomp3 _).2.1, (vcomp3 _).2.2]
    rfl

/-- The larger wave speed of the two face states of the cell `gid - 1` (one work item per cell `-1 … n`). -/
@[kernel_body] def faceSpeedK : ElemKernel .real := kernel% (n per : int) (γ : real) [u] =>
  let jm2 := select(per == 1, (gid - 2 + 2 * n) % n, min(max(gid - 2, 0), n - 1))
  let jm1 := select(per == 1, (gid - 1 + 2 * n) % n, min(max(gid - 1, 0), n - 1))
  let j0 := select(per == 1, (gid + 2 * n) % n, min(max(gid, 0), n - 1))
  let a := vec(u[3 * jm2], u[3 * jm2 + 1], u[3 * jm2 + 2])
  let b := vec(u[3 * jm1], u[3 * jm1 + 1], u[3 * jm1 + 2])
  let c := vec(u[3 * j0], u[3 * j0 + 1], u[3 * j0 + 2])
  let sb := minmodSlopeK(a, b, c)
  let lo := b - 1 / 2 * sb
  let hi := b + 1 / 2 * sb
  return max(maxSpeedK(γ, lo), maxSpeedK(γ, hi))

/-- The forward-Euler stage `u + τ L(u)` of the minmod scheme, one work item per cell. -/
@[kernel_body] def eulerMinmodK : ElemKernel (.vec 3) := kernel% (n per : int) (γ h τ : real) [u] : real[3] =>
  let jm2 := select(per == 1, (gid - 2 + 2 * n) % n, min(max(gid - 2, 0), n - 1))
  let jm1 := select(per == 1, (gid - 1 + 2 * n) % n, min(max(gid - 1, 0), n - 1))
  let jp1 := select(per == 1, (gid + 1 + 2 * n) % n, min(max(gid + 1, 0), n - 1))
  let jp2 := select(per == 1, (gid + 2 + 2 * n) % n, min(max(gid + 2, 0), n - 1))
  let a := vec(u[3 * jm2], u[3 * jm2 + 1], u[3 * jm2 + 2])
  let b := vec(u[3 * jm1], u[3 * jm1 + 1], u[3 * jm1 + 2])
  let c := vec(u[3 * gid + 0], u[3 * gid + 1], u[3 * gid + 2])
  let d := vec(u[3 * jp1], u[3 * jp1 + 1], u[3 * jp1 + 2])
  let e := vec(u[3 * jp2], u[3 * jp2 + 1], u[3 * jp2 + 2])
  let sb := minmodSlopeK(a, b, c)
  let sc := minmodSlopeK(b, c, d)
  let sd := minmodSlopeK(c, d, e)
  let bR := b + 1 / 2 * sb
  let cL := c - 1 / 2 * sc
  let cR := c + 1 / 2 * sc
  let dL := d - 1 / 2 * sd
  let fL := rusanovK(fluxK(γ, bR), fluxK(γ, cL), bR, cL, maxSpeedK(γ, bR), maxSpeedK(γ, cL))
  let fR := rusanovK(fluxK(γ, cR), fluxK(γ, dL), cR, dL, maxSpeedK(γ, cR), maxSpeedK(γ, dL))
  return c + τ * (-1 / h * (fR - fL))

end NumLean.Tests.KernelLang.VcgenEuler
