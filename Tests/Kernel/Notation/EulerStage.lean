/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Util
public meta import Tests.Kernel.Util
public import Tests.Kernel.IR.VcgenEulerFns
public meta import Tests.Kernel.IR.VcgenEulerFns
public import Tests.Kernel.IR.VcgenEuler

/-!
# Lanyon's Euler stage kernels with the functions of the kernel notation

The hand-written stage kernels of Lanyon's K5 (`Lanyon/Euler/Internal/Impl/StageKernel.lean`,
`Lanyon/Euler2D/Internal/Impl/StageKernel.lean`, at Lanyon 527a169) written again with fragments, procedures with
several results and computed components:

* the fragments `nbrs5` (the neighbours `q - 2 … q + 2` of a coordinate through the boundary, the names of the
  results given at the splice), `cell3` and `cell4` (a cell of a buffer), `loads5` (the five cells of the 1D
  stencil) and `loads2` (the nine cells of the 2D stencil);
* `facesK`: both face states `b ∓ s/2` of a cell from the cells around it, a procedure with two results;
* `faceFluxK`: the Rusanov flux at a face of Euler 1D; `fluxAK`, `maxSpeedAK`, `faceFluxAK`: the flux, the wave
  speed and the face flux of Euler 2D along an axis `a : int` (`U[1 + a]`, one function for both axes);
* the kernels: `eulerShortK`, `heunShortK`, `faceSpeedShortK` (1D) and `euler2ShortK`, `heun2ShortK`,
  `faceSpeedXShortK`, `faceSpeedYShortK` (2D).

The K5 kernels they are compared with: the 1D ones of `Tests/Kernel/IR/VcgenEulerFns.lean` (`eulerMinmodK`,
`faceSpeedK`) and `heunMinmodK`, `euler2K`, `heun2K`, `faceSpeedXK`, `faceSpeedYK` below, copied from Lanyon with
their kernel functions (`fluxXK`, `fluxYK`, `maxSpeedXK`, `maxSpeedYK`).

* `eulerShortK_triple`: **the value of a work item of `eulerShortK` is `eulerCellOf`**, the value of K5's
  `eulerMinmodK` (`Tests/Kernel/IR/VcgenEuler.lean`), by `vcgen` (the same recipe);
* `run` (the group `KernelLang.EulerStage.run`): every short kernel against its K5 kernel on the host at `Float64`,
  periodic and outflow, 1D on 1000 cells and 2D on 48 × 40 cells: the same bits.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.EulerStage

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang NumLean.Tests.KernelLang.VcgenEuler
open Std.WP Lean.Order

set_option experimental.vcgen true

section Specs
variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- `(a, b, c, d)` as a small vector (the kernel's `vec(a, b, c, d)`). -/
def vec4Of (a b c d : R) : SmallTensor R h(4) :=
  ⊞ k => if k.val = 0 then a else if k.val = 1 then b else if k.val = 2 then c else d

omit [ROps R] in
/-- A vector literal of the kernel is `vec4Of`. -/
theorem ofFn1_eq_vec4Of (a b c d : R) : SmallTensor.ofFn1 ![a, b, c, d] = vec4Of a b c d := by
  refine SmallTensor.Lemmas.ext_nat fun k hk => ?_
  interval_cases k <;> simp [vec4Of, SmallTensor.ofFn1]

/-- The pressure of a cell `(ρ, m_x, m_y, E)` of Euler 2D. -/
def pressure2Of (γ : R) (U : SmallTensor R h(4)) : R :=
  (γ - 1) * (vcomp U 3 - 1 / 2 * (vcomp U 1 * vcomp U 1 / vcomp U 0 + vcomp U 2 * vcomp U 2 / vcomp U 0))

/-- The flux along the axis `a`: the momentum `m_a` times the velocity, the pressure added to the component of
`m_a`. -/
def fluxAOf (γ : R) (U : SmallTensor R h(4)) (a : Int) : SmallTensor R h(4) :=
  let ma := vcomp U (1 + a)
  let p := pressure2Of γ U
  let F := vec4Of ma (ma * vcomp U 1 / vcomp U 0) (ma * vcomp U 2 / vcomp U 0) ((vcomp U 3 + p) * (ma / vcomp U 0))
  vset F (1 + a) (vcomp F (1 + a) + p)

/-- The largest wave speed along the axis `a`, `|m_a/ρ| + √(γ p/ρ)`. -/
def maxSpeedAOf (γ : R) (U : SmallTensor R h(4)) (a : Int) : R :=
  ROps.abs (vcomp U (1 + a) / vcomp U 0) + ROps.sqrt (γ * pressure2Of γ U / vcomp U 0)

/-- The flux along `x` as K5 writes it. -/
def fluxXOf (γ : R) (U : SmallTensor R h(4)) : SmallTensor R h(4) :=
  let ma := vcomp U 1
  let p := pressure2Of γ U
  vec4Of ma (ma * vcomp U 1 / vcomp U 0 + p) (ma * vcomp U 2 / vcomp U 0) ((vcomp U 3 + p) * (ma / vcomp U 0))

/-- The flux along `y` as K5 writes it. -/
def fluxYOf (γ : R) (U : SmallTensor R h(4)) : SmallTensor R h(4) :=
  let ma := vcomp U 2
  let p := pressure2Of γ U
  vec4Of ma (ma * vcomp U 1 / vcomp U 0) (ma * vcomp U 2 / vcomp U 0 + p) ((vcomp U 3 + p) * (ma / vcomp U 0))

/-- Both face states `b ∓ s/2` of the cell `b`, `s` the minmod slope of `a b c`. -/
def facesOf {m : Nat} (a b c : SmallTensor R h(m)) : SmallTensor R h(m) × SmallTensor R h(m) :=
  (b - (1 / 2 : R) • minmodSlopeOf a b c, b + (1 / 2 : R) • minmodSlopeOf a b c)

end Specs

/-! ### The functions of the short kernels -/

/-- Both face states of the cell `b` from the cells `a b c` around it: two results. -/
kernel_fn facesK {m : Nat} (a b c : real[m]) : (real[m], real[m]) where
  spec := facesOf a b c
  impl :=
    let s := minmodSlopeK(a, b, c)
    return (b - 1 / 2 * s, b + 1 / 2 * s)
  correct := by
    intro R _ Rt _ S Γ c ρ bs xs ds
    simp only [Stmt.eval, kernel_eval, minmodSlopeK.correct, facesOf]
    rfl

/-- The Rusanov flux of Euler 1D at the face between the states `l` and `r`. -/
kernel_fn faceFluxK (γ : real) (l r : real[3]) : real[3] where
  spec := rusanovOf (fluxOf γ l) (fluxOf γ r) l r (maxSpeedOf γ l) (maxSpeedOf γ r)
  impl := return rusanovK(fluxK(γ, l), fluxK(γ, r), l, r, maxSpeedK(γ, l), maxSpeedK(γ, r))
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval, rusanovK.correct, fluxK.correct, maxSpeedK.correct]

/-- The flux of Euler 2D along the axis `a` (`0` or `1`). -/
kernel_fn fluxAK (γ : real) (U : real[4]) (a : int) : real[4] where
  spec := fluxAOf γ U a
  impl :=
    let ma := U[1 + a]
    let p := (γ - 1) * (U[3] - 1 / 2 * (U[1] * U[1] / U[0] + U[2] * U[2] / U[0]))
    let mut F := vec(ma, ma * U[1] / U[0], ma * U[2] / U[0], (U[3] + p) * (ma / U[0]))
    F[1 + a] := F[1 + a] + p
    return F
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval, ofFn1_eq_vec4Of]
    rfl

/-- The largest wave speed of Euler 2D along the axis `a`. -/
kernel_fn maxSpeedAK (γ : real) (U : real[4]) (a : int) : real where
  spec := maxSpeedAOf γ U a
  impl := return abs(U[1 + a] / U[0]) +
    sqrt(γ * ((γ - 1) * (U[3] - 1 / 2 * (U[1] * U[1] / U[0] + U[2] * U[2] / U[0]))) / U[0])
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval]
    rfl

/-- The Rusanov flux of Euler 2D along the axis `a` at the face between `l` and `r`. -/
kernel_fn faceFluxAK (γ : real) (a : int) (l r : real[4]) : real[4] where
  spec := rusanovOf (fluxAOf γ l a) (fluxAOf γ r a) l r (maxSpeedAOf γ l a) (maxSpeedAOf γ r a)
  impl := return rusanovK(fluxAK(γ, l, a), fluxAK(γ, r, a), l, r, maxSpeedAK(γ, l, a), maxSpeedAK(γ, r, a))
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval, rusanovK.correct, fluxAK.correct, maxSpeedAK.correct]

/-! ### The fragments -/

/-- The neighbours `q - 2, q - 1, q, q + 1, q + 2` of the coordinate `q` on `n` cells through the boundary
(periodic for `per = 1`, else outflow), named `qm2 … qp2` at the splice. -/
kernel_frag nbrs5 (n per q qm2 qm1 q0 qp1 qp2 : int) =>
  let qm2 := select(per == 1, (q - 2 + 2 * n) % n, min(max(q - 2, 0), n - 1))
  let qm1 := select(per == 1, (q - 1 + 2 * n) % n, min(max(q - 1, 0), n - 1))
  let q0 := select(per == 1, (q + 2 * n) % n, min(max(q, 0), n - 1))
  let qp1 := select(per == 1, (q + 1 + 2 * n) % n, min(max(q + 1, 0), n - 1))
  let qp2 := select(per == 1, (q + 2 + 2 * n) % n, min(max(q + 2, 0), n - 1))

/-- The cell `j` of a buffer of three scalars per cell, named `c` at the splice. -/
kernel_frag cell3 (j : int) (c : real[3]) [u] =>
  let c := vec(u[3 * j], u[3 * j + 1], u[3 * j + 2])

/-- The cell `(x, y)` of a buffer of four scalars per cell on a grid with `ny` cells along `y`. -/
kernel_frag cell4 (ny x y : int) (c : real[4]) [u] =>
  let c := vec(u[4 * (x * ny + y)], u[4 * (x * ny + y) + 1], u[4 * (x * ny + y) + 2], u[4 * (x * ny + y) + 3])

/-- The cells `gid - 2 … gid + 2` of Euler 1D, `a b c d e`. -/
kernel_frag loads5 (n per : int) [u] =>
  splice% nbrs5(n, per, gid, jm2, jm1, j0, jp1, jp2)
  splice% cell3(jm2, a, u)
  splice% cell3(jm1, b, u)
  splice% cell3(gid, c, u)
  splice% cell3(jp1, d, u)
  splice% cell3(jp2, e, u)

/-- The cells of the 2D stencil of `(i, j)`: `a b c d e` along `x`, `f g c k l` along `y`. -/
kernel_frag loads2 (nx ny per i j : int) [u] =>
  splice% nbrs5(nx, per, i, xm2, xm1, x0, xp1, xp2)
  splice% nbrs5(ny, per, j, ym2, ym1, y0, yp1, yp2)
  splice% cell4(ny, xm2, j, a, u)
  splice% cell4(ny, xm1, j, b, u)
  splice% cell4(ny, i, j, c, u)
  splice% cell4(ny, xp1, j, d, u)
  splice% cell4(ny, xp2, j, e, u)
  splice% cell4(ny, i, ym2, f, u)
  splice% cell4(ny, i, ym1, g, u)
  splice% cell4(ny, i, yp1, k, u)
  splice% cell4(ny, i, yp2, l, u)

/-! ### The short kernels -/

/-- The forward-Euler stage `u + τ L(u)` of Euler 1D. -/
@[kernel_body] def eulerShortK : ElemKernel (.vec 3) := kernel% (n per : int) (γ h τ : real) [u] : real[3] =>
  splice% loads5(n, per, u)
  let (_bL, bR) := facesK(a, b, c)
  let (cL, cR) := facesK(b, c, d)
  let (dL, _dR) := facesK(c, d, e)
  return c + τ * (-1 / h * (faceFluxK(γ, cR, dL) - faceFluxK(γ, bR, cL)))

/-- The second stage `(u + (v + τ L(v)))/2` of Euler 1D. -/
def heunShortK : ElemKernel (.vec 3) := kernel% (n per : int) (γ h τ : real) [u, v] : real[3] =>
  splice% cell3(gid, w, u)
  splice% loads5(n, per, v)
  let (_bL, bR) := facesK(a, b, c)
  let (cL, cR) := facesK(b, c, d)
  let (dL, _dR) := facesK(c, d, e)
  return 1 / 2 * (w + (c + τ * (-1 / h * (faceFluxK(γ, cR, dL) - faceFluxK(γ, bR, cL)))))

/-- The larger wave speed of the two face states of the cell `gid - 1` of Euler 1D. -/
def faceSpeedShortK : ElemKernel .real := kernel% (n per : int) (γ : real) [u] =>
  splice% nbrs5(n, per, gid, jm2, jm1, j0, _jp1, _jp2)
  splice% cell3(jm2, a, u)
  splice% cell3(jm1, b, u)
  splice% cell3(j0, c, u)
  let (lo, hi) := facesK(a, b, c)
  return max(maxSpeedK(γ, lo), maxSpeedK(γ, hi))

/-- The forward-Euler stage of Euler 2D. -/
def euler2ShortK : ElemKernel (.vec 4) :=
  kernel% (nx ny per : int) (γ hx hy τ : real) [u] : real[4] @[i < _nx, j < _ny] =>
  splice% loads2(nx, ny, per, i, j, u)
  let (_bL, bR) := facesK(a, b, c)
  let (cL, cR) := facesK(b, c, d)
  let (dL, _dR) := facesK(c, d, e)
  let (_gD, gR) := facesK(f, g, c)
  let (cD, cU) := facesK(g, c, k)
  let (kD, _kU) := facesK(c, k, l)
  let fx := faceFluxAK(γ, 0, cR, dL) - faceFluxAK(γ, 0, bR, cL)
  let fy := faceFluxAK(γ, 1, cU, kD) - faceFluxAK(γ, 1, gR, cD)
  return c + τ * (-1 / hx * fx + -1 / hy * fy)

/-- The second stage of Euler 2D. -/
def heun2ShortK : ElemKernel (.vec 4) :=
  kernel% (nx ny per : int) (γ hx hy τ : real) [u, v] : real[4] @[i < _nx, j < _ny] =>
  splice% cell4(ny, i, j, w, u)
  splice% loads2(nx, ny, per, i, j, v)
  let (_bL, bR) := facesK(a, b, c)
  let (cL, cR) := facesK(b, c, d)
  let (dL, _dR) := facesK(c, d, e)
  let (_gD, gR) := facesK(f, g, c)
  let (cD, cU) := facesK(g, c, k)
  let (kD, _kU) := facesK(c, k, l)
  let fx := faceFluxAK(γ, 0, cR, dL) - faceFluxAK(γ, 0, bR, cL)
  let fy := faceFluxAK(γ, 1, cU, kD) - faceFluxAK(γ, 1, gR, cD)
  return 1 / 2 * (w + (c + τ * (-1 / hx * fx + -1 / hy * fy)))

/-- The larger speed along `x` of the face states of the cell `(i - 1, j)` of Euler 2D. -/
def faceSpeedXShortK : ElemKernel .real := kernel% (nx ny per : int) (γ : real) [u] @[i < _a, j < _b] =>
  splice% nbrs5(nx, per, i, cm2, cm1, c0, _cp1, _cp2)
  splice% cell4(ny, cm2, j, a, u)
  splice% cell4(ny, cm1, j, b, u)
  splice% cell4(ny, c0, j, c, u)
  let (lo, hi) := facesK(a, b, c)
  return max(maxSpeedAK(γ, lo, 0), maxSpeedAK(γ, hi, 0))

/-- The larger speed along `y` of the face states of the cell `(i, j - 1)` of Euler 2D. -/
def faceSpeedYShortK : ElemKernel .real := kernel% (nx ny per : int) (γ : real) [u] @[i < _a, j < _b] =>
  splice% nbrs5(ny, per, j, cm2, cm1, c0, _cp1, _cp2)
  splice% cell4(ny, i, cm2, a, u)
  splice% cell4(ny, i, cm1, b, u)
  splice% cell4(ny, i, c0, c, u)
  let (lo, hi) := facesK(a, b, c)
  return max(maxSpeedAK(γ, lo, 1), maxSpeedAK(γ, hi, 1))

/-- **The value of a work item of `eulerShortK` is that of K5's `eulerMinmodK`**, in every model, by `vcgen`. -/
theorem eulerShortK_triple {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    {eposts : EStack⟨⟩} (c : Ctx R eulerShortK.sig) :
    Triple (Body.At.mk (c := c) eulerShortK.body) (fun _ => True)
      (fun v _ => v = eulerCellOf ⟨c.params, c.bufs, c.gid, c.odims⟩) eposts := by
  rw [eulerShortK.body_eq]
  vcgen
  simp only [kernel_eval, facesOf] at *
  simp only [*]
  rfl

/-! ### The K5 kernels: 1D `heunMinmodK`, and Euler 2D with its kernel functions -/

/-- K5's second stage of Euler 1D. -/
def heunMinmodK : ElemKernel (.vec 3) := kernel% (n per : int) (γ h τ : real) [u, v] : real[3] =>
  let jm2 := select(per == 1, (gid - 2 + 2 * n) % n, min(max(gid - 2, 0), n - 1))
  let jm1 := select(per == 1, (gid - 1 + 2 * n) % n, min(max(gid - 1, 0), n - 1))
  let jp1 := select(per == 1, (gid + 1 + 2 * n) % n, min(max(gid + 1, 0), n - 1))
  let jp2 := select(per == 1, (gid + 2 + 2 * n) % n, min(max(gid + 2, 0), n - 1))
  let w := vec(u[3 * gid + 0], u[3 * gid + 1], u[3 * gid + 2])
  let a := vec(v[3 * jm2], v[3 * jm2 + 1], v[3 * jm2 + 2])
  let b := vec(v[3 * jm1], v[3 * jm1 + 1], v[3 * jm1 + 2])
  let c := vec(v[3 * gid], v[3 * gid + 1], v[3 * gid + 2])
  let d := vec(v[3 * jp1], v[3 * jp1 + 1], v[3 * jp1 + 2])
  let e := vec(v[3 * jp2], v[3 * jp2 + 1], v[3 * jp2 + 2])
  let sb := minmodSlopeK(a, b, c)
  let sc := minmodSlopeK(b, c, d)
  let sd := minmodSlopeK(c, d, e)
  let bR := b + 1 / 2 * sb
  let cL := c - 1 / 2 * sc
  let cR := c + 1 / 2 * sc
  let dL := d - 1 / 2 * sd
  let fL := rusanovK(fluxK(γ, bR), fluxK(γ, cL), bR, cL, maxSpeedK(γ, bR), maxSpeedK(γ, cL))
  let fR := rusanovK(fluxK(γ, cR), fluxK(γ, dL), cR, dL, maxSpeedK(γ, cR), maxSpeedK(γ, dL))
  return 1 / 2 * (w + (c + τ * (-1 / h * (fR - fL))))

/-- K5's flux of Euler 2D along `x`. -/
kernel_fn fluxXK (γ : real) (U : real[4]) : real[4] where
  spec := fluxXOf γ U
  impl :=
    let ma := U[1]
    let p := (γ - 1) * (U[3] - 1 / 2 * (U[1] * U[1] / U[0] + U[2] * U[2] / U[0]))
    return vec(ma, ma * U[1] / U[0] + p, ma * U[2] / U[0], (U[3] + p) * (ma / U[0]))
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval, ofFn1_eq_vec4Of]
    rfl

/-- K5's flux of Euler 2D along `y`. -/
kernel_fn fluxYK (γ : real) (U : real[4]) : real[4] where
  spec := fluxYOf γ U
  impl :=
    let ma := U[2]
    let p := (γ - 1) * (U[3] - 1 / 2 * (U[1] * U[1] / U[0] + U[2] * U[2] / U[0]))
    return vec(ma, ma * U[1] / U[0], ma * U[2] / U[0] + p, (U[3] + p) * (ma / U[0]))
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval, ofFn1_eq_vec4Of]
    rfl

/-- K5's largest wave speed of Euler 2D along `x`. -/
kernel_fn maxSpeedXK (γ : real) (U : real[4]) : real where
  spec := maxSpeedAOf γ U 0
  impl := return abs(U[1] / U[0]) +
    sqrt(γ * ((γ - 1) * (U[3] - 1 / 2 * (U[1] * U[1] / U[0] + U[2] * U[2] / U[0]))) / U[0])
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval]
    rfl

/-- K5's largest wave speed of Euler 2D along `y`. -/
kernel_fn maxSpeedYK (γ : real) (U : real[4]) : real where
  spec := maxSpeedAOf γ U 1
  impl := return abs(U[2] / U[0]) +
    sqrt(γ * ((γ - 1) * (U[3] - 1 / 2 * (U[1] * U[1] / U[0] + U[2] * U[2] / U[0]))) / U[0])
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, kernel_eval]
    rfl

/-- K5's forward-Euler stage of Euler 2D (Lanyon's `eulerMinmod2K`). -/
def euler2K : ElemKernel (.vec 4) :=
  kernel% (nx ny per : int) (γ hx hy τ : real) [u] : real[4] @[i < _nx, j < _ny] =>
  let xm2 := select(per == 1, (i - 2 + 2 * nx) % nx, min(max(i - 2, 0), nx - 1))
  let xm1 := select(per == 1, (i - 1 + 2 * nx) % nx, min(max(i - 1, 0), nx - 1))
  let xp1 := select(per == 1, (i + 1 + 2 * nx) % nx, min(max(i + 1, 0), nx - 1))
  let xp2 := select(per == 1, (i + 2 + 2 * nx) % nx, min(max(i + 2, 0), nx - 1))
  let ym2 := select(per == 1, (j - 2 + 2 * ny) % ny, min(max(j - 2, 0), ny - 1))
  let ym1 := select(per == 1, (j - 1 + 2 * ny) % ny, min(max(j - 1, 0), ny - 1))
  let yp1 := select(per == 1, (j + 1 + 2 * ny) % ny, min(max(j + 1, 0), ny - 1))
  let yp2 := select(per == 1, (j + 2 + 2 * ny) % ny, min(max(j + 2, 0), ny - 1))
  let a := vec(u[4 * (xm2 * ny + j)], u[4 * (xm2 * ny + j) + 1], u[4 * (xm2 * ny + j) + 2], u[4 * (xm2 * ny + j) + 3])
  let b := vec(u[4 * (xm1 * ny + j)], u[4 * (xm1 * ny + j) + 1], u[4 * (xm1 * ny + j) + 2], u[4 * (xm1 * ny + j) + 3])
  let d := vec(u[4 * (xp1 * ny + j)], u[4 * (xp1 * ny + j) + 1], u[4 * (xp1 * ny + j) + 2], u[4 * (xp1 * ny + j) + 3])
  let e := vec(u[4 * (xp2 * ny + j)], u[4 * (xp2 * ny + j) + 1], u[4 * (xp2 * ny + j) + 2], u[4 * (xp2 * ny + j) + 3])
  let f := vec(u[4 * (i * ny + ym2)], u[4 * (i * ny + ym2) + 1], u[4 * (i * ny + ym2) + 2], u[4 * (i * ny + ym2) + 3])
  let g := vec(u[4 * (i * ny + ym1)], u[4 * (i * ny + ym1) + 1], u[4 * (i * ny + ym1) + 2], u[4 * (i * ny + ym1) + 3])
  let k := vec(u[4 * (i * ny + yp1)], u[4 * (i * ny + yp1) + 1], u[4 * (i * ny + yp1) + 2], u[4 * (i * ny + yp1) + 3])
  let l := vec(u[4 * (i * ny + yp2)], u[4 * (i * ny + yp2) + 1], u[4 * (i * ny + yp2) + 2], u[4 * (i * ny + yp2) + 3])
  let c := vec(u[4 * gid + 0], u[4 * gid + 1], u[4 * gid + 2], u[4 * gid + 3])
  let sb := minmodSlopeK(a, b, c)
  let sc := minmodSlopeK(b, c, d)
  let sd := minmodSlopeK(c, d, e)
  let sg := minmodSlopeK(f, g, c)
  let sy := minmodSlopeK(g, c, k)
  let sk := minmodSlopeK(c, k, l)
  let bR := b + 1 / 2 * sb
  let cL := c - 1 / 2 * sc
  let cR := c + 1 / 2 * sc
  let dL := d - 1 / 2 * sd
  let gR := g + 1 / 2 * sg
  let cD := c - 1 / 2 * sy
  let cU := c + 1 / 2 * sy
  let kD := k - 1 / 2 * sk
  let fxL := rusanovK(fluxXK(γ, bR), fluxXK(γ, cL), bR, cL, maxSpeedXK(γ, bR), maxSpeedXK(γ, cL))
  let fxR := rusanovK(fluxXK(γ, cR), fluxXK(γ, dL), cR, dL, maxSpeedXK(γ, cR), maxSpeedXK(γ, dL))
  let fyL := rusanovK(fluxYK(γ, gR), fluxYK(γ, cD), gR, cD, maxSpeedYK(γ, gR), maxSpeedYK(γ, cD))
  let fyR := rusanovK(fluxYK(γ, cU), fluxYK(γ, kD), cU, kD, maxSpeedYK(γ, cU), maxSpeedYK(γ, kD))
  return c + τ * (-1 / hx * (fxR - fxL) + -1 / hy * (fyR - fyL))

/-- K5's second stage of Euler 2D (Lanyon's `heunMinmod2K`). -/
def heun2K : ElemKernel (.vec 4) :=
  kernel% (nx ny per : int) (γ hx hy τ : real) [u, v] : real[4] @[i < _nx, j < _ny] =>
  let xm2 := select(per == 1, (i - 2 + 2 * nx) % nx, min(max(i - 2, 0), nx - 1))
  let xm1 := select(per == 1, (i - 1 + 2 * nx) % nx, min(max(i - 1, 0), nx - 1))
  let xp1 := select(per == 1, (i + 1 + 2 * nx) % nx, min(max(i + 1, 0), nx - 1))
  let xp2 := select(per == 1, (i + 2 + 2 * nx) % nx, min(max(i + 2, 0), nx - 1))
  let ym2 := select(per == 1, (j - 2 + 2 * ny) % ny, min(max(j - 2, 0), ny - 1))
  let ym1 := select(per == 1, (j - 1 + 2 * ny) % ny, min(max(j - 1, 0), ny - 1))
  let yp1 := select(per == 1, (j + 1 + 2 * ny) % ny, min(max(j + 1, 0), ny - 1))
  let yp2 := select(per == 1, (j + 2 + 2 * ny) % ny, min(max(j + 2, 0), ny - 1))
  let w := vec(u[4 * gid + 0], u[4 * gid + 1], u[4 * gid + 2], u[4 * gid + 3])
  let a := vec(v[4 * (xm2 * ny + j)], v[4 * (xm2 * ny + j) + 1], v[4 * (xm2 * ny + j) + 2], v[4 * (xm2 * ny + j) + 3])
  let b := vec(v[4 * (xm1 * ny + j)], v[4 * (xm1 * ny + j) + 1], v[4 * (xm1 * ny + j) + 2], v[4 * (xm1 * ny + j) + 3])
  let d := vec(v[4 * (xp1 * ny + j)], v[4 * (xp1 * ny + j) + 1], v[4 * (xp1 * ny + j) + 2], v[4 * (xp1 * ny + j) + 3])
  let e := vec(v[4 * (xp2 * ny + j)], v[4 * (xp2 * ny + j) + 1], v[4 * (xp2 * ny + j) + 2], v[4 * (xp2 * ny + j) + 3])
  let f := vec(v[4 * (i * ny + ym2)], v[4 * (i * ny + ym2) + 1], v[4 * (i * ny + ym2) + 2], v[4 * (i * ny + ym2) + 3])
  let g := vec(v[4 * (i * ny + ym1)], v[4 * (i * ny + ym1) + 1], v[4 * (i * ny + ym1) + 2], v[4 * (i * ny + ym1) + 3])
  let k := vec(v[4 * (i * ny + yp1)], v[4 * (i * ny + yp1) + 1], v[4 * (i * ny + yp1) + 2], v[4 * (i * ny + yp1) + 3])
  let l := vec(v[4 * (i * ny + yp2)], v[4 * (i * ny + yp2) + 1], v[4 * (i * ny + yp2) + 2], v[4 * (i * ny + yp2) + 3])
  let c := vec(v[4 * gid + 0], v[4 * gid + 1], v[4 * gid + 2], v[4 * gid + 3])
  let sb := minmodSlopeK(a, b, c)
  let sc := minmodSlopeK(b, c, d)
  let sd := minmodSlopeK(c, d, e)
  let sg := minmodSlopeK(f, g, c)
  let sy := minmodSlopeK(g, c, k)
  let sk := minmodSlopeK(c, k, l)
  let bR := b + 1 / 2 * sb
  let cL := c - 1 / 2 * sc
  let cR := c + 1 / 2 * sc
  let dL := d - 1 / 2 * sd
  let gR := g + 1 / 2 * sg
  let cD := c - 1 / 2 * sy
  let cU := c + 1 / 2 * sy
  let kD := k - 1 / 2 * sk
  let fxL := rusanovK(fluxXK(γ, bR), fluxXK(γ, cL), bR, cL, maxSpeedXK(γ, bR), maxSpeedXK(γ, cL))
  let fxR := rusanovK(fluxXK(γ, cR), fluxXK(γ, dL), cR, dL, maxSpeedXK(γ, cR), maxSpeedXK(γ, dL))
  let fyL := rusanovK(fluxYK(γ, gR), fluxYK(γ, cD), gR, cD, maxSpeedYK(γ, gR), maxSpeedYK(γ, cD))
  let fyR := rusanovK(fluxYK(γ, cU), fluxYK(γ, kD), cU, kD, maxSpeedYK(γ, cU), maxSpeedYK(γ, kD))
  return 1 / 2 * (w + (c + τ * (-1 / hx * (fxR - fxL) + -1 / hy * (fyR - fyL))))

/-- K5's larger speed along `x` of the face states of the cell `(i - 1, j)`. -/
def faceSpeedXK : ElemKernel .real :=
  kernel% (nx ny per : int) (γ : real) [u] @[i < _a, j < _b] =>
  let cm2 := select(per == 1, (i - 2 + 2 * nx) % nx, min(max(i - 2, 0), nx - 1))
  let cm1 := select(per == 1, (i - 1 + 2 * nx) % nx, min(max(i - 1, 0), nx - 1))
  let c0 := select(per == 1, (i + 2 * nx) % nx, min(max(i, 0), nx - 1))
  let a := vec(u[4 * (cm2 * ny + j)], u[4 * (cm2 * ny + j) + 1], u[4 * (cm2 * ny + j) + 2], u[4 * (cm2 * ny + j) + 3])
  let b := vec(u[4 * (cm1 * ny + j)], u[4 * (cm1 * ny + j) + 1], u[4 * (cm1 * ny + j) + 2], u[4 * (cm1 * ny + j) + 3])
  let c := vec(u[4 * (c0 * ny + j)], u[4 * (c0 * ny + j) + 1], u[4 * (c0 * ny + j) + 2], u[4 * (c0 * ny + j) + 3])
  let sb := minmodSlopeK(a, b, c)
  let lo := b - 1 / 2 * sb
  let hi := b + 1 / 2 * sb
  return max(maxSpeedXK(γ, lo), maxSpeedXK(γ, hi))

/-- K5's larger speed along `y` of the face states of the cell `(i, j - 1)`. -/
def faceSpeedYK : ElemKernel .real :=
  kernel% (nx ny per : int) (γ : real) [u] @[i < _a, j < _b] =>
  let cm2 := select(per == 1, (j - 2 + 2 * ny) % ny, min(max(j - 2, 0), ny - 1))
  let cm1 := select(per == 1, (j - 1 + 2 * ny) % ny, min(max(j - 1, 0), ny - 1))
  let c0 := select(per == 1, (j + 2 * ny) % ny, min(max(j, 0), ny - 1))
  let a := vec(u[4 * (i * ny + cm2)], u[4 * (i * ny + cm2) + 1], u[4 * (i * ny + cm2) + 2], u[4 * (i * ny + cm2) + 3])
  let b := vec(u[4 * (i * ny + cm1)], u[4 * (i * ny + cm1) + 1], u[4 * (i * ny + cm1) + 2], u[4 * (i * ny + cm1) + 3])
  let c := vec(u[4 * (i * ny + c0)], u[4 * (i * ny + c0) + 1], u[4 * (i * ny + c0) + 2], u[4 * (i * ny + c0) + 3])
  let sb := minmodSlopeK(a, b, c)
  let lo := b - 1 / 2 * sb
  let hi := b + 1 / 2 * sb
  return max(maxSpeedYK(γ, lo), maxSpeedYK(γ, hi))

/-! ### The comparison on the host -/

/-- A state of `n` cells of `m` scalars: the density near `1`, the momenta small, the energy near `2.5`. -/
def state (m n seed : Nat) : Array Float64 :=
  Array.ofFn fun q : Fin (m * n) =>
    let s := q.val % m
    let g := Util.g64 seed q.val
    if s = 0 then 1.0 + 0.2 * g else if s = m - 1 then 2.5 + 0.2 * g else 0.3 * g

/-- The entries of the 1D kernels that differ from K5's, on `n` cells. -/
def mismatches1 (n : Nat) (per : Int) : Nat :=
  let u := v64 (state 3 n 21)
  let v := v64 (state 3 n 22)
  let p : Env Float64 eulerMinmodK.sig.params := ((n : Int), (per, (1.4, (0.01, (0.004, ())))))
  let fp : Env Float64 faceSpeedK.sig.params := ((n : Int), (per, (1.4, ())))
  let go {τ : Ty} (k : ElemKernel τ) (prm : Env Float64 k.sig.params) (ins : Ins Float64 k.sig.bufs) (d : Nat) :=
    (k.runFlat prm ins [d]).data.toArray
  mism64 (go eulerShortK p (u, ()) n) (go eulerMinmodK p (u, ()) n) +
    mism64 (go heunShortK p (u, v, ()) n) (go heunMinmodK p (u, v, ()) n) +
    mism64 (go faceSpeedShortK fp (u, ()) (n + 2)) (go faceSpeedK fp (u, ()) (n + 2))

/-- The entries of the 2D kernels that differ from K5's, on `nx × ny` cells. -/
def mismatches2 (nx ny : Nat) (per : Int) : Nat :=
  let u := v64 (state 4 (nx * ny) 23)
  let v := v64 (state 4 (nx * ny) 24)
  let p : Env Float64 euler2K.sig.params :=
    ((nx : Int), ((ny : Int), (per, (1.4, (0.02, (0.025, (0.004, ())))))))
  let fp : Env Float64 faceSpeedXK.sig.params := ((nx : Int), ((ny : Int), (per, (1.4, ()))))
  let go {τ : Ty} (k : ElemKernel τ) (prm : Env Float64 k.sig.params) (ins : Ins Float64 k.sig.bufs)
      (d : List Nat) :=
    (k.runFlat prm ins d).data.toArray
  mism64 (go euler2ShortK p (u, ()) [nx, ny]) (go euler2K p (u, ()) [nx, ny]) +
    mism64 (go heun2ShortK p (u, v, ()) [nx, ny]) (go heun2K p (u, v, ()) [nx, ny]) +
    mism64 (go faceSpeedXShortK fp (u, ()) [nx + 2, ny]) (go faceSpeedXK fp (u, ()) [nx + 2, ny]) +
    mism64 (go faceSpeedYShortK fp (u, ()) [nx, ny + 2]) (go faceSpeedYK fp (u, ()) [nx, ny + 2])

def run : IO Unit := do
  for per in [0, 1] do
    for n in [5, 1000] do
      let m := mismatches1 n per
      check (m == 0) s!"EulerStage: 1D, n = {n}, per = {per}: {m} entries differ from K5"
    for (nx, ny) in [(5, 6), (48, 40)] do
      let m := mismatches2 nx ny per
      check (m == 0) s!"EulerStage: 2D, {nx} × {ny}, per = {per}: {m} entries differ from K5"

#eval run

end NumLean.Tests.KernelLang.EulerStage
