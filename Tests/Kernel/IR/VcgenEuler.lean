/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Kernel.IR.VcgenEulerFns

/-!
# `vcgen` on the kernels of an Euler 1D stage

The values of the two kernels of `VcgenEulerFns.lean`, in every model, by `vcgen` and the evaluation lemmas
(`kernel_eval`): what is left after them is an equation between two terms of the model, closed by `rfl` or `simp`.

* `faceSpeedK`: the larger wave speed of the two face states of the cell `gid - 1` (K5's `faceSpeedMinmodK`);
* `eulerMinmodK`: the forward-Euler stage of one cell (K5's `eulerCell` at the minmod reconstruction).

A proof: `rw [k.body_eq]; vcgen; simp only [kernel_eval] at *; simp only [*]; rfl`.

* `k.body_eq` (the attribute `kernel_body`) is the body with the signature `k.sig`, as in the context
  `c : Ctx R k.sig`;
* `vcgen` names the value of each `let` and each call: a hypothesis `x✝ = Expr.eval c (…) e` per local, `e` the
  IR (printed in the kernel notation). A call is taken by the specification of the kernel function
  (`KFun.Lemmas.spec_impl₃`, …);
* `simp only [kernel_eval] at *` evaluates them: the operations of the model, `if` for `select`, a call as the
  specification at its arguments (`maxSpeedK.spec_apply`, declared by `kernel_fn`);
* `simp only [*]` puts them in the value, and `rfl` unfolds the target (`faceSpeedOf`, `eulerCellOf`).

The measurements are in `docs/design/kernel-vcgen.md`.
-/

@[expose] public section

open Std.WP Lean.Order
open NumLean NumLean.KernelLang NumLean.Tensor

set_option experimental.vcgen true

namespace NumLean.Tests.KernelLang.VcgenEuler

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {eposts : EStack⟨⟩}

/-- The cell `j` of a buffer of reals with three scalars per cell. -/
noncomputable def cellAt (B : BufView R .real) (j : Int) : SmallTensor R h(3) :=
  SmallTensor.ofFn1 ![B.read (3 * j), B.read (3 * j + 1), B.read (3 * j + 2)]

/-- The neighbour `g + d` of the kernels: periodic for `per = 1`, else outflow. -/
def nbr (n per g d : Int) : Int :=
  if per = 1 then (g + d + 2 * n).tmod n else min (max (g + d) 0) (n - 1)

/-- The value of a work item of `faceSpeedK`. -/
noncomputable def faceSpeedOf (C : Ctx R faceSpeedK.sig) : R :=
  let n := C.params.1
  let per := C.params.2.1
  let γ := C.params.2.2.1
  let B := C.bufs.1
  let a := cellAt B (nbr n per C.gid (-2))
  let b := cellAt B (nbr n per C.gid (-1))
  let c := cellAt B (nbr n per C.gid 0)
  let sb := minmodSlopeOf a b c
  ROps.max (maxSpeedOf γ (b - (1 / 2 : R) • sb)) (maxSpeedOf γ (b + (1 / 2 : R) • sb))

/-- The value of a work item of `eulerMinmodK`. -/
noncomputable def eulerCellOf (C : Ctx R eulerMinmodK.sig) : SmallTensor R h(3) :=
  let n := C.params.1
  let per := C.params.2.1
  let γ := C.params.2.2.1
  let h := C.params.2.2.2.1
  let τ := C.params.2.2.2.2.1
  let B := C.bufs.1
  let a := cellAt B (nbr n per C.gid (-2))
  let b := cellAt B (nbr n per C.gid (-1))
  let c := cellAt B C.gid
  let d := cellAt B (nbr n per C.gid 1)
  let e := cellAt B (nbr n per C.gid 2)
  let sb := minmodSlopeOf a b c
  let sc := minmodSlopeOf b c d
  let sd := minmodSlopeOf c d e
  let bR := b + (1 / 2 : R) • sb
  let cL := c - (1 / 2 : R) • sc
  let cR := c + (1 / 2 : R) • sc
  let dL := d - (1 / 2 : R) • sd
  let fL := rusanovOf (fluxOf γ bR) (fluxOf γ cL) bR cL (maxSpeedOf γ bR) (maxSpeedOf γ cL)
  let fR := rusanovOf (fluxOf γ cR) (fluxOf γ dL) cR dL (maxSpeedOf γ cR) (maxSpeedOf γ dL)
  c + τ • ((-1 / h) • (fR - fL))

/-- The value of a work item of `faceSpeedK`, in every model. -/
theorem faceSpeedK_triple (c : Ctx R faceSpeedK.sig) :
    Triple (Body.At.mk (c := c) faceSpeedK.body) (fun _ => True) (fun v _ => v = faceSpeedOf c) eposts := by
  rw [faceSpeedK.body_eq]
  vcgen
  simp only [kernel_eval] at *
  simp only [*]
  rfl

/-- The value of a work item of `eulerMinmodK`, in every model. -/
theorem eulerMinmodK_triple (c : Ctx R eulerMinmodK.sig) :
    Triple (Body.At.mk (c := c) eulerMinmodK.body) (fun _ => True) (fun v _ => v = eulerCellOf c) eposts := by
  rw [eulerMinmodK.body_eq]
  vcgen
  simp only [kernel_eval] at *
  simp only [*]
  rfl

/-- The output element of a work item of `faceSpeedK`, in every model. -/
theorem faceSpeedK_evalAt (params : Env R faceSpeedK.sig.params) (bufs : Bufs R faceSpeedK.sig.bufs) (i : Nat)
    (odims : List Nat) :
    faceSpeedK.evalAt params bufs i odims = faceSpeedOf ⟨params, bufs, i, odims⟩ :=
  ElemKernel.Lemmas.evalAt_of_triple (eposts := ⟨⟩) faceSpeedK params bufs i odims (faceSpeedK_triple _)

/-- The output element of a work item of `eulerMinmodK`, in every model. -/
theorem eulerMinmodK_evalAt (params : Env R eulerMinmodK.sig.params) (bufs : Bufs R eulerMinmodK.sig.bufs)
    (i : Nat) (odims : List Nat) :
    eulerMinmodK.evalAt params bufs i odims = eulerCellOf ⟨params, bufs, i, odims⟩ :=
  ElemKernel.Lemmas.evalAt_of_triple (eposts := ⟨⟩) eulerMinmodK params bufs i odims (eulerMinmodK_triple _)

/--
info: 'NumLean.Tests.KernelLang.VcgenEuler.eulerMinmodK_evalAt' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms eulerMinmodK_evalAt

end NumLean.Tests.KernelLang.VcgenEuler
