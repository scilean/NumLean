/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Internal.ElemSplit

/-!
# A per-element kernel with several outputs: lemmas

* `ElemKernel.Lemmas.evalGroup_toKernelSplit` (proved in `IR/Internal/ElemSplit.lean`): the group `g` of
  `k.toKernelSplit` issues `k.splitStores params bufs gdims g`, the stores of the statements of the body and then
  the component `c` of the element `k.evalAt params bufs g gdims` at the position `g` of the output `c`;
* `Var.Lemmas.idx_ofReplicate`, `idx_inr`: the indices of the outputs of the kernel.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {m : Nat}

/-- The variable `c` of `m` in front has the index `c`. -/
theorem Var.Lemmas.idx_ofReplicate {τ : Ty} (Γ : List Ty) (m : Nat) (c : Fin m) :
    (Var.ofReplicate (τ := τ) Γ m c).idx = c.val :=
  Var.Internal.idx_ofReplicate Γ m c

/-- A variable of the second of two lists has its index shifted by the length of the first. -/
theorem Var.Lemmas.idx_inr (Γ : List Ty) {Δ : List Ty} {τ : Ty} (v : Var Δ τ) :
    (Var.inr Γ v).idx = Γ.length + v.idx :=
  Var.Internal.idx_inr Γ v

/-- **What a group of the kernel of a per-element kernel with several outputs stores**: the stores of the
statements of the body, and the components of the element of the work item at its position, one per output. -/
theorem ElemKernel.Lemmas.evalGroup_toKernelSplit (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (g : Nat) :
    k.toKernelSplit.evalGroup params bufs gdims g = k.splitStores params bufs gdims g :=
  ElemKernel.Internal.evalGroup_toKernelSplit k params bufs gdims g

end NumLean.KernelLang
