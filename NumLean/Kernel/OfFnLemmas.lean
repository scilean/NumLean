/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.OfFn
public import NumLean.Kernel.Run.ElemKernelLemmas

/-!
# `Tensor.ofFnK` is `Tensor.ofFn`

`Tensor.Lemmas.ofFnK_eq`: the launch of a kernel that computes `f` is the tensor `Tensor.ofFn f`, in every model
and through every instance of `KernelOps`.
-/

@[expose] public section

namespace NumLean.Tensor

open NumLean.KernelLang

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh]

variable {X : Type} {Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX]
  [ke : KernelElem X R]

/-- **`Tensor.ofFnK f` is `Tensor.ofFn f`.** -/
theorem Lemmas.ofFnK_eq [KernelOps R] (f : J → X) (c : OfFnKernel R f) : ofFnK f c = ofFn f := by
  ext j
  rw [Lemmas.getElem_ofFn, ← c.evalAt_eq j]
  exact ke.getElem_run c.kernel c.params c.ins J c.object c.object_eq j

/-- An entry of `Tensor.ofFnK f`. -/
@[simp] theorem Lemmas.getElem_ofFnK [KernelOps R] (f : J → X) (c : OfFnKernel R f) (j : J) :
    (ofFnK f c)[j] = f j := by
  rw [Lemmas.ofFnK_eq, Lemmas.getElem_ofFn]

end NumLean.Tensor
