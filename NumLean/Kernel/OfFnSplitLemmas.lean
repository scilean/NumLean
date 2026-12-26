/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.OfFnSplit
public import NumLean.Kernel.Run.ElemSplitLemmas
public import NumLean.Kernel.Run.ElemKernelLemmas

/-!
# `Tensor.ofFnK₂`, `Tensor.ofFnK₃` are the `Tensor.ofFn`s of the components

`Tensor.Lemmas.ofFnK₂_eq`, `ofFnK₃_eq`: the outputs of the launch are `Tensor.ofFn` of the components of `f`, in every model and
through every instance of `KernelOps`; `getElem_ofFnK₂_fst`, … are their entries.
-/

@[expose] public section

namespace NumLean.KernelLang.Lemmas

open NumLean.Tensor

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The components of `vec₂`. -/
theorem getElem_vec₂ (p : R × R) (k : Fin 2) : (vec₂ p)[k] = if k.val = 0 then p.1 else p.2 := by
  unfold vec₂
  exact SmallTensor.Lemmas.getElem_ofFn1 _ k.val k.isLt

/-- The components of `vec₃`. -/
theorem getElem_vec₃ (p : R × R × R) (k : Fin 3) :
    (vec₃ p)[k] = if k.val = 0 then p.1 else if k.val = 1 then p.2.1 else p.2.2 := by
  unfold vec₃
  exact SmallTensor.Lemmas.getElem_ofFn1 _ k.val k.isLt

end NumLean.KernelLang.Lemmas

namespace NumLean.Tensor.Lemmas

open NumLean.KernelLang

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q}
  [TensorIndexType J nJ q sh]

/-- **An entry of an output of a launch with several outputs**: the component `c` of the element of the work item `j`. -/
theorem getElem_splitOut {m : Nat} (k : ElemKernel (.vec m)) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (c : Nat) (hc : c < m) (K : Kernel) (hK : K = k.toKernelSplit) (j : J) :
    (splitOut (J := J) (k.runSplit params ins sh.toList K hK) c hc)[j]
      = (k.evalAt params (Ins.views k.sig.bufs ins) (IndexType.toFin j).val sh.toList)[(⟨c, hc⟩ : Fin m)] := by
  unfold splitOut
  rw [getElem_reindex]
  exact ElemKernel.Lemmas.getElem_runSplit k params ins sh.toList (K := K) (hK := hK) _ _

/-- The first output of `ofFnK₂`. -/
@[simp] theorem getElem_ofFnK₂_fst (f : J → R × R) (c : SplitKernel R 2 (fun j => vec₂ (f j))) (j : J) :
    (ofFnK₂ f c).1[j] = (f j).1 := by
  unfold ofFnK₂
  rw [getElem_splitOut]
  have h := congrArg (fun v : SmallTensor R h(2) => v[(⟨0, by decide⟩ : Fin 2)]) (c.toOfFn.evalAt_eq j)
  rw [KernelLang.Lemmas.getElem_vec₂] at h
  simpa [KernelElem.toX] using h

/-- The second output of `ofFnK₂`. -/
@[simp] theorem getElem_ofFnK₂_snd (f : J → R × R) (c : SplitKernel R 2 (fun j => vec₂ (f j))) (j : J) :
    (ofFnK₂ f c).2[j] = (f j).2 := by
  unfold ofFnK₂
  rw [getElem_splitOut]
  have h := congrArg (fun v : SmallTensor R h(2) => v[(⟨1, by decide⟩ : Fin 2)]) (c.toOfFn.evalAt_eq j)
  rw [KernelLang.Lemmas.getElem_vec₂] at h
  simpa [KernelElem.toX] using h

/-- **`Tensor.ofFnK₂ f` is the pair of the `Tensor.ofFn`s of the components.** -/
theorem ofFnK₂_eq (f : J → R × R) (c : SplitKernel R 2 (fun j => vec₂ (f j))) :
    ofFnK₂ f c = (ofFn fun j => (f j).1, ofFn fun j => (f j).2) :=
  Prod.ext (ext fun j => by simp) (ext fun j => by simp)

/-- The first output of `ofFnK₃`. -/
@[simp] theorem getElem_ofFnK₃_fst (f : J → R × R × R) (c : SplitKernel R 3 (fun j => vec₃ (f j))) (j : J) :
    (ofFnK₃ f c).1[j] = (f j).1 := by
  unfold ofFnK₃
  rw [getElem_splitOut]
  have h := congrArg (fun v : SmallTensor R h(3) => v[(⟨0, by decide⟩ : Fin 3)]) (c.toOfFn.evalAt_eq j)
  rw [KernelLang.Lemmas.getElem_vec₃] at h
  simpa [KernelElem.toX] using h

/-- The second output of `ofFnK₃`. -/
@[simp] theorem getElem_ofFnK₃_snd (f : J → R × R × R) (c : SplitKernel R 3 (fun j => vec₃ (f j))) (j : J) :
    (ofFnK₃ f c).2.1[j] = (f j).2.1 := by
  unfold ofFnK₃
  rw [getElem_splitOut]
  have h := congrArg (fun v : SmallTensor R h(3) => v[(⟨1, by decide⟩ : Fin 3)]) (c.toOfFn.evalAt_eq j)
  rw [KernelLang.Lemmas.getElem_vec₃] at h
  simpa [KernelElem.toX] using h

/-- The third output of `ofFnK₃`. -/
@[simp] theorem getElem_ofFnK₃_thd (f : J → R × R × R) (c : SplitKernel R 3 (fun j => vec₃ (f j))) (j : J) :
    (ofFnK₃ f c).2.2[j] = (f j).2.2 := by
  unfold ofFnK₃
  rw [getElem_splitOut]
  have h := congrArg (fun v : SmallTensor R h(3) => v[(⟨2, by decide⟩ : Fin 3)]) (c.toOfFn.evalAt_eq j)
  rw [KernelLang.Lemmas.getElem_vec₃] at h
  simpa [KernelElem.toX] using h

/-- **`Tensor.ofFnK₃ f` is the triple of the `Tensor.ofFn`s of the components.** -/
theorem ofFnK₃_eq (f : J → R × R × R) (c : SplitKernel R 3 (fun j => vec₃ (f j))) :
    ofFnK₃ f c = (ofFn fun j => (f j).1, ofFn fun j => (f j).2.1, ofFn fun j => (f j).2.2) :=
  Prod.ext (ext fun j => by simp) (Prod.ext (ext fun j => by simp) (ext fun j => by simp))

end NumLean.Tensor.Lemmas
