/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.ScatterAdd

/-!
# The ordered scatter-add of the host: the theorems

* **`Host.Lemmas.scatterAddAuto_eq`: the dispatch is NumLean's generic loop** (`ArrayType.tensorScatterAdd`),
  whatever the threshold and the backend: the launch has the exact result (`Ops.Lemmas.toVector_scatterAdd`);
* `Host.Lemmas.tensorScatterAddOpsAuto32_eq`, `tensorScatterAddOpsAuto64_eq`: the structures of the host are the
  instances `instTensorScatterAddOpsBufferFloat32`, `instTensorScatterAddOpsBufferFloat64` (the generic instance,
  named; `Interface/Host/Float.lean`).
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor KernelLang.Ops

variable {q : Rank} {shape : Shape q}

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The ordered scatter-add of the host is NumLean's generic loop**: every branch of the dispatch has the exact
result. -/
theorem Lemmas.scatterAddAuto_eq (thr : Nat) {m n : Nat} (src : R^[n]) (srcMap : Layout shape h(n)) (dst : R^[m])
    (dstMap : Layout shape h(m)) {worth : Nat → Bool} :
    scatterAddAuto thr src srcMap dst dstMap worth = ArrayType.tensorScatterAdd src srcMap dst dstMap := by
  unfold scatterAddAuto scatterAddLarge
  split
  · rfl
  · split
    · induction Par.many () using Trunc.ind with
      | _ many => simp only [Trunc.lift_mk, Lemmas.scatterAddWith_eq_loop, ite_self]
    · rfl

/-- The ordered scatter-add of `Float32` of the host is the instance of `Float32` (the generic instance). -/
theorem Lemmas.tensorScatterAddOpsAuto32_eq :
    tensorScatterAddOpsAuto32 = instTensorScatterAddOpsBufferFloat32 := by
  unfold tensorScatterAddOpsAuto32
  rw [Loops32.scatterAdd_eq]
  congr
  funext r m n shape src srcMap dst dstMap
  exact Lemmas.scatterAddAuto_eq _ src srcMap dst dstMap

/-- The ordered scatter-add of `Float64` of the host is the instance of `Float64` (the generic instance). -/
theorem Lemmas.tensorScatterAddOpsAuto64_eq :
    tensorScatterAddOpsAuto64 = instTensorScatterAddOpsBufferFloat64 := by
  unfold tensorScatterAddOpsAuto64
  rw [Loops64.scatterAdd_eq]
  congr
  funext r m n shape src srcMap dst dstMap
  exact Lemmas.scatterAddAuto_eq _ src srcMap dst dstMap

end NumLean.KernelLang.Host
