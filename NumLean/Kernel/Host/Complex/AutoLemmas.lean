/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.ComplexLoopsLemmas
public import NumLean.Kernel.Host.Complex.Auto
public import NumLean.Kernel.Host.Complex.RingLemmas
public import NumLean.Kernel.Host.DispatchLemmas

/-!
# `TensorRingOps` of a complex scalar on the host, by size: the laws

In the namespace `Host.Cx.Lemmas`:

* `tensorRingOpsAuto32_eq_generic`, `tensorRingOpsAuto64_eq_generic`: **the two structures by size are NumLean's
  generic instance**: the dispatch changes no bit, because both of its branches are the generic instance
  (`Host.Cx.Lemmas.tensorRingOps32_eq_generic`, `tensorRingOps64_eq_generic`: the compiled kernels are lawful;
  `Host.Lemmas.tensorRingOpsDispatch_self`);
* `lawfulTensorRingOpsAuto32`, `lawfulTensorRingOpsAuto64`: every law of `LawfulTensorRingOps`;
* `lawfulRoundingComplexTensorRingOpsAuto32`, `lawfulRoundingComplexTensorRingOpsAuto64`: the rounding laws
  `LawfulRoundingComplexTensorRingOps`.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Cx.Lemmas

open NumLean.Tensor

/-- **`Host.Cx.tensorRingOpsAuto32` is NumLean's generic instance** at `Complex32` (the present instance of
`Complex32`): the dispatch by size changes no bit. -/
theorem tensorRingOpsAuto32_eq_generic :
    tensorRingOpsAuto32 = (instTensorRingOpsOfArrayType : TensorRingOps (Buffer Complex32) Complex32) := by
  unfold tensorRingOpsAuto32
  rw [tensorRingOps32_eq_generic, NumLean.Lemmas.loopsC32_eq]
  exact Host.Lemmas.tensorRingOpsDispatch_self _ _

/-- **`Host.Cx.tensorRingOpsAuto64` is NumLean's generic instance** at `Complex64`: the dispatch by size changes
no bit. -/
theorem tensorRingOpsAuto64_eq_generic :
    tensorRingOpsAuto64 = (instTensorRingOpsOfArrayType : TensorRingOps (Buffer Complex64) Complex64) := by
  unfold tensorRingOpsAuto64
  rw [tensorRingOps64_eq_generic, NumLean.Lemmas.loopsC64_eq]
  exact Host.Lemmas.tensorRingOpsDispatch_self _ _

/-- **Every law of `LawfulTensorRingOps` for the structure by size on `Complex32`.** -/
theorem lawfulTensorRingOpsAuto32 :
    @LawfulTensorRingOps (Buffer Complex32) Complex32 _ _ _ _ tensorRingOpsAuto32 :=
  tensorRingOpsAuto32_eq_generic ▸ TensorRingOps.Internal.lawfulOfArrayType

/-- **Every law of `LawfulTensorRingOps` for the structure by size on `Complex64`.** -/
theorem lawfulTensorRingOpsAuto64 :
    @LawfulTensorRingOps (Buffer Complex64) Complex64 _ _ _ _ tensorRingOpsAuto64 :=
  tensorRingOpsAuto64_eq_generic ▸ TensorRingOps.Internal.lawfulOfArrayType

/-- **The rounding laws of the structure by size on `Complex32`.** -/
theorem lawfulRoundingComplexTensorRingOpsAuto32 :
    @LawfulRoundingComplexTensorRingOps (Buffer Complex32) Complex32 Float32 _ _ _ _ _ tensorRingOpsAuto32 :=
  tensorRingOpsAuto32_eq_generic ▸ ArrayType.lawfulRoundingComplexTensorRingOps

/-- **The rounding laws of the structure by size on `Complex64`.** -/
theorem lawfulRoundingComplexTensorRingOpsAuto64 :
    @LawfulRoundingComplexTensorRingOps (Buffer Complex64) Complex64 Float64 _ _ _ _ _ tensorRingOpsAuto64 :=
  tensorRingOpsAuto64_eq_generic ▸ ArrayType.lawfulRoundingComplexTensorRingOps

end NumLean.KernelLang.Host.Cx.Lemmas
