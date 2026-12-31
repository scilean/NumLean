/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.CopyAuto

/-!
# `TensorType` of the host: it is the generic instance

`Host.Lemmas.tensorTypeAuto32_eq`, `tensorTypeAuto64_eq`: the data movement of `Float32` and `Float64` of the host
is the instance of the scalar (the generic `TensorType`), whatever the threshold of the tuning table: `copySlice`
by the dispatch is NumLean's loop (`Host.Lemmas.copySliceAuto_eq`). The `@[csimp]` theorems of
`Kernel/Host/CsimpSwaps.lean` rest on them.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

/-- The data movement of `Float32` of the host is the instance of `Float32` (the generic instance). -/
theorem Lemmas.tensorTypeAuto32_eq : tensorTypeAuto32 = instTensorTypeBufferFloat32 := by
  unfold tensorTypeAuto32
  show _ = Internal.instTensorTypeKs
  simp only [Loops32.copySlice_eq, Loops32.copySliceSelf_eq, Loops32.swapSliceSelf_eq]
  unfold Internal.instTensorTypeKs
  congr
  funext r m n shape src srcMap dst dstMap hdst
  exact Lemmas.copySliceAuto_eq _ src srcMap dst dstMap hdst

/-- The data movement of `Float64` of the host is the instance of `Float64` (the generic instance). -/
theorem Lemmas.tensorTypeAuto64_eq : tensorTypeAuto64 = instTensorTypeBufferFloat64 := by
  unfold tensorTypeAuto64
  show _ = Internal.instTensorTypeKs
  simp only [Loops64.copySlice_eq, Loops64.copySliceSelf_eq, Loops64.swapSliceSelf_eq]
  unfold Internal.instTensorTypeKs
  congr
  funext r m n shape src srcMap dst dstMap hdst
  exact Lemmas.copySliceAuto_eq _ src srcMap dst dstMap hdst

/-- The data movement of `Complex32` of the host is the instance of `Complex32` (the generic instance). -/
theorem Lemmas.Cx.tensorTypeAuto32_eq : Cx.tensorTypeAuto32 = instTensorTypeBufferComplex32 := by
  unfold Cx.tensorTypeAuto32
  show _ = Internal.instTensorTypeKs
  simp only [LoopsC32.copySlice_eq, LoopsC32.copySliceSelf_eq, LoopsC32.swapSliceSelf_eq]
  rfl

/-- The data movement of `Complex64` of the host is the instance of `Complex64` (the generic instance). -/
theorem Lemmas.Cx.tensorTypeAuto64_eq : Cx.tensorTypeAuto64 = instTensorTypeBufferComplex64 := by
  unfold Cx.tensorTypeAuto64
  show _ = Internal.instTensorTypeKs
  simp only [LoopsC64.copySlice_eq, LoopsC64.copySliceSelf_eq, LoopsC64.swapSliceSelf_eq]
  rfl

end NumLean.KernelLang.Host
