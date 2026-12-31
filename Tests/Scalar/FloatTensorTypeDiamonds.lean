/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean

@[expose] public section

/-!
Diamond tests for the data movement of the real float scalars.

The instances `TensorType (Buffer Float32)` and `TensorType (Buffer Float64)` are the generic instance under a name
(`Interface/Host/Float.lean`), below the kernel language, so every module sees the same one; their code is
the dispatch of the host (`KernelLang.Host.tensorTypeAuto32`, `…64`), attached by `@[csimp]` and equal to them
(`KernelLang.Host.Lemmas.tensorTypeAuto32_eq`). Here: instance search finds the named instance, which is the generic
one at `with_reducible_and_instances rfl`, and the parent of the model is the instance.
-/

namespace NumLean.Tests.FloatTensorTypeDiamonds

open NumLean

example : (inferInstance : TensorType (Buffer Float64)) = instTensorTypeBufferFloat64 := by
  with_reducible rfl
example : (inferInstance : TensorType (Buffer Float32)) = instTensorTypeBufferFloat32 := by
  with_reducible rfl
example : (inferInstance : TensorType (Buffer Float64)) = Internal.instTensorTypeKs := by
  with_reducible_and_instances rfl
example : (inferInstance : TensorType (Buffer Float32)) = Internal.instTensorTypeKs := by
  with_reducible_and_instances rfl

example : (inferInstance : TensorType (Buffer Complex64)) = instTensorTypeBufferComplex64 := by
  with_reducible rfl
example : (inferInstance : TensorType (Buffer Complex32)) = instTensorTypeBufferComplex32 := by
  with_reducible rfl
example : (inferInstance : TensorType (Buffer Complex64)) = Internal.instTensorTypeKs := by
  with_reducible_and_instances rfl
example : (inferInstance : TensorType (Buffer Complex32)) = Internal.instTensorTypeKs := by
  with_reducible_and_instances rfl
example : (ComplexModelOps.toTensorType (K := Complex64) : TensorType (Buffer Complex64)) = instTensorTypeBufferComplex64 := by
  with_reducible_and_instances rfl
example : (ComplexModelOps.toTensorType (K := Complex32) : TensorType (Buffer Complex32)) = instTensorTypeBufferComplex32 := by
  with_reducible_and_instances rfl

/-- The parent of the model is the instance. -/
example : (RealModelOps.toTensorType (R := Float64) : TensorType (Buffer Float64)) = instTensorTypeBufferFloat64 := by
  with_reducible_and_instances rfl
example : (RealModelOps.toTensorType (R := Float32) : TensorType (Buffer Float32)) = instTensorTypeBufferFloat32 := by
  with_reducible_and_instances rfl

/-- The code of the instance is the dispatch of the host, which is equal to it. -/
example : KernelLang.Host.tensorTypeAuto64 = (inferInstance : TensorType (Buffer Float64)) :=
  KernelLang.Host.Lemmas.tensorTypeAuto64_eq
example : KernelLang.Host.tensorTypeAuto32 = (inferInstance : TensorType (Buffer Float32)) :=
  KernelLang.Host.Lemmas.tensorTypeAuto32_eq

end NumLean.Tests.FloatTensorTypeDiamonds
