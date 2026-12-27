/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.TensorAlgebra
public import NumLean.Interface.Host.TensorScatter
public import NumLean.Interface.Host.TensorType
public import NumLean.Scalar.Complex32
public import NumLean.Scalar.Complex32.Storage
public import NumLean.Scalar.Complex64
public import NumLean.Scalar.Complex64.Storage
public import NumLean.Scalar.Float32.Storage
public import NumLean.Scalar.Float64.Storage

/-!
# The named instances of the float scalars, whose code is replaced

Instances of the `Interface/` classes at the float scalars that **are** the generic structures of `ArrayType`
(NumLean's loops), under names of their own. The generic `TensorRingOps` is a definition, not an instance
(`Host/TensorAlgebra.lean`), so the complex scalars have this one instance; the generic `TensorType` and
`TensorScatterAddOps` are low-priority instances, to which the named ones here unfold:

* `TensorRingOps (Buffer K) K` of the complex scalars: `instTensorRingOpsBufferComplex64`,
  `instTensorRingOpsBufferComplex32` (`instTensorRingOpsOfArrayType`);
* `TensorType (Buffer K)`: `instTensorTypeBufferFloat32`, `…Float64`, `…Complex32`, `…Complex64`
  (`Internal.instTensorTypeKs`);
* `TensorScatterAddOps (Buffer K) K` of `K = Float32, Float64, Complex32, Complex64`:
  `instTensorScatterAddOpsBufferFloat32`, …, and their exact laws `instLawfulTensorScatterAddOpsBufferFloat32`, …
  (`LawfulTensorScatterAddOps`: the additions into one destination in the order of the indices).

**The names exist so that the code that runs can be replaced**: a program that imports `Kernel/Host/CsimpSwaps.lean`
(every program that imports `NumLean`) runs the dispatches of the host in their place (`@[csimp]`, the theorems
`Lemmas.<instance>_eq_code` there): NumLean's loops for small calls, the compiled kernels otherwise. Each dispatch
is equal to the generic instance, so nothing changes for the logic and no bit of a result changes. (The real
`TensorRingOps` of `Float32` and `Float64` is not here: its dispatch is not equal to the generic loops, so it is
itself the instance, `Kernel/Host/Auto.lean`.) Float-backed storage has no exact lawful `TensorRingOps`, only the
rounding-error laws (`Rounding/Instances.lean`). There are no theorems here.
-/

@[expose] public section

namespace NumLean

/-! ### The tensor algebra of the complex scalars -/

/-- The tensor algebra of `Complex64` tensors: the generic loops (`instTensorRingOpsOfArrayType`), named. The one
instance of `TensorRingOps (Buffer Complex64) Complex64`. -/
instance instTensorRingOpsBufferComplex64 : TensorRingOps (Buffer Complex64) Complex64 :=
  instTensorRingOpsOfArrayType

/-- The tensor algebra of `Complex32` tensors: the generic loops (`instTensorRingOpsOfArrayType`), named. The one
instance of `TensorRingOps (Buffer Complex32) Complex32`. -/
instance instTensorRingOpsBufferComplex32 : TensorRingOps (Buffer Complex32) Complex32 :=
  instTensorRingOpsOfArrayType

/-! ### The data movement -/

/-- The data movement of `Float32` tensors: the generic instance, named. -/
instance instTensorTypeBufferFloat32 : TensorType (Buffer Float32) := Internal.instTensorTypeKs

/-- The data movement of `Float64` tensors: the generic instance, named. -/
instance instTensorTypeBufferFloat64 : TensorType (Buffer Float64) := Internal.instTensorTypeKs

/-- The data movement of `Complex32` tensors: the generic instance, named. -/
instance instTensorTypeBufferComplex32 : TensorType (Buffer Complex32) := Internal.instTensorTypeKs

/-- The data movement of `Complex64` tensors: the generic instance, named. -/
instance instTensorTypeBufferComplex64 : TensorType (Buffer Complex64) := Internal.instTensorTypeKs

/-! ### The ordered scatter-add -/

/-- The ordered scatter-add of `Float32` tensors: the generic instance, named. -/
instance instTensorScatterAddOpsBufferFloat32 : TensorScatterAddOps (Buffer Float32) Float32 :=
  instTensorScatterAddOpsOfArrayType

/-- The ordered scatter-add of `Float64` tensors: the generic instance, named. -/
instance instTensorScatterAddOpsBufferFloat64 : TensorScatterAddOps (Buffer Float64) Float64 :=
  instTensorScatterAddOpsOfArrayType

/-- The ordered scatter-add of `Complex32` tensors: the generic instance, named. -/
instance instTensorScatterAddOpsBufferComplex32 : TensorScatterAddOps (Buffer Complex32) Complex32 :=
  instTensorScatterAddOpsOfArrayType

/-- The ordered scatter-add of `Complex64` tensors: the generic instance, named. -/
instance instTensorScatterAddOpsBufferComplex64 : TensorScatterAddOps (Buffer Complex64) Complex64 :=
  instTensorScatterAddOpsOfArrayType

/-- The exact law of the ordered scatter-add of `Float32`. -/
instance instLawfulTensorScatterAddOpsBufferFloat32 : LawfulTensorScatterAddOps (Buffer Float32) Float32 where
  toVector_tensorScatterAdd := ArrayType.toVector_tensorScatterAdd

/-- The exact law of the ordered scatter-add of `Float64`. -/
instance instLawfulTensorScatterAddOpsBufferFloat64 : LawfulTensorScatterAddOps (Buffer Float64) Float64 where
  toVector_tensorScatterAdd := ArrayType.toVector_tensorScatterAdd

/-- The exact law of the ordered scatter-add of `Complex32`. -/
instance instLawfulTensorScatterAddOpsBufferComplex32 : LawfulTensorScatterAddOps (Buffer Complex32) Complex32 where
  toVector_tensorScatterAdd := ArrayType.toVector_tensorScatterAdd

/-- The exact law of the ordered scatter-add of `Complex64`. -/
instance instLawfulTensorScatterAddOpsBufferComplex64 : LawfulTensorScatterAddOps (Buffer Complex64) Complex64 where
  toVector_tensorScatterAdd := ArrayType.toVector_tensorScatterAdd

end NumLean
