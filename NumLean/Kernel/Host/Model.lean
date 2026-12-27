/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Auto
public import NumLean.Kernel.Host.CsimpSwaps
public import NumLean.Kernel.Host.Jit.KernelOps
public import NumLean.Kernel.Model
public import NumLean.Kernel.ModelLemmas

/-!
# The scalar models of the host: the float scalars, `ℝ` and `ℂ`

The instances of `RealModelOps` and `ComplexModelOps` (`Kernel/Model.lean`):

* `RealModelOps Float64 (Buffer Float64)` and `RealModelOps Float32 (Buffer Float32)`;
* `ComplexModelOps Float64 Complex64 (Buffer Complex64)` and `ComplexModelOps Float32 Complex32 (Buffer Complex32)`;
* `RealModelOps ℝ (Array ℝ)` and `ComplexModelOps ℝ ℂ (Array ℂ)`, with their laws.

Every parent is the standalone instance.

**The backend** (`toKernelOps`) is the host's, `Jit.instKernelOpsHost`, at the three real scalars: what `KernelOps` finds at each of them
(`Tests/Scalar/ModelKernelOps.lean`).

**The tensor algebra of `Float64` and `Float32`** (the parent
`TensorRingOps`) is `KernelLang.Host.tensorRingOpsAuto64` and `tensorRingOpsAuto32` (`Kernel/Host/Auto.lean`,
where the two are made instances): NumLean's generic loops for small operands and for the layouts that the
compiled kernels serve badly, the compiled kernels otherwise (under the interpreter of Lean too, `#eval`). On
floats the tensor algebra promises the rounding laws only (`LawfulRoundingTensorRingOps`, the instances in
`Rounding/Instances.lean`), not the bits of a result. This is why the file is above the kernel language in the
import order (`import NumLean.Scalar` does not build the kernel language; a module that needs the models imports this file).

**The tensor algebra of `Complex64` and `Complex32`** is, for the logic, the generic instance under a name
(`Interface/Host/Float.lean`), and its code is the dispatch of the host (`Kernel/Host/CsimpSwaps.lean`, imported here so
that the model instances below are compiled with it).

`Tests/Scalar/FloatTensorRingOpsDiamonds.lean` checks that the parent of the model, the instance and the
structure of the rounding instance are one structure.
-/

@[expose] public section

namespace NumLean

/-- `Float64` stored in `Buffer Float64`. The tensor algebra is the instance of `Kernel/Host/Auto.lean`. -/
instance : RealModelOps Float64 (Buffer Float64) where
  toAxpy := inferInstance
  SmallRep := @SmallTensor.Float64.Rep
  toSmallTensorOps := SmallTensor.instSmallTensorOpsFloat64
  toKernelOps := KernelLang.Host.Jit.instKernelOpsHost

/-- `Float32` stored in `Buffer Float32`. The tensor algebra is the instance of `Kernel/Host/Auto.lean`. -/
instance : RealModelOps Float32 (Buffer Float32) where
  toAxpy := inferInstance
  SmallRep := @SmallTensor.Float32.Rep
  toSmallTensorOps := SmallTensor.instSmallTensorOpsFloat32
  toKernelOps := KernelLang.Host.Jit.instKernelOpsHost

/-! ### The storages of the parts of a complex storage

The conversions of the complex models, at each scalar a definition of its own: the field of an instance is a constant
(`docs/design/instance-methods.md`). -/

namespace KernelLang.Host.Cx

/-- The storage of `Complex64` with the real parts `xs` and the imaginary parts `0`. -/
def ofRealData64 (xs : Buffer Float64) : Buffer Complex64 :=
  ArrayType.ofFn (ArrayType.size xs) fun i => RCOps.make (ArrayType.get xs i.1 i.2) 0

/-- The real parts of a storage of `Complex64`. -/
def reData64 (zs : Buffer Complex64) : Buffer Float64 :=
  ArrayType.ofFn (ArrayType.size zs) fun i => RCOps.re (ArrayType.get zs i.1 i.2)

/-- The imaginary parts of a storage of `Complex64`. -/
def imData64 (zs : Buffer Complex64) : Buffer Float64 :=
  ArrayType.ofFn (ArrayType.size zs) fun i => RCOps.im (ArrayType.get zs i.1 i.2)

/-- The storage of `Complex32` with the real parts `xs` and the imaginary parts `0`. -/
def ofRealData32 (xs : Buffer Float32) : Buffer Complex32 :=
  ArrayType.ofFn (ArrayType.size xs) fun i => RCOps.make (ArrayType.get xs i.1 i.2) 0

/-- The real parts of a storage of `Complex32`. -/
def reData32 (zs : Buffer Complex32) : Buffer Float32 :=
  ArrayType.ofFn (ArrayType.size zs) fun i => RCOps.re (ArrayType.get zs i.1 i.2)

/-- The imaginary parts of a storage of `Complex32`. -/
def imData32 (zs : Buffer Complex32) : Buffer Float32 :=
  ArrayType.ofFn (ArrayType.size zs) fun i => RCOps.im (ArrayType.get zs i.1 i.2)

end KernelLang.Host.Cx

open KernelLang.Host in
/-- `Complex64` over `Float64`, stored in `Buffer Complex64`. The parents are the standalone instances. -/
instance : ComplexModelOps Float64 Complex64 (Buffer Complex64) where
  ofRealData := Cx.ofRealData64
  reData := Cx.reData64
  imData := Cx.imData64
  size_ofRealData _ := by simp [Cx.ofRealData64]
  get_ofRealData _ _ _ := by simp [Cx.ofRealData64]
  size_reData _ := by simp [Cx.reData64]
  get_reData _ _ _ := by simp [Cx.reData64]
  size_imData _ := by simp [Cx.imData64]
  get_imData _ _ _ := by simp [Cx.imData64]

open KernelLang.Host in
/-- `Complex32` over `Float32`, stored in `Buffer Complex32`. The parents are the standalone instances. -/
instance : ComplexModelOps Float32 Complex32 (Buffer Complex32) where
  ofRealData := Cx.ofRealData32
  reData := Cx.reData32
  imData := Cx.imData32
  size_ofRealData _ := by simp [Cx.ofRealData32]
  get_ofRealData _ _ _ := by simp [Cx.ofRealData32]
  size_reData _ := by simp [Cx.reData32]
  get_reData _ _ _ := by simp [Cx.reData32]
  size_imData _ := by simp [Cx.imData32]
  get_imData _ _ _ := by simp [Cx.imData32]

/-- `ℝ` as a NumLean real model, with `Array ℝ` as the storage. All fields inferred (the generic
`TensorType` and `TensorRingOps` instances of `ArrayType`), `axpy` from `instAxpyReal`. -/
noncomputable instance instRealModelOpsReal : RealModelOps ℝ (Array ℝ) where
  toAxpy := inferInstance
  SmallRep := fun s => FinHTuple s → ℝ
  toSmallTensorOps := SmallTensor.instSmallTensorOpsReal
  toKernelOps := KernelLang.Host.Jit.instKernelOpsHost

noncomputable instance instLawfulRealModelOpsReal : LawfulRealModelOps ℝ := {}

/-- `ℂ` over `ℝ`, with `Array ℂ` as the storage. All fields inferred, `axpy` from `Axpy ℂ ℂ`. -/
noncomputable instance instComplexModelOpsComplex : ComplexModelOps ℝ ℂ (Array ℂ) where
  toAxpy := inferInstance

noncomputable instance instLawfulComplexModelOpsComplex : LawfulComplexModelOps ℂ := {}

end NumLean
