module

public import NumLean.Kernel.Host.Auto
public import NumLean.Kernel.Host.ComplexAuto
public import NumLean.Kernel.Host.ComplexAutoLemmas
public import NumLean.Kernel.Host.CopyCode
public import NumLean.Kernel.Host.MapCode
public import NumLean.Kernel.Host.ScatterAddCode
public import NumLean.Scalar.Model

/-!
# The scalar models of the float scalars

Tier 1. The instances of `RealModelOps` and `ComplexModelOps` (`Scalar/Model.lean`) for the machine scalars:

* `RealModelOps Float64 (Buffer Float64)` and `RealModelOps Float32 (Buffer Float32)`;
* `ComplexModelOps Float64 Complex64 (Buffer Complex64)` and `ComplexModelOps Float32 Complex32 (Buffer Complex32)`.

Every field is the standalone instance. **The tensor algebra of `Float64` and `Float32`** (the parent
`TensorRingOps`) is `KernelLang.Host.tensorRingOpsAuto64` and `tensorRingOpsAuto32` (`Kernel/Host/Auto.lean`,
where the two are made instances): NumLean's generic loops for small operands and for the layouts that the
compiled kernels serve badly, the compiled kernels otherwise (under the interpreter of Lean too, `#eval`). On floats the
tensor algebra promises the rounding laws only (`LawfulRoundingTensorRingOps`, the instances in
`Rounding/Instances.lean`), not the bits of a result. This is why the file is above the kernel language in the
import order; a module that needs the models of the float scalars imports it.

**The tensor algebra of `Complex64` and `Complex32`** is, for the logic, the generic instance
(`instTensorRingOpsBufferComplex64`, `instTensorRingOpsBufferComplex32`, `Interface/Host/ComplexTensorAlgebra.lean`),
and **the code that runs** for it in this module and in every module that imports it is
`KernelLang.Host.Cx.tensorRingOpsAuto64` and `tensorRingOpsAuto32` (`Kernel/Host/ComplexAuto.lean`): the same
dispatch, by the two `@[csimp]` theorems below. The dispatch is equal to the generic instance, so for the
complex scalars no bit of a result depends on it, and the instance is declared below the kernel language, where
every module sees the same one. (For `Float64` and `Float32` the dispatch is not equal to the generic instance:
the compiled kernels fuse and reorder. So there the dispatch is the instance itself, and nothing is replaced.)

**The ordered scatter-add of `Float32` and `Float64`** (`TensorScatterAddOps`, not a parent of the models) is, in the
same way, the generic instance for the logic and the dispatch `KernelLang.Host.tensorScatterAddOpsAuto32`,
`tensorScatterAddOpsAuto64` for the code (the `@[csimp]` theorems of `Kernel/Host/ScatterAddCode.lean`, imported
here so that every program that imports `NumLean` runs it). **The data movement of `Float32` and `Float64`** (the
parent `TensorType`) is likewise the generic instance under a name (`instTensorTypeBufferFloat32`, `…Float64`,
`Interface/Host/FloatTensorType.lean`), whose code is `KernelLang.Host.tensorTypeAuto32`, `…64` (`copySlice` by the
compiled launch where it serves; `Kernel/Host/CopyCode.lean`). **The element-wise maps of `Float32` and `Float64`**
(the parent `TensorKernelOps`) are the instance of `Buffer` under a name (`instTensorKernelOpsBufferFloat32`, `…64`,
`Interface/Host/FloatTensorKernel.lean`), whose code is `KernelLang.Host.tensorKernelOpsAuto32`, `…64` (the tree of
the map by the compiled steps where that is faster; `Kernel/Host/MapCode.lean`).

Proof obligations kept here, both `@[csimp]` (they must be imported where the code is compiled):
`Lemmas.instTensorRingOpsBufferComplex64_eq_auto`, `Lemmas.instTensorRingOpsBufferComplex32_eq_auto`.
`Tests/Scalar/FloatTensorRingOpsDiamonds.lean` checks that the parent of the model, the instance and the
structure of the rounding instance are one structure.
-/

@[expose] public section

/-! ### Proof obligations: the code that runs for the complex scalars -/

namespace NumLean

/-- **The code of the tensor algebra of `Complex64` is the dispatch** `KernelLang.Host.Cx.tensorRingOpsAuto64`
(the generic loops for small operands, the compiled kernels otherwise): the two are
equal (`KernelLang.Host.Cx.Lemmas.tensorRingOpsAuto64_eq_generic`). `@[csimp]`: needed by every module compiled
after this one that uses the instance `instTensorRingOpsBufferComplex64`, the model instance below first. -/
@[csimp] theorem Lemmas.instTensorRingOpsBufferComplex64_eq_auto :
    @instTensorRingOpsBufferComplex64 = @KernelLang.Host.Cx.tensorRingOpsAuto64 :=
  KernelLang.Host.Cx.Lemmas.tensorRingOpsAuto64_eq_generic.symm

/-- **The code of the tensor algebra of `Complex32` is the dispatch** `KernelLang.Host.Cx.tensorRingOpsAuto32`:
as `Lemmas.instTensorRingOpsBufferComplex64_eq_auto`, for the instance `instTensorRingOpsBufferComplex32`. -/
@[csimp] theorem Lemmas.instTensorRingOpsBufferComplex32_eq_auto :
    @instTensorRingOpsBufferComplex32 = @KernelLang.Host.Cx.tensorRingOpsAuto32 :=
  KernelLang.Host.Cx.Lemmas.tensorRingOpsAuto32_eq_generic.symm

end NumLean

/-! ### Float64 -/

namespace NumLean

instance : RealModelOps Float64 (Buffer Float64) where
  toAxpy := inferInstance

end NumLean

/-! ### Float32 -/

namespace NumLean

instance : RealModelOps Float32 (Buffer Float32) where
  toAxpy := inferInstance

end NumLean

/-! ### Complex64 -/

namespace NumLean

/-- `Complex64` over `Float64`, stored in `Buffer Complex64`. All fields are the standalone instances. -/
instance : ComplexModelOps Float64 Complex64 (Buffer Complex64) where

end NumLean

/-! ### Complex32 -/

namespace NumLean

/-- `Complex32` over `Float32`, stored in `Buffer Complex32`. All fields are the standalone
instances. -/
instance : ComplexModelOps Float32 Complex32 (Buffer Complex32) where

end NumLean
