module

public import NumLean.Interface.Host.BufferTensorKernel
public import NumLean.Scalar.Float32.Storage
public import NumLean.Scalar.Float64.Storage

/-!
# The element-wise maps of the real float scalars

The instances `TensorKernelOps (Buffer K) K` of `K = Float32, Float64`:

* `instTensorKernelOpsBufferFloat32`, `…Float64`: each **is** the instance of `Buffer`
  (`instTensorKernelOpsBuffer`: NumLean's loop, the Lean function `f`), under a name of its own and at default
  priority;
* `instLawfulTensorKernelOpsBufferFloat32`, `…Float64`: the exact law `LawfulTensorKernelOps` of each.

The names exist so that the code that runs can be replaced: a program that imports `Scalar/Model/Float.lean`
(every program that imports `NumLean`) runs `KernelLang.Host.tensorKernelOpsAuto32` and `tensorKernelOpsAuto64`
in the place of these instances (`@[csimp]`, `Kernel/Host/MapCode.lean`): the tree of the map (`compile_map` found
it where the map is written) by the compiled steps of the kernel language where that is faster, NumLean's loop
elsewhere. The two are equal (`KernelLang.Host.Lemmas.tensorKernelOpsAuto64_eq`): the compiled steps compute the
operations of the tree on the same values in the same order, so no bit of a result changes and the exact law
holds. There are no theorems here.
-/

@[expose] public section

namespace NumLean

/-- The element-wise maps of `Float32` tensors: the instance of `Buffer`, named. -/
instance instTensorKernelOpsBufferFloat32 : TensorKernelOps (Buffer Float32) Float32 :=
  instTensorKernelOpsBuffer

/-- The element-wise maps of `Float64` tensors: the instance of `Buffer`, named. -/
instance instTensorKernelOpsBufferFloat64 : TensorKernelOps (Buffer Float64) Float64 :=
  instTensorKernelOpsBuffer

/-- The exact law of the element-wise maps of `Float32`. -/
instance instLawfulTensorKernelOpsBufferFloat32 : LawfulTensorKernelOps (Buffer Float32) Float32 :=
  instLawfulTensorKernelOpsBuffer

/-- The exact law of the element-wise maps of `Float64`. -/
instance instLawfulTensorKernelOpsBufferFloat64 : LawfulTensorKernelOps (Buffer Float64) Float64 :=
  instLawfulTensorKernelOpsBuffer

end NumLean
