module

public import NumLean.Interface.Host.Array
public import NumLean.Interface.Host.Buffer
public import NumLean.Interface.Host.BufferTensorKernel
public import NumLean.Interface.Host.ComplexTensorAlgebra
public import NumLean.Interface.Host.FloatTensorKernel
public import NumLean.Interface.Host.FloatTensorScatter
public import NumLean.Interface.Host.FloatTensorType
public import NumLean.Interface.Host.Internal.Array
public import NumLean.Interface.Host.Internal.Buffer
public import NumLean.Interface.Host.Internal.BufferTensorKernel
public import NumLean.Interface.Host.Internal.Complex64.NativeKernels
public import NumLean.Interface.Host.Internal.Complex64.RealAction
public import NumLean.Interface.Host.Internal.LayoutWalk
public import NumLean.Interface.Host.Internal.StridedTensorAlgebra
public import NumLean.Interface.Host.Internal.StridedTensorKernel
public import NumLean.Interface.Host.Internal.StridedTensorType
public import NumLean.Interface.Host.Internal.TensorAlgebra
public import NumLean.Interface.Host.Internal.TensorKernel
public import NumLean.Interface.Host.Internal.TensorScatter
public import NumLean.Interface.Host.Internal.TensorType
public import NumLean.Interface.Host.TensorAlgebra
public import NumLean.Interface.Host.TensorKernel
public import NumLean.Interface.Host.TensorScatter
public import NumLean.Interface.Host.TensorType

/-!
# Host implementations of the `Interface/` classes

Importing this file brings every host instance of the classes of `Interface/`. Each instance is
declared in a file of `Interface/Host/` (named below) as a one-line call to its construction in
`Interface/Host/Internal/`; the lawful instances are declared next to their constructions.

**`ArrayType`** (`Interface/ArrayType.lean`):
* `ArrayType (Array K) K`: `Host/Array.lean`; `Array K` is the specification storage (used at `ℝ`
  and for the exact laws).
* `ArrayType (Buffer K) K` for every `ByteRepr K`: `Host/Buffer.lean`; every method is a direct
  `Buffer` function, `copyRange` is a `memcpy` (`Storage/Buffer/Ops.lean`).

**Generic instances** for every `ArrayType Ks K` (all of them `low` priority, so that a
storage-specific instance wins). They run the strided walks of `Internal/LayoutWalk.lean`
(`Tensor.walk1`/`walk2`/`walk3`, `layoutCount`, `layoutContiguous`) on the packed payload:
* `TensorType Ks`: `Host/TensorType.lean`, with the loops in `Internal/StridedTensorType.lean`.
* `TensorRingOps Ks K` (`[RingOps K] [Star K]`): `Host/TensorAlgebra.lean`, loops in
  `Internal/StridedTensorAlgebra.lean`. The exact `LawfulTensorRingOps` instance is at `Array` storage only.
* `TensorScatterAddOps Ks K`: `Host/TensorScatter.lean`; the lawful instance is at `Array` only,
  because the float accumulation order is observable.
* `TensorKernelOps Ks K` and `ComplexTensorKernelOps Ks K` with their lawful instances:
  `Host/TensorKernel.lean`, loops in `Internal/StridedTensorKernel.lean`.

**Storage-specific instances**:
* `TensorKernelOps (Buffer K) K`: `Host/BufferTensorKernel.lean`; the `Buffer` fast path, default
  priority over the generic one: a map or zip over a contiguous layout is `Buffer.mapInPlace` /
  `Buffer.zipWithInPlace`.
* `TensorKernelOps (Buffer Float32) Float32` and `TensorKernelOps (Buffer Float64) Float64`:
  `Host/FloatTensorKernel.lean`; each is the instance of `Buffer` under a name of its own. The code that runs for
  them is the dispatch between NumLean's loop and the compiled steps of the tree of the map
  (`Kernel/Host/MapAuto.lean`, attached by `@[csimp]` in `Kernel/Host/MapCode.lean`).
* `TensorRingOps (Buffer Complex64) Complex64` and `TensorRingOps (Buffer Complex32) Complex32`:
  `Host/ComplexTensorAlgebra.lean`; each is the generic instance under a name of its own, at default priority.
  The code that runs for them is the dispatch between the generic loops and the compiled kernels of the kernel
  language (`Kernel/Host/ComplexAuto.lean`, attached by `@[csimp]` in `Scalar/Model/Float.lean`).
* The real action on `Complex64` tensors (`SMul Float64`, `Axpy Float64`, `Inner Float64`):
  `Internal/Complex64/RealAction.lean`, the native `realScal`/`realAxpy`/`realDot` kernels of
  `c/complex64_tensor_ops.c` (bound in `Internal/Complex64/NativeKernels.lean`).

The tensor algebra of the real float scalars, `TensorRingOps (Buffer Float64) Float64` and
`TensorRingOps (Buffer Float32) Float32`, is not declared here: it is the dispatch
`KernelLang.Host.tensorRingOpsAuto64`, `tensorRingOpsAuto32` (`Kernel/Host/Auto.lean`), which is above this folder
in the import order. A module that imports only this folder sees the generic instance at the floats.

The laws of the host instances against floating-point rounding are in `Rounding/ScalarInstances.lean`
(`LawfulRoundingROps`, `LawfulRoundingRCOps`) and `Rounding/Instances.lean` (the `LawfulRounding…` tensor
classes).
-/

@[expose] public section
