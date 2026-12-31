/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.Array
public import NumLean.Interface.Host.Buffer
public import NumLean.Interface.Host.ComplexLoops
public import NumLean.Interface.Host.ComplexLoopsLemmas
public import NumLean.Interface.Host.Float
public import NumLean.Interface.Host.Internal.Array
public import NumLean.Interface.Host.Internal.Buffer
public import NumLean.Interface.Host.Internal.Complex64.RealAction
public import NumLean.Interface.Host.Internal.LayoutWalk
public import NumLean.Interface.Host.Internal.StridedTensorAlgebra
public import NumLean.Interface.Host.Internal.StridedTensorType
public import NumLean.Interface.Host.Internal.TensorAlgebra
public import NumLean.Interface.Host.Internal.TensorScatter
public import NumLean.Interface.Host.Internal.TensorType
public import NumLean.Interface.Host.Internal.MovementLoops
public import NumLean.Interface.Host.Internal.ScalarLoops
public import NumLean.Interface.Host.LayoutWalkLemmas
public import NumLean.Interface.Host.MovementLoops
public import NumLean.Interface.Host.ScalarLoops
public import NumLean.Interface.Host.ScalarLoopsLemmas
public import NumLean.Interface.Host.TensorAlgebra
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

**Generic instances** for every `ArrayType Ks K` (`TensorType`, `TensorScatterAddOps`: `low` priority, the named float
instances unfold to them; the generic `TensorRingOps` is a definition, not an instance). They run the strided walks of `Internal/LayoutWalk.lean`
(`Tensor.walk1`, `walk2`, `walkGroup2`, `walkGroup3`, `layoutCount`, `layoutContiguous`) on the packed payload:
* `TensorType Ks`: `Host/TensorType.lean`, with the loops in `Internal/StridedTensorType.lean`.
  `copyGather` is not one of them: it is the gather dispatch `Tensor.Internal.gatherBlocks`
  (`Tensor/Internal/Gather/Dispatch.lean`), one match on the storage of the `IndexArray` table and a
  kernel per width, proved equal to its formula (no trusted code).
* `TensorRingOps Ks K` (`[RingOps K] [Star K]`): the definition `instTensorRingOpsOfArrayType` and the
  instances of `ℝ` and `ℂ` on `Array` storage, `Host/TensorAlgebra.lean`, loops in
  `Internal/StridedTensorAlgebra.lean`. The exact `LawfulTensorRingOps` instance is at `Array` storage only.
* `TensorScatterAddOps Ks K`: `Host/TensorScatter.lean`; the lawful instance is at `Array` only,
  because the float accumulation order is observable.

**Storage-specific instances**:
* `TensorRingOps (Buffer K) K` of the complex floats, `TensorType (Buffer K)` of the real floats and
  `TensorScatterAddOps (Buffer K) K` of the four float scalars: `Host/Float.lean`; each is the generic structure
  under a name of its own. The code that runs for them is the dispatch between the generic
  loops and the compiled kernels of the kernel language, attached by `@[csimp]` in `Kernel/Host/CsimpSwaps.lean`.
* The real action on `Complex64` tensors (`SMul Float64`, `Axpy Float64`, `Inner Float64`):
  `Internal/Complex64/RealAction.lean`, the generic loops under names of their own. The code that runs for
  `realScal` and `realAxpy` is the dispatch between NumLean's loops and the compiled kernels of the kernel language
  (`Kernel/Host/Complex/RealAction.lean`, attached by `@[csimp]` in `Kernel/Host/CsimpSwaps.lean`).

The tensor algebra of the real float scalars, `TensorRingOps (Buffer Float64) Float64` and
`TensorRingOps (Buffer Float32) Float32`, is not declared here: it is the dispatch
`KernelLang.Host.tensorRingOpsAuto64`, `tensorRingOpsAuto32` (`Kernel/Host/Auto.lean`), which is above this folder
in the import order. A module that imports only this folder has no instance of it at the real floats.

The laws of the host instances against floating-point rounding are in `Rounding/ScalarInstances.lean`
(`LawfulRoundingROps`, `LawfulRoundingRCOps`) and `Rounding/Instances.lean` (the `LawfulRounding…` tensor
classes).
-/

@[expose] public section
