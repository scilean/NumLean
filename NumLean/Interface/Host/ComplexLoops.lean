/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.Internal.ScalarLoops
public import NumLean.Scalar.Complex32.Storage
public import NumLean.Scalar.Complex64.Storage

/-!
# The loops of the complex float scalars, compiled once

`LoopsC32.ops : TensorRingOps (Buffer Complex32) Complex32` and `LoopsC64.ops : TensorRingOps (Buffer Complex64) Complex64`:
the generic loops, every method a definition of its own for the axes of the call, as `Loops32.ops`, `Loops64.ops` of the real
scalars (`Interface/Host/ScalarLoops.lean`). The dispatches `KernelLang.Host.Cx.tensorRingOpsAuto32`, `tensorRingOpsAuto64`
(`Kernel/Host/Complex/Auto.lean`) run them for small calls. They are the generic structure (`Lemmas.loopsC32_eq`,
`loopsC64_eq`, `ComplexLoopsLemmas.lean`). Not instances.
-/

@[expose] public section

namespace NumLean

open NumLean.Tensor

namespace LoopsC32

tensor_loops Complex32 (Buffer Complex32) instTensorRingOpsOfArrayType

end LoopsC32

namespace LoopsC64

tensor_loops Complex64 (Buffer Complex64) instTensorRingOpsOfArrayType

end LoopsC64

end NumLean
