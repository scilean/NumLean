/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.Internal.ScalarLoops
public import NumLean.Scalar.Float32.Storage
public import NumLean.Scalar.Float64.Storage

/-!
# The loops of the float scalars, compiled once

`Loops32.ops : TensorRingOps (Buffer Float32) Float32` and `Loops64.ops : TensorRingOps (Buffer Float64) Float64` are
NumLean's generic loops (`instTensorRingOpsOfArrayType`, `Interface/Host/TensorAlgebra.lean`), every method a definition of
its own for the axes of the call (`sum₁`, `sum₂`, `sumAny`, …; the command `tensor_loops`,
`Interface/Host/Internal/ScalarLoops.lean`). They are what the instances of the scalars run for small calls
(`Kernel/Host/Auto.lean`), so the loops are specialized also where the instance is a value: in code that is generic in the
scalar (`docs/design/instance-methods.md`). `Lemmas.loops32_eq`, `loops64_eq`, `realLoops_eq` (`ScalarLoopsLemmas.lean`): they are the
generic loops. Not instances.
-/

@[expose] public section

namespace NumLean

open NumLean.Tensor

namespace Loops32

tensor_loops Float32 (Buffer Float32) realLoops

end Loops32

namespace Loops64

tensor_loops Float64 (Buffer Float64) realLoops

end Loops64

end NumLean
