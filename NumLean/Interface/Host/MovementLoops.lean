/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.Internal.MovementLoops
public import NumLean.Scalar.Complex32.Storage
public import NumLean.Scalar.Complex64.Storage
public import NumLean.Scalar.Float32.Storage
public import NumLean.Scalar.Float64.Storage

/-!
# The copies and the scatter-add of the float scalars, compiled once

NumLean's generic loops of `copySlice`, `copySliceSelf`, `swapSliceSelf`, `copyGather` and `tensorScatterAdd` at a float scalar,
as definitions of their own for the axes of the call (`Interface/Host/Internal/MovementLoops.lean`): `Loops32.copySlice`,
`Loops64.scatterAdd`, …, `LoopsC32.copySlice`, `LoopsC64.scatterAdd` of the complex scalars. The structures of the host
(`Kernel/Host/CopyAuto.lean`, `Kernel/Host/ScatterAdd.lean`, `Kernel/Host/Complex/ScatterAdd.lean`) run them for small calls. Why
they are not written in the methods: `docs/design/instance-methods.md`.
-/

@[expose] public section

namespace NumLean

open NumLean.Tensor

namespace Loops32

scatter_loops Float32 (Buffer Float32)
copy_loops Float32 (Buffer Float32)

end Loops32

namespace Loops64

scatter_loops Float64 (Buffer Float64)
copy_loops Float64 (Buffer Float64)

end Loops64

namespace LoopsC32

scatter_loops Complex32 (Buffer Complex32)
copy_loops Complex32 (Buffer Complex32)

end LoopsC32

namespace LoopsC64

scatter_loops Complex64 (Buffer Complex64)
copy_loops Complex64 (Buffer Complex64)

end LoopsC64

end NumLean
