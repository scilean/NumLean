/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.Register
public import NumLean.Kernel.Lib.Gather
public import NumLean.Kernel.Lib.GerRows
public import NumLean.Kernel.Lib.Reduce.Chunk
public import NumLean.Kernel.Lib.Reduce.Col
public import NumLean.Kernel.Lib.Update.Layout
public meta import NumLean.Kernel.Host.Jit.Precompile
public meta import NumLean.Kernel.Lib.Gather
public meta import NumLean.Kernel.Lib.GerRows
public meta import NumLean.Kernel.Lib.Reduce.Chunk
public meta import NumLean.Kernel.Lib.Reduce.Col
public meta import NumLean.Kernel.Lib.Update.Layout

/-!
# The kernels of the reductions, compiled with the library

The sum, the dot product, the matrix-vector product and the rank-one update of a real scalar. `Kernel/Host/Precompiled.lean` says what this list is for and which targets a kernel gets. There are no definitions and no
theorems.
-/

@[expose] public section

namespace NumLean.KernelLang

/-! ### The reductions (`Ops/Reduce.lean`) -/

attribute [jit_precompile Float32, Float64 (r := 0, 1, 2, 3, 4, 5, 6) (target "avx512f", "avx2,fma", "default")] sumChunkN4
attribute [jit_precompile Float32, Float64 (r := 0, 1, 2, 3, 4, 5, 6) (target "avx512f", "avx2,fma", "default")] dotChunkN4

/-! ### The matrix-vector product and the rank-one update (`Ops/Gemv.lean`, `Ops/Ger.lean`) -/

attribute [jit_precompile Float32, Float64 (r := 0, 1, 2, 3, 4, 5, 6)] gatherN.built

attribute [jit_precompile Float32, Float64 (target "avx512f", "avx2,fma", "default")] gemvMatChunk4 gemvMatSet4
attribute [jit_precompile Float32, Float64 (r := 0, 1, 2, 3, 4, 5, 6) (target "avx512f", "avx2,fma", "default")] gemvChunkN4
attribute [jit_precompile Float32, Float64 (target "avx512f", "avx2,fma", "default")] gemvCol32 gemvColAdd32

attribute [jit_precompile Float32, Float64 (target "avx512f", "avx2,fma", "default")] gerRowsK gerColsK
attribute [jit_precompile Float32, Float64 (r := 0, 1, 2, 3, 4, 5, 6)] gerN.built

end NumLean.KernelLang
