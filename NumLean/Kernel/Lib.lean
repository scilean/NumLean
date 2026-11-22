module

public import NumLean.Kernel.Lib.AxpySelfN
public import NumLean.Kernel.Lib.AxpySelfNLemmas
public import NumLean.Kernel.Lib.Blas
public import NumLean.Kernel.Lib.BlasLemmas
public import NumLean.Kernel.Lib.Copy
public import NumLean.Kernel.Lib.CopyLemmas
public import NumLean.Kernel.Lib.Fma
public import NumLean.Kernel.Lib.Gather
public import NumLean.Kernel.Lib.GatherLemmas
public import NumLean.Kernel.Lib.Gemm
public import NumLean.Kernel.Lib.GemmBatch
public import NumLean.Kernel.Lib.GemmBatchLemmas
public import NumLean.Kernel.Lib.GemmLemmas
public import NumLean.Kernel.Lib.GemmRegB
public import NumLean.Kernel.Lib.GemmRegBLemmas
public import NumLean.Kernel.Lib.GemmTile
public import NumLean.Kernel.Lib.GemmTileLemmas
public import NumLean.Kernel.Lib.GemmTileRun
public import NumLean.Kernel.Lib.Gemv
public import NumLean.Kernel.Lib.GemvLanesA
public import NumLean.Kernel.Lib.GemvLanesALemmas
public import NumLean.Kernel.Lib.GemvLemmas
public import NumLean.Kernel.Lib.GemvMat
public import NumLean.Kernel.Lib.GemvMatLemmas
public import NumLean.Kernel.Lib.GemvMatSet
public import NumLean.Kernel.Lib.GemvMatSetLemmas
public import NumLean.Kernel.Lib.GerN
public import NumLean.Kernel.Lib.GerNLemmas
public import NumLean.Kernel.Lib.GerRows
public import NumLean.Kernel.Lib.GerRowsLemmas
public import NumLean.Kernel.Lib.IVec
public import NumLean.Kernel.Lib.IVecLemmas
public import NumLean.Kernel.Lib.Internal.AxpySelfN
public import NumLean.Kernel.Lib.Internal.Blas
public import NumLean.Kernel.Lib.Internal.Copy
public import NumLean.Kernel.Lib.Internal.Gather
public import NumLean.Kernel.Lib.Internal.GemmBatch
public import NumLean.Kernel.Lib.Internal.GemmReg
public import NumLean.Kernel.Lib.Internal.GemmRegB
public import NumLean.Kernel.Lib.Internal.GemmTile
public import NumLean.Kernel.Lib.Internal.GemmTileC
public import NumLean.Kernel.Lib.Internal.GemmTileRun
public import NumLean.Kernel.Lib.Internal.GemmTiled
public import NumLean.Kernel.Lib.Internal.Gemv
public import NumLean.Kernel.Lib.Internal.GemvLanesA
public import NumLean.Kernel.Lib.Internal.GemvMat
public import NumLean.Kernel.Lib.Internal.GemvMatSet
public import NumLean.Kernel.Lib.Internal.GerN
public import NumLean.Kernel.Lib.Internal.GerRows
public import NumLean.Kernel.Lib.Internal.Map
public import NumLean.Kernel.Lib.Internal.MapStep
public import NumLean.Kernel.Lib.Internal.Reduce
public import NumLean.Kernel.Lib.Internal.ReduceChunk
public import NumLean.Kernel.Lib.Internal.ReduceN
public import NumLean.Kernel.Lib.Internal.ReduceReal
public import NumLean.Kernel.Lib.Internal.ReduceRun
public import NumLean.Kernel.Lib.Internal.ScalN
public import NumLean.Kernel.Lib.Internal.ScatterN
public import NumLean.Kernel.Lib.Internal.ScatterOpN
public import NumLean.Kernel.Lib.Internal.ScatterRed
public import NumLean.Kernel.Lib.Internal.Slice
public import NumLean.Kernel.Lib.Internal.Update
public import NumLean.Kernel.Lib.Internal.UpdateN
public import NumLean.Kernel.Lib.LinAlg
public import NumLean.Kernel.Lib.Map
public import NumLean.Kernel.Lib.MapLemmas
public import NumLean.Kernel.Lib.MapStep
public import NumLean.Kernel.Lib.MapStepLemmas
public import NumLean.Kernel.Lib.Reduce
public import NumLean.Kernel.Lib.ReduceChunk
public import NumLean.Kernel.Lib.ReduceChunkLemmas
public import NumLean.Kernel.Lib.ReduceLemmas
public import NumLean.Kernel.Lib.ReduceN
public import NumLean.Kernel.Lib.ReduceNLemmas
public import NumLean.Kernel.Lib.ReduceRealLemmas
public import NumLean.Kernel.Lib.ReduceRun
public import NumLean.Kernel.Lib.ReduceRunLemmas
public import NumLean.Kernel.Lib.ScalN
public import NumLean.Kernel.Lib.ScalNLemmas
public import NumLean.Kernel.Lib.ScatterN
public import NumLean.Kernel.Lib.ScatterNLemmas
public import NumLean.Kernel.Lib.ScatterOpN
public import NumLean.Kernel.Lib.ScatterOpNLemmas
public import NumLean.Kernel.Lib.ScatterRed
public import NumLean.Kernel.Lib.ScatterRedLemmas
public import NumLean.Kernel.Lib.Slice
public import NumLean.Kernel.Lib.SliceLemmas
public import NumLean.Kernel.Lib.UInt
public import NumLean.Kernel.Lib.Update
public import NumLean.Kernel.Lib.UpdateLemmas
public import NumLean.Kernel.Lib.UpdateN
public import NumLean.Kernel.Lib.UpdateNLemmas

/-!
# Lib: functions to call from kernels

Kernel functions with a specification, an implementation in the kernel notation and a proof (`LinAlg`: `matmul`,
`matvec`, `transpose`, `outer`, `eye`, `det`, `inv`), and primitives (`UInt`: unsigned integers with modular
arithmetic; `IVec`: small arrays of integers; `Fma`), and kernels with their proofs: the matrix product as a
work-group program (`Gemm`), the sum and the dot product as a fixed tree (`Reduce`).
-/
