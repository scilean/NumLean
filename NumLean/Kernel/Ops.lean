/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Ops.DeviceTune
public import NumLean.Kernel.Ops.Gemm
public import NumLean.Kernel.Ops.GemmBlocks
public import NumLean.Kernel.Ops.GemmLemmas
public import NumLean.Kernel.Ops.Gemv
public import NumLean.Kernel.Ops.GemvLemmas
public import NumLean.Kernel.Ops.Ger
public import NumLean.Kernel.Ops.GerLemmas
public import NumLean.Kernel.Ops.Internal.Gemm
public import NumLean.Kernel.Ops.Internal.Gemv
public import NumLean.Kernel.Ops.Internal.Ger
public import NumLean.Kernel.Ops.Internal.Reduce
public import NumLean.Kernel.Ops.Internal.ReduceBlocks
public import NumLean.Kernel.Ops.Internal.ScatterAdd
public import NumLean.Kernel.Ops.Internal.ScatterAdd.Plan
public import NumLean.Kernel.Ops.Internal.Update
public import NumLean.Kernel.Ops.Internal.UpdateImpl
public import NumLean.Kernel.Ops.Reduce
public import NumLean.Kernel.Ops.ReduceBlocks
public import NumLean.Kernel.Ops.ReduceBlocksLemmas
public import NumLean.Kernel.Ops.ReduceDense
public import NumLean.Kernel.Ops.ReduceDenseLemmas
public import NumLean.Kernel.Ops.ReduceLemmas
public import NumLean.Kernel.Ops.ScatterAdd
public import NumLean.Kernel.Ops.ScatterAdd.Plan
public import NumLean.Kernel.Ops.ScatterAdd.PlanLemmas
public import NumLean.Kernel.Ops.ScatterAddLemmas
public import NumLean.Kernel.Ops.Update
public import NumLean.Kernel.Ops.UpdateLemmas

/-!
# Ops: the operations of NumLean's tensor classes, written with kernels

`Kernel/Ops/` is **the specification side** of the kernel backends. Every operation that a method of a tensor class
needs is written here as a launch of a kernel of `Kernel/Lib/` through the class `KernelOps`
(`Kernel/Run/Launch.lean`: the interpreter, or a backend), on tensors read through NumLean's layouts of any rank.
The lemma files state what each operation computes: its entries in every model, and over `ℝ` its equality with the
method of the class. `Kernel/Host/` is the compiled side: a copy of each operation whose launches run compiled C,
proved equal to the operation here.

A reader meets three kinds of definition:

* the plain operation (`axpy`, `scal`, `gemmNew`, `scatterAdd`, …): the simplest launch that computes
  the method. It is what the method means.
* a named strategy (`…ByLanes`, `…ByChunks`, `…ByChunksDense`, `…ByBlocks`, `gerByEntry`, `gerByRows`):
  the same operation arranged for a kind of machine. A strategy of a product (`gemmNewByBlocks`,
  `gerByRows`) is equal to the plain operation in every model. The reductions (`tensorSum`, `tensorDot`,
  `tensorGemv`, `tensorGemvNew`) have no plain form: their strategies add in different orders, are equal over `ℝ`,
  and each has the rounding bounds of the class (`Ring/RoundingLemmas.lean`).
* a definition of `Ops/Internal/`: either the run-time body of a plain operation, swapped in by `@[csimp]`
  (`Ops.Internal.updateImpl`, `Ops.Internal.scalImpl`, `Ops/Internal/UpdateImpl.lean`), or a form `…Ref` with
  extra arguments that a proof goes through (`Ops.sumRef`, `Ops.dotRef`, `Ops.gemvNewRef`, `Ops.axpySelfRef`, …:
  the launch into a given tensor of zeros, or by a gather). No structure calls a form `…Ref`.

Three structures use the operations:

* the device structure `tensorRingOpsByLanes tune` (`Ring/TensorRingOps.lean`): what a device backend
  instantiates;
* `Host.tensorRingOps t` (`Host/Ring.lean`): what the host runs;
* the host specification `Host.tensorRingOpsSpec` (`Host/Ring.lean`): the plain forms of the same operations, equal to it
  (`Host.Lemmas.tensorRingOps_eq`).

## The methods

Operations are in the namespace `Ops` and the files of `Kernel/Ops/`. There is one form of each for every backend that runs
it; a dispatch `Host.…Auto` chooses between NumLean's loop and the launch by the size of the call.

| method | operation | strategies, and who runs what | the lemma that joins them |
|---|---|---|---|
| `tensorAxpy` | `axpy` (`Update.lean`): `update .axpy` | host and device | |
| `tensorAxpySelf` | `axpySelf` (`Update.lean`) | host and device | |
| `tensorScal` | `scal` (`Update.lean`) | host and device | |
| `tensorMul` | `mul` (`Update.lean`): `update .mul` | host and device | |
| `tensorSum` | no plain form | `sumByLanes G` (`Reduce.lean`): device. `sumByChunksDense` (`ReduceDense.lean`: `sumByChunks` of `Reduce.lean`, a matrix stored by columns as its contiguous range): host; `sumByBlocksDense` (`ReduceBlocks.lean`: blocks of `4096` on the threads for a row-major layout from `2^18` entries, else `sumByChunksDense`): the host's `tensorSum` | equal over `ℝ` only |
| `tensorDot` | no plain form | `dotByLanes G`: device. `dotByChunksDense`: host; `dotByBlocksDense`: the host's `tensorDot` | equal over `ℝ` only |
| `tensorGemvNew` | no plain form | `gemvNewByLanes` (`Gemv.lean`): device. `gemvNewByChunks`: host | equal over `ℝ` only |
| `tensorGemv` | no plain form | `gemvByLanes`: device. `gemvByChunks`: host | equal over `ℝ` only |
| `tensorGer` | `gerGathered` (`Ger.lean`) | `gerByEntry`: device. `gerByRows`: host | `Ops.Lemmas.gerByEntry_eq`, `gerByRows_eq`, `gerByEntry_eq_gerByRows` |
| `tensorGemmNew` | `gemmNew` (`Gemm.lean`) | `gemmNewByBlocks tune` (`GemmBlocks.lean`): device. `gemmNewByTiles t m` (`GemmTiles.lean`): host, through `Host.gemmNew` | `Ops.Lemmas.gemmNewByBlocks_eq_gemmNew`, `gemmNewByTiles_eq`, `Host.Lemmas.gemmNew_eq` |
| `tensorGemm` | `gemm` (`Gemm.lean`) | `gemmByBlocks tune`: device. `gemmByTiles t m`: host, through `Host.gemm` | `Ops.Lemmas.gemmByBlocks_eq_gemm`, `gemmByTiles_eq`, `Host.Lemmas.gemm_eq` |
| `TensorType.copySlice` | `copySlice` (`Update.lean`): `update .set` | host, by the dispatch `Host.copySliceAuto` (`Host/CopyAuto.lean`) | `Host.Lemmas.copySliceAuto_eq` (the dispatch is NumLean's loop) |
| `TensorScatterAddOps.tensorScatterAdd` | `scatterAdd` (`ScatterAdd.lean`), when its plan applies (`ScatterAdd.ok`, `ScatterAdd/Plan.lean`) | host, by the dispatch `Host.scatterAddAuto` (`Host/ScatterAdd.lean`) | `Host.Lemmas.scatterAddAuto_eq` (the dispatch is NumLean's loop) |

The classes are `TensorRingOps` (`Interface/TensorAlgebra.lean`, the first eleven rows), `TensorType`
(`Interface/TensorType.lean`; its other methods have no kernel operation) and
`TensorScatterAddOps` (`Interface/TensorScatter.lean`). The tensor algebra of a complex scalar is in
`Kernel/Complex/`.

## The files

* `Update.lean`: the updates in place: `update` and its instances `axpy`, `mul`, `copySlice`; `axpySelf`; `scal`,
  `scalAll`; `scatterOp` and `scatterSet`, `scatterXpby`, `scatterOpt`, which put a row-major result into a
  destination layout.
* `Gemm.lean`: the plain matrix product. `GemmBlocks.lean`: the product by register-blocked tiles, for a device.
  `GemmTiles.lean`: the product by the tiles of a CPU.
  `DeviceTune.lean`: the numbers a device backend tunes (`DeviceTune`).
* `Gemv.lean`, `Ger.lean`: the matrix-vector product and the rank-one update.
* `Reduce.lean`, `ReduceDense.lean`, `ReduceBlocks.lean`: the sum and the dot product (`ReduceBlocks.lean`: those of the
  host, threaded over blocks of `4096` from `2^18` entries).
* `ScatterAdd.lean`, `ScatterAdd/Plan.lean`: the ordered scatter-add and its plan.
* A lemma file (`UpdateLemmas.lean`, …) next to each file: the theorems, in the namespace `Ops.Lemmas`.
  `Internal/`: their proofs, in the namespace `Ops.Internal`, the run-time bodies and the forms `…Ref`.

The layout helpers the operations share (`Layout.grid2`, `Layout.ints2`, `Layout.axes2`, `Layout.leafStride`,
`Layout.rowStride`, `Layout.colStride`, `Layout.plain`) are in `Kernel/Run/Layout.lean`.
-/
