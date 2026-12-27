/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Lib.Floor
public import NumLean.Kernel.Lib.FloorLemmas
public import NumLean.Kernel.Lib.PowLemmas
public import NumLean.Kernel.Lib.Gather
public import NumLean.Kernel.Lib.GatherLemmas
public import NumLean.Kernel.Lib.Gemm
public import NumLean.Kernel.Lib.Gemm.Entry
public import NumLean.Kernel.Lib.Gemm.EntryLemmas
public import NumLean.Kernel.Lib.Gemm.Packed
public import NumLean.Kernel.Lib.Gemm.PackedLemmas
public import NumLean.Kernel.Lib.Gemm.Pipe
public import NumLean.Kernel.Lib.Gemm.PipeLemmas
public import NumLean.Kernel.Lib.Gemm.RegB
public import NumLean.Kernel.Lib.Gemm.RegBLemmas
public import NumLean.Kernel.Lib.Gemm.TileC
public import NumLean.Kernel.Lib.Gemm.TileCLemmas
public import NumLean.Kernel.Lib.Gemm.TileCP
public import NumLean.Kernel.Lib.Gemm.TileCPLemmas
public import NumLean.Kernel.Lib.Gemm.Tiled
public import NumLean.Kernel.Lib.Gemm.TiledLemmas
public import NumLean.Kernel.Lib.GemmLemmas
public import NumLean.Kernel.Lib.GerRows
public import NumLean.Kernel.Lib.GerRowsLemmas
public import NumLean.Kernel.Lib.IVec
public import NumLean.Kernel.Lib.IVecLemmas
public import NumLean.Kernel.Lib.Internal.Gather
public import NumLean.Kernel.Lib.Internal.Gemm
public import NumLean.Kernel.Lib.Internal.Gemm.Entry
public import NumLean.Kernel.Lib.Internal.Gemm.Packed
public import NumLean.Kernel.Lib.Internal.Gemm.Pipe
public import NumLean.Kernel.Lib.Internal.Gemm.RegB
public import NumLean.Kernel.Lib.Internal.Gemm.TileC
public import NumLean.Kernel.Lib.Internal.Gemm.TileCP
public import NumLean.Kernel.Lib.Internal.Gemm.Tiled
public import NumLean.Kernel.Lib.Internal.GerRows
public import NumLean.Kernel.Lib.Internal.Reduce
public import NumLean.Kernel.Lib.Internal.Reduce.Chunk
public import NumLean.Kernel.Lib.Internal.Reduce.Col
public import NumLean.Kernel.Lib.Internal.Reduce.Lanes
public import NumLean.Kernel.Lib.Internal.Reduce.Real
public import NumLean.Kernel.Lib.Internal.Reduce.Run
public import NumLean.Kernel.Lib.Internal.ScatterRed
public import NumLean.Kernel.Lib.Internal.Update
public import NumLean.Kernel.Lib.Internal.Update.Layout
public import NumLean.Kernel.Lib.LinAlg
public import NumLean.Kernel.Lib.Prim
public import NumLean.Kernel.Lib.PrimLemmas
public import NumLean.Kernel.Lib.Reduce
public import NumLean.Kernel.Lib.Reduce.Chunk
public import NumLean.Kernel.Lib.Reduce.ChunkLemmas
public import NumLean.Kernel.Lib.Reduce.Col
public import NumLean.Kernel.Lib.Reduce.ColLemmas
public import NumLean.Kernel.Lib.Reduce.ColRun
public import NumLean.Kernel.Lib.Reduce.ColRunLemmas
public import NumLean.Kernel.Lib.Reduce.Lanes
public import NumLean.Kernel.Lib.Reduce.LanesLemmas
public import NumLean.Kernel.Lib.Reduce.RealLemmas
public import NumLean.Kernel.Lib.Reduce.Run
public import NumLean.Kernel.Lib.Reduce.RunLemmas
public import NumLean.Kernel.Lib.ReduceLemmas
public import NumLean.Kernel.Lib.ScatterRed
public import NumLean.Kernel.Lib.ScatterRedLemmas
public import NumLean.Kernel.Lib.UInt
public import NumLean.Kernel.Lib.Update
public import NumLean.Kernel.Lib.Update.Layout
public import NumLean.Kernel.Lib.Update.LayoutLemmas
public import NumLean.Kernel.Lib.UpdateLemmas

/-!
# Lib: kernels and the functions to call from kernels

The map of the folder. Each file `X.lean` holds kernels and their specification side, `XLemmas.lean` what they
compute (in every model) and that their launches are independent, `Internal/X.lean` the proofs.

## Functions to call from kernels

Each with a specification, an implementation and a proof.

| file | what it offers |
|---|---|
| `Prim` | the primitives `Lib.fma` and `Lib.tanh` |
| `Floor` | `Lib.floorIn lo hi`: the floor of a real whose range the caller proves |
| `UInt` | `u32`, `u64`: unsigned integers with modular arithmetic |
| `IVec` | `int[n]`: small arrays of integers |
| `LinAlg` | `matmul`, `matvec`, `transpose`, `outer`, `eye`, `det`, `inv`, written with `kernel_fn` |

## The kernels

The form of a kernel is `ElemKernel` (a work item returns the entry of the output at its own position),
`StoreKernel` (a work item stores to positions it computes, in place) or `Kernel` (**a work-group program**: work
items in groups, steps, shared memory). "Launched by" names the operation of `Kernel/Ops/`. "Runs on": `host` for a kernel
written for the order of the loops of a CPU; `device` for one that only an operation of `Kernel/Ops/` launches, for a
device backend (the reductions and products of `tensorRingOpsByLanes`, `Kernel/Ring/TensorRingOps.lean`), and
that the host does not launch; `both` for one that both launch. The kernels of the host are compiled with the library
(`Kernel/Host/Precompiled.lean`).

| file | kernels | what it computes | form | launched by | runs on |
|---|---|---|---|---|---|
| `Update` | `scalS` | `y := a * y` on one strided axis | `StoreKernel` | `Ops.scalAll` | both |
| `Update` | `gerS` | `A := alpha x yᵀ + A`, a work item per entry of a matrix with an offset and two strides | `StoreKernel` | `Ops.gerByEntry` | device |
| `Update/Layout` | `updN op r` | `y := op c y x` through two layouts of `r` axes (`axpy`, `mul`, `set`, `xpby`) | `StoreKernel` | `Ops.update` (`axpy`, `mul`, `copySlice`), `Ops.scatterOp` | both |
| `Update/Layout` | `scalN r` | `y := c * y` through a layout | `StoreKernel` | `Ops.scal` | both |
| `Update/Layout` | `axpySelfN r` | `d[dst] := a * d[src] + d[dst]`, two layouts of one buffer | `StoreKernel` | `Ops.axpySelf` | both |
| `Update/Layout` | `gerN r` | `A := alpha u vᵀ + A` through a layout, `u` and `v` row-major | `StoreKernel` | `Ops.gerGathered` | both |
| `GerRows` | `gerRows`, `gerCols` | the rank-one update of a matrix, a work item per row or per column | `StoreKernel` with a prelude | `Ops.gerByRows` | host |
| `Gather` | `gatherN r` | the entries a layout selects, row-major | `ElemKernel` | `Layout.gather` | both |
| `ScatterRed` | `scatterRedN p` | the ordered scatter-add, a work item per destination | `StoreKernel` | `Ops.scatterAdd` | both |
| `Reduce`, `Reduce/Run` | `sumLanes lg`, `sumLanes8` | the sum of a flat tensor by lanes and a halving tree | `Kernel` | `sumPartials`, `sumPartialsNew`: the second launch of `Ops.sumByLanes`, `Ops.dotByLanes` | device |
| `Reduce/Lanes` | `sumLanesN8`, `dotLanesN8`, `gemvLanesANc lg` | the sum, the dot product and `alpha * A x` by lanes through layouts | `Kernel` | `Ops.sumByLanes`, `Ops.dotByLanes`, `Ops.gemvNewByLanes` | device |
| `Reduce/Chunk` | `sumChunkN4`, `dotChunkN4`, `gemvChunkN4`, `gemvMatChunk4`, `gemvMatSet4` | the same reductions by `16` lanes over consecutive memory | `Kernel` | `Ops.sumByChunks`, `Ops.dotByChunks`, `Ops.gemvNewByChunks` | host |
| `Reduce/Col`, `Reduce/ColRun` | `gemvCol tr`, `gemvColAdd tr` | `alpha * A x`, and `beta * y + alpha * A x` in place, for a matrix stored by columns: `tr` rows per group, column after column | `Kernel` | `Gemv.colNew` | host |
| `Gemm/Entry` | `gemmBatch` | a batch of matrix products, an entry per work item: the reference | `ElemKernel` | `Ops.gemmNew` | both |
| `Gemm/Entry` | `gemmEntryA` | `alpha` times one product, an entry per work item | `ElemKernel` | `Gemm.entries` | host |
| `Gemm/TileC` | `gemmTileC tm tn` | a `tm x tn` tile of one product of a batch per work item, the operands through their strides | `Kernel` | `Gemm.tiledC` | host |
| `Gemm/TileCP`, `Gemm/Packed` | `gemmPackB tn`, `gemmTileCP tm tn` | `B` packed into panels, and the tiles reading them | `Kernel` | `Gemm.packB`, `Gemm.tiledCP` | host |
| `Gemm/RegB` | `gemmRegB` | the register-blocked product of a batch, tiles in shared memory | `Kernel` | `Ops.gemmNewByBlocks` | device |
| `Gemm/Pipe` | `gemmPipe` | `gemmRegB` with the exact loads, pipelined | `Kernel` | `Ops.gemmNewByBlocks` | device |
| `Gemm/Tiled` | `gemmTiled ts` | the simplest product as a work-group program | `Kernel` | no operation: an example and a test kernel | |

`Gemm.lean` relates the variants of the matrix product, `Reduce.lean` those of the reductions; each also holds
what the files of its folder share (the fold `Gemm.entry` and the positions of the work items; the lane programs
and the halving tree).

## Where launches live

A launch on tensors that is the reference of a family, and needs a proof that only the family has, is declared in
`Lib/` after that proof: `sumPartials` (`Reduce/Run.lean`), `Gemm.entries` and `Gemm.tiledC` (`Gemm/Entry.lean`),
`Gemm.packB` and `Gemm.tiledCP` (`Gemm/Packed.lean`), `Gemv.colNew` (`Reduce/ColRun.lean`), `Layout.gather`
(`Gather.lean`). The operations on NumLean's tensors and layouts (which kernel, which operands to gather, which
scaling) are in `Kernel/Ops/`.

## Names

Suffixes of the name of a kernel:

| suffix | meaning | examples |
|---|---|---|
| `N` | through layouts of any rank; the rank is an argument | `updN`, `sumLanesN`, `gatherN` |
| `S` | on an offset and strides given as numbers: one axis, or the two of a matrix | `scalS`, `gerS` |
| a digit after `Lanes`, `Chunk` | `lg`: a group has `2 ^ lg` lanes | `sumLanesN8` (`256`), `gemvChunkN4`, `gemvMatChunk4` (`16`) |
| a number after `gemmRegB`, `gemmPipe` | the side of the block of a work-group | `gemmRegB128`, `gemmPipe64` (`Kernel/Ops/GemmBlocks.lean`) |
| `e`, `x` after that number | the loads element by element at the edges; the exact loads | `gemmRegB128e`, `gemmRegB32x` |
| `8x48` | the size `tm x tn` of a tile of the host | `gemmTileC8x48` |
| `A` | `alpha` is a parameter of the kernel, which stores `alpha` times its sum | `gemmEntryA`, `gemvLanesAN` |
| `B` in `gemmRegB` | the product of a batch of matrices in one launch | `gemmRegB` |
| `C` in `gemmTileC` | the tile for a CPU: one work item per group, no shared memory | `gemmTileC` |
| `CP` | `gemmTileC` reading `B` from packed panels | `gemmTileCP`, `Gemm.tiledCP` |
| `c` | `gemvLanesAN lg` taken from the table of its number of lanes | `gemvLanesANc` |
| `K` | the `Kernel` of a store kernel, as a constant | `gerRowsK`, `gerColsK` |

Letters and digits in the names of the pieces of a lane program (`Reduce.lean`, `Reduce/Lanes.lean`,
`Reduce/Chunk.lean`):

* `U` (`Reduce.sigU`, `Reduce.lanesStepU`): the general form, the count and the update of a lane given by the
  caller; `F` (`Reduce.lanesStepF`, `Reduce.lanesBodyF`): the last step stores an expression `fin` of the value of
  the group; `V` (`Reduce.lanesStepV`): the last step stores the value itself;
* `0`, `1` in `Reduce.lanesStep0`, `Reduce.lanesStep1`: the first and the last step of a lane program over a
  layout;
* `0`, `1`, `U` in `Reduce.liftC0`, `Reduce.liftC1`, `Reduce.liftCU`: a parameter as seen by a step outside the
  loop of the group, by the step of that loop, and by the bound of the loop;
* `0`, `1` in `Update.lift0`, `Update.lift1`: the number of real parameters in front of the integers.

## The kernel object, built once

A backend keeps what it knows about a kernel (its text, its compiled code, its bounds) by the kernel object, so a
launch must hand it the same object every time (`Kernel/Run/Cached.lean`). The spellings:

| spelling | what it is | kernels |
|---|---|---|
| `X.built` | the `Kernel` of a per-element or store kernel `X`, a constant | `scalS.built`, `gerS.built`, `gemmBatch.built`, `gemmEntryA.built` |
| `X.built r`, `X.built.cached r` | the same for a family indexed by the rank, from the table `X.table` of the first ranks (`Cached.table`); the compiled `X.built` is `X.built.cached` | `updN`, `scalN`, `axpySelfN`, `gerN`, `gatherN`, `scatterRedN` |
| `X8 r`, `X8.cached r` | a family of `Kernel`s with its number of lanes fixed, from `X8.table` | `sumLanesN8`, `dotLanesN8`, `gemvLanesAN8`, `sumChunkN4`, `dotChunkN4`, `gemvChunkN4` |
| `XK` | the `Kernel` of a store kernel `X`, a constant | `gerRowsK`, `gerColsK` |
| a plain constant | a `Kernel` with its sizes fixed | `sumLanes8`, `gemvMatChunk4`, `gemvMatSet4`, `gemmRegB128`, `gemmTileC8x48` |
-/
