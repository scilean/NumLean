module

public import NumLean.Kernel.Lib.Gather
public import NumLean.Kernel.Lib.GatherLemmas
public import NumLean.Kernel.Lib.Gemm
public import NumLean.Kernel.Lib.Gemm.Entry
public import NumLean.Kernel.Lib.Gemm.EntryLemmas
public import NumLean.Kernel.Lib.Gemm.Packed
public import NumLean.Kernel.Lib.Gemm.PackedLemmas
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
public import NumLean.Kernel.Lib.Internal.Gemm.RegB
public import NumLean.Kernel.Lib.Internal.Gemm.TileC
public import NumLean.Kernel.Lib.Internal.Gemm.TileCP
public import NumLean.Kernel.Lib.Internal.Gemm.Packed
public import NumLean.Kernel.Lib.Internal.Gemm.Tiled
public import NumLean.Kernel.Lib.Internal.GerRows
public import NumLean.Kernel.Lib.Internal.Map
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
public import NumLean.Kernel.Lib.Map
public import NumLean.Kernel.Lib.MapLemmas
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

**Functions to call from kernels**, with a specification, an implementation and a proof: `Prim` (the primitives
`Lib.fma`, `Lib.tanh`), `UInt` (unsigned integers with modular arithmetic), `IVec` (small arrays of integers),
`LinAlg` (`matmul`, `matvec`, `transpose`, `outer`, `eye`, `det`, `inv`).

**The kernels**, by family. Each file `X.lean` holds the kernels and their specification side, `XLemmas.lean`
what they compute (in every model) and that their launches are independent, `Internal/X.lean` the proofs.

| family | kernels | written for | launched by |
|---|---|---|---|
| `Update` | `scalS`, `gerS`: strided, one axis | both | `Ops.scalAll`, `Ops/Ger.lean` |
| `Update/Layout` | `updN op r`, `scalN r`, `axpySelfN r`, `gerN r`: through layouts of any rank | both | `Ops/Axpy`, `Update`, `Ger`; `Host/Ops.lean` |
| `GerRows` | `gerRows`, `gerCols`: the rank-one update by rows, by columns | the host | `Ops/Ger.lean`, `Host/GerRows.lean` |
| `Gather` | `gatherN r`; the launch `Layout.gather` | both | the operations that gather an operand |
| `ScatterRed` | `scatterRedN p`: the ordered scatter-add | both | `Ops/ScatterAdd.lean` |
| `Reduce`, `Reduce/Run` | `sumLanes`, `sumLanes8`; the launch `sumPartials` | a device | `Ops.sumR` |
| `Reduce/Lanes` | `sumLanesN8`, `dotLanesN8`, `gemvLanesN8`, `gemvLanesAN8` | a device | `Ops/Reduce.lean`, `Ops/Gemv.lean` |
| `Reduce/Chunk` | `sumChunkN4`, `dotChunkN4`, `gemvChunkN4`, `gemvMatChunk4`, `gemvMatSet4` | the host | `Ops/Reduce.lean`, `Ops/Gemv.lean` |
| `Reduce/Col`, `Reduce/ColRun` | `gemvCol tr`: a block of `tr` rows of a matrix stored by columns per work item; the launch `Gemv.colNew` | the host | `Host/GemvMat.lean` |
| `Gemm/Tiled` | `gemmTiled ts`: a work-group program with tiles in shared memory | a device | tests, examples |
| `Gemm/RegB` | `gemmRegB`: register-blocked, a batch per launch | a device | `Ops.gemmNewD` |
| `Gemm/TileC` | `gemmTileC tm tn`: a tile of the product per work item | the host | `Host/GemmFast.lean` |
| `Gemm/Entry` | `gemmBatch`, `gemmEntryA`: an entry per work item; the launches `Gemm.entries`, `Gemm.tiledC` | both | `Ops.gemmNewR`, `Host/GemmFast.lean` |
| `Gemm/TileCP`, `Gemm/Packed` | `gemmPackB tn`, `gemmTileCP tm tn`: `B` packed into panels, the tiles reading them; the launches `Gemm.packB`, `Gemm.tiledCP` (the entries of `Gemm.tiledC`) | the host | `Host/GemmFast.lean` |
| `Map` | `MapExpr.elemKernel`: the kernel of an element-wise map | both | `Ops/Map.lean`, `Host/Map.lean` |

`Reduce.lean` and `Gemm.lean` hold what the files of their folder share: the lane programs (`Reduce.lanesBodyF`)
and the halving tree, the positions of the work items and the fold `Gemm.entry`.

**Where launches live.** A launch on tensors that is the reference of a family, and needs a proof that only the
family has, is declared in `Lib/` after that proof (`sumPartials` in `Reduce/Run.lean`, `Gemm.entries` and
`Gemm.tiledC` in `Gemm/Entry.lean`, `Layout.gather` in `Gather.lean`). The operations on NumLean's tensors and
layouts (which kernel, which operands to gather, which scaling) are in `Ops/`, their compiled versions in `Host/`.

**Names.** `N` after the name of a kernel: through layouts of any rank (`sumLanesN`, `updN`). A digit after it:
`lg`, the logarithm of the number of lanes of a group (`sumLanesN8`: `2 ^ 8 = 256` lanes; `gemvChunkN4`,
`gemvMatChunk4`: `16`). The tiles of the host are named by their size (`gemmTileC8x48`: `8 x 48` entries,
`Host/Lib/GemmTile.lean`). A second compiled copy of a kernel, without the build for wide vectors, is `…Narrow`
(`gemvMatChunk4Narrow`, `Host/Lib/GemvMat.lean`).

A family of kernels indexed by the number of axes builds the kernels of the ranks `0, …, 8` once, in a table
(`Run/Cached.lean`): `X.built r` (for a store or per-element kernel `X r`) or `X r` (for a kernel) is the same
object at every call.
-/
