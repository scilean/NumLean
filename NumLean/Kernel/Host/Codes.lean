module

public import NumLean.Kernel.Complex.Lib.Strip
public import NumLean.Kernel.Complex.Ops
public import NumLean.Kernel.Host.Front
public import NumLean.Kernel.Host.Lib.GemvMat
public import NumLean.Kernel.Lib.Gemm.Entry
public import NumLean.Kernel.Lib.Gemm.Packed
public import NumLean.Kernel.Lib.Reduce.ColRun
public import NumLean.Kernel.Ops.Axpy
public import NumLean.Kernel.Ops.Gemm
public import NumLean.Kernel.Ops.Gemv
public import NumLean.Kernel.Ops.Ger
public import NumLean.Kernel.Ops.Scatter
public import NumLean.Kernel.Ops.Update

/-!
# The tables of compiled code of the host

A compiled operation of the host takes the compiled code of the kernels it launches as an argument: a structure
of `Host.Code`s and `Host.Family`s at the scalar `R`, so that one text serves `Float32` and `Float64`. The
structures, by the operations that take them:

| structure | kernels | operations |
|---|---|---|
| `Host.LibCodes R` | the updates, scatters, gathers and the batched product of the library | `Host/Ops.lean` |
| `Host.ChunkCodes R` | the reductions in the order of the host | `Host/ReduceFast.lean`, `Host/GemvMat.lean` |
| `Host.MatCodes R` | the matrix-vector product of a matrix | `Host/GemvMat.lean` |
| `Host.GerCodes R` | the rank-one update of a matrix | `Host/GerRows.lean` |
| `Host.Tile R`, `Host.TileCodes R` | the tiles of the matrix product (`Tile.fits`, `TileCodes.pick`) | `Host/GemmFast.lean` |
| `Host.XCodes R` | `axpySelfN`, and the two above | `Host/Direct.lean` |
| `Host.CxStrip R`, `Host.CxVStrip R`, `Host.CxCodes R` | the complex kernels (`pickStrip`, `pickVStrip`) | `Host/Complex/Ops.lean` |

Their values at `Float32` and `Float64` (`Host.codes32`, `Host.tiles64`, `Host.cxCodes32`, …) are in
`Host/Lib.lean`. The launches on the operands of one axis are the class `Host.Direct R` (`Host/Direct.lean`), with
its instances in `Host/Lib/Direct.lean`: a class, so that an operation over it is compiled per scalar (the IR
tests `Tests/Kernel/Host/DirectIR.lean`, `CallerIR.lean` pin that). There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor NumLean.KernelLang.Ops

variable {R Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-! ### The kernels of the library -/

/-- **The compiled code of the kernels of the library** at the scalar `R`: every kernel that an operation of
`Ops/` launches. -/
structure LibCodes (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- `y := a x + y` through two layouts of `r` axes, `updN .axpy` (`Ops.axpy`). -/
  updAxpy : Family (fun r => (updN .axpy r).toKernel) R
  /-- The entry-wise product through two layouts of `r` axes, `updN .mul` (`Ops.mul`). -/
  updMul : Family (fun r => (updN .mul r).toKernel) R
  /-- A row-major operand into a layout of `r` axes, `updN .set r true` (`Ops.scatterR`). -/
  updSetRow : Family (fun r => (updN .set r true).toKernel) R
  /-- The fused `c * y + x`, a row-major operand into a layout of `r` axes, `updN .xpby r true`
  (`Ops.scatterAddR`). -/
  updXpbyRow : Family (fun r => (updN .xpby r true).toKernel) R
  /-- `y := a y` through a layout of `r` axes, with the one buffer `y` (`Ops.scal`). -/
  scalN : Family (fun r => (scalN r).toKernel) R
  /-- The rank-one update through a layout of `r` axes (`Ops.gerGathered`). -/
  gerN : Family (fun r => (gerN r).toKernel) R
  /-- `y := a * y` (`Ops.scalAll`). -/
  scalS : Code scalS.toKernel R
  /-- The entries a layout of `r` axes selects (`Layout.gather`). -/
  gatherN : Family (fun r => (gatherN r).toKernel) R
  /-- The batched matrix product, entry by entry (`Host.gemmNewTile` with a batch). -/
  gemmBatch : Code gemmBatch.toKernel R

/-- **The compiled code of the reductions for the host** at the scalar `R`: the kernels that the operations of
`Ops/Reduce.lean` launch. -/
structure ChunkCodes (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- The sum through a layout of `r` axes (`Ops.sumByChunks`). -/
  sumChunkN4 : Family sumChunkN4 R
  /-- The dot product through two layouts of `r` axes (`Ops.dotByChunks`). -/
  dotChunkN4 : Family dotChunkN4 R
  /-- The rows of a matrix-vector product through a layout of `r` axes (`Ops.gemvRowsByChunks`). -/
  gemvChunkN4 : Family gemvChunkN4 R

/-! ### Matrices -/

/-- **The compiled code of the rows of a matrix through any layout** at the scalar `R`: the kernel that
`Ops.gemvRowsMat` launches. -/
structure MatCodes (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- The rows of `A x` from the offsets and strides of a matrix and a vector (`Ops.gemvRowsMat`). -/
  gemvMatChunk4 : Code gemvMatChunk4 R
  /-- The same kernel without the build for wider vectors. -/
  gemvMatChunk4Narrow : Code gemvMatChunk4Narrow R
  /-- `alpha * A x` stored through a layout, in one launch (`Ops.gemvNewMat`, `Ops.gemvSetMat`). -/
  gemvMatSet4 : Code gemvMatSet4 R
  /-- The same kernel without the build for wider vectors. -/
  gemvMatSet4Narrow : Code gemvMatSet4Narrow R
  /-- `alpha * A x` of a matrix stored by columns, `32` rows per group (`Gemv.colNew`). -/
  col : Code (gemvCol 32) R

/-- **The compiled code of the kernels of the rank-one update of a matrix** at the scalar `R`. -/
structure GerCodes (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- The update by rows (`Ops.gerRowsMat`). -/
  rows : Code gerRows.toKernel R
  /-- The update by columns (`Ops.gerColsMat`). -/
  cols : Code gerCols.toKernel R

/-- **One size of tile with its compiled kernels** at the scalar `R`: `gemmTileC tm tn`, and the same tiles on
packed panels of `B` (`gemmTileCP tm tn`) with the kernel of the panels (`gemmPackB tn`). -/
structure Tile (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- The rows of a tile. -/
  tm : Nat
  /-- The columns of a tile. -/
  tn : Nat
  /-- A tile has a row. -/
  tm_pos : 0 < tm
  /-- A tile has a column. -/
  tn_pos : 0 < tn
  /-- The compiled tiles. -/
  code : Code (gemmTileC tm tn) R
  /-- The compiled tiles on packed panels of `B`. -/
  pcode : Code (gemmTileCP tm tn) R
  /-- The compiled kernel of the panels. -/
  pack : Code (gemmPackB tn) R

/-- A matrix of `I x J` has room for a tile. -/
def Tile.fits (T : Tile R) (I J : Nat) : Bool := decide (T.tm ≤ I) && decide (T.tn ≤ J)

/-- **The compiled code of the fast matrix product** at the scalar `R`. -/
structure TileCodes (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- The CPU that runs has 512-bit vectors. Any value gives the same product. -/
  wide : Bool
  /-- The tiles for 512-bit vectors: three vectors a row, 24 of the 32 registers. -/
  big : Tile R
  /-- The tiles for 512-bit vectors and a matrix without room for `big`. -/
  small : Tile R
  /-- The tiles for 256-bit vectors: 12 of the 16 registers. -/
  narrow : Tile R
  /-- One entry per work item: a matrix without room for a tile. -/
  entry : Code gemmEntryA.toKernel R
  /-- The kernels of the library: the gathers and the batched product. -/
  lib : LibCodes R
  /-- The work (`I J K`) from which the tiles read `B` from packed panels (`Host.Ops.tiledCP`). Any value gives
  the same product; a tuning entry (`gemmPack`, `Host.Tuning`). -/
  packFrom : Nat
  /-- The rows of tiles per block of the packed product (`Gemm.rowBlocks`, `Host.Ops.tiledCP`): a block is
  multiplied by every panel of `B` before the next one, so that its rows of `A` stay in the cache. Any value gives
  the same product; a tuning entry (`gemmRowBlock`, `Host.Tuning`). -/
  rowBlock : Nat

/-- **The tiles of a matrix of `I x J`**: for 512-bit vectors when the CPU has them (`big`, else `small`), for
256-bit vectors otherwise (`narrow`); none when the matrix has no room for a tile. -/
def TileCodes.pick (L : TileCodes R) (I J : Nat) : Option (Tile R) :=
  if L.wide && L.big.fits I J then some L.big
  else if L.wide && L.small.fits I J then some L.small
  else if L.narrow.fits I J then some L.narrow
  else none

/-- **The compiled code of the kernels that the operations of `Host/Ops.lean` do not launch**, at the scalar `R`:
the update of one buffer through two layouts (`Host.Ops.axpySelf`), the rank-one update of a matrix
(`Host.Ops.gerByRows`) and the matrix-vector product of a matrix (`Host.Ops.gemvByChunks`). -/
structure XCodes (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- `data[dst] := a * data[src] + data[dst]` through two layouts of `r` axes (`Host.Ops.axpySelf`). -/
  axpySelfN : Family (fun r => (axpySelfN r).toKernel) R
  /-- The rank-one update of a matrix, by rows and by columns (`Host.Ops.gerByRows`). -/
  ger : GerCodes R
  /-- The matrix-vector product of a matrix through any layout (`Host.Ops.gemvByChunks`, `Host.Ops.gemvNewByChunks`). -/
  mat : MatCodes R

/-! ### The complex scalars -/

/-- **One width of strip with its compiled kernels** at the real scalar `R`: `cgemmStrip conjA conjB tn` for the
four values of the flags, and `cuntile tn`. -/
structure CxStrip (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- The entries of a strip. -/
  tn : Nat
  /-- A strip has an entry. -/
  tn_pos : 0 < tn
  /-- The compiled strips. -/
  strip : (conjA conjB : Bool) → Code (cgemmStrip conjA conjB tn).toKernel R
  /-- The compiled reading of the product from the strips. -/
  untile : Code (cuntile tn).toKernel R

/-- **The strips of a product with `J` columns**: the first of the list whose strip is not wider than the
product; none when no strip fits. -/
def pickStrip {R Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
    [ArrayType Rs R] (l : List (CxStrip R)) (J : Nat) : Option (CxStrip R) :=
  l.find? fun S => decide (S.tn ≤ J)

/-- **One height of strip of the matrix-vector product with its compiled kernels** at the real scalar `R`:
`cgemvStrip conjA tm` for the two values of the flag, and `cuntileV tm`. -/
structure CxVStrip (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- The rows of a strip. -/
  tm : Nat
  /-- A strip has a row. -/
  tm_pos : 0 < tm
  /-- The compiled strips. -/
  strip : (conjA : Bool) → Code (cgemvStrip conjA tm).toKernel R
  /-- The compiled reading of the product from the strips. -/
  untile : Code (cuntileV tm).toKernel R

/-- **The strips of a matrix-vector product with `I` rows**: the first of the list whose strip is not higher than
the product; none when no strip fits. -/
def pickVStrip {R Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
    [ArrayType Rs R] (l : List (CxVStrip R)) (I : Nat) : Option (CxVStrip R) :=
  l.find? fun S => decide (S.tm ≤ I)

/-- **The compiled code of the complex kernels of the library** at the real scalar `R`: every kernel that an
operation of `Complex/Ops.lean` and `Complex/Ops/Products.lean` launches. -/
structure CxCodes (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- The update `op` of complex entries through two layouts of `r` axes (`Ops.cupdFlat`). -/
  cupdN : (op : Cx.Op) → Family (fun r => (cupdN op r).toKernel) R
  /-- The complex entries a layout of `r` axes selects (`Cx.gather`). -/
  cgatherN : Family (fun r => (cgatherN r).toKernel) R
  /-- The complex outer product (`Cx.outer`). -/
  couterK : Code couterK.toKernel R
  /-- The complex matrix-vector product, row by row (`Ops.cgemvNewP`). -/
  cgemvK : (conjA : Bool) → Code (cgemvK conjA).toKernel R
  /-- The batched complex matrix product, entry by entry (`Ops.cgemmNewP`). -/
  cgemmK : (conjA conjB : Bool) → Code (cgemmK conjA conjB).toKernel R
  /-- The sesquilinear dot product by one work item (`Ops.cdotR`). -/
  cdotK : Code cdotK.toKernel R
  /-- The sum by one work item (`Ops.csumR`). -/
  csumK : Code csumK.toKernel R
  /-- The strips of the matrix product, the widest first (`Host.Ops.cgemmNewP`); a product with fewer columns
  than every strip runs `cgemmK`. -/
  strips : List (CxStrip R)
  /-- The strips of the matrix-vector product, the highest first (`Host.Ops.cgemvNewP`); a product with fewer
  rows than every strip runs `cgemvK`. -/
  vstrips : List (CxVStrip R)

end NumLean.KernelLang.Host
