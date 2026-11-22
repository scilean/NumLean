module

public import NumLean.Kernel.Host.Codes
public import NumLean.Kernel.Host.Lib.AxpySelf
public import NumLean.Kernel.Host.Lib.Complex
public import NumLean.Kernel.Host.Lib.ComplexStrip
public import NumLean.Kernel.Host.Lib.Gemm
public import NumLean.Kernel.Host.Lib.GemmTile
public import NumLean.Kernel.Host.Lib.GemvMat
public import NumLean.Kernel.Host.Lib.GemvCol
public import NumLean.Kernel.Host.Lib.GerRows
public import NumLean.Kernel.Host.Lib.ReduceChunk
public import NumLean.Kernel.Host.Lib.Update
public import NumLean.Kernel.Host.Tuning

/-!
# The kernels of the library, compiled on the host, and the tables of their code

Every kernel that a compiled operation of the host launches has compiled code at `Float32` and `Float64`:
`X.host32`, `X.host64`, a `Host.Code` for a kernel and a `Host.Family` for a family indexed by the number of axes
of a launch (members `0, …, 6`; a launch of a member beyond the table runs the semantics, with a message on
standard error). The `@[kernel_extern]` tags are in the files of `Host/Lib/`:

* `Lib/Update.lean`: `updN.axpy`, `updN.mul`, `updN.set`, `updN.setRow`, `updN.xpbyRow` (the one family
  `updN op r rowMajor`, per update and operand),
  `scalN`, `gerN`, `scalS`;
* `Lib/Gemm.lean`: `gatherN`, `gemmBatch`; `Lib/GemmTile.lean`: the tiles `gemmTileC…`, `gemmEntryA`;
* `Lib/ReduceChunk.lean`: `sumChunkN4`, `dotChunkN4`, `gemvChunkN4`; `Lib/GemvMat.lean`: `gemvMatChunk4`, `gemvMatSet4`
  (and their builds without the wide vectors);
* `Lib/GerRows.lean`: `gerRowsK`, `gerColsK`; `Lib/AxpySelf.lean`: `axpySelfN`;
* `Lib/Complex.lean`, `Lib/ComplexStrip.lean`: the complex kernels;
* `Lib/ScatterRed.lean`, `Lib/RealAction.lean`: the kernels of the ordered scatter-add and of the real action
  (`copySlice` launches `updN.set`).

**The tables of the compiled code** (the structures of `Host/Codes.lean`) at the two scalars are here:
`Host.codes32`, `codes64` (`LibCodes`), `chunkCodes32`, `…64`, `matCodes32`, `…64`, `gerCodes32`, `…64`,
`tiles32`, `tiles64` (`TileCodes`: the tiles for a CPU with AVX-512 and for 256-bit vectors), `xcodes32`, `…64`,
`cxCodes32`, `…64`. A compiled operation over a table at `Float64` is the operation of `Ops/` at `Float64`, compiled
(`Host.Ops.axpy Host.codes64 …` is `Ops.axpy`).

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

/-- **The compiled code of the kernels of the library at `Float32`.** -/
def codes32 : LibCodes Float32 where
  updAxpy := updN.axpy.host32
  updMul := updN.mul.host32
  updSetRow := updN.setRow.host32
  updXpbyRow := updN.xpbyRow.host32
  scalN := scalN.host32
  gerN := gerN.host32
  scalS := scalS.host32
  gatherN := gatherN.host32
  gemmBatch := gemmBatch.host32

/-- **The compiled code of the kernels of the library at `Float64`.** -/
def codes64 : LibCodes Float64 where
  updAxpy := updN.axpy.host64
  updMul := updN.mul.host64
  updSetRow := updN.setRow.host64
  updXpbyRow := updN.xpbyRow.host64
  scalN := scalN.host64
  gerN := gerN.host64
  scalS := scalS.host64
  gatherN := gatherN.host64
  gemmBatch := gemmBatch.host64

/-- **The compiled code of the reductions for the host at `Float32`.** -/
def chunkCodes32 : ChunkCodes Float32 where
  sumChunkN4 := sumChunkN4.host32
  dotChunkN4 := dotChunkN4.host32
  gemvChunkN4 := gemvChunkN4.host32

/-- **The compiled code of the reductions for the host at `Float64`.** -/
def chunkCodes64 : ChunkCodes Float64 where
  sumChunkN4 := sumChunkN4.host64
  dotChunkN4 := dotChunkN4.host64
  gemvChunkN4 := gemvChunkN4.host64

/-- **The compiled code of the rows of a matrix at `Float32`.** -/
def matCodes32 : MatCodes Float32 where
  gemvMatChunk4 := gemvMatChunk4.host32
  gemvMatChunk4Narrow := gemvMatChunk4Narrow.host32
  gemvMatSet4 := gemvMatSet4.host32
  gemvMatSet4Narrow := gemvMatSet4Narrow.host32
  col := gemvCol32.host32

/-- **The compiled code of the rows of a matrix at `Float64`.** -/
def matCodes64 : MatCodes Float64 where
  gemvMatChunk4 := gemvMatChunk4.host64
  gemvMatChunk4Narrow := gemvMatChunk4Narrow.host64
  gemvMatSet4 := gemvMatSet4.host64
  gemvMatSet4Narrow := gemvMatSet4Narrow.host64
  col := gemvCol32.host64

/-- **The compiled code of the kernels of the rank-one update of a matrix at `Float32`.** -/
def gerCodes32 : GerCodes Float32 where
  rows := gerRowsK.host32
  cols := gerColsK.host32

/-- **The compiled code of the kernels of the rank-one update of a matrix at `Float64`.** -/
def gerCodes64 : GerCodes Float64 where
  rows := gerRowsK.host64
  cols := gerColsK.host64

/-- **The compiled code of the fast matrix product at `Float32`**: tiles of `8 x 48` and `4 x 16` for a CPU with
AVX-512, of `6 x 16` otherwise; `B` packed into panels from the work of the tuning entry `gemmPack`
(`Host.Tuning.current`). -/
def tiles32 : TileCodes Float32 where
  wide := gemmTileC8x48.cpu ()
  big :=
    { tm := 8, tn := 48, tm_pos := by decide, tn_pos := by decide
      code := gemmTileC8x48.host32
      pcode := gemmTileCP8x48.host32
      pack := gemmPackB48.host32 }
  small :=
    { tm := 4, tn := 16, tm_pos := by decide, tn_pos := by decide
      code := gemmTileC4x16.host32
      pcode := gemmTileCP4x16.host32
      pack := gemmPackB16.host32 }
  narrow :=
    { tm := 6, tn := 16, tm_pos := by decide, tn_pos := by decide
      code := gemmTileC6x16.host32
      pcode := gemmTileCP6x16.host32
      pack := gemmPackB16.host32 }
  entry := gemmEntryA.host32
  lib := codes32
  packFrom := Tuning.current.f32.floor .gemmPack
  rowBlock := Tuning.current.f32.floor .gemmRowBlock

/-- **The compiled code of the fast matrix product at `Float64`**: tiles of `8 x 24` and `4 x 8` for a CPU with
AVX-512, of `6 x 8` otherwise; `B` packed into panels from the work of the tuning entry `gemmPack`. -/
def tiles64 : TileCodes Float64 where
  wide := gemmTileC8x24.cpu ()
  big :=
    { tm := 8, tn := 24, tm_pos := by decide, tn_pos := by decide
      code := gemmTileC8x24.host64
      pcode := gemmTileCP8x24.host64
      pack := gemmPackB24.host64 }
  small :=
    { tm := 4, tn := 8, tm_pos := by decide, tn_pos := by decide
      code := gemmTileC4x8.host64
      pcode := gemmTileCP4x8.host64
      pack := gemmPackB8.host64 }
  narrow :=
    { tm := 6, tn := 8, tm_pos := by decide, tn_pos := by decide
      code := gemmTileC6x8.host64
      pcode := gemmTileCP6x8.host64
      pack := gemmPackB8.host64 }
  entry := gemmEntryA.host64
  lib := codes64
  packFrom := Tuning.current.f64.floor .gemmPack
  rowBlock := Tuning.current.f64.floor .gemmRowBlock

/-- **The codes of `Host.XCodes` at `Float32`.** -/
def xcodes32 : XCodes Float32 where
  axpySelfN := axpySelfN.host32
  ger := gerCodes32
  mat := matCodes32

/-- **The codes of `Host.XCodes` at `Float64`.** -/
def xcodes64 : XCodes Float64 where
  axpySelfN := axpySelfN.host64
  ger := gerCodes64
  mat := matCodes64

/-- **The compiled code of the complex kernels of the library at `Float32`** (the parts of `Complex32`). -/
def cxCodes32 : CxCodes Float32 where
  cupdN := cupdN.host32
  cgatherN := cgatherN.host32
  couterK := couterK.host32
  cgemvK := cgemvK.host32
  cgemmK := cgemmK.host32
  cdotK := cdotK.host32
  csumK := csumK.host32
  strips :=
    [{ tn := 32, tn_pos := by decide, strip := cgemmStrip.wide32, untile := cuntile.u32.host32 },
     { tn := 16, tn_pos := by decide, strip := cgemmStrip.host32, untile := cuntile.u16.host32 }]
  vstrips := [{ tm := 8, tm_pos := by decide, strip := cgemvStrip.host32, untile := cuntileV.u8.host32 }]

/-- **The compiled code of the complex kernels of the library at `Float64`** (the parts of `Complex64`). -/
def cxCodes64 : CxCodes Float64 where
  cupdN := cupdN.host64
  cgatherN := cgatherN.host64
  couterK := couterK.host64
  cgemvK := cgemvK.host64
  cgemmK := cgemmK.host64
  cdotK := cdotK.host64
  csumK := csumK.host64
  strips := [{ tn := 16, tn_pos := by decide, strip := cgemmStrip.host64, untile := cuntile.u16.host64 }]
  vstrips := [{ tm := 8, tm_pos := by decide, strip := cgemvStrip.host64, untile := cuntileV.u8.host64 }]

end NumLean.KernelLang.Host
