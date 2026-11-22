module

public import NumLean.Kernel.Host.GemmFast
public import NumLean.Kernel.Host.ReduceFast
public import NumLean.Kernel.Ops.Gemv

/-!
# The matrix-vector product of a matrix through any layout, with compiled launches

The operations of `Ops/Gemv.lean` with every launch replaced by the compiled launch, as `Host/ReduceFast.lean`
does for the operations of `Ops/Reduce.lean`.

`Host.MatCodes R` is the compiled code of `gemvMatChunk4` and of `gemvMatSet4` at the scalar `R`, each in its two
builds (`Host/Lib/GemvMat.lean`): with the build for AVX-512, which the launch takes when the columns of the
matrix and the vector have the stride `1` (consecutive memory: vector loads), and without it, which the launch
takes for other strides (the entries of a block are loaded one by one, which the build for AVX-512 does more
slowly, with gather instructions). `Host.matCodes32`, `Host.matCodes64` (`Host/Lib.lean`) are the two values.

| `Ops/` | compiled form | launches for a matrix |
|---|---|---|
| `Ops.gemvRowsMat`, `Ops.gemvNewMat`, `Ops.gemvSetMat` | `Host.Ops.gemvRowsMat M`, `gemvNewMat M`, `gemvSetMat M` | 1 |
| `Ops.gemvRowsByChunksMat` | `Host.Ops.gemvRowsByChunksMat M L C` | 1 |
| `Ops.gemvNewByChunks` | `Host.Ops.gemvNewByChunks M L C` | 1 |
| `Ops.gemvByChunks` | `Host.Ops.gemvByChunks M L C` | 1 without `beta`, 2 with it |

`L : Host.LibCodes R` and `C : Host.ChunkCodes R` are the codes of `Host/Ops.lean` and `Host/ReduceFast.lean`:
with `beta` the product is added to `beta * y` through the layout of `y` by a kernel of the library, and for
shapes that are not a matrix (`rows` or `cols` of another rank than one axis) the operations launch
`gemvChunkN4` (`Host/ReduceFast.lean`), scale the rows and store them through a layout.

**For a matrix `x` is read where it is**, through its offset and stride, unless the columns of the matrix have
the stride `1` and `x` has not (`Host.Ops.xGather`): then `x` is gathered first, so that the launch reads both
with vector loads.
**For other shapes `x` is not gathered when its layout is row-major from position `0`** (`Layout.plain`,
`Host.Ops.rowMajorBuf` of `Host/GemmFast.lean`); another layout of `x` is gathered first.

The launches run the C with 64-bit integers (`Host.Compiled.runAt`), from which the C compiler makes the `16`
loads of a block of consecutive entries vector loads.

Each is equal to `Ops.gemvRowsByChunks`, `Ops.gemvNewByChunks`, `Ops.gemvByChunks`, through any instance of `KernelOps R`
(`Host.Ops.Lemmas.gemvRowsByChunksMat_eq`, `gemvNewByChunks_eq`, `gemvByChunks_eq` in `Host/GemvMatLemmas.lean`). There are no theorems
here.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor NumLean.KernelLang.Ops

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

end

namespace Ops

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- `Ops.gemvRowsMat` with the compiled launch: **the rows of `A x` for a matrix through any layout**, into
`zero`; `x` is read through its layout. The two branches launch the same kernel: the code with the build for
AVX-512 for consecutive memory, the code without it for other strides. -/
def gemvRowsMat (M : MatCodes R) {I K an xn : Nat} (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) : R^[I] :=
  if Layout.colStride amap == 1 && Layout.leafStride xmap == 1 then
    M.gemvMatChunk4.run
      ((K : Int), Env.ints (matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap)
        (Layout.leafStride xmap)) 5)
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] zero
      (Reduce.Lemmas.gemvMatChunk_independent 4 _ _ _ _ I I)
  else
    M.gemvMatChunk4Narrow.run
      ((K : Int), Env.ints (matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap)
        (Layout.leafStride xmap)) 5)
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] zero
      (Reduce.Lemmas.gemvMatChunk_independent 4 _ _ _ _ I I)

/-- **The matrix is stored by columns** (its rows have the stride `1`, its columns another one) and has at least
`32` rows: the fresh product runs `gemvCol 32` (`Gemv.colNew`), which reads `32` consecutive entries of a column
at a time, instead of a row per group with a new line of the cache at every term. -/
@[inline] def colOK {I K an : Nat} (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) : Bool :=
  Layout.rowStride amap == 1 && Layout.colStride amap != 1 && decide (32 ≤ I)

/-- `Ops.gemvNewMat` with the compiled launch: **the fresh product `alpha * A x` of a matrix through any
layout**, into `zero`: one launch. For a matrix stored by columns (`colOK`) `gemvCol 32`; otherwise
`gemvMatSet4`, whose two branches launch the same kernel, as in `gemvRowsMat`. -/
def gemvNewMat (M : MatCodes R) {I K an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) :
    R^[I] :=
  if colOK amap then
    M.col.run ((I : Int), ((K : Int), (Layout.offZ amap, (Layout.colStride amap, (Layout.offZ xmap,
        (Layout.leafStride xmap, (alpha, ())))))))
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [(I + 32 - 1) / 32] zero
      (Gemv.Lemmas.col_independent 32 I K _ _ _ _ alpha _ _ _ I)
  else if Layout.colStride amap == 1 && Layout.leafStride xmap == 1 then
    M.gemvMatSet4.run
      (Reduce.paramsS (K : Int) (matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap)
        (Layout.offZ xmap) (Layout.leafStride xmap)) 0 1 alpha)
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] zero
      (Reduce.Lemmas.gemvMatSet_independent 4 _ _ 0 1 alpha _ _ I I fun g g' _ _ h => by omega)
  else
    M.gemvMatSet4Narrow.run
      (Reduce.paramsS (K : Int) (matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap)
        (Layout.offZ xmap) (Layout.leafStride xmap)) 0 1 alpha)
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] zero
      (Reduce.Lemmas.gemvMatSet_independent 4 _ _ 0 1 alpha _ _ I I fun g g' _ _ h => by omega)

/-- `Ops.gemvSetMat` with the compiled launch: **`y := alpha * A x` of a matrix through layouts**, the entries of
`y` outside the layout kept: one launch, into `y`. -/
def gemvSetMat (M : MatCodes R) {I K an xn yn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (y : R^[yn])
    (ymap : Layout (.leaf I) h(yn)) (hy : ymap.Injective) : R^[yn] :=
  if Layout.colStride amap == 1 && Layout.leafStride xmap == 1 then
    M.gemvMatSet4.run
      (Reduce.paramsS (K : Int) (matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap)
        (Layout.offZ xmap) (Layout.leafStride xmap)) (Layout.offZ ymap) (Layout.leafStride ymap) alpha)
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] y
      (Reduce.Lemmas.gemvMatSet_independent 4 _ _ _ _ alpha _ _ I yn (Layout.Lemmas.vec_inj ymap hy))
  else
    M.gemvMatSet4Narrow.run
      (Reduce.paramsS (K : Int) (matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap)
        (Layout.offZ xmap) (Layout.leafStride xmap)) (Layout.offZ ymap) (Layout.leafStride ymap) alpha)
      (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] y
      (Reduce.Lemmas.gemvMatSet_independent 4 _ _ _ _ alpha _ _ I yn (Layout.Lemmas.vec_inj ymap hy))

/-- **`x` is gathered first** for a matrix whose columns have the stride `1` and a vector that has not: the
launch then reads both with vector loads (`gemvMatChunk4`), and the gather is one pass over `K` entries. A
strided `x` otherwise sends the whole product to the build that loads every entry by itself: on an i7-9750H at
`1000 x 1000` (`Float32`) 499 us against 92 us. -/
@[inline] def xGather {I K an xn : Nat} (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (xmap : Layout (.leaf K) h(xn)) : Bool :=
  Layout.colStride amap == 1 && Layout.leafStride xmap != 1

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

/-- The launch of `gemvChunkN4` on a vector given as a buffer `gx` that is read row-major: the tensor of `x`
itself or its gathered entries (`Host.Ops.rowMajorBuf`). The integers of the launch are computed once
(`Host.axesIntsArr`). -/
def gemvRowsByChunksBuf (C : ChunkCodes R) {an : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (gx : AnyBuf R .real) (zero : R^[rows.numel]) : R^[rows.numel] :=
  let ax := Layout.axes1 amap
  let a := axesIntsArr (ax.map (·.1)) (Layout.offZ amap :: Axes.strides ax 0)
  C.gemvChunkN4.run (ax.map (·.1)).length ((cols.numel : Int), Env.ints (fun j => a.getD j 0) _)
    (AnyBuf.ofTensor A, (gx, ())) [rows.numel] zero
    (Reduce.Lemmas.gemvChunkN_independent 4 _ _ _ _ _ rows.numel rows.numel)

/-- `Ops.gemvRowsByChunksMat` with the compiled launches: **the rows of `A x`, row-major over `rows`, into `zero`**. For a
matrix one launch of `gemvMatChunk4`; for other shapes one launch of `gemvChunkN4`, after a gather of `x` unless
its layout is row-major from position `0`. -/
def gemvRowsByChunksMat (M : MatCodes R) (L : LibCodes R) (C : ChunkCodes R) {an xn : Nat} (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) :
    R^[rows.numel] :=
  match rr, rc, rows, cols, amap, xmap, zero with
  | .leaf, .leaf, .leaf _, .leaf K, amap, xmap, zero =>
    if xGather amap xmap then gemvRowsMat M A amap (gather L x xmap) (Layout.rowMajor (.leaf K)) zero
    else gemvRowsMat M A amap x xmap zero
  | _, _, _, _, amap, xmap, zero => gemvRowsByChunksBuf C A amap (rowMajorBuf L x xmap) zero

/-- `Ops.gemvNewByChunks` with the compiled launches: **the fresh product `alpha * A x`, row-major over `rows`**. For
a matrix one launch (`gemvNewMat`, on the gathered `x` when `xGather`); for other shapes the rows of `gemvChunkN4`,
scaled. The tensor of zeros the launch stores into is made here. -/
def gemvNewByChunks (M : MatCodes R) (L : LibCodes R) (C : ChunkCodes R) {an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) : R^[rows.numel] :=
  match rr, rc, rows, cols, amap, xmap with
  | .leaf, .leaf, .leaf _, .leaf K, amap, xmap =>
    if xGather amap xmap then
      gemvNewMat M alpha A amap (gather L x xmap) (Layout.rowMajor (.leaf K)) (Tensor.replicate 0)
    else gemvNewMat M alpha A amap x xmap (Tensor.replicate 0)
  | _, _, _, _, amap, xmap =>
    scalAll L alpha (gemvRowsByChunksBuf C A amap (rowMajorBuf L x xmap) (Tensor.replicate 0))

/-- `Ops.gemvByChunks` with the compiled launches: **`y := alpha A x + beta y` through layouts of any rank**. For a
matrix: without `beta` one launch (`gemvSetMat`), with `beta` two (`gemvNewMat`, then the fused addition to
`beta * y` through the layout of `y`). For other shapes the rows of `gemvChunkN4`, scaled and stored through the
layout of `y`. The tensor of zeros a launch stores into is made here. -/
def gemvByChunks (M : MatCodes R) (L : LibCodes R) (C : ChunkCodes R) {an xn yn : Nat} (alpha : R) (beta : Option R)
    (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) (y : R^[yn])
    (ymap : Layout rows h(yn)) (hy : ymap.Injective) : R^[yn] :=
  match rr, rc, rows, cols, amap, xmap, ymap, hy with
  | .leaf, .leaf, .leaf I, .leaf K, amap, xmap, ymap, hy =>
    if xGather amap xmap then
      match beta with
      | none => gemvSetMat M alpha A amap (gather L x xmap) (Layout.rowMajor (.leaf K)) y ymap hy
      | some β => scatterOpt (shape := .leaf I) L (some β)
          (gemvNewMat M alpha A amap (gather L x xmap) (Layout.rowMajor (.leaf K)) (Tensor.replicate 0)) y ymap hy
    else
      match beta with
      | none =>
        -- a matrix stored by columns: the fresh product by `gemvCol`, then stored through the layout of `y`
        if colOK amap then
          scatterOpt (shape := .leaf I) L none (gemvNewMat M alpha A amap x xmap (Tensor.replicate 0)) y ymap hy
        else gemvSetMat M alpha A amap x xmap y ymap hy
      | some β =>
        scatterOpt (shape := .leaf I) L (some β) (gemvNewMat M alpha A amap x xmap (Tensor.replicate 0)) y ymap hy
  | _, _, _, _, amap, xmap, ymap, hy =>
    scatterOpt L beta (scalAll L alpha (gemvRowsByChunksBuf C A amap (rowMajorBuf L x xmap) (Tensor.replicate 0)))
      y ymap hy

end Ops

end NumLean.KernelLang.Host
