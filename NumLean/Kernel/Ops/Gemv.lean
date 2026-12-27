/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Ops.DeviceTune
public import NumLean.Kernel.Ops.GemmBlocks
public import NumLean.Kernel.Lib.Gather
public import NumLean.Kernel.Lib.Reduce.LanesLemmas
public import NumLean.Kernel.Lib.Reduce.ChunkLemmas
public import NumLean.Kernel.Lib.Reduce.ColLemmas
public import NumLean.Kernel.Ops.Gemm
public import NumLean.Kernel.Ops.Reduce

/-!
# The matrix-vector product: `gemvNewByLanes`, `gemvByLanes`, `gemvNewByChunks`, `gemvByChunks`

The fresh product `alpha * A x`, row-major over `rows`, of a matrix given by a layout over `rows x cols` and a
vector given by a layout over `cols`, the two groups of axes shapes of any rank (`tensorGemvNew`), and
`y := alpha A x + beta y` through a layout of `y` (`tensorGemv`, without the conjugation flag). There is no plain
form: **two strategies, which add in different orders** (equal over `ℝ`; both have the rounding bounds of the
class, `Ring/RoundingLemmas.lean`):

| operation | strategy | who runs it |
|---|---|---|
| `gemvNewByLanes`, `gemvByLanes` | one launch of `gemvLanesANc lg` (`Lib/Reduce/Lanes.lean`) into a fresh output: a group of `2 ^ lg` lanes per row (`gemvLanesD`: `256`, or `64` resp. `32` for an 8-byte scalar from `512` rows on), `A` and `x` read through their layouts, `alpha` in the kernel; then one launch into `y` through its layout (`scatterOpt`) | a device (`tensorRingOpsByLanes`) |
| `gemvNewByChunks`, `gemvByChunks` | for a matrix (`rows`, `cols` one axis each) one launch of `gemvMatSet4` (`Lib/Reduce/Chunk.lean`) from the offsets and strides of the layouts, no division; for a matrix stored by columns with at least `32` rows one of `gemvCol32`, with `beta` and consecutive entries of `y` of `gemvColAdd32` in place (`Lib/Reduce/Col.lean`: `32` rows per group, each summed column after column); a strided `x` is gathered for a matrix by rows (with `beta`: the fresh product and its fused addition to `beta * y`); for other shapes the rows of `gemvChunkN4` (`gemvRowsByChunks`: `16` lanes over consecutive columns, `x` gathered), scaled and stored through the layout of `y` | the host (`Host.tensorRingOps`) |

The strides of a matrix that the launch by chunks reads:

```
   row-major        ar = K, ac = 1     the rows are consecutive: vector loads
   column-major     ar = 1, ac = I     (the transpose) from 32 rows on column after column: vector loads
   a sub-matrix     ar, ac any         one multiplication per entry
```

* `gemvInts amap xmap`: the integers of `gemvLanesAN`: those of the layout of `A`, then those of the layout of `x`;
* `matF`: the five integers of a launch for a matrix: the offset and the strides of its layout
  (`Layout.rowStride`, `Layout.colStride`, `Run/Layout.lean`), the offset and the stride of the layout of the
  vector (`Layout.leafStride`);
* `gemvRowsMat`, `gemvNewMat`, `gemvSetMat`: the launches for a matrix (the rows; `alpha` times the rows into a
  fresh output; into `y` through its layout); `gemvRowsByChunksMat`: the rows of `A x` by chunks for any shape.

The tensors of zeros the launches by chunks store into are made here. The theorems are in `Ops/GemvLemmas.lean`,
proved in `Ops/Internal/Gemv.lean`: over `ℝ` the four are NumLean's `tensorGemvNew` and `tensorGemv`, and the
launches for a matrix are the rows by chunks, bit for bit in every model.

Proof obligation kept here: `Lemmas.gemvList_ints` (the list of the integers of the two layouts has the entries
`gemvInts`). The launch of `gemvSetMat` is independent by `Layout.Lemmas.vec_inj` (`Run/LayoutLemmas.lean`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Ops

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

/-! ## By lanes: a device -/

/-- **The integers of `gemvLanesAN` for the layouts of the matrix and of the vector**: the `3 ra + 1` integers of
the layout of `A` on its normalised axes (`Layout.ints1`), then the `3 rx + 1` integers of the layout of `x`. -/
def gemvInts {an xn : Nat} (amap : Layout (.prod rows cols) h(an)) (xmap : Layout cols h(xn)) : Nat → Int :=
  fun j => if j < 3 * (Layout.dims1 amap).length + 1 then Layout.ints1 amap j
    else Layout.ints1 xmap (j - (3 * (Layout.dims1 amap).length + 1))

/-- The list of the integers of the two layouts has the entries `gemvInts`. (Proof obligation of the launch of
`gemvNewByLanes`.) -/
theorem Lemmas.gemvList_ints {an xn : Nat} (amap : Layout (.prod rows cols) h(an)) (xmap : Layout cols h(xn)) :
    (fun j => (Layout.ints1List ((Layout.axes1 amap).map (·.1)) (Layout.offZ amap) (Axes.strides (Layout.axes1 amap) 0) ++
        Layout.ints1List ((Layout.axes1 xmap).map (·.1)) (Layout.offZ xmap) (Axes.strides (Layout.axes1 xmap) 0)).getD j 0)
      = gemvInts amap xmap := by
  funext j
  have hlen : (Layout.ints1List ((Layout.axes1 amap).map (·.1)) (Layout.offZ amap)
      (Axes.strides (Layout.axes1 amap) 0)).length = 3 * (Layout.dims1 amap).length + 1 := by
    simp [Layout.ints1List, Axes.strides, Layout.dims1]
    omega
  unfold gemvInts
  split
  · rename_i h
    rw [List.getD_eq_getElem?_getD, List.getElem?_append_left (by omega), ← List.getD_eq_getElem?_getD]
    rfl
  · rename_i h
    rw [List.getD_eq_getElem?_getD, List.getElem?_append_right (by omega), hlen, ← List.getD_eq_getElem?_getD]
    rfl

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The number of lanes of a row of `gemvNewByLanes`**, as the exponent `lg` of `2 ^ lg`, by the device tuning
`tune` (`DeviceTune`): `tune.gemvLgSmall` below `tune.gemvRows` rows, else `tune.gemvLg`. With few rows the lanes
of a row are the parallelism; with many rows the groups are, and the halving tree of a long group is most of the
time of a short row (`docs/performance/device.md`). -/
def gemvLanesD (rows : Nat) (tune : DeviceTune) : Nat :=
  if tune.gemvRows ≤ rows then tune.gemvLg else tune.gemvLgSmall

/-- The launch of `gemvNewByLanes` with `2 ^ lg` lanes per row on the axes `da`, `dx` and the integers `l` of the
two layouts, into a fresh output. -/
@[jit_unfold]
def gemvNewByLanesWith (lg : Nat) {an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (da : List Nat) (_ha : da = Layout.dims1 amap) (dx : List Nat)
    (_hx : dx = Layout.dims1 xmap) (l : List Int) (_hl : (fun j => l.getD j 0) = gemvInts amap xmap) :
    R^[rows.numel] :=
  (gemvLanesANc lg da.length dx.length).runNew ((cols.numel : Int), (alpha, Env.ofList l _))
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [rows.numel] rows.numel
    (by rw [KernelLang.Lemmas.ofList_eq]; exact Reduce.Lemmas.gemvAN_independent lg _ _ _ _ _ _ _ rows.numel rows.numel)

/-- **The fresh product `alpha * A x`, row-major over `rows`, as one launch**: what NumLean's `tensorGemvNew`
takes. `A` and `x` are read through their layouts, the rows are scaled in the kernel, and the output is fresh;
`2 ^ lg` lanes per row, `lg = gemvLanesD rows tune` (`tune`: the device tuning, `DeviceTune`). Every lane is that of
the rows of `gemvLanesN lg` on the gathered `x`, bit for bit (`Ops.Internal.gemvNewByLanes_eq`). -/
@[jit_unfold]
def gemvNewByLanes {an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (tune : DeviceTune := {}) : R^[rows.numel] :=
  let axa := Layout.axes1 amap
  let da := axa.map (·.1)
  let axx := Layout.axes1 xmap
  let dx := axx.map (·.1)
  gemvNewByLanesWith (gemvLanesD rows.numel tune) alpha A amap x xmap da rfl dx rfl
    (Layout.ints1List da (Layout.offZ amap) (Axes.strides axa 0) ++ Layout.ints1List dx (Layout.offZ xmap) (Axes.strides axx 0))
    (Lemmas.gemvList_ints amap xmap)

/-- **`y := alpha A x + beta y` through layouts of any rank**: what NumLean's `tensorGemv` takes. The fresh
product by one launch (`gemvNewByLanes`), then one launch that puts it into `y` through `ymap` (`scatterOpt`). -/
@[jit_unfold]
def gemvByLanes {an xn yn : Nat} (alpha : R) (beta : Option R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (y : R^[yn]) (ymap : Layout rows h(yn)) (hy : ymap.Injective)
    (tune : DeviceTune := {}) : R^[yn] :=
  scatterOpt beta (gemvNewByLanes alpha A amap x xmap tune) y ymap hy

/-! ## By chunks: the host -/

/-- The rows of `A x`, row-major over `rows`, into `zero`, in the order of the host: one launch, a group per row,
`16` lanes over consecutive columns. -/
@[jit_unfold]
def gemvRowsByChunks {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) : R^[rows.numel] :=
  (gemvChunkN4 (Layout.dims1 amap).length).run ((cols.numel : Int), Env.ints (Layout.ints1 amap) _)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor (Layout.gather x xmap), ())) [rows.numel] zero
    (Reduce.Lemmas.gemvChunkN_independent 4 _ _ _ _ _ rows.numel rows.numel)

/-- The five integers of a launch of `gemvMatChunk`: `ao`, `ar`, `ac`, `xo`, `xs`. -/
def matF (ao ar ac xo xs : Int) : Nat → Int
  | 0 => ao
  | 1 => ar
  | 2 => ac
  | 3 => xo
  | 4 => xs
  | _ => 0

/-- **The rows of `A x` for a matrix through any layout**, into `zero`: one launch of `gemvMatChunk4`, a group
per row, `16` lanes over the columns; `x` is read through its layout. -/
@[jit_unfold]
def gemvRowsMat {I K an xn : Nat} (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) (x : R^[xn])
    (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) : R^[I] :=
  gemvMatChunk4.run
    ((K : Int), Env.ints (matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap)
      (Layout.leafStride xmap)) 5)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] zero
    (Reduce.Lemmas.gemvMatChunk_independent 4 _ _ _ _ I I)

/-- **The fresh product `alpha * A x` of a matrix through any layout**, into `zero`: one launch of
`gemvMatSet4`, whose groups store `alpha * row` at their index. The same tensor as the rows of
`gemvRowsByChunks` scaled by `alpha` (`Ops.Lemmas.gemvNewMat_eq`). -/
@[jit_unfold]
def gemvNewMat {I K an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) : R^[I] :=
  gemvMatSet4.run
    (Reduce.paramsS (K : Int) (matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap)
      (Layout.leafStride xmap)) 0 1 alpha)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] zero
    (Reduce.Lemmas.gemvMatSet_independent 4 _ _ 0 1 alpha _ _ I I fun g g' _ _ h => by omega)

/-- **`y := alpha * A x` of a matrix through layouts**, the entries of `y` outside the layout kept: one launch
of `gemvMatSet4` into `y`, whose groups store `alpha * row` at the position of the row in the layout of `y`. The
same tensor as the rows of `gemvRowsByChunks`, scaled and stored through the layout of `y`
(`Ops.Lemmas.gemvSetMat_eq`). -/
@[jit_unfold]
def gemvSetMat {I K an xn yn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (y : R^[yn]) (ymap : Layout (.leaf I) h(yn))
    (hy : ymap.Injective) : R^[yn] :=
  gemvMatSet4.run
    (Reduce.paramsS (K : Int) (matF (Layout.offZ amap) (Layout.rowStride amap) (Layout.colStride amap) (Layout.offZ xmap)
      (Layout.leafStride xmap)) (Layout.offZ ymap) (Layout.leafStride ymap) alpha)
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [I] y
    (Reduce.Lemmas.gemvMatSet_independent 4 _ _ _ _ alpha _ _ I yn (Layout.Lemmas.vec_inj ymap hy))

/-- **The matrix is stored by columns** (its rows have the stride `1`, its columns another one) and has at least
`32` rows: the product sums `32` rows at a time, column after column (`gemvNewCols`, `gemvAddCols`), and reads `32` consecutive entries of a
column each time, instead of a row per group with a new line of the cache at every term. -/
@[inline] def colOK {I K an : Nat} (amap : Layout (.prod (.leaf I) (.leaf K)) h(an)) : Bool :=
  Layout.rowStride amap == 1 && Layout.colStride amap != 1 && decide (32 ≤ I)

/-- **`x` is gathered first** for a matrix whose columns have the stride `1` and a vector that has not: the
launch then reads both with vector loads, and the gather is one pass over `K` entries. A strided `x` otherwise makes the whole
product load every entry by itself, which is several times slower. -/
@[inline] def xGather {I K an xn : Nat} (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (xmap : Layout (.leaf K) h(xn)) : Bool :=
  Layout.colStride amap == 1 && Layout.leafStride xmap != 1

/-- A matrix (one axis of rows, one of columns) that `colOK` accepts. The tuning table has an entry of its own for it
(`Host.Tuning.Op.gemvByCols`). -/
def byCols {an : Nat} (amap : Layout (.prod rows cols) h(an)) : Bool :=
  match rr, rc, rows, cols, amap with
  | .leaf, .leaf, .leaf _, .leaf _, amap => colOK amap
  | _, _, _, _, _ => false

/-- **The fresh product `alpha * A x` of a matrix stored by columns**, into `zero`: one launch of `gemvCol 32`, a group per `32`
rows; a row is the fused sum of its terms column after column (`Gemv.colRow`, `Ops.Internal.getElem_gemvNewCols`). For a matrix that
`colOK` accepts. -/
@[jit_unfold]
def gemvNewCols {I K an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) : R^[I] :=
  gemvCol32.run
    ((I : Int), ((K : Int), (Layout.offZ amap, (Layout.colStride amap, (Layout.offZ xmap, (Layout.leafStride xmap, (alpha, ())))))))
    (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ())) [(I + 32 - 1) / 32] zero
    (Gemv.Lemmas.col_independent 32 I K _ _ _ _ alpha _ _ _ I)

/-- **`y := alpha * A x + beta * y` of a matrix stored by columns, into consecutive entries of `y`**, in place: one launch of
`gemvColAdd 32`, a group per `32` rows, which reads and stores each entry of `y` once. The same tensor as `gemvNewCols` put into `y` by
`scatterOpt (some beta)`, for a matrix that `colOK` accepts and a layout of `y` with the stride `1` (`Ops.Internal.gemvAddCols_eq`). -/
@[jit_unfold]
def gemvAddCols {I K an xn yn : Nat} (alpha beta : R) (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (y : R^[yn]) (ymap : Layout (.leaf I) h(yn)) : R^[yn] :=
  gemvColAdd32.runInPlace
    ((I : Int), ((K : Int), (Layout.offZ amap, (Layout.colStride amap, (Layout.offZ xmap, (Layout.leafStride xmap,
      (Layout.offZ ymap, (alpha, (beta, ())))))))))
    (AnyBuf.ofTensor y, (AnyBuf.ofTensor A, (AnyBuf.ofTensor x, ()))) [(I + 32 - 1) / 32] .here
    (Gemv.Lemmas.colAdd_independent 32 I K _ _ _ _ _ alpha beta _ _ _ _ yn)
    (Gemv.Lemmas.colAdd_inPlace 32 I K _ _ _ _ _ alpha beta _ _ _ _ yn)

/-- The fresh product `alpha * A x` of a matrix through any layout, into `zero`: by columns where `colOK` accepts the matrix, by
rows otherwise. -/
@[jit_unfold]
def gemvNewMatOrCols {I K an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod (.leaf I) (.leaf K)) h(an))
    (x : R^[xn]) (xmap : Layout (.leaf K) h(xn)) (zero : R^[I]) : R^[I] :=
  if colOK amap then gemvNewCols alpha A amap x xmap zero else gemvNewMat alpha A amap x xmap zero

/-- The launch of `gemvChunkN4` on a vector given as a buffer `gx` that is read row-major: the tensor of `x`
itself or its gathered entries (`operandD`). The axes of the layout of `A` are normalised once. -/
@[jit_unfold]
def gemvRowsByChunksBuf {an : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (gx : AnyBuf R .real)
    (zero : R^[rows.numel]) : R^[rows.numel] :=
  let ax := Layout.axes1 amap
  let d := ax.map (·.1)
  (gemvChunkN4 d.length).run
    ((cols.numel : Int), Env.ofList (Layout.ints1List d (Layout.offZ amap) (Axes.strides ax 0)) _)
    (AnyBuf.ofTensor A, (gx, ())) [rows.numel] zero
    (by rw [KernelLang.Lemmas.ofList_eq]; exact Reduce.Lemmas.gemvChunkN_independent 4 _ _ _ _ _ rows.numel rows.numel)

/-- **The rows of `A x`, row-major over `rows`, into `zero`**: for a matrix (`rows` and `cols` one axis each) one
launch of `gemvMatChunk4` on the strides of the layouts, `x` gathered first only when that pays (`xGather`); for other shapes one
launch of `gemvChunkN4`, after a gather of `x` unless its layout is row-major from position `0`. The same tensor as
`Ops.gemvRowsByChunks` (`Ops.Lemmas.gemvRowsByChunksMat_eq`). -/
@[jit_unfold]
def gemvRowsByChunksMat {an xn : Nat} (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) (zero : R^[rows.numel]) : R^[rows.numel] :=
  match rr, rc, rows, cols, amap, xmap, zero with
  | .leaf, .leaf, .leaf _, .leaf K, amap, xmap, zero =>
    if xGather amap xmap then gemvRowsMat A amap (Layout.gather x xmap) (Layout.rowMajor (.leaf K)) zero
    else gemvRowsMat A amap x xmap zero
  | _, _, _, _, amap, xmap, zero => gemvRowsByChunksBuf A amap (operandD x xmap) zero

/-- **The fresh product `alpha * A x`, row-major over `rows`, in the order of the host**: what NumLean's
`tensorGemvNew` takes. For a matrix one launch, by rows or by columns (`gemvNewMatOrCols`), on the gathered `x` when that pays
(`xGather`); for other shapes the rows of `gemvChunkN4`, scaled by `alpha` in place (`scalAll`). -/
@[jit_unfold]
def gemvNewByChunks {an xn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (x : R^[xn])
    (xmap : Layout cols h(xn)) : R^[rows.numel] :=
  match rr, rc, rows, cols, amap, xmap with
  | .leaf, .leaf, .leaf _, .leaf K, amap, xmap =>
    if xGather amap xmap then
      gemvNewMatOrCols alpha A amap (Layout.gather x xmap) (Layout.rowMajor (.leaf K)) (Tensor.replicate 0)
    else gemvNewMatOrCols alpha A amap x xmap (Tensor.replicate 0)
  | _, _, _, _, amap, xmap => scalAll alpha (gemvRowsByChunksBuf A amap (operandD x xmap) (Tensor.replicate 0))

/-- **`y := alpha A x + beta y` through layouts of any rank, in the order of the host**: what NumLean's
`tensorGemv` takes. For a matrix: without `beta` one launch into `y` (`gemvSetMat`), or, for a matrix stored by columns, the fresh
product stored through the layout of `y`; with `beta`, for a matrix stored by columns and consecutive entries of `y`, one launch in place
(`gemvAddCols`), otherwise the fresh product and its fused addition to `beta * y` through the layout of `y` (`scatterOpt`): two launches. For other shapes the rows of `gemvChunkN4`, scaled and stored through the layout of `y`. -/
@[jit_unfold]
def gemvByChunks {an xn yn : Nat} (alpha : R) (beta : Option R) (A : R^[an]) (amap : Layout (.prod rows cols) h(an))
    (x : R^[xn]) (xmap : Layout cols h(xn)) (y : R^[yn]) (ymap : Layout rows h(yn)) (hy : ymap.Injective) :
    R^[yn] :=
  match rr, rc, rows, cols, amap, xmap, ymap, hy with
  | .leaf, .leaf, .leaf I, .leaf K, amap, xmap, ymap, hy =>
    if xGather amap xmap then
      match beta with
      | none => gemvSetMat alpha A amap (Layout.gather x xmap) (Layout.rowMajor (.leaf K)) y ymap hy
      | some β => scatterOpt (shape := .leaf I) (some β)
          (gemvNewMatOrCols alpha A amap (Layout.gather x xmap) (Layout.rowMajor (.leaf K)) (Tensor.replicate 0)) y ymap hy
    else
      match beta with
      | none =>
        if colOK amap then
          scatterOpt (shape := .leaf I) none (gemvNewCols alpha A amap x xmap (Tensor.replicate 0)) y ymap hy
        else gemvSetMat alpha A amap x xmap y ymap hy
      | some β =>
        if colOK amap && Layout.leafStride ymap == 1 then gemvAddCols alpha β A amap x xmap y ymap
        else scatterOpt (shape := .leaf I) (some β) (gemvNewMatOrCols alpha A amap x xmap (Tensor.replicate 0)) y ymap hy
  | _, _, _, _, amap, xmap, ymap, hy =>
    scatterOpt beta (scalAll alpha (gemvRowsByChunksBuf A amap (operandD x xmap) (Tensor.replicate 0))) y ymap hy

end Ops

end NumLean.KernelLang
