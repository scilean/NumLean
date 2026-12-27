/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Lib.Reduce.Chunk
public import NumLean.Kernel.Lib.Gemm.TileC

/-!
# The rows of a matrix stored by columns

`gemvMatChunk` (`Lib/Reduce/Chunk.lean`) sums one row per group, along the row. For a matrix whose rows have the stride `1` and whose
columns have another one that reads a new line of the cache at every term, and with few columns nothing is left to vectorise: its `16`
lanes are lanes over the columns.

The kernels here sum `tr` rows per group **column after column**, one accumulator per row: `acc[r]` takes the term
`A[ao + row + k * ac] * x[xo + k * xs]` of the columns `k = 0, 1, …` in this order, each by one fused multiply-add, from `0`
(`Gemv.colRow`). The `tr` entries of a column are consecutive in memory, so the accumulators are a few vector registers for as long as
the sum runs, and each entry of the result is touched once, whatever the number of columns.

* **`gemvCol tr`**: `y[row] := alpha * acc[r]`, the fresh product;
* **`gemvColAdd tr`**: `y[yo + row] := beta * y[yo + row] + alpha * acc[r]`, fused, in place, for consecutive entries of `y`. A block reads
  its entries of `y` before it stores the first one, so that the compiler may use vector stores although both are one buffer.

The last block of rows is moved inward, as the tiles of `gemmTileC`, and reads and stores only the entries of `y` whose rows no block
before it has.

Parameters: `I`, `K`, `ao`, `ac` (the offset of the matrix and the stride of its columns), `xo`, `xs` (the offset and the stride of `x`), for
`gemvColAdd` `yo` (the offset of `y`), `alpha`, for `gemvColAdd` `beta`. Buffers: `A`, `x`, for `gemvColAdd` first `y`. For `tr ≤ I`.

`Gemv.colSig`, `Gemv.colAddSig`, `Gemv.colRow` and `Gemv.colStores` are the specification side. The theorems are in
`Lib/Reduce/ColLemmas.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- **The rows of `alpha A x` for a matrix stored by columns, `tr` rows per group** (see the module documentation). -/
def gemvCol (tr : Nat) : Kernel :=
  kernel% (I K ao ac xo xs : int) (alpha : real) [A, x] -> [y] items [_t < 1] groups [gy] =>
    let row0 := min(I - ↑(tr), gy * ↑(tr))
    let mut acc : real[tr] := vec% _r in [0:tr] => 0
    for k in [0:K] do
      acc := vec% r in [0:tr] => fma(A[ao + (row0 + r) + k * ac], x[xo + k * xs], acc[r])
    if gy * ↑(tr) <= I - ↑(tr) then
      for% r in [0:tr] do
        y[row0 + r] := alpha * acc[r]
    else
      for% r in [0:tr] do
        if row0 + r >= gy * ↑(tr) then
          y[row0 + r] := alpha * acc[r]

derive_steps gemvCol

/-- **`y := beta y + alpha A x` in place for a matrix stored by columns, `tr` rows per group**, into the entries of `y` from `yo` on (see the
module documentation). -/
def gemvColAdd (tr : Nat) : Kernel :=
  kernel% (I K ao ac xo xs yo : int) (alpha beta : real) [y0, A, x] -> [y] items [_t < 1] groups [gy] =>
    let row0 := min(I - ↑(tr), gy * ↑(tr))
    let mut acc : real[tr] := vec% _r in [0:tr] => 0
    for k in [0:K] do
      acc := vec% r in [0:tr] => fma(A[ao + (row0 + r) + k * ac], x[xo + k * xs], acc[r])
    if gy * ↑(tr) <= I - ↑(tr) then
      acc := vec% r in [0:tr] => fma(beta, y0[yo + (row0 + r)], alpha * acc[r])
      for% r in [0:tr] do
        y[yo + (row0 + r)] := acc[r]
    else
      for% r in [0:tr] do
        if row0 + r >= gy * ↑(tr) then
          y[yo + (row0 + r)] := fma(beta, y0[yo + (row0 + r)], alpha * acc[r])

derive_steps gemvColAdd

/-- The signature of `gemvCol`: `I`, `K`, `ao`, `ac`, `xo`, `xs`, `alpha`; `A`, `x`; `y`. -/
abbrev Gemv.colSig : Sig :=
  { params := [Ty.int, Ty.int, Ty.int, Ty.int, Ty.int, Ty.int, Ty.real], bufs := [Ty.real, Ty.real],
    outs := [Ty.real] }

/-- The signature of `gemvColAdd`: `I`, `K`, `ao`, `ac`, `xo`, `xs`, `yo`, `alpha`, `beta`; `y`, `A`, `x`; `y`. -/
abbrev Gemv.colAddSig : Sig :=
  { params := [Ty.int, Ty.int, Ty.int, Ty.int, Ty.int, Ty.int, Ty.int, Ty.real, Ty.real],
    bufs := [Ty.real, Ty.real, Ty.real], outs := [Ty.real] }

/-- **The row `row` of `A x` as `gemvCol` and `gemvColAdd` sum it**: the terms `A[ao + row + k * ac] * x[xo + k * xs]` of the columns
`k = 0, …, K - 1` in this order, each by one fused multiply-add, from `0` (the one lane of `Reduce.matLane` with rows of the stride `1`). -/
def Gemv.colRow {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (A x : BufView R .real) (K ao ac xo xs row : Int) : R :=
  Reduce.matLane A x K 1 ao 1 ac xo xs row 0

/-- **The stores of the block `gy` of `tr` rows, of `I`**: for every row `start + r` of the block that no block before it has, `val` of the
row, at `yo` plus the row. -/
def Gemv.colStores {R : Type} (tr I : Nat) (yo : Int) (val : Int → R) (gy : Nat) : List (Int × R) :=
  (List.finRange tr).flatMap fun r =>
    if (gy : Int) * (tr : Int) ≤ Gemm.tileStart I tr gy + (r.val : Int) then
      [(yo + (Gemm.tileStart I tr gy + (r.val : Int)), val (Gemm.tileStart I tr gy + (r.val : Int)))]
    else []

/-- `gemvCol` with `32` rows per group: what `Ops.gemvNewCols` launches. -/
def gemvCol32 : Kernel := gemvCol 32

/-- `gemvColAdd` with `32` rows per group: what `Ops.gemvAddCols` launches. -/
def gemvColAdd32 : Kernel := gemvColAdd 32

end NumLean.KernelLang
