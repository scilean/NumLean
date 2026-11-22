module

public import NumLean.Kernel.Lib.Reduce.Chunk
public import NumLean.Kernel.Lib.Gemm.TileC

/-!
# The matrix-vector product of a matrix stored by columns, in the order of the host

`gemvMatChunk` (`Lib/Reduce/Chunk.lean`) computes a row per group: `16` lanes over the columns, the lane `v` adding the
products of the columns `v, v + 16, …` by fused multiply-adds from `0`, then the halving tree of the lanes
(`Reduce.tree 4`). For a matrix whose **rows** have the stride `1` (stored by columns) a row reads one entry of
every column: a new line of the cache at every term (on an i7-9750H at `2000 x 2000`, `Float32`: 14 ms, against
0.7 ms for the same matrix stored by rows).

`gemvCol tr` computes the same sums for a block of `tr` rows per group: the lane `v` of the row `r` is the
accumulator `acc[v, r]`, and for every column the `tr` entries of the block, consecutive in memory, are read
together. The terms of every lane and their order are those of `gemvMatChunk`, and so is the tree: the same bits
(`Gemv.Lemmas.getElem_colNew`, `Lib/Reduce/ColLemmas.lean`). The last block of rows is moved inward, as the tiles of
`gemmTileC`, and stores only the rows that no block before it has.

* the columns are taken in whole blocks of `16` (`for j`), then one step for the `K mod 16` columns left: the
  lanes below `K mod 16` take one more term (`select`). Its column `min (K / 16 * 16 + v) (K - 1)` is the column
  `K / 16 * 16 + v` where the term is taken and inside the matrix everywhere, so that every load of the launch is
  inside its buffer (the code without bounds tests runs);
* the tree is written out: the levels `8, 4, 2, 1` of `Reduce.tree 4` (`Gemv.Lemmas.tree16_eq`).

Parameters: `I`, `K`, `ao`, `ac` (the offset of the matrix and the stride of its columns; its rows have the stride
`1`), `xo`, `xs` (the offset and the stride of `x`), `alpha`. Buffers: `A`, `x`. Output: `alpha A x`, row-major.
For `tr ≤ I` and `1 ≤ K`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- **The rows of `alpha A x` for a matrix stored by columns, `tr` rows per group** (see the module
documentation). -/
def gemvCol (tr : Nat) : Kernel :=
  kernel% (I K ao ac xo xs : int) (alpha : real) [A, x] -> [y] items [_t < 1] groups [gy] =>
    let row0 := min(I - ↑(tr), gy * ↑(tr))
    let mut acc : real[16, tr] := mat% _v in [0:16], _r in [0:tr] => 0
    for j in [0:K / 16] do
      acc := mat% v in [0:16], r in [0:tr] =>
        fma(A[ao + (row0 + r) + (j * 16 + v) * ac], x[xo + (j * 16 + v) * xs], acc[v, r])
    acc := mat% v in [0:16], r in [0:tr] =>
      select(v < K % 16,
        fma(A[ao + (row0 + r) + min(K / 16 * 16 + v, K - 1) * ac], x[xo + min(K / 16 * 16 + v, K - 1) * xs],
          acc[v, r]),
        acc[v, r])
    if gy * ↑(tr) <= I - ↑(tr) then
      for% r in [0:tr] do
        y[row0 + r] := alpha * ((((acc[0, r] + acc[8, r]) + (acc[4, r] + acc[12, r]))
          + ((acc[2, r] + acc[10, r]) + (acc[6, r] + acc[14, r])))
          + (((acc[1, r] + acc[9, r]) + (acc[5, r] + acc[13, r]))
          + ((acc[3, r] + acc[11, r]) + (acc[7, r] + acc[15, r]))))
    else
      for% r in [0:tr] do
        if row0 + r >= gy * ↑(tr) then
          y[row0 + r] := alpha * ((((acc[0, r] + acc[8, r]) + (acc[4, r] + acc[12, r]))
            + ((acc[2, r] + acc[10, r]) + (acc[6, r] + acc[14, r])))
            + (((acc[1, r] + acc[9, r]) + (acc[5, r] + acc[13, r]))
            + ((acc[3, r] + acc[11, r]) + (acc[7, r] + acc[15, r]))))

derive_steps gemvCol

/-- The signature of `gemvCol`: `I`, `K`, `ao`, `ac`, `xo`, `xs`, `alpha`; `A`, `x`; `y`. -/
abbrev Gemv.colSig : Sig :=
  { params := [Ty.int, Ty.int, Ty.int, Ty.int, Ty.int, Ty.int, Ty.real], bufs := [Ty.real, Ty.real],
    outs := [Ty.real] }

/-- **The stores of the block of rows `gy` of `gemvCol`**: for every row `start + r` of the block that no block
before it has, `alpha` times the halving tree of its `16` lanes (`Reduce.matLane` with rows of stride `1`), at the
position of the row. The specification side of `gemvCol` (`Gemv.Lemmas.evalGroup_col`). -/
def Gemv.colStores {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (gy : Nat) : List (Int × R) :=
  (List.finRange tr).flatMap fun r =>
    if (gy : Int) * (tr : Int) ≤ Gemm.tileStart I tr gy + (r.val : Int) then
      [(Gemm.tileStart I tr gy + (r.val : Int),
        alpha * Reduce.tree 4 (fun v => Reduce.matLane A x (K : Int) (2 ^ 4) ao 1 ac xo xs
          (Gemm.tileStart I tr gy + (r.val : Int)) (v : Int)) 4 0)]
    else []


end NumLean.KernelLang
