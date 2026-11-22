module

public import NumLean.Kernel.IR.Steps
public import NumLean.Kernel.Lib.Fma
public import NumLean.Kernel.Lib.Update
public import NumLean.Kernel.Notation.Kernel
public import NumLean.Kernel.Run.ElemKernel
public import NumLean.Kernel.Run.Tensor

/-!
# The matrix product for a CPU: a tile of the result per work item

Kernels without shared memory, one work item per group, written for one core of a CPU, where a work item is an
iteration of a loop and its small-array locals are registers. A work item computes a `tm x tn` tile of `C = A B`:
every entry is the terms `A[i, k] * B[k, j]` added in the order of `k`, from `0`, each by one fused multiply-add
(the fold `Update.fmaSum`, which is the fold of `Gemm.entry` and of `gemmBatch`); the `tm tn` sums of a work item
are independent chains, which a compiler computes side by side.

**The tiles at the end overlap their neighbours**: the tile `(gy, gx)` starts at the row `min (gy tm) (I - tm)`
and the column `min (gx tn) (J - tn)`.

```
J = 10, tn = 4:   columns  0 1 2 3 4 5 6 7 8 9
tile 0                     x x x x
tile 1                             x x x x
tile 2 (moved inward)                  x x x x      the columns 6, 7 are computed twice: the same fold
```

So for `I ≥ tm` and `J ≥ tn` every load is inside its buffer for every extent: nothing is tested and nothing is
padded. A launch must be independent (`Kernel.Independent`: no two stores to one location, also of equal values),
and the two kernels meet this in two ways:

* **`gemmTileC tm tn`** (what the host runs): the tile stores into the row-major product the entries that no
  tile before it has; a tile that is not moved inward stores all of them, without a test. One launch gives the
  product, times `alpha`. The launch is `Gemm.tiledC` (`Lib/GemmTileRun.lean`).
* `gemmTile tm tn` (the kernel of the CPU line, a per-element kernel): the tile is the output element of its work
  item, so the overlapping tiles are different elements; a second launch (`untile`, `untileA`: times a factor)
  reads the row-major matrix from the scalars of the tiles. The launches are `Gemm.tiles`, `Gemm.tiled`.
* `gemmEntry`, `gemmEntryA`: one entry per work item, for the matrices smaller than a tile (`Gemm.entries`).

`gemmTile.start`, `Gemm.tileCSig` and `Gemm.tileCStores` are the specification side. The theorems are in
`Lib/GemmTileLemmas.lean`, proved in `Lib/Internal/GemmTile.lean`, `GemmTileC.lean` and `GemmTileRun.lean`. The
launches on NumLean's layouts with compiled code are in `Kernel/Host/GemmFast.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- **The tile `(gy, gx)` of the product** of the `I x K` matrix `A` and the `K x J` matrix `B` (row-major, flat):
`tm x tn` entries, from the row `min (gy tm) (I - tm)` and the column `min (gx tn) (J - tn)`. For `I ≥ tm` and
`J ≥ tn`. -/
def gemmTile (tm tn : Nat) : ElemKernel (.mat tm tn) :=
  kernel% (I J K : int) [A, B] : real[tm, tn] @[gy < _GY, gx < _GX] =>
    let row0 := min(gy * ↑(tm), I - ↑(tm))
    let col0 := min(gx * ↑(tn), J - ↑(tn))
    let mut acc : real[tm, tn] := mat% _m in [0:tm], _n in [0:tn] => 0
    for k in [0:K] do
      acc := mat% m in [0:tm], n in [0:tn] => fma(A[(row0 + m) * K + k], B[k * J + (col0 + n)], acc[m, n])
    return acc

/-- The entry `(i, j)` of the `I x J` matrix whose `tm x tn` tiles are the elements of `T` (the scalars of the
tiles over a grid with `GX` columns of tiles, the tiles placed as in `gemmTile`). -/
def untile (tm tn : Nat) : ElemKernel .real :=
  kernel% (GX : int) [T] @[i < I, j < J] =>
    let gy := i / ↑(tm)
    let gx := j / ↑(tn)
    let row0 := min(gy * ↑(tm), I - ↑(tm))
    let col0 := min(gx * ↑(tn), J - ↑(tn))
    return T[((gy * GX + gx) * ↑(tm) + (i - row0)) * ↑(tn) + (j - col0)]

/-- `untile` with a factor: the entry `(i, j)` is `alpha` times the entry of the tiles. -/
def untileA (tm tn : Nat) : ElemKernel .real :=
  kernel% (GX : int) (alpha : real) [T] @[i < I, j < J] =>
    let gy := i / ↑(tm)
    let gx := j / ↑(tn)
    let row0 := min(gy * ↑(tm), I - ↑(tm))
    let col0 := min(gx * ↑(tn), J - ↑(tn))
    return alpha * T[((gy * GX + gx) * ↑(tm) + (i - row0)) * ↑(tn) + (j - col0)]

/-- The entry `(i, j)` of the product: the terms added in the order of `k`, each by one fused multiply-add. -/
def gemmEntry : ElemKernel .real :=
  kernel% (K : int) [A, B] @[i < _I, j < J] =>
    let mut acc : real := 0
    for k in [0:K] do
      acc := fma(A[i * K + k], B[k * J + j], acc)
    return acc

/-- `gemmEntry` with a factor: `alpha` times the entry `(i, j)` of the product. -/
def gemmEntryA : ElemKernel .real :=
  kernel% (K : int) (alpha : real) [A, B] @[i < _I, j < J] =>
    let mut acc : real := 0
    for k in [0:K] do
      acc := fma(A[i * K + k], B[k * J + j], acc)
    return alpha * acc

/-- **The tile `(gy, gx)` of `alpha` times the product, stored into the row-major product**: the sums of
`gemmTile`, and the stores of the entries of the tile that no tile before it on an axis has: the entry `(m, n)` of
the tile is stored, at `(row0 + m) * J + (col0 + n)`, when `row0 + m ≥ gy tm` and `col0 + n ≥ gx tn`. A tile that
is not moved inward stores all its entries (the first branch: stores without a test, which a C compiler writes as
vectors). The grid of groups has the columns of tiles as its first axis (`groups [gx, gy]`: the launch is over
`[⌈J / tn⌉, ⌈I / tm⌉]`), so that the tiles that follow one another read the same columns of `B`.

```
J = 10, tn = 4:   columns  0 1 2 3 4 5 6 7 8 9
tile 0 stores              x x x x
tile 1 stores                      x x x x
tile 2 (moved inward)                  . . x x      computes 6 to 9, stores 8 and 9
```

So no two work items store to one location (`Gemm.Lemmas.tileC_independent`), every entry is stored
(`Gemm.Lemmas.tileC_store_mem`), and for `I ≥ tm`, `J ≥ tn` every load and store is in bounds.

Two choices in the text are for the analysis of the bounds (`Kernel.boundsWhen`), which keeps three bounds of a
value, in the order of the program: the starts are written `min(I - tm, gy * tm)`, the bound by the extent first
(the bound of the position of a store that holds for every extent is the one by the two extents); and the test
of a tile that is not moved inward is written on the extents (`gy * tm ≤ I - tm`), not on the starts
(`row0 == gy * tm`, which the analysis would read as a bound of `row0`). -/
def gemmTileC (tm tn : Nat) : Kernel :=
  kernel% (I J K : int) (alpha : real) [A, B] -> [C] items [_ty < 1, _tx < 1] groups [gx, gy] =>
    let row0 := min(I - ↑(tm), gy * ↑(tm))
    let col0 := min(J - ↑(tn), gx * ↑(tn))
    let mut acc : real[tm, tn] := mat% _m in [0:tm], _n in [0:tn] => 0
    for k in [0:K] do
      acc := mat% m in [0:tm], n in [0:tn] => fma(A[(row0 + m) * K + k], B[k * J + (col0 + n)], acc[m, n])
    if gy * ↑(tm) <= I - ↑(tm) && gx * ↑(tn) <= J - ↑(tn) then
      for% m in [0:tm] do
        for% n in [0:tn] do
          C[(row0 + m) * J + (col0 + n)] := alpha * acc[m, n]
    else
      for% m in [0:tm] do
        for% n in [0:tn] do
          if row0 + m >= gy * ↑(tm) && col0 + n >= gx * ↑(tn) then
            C[(row0 + m) * J + (col0 + n)] := alpha * acc[m, n]

derive_steps gemmTileC

/-! ### Packed `B`

For large matrices `gemmTileC` reads, for every `k`, `tn` consecutive entries of a row of `B` that lies `J`
entries after the one before: a new page of memory at every `k` once a row is longer than a page, which the
translation buffer and the prefetcher of a CPU do not follow (on an i7-9750H, `Float32` at `2000 x 2000`: 36
GFLOP/s, OpenBLAS 102). `gemmPackB tn` copies `B` once into **panels**: the panel `gx` is the `K x tn` columns of
the tile column `gx`, row-major, so a tile reads `tn K` consecutive scalars. `gemmTileCP tm tn` is `gemmTileC tm tn`
reading the panels (82 GFLOP/s there, packing included). The terms and their order are those of `gemmTileC`: the
same bits (`Gemm.Lemmas.getElem_tiledCP`, `Lib/GemmTileLemmas.lean`). -/

/-- **The panels of `B`**: the group `(k, gx)` stores the `tn` entries of the row `k` of `B` in the tile column
`gx`, from the column `start = min (J - tn) (gx tn)` (as in `gemmTileC`), at `(gx K + k) tn + n` of the panels.
Over the grid `[K, ⌈J / tn⌉]`, for `tn ≤ J`. A grid of two axes is two nested loops on the host (no division per
scalar: a flat index split by `K` cost 0.44 ms of 0.47 at `288 x 288`), the column of tiles inside, so that the
rows of `B` are read in order. -/
def gemmPackB (tn : Nat) : Kernel :=
  kernel% (J K : int) [B] -> [Bp] items [_ty < 1, _tx < 1] groups [k, gx] =>
    let col0 := min(J - ↑(tn), gx * ↑(tn))
    for% n in [0:tn] do
      Bp[(gx * K + k) * ↑(tn) + n] := B[k * J + (col0 + n)]

derive_steps gemmPackB

/-- **`gemmTileC` on the panels of `B`** (`gemmPackB`): the tile `(gy, gx)` reads the term `k` of its column `n`
at `(gx K + k) tn + n` of the panels instead of at `k J + col0 + n` of `B`; the rest is the text of `gemmTileC`. -/
def gemmTileCP (tm tn : Nat) : Kernel :=
  kernel% (I J K : int) (alpha : real) [A, Bp] -> [C] items [_ty < 1, _tx < 1] groups [gx, gy] =>
    let row0 := min(I - ↑(tm), gy * ↑(tm))
    let col0 := min(J - ↑(tn), gx * ↑(tn))
    let mut acc : real[tm, tn] := mat% _m in [0:tm], _n in [0:tn] => 0
    for k in [0:K] do
      acc := mat% m in [0:tm], n in [0:tn] => fma(A[(row0 + m) * K + k], Bp[(gx * K + k) * ↑(tn) + n], acc[m, n])
    if gy * ↑(tm) <= I - ↑(tm) && gx * ↑(tn) <= J - ↑(tn) then
      for% m in [0:tm] do
        for% n in [0:tn] do
          C[(row0 + m) * J + (col0 + n)] := alpha * acc[m, n]
    else
      for% m in [0:tm] do
        for% n in [0:tn] do
          if row0 + m >= gy * ↑(tm) && col0 + n >= gx * ↑(tn) then
            C[(row0 + m) * J + (col0 + n)] := alpha * acc[m, n]

derive_steps gemmTileCP

/-- The first row (or column) of the tile number `a` of tiles of `t` along an axis of extent `ext`: `a t`, or
`ext - t` for the last tile, which overlaps the one before it. The specification side of `gemmTile`. -/
def gemmTile.start (ext t a : Nat) : Int :=
  if (ext : Int) - (t : Int) < (a : Int) * (t : Int) then (ext : Int) - (t : Int) else (a : Int) * (t : Int)

/-- The signature of `gemmTileC`: `I`, `J`, `K`, `alpha`; `A` and `B`; `C`. -/
abbrev Gemm.tileCSig : Sig :=
  { params := [Ty.int, Ty.int, Ty.int, Ty.real], bufs := [Ty.real, Ty.real], outs := [Ty.real] }

/-- **The stores of the tile `(gy, gx)` of `gemmTileC`**, as pairs of a position of the row-major product and a
value: for every entry `(m, n)` of the tile that no tile before it has, `alpha` times the fused fold of the `K`
terms `A[row0 + m, k] * B[k, col0 + n]`, at `(row0 + m) * J + (col0 + n)`. The specification side of `gemmTileC`
(`Gemm.Lemmas.evalGroup_tileC`). -/
def Gemm.tileCStores {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (tm tn I J K : Nat) (alpha : R) (A B : BufView R .real) (gy gx : Nat) : List (Int × R) :=
  (List.finRange tm).flatMap fun m => (List.finRange tn).flatMap fun n =>
    if (gy : Int) * (tm : Int) ≤ gemmTile.start I tm gy + (m.val : Int)
        ∧ (gx : Int) * (tn : Int) ≤ gemmTile.start J tn gx + (n.val : Int) then
      [((gemmTile.start I tm gy + (m.val : Int)) * (J : Int) + (gemmTile.start J tn gx + (n.val : Int)),
        alpha * Update.fmaSum
          (fun k => A.read ((gemmTile.start I tm gy + (m.val : Int)) * (K : Int) + (k : Int)))
          (fun k => B.read ((k : Int) * (J : Int) + (gemmTile.start J tn gx + (n.val : Int)))) K)]
    else []

/-- **The stores of the tile `(gy, gx)` of `gemmTileCP`**: those of `Gemm.tileCStores`, the term `k` of the column
`n` read from the panels `Bp` at `(gx K + k) tn + n`. The specification side of `gemmTileCP`
(`Gemm.Lemmas.evalGroup_tileCP`). -/
def Gemm.tileCPStores {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (tm tn I J K : Nat) (alpha : R) (A Bp : BufView R .real) (gy gx : Nat) : List (Int × R) :=
  (List.finRange tm).flatMap fun m => (List.finRange tn).flatMap fun n =>
    if (gy : Int) * (tm : Int) ≤ gemmTile.start I tm gy + (m.val : Int)
        ∧ (gx : Int) * (tn : Int) ≤ gemmTile.start J tn gx + (n.val : Int) then
      [((gemmTile.start I tm gy + (m.val : Int)) * (J : Int) + (gemmTile.start J tn gx + (n.val : Int)),
        alpha * Update.fmaSum
          (fun k => A.read ((gemmTile.start I tm gy + (m.val : Int)) * (K : Int) + (k : Int)))
          (fun k => Bp.read (((gx : Int) * (K : Int) + (k : Int)) * (tn : Int) + (n.val : Int))) K)]
    else []

/-- The signature of `gemmPackB`: `J`, `K`; `B`; the panels. -/
abbrev Gemm.packSig : Sig := { params := [Ty.int, Ty.int], bufs := [Ty.real], outs := [Ty.real] }

/-- **The stores of the group `(k, gx)` of `gemmPackB`**: for every `n < tn`, the entry `B[k, start + n]` at
`(gx K + k) tn + n`. The specification side of `gemmPackB` (`Gemm.Lemmas.evalGroup_packB`). -/
def Gemm.packStores {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (tn J K : Nat) (B : BufView R .real) (k gx : Nat) : List (Int × R) :=
  (List.finRange tn).map fun n =>
    ((((gx : Int) * (K : Int) + (k : Int)) * (tn : Int) + (n.val : Int)),
      B.read ((k : Int) * (J : Int) + (gemmTile.start J tn gx + (n.val : Int))))

/-! ### The tiles that the host compiles

Closed instances of `gemmTileC`, for `@[kernel_extern]` (`Host/Lib/GemmTile.lean`). A tile is as many sums as a
CPU keeps in registers: `8 x 48` scalars of `Float32` are 24 vectors of 512 bits, of the 32 registers; `6 x 16`
are 12 vectors of 256 bits, of the 16. -/

/-- Tiles of `8 x 48`: `Float32` in 512-bit vectors (three vectors a row). -/
def gemmTileC8x48 : Kernel := gemmTileC 8 48
/-- Tiles of `4 x 16`: `Float32` in 512-bit vectors, for the matrices without room for `8 x 48`. -/
def gemmTileC4x16 : Kernel := gemmTileC 4 16
/-- Tiles of `6 x 16`: `Float32` in 256-bit vectors. -/
def gemmTileC6x16 : Kernel := gemmTileC 6 16
/-- Tiles of `8 x 24`: `Float64` in 512-bit vectors (three vectors a row). -/
def gemmTileC8x24 : Kernel := gemmTileC 8 24
/-- Tiles of `4 x 8`: `Float64` in 512-bit vectors, for the matrices without room for `8 x 24`. -/
def gemmTileC4x8 : Kernel := gemmTileC 4 8
/-- Tiles of `6 x 8`: `Float64` in 256-bit vectors. -/
def gemmTileC6x8 : Kernel := gemmTileC 6 8

/-- `gemmTileC8x48` on packed panels. -/
def gemmTileCP8x48 : Kernel := gemmTileCP 8 48
/-- `gemmTileC4x16` on packed panels. -/
def gemmTileCP4x16 : Kernel := gemmTileCP 4 16
/-- `gemmTileC6x16` on packed panels. -/
def gemmTileCP6x16 : Kernel := gemmTileCP 6 16
/-- `gemmTileC8x24` on packed panels. -/
def gemmTileCP8x24 : Kernel := gemmTileCP 8 24
/-- `gemmTileC4x8` on packed panels. -/
def gemmTileCP4x8 : Kernel := gemmTileCP 4 8
/-- `gemmTileC6x8` on packed panels. -/
def gemmTileCP6x8 : Kernel := gemmTileCP 6 8

/-- The panels of `48` columns (`gemmTileCP8x48`). -/
def gemmPackB48 : Kernel := gemmPackB 48
/-- The panels of `24` columns (`gemmTileCP8x24`). -/
def gemmPackB24 : Kernel := gemmPackB 24
/-- The panels of `16` columns (`gemmTileCP4x16`, `gemmTileCP6x16`). -/
def gemmPackB16 : Kernel := gemmPackB 16
/-- The panels of `8` columns (`gemmTileCP4x8`, `gemmTileCP6x8`). -/
def gemmPackB8 : Kernel := gemmPackB 8

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The scalars of the tiles of the product of two row-major matrices given flat: one launch of `gemmTile` over
the grid of `⌈I / tm⌉ x ⌈J / tn⌉` tiles; the tile `(gy, gx)` is the `tm tn` scalars from the position
`(gy ⌈J / tn⌉ + gx) tm tn`, row-major. -/
def Gemm.tiles (tm tn I J K : Nat) (A B : AnyBuf R .real) :
    Tensor R (Fin (axesSize [(I + tm - 1) / tm, (J + tn - 1) / tn] * (tm * tn))) :=
  (gemmTile tm tn).runFlat ((I : Int), ((J : Int), ((K : Int), ()))) (A, (B, ()))
    [(I + tm - 1) / tm, (J + tn - 1) / tn]

/-- **`alpha` times the product of two row-major matrices given flat, by tiles of `tm x tn`**: `A` is `I x K`, `B`
is `K x J` (buffers of reals: tensors, `AnyBuf.ofTensor`). Two launches: the tiles (`gemmTile`), then the matrix
read from them (`untileA`). For `tm ≤ I` and `tn ≤ J`; its entries are `Gemm.Lemmas.getElem_tiled`. -/
def Gemm.tiled (tm tn I J K : Nat) (alpha : R) (A B : AnyBuf R .real) : Tensor R (Fin I × Fin J) :=
  (untileA tm tn).run ((((J + tn - 1) / tn : Nat) : Int), (alpha, ()))
    (AnyBuf.ofTensor (Gemm.tiles tm tn I J K A B), ()) (Fin I × Fin J)

/-- **`alpha` times the product of two row-major matrices given flat, one entry per work item**: for the matrices
smaller than a tile. Its entries are `Gemm.Lemmas.getElem_entries`. -/
def Gemm.entries (I J K : Nat) (alpha : R) (A B : AnyBuf R .real) : Tensor R (Fin I × Fin J) :=
  gemmEntryA.run ((K : Int), (alpha, ())) (A, (B, ())) (Fin I × Fin J)

end

end NumLean.KernelLang
