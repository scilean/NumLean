module

public import NumLean.Kernel.Lib.Gemm.TileC

/-!
# The matrix product on the host with `B` packed into panels

`gemmTileC` (`Lib/Gemm/TileC.lean`) reads, for every `k`, `tn` consecutive entries of a row of `B` that lies `J`
entries after the one before: a new page of memory at every `k` once a row is longer than a page. Here:

* `gemmPackB tn`: `B` copied once into panels, the panel `gx` the `K x tn` columns of the tile column `gx`;
* `gemmTileCP tm tn`: `gemmTileC tm tn` reading the panels;
* `Gemm.packStores`, `Gemm.tileCPStores`: the specification side.

The theorems are in `Lib/Gemm/TileCPLemmas.lean` (proved in `Lib/Internal/Gemm/TileCP.lean`); the launches
`Gemm.packB`, `Gemm.tiledCP` and their entries (those of `Gemm.tiledC`, bit for bit) are in `Lib/Gemm/Packed.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-! ### Packed `B`

For large matrices `gemmTileC` reads, for every `k`, `tn` consecutive entries of a row of `B` that lies `J`
entries after the one before: a new page of memory at every `k` once a row is longer than a page, which the
translation buffer and the prefetcher of a CPU do not follow (on an i7-9750H, `Float32` at `2000 x 2000`: 36
GFLOP/s, OpenBLAS 102). `gemmPackB tn` copies `B` once into **panels**: the panel `gx` is the `K x tn` columns of
the tile column `gx`, row-major, so a tile reads `tn K` consecutive scalars. `gemmTileCP tm tn` is `gemmTileC tm tn`
reading the panels (82 GFLOP/s there, packing included). The terms and their order are those of `gemmTileC`: the
same bits (`Gemm.Lemmas.getElem_tiledCP`, `Lib/Gemm/PackedLemmas.lean`). -/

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

/-- **`gemmTileC` on the panels of `B`** (`gemmPackB`), **the rows of tiles in blocks**: the tile `(gy, gx)` reads
the term `k` of its column `n` at `(gx K + k) tn + n` of the panels instead of at `k J + col0 + n` of `B`; the rest
is the text of `gemmTileC`. The grid is `[YB, GX, MB]`: the group `(yb, gx, yi)` is the tile in the row
`gy = yb MB + yi` and the column `gx` of tiles. The host runs the grid as three nested loops, so a block of `MB`
rows of tiles is multiplied by every panel before the next block: its rows of `A` stay in the cache while the
panels go by (with one block, `YB = 1`, the order of `gemmTileC`: every row of tiles for a panel, all of `A`
read once per panel). A tile beyond the last row (`gy tm ≥ I`, when `YB MB` is more than the rows of tiles)
stores nothing. -/
def gemmTileCP (tm tn : Nat) : Kernel :=
  kernel% (I J K : int) (alpha : real) [A, Bp] -> [C] items [_tz < 1, _ty < 1, _tx < 1] groups [yb, gx, yi] =>
    let row0 := min(I - ↑(tm), (yb * oextent(2) + yi) * ↑(tm))
    let col0 := min(J - ↑(tn), gx * ↑(tn))
    let mut acc : real[tm, tn] := mat% _m in [0:tm], _n in [0:tn] => 0
    for k in [0:K] do
      acc := mat% m in [0:tm], n in [0:tn] => fma(A[(row0 + m) * K + k], Bp[(gx * K + k) * ↑(tn) + n], acc[m, n])
    if (yb * oextent(2) + yi) * ↑(tm) <= I - ↑(tm) && gx * ↑(tn) <= J - ↑(tn) then
      for% m in [0:tm] do
        for% n in [0:tn] do
          C[(row0 + m) * J + (col0 + n)] := alpha * acc[m, n]
    else
      for% m in [0:tm] do
        for% n in [0:tn] do
          if row0 + m >= (yb * oextent(2) + yi) * ↑(tm) && col0 + n >= gx * ↑(tn) then
            C[(row0 + m) * J + (col0 + n)] := alpha * acc[m, n]

derive_steps gemmTileCP

/-- **The stores of the tile `(gy, gx)` of `gemmTileCP`**: those of `Gemm.tileCStores`, the term `k` of the column
`n` read from the panels `Bp` at `(gx K + k) tn + n`. The specification side of `gemmTileCP`
(`Gemm.Lemmas.evalGroup_tileCP`). -/
def Gemm.tileCPStores {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    (tm tn I J K : Nat) (alpha : R) (A Bp : BufView R .real) (gy gx : Nat) : List (Int × R) :=
  (List.finRange tm).flatMap fun m => (List.finRange tn).flatMap fun n =>
    if (gy : Int) * (tm : Int) ≤ Gemm.tileStart I tm gy + (m.val : Int)
        ∧ (gx : Int) * (tn : Int) ≤ Gemm.tileStart J tn gx + (n.val : Int) then
      [((Gemm.tileStart I tm gy + (m.val : Int)) * (J : Int) + (Gemm.tileStart J tn gx + (n.val : Int)),
        alpha * Update.fmaSum
          (fun k => A.read ((Gemm.tileStart I tm gy + (m.val : Int)) * (K : Int) + (k : Int)))
          (fun k => Bp.read (((gx : Int) * (K : Int) + (k : Int)) * (tn : Int) + (n.val : Int))) K)]
    else []

/-- The signature of `gemmPackB`: `J`, `K`; `B`; the panels. -/
abbrev Gemm.packSig : Sig := { params := [Ty.int, Ty.int], bufs := [Ty.real], outs := [Ty.real] }

/-- **The stores of the group `(k, gx)` of `gemmPackB`**: for every `n < tn`, the entry `B[k, start + n]` at
`(gx K + k) tn + n`. The specification side of `gemmPackB` (`Gemm.Lemmas.evalGroup_packB`). -/
def Gemm.packStores {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] (tn J K : Nat) (B : BufView R .real) (k gx : Nat) : List (Int × R) :=
  (List.finRange tn).map fun n =>
    ((((gx : Int) * (K : Int) + (k : Int)) * (tn : Int) + (n.val : Int)),
      B.read ((k : Int) * (J : Int) + (Gemm.tileStart J tn gx + (n.val : Int))))

end NumLean.KernelLang
