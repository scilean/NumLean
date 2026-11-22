module

public import NumLean.Kernel.Lib.Internal.GemmTile
public import NumLean.Kernel.Lib.Internal.GemmTileC
public import NumLean.Kernel.Lib.Internal.GemmTileRun

/-!
# The matrix product by tiles: what it computes

The theorems about the kernels and the launches of `Lib/GemmTile.lean` and `Lib/GemmTileRun.lean`. They are proved
in `Lib/Internal/GemmTile.lean`, `Lib/Internal/GemmTileC.lean` and `Lib/Internal/GemmTileRun.lean`; the ones to
use:

**The tiles stored into the product** (`gemmTileC`, `Gemm.tiledC`; namespace `Gemm.Lemmas`):

* **`getElem_tiledC`**: in every model, for `0 < tm ≤ I` and `0 < tn ≤ J`, the entry of
  `Gemm.tiledC tm tn I J K alpha A B` at `i * J + j` is `alpha * Update.fmaSum (A[i K + k]) (B[k J + j]) K`: the
  fold of `gemmBatch` (`Ops.Lemmas.getElem_gemmNewR`) and of `Gemm.entry` (`Ops.Lemmas.entry_eq_fmaSum`);
* **`tileC_independent`**: the launch of `gemmTileC` is independent, for every size of tile, extents, inputs,
  grid of groups and output size: the proposition that `Kernel.run` demands. Overlapping tiles do not store the
  entries they share twice: a tile stores an entry only if no tile before it on an axis has it;
* `evalGroup_tileC`, `outStores_tileC`: what a group and a launch store (`Gemm.tileCStores`), in every model;
* `tileC_store_mem`: every entry of the product is stored by the launch over `⌈J / tn⌉ x ⌈I / tm⌉` groups.

**The tiles on packed panels of `B`** (`gemmPackB`, `gemmTileCP`, `Gemm.packB`, `Gemm.tiledCP`; `Lib/Internal/GemmTileCP.lean`):

* **`getElem_tiledCP`**: in every model, for `0 < tm ≤ I` and `0 < tn ≤ J`, the entries of
  `Gemm.tiledCP tm tn I J K alpha A B` are those of `Gemm.tiledC` (`getElem_tiledC`), bit for bit: the same terms
  in the order of `k`, read from the panels;
* `tileCP_independent`, `packB_independent`: both launches are independent (the panels over the grid `[K, ⌈J / tn⌉]`);
* `evalGroup_tileCP`, `outStores_tileCP` (`Gemm.tileCPStores`), `evalGroup_packB`, `outStores_packB`
  (`Gemm.packStores`): what a group and a launch store;
* `tileCP_store_mem`: every entry of the product is stored, its terms read from the panel of its tile column;
  `packB_store_mem`: the panels hold `B[k, j]` where `gemmTileCP` reads it.

**The tiles as output elements** (`gemmTile`, `untile`, `Gemm.tiled`) and **the entries** (`gemmEntry`):

* `gemmTile.Lemmas.evalAt_get`: **what a work item of `gemmTile` computes**, in every model: the entry `(m, n)` of
  its tile is the fused fold over `k` (`Update.fmaSum`) of the products of the entries of the row `start + m` of
  `A` and the column `start + n` of `B`, with `start = gemmTile.start` of its tile on each axis;
* `untile.Lemmas.evalAt_eq`, `untileA.Lemmas.evalAt_eq`: the scalar of the tiles that the work item `(i, j)` of
  `untile` reads (`untileA`: times `alpha`);
* `gemmEntry.Lemmas.evalAt_eq`, `gemmEntryA.Lemmas.evalAt_eq`: the work item `(i, j)` computes the fused fold over
  `k` (times `alpha`);
* `Gemm.Lemmas.getElem_tiles`: the scalars of `Gemm.tiles` (the launch of `gemmTile`), for every extent;
* **`Gemm.Lemmas.getElem_tiled`**: in every model, for `0 < tm ≤ I` and `0 < tn ≤ J`, the entry `(i, j)` of
  `Gemm.tiled tm tn I J K alpha A B` is `alpha * Update.fmaSum (A[i K + k]) (B[k J + j]) K`, overlapping tiles
  included;
* **`Gemm.Lemmas.getElem_entries`**: the same for `Gemm.entries`, for every extent;
* `gemmTile.Lemmas.start_eq`, `gemmTile.Lemmas.tile_of`: for a tile that fits its axis the start is
  `min (a t) (ext - t)`, and the tile `i / t` of an index `i` starts at or before `i`, less than `t` before it;
* `gemmTile.Lemmas.axisIndex_pair`: the indices of the work item `i J + j` of a launch over `I x J`;
* `gemmTile.Lemmas.forLoop_mat`: a loop that adds one fused term to every entry of a matrix of sums.

**Independence of the per-element launches.** `Gemm.tiles`, `Gemm.tiled` and `Gemm.entries` are launches of
per-element kernels (`ElemKernel.runFlat`, `ElemKernel.run`): a work item stores its element at its own position,
and `ElemKernel.Lemmas.independent_toKernel` is the proof, which the launch takes by itself. The overlapping tiles
are different elements of the output of `gemmTile`; no location is stored twice.
-/
