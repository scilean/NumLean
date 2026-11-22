module

public import NumLean.Kernel.Lib.Internal.Gemm.TileCP

/-!
# The tiles on packed panels of `B`: what they compute

The theorems about `gemmPackB` and `gemmTileCP` (`Lib/Gemm/TileCP.lean`), in the namespace `Gemm.Lemmas`, proved in
`Lib/Internal/Gemm/TileCP.lean`:

* **`tileCP_independent`**, **`packB_independent`**: both launches are independent (the tiles over a grid
  `[YB, GX, MB]`, the panels over `[K, ⌈J / tn⌉]`), for every size of tile and panel, extents and inputs;
* `evalGroup_tileCP`, `outStores_tileCP` (`Gemm.tileCPStores`), `evalGroup_packB`, `outStores_packB`
  (`Gemm.packStores`): what a group and a launch store, in every model;
* `tileCP_store_mem`: every entry of the product is stored, its terms read from the panel of its tile column;
  `packB_store_mem`: the panels hold `B[k, j]` where `gemmTileCP` reads it.

The entries of the launch `Gemm.tiledCP` are `Gemm.Lemmas.getElem_tiledCP` (`Lib/Gemm/PackedLemmas.lean`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

namespace Gemm

/-- **The launch of `gemmTileCP` is independent** over a grid `[YB, GX, MB]`, for every size of tile, extents,
inputs, grid and output size: the groups are distinct tiles, whose positions are those of `gemmTileC`. -/
theorem Lemmas.tileCP_independent (tm tn I J K YB GX MB : Nat) (alpha : R) (A Bp : BufView R .real) (m : Nat) :
    (gemmTileCP tm tn).Independent (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ()))
      [YB, GX, MB] m :=
  Internal.tileCP_independent tm tn I J K YB GX MB alpha A Bp m

/-- **The launch of `gemmTileCP` stores every entry of the product**, over a grid `[YB, ⌈J / tn⌉, MB]` whose
blocks cover the rows of tiles, the term `k` read from the panel of the tile column `j / tn` at its column
`j - start`. -/
theorem Lemmas.tileCP_store_mem (tm tn I J K YB MB : Nat) (htm : 0 < tm) (htn : 0 < tn) (hI : tm ≤ I)
    (hJ : tn ≤ J) (hMB : 0 < MB) (hcov : (I + tm - 1) / tm ≤ YB * MB) (alpha : R) (A Bp : BufView R .real) (i j : Nat) (hi : i < I) (hj : j < J) :
    ((((i * J + j : Nat)) : Int), alpha * Update.fmaSum (fun k => A.read (((i * K + k : Nat) : Int)))
        (fun k => Bp.read ((((j / tn : Nat) : Int) * (K : Int) + (k : Int)) * (tn : Int)
          + ((j - min (j / tn * tn) (J - tn) : Nat) : Int))) K)
      ∈ (gemmTileCP tm tn).outStores (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ()))
          [YB, (J + tn - 1) / tn, MB] 0 :=
  Internal.tileCP_store_mem tm tn I J K YB MB htm htn hI hJ hMB hcov alpha A Bp i j hi hj

/-- **The launch of `gemmPackB` is independent** over the grid `[K, GX]`. -/
theorem Lemmas.packB_independent (tn J K GX : Nat) (B : BufView R .real) (m : Nat) :
    (gemmPackB tn).Independent (R := R) ((J : Int), ((K : Int), ())) (B, ()) [K, GX] m :=
  Internal.packB_independent tn J K GX B m

/-- **The launch of `gemmPackB` stores `B[k, j]` where `gemmTileCP` reads it.** -/
theorem Lemmas.packB_store_mem (tn J K : Nat) (htn : 0 < tn) (hJ : tn ≤ J) (B : BufView R .real) (j k : Nat)
    (hj : j < J) (hk : k < K) :
    ((((j / tn * K + k) * tn + (j - min (j / tn * tn) (J - tn)) : Nat) : Int), B.read (((k * J + j : Nat) : Int)))
      ∈ (gemmPackB tn).outStores (R := R) ((J : Int), ((K : Int), ())) (B, ()) [K, (J + tn - 1) / tn] 0 :=
  Internal.packB_store_mem tn J K htn hJ B j k hj hk

end Gemm

end NumLean.KernelLang
