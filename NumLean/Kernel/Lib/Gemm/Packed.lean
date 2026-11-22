module

public import NumLean.Kernel.Lib.Gemm.Entry
public import NumLean.Kernel.Lib.Gemm.TileCPLemmas

/-!
# The matrix product on packed panels of `B`: the launches

* `Gemm.packB tn J K B`: the panels of `B`, one launch of `gemmPackB` (`Lib/Gemm/TileCP.lean`);
* `Gemm.tiledCP tm tn I J K alpha A B`: the panels, then one launch of `gemmTileCP`. Its entries are those of
  `Gemm.tiledC` (`Lib/Gemm/Entry.lean`), bit for bit: `Gemm.Lemmas.getElem_tiledCP` (`Lib/Gemm/PackedLemmas.lean`).

There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The panels of the row-major `K x J` matrix `B`** given flat: one launch of `gemmPackB tn` over the grid
`[K, ⌈J / tn⌉]` into `⌈J / tn⌉ K tn` scalars (`Lib/Gemm/TileCP.lean`). For `0 < tn ≤ J`; read where `gemmTileCP`
reads them, they are the entries of `B` (`Gemm.Lemmas.packB_store_mem`). -/
def Gemm.packB (tn J K : Nat) (B : AnyBuf R .real) : Tensor R (Fin ((J + tn - 1) / tn * K * tn)) :=
  (gemmPackB tn).run ((J : Int), ((K : Int), ())) (B, ()) [K, (J + tn - 1) / tn] (Tensor.ofFn fun _ => 0)
    (Gemm.Lemmas.packB_independent tn J K _ B.view _)

/-- **The blocks of the rows of tiles** for `GY` rows of tiles and about `mb` of them per block: `(YB, MB)`, `YB`
blocks of `MB` rows of tiles, as even as they can be (`YB = ⌈GY / mb⌉`, `MB = ⌈GY / YB⌉`, so that at most `YB - 1`
rows of tiles beyond the last are run, which store nothing). `mb = 0` is one block of every row of tiles: the order
of `gemmTileC`. They cover the rows of tiles (`Gemm.Lemmas.rowBlocks_cover`). -/
def Gemm.rowBlocks (GY mb : Nat) : Nat × Nat :=
  let YB := if mb = 0 then 1 else max 1 ((GY + mb - 1) / mb)
  (YB, (GY + YB - 1) / YB)

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R] [ROps R] [SmallTensorOps R Rt] in
/-- **The blocks of `Gemm.rowBlocks` cover the rows of tiles**, and a block has a row of tiles when there is one. -/
theorem Gemm.Lemmas.rowBlocks_cover (GY mb : Nat) (hGY : 0 < GY) :
    0 < (Gemm.rowBlocks GY mb).2 ∧ GY ≤ (Gemm.rowBlocks GY mb).1 * (Gemm.rowBlocks GY mb).2 := by
  unfold Gemm.rowBlocks
  generalize hY : (if mb = 0 then 1 else max 1 ((GY + mb - 1) / mb)) = YB
  have hYB : 0 < YB := by
    rw [← hY]
    split
    · omega
    · exact Nat.lt_of_lt_of_le Nat.one_pos (Nat.le_max_left _ _)
  have e1 := Nat.div_add_mod (GY + YB - 1) YB
  have e2 := Nat.mod_lt (GY + YB - 1) hYB
  dsimp only
  constructor
  · exact Nat.div_pos (by omega) hYB
  · generalize YB * ((GY + YB - 1) / YB) = P at e1 ⊢
    omega

/-- **`Gemm.tiledC` on the panels of `B`**: `alpha` times the product of two row-major matrices given flat, by
tiles of `tm x tn` stored into the product, `B` read from its panels (`Gemm.packB`), the rows of tiles in blocks of
about `mb` (`Gemm.rowBlocks`; `0`: one block). Two launches: the panels, then `gemmTileCP` over the grid
`[YB, ⌈J / tn⌉, MB]`. For `0 < tm ≤ I` and `0 < tn ≤ J` its entries are those of `Gemm.tiledC`, bit for bit, for
every `mb` (`Gemm.Lemmas.getElem_tiledCP`). -/
def Gemm.tiledCP (tm tn mb I J K : Nat) (alpha : R) (A B : AnyBuf R .real) : Tensor R (Fin (I * J)) :=
  (gemmTileCP tm tn).run ((I : Int), ((J : Int), ((K : Int), (alpha, ()))))
    (A, (AnyBuf.ofTensor (Gemm.packB tn J K B), ()))
    [(Gemm.rowBlocks ((I + tm - 1) / tm) mb).1, (J + tn - 1) / tn, (Gemm.rowBlocks ((I + tm - 1) / tm) mb).2]
    (Tensor.ofFn fun _ => 0)
    (Gemm.Lemmas.tileCP_independent tm tn I J K _ _ _ alpha A.view (AnyBuf.ofTensor (Gemm.packB tn J K B)).view
      (I * J))

end NumLean.KernelLang
