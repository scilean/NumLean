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

/-- **`Gemm.tiledC` on the panels of `B`**: `alpha` times the product of two row-major matrices given flat, by
tiles of `tm x tn` stored into the product, `B` read from its panels (`Gemm.packB`). Two launches: the panels,
then `gemmTileCP`. For `0 < tm ≤ I` and `0 < tn ≤ J` its entries are those of `Gemm.tiledC`, bit for bit
(`Gemm.Lemmas.getElem_tiledCP`). -/
def Gemm.tiledCP (tm tn I J K : Nat) (alpha : R) (A B : AnyBuf R .real) : Tensor R (Fin (I * J)) :=
  (gemmTileCP tm tn).run ((I : Int), ((J : Int), ((K : Int), (alpha, ()))))
    (A, (AnyBuf.ofTensor (Gemm.packB tn J K B), ()))
    [(J + tn - 1) / tn, (I + tm - 1) / tm] (Tensor.ofFn fun _ => 0)
    (Gemm.Lemmas.tileCP_independent tm tn I J K _ _ alpha A.view (AnyBuf.ofTensor (Gemm.packB tn J K B)).view (I * J))

end NumLean.KernelLang
