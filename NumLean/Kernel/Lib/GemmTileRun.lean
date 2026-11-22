module

public import NumLean.Kernel.Lib.GemmTile
public import NumLean.Kernel.Lib.Internal.GemmTileC
public import NumLean.Kernel.Lib.Internal.GemmTileCP

/-!
# The matrix product by tiles stored into the product: the launch

`Gemm.tiledC tm tn I J K alpha A B`: `alpha` times the product of two row-major matrices given as buffers of
reals, as the flat row-major tensor of `I J` scalars: **one launch** of `gemmTileC tm tn`
(`Lib/GemmTile.lean`) over the grid of `⌈J / tn⌉ x ⌈I / tm⌉` tiles, which store their entries into the product.
For `0 < tm ≤ I` and `0 < tn ≤ J`; its entries are `Gemm.Lemmas.getElem_tiledC` (`Lib/GemmTileLemmas.lean`).

The proof the launch takes is `Gemm.Lemmas.tileC_independent` (`Lib/Internal/GemmTileC.lean`): for every size of
tile, extents and grid, no two tiles store to one location. This is why the launch is in a file of its own: the
kernel is defined before the proof, the launch after.

There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **`alpha` times the product of two row-major matrices given flat, by tiles of `tm x tn` stored into the
product**: `A` is `I x K`, `B` is `K x J`; the entry `(i, j)` is at `i * J + j`. One launch of `gemmTileC`. For
`0 < tm ≤ I` and `0 < tn ≤ J`; its entries are `Gemm.Lemmas.getElem_tiledC`. -/
def Gemm.tiledC (tm tn I J K : Nat) (alpha : R) (A B : AnyBuf R .real) : Tensor R (Fin (I * J)) :=
  (gemmTileC tm tn).run ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (B, ()))
    [(J + tn - 1) / tn, (I + tm - 1) / tm] (Tensor.ofFn fun _ => 0)
    (Gemm.Lemmas.tileC_independent tm tn I J K _ _ alpha A.view B.view (I * J))

/-- **The panels of the row-major `K x J` matrix `B`** given flat: one launch of `gemmPackB tn` over the grid
`[K, ⌈J / tn⌉]` into `⌈J / tn⌉ K tn` scalars (`Lib/GemmTile.lean`). For `0 < tn ≤ J`; read where `gemmTileCP`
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
