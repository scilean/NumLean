module

public import NumLean.Kernel.Lib.GemmTileRun

/-!
# The matrix product by tiles stored into the product: its entries

`Gemm.Lemmas.getElem_tiledC`: the entries of `Gemm.tiledC` (`Lib/GemmTileRun.lean`), in every model.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The entries of the product by tiles stored into the product, in every model**: for `0 < tm ≤ I` and
`0 < tn ≤ J`, the entry `(i, j)`, at `i * J + j`, is `alpha` times the fused fold over `k` of the products of the
entries of the two row-major operands. The launch is independent and stores this entry
(`Gemm.Lemmas.tileC_independent`, `tileC_store_mem`). -/
theorem Gemm.Lemmas.getElem_tiledC (tm tn I J K : Nat) (htm : 0 < tm) (htn : 0 < tn) (hI : tm ≤ I) (hJ : tn ≤ J)
    (alpha : R) (A B : AnyBuf R .real) (i : Fin I) (j : Fin J) :
    (Gemm.tiledC tm tn I J K alpha A B)[(⟨i.val * J + j.val,
        Nat.mul_add_lt_mul_of_lt_of_lt_right i.isLt j.isLt⟩ : Fin (I * J))]
      = alpha * Update.fmaSum (fun k => A.view.read (((i.val * K + k : Nat) : Int)))
          (fun k => B.view.read (((k * J + j.val : Nat) : Int))) K :=
  Kernel.Lemmas.getElem_run_of_store (gemmTileC tm tn) _ (A, (B, ())) _ _ _ (i.val * J + j.val) _ _
    (Gemm.Lemmas.tileC_store_mem tm tn I J K htm htn hI hJ alpha A.view B.view i.val j.val i.isLt j.isLt)

/-- **The entries of the product on the panels of `B`, in every model**: those of `Gemm.tiledC`
(`Gemm.Lemmas.getElem_tiledC`), bit for bit: for `0 < tm ≤ I` and `0 < tn ≤ J`, the entry `(i, j)`, at
`i * J + j`, is `alpha` times the fused fold over `k` of the products of the entries of the two row-major operands,
in the order of `k`. -/
theorem Gemm.Lemmas.getElem_tiledCP (tm tn I J K : Nat) (htm : 0 < tm) (htn : 0 < tn) (hI : tm ≤ I) (hJ : tn ≤ J)
    (alpha : R) (A B : AnyBuf R .real) (i : Fin I) (j : Fin J) :
    (Gemm.tiledCP tm tn I J K alpha A B)[(⟨i.val * J + j.val,
        Nat.mul_add_lt_mul_of_lt_of_lt_right i.isLt j.isLt⟩ : Fin (I * J))]
      = alpha * Update.fmaSum (fun k => A.view.read (((i.val * K + k : Nat) : Int)))
          (fun k => B.view.read (((k * J + j.val : Nat) : Int))) K := by
  have hs := Gemm.Lemmas.tileCP_store_mem tm tn I J K htm htn hI hJ alpha A.view
    (AnyBuf.ofTensor (Gemm.packB tn J K B)).view i.val j.val i.isLt j.isLt
  unfold Gemm.tiledCP
  refine (Kernel.Lemmas.getElem_run_of_store (gemmTileCP tm tn)
    ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (AnyBuf.ofTensor (Gemm.packB tn J K B), ()))
    [(J + tn - 1) / tn, (I + tm - 1) / tm] _ _ (i.val * J + j.val) _ _ hs).trans ?_
  congr 1
  refine Gemm.Lemmas.fmaSum_congr K fun k hk => ⟨rfl, ?_⟩
  obtain ⟨hc1, hc2, hc3⟩ := gemmTile.Lemmas.tile_of J tn j.val htn hJ j.isLt
  -- the position of the panels that the tile reads, as a natural number below their size
  have hpos : (((j.val / tn : Nat) : Int) * (K : Int) + (k : Int)) * (tn : Int)
        + ((j.val - min (j.val / tn * tn) (J - tn) : Nat) : Int)
      = (((j.val / tn * K + k) * tn + (j.val - min (j.val / tn * tn) (J - tn)) : Nat) : Int) := by
    push_cast; ring
  have hlt : (j.val / tn * K + k) * tn + (j.val - min (j.val / tn * tn) (J - tn)) < (J + tn - 1) / tn * K * tn := by
    have h1 : j.val / tn * K + k < (J + tn - 1) / tn * K := by
      have := Nat.mul_le_mul_right K (show j.val / tn + 1 ≤ (J + tn - 1) / tn by omega)
      rw [Nat.add_mul, Nat.one_mul] at this
      omega
    have := Nat.mul_le_mul_right tn (show j.val / tn * K + k + 1 ≤ (J + tn - 1) / tn * K by omega)
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  rw [hpos]
  refine (AnyBuf.Lemmas.read_ofTensor (Gemm.packB tn J K B) ⟨_, hlt⟩).trans ?_
  unfold Gemm.packB
  exact Kernel.Lemmas.getElem_run_of_store (gemmPackB tn) ((J : Int), ((K : Int), ())) (B, ())
    [K, (J + tn - 1) / tn] _ _ _ _ hlt (Gemm.Lemmas.packB_store_mem tn J K htn hJ B.view j.val k j.isLt hk)

end NumLean.KernelLang
