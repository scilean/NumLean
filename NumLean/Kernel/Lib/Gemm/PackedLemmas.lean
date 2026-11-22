module

public import NumLean.Kernel.Lib.Internal.Gemm.Packed

/-!
# The matrix product on packed panels of `B`: what it computes

* **`Gemm.Lemmas.getElem_tiledCP`**: in every model, for `0 < tm ≤ I` and `0 < tn ≤ J`, the entries of
  `Gemm.tiledCP` are those of `Gemm.tiledC` (`Gemm.Lemmas.getElem_tiledC`), bit for bit: the same terms in the
  order of `k`, read from the panels. Proved in `Lib/Internal/Gemm/Packed.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The entries of the product on the panels of `B`, in every model**: those of `Gemm.tiledC`, bit for bit. -/
theorem Gemm.Lemmas.getElem_tiledCP (tm tn mb I J K : Nat) (htm : 0 < tm) (htn : 0 < tn) (hI : tm ≤ I) (hJ : tn ≤ J)
    (alpha : R) (A B : AnyBuf R .real) (i : Fin I) (j : Fin J) :
    (Gemm.tiledCP tm tn mb I J K alpha A B)[(⟨i.val * J + j.val,
        Nat.mul_add_lt_mul_of_lt_of_lt_right i.isLt j.isLt⟩ : Fin (I * J))]
      = alpha * Update.fmaSum (fun k => A.view.read (((i.val * K + k : Nat) : Int)))
          (fun k => B.view.read (((k * J + j.val : Nat) : Int))) K :=
  Gemm.Internal.getElem_tiledCP tm tn mb I J K htm htn hI hJ alpha A B i j

end NumLean.KernelLang
