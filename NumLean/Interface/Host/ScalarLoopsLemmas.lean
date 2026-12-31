/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.ScalarLoops
public import NumLean.Interface.TensorAlgebraLemmas

/-!
# The loops of the float scalars are the generic loops

* `Lemmas.realLoops_eq`: `realLoops`, which does not look at the flags of conjugation, is the generic structure where `star`
  does nothing;
* `Lemmas.loops32_eq`, `loops64_eq`: `Loops32.ops` and `Loops64.ops` are `realLoops`. (No declaration of the library names the
  generic structure at a float: `Tests/Scalar/FloatTensorRingOpsDiamonds.lean`.)
-/

@[expose] public section

namespace NumLean.Lemmas

open NumLean.Tensor

/-- `realLoops` are the generic loops when `star` does nothing. (Proof obligation of the loops of the real scalars.) -/
theorem realLoops_eq {Ks K : Type} [ArrayType Ks K] [HasDefaultFlatRepr K Ks] [RingOps K] [Star K]
    (hstar : ∀ x : K, star x = x) : (realLoops : TensorRingOps Ks K) = instTensorRingOpsOfArrayType := by
  have h : ∀ (c : Bool) (x : K), starIf c x = x := by
    intro c x; cases c
    · rfl
    · exact hstar x
  refine TensorRingOps.Lemmas.ext _ _ rfl rfl rfl rfl rfl rfl ?_ rfl ?_ ?_ ?_
  · funext an xn yn ra rc rows cols conjA alpha beta A amap x xmap y ymap hymap
    show ArrayType.tensorGemv false alpha beta A amap x xmap y ymap hymap
      = ArrayType.tensorGemv conjA alpha beta A amap x xmap y ymap hymap
    simp only [ArrayType.tensorGemv, Vector.tensorGemv, h]
  · funext an bn cn rb ri rj rk bs is js ks conjA conjB alpha beta A amap B bmap C cmap hcmap
    show ArrayType.tensorGemm false false alpha beta A amap B bmap C cmap hcmap
      = ArrayType.tensorGemm conjA conjB alpha beta A amap B bmap C cmap hcmap
    simp only [ArrayType.tensorGemm, Vector.tensorGemm, h]
  · funext an xn ra rc rows cols conjA alpha A amap x xmap
    show ArrayType.tensorGemvNew false alpha A amap x xmap = ArrayType.tensorGemvNew conjA alpha A amap x xmap
    simp only [ArrayType.tensorGemvNew, Vector.tensorGemvNew, Vector.tensorGemv, h]
  · funext an bn rb ri rj rk bs is js ks conjA conjB alpha A amap B bmap
    show ArrayType.tensorGemmNew false false alpha A amap B bmap
      = ArrayType.tensorGemmNew conjA conjB alpha A amap B bmap
    simp only [ArrayType.tensorGemmNew, Vector.tensorGemmNew, Vector.tensorGemm, h]

set_option hygiene false in
/-- Closes `ops = base` for the structure `ops` of `tensor_loops` unfolded to its methods: in every case of the axes the
method is that of `base`. -/
scoped macro "tensor_loops_eq" : tactic => `(tactic| (
    refine TensorRingOps.Lemmas.ext _ _ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_
    · funext r n shape x xmap
      rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
        | rfl
        | exact match shape, xmap with
            | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩ => rfl
        | exact match shape, xmap with
            | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩ => rfl
    · funext r m n shape a x xmap y ymap hinj
      rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
        | rfl
        | exact match shape, xmap, ymap, hinj with
            | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, hinj => by share_eq
        | exact match shape, xmap, ymap, hinj with
            | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩, hinj => rfl
    · funext r n shape a x xmap ymap hinj hd
      rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
        | rfl
        | exact match shape, xmap, ymap, hinj, hd with
            | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, hinj, hd => rfl
        | exact match shape, xmap, ymap, hinj, hd with
            | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩, hinj, hd => rfl
    · funext r n shape a x xmap hinj
      rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
        | rfl
        | exact match shape, xmap, hinj with
            | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, hinj => rfl
        | exact match shape, xmap, hinj with
            | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩, hinj => rfl
    · funext r m n shape x xmap y ymap
      rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
        | rfl
        | exact match shape, xmap, ymap with
            | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩ => by share_eq
        | exact match shape, xmap, ymap with
            | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩ => rfl
    · funext r m n shape x xmap y ymap hinj
      rcases r with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
        | rfl
        | exact match shape, xmap, ymap, hinj with
            | .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, hinj => by share_eq
        | exact match shape, xmap, ymap, hinj with
            | .prod (.leaf _) (.leaf _), ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩, hinj => rfl
    · funext an xn yn ra rc rows cols conjA alpha beta A amap x xmap y ymap hinj
      cases beta <;> cases ra <;> cases rc <;> first
        | rfl
        | exact match rows, cols, amap, xmap, ymap, hinj with
            | .leaf _, .leaf _, ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
                ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, hinj => rfl
    · funext an xn yn rr rc rows cols alpha x xmap y ymap A amap hinj
      cases rr <;> cases rc <;> first
        | rfl
        | exact match rows, cols, xmap, ymap, amap, hinj with
            | .leaf _, .leaf _, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩, ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩, hinj => rfl
    · funext an bn cn rb ri rj rk bs is js ks conjA conjB alpha beta A amap B bmap C cmap hinj
      cases beta <;> cases rb <;> cases ri <;> cases rj <;> cases rk <;> first
        | rfl
        | exact match bs, is, js, ks, amap, bmap, cmap, hinj with
            | .unit, .leaf _, .leaf _, .leaf _, ⟨⟨.leaf _, .prod .unit (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩,
                ⟨⟨.leaf _, .prod .unit (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩,
                ⟨⟨.leaf _, .prod .unit (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩, hinj => rfl
        | exact match bs, is, js, ks, amap, bmap, cmap, hinj with
            | .leaf _, .leaf _, .leaf _, .leaf _,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩, hinj => rfl
    · funext an xn ra rc rows cols conjA alpha A amap x xmap
      cases ra <;> cases rc <;> first
        | rfl
        | exact match rows, cols, amap, xmap with
            | .leaf _, .leaf _, ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.leaf (.leaf _))⟩, _⟩,
                ⟨⟨.leaf _, .leaf (.leaf _)⟩, _⟩ => rfl
    · funext an bn rb ri rj rk bs is js ks conjA conjB alpha A amap B bmap
      cases rb <;> cases ri <;> cases rj <;> cases rk <;> first
        | rfl
        | exact match bs, is, js, ks, amap, bmap with
            | .unit, .leaf _, .leaf _, .leaf _, ⟨⟨.leaf _, .prod .unit (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩,
                ⟨⟨.leaf _, .prod .unit (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩ => rfl
        | exact match bs, is, js, ks, amap, bmap with
            | .leaf _, .leaf _, .leaf _, .leaf _,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩,
                ⟨⟨.leaf _, .prod (.leaf (.leaf _)) (.prod (.leaf (.leaf _)) (.leaf (.leaf _)))⟩, _⟩ => rfl))

/-- **`Loops32.ops` are the generic loops** (`realLoops`, which is `instTensorRingOpsOfArrayType` by `realLoops_eq`). -/
theorem loops32_eq : Loops32.ops = realLoops := by
  unfold Loops32.ops Loops32.sum Loops32.axpy Loops32.axpySelf Loops32.scal Loops32.dot Loops32.mul Loops32.gemv
    Loops32.ger Loops32.gemm Loops32.gemvNew Loops32.gemmNew Loops32.axpy₁ Loops32.dot₁ Loops32.mul₁
  tensor_loops_eq

/-- **`Loops64.ops` are the generic loops** (`realLoops`, which is `instTensorRingOpsOfArrayType` by `realLoops_eq`). -/
theorem loops64_eq : Loops64.ops = realLoops := by
  unfold Loops64.ops Loops64.sum Loops64.axpy Loops64.axpySelf Loops64.scal Loops64.dot Loops64.mul Loops64.gemv
    Loops64.ger Loops64.gemm Loops64.gemvNew Loops64.gemmNew Loops64.axpy₁ Loops64.dot₁ Loops64.mul₁
  tensor_loops_eq

end NumLean.Lemmas
