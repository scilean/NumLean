/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Ops.Internal.ReduceBlocks

/-!
# The threaded sum and dot product of the host: the laws

The theorems about `Ops.sumByBlocksDense`, `Ops.dotByBlocksDense` (`Ops/ReduceBlocks.lean`), in the namespace
`Ops.Lemmas`, proved in `Ops/Internal/ReduceBlocks.lean`:

* `sumByBlocksDense_eq_tensorSum`, `dotByBlocksDense_eq_tensorDot`: over `ℝ` they are NumLean's `tensorSum`,
  `tensorDot`;
* `sumByBlocksDense_error_le`, `dotByBlocksDense_error_le`: on floats the bounds of `LawfulRoundingTensorRingOps`
  (`|fl(Σ xⱼ) - Σ xⱼ| ≤ γ (N - 1) Σ |xⱼ|`; for the dot product `γ N Σ |pⱼ| + loopUnderflow u η N`): two loops of at
  most `⌈N / 4096⌉ - 1 + 4095 ≤ N - 1` additions in depth.
-/

@[expose] public section

namespace NumLean.KernelLang.Ops.Lemmas

open NumLean.Tensor Internal.Blocks

section Real

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ] [TensorRingOps Rs ℝ] [LawfulTensorRingOps Rs ℝ]

/-- **Over `ℝ`, `sumByBlocksDense` is NumLean's `tensorSum`.** -/
theorem sumByBlocksDense_eq_tensorSum {q : Rank} {shape : Shape q} {n : Nat} (xs : ℝ^[n]) (xmap : Layout shape h(n)) :
    (sumByBlocksDense xs xmap)[(0 : Fin 1)] = TensorRingOps.tensorSum (Ks := Rs) xs xmap := by
  unfold sumByBlocksDense sumBlocked
  split
  · rename_i h
    rw [sumByBlocks_real xs xmap h, TensorRingOps.tensorSum_eq_sum]
    rfl
  · exact sumByChunksDense_eq_tensorSum xs xmap

/-- **Over `ℝ`, `dotByBlocksDense` is NumLean's `tensorDot`** (where `star` is the identity). -/
theorem dotByBlocksDense_eq_tensorDot (hstar : ∀ x : ℝ, star x = x) {q : Rank} {shape : Shape q} {n m : Nat}
    (xs : ℝ^[n]) (xmap : Layout shape h(n)) (ys : ℝ^[m]) (ymap : Layout shape h(m)) :
    (dotByBlocksDense xs xmap ys ymap)[(0 : Fin 1)] = TensorRingOps.tensorDot (Ks := Rs) xs xmap ys ymap := by
  unfold dotByBlocksDense dotBlocked
  split
  · rename_i h
    rw [dotByBlocks_real xs xmap ys ymap h.1 h.2, TensorRingOps.tensorDot_eq_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [hstar]; rfl
  · exact dotByChunksDense_eq_tensorDot hstar xs xmap ys ymap

end Real

section Rounding

open NumLean.Rounding

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] [ToReal R] [LawfulRoundingROps R]

/-- **`sumByBlocksDense`: `|fl(Σ xⱼ) - Σ xⱼ| ≤ γ (N - 1) Σ |xⱼ|`**: the bound of
`LawfulRoundingTensorRingOps.tensorSum_error_le`. -/
theorem sumByBlocksDense_error_le (h0 : AddZeroExact R) {q : Rank} {shape : Shape q} {n : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) :
    let N := shape.numel
    let u := unitRoundoff R
    let γ := Rounding.gamma u
    let s := (sumByBlocksDense xs xmap)[(0 : Fin 1)]
    let x := fun j : FinHTuple shape => toReal (xs.atLayout xmap j)
    ROps.IsFinite s → Rounding.GammaValid u (N - 1) →
    |toReal s - ∑ j : FinHTuple shape, x j| ≤ γ (N - 1) * ∑ j : FinHTuple shape, |x j| := by
  unfold sumByBlocksDense sumBlocked
  split
  · rename_i h
    exact sumByBlocks_error_le xs xmap h
  · exact sumByChunksDense_error_le h0 xs xmap

/-- **`dotByBlocksDense`: `|fl(Σ pⱼ) - Σ pⱼ| ≤ γ N Σ |pⱼ| + loopUnderflow u η N`**: the bound of
`LawfulRoundingTensorRingOps.tensorDot_error_le`. -/
theorem dotByBlocksDense_error_le (h0 : AddZeroExact R) {q : Rank} {shape : Shape q} {n m : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) (ys : R^[m]) (ymap : Layout shape h(m)) :
    let N := shape.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let s := (dotByBlocksDense xs xmap ys ymap)[(0 : Fin 1)]
    let p := fun j : FinHTuple shape => toReal (xs.atLayout xmap j) * toReal (ys.atLayout ymap j)
    ROps.IsFinite s → Rounding.GammaValid u N →
    |toReal s - ∑ j : FinHTuple shape, p j| ≤
      γ N * ∑ j : FinHTuple shape, |p j| + Rounding.loopUnderflow u η N := by
  unfold dotByBlocksDense dotBlocked
  split
  · rename_i h
    exact dotByBlocks_error_le xs xmap ys ymap h.1 h.2
  · exact dotByChunksDense_error_le h0 xs xmap ys ymap

end Rounding

end NumLean.KernelLang.Ops.Lemmas
