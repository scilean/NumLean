module

public import NumLean.Kernel.Ops.ReduceDenseLemmas
public import NumLean.Kernel.Ring.RoundingLemmas

/-!
# Reductions of a matrix stored by columns: the rounding bounds

The bounds of `LawfulRoundingTensorRingOps` for `Ops.sumByChunksDense` and `Ops.dotByChunksDense` (`Ops/ReduceDense.lean`): for a matrix
stored by columns they are the bounds of `sumByChunks`, `dotByChunks` on the contiguous range (`Ops.Lemmas.sumByChunks_error_le`,
`dotByChunks_error_le`), and the sums in them are the same (`Layout.Lemmas.sum_denseIdx`,
`Layout.Lemmas.atLayout_denseRange`: the same entries); otherwise they are the bounds of `sumByChunks`, `dotByChunks`.
-/

@[expose] public section

namespace NumLean.KernelLang.Ops.Lemmas

open NumLean.Tensor NumLean.Rounding NumLean.LawfulRoundingROps

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] [ToReal R] [LawfulRoundingROps R]

/-- `sumByChunksDenseMat`: the bound of `sumByChunks_error_le`. -/
theorem sumByChunksDenseMat_error_le (h0 : AddZeroExact R) {shape : Shape (.prod .leaf .leaf)} {n : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) :
    let N := shape.numel
    let u := unitRoundoff R
    let γ := Rounding.gamma u
    let s := (sumByChunksDenseMat xs xmap)[(0 : Fin 1)]
    let x := fun j : FinHTuple shape => toReal (xs.atLayout xmap j)
    ROps.IsFinite s → Rounding.GammaValid u (N - 1) →
    |toReal s - ∑ j : FinHTuple shape, x j| ≤ γ (N - 1) * ∑ j : FinHTuple shape, |x j| := by
  match shape, xmap with
  | .prod (.leaf I) (.leaf K), xmap =>
    by_cases h : Layout.colDense xmap = true
    · have e : sumByChunksDenseMat xs xmap = sumByChunks xs (Layout.denseRange xmap h) := by simp only [sumByChunksDenseMat, h, dite_true]
      have key := sumByChunks_error_le h0 xs (Layout.denseRange xmap h)
      intro N u γ s x hfin hn
      have hsum : ∀ (F : R → ℝ), ∑ j : FinHTuple h(I, K), F (xs.atLayout xmap j)
          = ∑ k : FinHTuple h(I * K), F (xs.atLayout (Layout.denseRange xmap h) k) := fun F => by
        rw [← Layout.Lemmas.sum_denseIdx]
        exact Finset.sum_congr rfl fun j _ => by rw [Layout.Lemmas.atLayout_denseRange xs xmap h j]
      simp only [s, e] at hfin ⊢
      rw [hsum toReal, hsum (fun r => |toReal r|)]
      exact key hfin hn
    · have e : sumByChunksDenseMat xs xmap = sumByChunks xs xmap := dite_eq_right h
      simp only [e]
      exact sumByChunks_error_le h0 xs xmap

/-- **`sumByChunksDense`: `|fl(Σ xⱼ) - Σ xⱼ| ≤ γ (N - 1) Σ |xⱼ|`**: the bound of
`LawfulRoundingTensorRingOps.tensorSum_error_le`. -/
theorem sumByChunksDense_error_le (h0 : AddZeroExact R) {q : Rank} {shape : Shape q} {n : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) :
    let N := shape.numel
    let u := unitRoundoff R
    let γ := Rounding.gamma u
    let s := (sumByChunksDense xs xmap)[(0 : Fin 1)]
    let x := fun j : FinHTuple shape => toReal (xs.atLayout xmap j)
    ROps.IsFinite s → Rounding.GammaValid u (N - 1) →
    |toReal s - ∑ j : FinHTuple shape, x j| ≤ γ (N - 1) * ∑ j : FinHTuple shape, |x j| := by
  unfold sumByChunksDense
  split
  · exact sumByChunksDenseMat_error_le h0 xs _
  · exact sumByChunks_error_le h0 xs _

/-- `dotByChunksDenseMat`: the bound of `dotByChunks_error_le`. -/
theorem dotByChunksDenseMat_error_le (h0 : AddZeroExact R) {shape : Shape (.prod .leaf .leaf)} {n m : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) (ys : R^[m]) (ymap : Layout shape h(m)) :
    let N := shape.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let s := (dotByChunksDenseMat xs xmap ys ymap)[(0 : Fin 1)]
    let p := fun j : FinHTuple shape => toReal (xs.atLayout xmap j) * toReal (ys.atLayout ymap j)
    ROps.IsFinite s → Rounding.GammaValid u N →
    |toReal s - ∑ j : FinHTuple shape, p j| ≤
      γ N * ∑ j : FinHTuple shape, |p j| + Rounding.loopUnderflow u η N := by
  match shape, xmap, ymap with
  | .prod (.leaf I) (.leaf K), xmap, ymap =>
    by_cases h : Layout.colDense xmap = true ∧ Layout.colDense ymap = true
    · have e : dotByChunksDenseMat xs xmap ys ymap
          = dotByChunks xs (Layout.denseRange xmap h.1) ys (Layout.denseRange ymap h.2) := by
        simp only [dotByChunksDenseMat, h, and_self, dite_true]
      have key := dotByChunks_error_le h0 xs (Layout.denseRange xmap h.1) ys (Layout.denseRange ymap h.2)
      intro N u η γ s p hfin hn
      have hsum : ∀ (F : R → R → ℝ), ∑ j : FinHTuple h(I, K), F (xs.atLayout xmap j) (ys.atLayout ymap j)
          = ∑ k : FinHTuple h(I * K),
              F (xs.atLayout (Layout.denseRange xmap h.1) k) (ys.atLayout (Layout.denseRange ymap h.2) k) :=
        fun F => by
          rw [← Layout.Lemmas.sum_denseIdx]
          exact Finset.sum_congr rfl fun j _ => by
            rw [Layout.Lemmas.atLayout_denseRange xs xmap h.1 j, Layout.Lemmas.atLayout_denseRange ys ymap h.2 j]
      simp only [s, e] at hfin ⊢
      rw [hsum (fun a b => toReal a * toReal b), hsum (fun a b => |toReal a * toReal b|)]
      exact key hfin hn
    · have e : dotByChunksDenseMat xs xmap ys ymap = dotByChunks xs xmap ys ymap := dite_eq_right h
      simp only [e]
      exact dotByChunks_error_le h0 xs xmap ys ymap

/-- **`dotByChunksDense`: `|fl(Σ xⱼ yⱼ) - Σ xⱼ yⱼ| ≤ γ N Σ |xⱼ yⱼ| + loopUnderflow u η N`**: the bound of
`LawfulRoundingTensorRingOps.tensorDot_error_le`. -/
theorem dotByChunksDense_error_le (h0 : AddZeroExact R) {q : Rank} {shape : Shape q} {n m : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) (ys : R^[m]) (ymap : Layout shape h(m)) :
    let N := shape.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let s := (dotByChunksDense xs xmap ys ymap)[(0 : Fin 1)]
    let p := fun j : FinHTuple shape => toReal (xs.atLayout xmap j) * toReal (ys.atLayout ymap j)
    ROps.IsFinite s → Rounding.GammaValid u N →
    |toReal s - ∑ j : FinHTuple shape, p j| ≤
      γ N * ∑ j : FinHTuple shape, |p j| + Rounding.loopUnderflow u η N := by
  unfold dotByChunksDense
  split
  · exact dotByChunksDenseMat_error_le h0 xs _ ys _
  · exact dotByChunks_error_le h0 xs _ ys _

end NumLean.KernelLang.Ops.Lemmas
