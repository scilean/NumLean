/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Algebra.BigOperators.Intervals

/-!
# Sums over the blocks of a range

* `Finset.sum_range_blocks`: the sums of the first `K` blocks of width `B` of the range `0, …, N - 1` (the block `c`
  is the `min B (N - B c)` values from `B c`) are the sum of the values below `min N (K B)`;
* `Finset.sum_range_blocks_mul`: the `K` full blocks of width `B` are the range `0, …, K B - 1`.
-/

@[expose] public section

namespace Finset

/-- **The blocks of width `B` cut the range**: the sums of the first `K` blocks of the `N` values (the last ones
shorter or empty) are the sum of the values below `min N (K B)`. -/
theorem sum_range_blocks {M : Type*} [AddCommMonoid M] (B N : Nat) (f : Nat → M) (K : Nat) :
    ∑ c ∈ Finset.range K, ∑ u ∈ Finset.range (Nat.min B (N - c * B)), f (c * B + u)
      = ∑ e ∈ Finset.range (Nat.min N (K * B)), f e := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [Finset.sum_range_succ, ih]
    have hsplit : Nat.min N ((K + 1) * B) = Nat.min N (K * B) + Nat.min B (N - K * B) := by
      rw [Nat.succ_mul]; simp only [Nat.min_def]; split <;> split <;> split <;> omega
    rw [hsplit, Finset.sum_range_add]
    congr 1
    by_cases hN : N ≤ K * B
    · have : Nat.min B (N - K * B) = 0 := by simp only [Nat.min_def]; split <;> omega
      rw [this]; simp
    · have : Nat.min N (K * B) = K * B := by simp only [Nat.min_def]; split <;> omega
      rw [this]

/-- **The `K` full blocks of width `B`** are the sum of the first `K B` values. -/
theorem sum_range_blocks_mul {M : Type*} [AddCommMonoid M] (B K : Nat) (f : Nat → M) :
    ∑ c ∈ Finset.range K, ∑ u ∈ Finset.range B, f (c * B + u) = ∑ e ∈ Finset.range (K * B), f e := by
  have h := sum_range_blocks B (K * B) f K
  rw [show Nat.min (K * B) (K * B) = K * B from Nat.min_self _] at h
  rw [← h]
  refine Finset.sum_congr rfl fun c hc => ?_
  have hc := Finset.mem_range.mp hc
  have : K * B - c * B = (K - c) * B := (Nat.sub_mul K c B).symm
  rw [this, show Nat.min B ((K - c) * B) = B from Nat.min_eq_left
    (Nat.le_mul_of_pos_left B (by omega))]

end Finset
