/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Storage.IndexArrayLemmas
public import NumLean.Tensor.Lookup

/-!
# The prefix sums of counts: the loop and its invariant

`prefixArray counts`: one pass over the counts that pushes the running total before adding each count, then the
total: the `n + 1` exclusive prefix sums `0, c₀, c₀ + c₁, …, Σ c`. Its entries (`getElem_prefixArray`) and its size
(`size_prefixArray`), from the invariant of the loop (`prefixStep_foldl`). `Tensor/Counts.lean` builds the offsets
on it.
-/

@[expose] public section

namespace NumLean.Tensor.Counts.Internal

/-- The sum of the first `i` counts. -/
def pre {n : Nat} (c : Fin n → Nat) (i : Nat) : Nat := ∑ j : Fin n with j.val < i, c j

/-- One more count. -/
theorem pre_succ {n : Nat} (c : Fin n → Nat) (k : Nat) (hk : k < n) : pre c (k + 1) = pre c k + c ⟨k, hk⟩ := by
  simp only [pre, Finset.sum_filter]
  have e : ∑ j : Fin n, (if (⟨k, hk⟩ : Fin n) = j then c j else 0) = c ⟨k, hk⟩ := by simp
  rw [← e, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases h : j.val < k
  · have : (⟨k, hk⟩ : Fin n) ≠ j := fun e => by rw [← e] at h; exact Nat.lt_irrefl _ h
    simp [h, Nat.lt_succ_of_lt h, this]
  · by_cases h' : j.val = k
    · have : j = ⟨k, hk⟩ := Fin.ext h'
      subst this; simp
    · have : (⟨k, hk⟩ : Fin n) ≠ j := fun e => h' (by rw [← e])
      simp [h, this, show ¬ j.val < k + 1 by omega]

/-- The sum of no counts, and of all of them. -/
theorem pre_zero {n : Nat} (c : Fin n → Nat) : pre c 0 = 0 := by simp [pre]

theorem pre_le {n : Nat} (c : Fin n → Nat) (i k : Nat) (h : i ≤ k) : pre c i ≤ pre c k := by
  simp only [pre]
  exact Finset.sum_le_sum_of_subset (fun j hj => by simp at hj ⊢; omega)

/-- One step of the loop: push the running total, then add the count. -/
def prefixStep (acc : Array Nat × Nat) (c : Nat) : Array Nat × Nat := (acc.1.push acc.2, acc.2 + c)

/-- **The invariant of the loop**: after the first `k` counts, the pushed totals are the `k` prefix sums before them
and the running total is the sum of the first `k`. -/
theorem prefixStep_foldl {n : Nat} (c : Fin n → Nat) (k : Nat) (hk : k ≤ n) :
    Fin.foldl k (fun acc (i : Fin k) => prefixStep acc (c ⟨i.val, by omega⟩)) (#[], 0)
      = (Array.ofFn fun i : Fin k => pre c i.val, pre c k) := by
  induction k with
  | zero => simp [pre]
  | succ k ih =>
    rw [Fin.foldl_succ_last]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih (by omega)]
    simp only [prefixStep]
    congr 1
    · ext i hi₁ hi₂
      · simp
      · simp only [Array.getElem_push, Array.size_ofFn, Array.getElem_ofFn]
        split
        · rfl
        · congr; simp at hi₁; omega
    · exact (pre_succ c k (by omega)).symm

/-- **The exclusive prefix sums of the counts**: one pass that pushes the running total before each count, then the
total; `n + 1` entries. -/
def prefixArray {n : Nat} (counts : IndexArray n) : Array Nat :=
  let r := counts.foldl prefixStep (#[], 0)
  r.1.push r.2

/-- The total of the counts, by one pass. -/
def total {n : Nat} (counts : IndexArray n) : Nat := counts.foldl (· + ·) 0

theorem prefixArray_eq {n : Nat} (counts : IndexArray n) :
    prefixArray counts = Array.ofFn fun i : Fin (n + 1) => pre (fun j : Fin n => counts[j]) i.val := by
  unfold prefixArray
  rw [IndexArray.Lemmas.foldl_eq_finFoldl]
  have := prefixStep_foldl (fun j : Fin n => counts[j]) n le_rfl
  simp only at this ⊢
  rw [this]
  ext i hi₁ hi₂
  · simp
  · simp only [Array.getElem_push, Array.size_ofFn, Array.getElem_ofFn]
    split
    · rfl
    · congr; simp at hi₁; omega

theorem size_prefixArray {n : Nat} (counts : IndexArray n) : (prefixArray counts).size = n + 1 := by
  rw [prefixArray_eq, Array.size_ofFn]

theorem getElem_prefixArray {n : Nat} (counts : IndexArray n) (i : Nat) (h : i < (prefixArray counts).size) :
    (prefixArray counts)[i] = pre (fun j : Fin n => counts[j]) i := by
  simp only [prefixArray_eq, Array.getElem_ofFn]

theorem total_eq {n : Nat} (counts : IndexArray n) : total counts = pre (fun j : Fin n => counts[j]) n := by
  unfold total
  rw [IndexArray.Lemmas.foldl_eq_finFoldl]
  suffices ∀ k (hk : k ≤ n), Fin.foldl k (fun acc (i : Fin k) => acc + counts[(⟨i.val, by omega⟩ : Fin n)]) 0
      = pre (fun j : Fin n => counts[j]) k from this n le_rfl
  intro k hk
  induction k with
  | zero => simp [pre]
  | succ k ih =>
    rw [Fin.foldl_succ_last]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih (by omega), pre_succ _ k (by omega)]

/-- The prefix sums are at most the total. -/
theorem getElem_prefixArray_le {n : Nat} (counts : IndexArray n) (i : Nat) (h : i < (prefixArray counts).size) :
    (prefixArray counts)[i] ≤ total counts := by
  rw [getElem_prefixArray, total_eq]
  exact pre_le _ _ _ (by rw [size_prefixArray] at h; omega)

/-- The prefix sums are at most the last one. -/
theorem getElem_prefixArray_le_last {n : Nat} (counts : IndexArray n) (i : Nat) (h : i < (prefixArray counts).size) :
    (prefixArray counts)[i] ≤ (prefixArray counts)[n]'(by rw [size_prefixArray]; omega) := by
  rw [getElem_prefixArray, getElem_prefixArray]
  exact pre_le _ _ _ (by rw [size_prefixArray] at h; omega)

/-- The table of the offsets of the counts: the prefix sums as an `IndexArray` of `n + 1` entries, at most the last
one (the total, read from the array: no second pass over the counts). -/
def prefixTable {n : Nat} (counts : IndexArray n) : IndexArray (n + 1) :=
  let a := prefixArray counts
  have ha : a.size = n + 1 := size_prefixArray counts
  IndexArray.ofFn (a[n]'(by rw [ha]; omega) + 1) (fun i : Fin (n + 1) => a[i.val]'(by rw [ha]; exact i.isLt))
    (fun i => Nat.lt_succ_of_le (getElem_prefixArray_le_last counts _ _))

theorem getElem_prefixTable {n : Nat} (counts : IndexArray n) (i : Fin (n + 1)) :
    (prefixTable counts)[i] = pre (fun j : Fin n => counts[j]) i.val := by
  simp only [prefixTable, IndexArray.Lemmas.getElem_ofFn, getElem_prefixArray]

theorem getElem_nat_prefixTable {n : Nat} (counts : IndexArray n) (i : Nat) (h : i < n + 1) :
    (prefixTable counts)[i] = pre (fun j : Fin n => counts[j]) i :=
  getElem_prefixTable counts ⟨i, h⟩

theorem offsetsValid_prefixTable {n : Nat} (counts : IndexArray n) :
    (prefixTable counts).OffsetsValid (total counts) where
  size_pos := Nat.succ_pos n
  getElem_zero := by rw [getElem_prefixTable, pre_zero]
  getElem_le_getElem_succ := fun i hi => by
    rw [getElem_nat_prefixTable, getElem_nat_prefixTable]
    exact pre_le _ _ _ (by omega)
  getElem_le := fun i => by
    rw [getElem_prefixTable, total_eq]
    exact pre_le _ _ _ (by omega)

theorem prefixTable_last {n : Nat} (counts : IndexArray n) : (prefixTable counts)[n] = total counts := by
  rw [getElem_nat_prefixTable, total_eq]

/-- The length of a filter is the sum of the indicator. -/
theorem length_filter_eq_sum {α : Type} (l : List α) (p : α → Bool) :
    (l.filter p).length = (l.map fun a => if p a then 1 else 0).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    by_cases h : p a
    · simp [h, ih]; omega
    · simp [h, ih]

/-- The number of positions a mask keeps, as the sum of its indicator. -/
theorem size_filter_finRange {n : Nat} (mask : Fin n → Bool) :
    ((Array.finRange n).filter (mask ·)).size = ∑ j : Fin n, if mask j then 1 else 0 := by
  have e : (Array.finRange n).toList = List.finRange n := List.ext_getElem (by simp) fun i _ _ => by simp
  rw [← Array.length_toList, Array.toList_filter, e, length_filter_eq_sum, Fin.sum_univ_def]

end NumLean.Tensor.Counts.Internal
