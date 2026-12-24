/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Storage.IndexArrayLemmas
public import NumLean.Tensor.Lookup
public import NumLean.Tensor.Internal.CountOffsetsSpec

/-!
# The prefix sums of counts: the formula, the kernel and their laws

* `prefixTable counts`, the formula: one pass over the counts that pushes the running total before adding each
  count, then the total (`prefixArray`): the `n + 1` exclusive prefix sums `0, c₀, c₀ + c₁, …, Σ c`, copied into an
  `IndexArray`. Its entries (`getElem_prefixTable`), from the invariant of the loop (`prefixStep_foldl`);
* `prefixTableK counts`, what `Offsets.ofCounts` (`Tensor/Counts.lean`) runs: the total by one pass chooses the entry
  type of the table, then the unboxed prefix loop of `Tensor.countOffsets` (`prefixLoop`) on the store of the
  counts, one `withStorage`; it is the formula (`prefixTableK_eq`, from `toList_prefixLoop_of_le`).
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

/-! ### The kernel of the table

The table of `Offsets.ofCounts` is built by the prefix loop of `Tensor.countOffsets` (`prefixLoop`,
`Tensor/Internal/CountOffsets.lean`), reading the counts unboxed from their store: one `withStorage` on the counts,
the output entry type chosen from the total (`total`, one pass), and `prefixTable` the cold formula where a size
does not fit a `USize`. -/

open IndexInteger IndexArray.Internal Tensor.Internal

/-- The exclusive prefix sums of the counts in the store `sc` into a store of entry type `μ`: `prefixLoop` from the
total `0` into an empty store of capacity `n + 1` that starts with `0`; `none` if the output does not have `n + 1`
entries. -/
@[specialize] def prefixKernel (μ : Type) [IndexInteger μ] {κ : Type} [IndexInteger κ] {n : Nat} (sc : Store κ)
    (hc : size sc = n) (hn : n < USize.size) : Option (IndexArray.Storage (n + 1)) :=
  have hm : n.toUSize.toNat ≤ size sc := by rw [USize.toNat_toUSize_of_lt _ hn, hc]
  let out := prefixLoop sc n.toUSize hm 0 0 (push (emptyWithCapacity (ι := μ) (n + 1)) (ofNatUSize 0 0))
    (by rw [size_push, size_emptyWithCapacity]; rfl)
  if h : size out = n + 1 then some (wrap out h) else none

/-- The prefix kernel at the output type `μ` on the store `sc` of the counts, as an array; the formula
`prefixTable` where it gives `none`. -/
@[specialize] def prefixTableArray (μ : Type) [IndexInteger μ] {κ : Type} [IndexInteger κ] {n : Nat}
    (counts : IndexArray n) (sc : Store κ) (hc : size sc = n) (hn : n < USize.size) : IndexArray (n + 1) :=
  match prefixKernel μ sc hc hn with
  | some r => Quot.mk _ r
  | none => prefixTable counts

/-- The sums of the counts below `t ≤ n`, as a sum over a range. -/
theorem pre_eq_sum_range {n : Nat} (c : Fin n → Nat) (t : Nat) (ht : t ≤ n) :
    pre c t = ∑ i ∈ Finset.range t, if h : i < n then c ⟨i, h⟩ else 0 := by
  induction t with
  | zero => rw [pre_zero, Finset.sum_range_zero]
  | succ t ih =>
    rw [pre_succ c t (by omega), ih (by omega), Finset.sum_range_succ]
    simp only [show t < n by omega, ↓reduceDIte]

/-- On the store `sc` of the counts (linked by `hlk`), a result of `prefixKernel` is the table of the prefix sums,
if `μ` holds the values up to the total (`hμ`) and the total is below `USize.size` (`hT`). -/
theorem prefixKernel_eq (μ : Type) [IndexInteger μ] {κ : Type} [IndexInteger κ] {n : Nat} (counts : IndexArray n)
    (sc : Store κ) (hc : size sc = n) (hn : n < USize.size) (hlk : Quot.mk _ (wrap sc hc) = counts)
    (hT : total counts < USize.size)
    (hμ : ∀ v, v < total counts + 1 → toNat (ofNatUSize v v.toUSize : μ) = v)
    {r : IndexArray.Storage (n + 1)} (hr : prefixKernel μ sc hc hn = some r) :
    (Quot.mk _ r : IndexArray (n + 1)) = prefixTable counts := by
  unfold prefixKernel at hr
  dsimp only at hr
  split at hr
  · rename_i hsize
    obtain rfl := Option.some.inj hr
    have hnu : n.toUSize.toNat = n := USize.toNat_toUSize_of_lt _ hn
    let C : Nat → Nat := fun i => if h : i < n then counts[(⟨i, h⟩ : Fin n)] else 0
    have hC : ∀ i, i < n.toUSize.toNat → (toList sc).getD i 0 = C i := by
      intro i hi
      rw [hnu] at hi
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [length_toList, hc]; exact hi),
        Option.getD_some]
      simp only [C, hi, ↓reduceDIte]
      rw [← get_wrap_eq_getElem_toList sc hc ⟨i, hi⟩, get_wrap_eq_entry hlk]
      rfl
    have htot : ∑ i ∈ Finset.range n.toUSize.toNat, C i ≤ total counts := by
      rw [hnu, total_eq, pre_eq_sum_range _ n le_rfl]
    have h0 : toNat (ofNatUSize 0 0 : μ) = 0 := hμ 0 (Nat.succ_pos _)
    have hl := toList_prefixLoop_of_le sc n.toUSize (by rw [hnu, hc]) C hC (total counts) hT hμ htot
      (push (emptyWithCapacity (ι := μ) (n + 1)) (ofNatUSize 0 0))
      (by rw [size_push, size_emptyWithCapacity]; rfl)
      (by rw [toList_push, toList_emptyWithCapacity, h0, List.nil_append])
    refine IndexArray.Lemmas.ext fun i => ?_
    rw [getElem_prefixTable, pre_eq_sum_range _ _ (by omega)]
    show (wrap _ hsize).get i = _
    rw [get_wrap_eq_getElem_toList, List.getElem_of_eq hl, List.getElem_map, List.getElem_range]
  · exact absurd hr (by simp)

/-- On the store of the counts, `prefixTableArray` is the formula `prefixTable`, under the hypotheses of
`prefixKernel_eq`. -/
theorem prefixTableArray_eq (μ : Type) [IndexInteger μ] {κ : Type} [IndexInteger κ] {n : Nat}
    (counts : IndexArray n) (sc : Store κ) (hc : size sc = n) (hn : n < USize.size)
    (hlk : Quot.mk _ (wrap sc hc) = counts) (hT : total counts < USize.size)
    (hμ : ∀ v, v < total counts + 1 → toNat (ofNatUSize v v.toUSize : μ) = v) :
    prefixTableArray μ counts sc hc hn = prefixTable counts := by
  unfold prefixTableArray
  split
  · rename_i r hr
    exact prefixKernel_eq μ counts sc hc hn hlk hT hμ hr
  · rfl

/-- **The table of the offsets of the counts, by the kernel**: the total by one pass, then the output entry type
chosen from it (`UInt32` if `total + 1 ≤ 2 ^ 31`, `UInt64` if the total is below `USize.size`, else the formula),
and one `withStorage` on the counts whose branch runs `prefixTableArray`. It is `prefixTable`
(`prefixTableK_eq`). -/
@[inline] def prefixTableK {n : Nat} (counts : IndexArray n) : IndexArray (n + 1) :=
  let T := total counts
  if h1 : T + 1 ≤ 2 ^ 31 then
    withStorage counts (fun _ => prefixTable counts)
      (fun sc hc hn _ => prefixTableArray UInt32 counts sc hc hn)
      (fun sc hc hn hlk => prefixTableArray_eq UInt32 counts sc hc hn hlk
        (by have := USize.le_size; omega) (toNat_ofNatUSize_uint32 h1))
  else if h2 : T < USize.size then
    withStorage counts (fun _ => prefixTable counts)
      (fun sc hc hn _ => prefixTableArray UInt64 counts sc hc hn)
      (fun sc hc hn hlk => prefixTableArray_eq UInt64 counts sc hc hn hlk h2
        (toNat_ofNatUSize_uint64_of_le (Nat.succ_le_of_lt h2)))
  else
    prefixTable counts

theorem prefixTableK_eq {n : Nat} (counts : IndexArray n) : prefixTableK counts = prefixTable counts := by
  unfold prefixTableK
  dsimp only
  split_ifs with h1 h2
  · exact withStorage_eq _ _ _ fun sc hc hn hlk => prefixTableArray_eq UInt32 counts sc hc hn hlk
      (by have := USize.le_size; omega) (toNat_ofNatUSize_uint32 h1)
  · exact withStorage_eq _ _ _ fun sc hc hn hlk => prefixTableArray_eq UInt64 counts sc hc hn hlk h2
      (toNat_ofNatUSize_uint64_of_le (Nat.succ_le_of_lt h2))
  · rfl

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
