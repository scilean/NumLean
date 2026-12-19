/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Algebra.BigOperators.Intervals
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Order.Interval.Finset.Fin
public import NumLean.Storage.IndexArrayLemmas
public import NumLean.Tensor.Internal.CountOffsets
public import NumLean.Storage.Internal.IndexArray.WithStorage
public import NumLean.Storage.IndexIntegerLemmas

/-!
# What the counting loop of `Tensor.countOffsets` computes

`countLoop` of `CountOffsets.lean` adds one to the counter of each key `sk[k]`,
`k ≤ k' < n`, in place in a buffer of `m` counters, and `prefixLoop` pushes the running totals of the
counters. The statements are on the store of the keys and its `USize` positions, with `Nat` counts, and on
the list of the values of the output store (`IndexInteger.toList`):

* `toNat_get_countLoop`: starting from `Buffer.replicate m 0` at `k = 0`, counter `s < m` is the number of
  positions `j < n` whose key is `s`. The loop is the fold of its steps (`rangeLoop_eq_foldl`), the step at
  `j` changes the counter of the key of `j` only (`Fin.obs_foldl_eq_foldl`), and the counter stays a `UInt64`
  whose additions do not wrap, there being fewer than `USize.size ≤ 2 ^ 64` keys
  (`UInt64.toNat_foldl_ite_add_one`);
* `toList_prefixLoop`: the prefix loop from `0` appends one entry per counter `t < m`, the running total of
  the counters `i ≤ t` as the `USize` sum computes it. The loop carries the size of its output, tied to the
  counter, so it is a fold by `rangeLoop_eq_foldl_dep`, and the totals follow by `Fin.foldl_induction`;
* `toList_prefixLoop_of_le`: from the total `0` and the entry `0`, where the totals stay below `USize.size` and
  the output entry type holds them, the output is the running totals of the counters;
* `sum_card_filter_eq_card_filter_lt`: the numbers of keys `i`, `i < t`, add up to the number of keys below
  `t`;
* `toList_countOffsetsStore`: on the store of the keys of `keys`, all below `nBuckets`, the store that
  `countOffsetsStore` builds holds the count of the keys below each segment;
* `countOffsetsKernel_eq`: on the store of the keys of `keys`, all below `nBuckets`, a result of
  `countOffsetsKernel` is the count of the keys below each segment, the body of `countOffsetsFormula`.
-/

@[expose] public section

namespace NumLean

namespace Tensor.Internal



open IndexInteger IndexArray.Internal

variable {ι : Type} [IndexInteger ι]

/-- **The counters of `countLoop`.** From `Buffer.replicate m 0`, counter `s < m` of the result is the number
of positions `j < n` whose key `sk[j]` is `s`, if every key is below `m`. The loop is the fold of its steps
(`rangeLoop_eq_foldl`), the step at `j` changes the slot of the key `sk[j]` only (`Fin.obs_foldl_eq_foldl`),
and the counter, a `UInt64`, counts the positions of the key `s` (`UInt64.toNat_foldl_ite_add_one`: there are
`n < USize.size ≤ 2 ^ 64` of them, so the additions do not wrap). -/
theorem toNat_get_countLoop (sk : Store ι) (n : USize) (hn : n.toNat ≤ size sk) (m : Nat) (mu : USize)
    (hmu : mu.toNat = m)
    (hkeys : ∀ (j : USize) (hj : j.toNat < size sk), j.toNat < n.toNat → toNat (uget sk j hj) < m)
    (s : Nat) (hs : s < m) :
    ((countLoop sk n hn m mu hmu (Buffer.replicate m 0) (Buffer.Lemmas.size_replicate _ _) 0).1.get s
        (by rw [(countLoop sk n hn m mu hmu (Buffer.replicate m 0) (Buffer.Lemmas.size_replicate _ _) 0).2];
            exact hs)).toNat =
      (Finset.univ.filter fun j : Fin n.toNat =>
        toNat (uget sk j.1.toUSize (toNat_toUSize_lt_size_of_lt hn j.2)) = s).card := by
  -- the step of the loop at the position `k`, on the counters with their size
  let step : (k : USize) → k < n → { c : Buffer UInt64 // c.size = m } → { c : Buffer UInt64 // c.size = m } :=
    fun k hk c =>
      have hk' : k.toNat < size sk := Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp hk) hn
      if hx : toUSize (uget sk k hk') < mu then
        have hu : (toUSize (uget sk k hk')).toNat < c.1.size := by
          rw [c.2, ← hmu]; exact USize.lt_iff_toNat_lt.mp hx
        ⟨c.1.uset _ (c.1.uget _ hu + 1) hu, by rw [Buffer.Lemmas.size_uset]; exact c.2⟩
      else c
  have hloop := rangeLoop_eq_foldl n (fun k c => countLoop sk n hn m mu hmu c.1 c.2 k) step
    (fun k c => by
      rw [countLoop]
      by_cases hk : k < n
      · simp only [hk, ↓reduceDIte, step]
        split <;> rfl
      · simp only [hk, ↓reduceDIte])
    0 (n := n.toNat) (by rw [USize.toNat_zero, Nat.sub_zero]) ⟨Buffer.replicate m 0, Buffer.Lemmas.size_replicate _ _⟩
  -- the key at the step `t`
  let key : Fin n.toNat → Nat := fun j => toNat (uget sk j.1.toUSize (toNat_toUSize_lt_size_of_lt hn j.2))
  have hpos : ∀ t : Fin n.toNat, ((0 : USize).toNat + t.1).toUSize = t.1.toUSize := fun t => by
    rw [USize.toNat_zero, Nat.zero_add]
  have hsc : ∀ c : { c : Buffer UInt64 // c.size = m }, s < c.1.size := fun c => by rw [c.2]; exact hs
  have hstep : ∀ (t : Fin n.toNat) (c : { c : Buffer UInt64 // c.size = m }),
      (step ((0 : USize).toNat + t.1).toUSize (toUSize_add_lt 0 n (by rw [USize.toNat_zero, Nat.sub_zero]) t.2)
          c).1.get s (hsc _) =
        if key t = s then c.1.get s (hsc c) + 1 else c.1.get s (hsc c) := by
    intro t c
    have hkt : key t < m := hkeys _ _ (by rw [USize.toNat_toUSize_of_lt _ (Nat.lt_trans t.2 n.toNat_lt_size)]; exact t.2)
    have hu : (toUSize (uget sk t.1.toUSize (toNat_toUSize_lt_size_of_lt hn t.2))).toNat = key t :=
      toNat_toUSize _ (by have := mu.toNat_lt_size; show key t < _; omega)
    have hx : toUSize (uget sk t.1.toUSize (toNat_toUSize_lt_size_of_lt hn t.2)) < mu :=
      USize.lt_iff_toNat_lt.mpr (by rw [hu]; omega)
    simp only [step, hpos t, hx, ↓reduceDIte]
    rw [Buffer.Lemmas.get_uset_eq_ite]
    by_cases e : key t = s
    · have e' : (toUSize (uget sk t.1.toUSize (toNat_toUSize_lt_size_of_lt hn t.2))).toNat = s := hu.trans e
      simp only [e', e, ↓reduceIte, Buffer.Lemmas.uget_eq_get]
    · have e' : ¬ (toUSize (uget sk t.1.toUSize (toNat_toUSize_lt_size_of_lt hn t.2))).toNat = s := by
        rw [hu]; exact e
      simp only [e', e, ↓reduceIte]
  have e := congrArg (fun c : { c : Buffer UInt64 // c.size = m } => c.1.get s (hsc c)) hloop
  simp only at e
  rw [e, Fin.obs_foldl_eq_foldl (fun t c => step _ (toUSize_add_lt 0 n (by rw [USize.toNat_zero, Nat.sub_zero]) t.2) c)
    (fun c => c.1.get s (hsc c)) key (fun _ x => x + 1) s hstep,
    UInt64.toNat_foldl_ite_add_one (fun t => key t = s) _ (by
      have := n.toNat_lt_size
      rcases USize.size_eq with h | h <;> simp <;> omega)]
  simp [key]

/-! ### The prefix loop -/

section Prefix

variable {μ κ : Type} [IndexInteger μ] [IndexInteger κ] (counts : Store κ) (m : USize) (hm : m.toNat ≤ size counts)

/-- **The output of `prefixLoop`.** From the total `total` and a store `out` of one entry, `prefixLoop` appends
one entry per counter `t < m`: the running total `T` of `total` and the counters `i ≤ t`, as the `USize` sum
computes it (modulo `USize.size`), written as an entry of `μ`. The loop is the fold of its steps on the total
and the store (`rangeLoop_eq_foldl_dep`: the size proof of the store follows the counter). -/
theorem toList_prefixLoop (total : USize) (out : Store μ) (hout : size out = (0 : USize).toNat + 1) :
    toList (prefixLoop counts m hm total 0 out hout) =
      toList out ++ (List.range m.toNat).map fun t =>
        let T := (total.toNat + ∑ i ∈ Finset.range (t + 1), (toList counts).getD i 0) % USize.size
        toNat (ofNatUSize T T.toUSize : μ) := by
  -- the step at the counter `k`, on the total and the store
  let step : (k : USize) → k < m → USize × Store μ → USize × Store μ := fun k hk st =>
    let total := st.1 + toUSize (uget counts k (Nat.lt_of_lt_of_le (USize.lt_iff_toNat_lt.mp hk) hm))
    (total, push st.2 (ofNatUSize total.toNat total))
  have hloop := rangeLoop_eq_foldl_dep m (fun k st => size st.2 = k.toNat + 1) Prod.snd
    (fun k st h => prefixLoop counts m hm st.1 k st.2 h) step
    (fun k hk st h => by simp only [step, size_push, h, USize.toNat_add_one_of_lt hk])
    (fun k st h => by
      rw [prefixLoop]
      by_cases hk : k < m
      · simp only [hk, ↓reduceDIte, pushAt_eq, step]
      · simp only [hk, ↓reduceDIte])
    0 (n := m.toNat) (by rw [USize.toNat_zero, Nat.sub_zero]) (total, out) hout
  rw [hloop]
  -- the running total after `j` counters
  let R : Nat → Nat := fun j => (total.toNat + ∑ i ∈ Finset.range j, (toList counts).getD i 0) % USize.size
  refine (Fin.foldl_induction (fun j (st : USize × Store μ) => st.1.toNat = R j ∧
      toList st.2 = toList out ++ (List.range j).map fun t => toNat (ofNatUSize (R (t + 1)) (R (t + 1)).toUSize : μ))
    _ (total, out) ?_ ?_).2
  · exact ⟨(Nat.mod_eq_of_lt (by simpa using total.toNat_lt_size)).symm, by simp⟩
  · rintro t st ⟨h1, h2⟩
    have ht : t.1 < size counts := Nat.lt_of_lt_of_le t.2 hm
    have hpos : ((0 : USize).toNat + t.1).toUSize.toNat = t.1 := by
      rw [USize.toNat_zero, Nat.zero_add]
      exact USize.toNat_toUSize_of_lt _ (Nat.lt_trans t.2 m.toNat_lt_size)
    have hc : ∀ h, toUSize (uget counts ((0 : USize).toNat + t.1).toUSize h) = ((toList counts).getD t.1 0).toUSize := by
      intro h
      have e := getElem_toList counts _ h
      simp only [hpos] at e
      rw [toUSize_eq, ← e, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by simpa using ht), Option.getD_some]
    have htot : (st.1 + ((toList counts).getD t.1 0).toUSize).toNat = R (t.1 + 1) := by
      rw [USize.toNat_add, USize.toNat_ofNat', h1]
      simp only [R, Finset.sum_range_succ, ← Nat.add_assoc]
      exact (Nat.add_mod_mod _ _ _).trans (Nat.mod_add_mod _ _ _)
    refine ⟨?_, ?_⟩
    · simp only [step, hc]
      exact htot
    · simp only [step, hc]
      have e : st.1 + ((toList counts).getD t.1 0).toUSize = (R (t.1 + 1)).toUSize := by
        rw [← htot]; generalize st.1 + _ = a; rw [Nat.toUSize_eq, USize.ofNat_toNat]
      have hR : (R (t.1 + 1)).toUSize.toNat = R (t.1 + 1) :=
        USize.toNat_toUSize_of_lt _ (Nat.mod_lt _ (by have := USize.le_size; omega))
      rw [toList_push, h2, e, hR, List.range_succ, List.map_append, List.append_assoc]
      rfl

/-- Entry `i` of the values of a `Buffer UInt64`, as a store of the counters, is the value of its entry `i`. -/
theorem getD_toList_uint64 (b : Buffer UInt64) (i : Nat) (hi : i < b.size) (hs : i < USize.size) :
    (toList (ι := UInt64) b).getD i 0 = (b.get i hi).toNat := by
  have hsu : i.toUSize.toNat = i := USize.toNat_toUSize_of_lt _ hs
  have e := getElem_toList (ι := UInt64) b i.toUSize (by rw [hsu]; exact hi)
  simp only [hsu] at e
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [length_toList]; exact hi), Option.getD_some, e]
  show (b.uget _ _).toNat = _
  rw [Buffer.Lemmas.uget_eq_get]
  simp only [hsu]

/-- **The running totals.** Where the totals do not wrap and `μ` holds them, `prefixLoop` from the total `0` and
the store `out` of the entry `0` gives the running totals of the counters: entry `t ≤ m` is the sum of the
counters `i < t`, whose values are `C i` (`hC`), all of them at most `B < USize.size` (`htot`, `hB`, `hμ`). -/
theorem toList_prefixLoop_of_le (C : Nat → Nat)
    (hC : ∀ (i : Nat), i < m.toNat → (toList counts).getD i 0 = C i) (B : Nat)
    (hB : B < USize.size) (hμ : ∀ v, v < B + 1 → toNat (ofNatUSize v v.toUSize : μ) = v)
    (htot : ∑ i ∈ Finset.range m.toNat, C i ≤ B) (out : Store μ) (hout : size out = (0 : USize).toNat + 1)
    (h0 : toList out = [0]) :
    toList (prefixLoop counts m hm 0 0 out hout) =
      (List.range (m.toNat + 1)).map fun t => ∑ i ∈ Finset.range t, C i := by
  rw [toList_prefixLoop, h0, List.range_succ_eq_map, List.map_cons, List.map_map, Finset.sum_range_zero,
    List.singleton_append]
  congr 1
  refine List.map_congr_left fun t ht => ?_
  rw [List.mem_range] at ht
  have hsum : ∑ i ∈ Finset.range (t + 1), (toList counts).getD i 0 = ∑ i ∈ Finset.range (t + 1), C i :=
    Finset.sum_congr rfl fun i hi => by
      rw [Finset.mem_range] at hi
      rw [hC i (by omega)]
  have hle : ∑ i ∈ Finset.range (t + 1), C i ≤ B :=
    le_trans (Finset.sum_le_sum_of_subset (Finset.range_subset_range.mpr (by omega))) htot
  dsimp only [Function.comp_apply]
  rw [USize.toNat_zero, Nat.zero_add, hsum, Nat.mod_eq_of_lt (by omega), hμ _ (by omega)]

end Prefix

/-! ### The kernel -/

/-- The numbers of positions with the key `i`, `i < t`, add up to the number of positions with a key
below `t`. -/
theorem sum_card_filter_eq_card_filter_lt {n : Nat} (f : Fin n → Nat) (t : Nat) :
    ∑ i ∈ Finset.range t, (Finset.univ.filter fun k => f k = i).card =
      (Finset.univ.filter fun k => f k < t).card := by
  rw [Finset.card_eq_sum_card_fiberwise (f := f) (t := Finset.range t)
    (fun k hk => by simpa using hk)]
  refine Finset.sum_congr rfl fun i hi => ?_
  congr 1
  ext k
  simp only [Finset.mem_range] at hi
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · intro e; exact ⟨by omega, e⟩
  · exact fun h => h.2

/-- **The offsets in a store.** On the store `sk` of the keys `keys` (linked by `hlk`), all below `nBuckets`,
`countOffsetsStore` holds the count of the keys below each segment: entry `t ≤ nBuckets` is the number of
positions `k` with `keys[k] < t`. `μ` holds the values up to `n` (`hμ`). -/
theorem toList_countOffsetsStore (μ : Type) [IndexInteger μ] {n : Nat} (keys : IndexArray n)
    (sk : Store ι) (hk : size sk = n) (hlk : Quot.mk _ (wrap sk hk) = keys) (nBuckets : Nat)
    (h : keys.Bounded nBuckets) (hμ : ∀ v, v < n + 1 → toNat (ofNatUSize v v.toUSize : μ) = v)
    (hfit : CountFit nBuckets n) :
    toList (countOffsetsStore μ sk hk nBuckets hfit) =
      (List.range (nBuckets + 1)).map fun t => (Finset.univ.filter fun k : Fin n => keys[k] < t).card := by
  unfold countOffsetsStore
  have hn := hfit.2
  have hnu : n.toUSize.toNat = n := USize.toNat_toUSize_of_lt _ hn
  have hsu : nBuckets.toUSize.toNat = nBuckets := USize.toNat_toUSize_of_lt _ hfit.1
  have hn' : n.toUSize.toNat ≤ size sk := by rw [hnu, hk]
  set cl := countLoop sk n.toUSize hn' nBuckets nBuckets.toUSize hsu (Buffer.replicate nBuckets 0)
    (Buffer.Lemmas.size_replicate _ _) 0 with hcl
  have hm' : nBuckets.toUSize.toNat ≤ size (ι := UInt64) cl.1 := by rw [hsu]; exact cl.2.symm.le
  -- the keys of the store are those of `keys`
  have hkey : ∀ (j : Nat) (hj : j < n) (hj' : j.toUSize.toNat < size sk),
      toNat (uget sk j.toUSize hj') = keys[(⟨j, hj⟩ : Fin n)] := by
    intro j hj hj'
    rw [toNat_uget_eq_entry hlk j.toUSize hj']
    congr 1
    exact Fin.ext (USize.toNat_toUSize_of_lt _ (Nat.lt_trans hj hn))
  have hkeys : ∀ (j : USize) (hj : j.toNat < size sk), j.toNat < n.toUSize.toNat →
      toNat (uget sk j hj) < nBuckets := by
    intro j hj _
    rw [toNat_uget_eq_entry hlk j hj]
    exact h _
  -- the counter `s` is the number of keys `s`
  let C : Nat → Nat := fun s => (Finset.univ.filter fun k : Fin n => keys[k] = s).card
  have hC : ∀ (s : Nat), s < nBuckets.toUSize.toNat → (toList (ι := UInt64) cl.1).getD s 0 = C s := by
    intro s hs
    rw [getD_toList_uint64 cl.1 s (by rw [cl.2]; omega) (by have := hfit.1; omega)]
    rw [hcl, toNat_get_countLoop sk n.toUSize hn' nBuckets nBuckets.toUSize hsu hkeys s (by omega)]
    refine Finset.card_bij (fun j _ => ⟨j.1, by omega⟩) ?_ ?_ ?_
    · intro j hj
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
      rw [← hkey j.1 (by omega)]
      exact hj
    · intro j _ j' _ e
      exact Fin.ext (by simpa using congrArg Fin.val e)
    · intro j hj
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
      refine ⟨⟨j.1, by omega⟩, ?_, rfl⟩
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rw [hkey j.1 j.2]
      exact hj
  have hsum : ∀ t, ∑ i ∈ Finset.Ico 0 t, C i = (Finset.univ.filter fun k : Fin n => keys[k] < t).card :=
    fun t => by rw [← Finset.range_eq_Ico]; exact sum_card_filter_eq_card_filter_lt _ t
  have htot : ∑ i ∈ Finset.range nBuckets.toUSize.toNat, C i ≤ n := by
    rw [hsu, Finset.range_eq_Ico, hsum]
    exact (Finset.card_le_univ _).trans_eq (Fintype.card_fin n)
  have h0 : toNat (ofNatUSize 0 0 : μ) = 0 := hμ 0 (Nat.succ_pos _)
  -- the output is the running totals of the counters
  rw [toList_prefixLoop_of_le (κ := UInt64) cl.1 nBuckets.toUSize hm' C hC n hn hμ htot
    (push (emptyWithCapacity (ι := μ) (nBuckets + 1)) (ofNatUSize 0 0))
    (by rw [size_push, size_emptyWithCapacity]; rfl)
    (by rw [toList_push, toList_emptyWithCapacity, h0, List.nil_append]), hsu]
  refine List.map_congr_left fun t _ => ?_
  rw [Finset.range_eq_Ico, hsum]

/-- On the store of the keys `keys`, all below `nBuckets`, a result of `countOffsetsKernel` is the count of
the keys below each segment: entry `s` is the number of positions `k` with `keys[k] < s`, the body of
`countOffsetsFormula`. `μ` holds the values up to `n` (`hμ`: `toNat_ofNatUSize_uint32` for
`n + 1 ≤ 2 ^ 31`, `toNat_ofNatUSize_uint64_of_le` for `n + 1 ≤ USize.size`, and
`fun v _ => toNat_ofNatUSize_nat v _` at `Nat`, in `Storage/IndexInteger.lean`). -/
theorem countOffsetsKernel_eq (μ : Type) [IndexInteger μ] {n : Nat} (keys : IndexArray n)
    (sk : Store ι) (hk : size sk = n) (hlk : Quot.mk _ (wrap sk hk) = keys) (nBuckets : Nat)
    (h : keys.Bounded nBuckets) (hμ : ∀ v, v < n + 1 → toNat (ofNatUSize v v.toUSize : μ) = v)
    {r : IndexArray.Storage (nBuckets + 1)} (hr : countOffsetsKernel μ sk hk nBuckets = some r) :
    (Quot.mk _ r : IndexArray (nBuckets + 1)) =
      IndexArray.ofFn (n + 1) (fun s => (Finset.univ.filter fun k : Fin n => keys[k] < s.1).card)
        (fun _ => Nat.lt_succ_of_le ((Finset.card_le_univ _).trans_eq (Fintype.card_fin n))) := by
  unfold countOffsetsKernel at hr
  split at hr
  · rename_i hfit
    dsimp only at hr
    split at hr
    · rename_i hsize
      obtain rfl := Option.some.inj hr
      refine Quot.sound fun i => ?_
      rw [IndexArray.Storage.get_ofFn,
        get_wrap_eq_toNat_uget_of_lt _ hsize i (by have := i.2; have := hfit.1; omega)]
      have hiu : i.1.toUSize.toNat = i.1 :=
        USize.toNat_toUSize_of_lt _ (by have := i.2; have := hfit.1; omega)
      rw [← getElem_toList, List.getElem_of_eq (toList_countOffsetsStore μ keys sk hk hlk nBuckets h hμ hfit),
        List.getElem_map, List.getElem_range, hiu]
    · exact absurd hr (by simp)
  · exact absurd hr (by simp)

end Tensor.Internal

end NumLean
