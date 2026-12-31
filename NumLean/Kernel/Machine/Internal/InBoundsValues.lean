/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Machine.InBounds
public import NumLean.Kernel.Machine.Internal.SPoly
public import NumLean.Kernel.Machine.Internal.BoundProg
public import NumLean.Kernel.Machine.Internal.AbsEnv
public import NumLean.Kernel.IR.IntervalLemmas

/-!
# Soundness of the conditions of a launch: values, conditions, facts, environments

The domain of the soundness proof of `Kernel.boundsWhen` (`Machine/InBounds.lean`; the theorems are in
`Machine/InBoundsLemmas.lean`), in the namespace `InBounds.Lemmas`: everything below the walk over the kernel.

* `InBounds.SV.Holds ν v x`: the integer `x` is at least every lower bound and at most every upper bound of `v`,
  and `c` is non-negative and `c x` is at most `h` for every quotient bound `(c, h)`, for the numbers `ν` of a
  launch;
* `InBounds.St.Good ν pos epos s`: every load and store so far had bounds, and every condition asked so far holds
  in the launch; `Lemmas.need_good`, `Lemmas.ask_good`: what a good state after asking says;
* `Lemmas.ibin_sound`: the bounds of a binary operation hold of its value, when the state after it is good (from
  `Lemmas.ibinCore_sound`, the operation on all the bounds, and `Lemmas.holds_trim`);
* `Lemmas.prune_sound`: the conditions that `prune` keeps imply all of them; `Lemmas.weakest_holds_iff`: one of the lists
  of conditions that `weakest` keeps holds exactly when one of all does;
* `InBounds.IKey.eval`, `InBounds.FactsOK`: the value of a key and the facts that hold in an environment
  (`Lemmas.key?_eval`, `factsOK_cmpFacts`, `holds_tighten`, `factsOK_shift`);
* `InBounds.EnvOK`: the bounds of the variables hold of the values of the environment (`AbsEnv.EnvOK` for
  `SValOK`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace InBounds

open NumLean.KernelLang.Bound (Atom Mono Poly)
open NumLean.KernelLang.Bound.Poly (evalTerms mval)

variable (ν : Atom → Nat)

/-! ### Values -/

/-- The integer `x` is described by `v` for the numbers `ν` of the launch: it is at least every lower bound, at
most every upper bound, and `c x ≤ h` for every quotient bound `(c, h)`. -/
def SV.Holds (v : SV) (x : Int) : Prop :=
  (∀ l ∈ v.lo, l.eval ν ≤ x) ∧ (∀ h ∈ v.hi, x ≤ h.eval ν) ∧
    ∀ p ∈ v.qhi, 0 ≤ p.1.eval ν ∧ p.1.eval ν * x ≤ p.2.eval ν

/-- A value without bounds describes every integer. -/
theorem Lemmas.holds_mk {lo hi : List SPoly} {x : Int} (h1 : ∀ l ∈ lo, l.eval ν ≤ x) (h2 : ∀ h ∈ hi, x ≤ h.eval ν) :
    SV.Holds ν { lo := lo, hi := hi } x :=
  ⟨h1, h2, fun _ hp => absurd hp List.not_mem_nil⟩

/-- The point of a polynomial describes its value. -/
theorem Lemmas.holds_point (p : SPoly) : (SV.point p).Holds ν (p.eval ν) := by
  refine Lemmas.holds_mk ν ?_ ?_ <;> intro q hq <;> simp only [List.mem_singleton] at hq <;> subst hq <;>
    exact Int.le_refl _

/-- The point of a polynomial describes the integer that is its value. -/
theorem Lemmas.holds_point_of_eq {p : SPoly} {x : Int} (h : p.eval ν = x) : (SV.point p).Holds ν x :=
  h ▸ Lemmas.holds_point ν p

/-- An integer between a literal and a polynomial. -/
theorem Lemmas.holds_range {l h : SPoly} {x : Int} (h1 : l.eval ν ≤ x) (h2 : x ≤ h.eval ν) :
    SV.Holds ν { lo := [l], hi := [h] } x := by
  refine Lemmas.holds_mk ν ?_ ?_ <;> intro q hq <;> simp only [List.mem_singleton] at hq <;> subst hq <;>
    assumption

/-- The bounds plus a literal describe the integer plus the literal. -/
theorem Lemmas.holds_shift {v : SV} {x : Int} (c : Int) (hx : v.Holds ν x) : (v.shift c).Holds ν (x + c) := by
  refine Lemmas.holds_mk ν ?_ ?_
  · intro l hl
    obtain ⟨l', hl', rfl⟩ := List.mem_map.mp hl
    rw [Lemmas.SPoly.eval_add, Lemmas.SPoly.eval_const]
    have := hx.1 l' hl'
    omega
  · intro h hh
    obtain ⟨h', hh', rfl⟩ := List.mem_map.mp hh
    rw [Lemmas.SPoly.eval_add, Lemmas.SPoly.eval_const]
    have := hx.2.1 h' hh'
    omega

/-- A polynomial of `uniq l` is one of `l`. -/
theorem Lemmas.mem_of_mem_uniq {l : List SPoly} {p : SPoly} (h : p ∈ uniq l) : p ∈ l := by
  have key : ∀ (l acc : List SPoly),
      ∀ q ∈ l.foldl (fun acc p => if acc.any (·.beq p) then acc else acc ++ [p]) acc, q ∈ l ∨ q ∈ acc := by
    intro l
    induction l with
    | nil => intro acc q hq; exact Or.inr hq
    | cons a l ih =>
      intro acc q hq
      simp only [List.foldl_cons] at hq
      split at hq
      · rcases ih acc q hq with h | h
        · exact Or.inl (List.mem_cons_of_mem _ h)
        · exact Or.inr h
      · rcases ih (acc ++ [a]) q hq with h | h
        · exact Or.inl (List.mem_cons_of_mem _ h)
        · rcases List.mem_append.mp h with h | h
          · exact Or.inr h
          · exact Or.inl (by simp at h; simp [h])
  rcases key l [] p h with h | h
  · exact h
  · simp at h

/-- An element of `capBy f l` is one of `l`. -/
theorem Lemmas.mem_of_mem_capBy {α : Type} {f : α → Bool} {l : List α} {x : α} (h : x ∈ capBy f l) : x ∈ l := by
  rcases List.mem_append.mp h with h | h
  · exact (List.mem_filter.mp (List.mem_of_mem_take h)).1
  · exact (List.mem_filter.mp (List.mem_of_mem_take h)).1

/-- A polynomial of `cap l` is one of `l`. -/
theorem Lemmas.mem_of_mem_cap {l : List SPoly} {p : SPoly} (h : p ∈ cap l) : p ∈ l :=
  Lemmas.mem_of_mem_uniq (Lemmas.mem_of_mem_capBy h)

/-- A polynomial of `uppersOfMin a b` is one of `a` or of `b`. -/
theorem Lemmas.mem_of_mem_uppersOfMin {a b : List SPoly} {p : SPoly} (h : p ∈ uppersOfMin a b) : p ∈ a ∨ p ∈ b := by
  have := Lemmas.mem_of_mem_cap h
  simp only [List.mem_append] at this
  rcases this with ((h | h) | h) | h
  · exact Or.inl (List.mem_of_mem_take h)
  · exact Or.inr (List.mem_filter.mp (List.mem_of_mem_take h)).1
  · exact Or.inl (List.mem_of_mem_drop h)
  · exact Or.inr h

/-- A polynomial of `maxima l` is one of `l`. -/
theorem Lemmas.mem_of_mem_maxima {l : List SPoly} {p : SPoly} (h : p ∈ maxima l) : p ∈ l := by
  have key : ∀ (l kept : List SPoly),
      ∀ q ∈ l.foldl (fun kept q => if kept.any (q.le ·) then kept else kept.filter (fun p => !p.le q) ++ [q]) kept,
        q ∈ l ∨ q ∈ kept := by
    intro l
    induction l with
    | nil => intro kept q hq; exact Or.inr hq
    | cons a l ih =>
      intro kept q hq
      simp only [List.foldl_cons] at hq
      split at hq
      · rcases ih kept q hq with h | h
        · exact Or.inl (List.mem_cons_of_mem _ h)
        · exact Or.inr h
      · rcases ih _ q hq with h | h
        · exact Or.inl (List.mem_cons_of_mem _ h)
        · rcases List.mem_append.mp h with h | h
          · exact Or.inr (List.mem_filter.mp h).1
          · exact Or.inl (by simp at h; simp [h])
  rcases key l [] p h with h | h
  · exact h
  · simp at h

/-- A polynomial of `pairs f a b` is `f x y` for some `x` of `a` and `y` of `b`. -/
theorem Lemmas.mem_pairs {f : SPoly → SPoly → SPoly} {a b : List SPoly} {p : SPoly} (h : p ∈ pairs f a b) :
    ∃ x ∈ a, ∃ y ∈ b, p = f x y := by
  have := Lemmas.mem_of_mem_cap h
  simp only [List.mem_flatMap, List.mem_map] at this
  obtain ⟨x, hx, y, hy, rfl⟩ := this
  exact ⟨x, hx, y, hy, rfl⟩

/-- A polynomial of `upperSums clamps a b` is the sum of one of `a` and one of `b`. -/
theorem Lemmas.mem_upperSums {clamps : Bool} {a b : List SPoly} {p : SPoly} (h : p ∈ upperSums clamps a b) :
    ∃ x ∈ a, ∃ y ∈ b, p = x.add y := by
  have sums {p : SPoly} (h : p ∈ a.flatMap fun x => b.map fun y => x.add y) : ∃ x ∈ a, ∃ y ∈ b, p = x.add y := by
    simp only [List.mem_flatMap, List.mem_map] at h
    obtain ⟨x, hx, y, hy, rfl⟩ := h
    exact ⟨x, hx, y, hy, rfl⟩
  have last {l : List SPoly} {x : SPoly} (h : x ∈ (l.filter (·.launch)).getLast?.toList) : x ∈ l :=
    (List.mem_filter.mp (List.mem_of_getLast? (Option.mem_toList.mp h))).1
  simp only [upperSums] at h
  split at h
  · rcases List.mem_append.mp (Lemmas.mem_of_mem_cap h) with h | h
    · rcases List.mem_append.mp h with h | h
      · exact sums (List.mem_filter.mp (List.mem_of_mem_take h)).1
      · rw [← List.map_uncurry_zip_eq_zipWith] at h
        obtain ⟨⟨x, y⟩, hxy, rfl⟩ := List.mem_map.mp h
        have := List.of_mem_zip hxy
        exact ⟨x, last this.1, y, last this.2, rfl⟩
    · exact sums h
  · exact sums (Lemmas.mem_of_mem_cap h)

/-! ### Conditions and the state -/

variable (pos epos : Nat → Bool)

/-- When `c` is evidently implied by `d` and `d` holds, `c` holds. -/
theorem Lemmas.holds_of_impliedBy {c d : Cond} (h : c.impliedBy d = true) (hd : d.holds ν pos epos = true) :
    c.holds ν pos epos = true := by
  cases c with
  | any cs =>
    cases d with
    | any ds =>
      simp only [Cond.impliedBy, Bool.and_eq_true] at h
      simp only [Cond.holds, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hd ⊢
      obtain ⟨q, hq, _, hq0⟩ := hd
      obtain ⟨p, hp, hpq⟩ := List.any_eq_true.mp (List.all_eq_true.mp h.2 q hq)
      simp only [Bool.and_eq_true] at hpq
      exact ⟨p, hp, hpq.1, Int.le_trans hq0 (Lemmas.SPoly.le_sound ν _ _ hpq.2)⟩
    | param j => simp [Cond.impliedBy] at h
    | elems j => simp [Cond.impliedBy] at h
  | param i =>
    cases d with
    | any ds => simp [Cond.impliedBy] at h
    | param j => simp only [Cond.impliedBy, beq_iff_eq] at h; subst h; exact hd
    | elems j => simp [Cond.impliedBy] at h
  | elems i =>
    cases d with
    | any ds => simp [Cond.impliedBy] at h
    | param j => simp [Cond.impliedBy] at h
    | elems j => simp only [Cond.impliedBy, beq_iff_eq] at h; subst h; exact hd

/-- Every load and store so far had bounds, and every condition asked so far holds in the launch. -/
def St.Good (s : St) : Prop := s.ok = true ∧ ∀ c ∈ s.conds, c.holds ν pos epos = true

/-- When the state after asking that one of `alts` be non-negative is good, the state before was, and one of
them is non-negative. -/
theorem Lemmas.need_good {s : St} {alts : List SPoly} (h : (s.need alts).Good ν pos epos) :
    s.Good ν pos epos ∧ ∃ p ∈ alts, 0 ≤ p.eval ν := by
  unfold St.need at h
  split at h
  · rename_i hn
    obtain ⟨p, hp, hp0⟩ := List.any_eq_true.mp hn
    exact ⟨h, p, hp, Lemmas.SPoly.nonneg_sound ν p hp0⟩
  · dsimp only at h
    split at h
    · exact absurd h.1 (by simp)
    · have key : s.Good ν pos epos ∧ (Cond.any (maxima (alts.filter (·.launch)))).holds ν pos epos = true := by
        split at h
        · rename_i hc
          exact ⟨h, h.2 _ (List.contains_iff_mem.mp hc)⟩
        · exact ⟨⟨h.1, fun c hc => h.2 c (List.mem_cons_of_mem _ hc)⟩, h.2 (.any _) (List.mem_cons_self ..)⟩
      refine ⟨key.1, ?_⟩
      have := key.2
      simp only [Cond.holds, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at this
      obtain ⟨p, hp, _, hp0⟩ := this
      exact ⟨p, (List.mem_filter.mp (Lemmas.mem_of_mem_maxima hp)).1, hp0⟩

/-- A good state after asking is a good state before. -/
theorem Lemmas.good_of_need {s : St} {alts : List SPoly} (h : (s.need alts).Good ν pos epos) : s.Good ν pos epos :=
  (Lemmas.need_good ν pos epos h).1

/-- The mark that a bound under a condition was taken changes nothing of what the state says. -/
theorem Lemmas.good_mark {s : St} : s.mark.Good ν pos epos ↔ s.Good ν pos epos := Iff.rfl

/-- A failed state is not good. -/
theorem Lemmas.not_good_fail {s : St} (h : s.fail.Good ν pos epos) : False := by
  have := h.1
  simp [St.fail] at this

/-- When the state after asking a condition is good, the state before was, and the condition holds. -/
theorem Lemmas.ask_good {s : St} {c : Cond} (h : (s.ask c).Good ν pos epos) :
    s.Good ν pos epos ∧ c.holds ν pos epos = true := by
  unfold St.ask at h
  split at h
  · rename_i hany
    obtain ⟨d, hd, hdi⟩ := List.any_eq_true.mp hany
    exact ⟨h, Lemmas.holds_of_impliedBy ν pos epos hdi (h.2 d hd)⟩
  · exact ⟨⟨h.1, fun d hd => h.2 d (List.mem_cons_of_mem _ hd)⟩, h.2 c (List.mem_cons_self ..)⟩

/-- A value with a lower bound that is non-negative in the launch is non-negative. -/
theorem Lemmas.nonneg_of_need {s : St} {v : SV} {x : Int} (h : (s.need v.lo).Good ν pos epos) (hx : v.Holds ν x) :
    0 ≤ x := by
  obtain ⟨p, hp, hp0⟩ := (Lemmas.need_good ν pos epos h).2
  exact Int.le_trans hp0 (hx.1 p hp)

/-- The value whose bounds are one literal is that literal. -/
theorem Lemmas.eq_of_lit? {v : SV} {c x : Int} (h : v.lit? = some c) (hx : v.Holds ν x) : x = c := by
  unfold SV.lit? at h
  split at h
  · rename_i l hi hlo hhi
    split at h
    · rename_i a b ha hb
      split at h
      · rename_i hab
        injection h with h
        have h1 := hx.1 l (by simp [hlo])
        have h2 := hx.2.1 hi (by simp [hhi])
        rw [Lemmas.SPoly.lit?_sound ν _ _ ha] at h1
        rw [Lemmas.SPoly.lit?_sound ν _ _ hb] at h2
        omega
      · simp at h
    · simp at h
  · simp at h

/-- The bounds that `upperIfPick` takes are of the two lists. -/
theorem Lemmas.mem_of_upperIfPick {u v : List SPoly} {x y : SPoly} (h : upperIfPick u v = some (x, y)) :
    x ∈ u ∧ y ∈ v := by
  unfold upperIfPick at h
  obtain ⟨y', hy', hf⟩ := List.exists_of_findSome?_eq_some h
  split at hf
  · obtain ⟨x', hx', he⟩ := Option.map_eq_some_iff.mp hf
    injection he with e1 e2
    subst e1 e2
    exact ⟨List.mem_of_find?_eq_some hx', hy'⟩
  · simp at hf

/-- The bounds that `upperIfWrap` takes are of the two lists. -/
theorem Lemmas.mem_of_upperIfWrap {a b : List SPoly} {y x : SPoly} (h : upperIfWrap a b = some (y, x)) :
    y ∈ b ∧ x ∈ a := by
  unfold upperIfWrap at h
  obtain ⟨x', hx', hs⟩ := List.exists_of_findSome?_eq_some h
  split at hs
  · obtain ⟨y', hy', e⟩ := Option.map_eq_some_iff.mp hs
    injection e with e1 e2
    subst e1 e2
    exact ⟨List.mem_of_find?_eq_some hy', hx'⟩
  · simp at hs

/-- A good state after `upperIf` is a good state before. -/
theorem Lemmas.upperIf_good_before {a b : List SPoly} {s : St} (hg : (upperIf a b s).2.Good ν pos epos) :
    s.Good ν pos epos := by
  unfold upperIf at hg
  split at hg
  · exact Lemmas.good_of_need ν pos epos hg
  · split at hg
    · exact Lemmas.good_of_need ν pos epos hg
    · split at hg
      · exact Lemmas.good_of_need ν pos epos hg
      · exact hg

/-- The bound of `upperIf` is an upper bound of an integer that the upper bounds of one of the lists bound, when the
state after is good. -/
theorem Lemmas.upperIf_sound {a b : List SPoly} {s : St} {z : Int} (hg : (upperIf a b s).2.Good ν pos epos)
    (hz : (∀ h ∈ a, z ≤ h.eval ν) ∨ (∀ h ∈ b, z ≤ h.eval ν)) : ∀ h ∈ (upperIf a b s).1, z ≤ h.eval ν := by
  unfold upperIf at hg ⊢
  split
  · rename_i x y hp
    simp only [hp] at hg
    obtain ⟨hx, _⟩ := Lemmas.mem_of_upperIfPick hp
    obtain ⟨p, hp', hp0⟩ := (Lemmas.need_good ν pos epos hg).2
    obtain ⟨y', hy, rfl⟩ := List.mem_map.mp hp'
    rw [Lemmas.SPoly.eval_sub] at hp0
    intro h hh
    simp only [List.mem_singleton] at hh
    subst hh
    rcases hz with ha | hb
    · exact ha _ hx
    · have := hb y' hy
      omega
  · rename_i hp1
    simp only [hp1] at hg
    split
    · rename_i y x hp
      simp only [hp] at hg
      obtain ⟨hy, _⟩ := Lemmas.mem_of_upperIfPick hp
      obtain ⟨p, hp', hp0⟩ := (Lemmas.need_good ν pos epos hg).2
      obtain ⟨x', hx, rfl⟩ := List.mem_map.mp hp'
      rw [Lemmas.SPoly.eval_sub] at hp0
      intro h hh
      simp only [List.mem_singleton] at hh
      subst hh
      rcases hz with ha | hb
      · have := ha x' hx
        omega
      · exact hb _ hy
    · rename_i hp2
      simp only [hp2] at hg
      split
      · rename_i y x hp
        simp only [hp] at hg
        obtain ⟨hy, _⟩ := Lemmas.mem_of_upperIfWrap hp
        obtain ⟨p, hp', hp0⟩ := (Lemmas.need_good ν pos epos hg).2
        obtain ⟨x', hx, rfl⟩ := List.mem_map.mp hp'
        rw [Lemmas.SPoly.eval_sub] at hp0
        intro h hh
        simp only [List.mem_singleton] at hh
        subst hh
        rcases hz with ha | hb
        · have := ha x' hx
          omega
        · exact hb _ hy
      · intro h hh
        simp at hh

/-- A good state after `upperIfOn` is a good state before. -/
theorem Lemmas.upperIfOn_good_before {a b : List SPoly} {s : St} (hg : (upperIfOn a b s).2.Good ν pos epos) :
    s.Good ν pos epos := by
  unfold upperIfOn at hg
  split at hg
  · -- the mark changes nothing of what the state says (`Lemmas.good_mark`)
    cases hf : s.flip <;> simp only [hf, Bool.false_eq_true, ↓reduceIte] at hg <;> split at hg <;>
      exact Lemmas.upperIf_good_before ν pos epos hg
  · exact hg

/-- The bound of `upperIfOn` is the one of `upperIf` (of the sides exchanged when `St.flip`), or none. -/
theorem Lemmas.upperIfOn_sound {a b : List SPoly} {s : St} {z : Int} (hg : (upperIfOn a b s).2.Good ν pos epos)
    (hz : (∀ h ∈ a, z ≤ h.eval ν) ∨ (∀ h ∈ b, z ≤ h.eval ν)) : ∀ h ∈ (upperIfOn a b s).1, z ≤ h.eval ν := by
  unfold upperIfOn at hg ⊢
  split
  · rename_i hc
    simp only [hc, ↓reduceIte] at hg
    intro h hh
    cases hf : s.flip <;> simp only [hf, Bool.false_eq_true, ↓reduceIte] at hg hh <;> split at hg <;>
      first
        | exact Lemmas.upperIf_sound ν pos epos hg hz h hh
        | exact Lemmas.upperIf_sound ν pos epos hg
            (hz.symm.imp (fun hb h hh => hb h (List.mem_reverse.mp hh)) (fun ha h hh => ha h (List.mem_reverse.mp hh)))
            h hh
  · intro h hh
    simp at hh

/-- The bounds times a literal describe the integer times the literal. -/
theorem Lemmas.holds_scale {v : SV} {x : Int} (c : Int) (hx : v.Holds ν x) : (v.scale c).Holds ν (c * x) := by
  unfold SV.scale
  split
  · rename_i hc
    refine ⟨?_, ?_, ?_⟩
    · intro l hl
      obtain ⟨l', hl', rfl⟩ := List.mem_map.mp hl
      rw [Lemmas.SPoly.eval_mul, Lemmas.SPoly.eval_const]
      exact Int.mul_le_mul_of_nonneg_left (hx.1 l' hl') hc
    · intro h hh
      rcases List.mem_append.mp hh with hh | hh
      · obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hh
        obtain ⟨hp1, hp2⟩ := List.mem_filter.mp hp
        have e : p.1 = SPoly.const c := by simpa using hp2
        have := (hx.2.2 p hp1).2
        rw [e, Lemmas.SPoly.eval_const] at this
        exact this
      · obtain ⟨h', hh', rfl⟩ := List.mem_map.mp hh
        rw [Lemmas.SPoly.eval_mul, Lemmas.SPoly.eval_const]
        exact Int.mul_le_mul_of_nonneg_left (hx.2.1 h' hh') hc
    · intro p hp
      obtain ⟨p', hp', rfl⟩ := List.mem_map.mp hp
      have h1 := hx.2.2 p' hp'
      refine ⟨h1.1, ?_⟩
      rw [Lemmas.SPoly.eval_mul, Lemmas.SPoly.eval_const]
      have := Int.mul_le_mul_of_nonneg_left h1.2 hc
      calc p'.1.eval ν * (c * x) = c * (p'.1.eval ν * x) := by ring
        _ ≤ _ := this
  · rename_i hc
    have hc' : c ≤ 0 := by omega
    refine Lemmas.holds_mk ν ?_ ?_
    · intro l hl
      obtain ⟨l', hl', rfl⟩ := List.mem_map.mp hl
      rw [Lemmas.SPoly.eval_mul, Lemmas.SPoly.eval_const]
      exact Int.mul_le_mul_of_nonpos_left hc' (hx.2.1 l' hl')
    · intro h hh
      obtain ⟨h', hh', rfl⟩ := List.mem_map.mp hh
      rw [Lemmas.SPoly.eval_mul, Lemmas.SPoly.eval_const]
      exact Int.mul_le_mul_of_nonpos_left hc' (hx.1 h' hh')

/-- The bounds that `lowerIfPick` takes are of the two lists. -/
theorem Lemmas.mem_of_lowerIfPick {u v : List SPoly} {x y : SPoly} (h : lowerIfPick u v = some (x, y)) :
    x ∈ u ∧ y ∈ v := by
  unfold lowerIfPick at h
  obtain ⟨x', hx', hf⟩ := List.exists_of_findSome?_eq_some h
  split at hf
  · obtain ⟨y', hy', he⟩ := Option.map_eq_some_iff.mp hf
    injection he with e1 e2
    subst e1 e2
    exact ⟨hx', List.mem_of_find?_eq_some hy'⟩
  · simp at hf

/-- A good state after `lowerIf` is a good state before. -/
theorem Lemmas.lowerIf_good_before {a b : List SPoly} {s : St} (hg : (lowerIf a b s).2.Good ν pos epos) :
    s.Good ν pos epos := by
  unfold lowerIf at hg
  split at hg
  · exact Lemmas.good_of_need ν pos epos hg
  · split at hg
    · exact Lemmas.good_of_need ν pos epos hg
    · exact hg

/-- The bound of `lowerIf` is a lower bound of an integer that the lower bounds of one of the lists bound, when the
state after is good. -/
theorem Lemmas.lowerIf_sound {a b : List SPoly} {s : St} {z : Int} (hg : (lowerIf a b s).2.Good ν pos epos)
    (hz : (∀ l ∈ a, l.eval ν ≤ z) ∨ (∀ l ∈ b, l.eval ν ≤ z)) : ∀ l ∈ (lowerIf a b s).1, l.eval ν ≤ z := by
  unfold lowerIf at hg ⊢
  split
  · rename_i x y hp
    simp only [hp] at hg
    obtain ⟨hx, _⟩ := Lemmas.mem_of_lowerIfPick hp
    obtain ⟨p, hp', hp0⟩ := (Lemmas.need_good ν pos epos hg).2
    obtain ⟨y', hy, rfl⟩ := List.mem_map.mp hp'
    rw [Lemmas.SPoly.eval_sub] at hp0
    intro l hl
    simp only [List.mem_singleton] at hl
    subst hl
    rcases hz with ha | hb
    · exact ha _ hx
    · have := hb y' hy
      omega
  · rename_i hp1
    simp only [hp1] at hg
    split
    · rename_i y x hp
      simp only [hp] at hg
      obtain ⟨hy, _⟩ := Lemmas.mem_of_lowerIfPick hp
      obtain ⟨p, hp', hp0⟩ := (Lemmas.need_good ν pos epos hg).2
      obtain ⟨x', hx, rfl⟩ := List.mem_map.mp hp'
      rw [Lemmas.SPoly.eval_sub] at hp0
      intro l hl
      simp only [List.mem_singleton] at hl
      subst hl
      rcases hz with ha | hb
      · have := ha x' hx
        omega
      · exact hb _ hy
    · intro l hl
      simp at hl

/-- A good state after `lowerIfOn` is a good state before. -/
theorem Lemmas.lowerIfOn_good_before {a b : List SPoly} {s : St} (hg : (lowerIfOn a b s).2.Good ν pos epos) :
    s.Good ν pos epos := by
  unfold lowerIfOn at hg
  split at hg
  · dsimp only at hg
    split at hg
    · exact Lemmas.lowerIf_good_before ν pos epos hg
    · exact Lemmas.lowerIf_good_before ν pos epos ((Lemmas.good_mark ν pos epos).mp hg)
  · exact hg

/-- The bound of `lowerIfOn` is the one of `lowerIf`, or none. -/
theorem Lemmas.lowerIfOn_sound {a b : List SPoly} {s : St} {z : Int} (hg : (lowerIfOn a b s).2.Good ν pos epos)
    (hz : (∀ l ∈ a, l.eval ν ≤ z) ∨ (∀ l ∈ b, l.eval ν ≤ z)) : ∀ l ∈ (lowerIfOn a b s).1, l.eval ν ≤ z := by
  unfold lowerIfOn at hg ⊢
  split
  · rename_i hc
    simp only [hc, ↓reduceIte] at hg
    intro l hl
    dsimp only at hg hl
    split at hg
    · exact Lemmas.lowerIf_sound ν pos epos hg hz l hl
    · exact Lemmas.lowerIf_sound ν pos epos ((Lemmas.good_mark ν pos epos).mp hg) hz l hl
  · intro l hl
    simp at hl

/-- The lower bounds chosen for two values are lower bounds of an integer that the lower bounds of one of them
bound, when the state after is good. -/
theorem Lemmas.lowerOfBoth_sound {a b : List SPoly} {s : St} {z : Int}
    (hg : (lowerOfBoth a b s).2.Good ν pos epos) (hz : (∀ l ∈ a, l.eval ν ≤ z) ∨ (∀ l ∈ b, l.eval ν ≤ z)) :
    ∀ l ∈ (lowerOfBoth a b s).1, l.eval ν ≤ z := by
  dsimp only [lowerOfBoth] at hg ⊢
  split
  · rename_i hc
    simp only [hc, ↓reduceIte] at hg
    have g1 := Lemmas.need_good ν pos epos hg
    have g2 := Lemmas.need_good ν pos epos g1.1
    obtain ⟨p, hp, hp0⟩ := g1.2
    obtain ⟨q, hq, hq0⟩ := g2.2
    intro l hl
    simp only [List.mem_singleton] at hl
    subst hl
    rw [Lemmas.SPoly.eval_const]
    rcases hz with ha | hb
    · exact Int.le_trans hq0 (ha q hq)
    · exact Int.le_trans hp0 (hb p hp)
  · rename_i hc
    simp only [hc, Bool.false_eq_true, ↓reduceIte] at hg
    intro l hl
    have hl := Lemmas.mem_of_mem_cap hl
    rcases List.mem_append.mp hl with hl | hl
    · rcases List.mem_append.mp hl with hl | hl
      · obtain ⟨hla, hl2⟩ := List.mem_filter.mp hl
        obtain ⟨y', hy', hle⟩ := List.any_eq_true.mp hl2
        rcases hz with ha | hb
        · exact ha l hla
        · exact Int.le_trans (Lemmas.SPoly.le_sound ν _ _ hle) (hb y' hy')
      · obtain ⟨hlb, hl2⟩ := List.mem_filter.mp hl
        obtain ⟨x', hx', hle⟩ := List.any_eq_true.mp hl2
        rcases hz with ha | hb
        · exact Int.le_trans (Lemmas.SPoly.le_sound ν _ _ hle) (ha x' hx')
        · exact hb l hlb
    · split at hl
      · simp at hl
      · rename_i hn
        simp only [hn, Bool.false_eq_true, ↓reduceIte] at hg
        exact Lemmas.lowerIfOn_sound ν pos epos hg hz l hl

/-- A good state after choosing the lower bounds is a good state before. -/
theorem Lemmas.lowerOfBoth_good_before {a b : List SPoly} {s : St} (hg : (lowerOfBoth a b s).2.Good ν pos epos) :
    s.Good ν pos epos := by
  dsimp only [lowerOfBoth] at hg
  split at hg
  · exact Lemmas.good_of_need ν pos epos (Lemmas.good_of_need ν pos epos hg)
  · split at hg
    · exact hg
    · exact Lemmas.lowerIfOn_good_before ν pos epos hg

/-- The bounds that `upperPicks` takes are of the list. -/
theorem Lemmas.mem_of_upperPicks {l : List SPoly} {x : SPoly} (h : x ∈ upperPicks l) : x ∈ l := by
  dsimp only [upperPicks] at h
  split at h
  · exact List.mem_of_mem_take h
  · rcases List.mem_append.mp h with h | h
    · exact (List.mem_filter.mp h).1
    · exact (List.mem_filter.mp h).1

/-- The upper bounds chosen for two values are upper bounds of an integer that the upper bounds of one of them
bound. -/
theorem Lemmas.upperOfBoth_sound {a b r : List SPoly} {z : Int} (hr : upperOfBoth a b = some r)
    (hz : (∀ h ∈ a, z ≤ h.eval ν) ∨ (∀ h ∈ b, z ≤ h.eval ν)) : ∀ h ∈ r, z ≤ h.eval ν := by
  dsimp only [upperOfBoth] at hr
  split at hr
  · injection hr with hr
    subst hr
    intro h hh
    have hh := Lemmas.mem_of_mem_cap hh
    rcases List.mem_append.mp hh with hh | hh
    · obtain ⟨hha, h2⟩ := List.mem_filter.mp hh
      obtain ⟨y', hy', hle⟩ := List.any_eq_true.mp h2
      rcases hz with ha | hb
      · exact ha h hha
      · exact Int.le_trans (hb y' hy') (Lemmas.SPoly.le_sound ν _ _ hle)
    · obtain ⟨hhb, h2⟩ := List.mem_filter.mp hh
      obtain ⟨x', hx', hle⟩ := List.any_eq_true.mp h2
      rcases hz with ha | hb
      · exact Int.le_trans (ha x' hx') (Lemmas.SPoly.le_sound ν _ _ hle)
      · exact hb h hhb
  · split at hr
    · simp at hr
    · injection hr with hr
      subst hr
      intro h hh
      have hh := Lemmas.mem_of_mem_cap hh
      simp only [List.mem_flatMap, List.mem_map] at hh
      obtain ⟨p, hp, q, hq, rfl⟩ := hh
      have hpa := Lemmas.mem_of_upperPicks hp
      have hqb := Lemmas.mem_of_upperPicks hq
      have e1 : p.eval ν ≤ (p.pos.eval ν : Nat) := by simp only [SPoly.eval]; omega
      have e2 : q.eval ν ≤ (q.pos.eval ν : Nat) := by simp only [SPoly.eval]; omega
      have e3 : (⟨p.pos.cmax q.pos, ⟨[]⟩⟩ : SPoly).eval ν = ((p.pos.cmax q.pos).eval ν : Nat) := by
        simp [SPoly.eval, Poly.eval, evalTerms]
      have l1 := Bound.Lemmas.Poly.le_eval_cmax_left ν p.pos q.pos
      have l2 := Bound.Lemmas.Poly.le_eval_cmax_right ν p.pos q.pos
      rw [e3]
      rcases hz with ha | hb
      · have h1 := ha p hpa
        omega
      · have h2 := hb q hqb
        omega

/-- A good state after `upperOfBothIn` is a good state before. -/
theorem Lemmas.upperOfBothIn_good_before {a b : List SPoly} {s : St} (hg : (upperOfBothIn a b s).2.Good ν pos epos) :
    s.Good ν pos epos := by
  unfold upperOfBothIn at hg
  split at hg
  · exact Lemmas.upperIfOn_good_before ν pos epos hg
  · exact hg

/-- The upper bounds of `upperOfBothIn` are upper bounds of an integer that the upper bounds of one of the lists bound,
when the state after is good. -/
theorem Lemmas.upperOfBothIn_sound {a b r : List SPoly} {s : St} {z : Int} (hr : (upperOfBothIn a b s).1 = some r)
    (hg : (upperOfBothIn a b s).2.Good ν pos epos)
    (hz : (∀ h ∈ a, z ≤ h.eval ν) ∨ (∀ h ∈ b, z ≤ h.eval ν)) : ∀ h ∈ r, z ≤ h.eval ν := by
  unfold upperOfBothIn at hr hg
  split at hr
  · rename_i h0 hu
    simp only [hu] at hg
    injection hr with hr
    subst hr
    intro h hh
    rcases List.mem_append.mp (Lemmas.mem_of_mem_cap hh) with hh | hh
    · exact Lemmas.upperIfOn_sound ν pos epos hg hz h hh
    · exact Lemmas.upperOfBoth_sound ν hu hz h hh
  · simp at hr

/-- A good state after `upperOfMax` is a good state before. -/
theorem Lemmas.upperOfMax_good_before {a b : List SPoly} {s : St} (hg : (upperOfMax a b s).2.Good ν pos epos) :
    s.Good ν pos epos := by
  unfold upperOfMax at hg
  split at hg
  · exact Lemmas.upperOfBothIn_good_before ν pos epos hg
  · exact hg

/-- The upper bounds of `upperOfMax` are upper bounds of an integer that the upper bounds of one of the lists bound, when
the state after is good. -/
theorem Lemmas.upperOfMax_sound {a b r : List SPoly} {s : St} {z : Int} (hr : (upperOfMax a b s).1 = some r)
    (hg : (upperOfMax a b s).2.Good ν pos epos)
    (hz : (∀ h ∈ a, z ≤ h.eval ν) ∨ (∀ h ∈ b, z ≤ h.eval ν)) : ∀ h ∈ r, z ≤ h.eval ν := by
  unfold upperOfMax at hr hg
  split at hr
  · rename_i hc
    simp only [hc, ↓reduceIte] at hg
    exact Lemmas.upperOfBothIn_sound ν pos epos hr hg hz
  · exact Lemmas.upperOfBoth_sound ν hr hz

/-- Of two values one of which is evidently at least the other (`SV.geq`), that one is at least the other. -/
theorem Lemmas.le_of_geq {a b : SV} {x y : Int} (h : a.geq b = true) (hx : a.Holds ν x) (hy : b.Holds ν y) :
    y ≤ x := by
  obtain ⟨l, hl, h2⟩ := List.any_eq_true.mp h
  obtain ⟨u, hu, hle⟩ := List.any_eq_true.mp h2
  exact Int.le_trans (hy.2.1 u hu) (Int.le_trans (Lemmas.SPoly.le_sound ν _ _ hle) (hx.1 l hl))

/-- The bounds of `SV.maxOf` hold of `a` when it is at least `b`. -/
theorem Lemmas.holds_maxOf {a b : SV} {x y : Int} (hx : a.Holds ν x) (hy : b.Holds ν y) (h : y ≤ x) :
    (a.maxOf b).Holds ν x := by
  refine ⟨fun l hl => ?_, fun u hu => ?_, hx.2.2⟩
  · rcases List.mem_append.mp (Lemmas.mem_of_mem_cap hl) with hl | hl
    · exact hx.1 l hl
    · exact Int.le_trans (hy.1 l hl) h
  · rcases List.mem_append.mp (Lemmas.mem_of_mem_cap hu) with hu | hu
    · exact hx.2.1 u hu
    · obtain ⟨v, hv, hle⟩ := List.any_eq_true.mp (List.mem_filter.mp hu).2
      exact Int.le_trans (hx.2.1 v hv) (Lemmas.SPoly.le_sound ν _ _ hle)

/-- The bounds of `SV.minOf` hold of `a` when it is at most `b`. -/
theorem Lemmas.holds_minOf {a b : SV} {x y : Int} (hx : a.Holds ν x) (hy : b.Holds ν y) (h : x ≤ y) :
    (a.minOf b).Holds ν x := by
  refine ⟨fun l hl => ?_, fun u hu => ?_, hx.2.2⟩
  · rcases List.mem_append.mp (Lemmas.mem_of_mem_cap hl) with hl | hl
    · exact hx.1 l hl
    · obtain ⟨v, hv, hle⟩ := List.any_eq_true.mp (List.mem_filter.mp hl).2
      exact Int.le_trans (Lemmas.SPoly.le_sound ν _ _ hle) (hx.1 v hv)
  · rcases List.mem_append.mp (Lemmas.mem_of_mem_cap hu) with hu | hu
    · exact hx.2.1 u hu
    · exact Int.le_trans h (hy.2.1 u hu)

/-- The quotient bounds of a sum hold of the sum. -/
theorem Lemmas.holds_addQ {a b : SV} {x y : Int} (hx : a.Holds ν x) (hy : b.Holds ν y) :
    ∀ p ∈ addQ a b, 0 ≤ p.1.eval ν ∧ p.1.eval ν * (x + y) ≤ p.2.eval ν := by
  intro p hp
  have hp := Lemmas.mem_of_mem_capBy hp
  simp only [List.mem_append, List.mem_flatMap, List.mem_map, List.mem_filter, beq_iff_eq] at hp
  rcases hp with (⟨p1, hp1, q, ⟨hq, hc⟩, rfl⟩ | ⟨p1, hp1, h, hh, rfl⟩) | ⟨p1, hp1, h, hh, rfl⟩
  · have h1 := hx.2.2 p1 hp1
    have h2 := hy.2.2 q hq
    rw [hc] at h2
    refine ⟨h1.1, ?_⟩
    show p1.1.eval ν * (x + y) ≤ (p1.2.add q.2).eval ν
    rw [Lemmas.SPoly.eval_add, Int.mul_add]
    omega
  · have h1 := hx.2.2 p1 hp1
    have h2 := Int.mul_le_mul_of_nonneg_left (hy.2.1 h hh) h1.1
    refine ⟨h1.1, ?_⟩
    show p1.1.eval ν * (x + y) ≤ (p1.2.add (p1.1.mul h)).eval ν
    rw [Lemmas.SPoly.eval_add, Lemmas.SPoly.eval_mul, Int.mul_add]
    omega
  · have h1 := hy.2.2 p1 hp1
    have h2 := Int.mul_le_mul_of_nonneg_left (hx.2.1 h hh) h1.1
    refine ⟨h1.1, ?_⟩
    show p1.1.eval ν * (x + y) ≤ ((p1.1.mul h).add p1.2).eval ν
    rw [Lemmas.SPoly.eval_add, Lemmas.SPoly.eval_mul, Int.mul_add]
    omega

/-- The quotient bounds of a product of non-negative values hold of the product. -/
theorem Lemmas.holds_mulQ {a b : SV} {x y : Int} (hx : a.Holds ν x) (hy : b.Holds ν y) (x0 : 0 ≤ x) (y0 : 0 ≤ y) :
    ∀ p ∈ mulQ a b, 0 ≤ p.1.eval ν ∧ p.1.eval ν * (x * y) ≤ p.2.eval ν := by
  intro p hp
  have hp := Lemmas.mem_of_mem_capBy hp
  simp only [List.mem_append, List.mem_flatMap, List.mem_map] at hp
  rcases hp with ⟨p1, hp1, h, hh, rfl⟩ | ⟨p1, hp1, h, hh, rfl⟩
  · have h1 := hy.2.2 p1 hp1
    have h2 := hx.2.1 h hh
    have c0 : (0 : Int) ≤ p1.1.eval ν * y := Int.mul_nonneg h1.1 y0
    refine ⟨h1.1, ?_⟩
    rw [Lemmas.SPoly.eval_mul]
    calc p1.1.eval ν * (x * y) = x * (p1.1.eval ν * y) := by ring
      _ ≤ h.eval ν * p1.2.eval ν := Int.mul_le_mul h2 h1.2 c0 (Int.le_trans x0 h2)
  · have h1 := hx.2.2 p1 hp1
    have h2 := hy.2.1 h hh
    have c0 : (0 : Int) ≤ p1.1.eval ν * x := Int.mul_nonneg h1.1 x0
    refine ⟨h1.1, ?_⟩
    rw [Lemmas.SPoly.eval_mul]
    calc p1.1.eval ν * (x * y) = (p1.1.eval ν * x) * y := by ring
      _ ≤ p1.2.eval ν * h.eval ν := Int.mul_le_mul h1.2 h2 y0 (Int.le_trans c0 h1.2)

/-- The value whose bounds are one polynomial is the value of that polynomial. -/
theorem Lemmas.eq_of_point? {v : SV} {d : SPoly} {x : Int} (h : v.point? = some d) (hx : v.Holds ν x) :
    x = d.eval ν := by
  unfold SV.point? at h
  split at h
  · rename_i l hi hlo hhi
    split at h
    · rename_i hlh
      injection h with h
      have h1 := hx.1 l (by simp [hlo])
      have h2 := hx.2.1 hi (by simp [hhi])
      subst hlh
      subst h
      omega
    · simp at h
  · simp at h

/-- A quotient bound of `a` by the polynomial that `b` is bounds the product of the two values. -/
theorem Lemmas.holds_mulFront {a b : SV} {x y : Int} (hx : a.Holds ν x) (hy : b.Holds ν y) :
    ∀ h ∈ mulFront a b, x * y ≤ h.eval ν := by
  intro h hh
  unfold mulFront at hh
  split at hh
  · rename_i d hd
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hh
    obtain ⟨hp1, hp2⟩ := List.mem_filter.mp hp
    have e : p.1 = d := by simpa using hp2
    have := (hx.2.2 p hp1).2
    rw [e, ← Lemmas.eq_of_point? ν hd hy] at this
    rw [Int.mul_comm]
    exact this
  · simp at hh

/-- **The bounds of a binary integer operation hold of its value**, when the state after it is good; and the
state before it is good. -/
theorem Lemmas.ibinCore_sound (hν : Coh ν) (op : IBin) {a b : SV} {s : St} {x y : Int}
    (hg : (ibinCore op a b s).2.Good ν pos epos) (hx : a.Holds ν x) (hy : b.Holds ν y) :
    s.Good ν pos epos ∧ ∀ v, (ibinCore op a b s).1 = some v → v.Holds ν (op.eval x y) := by
  cases op
  case add =>
    refine ⟨hg, fun v hv => ?_⟩
    simp only [ibinCore, Option.some.injEq] at hv
    subst hv
    refine ⟨?_, ?_, Lemmas.holds_addQ ν hx hy⟩
    · intro l hl
      obtain ⟨p, hp, q, hq, rfl⟩ := Lemmas.mem_pairs hl
      rw [Lemmas.SPoly.eval_add]
      exact Int.add_le_add (hx.1 p hp) (hy.1 q hq)
    · intro h hh
      obtain ⟨p, hp, q, hq, rfl⟩ := Lemmas.mem_upperSums hh
      rw [Lemmas.SPoly.eval_add]
      exact Int.add_le_add (hx.2.1 p hp) (hy.2.1 q hq)
  case sub =>
    refine ⟨hg, fun v hv => ?_⟩
    simp only [ibinCore, Option.some.injEq] at hv
    subst hv
    refine Lemmas.holds_mk ν ?_ ?_
    · intro l hl
      obtain ⟨p, hp, q, hq, rfl⟩ := Lemmas.mem_pairs hl
      rw [Lemmas.SPoly.eval_sub]
      exact Int.sub_le_sub (hx.1 p hp) (hy.2.1 q hq)
    · intro h hh
      obtain ⟨p, hp, q, hq, rfl⟩ := Lemmas.mem_pairs hh
      rw [Lemmas.SPoly.eval_sub]
      exact Int.sub_le_sub (hx.2.1 p hp) (hy.1 q hq)
  case mul =>
    rcases ha : a.lit? with _ | c <;> rcases hb : b.lit? with _ | c' <;> simp only [ibinCore, ha, hb] at hg ⊢
    · -- no literal: both non-negative
      have g1 := Lemmas.need_good ν pos epos hg
      have y0 := Lemmas.nonneg_of_need ν pos epos hg hy
      have x0 := Lemmas.nonneg_of_need ν pos epos g1.1 hx
      refine ⟨(Lemmas.need_good ν pos epos g1.1).1, fun v hv => ?_⟩
      injection hv with hv
      subst hv
      refine ⟨?_, ?_, Lemmas.holds_mulQ ν hx hy x0 y0⟩
      · intro l hl
        show l.eval ν ≤ x * y
        dsimp only at hl
        split at hl
        · simp only [List.mem_singleton] at hl
          subst hl
          rw [Lemmas.SPoly.eval_const]
          exact Int.mul_nonneg x0 y0
        · obtain ⟨p, hp, q, hq, rfl⟩ := Lemmas.mem_pairs hl
          obtain ⟨hpa, hpn⟩ := List.mem_filter.mp hp
          obtain ⟨hqb, hqn⟩ := List.mem_filter.mp hq
          rw [Lemmas.SPoly.eval_mul]
          exact Int.mul_le_mul (hx.1 p hpa) (hy.1 q hqb) (Lemmas.SPoly.nonneg_sound ν q hqn) x0
      · intro h hh
        show x * y ≤ h.eval ν
        have hh := Lemmas.mem_of_mem_cap hh
        simp only [List.mem_append, List.mem_flatMap, List.mem_map] at hh
        rcases hh with (hh | hh) | ⟨p, hp, q, hq, rfl⟩
        · exact Lemmas.holds_mulFront ν hx hy h hh
        · rw [Int.mul_comm]; exact Lemmas.holds_mulFront ν hy hx h hh
        · rw [Lemmas.SPoly.eval_mul]
          exact Int.mul_le_mul (hx.2.1 p hp) (hy.2.1 q hq) y0 (Int.le_trans x0 (hx.2.1 p hp))
    · refine ⟨hg, fun v hv => ?_⟩
      injection hv with hv
      subst hv
      have := Lemmas.eq_of_lit? ν hb hy
      subst this
      show (a.scale y).Holds ν (x * y)
      rw [Int.mul_comm]
      exact Lemmas.holds_scale ν y hx
    · refine ⟨hg, fun v hv => ?_⟩
      injection hv with hv
      subst hv
      have := Lemmas.eq_of_lit? ν ha hx
      subst this
      exact Lemmas.holds_scale ν x hy
    · refine ⟨hg, fun v hv => ?_⟩
      injection hv with hv
      subst hv
      have := Lemmas.eq_of_lit? ν ha hx
      subst this
      exact Lemmas.holds_scale ν x hy
  case div =>
    rcases hb : b.lit? with _ | c
    · rcases hbp : b.point? with _ | d
      · simp only [ibinCore, hb, hbp] at hg ⊢
        have g1 := Lemmas.need_good ν pos epos hg
        have y0 := Lemmas.nonneg_of_need ν pos epos hg hy
        have x0 := Lemmas.nonneg_of_need ν pos epos g1.1 hx
        refine ⟨(Lemmas.need_good ν pos epos g1.1).1, fun v hv => ?_⟩
        injection hv with hv
        subst hv
        refine Lemmas.holds_mk ν ?_ ?_
        · intro l hl
          simp only [List.mem_singleton] at hl
          subst hl
          rw [Lemmas.SPoly.eval_const]
          exact Int.tdiv_nonneg x0 y0
        · intro h hh
          exact Int.le_trans (Int.tdiv_le_self y x0) (hx.2.1 h hh)
      · simp only [ibinCore, hb, hbp] at hg ⊢
        have g1 := Lemmas.need_good ν pos epos hg
        have y0 := Lemmas.nonneg_of_need ν pos epos hg hy
        have x0 := Lemmas.nonneg_of_need ν pos epos g1.1 hx
        have hyd := Lemmas.eq_of_point? ν hbp hy
        refine ⟨(Lemmas.need_good ν pos epos g1.1).1, fun v hv => ?_⟩
        injection hv with hv
        subst hv
        refine ⟨?_, ?_, ?_⟩
        · intro l hl
          simp only [List.mem_singleton] at hl
          subst hl
          rw [Lemmas.SPoly.eval_const]
          exact Int.tdiv_nonneg x0 y0
        · intro h hh
          rcases List.mem_append.mp (Lemmas.mem_of_mem_cap hh) with hh | hh
          · obtain ⟨h', hh', hq⟩ := List.mem_filterMap.mp hh
            show x.tdiv y ≤ h.eval ν
            rw [hyd]
            exact Lemmas.SPoly.quotBound_sound ν hν hq x0 (hx.2.1 h' hh')
          · exact Int.le_trans (Int.tdiv_le_self y x0) (hx.2.1 h hh)
        · intro p hp
          obtain ⟨h', hh', rfl⟩ := List.mem_map.mp (Lemmas.mem_of_mem_capBy hp)
          show 0 ≤ d.eval ν ∧ d.eval ν * x.tdiv y ≤ h'.eval ν
          rw [← hyd]
          exact ⟨y0, Int.le_trans (Lemmas.mul_tdiv_le x0 y0) (hx.2.1 h' hh')⟩
    · have hyc := Lemmas.eq_of_lit? ν hb hy
      subst hyc
      by_cases hc0 : 0 ≤ y
      · simp only [ibinCore, hb, hc0, ↓reduceIte] at hg ⊢
        have x0 := Lemmas.nonneg_of_need ν pos epos hg hx
        refine ⟨Lemmas.good_of_need ν pos epos hg, fun v hv => ?_⟩
        injection hv with hv
        subst hv
        refine ⟨?_, ?_, ?_⟩
        · intro l hl
          simp only [List.mem_singleton] at hl
          subst hl
          rw [Lemmas.SPoly.eval_const]
          exact Int.tdiv_nonneg x0 hc0
        · intro h hh
          obtain ⟨h', hh', rfl⟩ := List.mem_map.mp hh
          exact Lemmas.SPoly.divLit_sound ν h' x0 (hx.2.1 h' hh')
        · intro p hp
          obtain ⟨h', hh', rfl⟩ := List.mem_map.mp hp
          show 0 ≤ (SPoly.const y).eval ν ∧ (SPoly.const y).eval ν * x.tdiv y ≤ h'.eval ν
          rw [Lemmas.SPoly.eval_const]
          exact ⟨hc0, Int.le_trans (Lemmas.mul_tdiv_le x0 hc0) (hx.2.1 h' hh')⟩
      · simp only [ibinCore, hb, hc0, ↓reduceIte] at hg ⊢
        exact ⟨hg, fun v hv => by simp at hv⟩
  case mod =>
    have tmod_le : ∀ {u w : Int}, 0 ≤ u → u.tmod w ≤ u := fun {u w} hu => by
      have h1 := Range.Lemmas.natAbs_tmod_le u w
      have h2 := Int.tmod_nonneg w hu
      omega
    rcases hb : b.lit? with _ | c
    · -- without the bound of a polynomial divisor
      have plain : ((s.need a.lo).need b.lo).Good ν pos epos →
          s.Good ν pos epos ∧ ({ lo := [SPoly.const 0], hi := a.hi } : SV).Holds ν (x.tmod y) := fun hg => by
        have g1 := Lemmas.need_good ν pos epos hg
        have x0 := Lemmas.nonneg_of_need ν pos epos g1.1 hx
        refine ⟨(Lemmas.need_good ν pos epos g1.1).1, Lemmas.holds_mk ν ?_ ?_⟩
        · intro l hl
          simp only [List.mem_singleton] at hl
          subst hl
          rw [Lemmas.SPoly.eval_const]
          exact Int.tmod_nonneg y x0
        · intro h hh
          exact Int.le_trans (tmod_le x0) (hx.2.1 h hh)
      rcases hbp : b.point? with _ | d
      · simp only [ibinCore, hb, hbp] at hg ⊢
        refine ⟨(plain hg).1, fun v hv => ?_⟩
        injection hv with hv
        subst hv
        exact (plain hg).2
      · rcases hdl : d.launch with _ | _
        · simp only [ibinCore, hb, hbp, hdl, Bool.false_eq_true, ↓reduceIte] at hg ⊢
          refine ⟨(plain hg).1, fun v hv => ?_⟩
          injection hv with hv
          subst hv
          exact (plain hg).2
        · simp only [ibinCore, hb, hbp, hdl, ↓reduceIte] at hg ⊢
          have g0 := Lemmas.need_good ν pos epos hg
          have g1 := Lemmas.need_good ν pos epos g0.1
          have x0 := Lemmas.nonneg_of_need ν pos epos g1.1 hx
          have hyd := Lemmas.eq_of_point? ν hbp hy
          obtain ⟨p, hp, hp0⟩ := g0.2
          simp only [List.mem_singleton] at hp
          subst hp
          rw [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_const, ← hyd] at hp0
          refine ⟨(plain g0.1).1, fun v hv => ?_⟩
          injection hv with hv
          subst hv
          refine Lemmas.holds_mk ν ?_ ?_
          · intro l hl
            simp only [List.mem_singleton] at hl
            subst hl
            rw [Lemmas.SPoly.eval_const]
            exact Int.tmod_nonneg y x0
          · intro h hh
            rcases List.mem_cons.mp (Lemmas.mem_of_mem_cap hh) with rfl | hh
            · rw [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_const, ← hyd]
              have := Int.tmod_lt_of_pos x (show 0 < y by omega)
              show x.tmod y ≤ y - 1
              omega
            · exact Int.le_trans (tmod_le x0) (hx.2.1 h hh)
    · have hyc := Lemmas.eq_of_lit? ν hb hy
      subst hyc
      by_cases hc0 : 0 < y
      · by_cases hm : (a.lo.any (·.nonneg) || mayHold a.lo) = true
        case neg =>
          simp only [ibinCore, hb, hc0, hm, ↓reduceIte, Bool.false_eq_true] at hg ⊢
          refine ⟨hg, fun v hv => ?_⟩
          injection hv with hv
          subst hv
          have h1 := Int.tmod_lt_of_pos x hc0
          have h2 := Int.lt_tmod_of_pos x hc0
          refine Lemmas.holds_mk ν ?_ ?_ <;> intro l hl <;> simp only [List.mem_singleton] at hl <;> subst hl <;>
            rw [Lemmas.SPoly.eval_const]
          · show 1 - y ≤ x.tmod y
            omega
          · show x.tmod y ≤ y - 1
            omega
        simp only [ibinCore, hb, hc0, hm, ↓reduceIte] at hg ⊢
        have x0 := Lemmas.nonneg_of_need ν pos epos hg hx
        refine ⟨Lemmas.good_of_need ν pos epos hg, fun v hv => ?_⟩
        injection hv with hv
        subst hv
        refine Lemmas.holds_mk ν ?_ ?_
        · intro l hl
          simp only [List.mem_singleton] at hl
          subst hl
          rw [Lemmas.SPoly.eval_const]
          exact Int.tmod_nonneg y x0
        · intro h hh
          rcases List.mem_cons.mp (Lemmas.mem_of_mem_cap hh) with rfl | hh
          · rw [Lemmas.SPoly.eval_const]
            have := Int.tmod_lt_of_pos x hc0
            show x.tmod y ≤ y - 1
            omega
          · exact Int.le_trans (tmod_le x0) (hx.2.1 h hh)
      · by_cases hc1 : y = 0
        · subst hc1
          simp only [ibinCore, hb, hc0, ↓reduceIte] at hg ⊢
          refine ⟨hg, fun v hv => ?_⟩
          injection hv with hv
          subst hv
          simp only [IBin.eval, Int.tmod_zero]
          exact hx
        · simp only [ibinCore, hb, hc0, hc1, ↓reduceIte] at hg ⊢
          exact ⟨hg, fun v hv => by simp at hv⟩
  case min =>
    cases h1 : b.geq a
    · cases h2 : a.geq b
      · simp only [ibinCore, h1, h2, Bool.false_eq_true, ↓reduceIte] at hg ⊢
        have hz : (IBin.min.eval x y) = x ∨ (IBin.min.eval x y) = y := by
          simp only [IBin.eval]; split <;> simp
        have hlo := Lemmas.lowerOfBoth_sound ν pos epos hg (z := IBin.min.eval x y)
          (hz.elim (fun e => Or.inl (by rw [e]; exact hx.1)) (fun e => Or.inr (by rw [e]; exact hy.1)))
        refine ⟨Lemmas.lowerOfBoth_good_before ν pos epos hg, fun v hv => ?_⟩
        injection hv with hv
        subst hv
        refine Lemmas.holds_mk ν hlo fun h hh => ?_
        have hmx : IBin.min.eval x y ≤ x := by simp only [IBin.eval]; split <;> omega
        have hmy : IBin.min.eval x y ≤ y := by simp only [IBin.eval]; split <;> omega
        rcases Lemmas.mem_of_mem_uppersOfMin hh with hh | hh
        · exact Int.le_trans hmx (hx.2.1 h hh)
        · exact Int.le_trans hmy (hy.2.1 h hh)
      · simp only [ibinCore, h1, h2, Bool.false_eq_true, ↓reduceIte] at hg ⊢
        refine ⟨hg, fun v hv => ?_⟩
        injection hv with hv
        subst hv
        have := Lemmas.le_of_geq ν h2 hx hy
        have e : IBin.min.eval x y = y := by simp only [IBin.eval]; split <;> omega
        rw [e]
        exact Lemmas.holds_minOf ν hy hx this
    · simp only [ibinCore, h1, ↓reduceIte] at hg ⊢
      refine ⟨hg, fun v hv => ?_⟩
      injection hv with hv
      subst hv
      have := Lemmas.le_of_geq ν h1 hy hx
      have e : IBin.min.eval x y = x := by simp only [IBin.eval]; split <;> omega
      rw [e]
      exact Lemmas.holds_minOf ν hx hy this
  case max =>
    cases h1 : a.geq b
    · cases h2 : b.geq a
      · simp only [ibinCore, h1, h2, Bool.false_eq_true, ↓reduceIte] at hg ⊢
        rcases hu : upperOfMax a.hi b.hi s with ⟨_ | r, s'⟩
        · simp only [hu] at hg ⊢
          exact ⟨hg, fun v hv => by simp at hv⟩
        · simp only [hu] at hg ⊢
          have hr : (upperOfMax a.hi b.hi s).1 = some r := by rw [hu]
          have hg' : (upperOfMax a.hi b.hi s).2.Good ν pos epos := by rw [hu]; exact hg
          refine ⟨Lemmas.upperOfMax_good_before ν pos epos hg', fun v hv => ?_⟩
          injection hv with hv
          subst hv
          have hz : (IBin.max.eval x y) = x ∨ (IBin.max.eval x y) = y := by
            simp only [IBin.eval]; split <;> simp
          refine Lemmas.holds_mk ν (fun l hl => ?_) (Lemmas.upperOfMax_sound ν pos epos hr hg'
            (hz.elim (fun e => Or.inl (by rw [e]; exact hx.2.1)) (fun e => Or.inr (by rw [e]; exact hy.2.1))))
          have hmx : x ≤ IBin.max.eval x y := by simp only [IBin.eval]; split <;> omega
          have hmy : y ≤ IBin.max.eval x y := by simp only [IBin.eval]; split <;> omega
          rcases List.mem_append.mp (Lemmas.mem_of_mem_maxima (Lemmas.mem_of_mem_cap hl)) with hl | hl
          · exact Int.le_trans (hx.1 l hl) hmx
          · exact Int.le_trans (hy.1 l hl) hmy
      · simp only [ibinCore, h1, h2, Bool.false_eq_true, ↓reduceIte] at hg ⊢
        refine ⟨hg, fun v hv => ?_⟩
        injection hv with hv
        subst hv
        have := Lemmas.le_of_geq ν h2 hy hx
        have e : IBin.max.eval x y = y := by simp only [IBin.eval]; split <;> omega
        rw [e]
        exact Lemmas.holds_maxOf ν hy hx this
    · simp only [ibinCore, h1, ↓reduceIte] at hg ⊢
      refine ⟨hg, fun v hv => ?_⟩
      injection hv with hv
      subst hv
      have := Lemmas.le_of_geq ν h1 hx hy
      have e : IBin.max.eval x y = x := by simp only [IBin.eval]; split <;> omega
      rw [e]
      exact Lemmas.holds_maxOf ν hx hy this

/-- A good state after a binary operation is a good state before it. -/
theorem Lemmas.ibinCore_good_before (op : IBin) {a b : SV} {s : St} (hg : (ibinCore op a b s).2.Good ν pos epos) :
    s.Good ν pos epos := by
  cases op
  case add => exact hg
  case sub => exact hg
  case mul =>
    rcases ha : a.lit? with _ | c <;> rcases hb : b.lit? with _ | c' <;> simp only [ibinCore, ha, hb] at hg
    · exact Lemmas.good_of_need ν pos epos (Lemmas.good_of_need ν pos epos hg)
    · exact hg
    · exact hg
    · exact hg
  case div =>
    rcases hb : b.lit? with _ | c
    · rcases hbp : b.point? with _ | d <;> simp only [ibinCore, hb, hbp] at hg <;>
        exact Lemmas.good_of_need ν pos epos (Lemmas.good_of_need ν pos epos hg)
    · by_cases hc0 : 0 ≤ c
      · simp only [ibinCore, hb, hc0, ↓reduceIte] at hg
        exact Lemmas.good_of_need ν pos epos hg
      · simp only [ibinCore, hb, hc0, ↓reduceIte] at hg
        exact hg
  case mod =>
    rcases hb : b.lit? with _ | c
    · rcases hbp : b.point? with _ | d
      · simp only [ibinCore, hb, hbp] at hg
        exact Lemmas.good_of_need ν pos epos (Lemmas.good_of_need ν pos epos hg)
      · rcases hdl : d.launch with _ | _
        · simp only [ibinCore, hb, hbp, hdl, Bool.false_eq_true, ↓reduceIte] at hg
          exact Lemmas.good_of_need ν pos epos (Lemmas.good_of_need ν pos epos hg)
        · simp only [ibinCore, hb, hbp, hdl, ↓reduceIte] at hg
          exact Lemmas.good_of_need ν pos epos
            (Lemmas.good_of_need ν pos epos (Lemmas.good_of_need ν pos epos hg))
    · by_cases hc0 : 0 < c
      · simp only [ibinCore, hb, hc0, ↓reduceIte] at hg
        split at hg
        · exact Lemmas.good_of_need ν pos epos hg
        · exact hg
      · by_cases hc1 : c = 0
        · simp only [ibinCore, hb, hc1, ↓reduceIte] at hg
          exact hg
        · simp only [ibinCore, hb, hc0, hc1, ↓reduceIte] at hg
          exact hg
  case min =>
    cases h1 : b.geq a
    · cases h2 : a.geq b
      · simp only [ibinCore, h1, h2, Bool.false_eq_true, ↓reduceIte] at hg
        exact Lemmas.lowerOfBoth_good_before ν pos epos hg
      · simp only [ibinCore, h1, h2, Bool.false_eq_true, ↓reduceIte] at hg
        exact hg
    · simp only [ibinCore, h1, ↓reduceIte] at hg
      exact hg
  case max =>
    cases h1 : a.geq b
    · cases h2 : b.geq a
      · simp only [ibinCore, h1, h2, Bool.false_eq_true, ↓reduceIte] at hg
        rcases hu : upperOfMax a.hi b.hi s with ⟨_ | r, s'⟩
        · simp only [hu] at hg
          exact hg
        · simp only [hu] at hg
          exact Lemmas.upperOfMax_good_before ν pos epos (by rw [hu]; exact hg)
      · simp only [ibinCore, h1, h2, Bool.false_eq_true, ↓reduceIte] at hg
        exact hg
    · simp only [ibinCore, h1, ↓reduceIte] at hg
      exact hg

/-- The bounds of a value that are of bounded size describe it. -/
theorem Lemmas.holds_trim {v : SV} {x : Int} (h : v.Holds ν x) : v.trim.Holds ν x :=
  ⟨fun l hl => h.1 l (List.mem_filter.mp hl).1, fun u hu => h.2.1 u (List.mem_filter.mp hu).1,
    fun p hp => h.2.2 p (List.mem_filter.mp hp).1⟩

/-- **The bounds of a binary integer operation of bounded size hold of its value** (`ibin`, from
`Lemmas.ibinCore_sound`), when the state after it is good; and the state before it is good. -/
theorem Lemmas.ibin_sound (hν : Coh ν) (op : IBin) {a b : SV} {s : St} {x y : Int}
    (hg : (ibin op a b s).2.Good ν pos epos) (hx : a.Holds ν x) (hy : b.Holds ν y) :
    s.Good ν pos epos ∧ ∀ v, (ibin op a b s).1 = some v → v.Holds ν (op.eval x y) := by
  have h := Lemmas.ibinCore_sound ν pos epos hν op hg (Lemmas.holds_trim ν hx) (Lemmas.holds_trim ν hy)
  refine ⟨h.1, fun v hv => ?_⟩
  simp only [ibin, Option.map_eq_some_iff] at hv
  obtain ⟨w, hw, rfl⟩ := hv
  exact Lemmas.holds_trim ν (h.2 w hw)

/-- A good state after a binary operation is a good state before it. -/
theorem Lemmas.ibin_good_before (op : IBin) {a b : SV} {s : St} (hg : (ibin op a b s).2.Good ν pos epos) :
    s.Good ν pos epos :=
  Lemmas.ibinCore_good_before ν pos epos op hg

/-- The conditions kept by `pruneFwd` imply all of them. -/
theorem Lemmas.pruneFwd_sound (cs : List Cond) (h : ∀ c ∈ pruneFwd cs, c.holds ν pos epos = true) :
    ∀ c ∈ cs, c.holds ν pos epos = true := by
  have key : ∀ (cs kept : List Cond),
      (∀ c ∈ cs.foldl (fun kept c => if kept.any (fun d => c.impliedBy d) then kept else c :: kept) kept,
        c.holds ν pos epos = true) →
      (∀ c ∈ kept, c.holds ν pos epos = true) ∧ ∀ c ∈ cs, c.holds ν pos epos = true := by
    intro cs
    induction cs with
    | nil => intro kept h; exact ⟨h, fun _ h => by simp at h⟩
    | cons a cs ih =>
      intro kept h
      simp only [List.foldl_cons] at h
      split at h
      · rename_i ha
        obtain ⟨hk, hcs⟩ := ih kept h
        obtain ⟨d, hd, hda⟩ := List.any_eq_true.mp ha
        refine ⟨hk, fun c hc => ?_⟩
        rcases List.mem_cons.mp hc with rfl | hc
        · exact Lemmas.holds_of_impliedBy ν pos epos hda (hk d hd)
        · exact hcs c hc
      · obtain ⟨hk, hcs⟩ := ih (a :: kept) h
        refine ⟨fun c hc => hk c (List.mem_cons_of_mem _ hc), fun c hc => ?_⟩
        rcases List.mem_cons.mp hc with rfl | hc
        · exact hk _ (List.mem_cons_self ..)
        · exact hcs c hc
  exact (key cs [] (fun c hc => h c (by simpa [pruneFwd] using hc))).2

/-- **The conditions kept by `prune` imply all of them.** -/
theorem Lemmas.prune_sound (cs : List Cond) (h : ∀ c ∈ prune cs, c.holds ν pos epos = true) :
    ∀ c ∈ cs, c.holds ν pos epos = true := by
  refine Lemmas.pruneFwd_sound ν pos epos cs fun c hc => ?_
  have := Lemmas.pruneFwd_sound ν pos epos (pruneFwd cs).reverse (fun c hc => h c (by simpa [prune] using hc))
  exact this c (by simpa using hc)

/-- Where all of `cs` hold, so do the conditions `ds` that they imply evidently (`allImplied`). -/
theorem Lemmas.holds_of_allImplied {cs ds : List Cond} (h : allImplied ds cs = true)
    (hcs : ∀ c ∈ cs, c.holds ν pos epos = true) : ∀ d ∈ ds, d.holds ν pos epos = true := by
  intro d hd
  obtain ⟨c, hc, hdc⟩ := List.any_eq_true.mp (List.all_eq_true.mp h d hd)
  exact Lemmas.holds_of_impliedBy ν pos epos hdc (hcs c hc)

/-- The lists that `weakest` keeps are lists it was given. -/
theorem Lemmas.mem_of_mem_weakest {alts : List (List Cond)} {cs : List Cond} (h : cs ∈ weakest alts) : cs ∈ alts := by
  have key : ∀ (alts kept : List (List Cond)), cs ∈ alts.foldl (fun kept cs =>
      if kept.any (allImplied · cs) then kept else kept.filter (fun ds => !allImplied cs ds) ++ [cs]) kept →
      cs ∈ kept ∨ cs ∈ alts := by
    intro alts
    induction alts with
    | nil => intro kept h; exact Or.inl h
    | cons a alts ih =>
      intro kept h
      rcases ih _ h with h | h
      · beta_reduce at h
        split at h
        · exact Or.inl h
        · rcases List.mem_append.mp h with h | h
          · exact Or.inl (List.mem_filter.mp h).1
          · exact Or.inr (List.mem_cons.mpr (Or.inl (List.mem_singleton.mp h)))
      · exact Or.inr (List.mem_cons_of_mem _ h)
  exact (key alts [] h).resolve_left List.not_mem_nil

/-- **One of the lists that `weakest` keeps holds exactly when one of all does**: no launch is lost. -/
theorem Lemmas.weakest_holds_iff (alts : List (List Cond)) :
    (∃ cs ∈ weakest alts, ∀ c ∈ cs, c.holds ν pos epos = true) ↔ ∃ cs ∈ alts, ∀ c ∈ cs, c.holds ν pos epos = true := by
  refine ⟨fun ⟨cs, h, hh⟩ => ⟨cs, Lemmas.mem_of_mem_weakest h, hh⟩, fun ⟨cs, h, hh⟩ => ?_⟩
  have key : ∀ (alts kept : List (List Cond)),
      ((∃ cs ∈ kept, ∀ c ∈ cs, c.holds ν pos epos = true) ∨ ∃ cs ∈ alts, ∀ c ∈ cs, c.holds ν pos epos = true) →
      ∃ cs ∈ alts.foldl (fun kept cs =>
        if kept.any (allImplied · cs) then kept else kept.filter (fun ds => !allImplied cs ds) ++ [cs]) kept,
        ∀ c ∈ cs, c.holds ν pos epos = true := by
    intro alts
    induction alts with
    | nil => intro kept h; exact h.resolve_right (by simp)
    | cons a alts ih =>
      intro kept h
      -- the list `a` holds: a kept list does after its step
      have ha : (∀ c ∈ a, c.holds ν pos epos = true) → ∃ cs ∈ (if kept.any (allImplied · a) then kept else
          kept.filter (fun ds => !allImplied a ds) ++ [a]), ∀ c ∈ cs, c.holds ν pos epos = true := by
        intro ha
        split
        · rename_i hk
          obtain ⟨ds, hds, hi⟩ := List.any_eq_true.mp hk
          exact ⟨ds, hds, Lemmas.holds_of_allImplied ν pos epos hi ha⟩
        · exact ⟨a, by simp, ha⟩
      refine ih _ ?_
      rcases h with ⟨ds, hds, hh⟩ | ⟨ds, hds, hh⟩
      · by_cases hi : allImplied a ds = true
        · exact Or.inl (ha (Lemmas.holds_of_allImplied ν pos epos hi hh))
        · refine Or.inl ⟨ds, ?_, hh⟩
          beta_reduce
          split
          · exact hds
          · exact List.mem_append_left _ (List.mem_filter.mpr ⟨hds, by simpa using hi⟩)
      · rcases List.mem_cons.mp hds with rfl | hds
        · exact Or.inl (ha hh)
        · exact Or.inr ⟨ds, hds, hh⟩
  exact key alts [] (Or.inr ⟨cs, h, hh⟩)

/-! ### Keys and facts -/

section Keys

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig}

/-- The value of the expressions with a key, in a context and an environment: a local and a parameter by their
positions. -/
def IKey.eval (c : Ctx R S) {Γ : List Ty} (ρ : Env R Γ) : IKey → Int
  | .var i => ρ.intAt i
  | .param i => c.params.intAt i
  | .gid => (c.gid : Int)
  | .lit n => n
  | .neg a => -(a.eval c ρ)
  | .bin op a b => op.eval (a.eval c ρ) (b.eval c ρ)
  | .gaxis r k => ((axisIndex c.odims c.gid r k : Nat) : Int)
  | .odim k => ((c.odims.getD k 1 : Nat) : Int)
  | .len b => ((c.bufs.sizeAt b : Nat) : Int)
  | .dim b k => ((c.bufs.dimAt b k : Nat) : Int)

/-- The facts hold in the context `c` and the environment `ρ`: the bounds of every fact hold of the value of its
key. -/
def FactsOK (c : Ctx R S) {Γ : List Ty} (ρ : Env R Γ) (F : Facts) : Prop :=
  ∀ p ∈ F, p.2.Holds ν (p.1.eval c ρ)

/-- The key `k`, if there is one, has the value `x`. -/
def KeyOK (c : Ctx R S) {Γ : List Ty} (ρ : Env R Γ) (k : Option IKey) (x : Int) : Prop :=
  ∀ k', k = some k' → k'.eval c ρ = x

variable {c : Ctx R S} {Γ : List Ty} {ρ : Env R Γ}

/-- No fact holds everywhere. -/
theorem Lemmas.factsOK_nil : FactsOK ν c ρ [] := fun _ h => absurd h List.not_mem_nil

/-- Facts that hold, together. -/
theorem Lemmas.factsOK_append {F G : Facts} (hF : FactsOK ν c ρ F) (hG : FactsOK ν c ρ G) :
    FactsOK ν c ρ (F ++ G) := fun p hp => (List.mem_append.mp hp).elim (hF p) (hG p)

/-- The value of a key under one more local in front. -/
theorem Lemmas.eval_shift {σ : Ty} (x : σ.denote R) : ∀ k : IKey, k.shift.eval c (Γ := σ :: Γ) (x, ρ) = k.eval c ρ
  | .var i => by cases σ <;> rfl
  | .neg a => by simp only [IKey.shift, IKey.eval, Lemmas.eval_shift x a]
  | .bin op a b => by simp only [IKey.shift, IKey.eval, Lemmas.eval_shift x a, Lemmas.eval_shift x b]
  | .param _ | .gid | .lit _ | .gaxis _ _ | .odim _ | .len _ | .dim _ _ => rfl

/-- Facts hold under one more local in front. -/
theorem Lemmas.factsOK_shift {σ : Ty} (x : σ.denote R) {F : Facts} (hF : FactsOK ν c ρ F) :
    FactsOK ν c (Γ := σ :: Γ) (x, ρ) (shiftFacts F) := by
  intro p hp
  obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
  show q.2.Holds ν (q.1.shift.eval c (Γ := σ :: Γ) (x, ρ))
  rw [Lemmas.eval_shift]
  exact hF q hq

/-- A key with an added literal is the rest plus the literal. -/
theorem Lemmas.eval_peel {k k' : IKey} {n : Int} (h : k.peel = some (k', n)) : k.eval c ρ = k'.eval c ρ + n := by
  unfold IKey.peel at h
  split at h
  · simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    rfl
  · simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp only [IKey.eval, IBin.eval]
    omega
  · simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp only [IKey.eval, IBin.eval]
    omega
  · simp at h

/-- The bounds of a value, as facts of its key, hold. -/
theorem Lemmas.factsOK_factsOf {k : Option IKey} {v : SV} {x : Int} (hk : KeyOK c ρ k x) (hv : v.Holds ν x) :
    FactsOK ν c ρ (factsOf k v) := by
  cases k with
  | none => exact Lemmas.factsOK_nil ν
  | some k =>
    have hkx := hk k rfl
    intro p hp
    simp only [factsOf, List.mem_cons] at hp
    rcases hp with rfl | hp
    · show v.Holds ν (k.eval c ρ)
      rw [hkx]; exact hv
    · split at hp
      · rename_i k' n hpe
        simp only [List.mem_singleton] at hp
        subst hp
        have e := Lemmas.eval_peel (c := c) (ρ := ρ) hpe
        have : k'.eval c ρ = x + -n := by omega
        show (v.shift (-n)).Holds ν (k'.eval c ρ)
        rw [this]
        exact Lemmas.holds_shift ν (-n) hv
      · simp at hp

/-- The facts of `a + δ ≤ b` hold when it does. -/
theorem Lemmas.factsOK_leFacts {δ a b : Int} {ka kb : Option IKey} {va vb : Option SV} (h : a + δ ≤ b)
    (hka : KeyOK c ρ ka a) (hkb : KeyOK c ρ kb b) (hva : ∀ v, va = some v → v.Holds ν a)
    (hvb : ∀ v, vb = some v → v.Holds ν b) : FactsOK ν c ρ (leFacts δ ka kb va vb) := by
  refine Lemmas.factsOK_append ν ?_ ?_
  · cases vb with
    | none => exact Lemmas.factsOK_nil ν
    | some y =>
      dsimp only
      split
      · exact Lemmas.factsOK_nil ν
      · refine Lemmas.factsOK_factsOf ν hka (Lemmas.holds_mk ν (fun _ hl => absurd hl List.not_mem_nil) ?_)
        intro q hq
        obtain ⟨q', hq', rfl⟩ := List.mem_map.mp hq
        rw [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_const]
        have := (hvb y rfl).2.1 q' hq'
        omega
  · cases va with
    | none => exact Lemmas.factsOK_nil ν
    | some x =>
      dsimp only
      split
      · exact Lemmas.factsOK_nil ν
      · refine Lemmas.factsOK_factsOf ν hkb (Lemmas.holds_mk ν ?_ (fun _ hl => absurd hl List.not_mem_nil))
        intro q hq
        obtain ⟨q', hq', rfl⟩ := List.mem_map.mp hq
        rw [Lemmas.SPoly.eval_add, Lemmas.SPoly.eval_const]
        have := (hva x rfl).1 q' hq'
        omega

/-- **The facts of a comparison hold when it has the truth value they are for.** -/
theorem Lemmas.factsOK_cmpFacts {op : Cmp} {pol : Bool} {a b : Int} {ka kb : Option IKey} {va vb : Option SV}
    (h : op.evalInt a b = pol) (hka : KeyOK c ρ ka a) (hkb : KeyOK c ρ kb b)
    (hva : ∀ v, va = some v → v.Holds ν a) (hvb : ∀ v, vb = some v → v.Holds ν b) :
    FactsOK ν c ρ (cmpFacts op pol ka kb va vb) := by
  cases op <;> cases pol <;> simp only [cmpFacts, Cmp.evalInt, decide_eq_true_eq, decide_eq_false_iff_not,
    beq_iff_eq, bne_iff_ne, ne_eq, beq_eq_false_iff_ne, bne_eq_false_iff_eq] at h ⊢
  · exact Lemmas.factsOK_leFacts ν (by omega) hkb hka hvb hva
  · exact Lemmas.factsOK_leFacts ν (by omega) hka hkb hva hvb
  · exact Lemmas.factsOK_leFacts ν (by omega) hkb hka hvb hva
  · exact Lemmas.factsOK_leFacts ν (by omega) hka hkb hva hvb
  · exact Lemmas.factsOK_nil ν
  · exact Lemmas.factsOK_append ν (Lemmas.factsOK_leFacts ν (by omega) hka hkb hva hvb)
      (Lemmas.factsOK_leFacts ν (by omega) hkb hka hvb hva)
  · exact Lemmas.factsOK_append ν (Lemmas.factsOK_leFacts ν (by omega) hka hkb hva hvb)
      (Lemmas.factsOK_leFacts ν (by omega) hkb hka hvb hva)
  · exact Lemmas.factsOK_nil ν

/-- **Bounds with the facts about the expression in front still hold.** -/
theorem Lemmas.holds_tighten {F : Facts} {k : Option IKey} {r : Option SV} {x : Int} (hF : FactsOK ν c ρ F)
    (hk : KeyOK c ρ k x) (hr : ∀ v, r = some v → v.Holds ν x) : ∀ v, tighten F k r = some v → v.Holds ν x := by
  intro v hv
  cases k with
  | none => exact hr v hv
  | some k =>
    have hkx := hk k rfl
    simp only [tighten] at hv
    split at hv
    · exact hr v hv
    · simp only [Option.some.injEq] at hv
      have hfs : ∀ p ∈ F.filter (fun p => p.1 == k), p.2.Holds ν x := by
        intro p hp
        obtain ⟨hpF, hpk⟩ := List.mem_filter.mp hp
        have := hF p hpF
        rw [eq_of_beq hpk, hkx] at this
        exact this
      cases r with
      | none =>
        subst hv
        refine Lemmas.holds_mk ν ?_ ?_
        · intro l hl
          obtain ⟨p, hp, hlp⟩ := List.mem_flatMap.mp hl
          exact (hfs p hp).1 l hlp
        · intro h hh
          obtain ⟨p, hp, hhp⟩ := List.mem_flatMap.mp hh
          exact (hfs p hp).2.1 h hhp
      | some w =>
        subst hv
        have hw := hr w rfl
        refine ⟨?_, ?_, hw.2.2⟩
        · intro l hl
          rcases List.mem_append.mp hl with hl | hl
          · obtain ⟨p, hp, hlp⟩ := List.mem_flatMap.mp hl
            exact (hfs p hp).1 l hlp
          · exact hw.1 l hl
        · intro h hh
          rcases List.mem_append.mp hh with hh | hh
          · obtain ⟨p, hp, hhp⟩ := List.mem_flatMap.mp hh
            exact (hfs p hp).2.1 h hhp
          · exact hw.2.1 h hh

end Keys

/-! ### Environments -/

section Env

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- For an `int`: bounds, if any, hold of the value. -/
def SValOK : (τ : Ty) → Option SV → τ.denote R → Prop
  | .int, r, x => ∀ v, r = some v → v.Holds ν (x : Int)
  | .real, _, _ => True
  | .bool, _, _ => True
  | .arr _, _, _ => True
  | .uint _, _, _ => True
  | .iarr _, _, _ => True

/-- No bounds are always right. -/
theorem Lemmas.SValOK.none (τ : Ty) (x : τ.denote R) : SValOK ν τ none x := by
  cases τ <;> first | trivial | (intro v hv; cases hv)

/-- A value that holds makes every value hold whose bounds are among its bounds. -/
theorem Lemmas.holds_of_within {o n : SV} {x : Int} (h : o.within n = true) (hn : n.Holds ν x) : o.Holds ν x := by
  simp only [SV.within, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at h
  exact ⟨fun l hl => hn.1 l (h.1.1 l hl), fun u hu => hn.2.1 u (h.1.2 u hu), fun p hp => hn.2.2 p (h.2 p hp)⟩

/-- Bounds that are right make the bounds among them right. -/
theorem Lemmas.SValOK.within {τ : Ty} {o n : SV} {x : τ.denote R} (h : o.within n = true)
    (hn : SValOK ν τ (some n) x) : SValOK ν τ (some o) x := by
  cases τ with
  | int =>
    intro v hv
    simp only [Option.some.injEq] at hv
    subst hv
    exact Lemmas.holds_of_within ν h (hn n rfl)
  | real => trivial
  | bool => trivial
  | arr _ => trivial
  | uint _ => trivial
  | iarr _ => trivial

/-- The abstract environment describes the concrete one: `AbsEnv.EnvOK` (`Internal/AbsEnv.lean`, with the lemmas
`AbsEnv.Lemmas.EnvOK.get`, `cons`, `set`, `setNone`, …) for `SValOK`. -/
abbrev EnvOK (Γ : List Ty) (ρa : AEnv) (ρ : Env R Γ) : Prop := AbsEnv.EnvOK (SValOK ν (R := R)) Γ ρa ρ

/-- An environment that keeps every bound of `old` and is right makes `old` right. -/
theorem Lemmas.EnvOK.of_keeps : {Γ : List Ty} → (new old : AEnv) → (ρ : Env R Γ) → keeps new old = true →
    EnvOK ν Γ new ρ → EnvOK ν Γ old ρ
  | [], _, _, _, _, _ => trivial
  | _ :: _, _, [], ρ, _, _ => AbsEnv.Lemmas.EnvOK.nil ρ
  | σ :: _, [], o :: os, ρ, hk, h => by
    simp only [keeps, Bool.and_eq_true] at hk
    refine ⟨fun r hr => ?_, Lemmas.EnvOK.of_keeps [] os ρ.2 hk.2 h.2⟩
    simp only [List.head?_cons, Option.some.injEq] at hr
    subst hr
    cases o with
    | none => exact Lemmas.SValOK.none ν σ ρ.1
    | some v => simp at hk
  | σ :: _, n :: ns, o :: os, ρ, hk, h => by
    simp only [keeps, Bool.and_eq_true] at hk
    refine ⟨fun r hr => ?_, Lemmas.EnvOK.of_keeps ns os ρ.2 hk.2 h.2⟩
    simp only [List.head?_cons, Option.some.injEq] at hr
    subst hr
    cases o with
    | none => exact Lemmas.SValOK.none ν σ ρ.1
    | some ov =>
      cases n with
      | none => simp at hk
      | some nv => exact Lemmas.SValOK.within ν hk.1 (h.1 _ (by simp))

end Env

end InBounds

end NumLean.KernelLang
