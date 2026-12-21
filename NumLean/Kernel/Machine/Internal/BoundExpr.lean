/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Machine.Internal.BoundValues
public import NumLean.Kernel.Machine.CallsPre

/-!
# Soundness of the bound of a kernel: expressions

In the namespace `Bound.Lemmas`, for `Bound.exprBound` (`Machine/Bound.lean`):

* `Bound.CtxOK ν c cx`: the numbers of the context `cx` are within what the symbols `c` of the analysis stand for;
* `expr_sound`: the accumulator grows along an expression, and when the accumulator after it is good the value on
  the machine (`Expr.evalW`) is the value (`Expr.eval`), and the returned bound describes it;
* `expr_le`: the accumulator grows, with no hypothesis.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Bound

variable (ν : Atom → Nat)

/-- The numbers of the work item are within what the symbols of the analysis stand for. -/
structure CtxOK {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [Zero R] {S : Sig} (c : Launch)
    (cx : Ctx R S) : Prop where
  gid : BV.Mem ν (cx.gid : Int) c.gid
  gaxis : ∀ r k : Nat, BV.Mem ν ((axisIndex cx.odims cx.gid r k : Nat) : Int) (c.gaxis r k)
  size : ∀ {τ : Ty} (b : Var S.bufs τ), BV.Mem ν ((cx.bufs.get b).size : Int) (c.size b.idx)
  dims : ∀ {τ : Ty} (b : Var S.bufs τ) (k : Nat),
    BV.Mem ν (((cx.bufs.get b).dims.getD k 1 : Nat) : Int) (c.dim b.idx k)
  odims : ∀ k : Nat, BV.Mem ν ((cx.odims.getD k 1 : Nat) : Int) (c.odim k)
  eload : ∀ (b : Var S.bufs .int) (v : BV), c.erange b.idx = some v →
    ∀ k : Int, BV.Mem ν ((cx.bufs.get b).read k : Int) v
  param : ∀ (x : Var S.params .int) (v : BV), c.iparams.getD x.idx none = some v → BV.Mem ν (cx.params.get x : Int) v

section Expr

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} (c : Launch)
  (cx : Ctx R S) (hc : CtxOK ν c cx) (nrm : Int → Int) (M : Nat) (hn : ∀ x : Int, x.natAbs ≤ M → nrm x = x)

include hn in
/-- A value described by a bound of value at most `M` is its own machine integer. -/
theorem Lemmas.nrm_eq_of_mem {x : Int} {v : BV} (hx : BV.Mem ν x v) (h : v.p.eval ν ≤ M) : nrm x = x :=
  hn x (Nat.le_trans hx.1 h)

/-- The fold over the arguments of a call or the components of a vector: the accumulator grows, and when the last
one is good every argument has its exact machine value. -/
theorem Lemmas.fold_sound {Γ : List Ty} {n : Nat} {τs : Fin n → Ty} (ρa : AEnv) (ρ : Env R Γ)
    (xs : (j : Fin n) → Expr S Γ (τs j))
    (ih : ∀ (j : Fin n) (acc : Acc), acc.le ν (exprBound c ρa (xs j) acc).2 ∧
      (Good ν M (exprBound c ρa (xs j) acc).2 → (xs j).CallsPre cx ρ →
        (xs j).evalW nrm cx ρ = (xs j).eval cx ρ)) :
    ∀ (l : List (Fin n)) (acc : Acc),
      acc.le ν (l.foldl (fun acc j => (exprBound c ρa (xs j) acc).2) acc) ∧
      (Good ν M (l.foldl (fun acc j => (exprBound c ρa (xs j) acc).2) acc) → (∀ j, (xs j).CallsPre cx ρ) →
        ∀ j ∈ l, (xs j).evalW nrm cx ρ = (xs j).eval cx ρ) := by
  intro l
  induction l with
  | nil => intro acc; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ j hj => by simp at hj⟩
  | cons j l ihl =>
    intro acc
    rw [List.foldl_cons]
    have h1 := ih j acc
    have h2 := ihl (exprBound c ρa (xs j) acc).2
    refine ⟨Lemmas.Acc.le_trans ν h1.1 h2.1, fun g hp j' hj' => ?_⟩
    rcases List.mem_cons.mp hj' with rfl | hj'
    · exact h1.2 (Lemmas.Good.of_le ν g h2.1) (hp _)
    · exact h2.2 g hp j' hj'

omit [ROps R] in
/-- A described value is in the literal interval of its bound, as the range rule of a primitive asks. -/
theorem Lemmas.inR_of_valOK {τ : Ty} {r : Option BV} {x : τ.denote R} (h : ValOK ν τ r x) :
    Range.InR τ (r.bind (·.lit)) x := by
  rcases r with _ | v
  · exact Range.Lemmas.InR.none _ _
  · rcases hl : v.lit with _ | i
    · simp only [Option.bind_some, hl]; exact Range.Lemmas.InR.none _ _
    · simp only [Option.bind_some, hl]
      cases τ with
      | int => exact (h v rfl).2.2.2 i hl
      | iarr s => exact fun k => (h v rfl k).2.2.2 i hl
      | real => trivial
      | bool => trivial
      | arr n => trivial
      | uint b => trivial

omit [ROps R] in
/-- A value of the type `τ` in an interval (all its components, for a small array) is described by the interval. -/
theorem Lemmas.valOK_ofItv {τ : Ty} {i : Range.Itv} {x : τ.denote R} (h : Range.InR τ (some i) x) :
    ValOK ν τ (some (.ofItv i)) x := by
  cases τ with
  | int => intro v hv; simp only [Option.some.injEq] at hv; exact hv ▸ Lemmas.mem_ofItv ν h
  | iarr s => intro v hv k; simp only [Option.some.injEq] at hv; exact hv ▸ Lemmas.mem_ofItv ν (h k)
  | real => trivial
  | bool => trivial
  | arr n => trivial
  | uint b => trivial

omit [ROps R] in
/-- A value whose integers (`Ty.HasInt`) are all described by a bound is described by it. -/
theorem Lemmas.valOK_of_hasInt {τ : Ty} {b : BV} {x : τ.denote R} (h : ∀ y, τ.HasInt x y → BV.Mem ν y b) :
    ValOK ν τ (some b) x := by
  cases τ with
  | int => intro v hv; cases hv; exact h x rfl
  | iarr s => intro v hv k; cases hv; exact h _ ⟨k, rfl⟩
  | real => trivial
  | bool => trivial
  | arr n => trivial
  | uint b => trivial

omit [ROps R] in
/-- The integers of a described value are described by its bound. -/
theorem Lemmas.mem_of_hasInt {τ : Ty} {b : BV} {x : τ.denote R} (h : ValOK ν τ (some b) x) {y : Int}
    (hy : τ.HasInt x y) : BV.Mem ν y b := by
  cases τ with
  | int => cases hy; exact h b rfl
  | iarr s => obtain ⟨k, rfl⟩ := hy; exact h b rfl k
  | real => exact hy.elim
  | bool => exact hy.elim
  | arr n => exact hy.elim
  | uint b => exact hy.elim

/-- The join of bounds of a list of arguments, from no argument: none once one has no bound. -/
theorem Lemmas.foldl_join_none {n : Nat} (rs : Fin n → Option BV) :
    ∀ js : List (Fin n), js.foldl (fun acc j => lift2 BV.join acc (rs j)) none = none
  | [] => rfl
  | j :: js => by rw [List.foldl_cons]; exact Lemmas.foldl_join_none rs js

/-- The join of the bounds `rs j` of the arguments `js`, from `a`: it describes what `a` and every `rs j` describe. -/
theorem Lemmas.mem_foldl_join {n : Nat} (rs : Fin n → Option BV) :
    ∀ (js : List (Fin n)) (a b : BV), js.foldl (fun acc j => lift2 BV.join acc (rs j)) (some a) = some b →
      (∀ y, BV.Mem ν y a → BV.Mem ν y b) ∧ ∀ j ∈ js, ∃ bj, rs j = some bj ∧ ∀ y, BV.Mem ν y bj → BV.Mem ν y b
  | [], a, b, h => by
    simp only [List.foldl_nil, Option.some.injEq] at h
    subst h
    exact ⟨fun _ h => h, by simp⟩
  | j :: js, a, b, h => by
    rw [List.foldl_cons] at h
    rcases hj : rs j with _ | bj
    · rw [hj] at h
      rw [show lift2 BV.join (some a) none = none from rfl, Lemmas.foldl_join_none] at h
      cases h
    · rw [hj] at h
      obtain ⟨h1, h2⟩ := Lemmas.mem_foldl_join rs js (a.join bj) b h
      refine ⟨fun y hy => h1 y (Lemmas.mem_join_left ν hy), fun j' hj' => ?_⟩
      rcases List.mem_cons.mp hj' with rfl | hj'
      · exact ⟨bj, hj, fun y hy => h1 y (Lemmas.mem_join_right ν hy)⟩
      · exact h2 j' hj'

/-- **The bound of the result of a primitive describes it**, when the bounds of the arguments describe them: the
range rule of the primitive is sound (`Prim.range_sound`) under its precondition. -/
theorem Lemmas.callBound_sound {args : List Ty} {ret : Ty} (f : Prim args ret) (rs : Fin args.length → Option BV)
    (v : (i : Fin args.length) → (args.get i).denote R) (h : ∀ i, ValOK ν (args.get i) (rs i) (v i))
    (hp : f.Pre (Env.ofFn args v)) :
    ValOK ν ret (callBound f rs) (f.spec (Env.ofFn args v)) := by
  unfold callBound
  split
  · rename_i i hi
    have hs := f.range_sound (R := R) v (fun i => (rs i).bind (·.lit)) (fun j => Lemmas.inR_of_valOK ν (h j)) hp
    rw [hi] at hs
    exact Lemmas.valOK_ofItv ν hs
  · split
    · rename_i i hi
      have hs := f.range_sound (R := R) v (fun _ => none) (fun j => Range.Lemmas.InR.none _ _) hp
      rw [hi] at hs
      exact Lemmas.valOK_ofItv ν hs
    · rcases hpk : f.picks with _ | js
      · exact Lemmas.ValOK.none ν _ _
      · simp only [Option.bind_some]
        rcases hf : js.foldl (fun acc j => lift2 BV.join acc (rs j)) (some (.ofItv (.point 0))) with _ | b
        · exact Lemmas.ValOK.none ν _ _
        · obtain ⟨h0, hj⟩ := Lemmas.mem_foldl_join ν rs js _ b hf
          refine Lemmas.valOK_of_hasInt ν fun y hy => ?_
          rcases f.picks_sound js hpk v hp y hy with rfl | ⟨j, hjm, hyj⟩
          · exact h0 0 (Lemmas.mem_ofItv ν (Range.Lemmas.Itv.mem_point 0))
          · obtain ⟨bj, hbj, hm⟩ := hj j hjm
            have hv := h j
            rw [hbj] at hv
            exact hm y (Lemmas.mem_of_hasInt ν hv hyj)

/-- The fold over the arguments of a primitive that keeps their bounds: the accumulator grows, and when the last
one is good every argument has its exact machine value and is described by its bound. -/
theorem Lemmas.foldArgs_sound {Γ : List Ty} {n : Nat} {τs : Fin n → Ty} (ρa : AEnv) (ρ : Env R Γ)
    (xs : (j : Fin n) → Expr S Γ (τs j))
    (ih : ∀ (j : Fin n) (acc : Acc), acc.le ν (exprBound c ρa (xs j) acc).2 ∧
      (Good ν M (exprBound c ρa (xs j) acc).2 → (xs j).CallsPre cx ρ → (xs j).evalW nrm cx ρ = (xs j).eval cx ρ ∧
        ValOK ν (τs j) (exprBound c ρa (xs j) acc).1 ((xs j).eval cx ρ))) :
    ∀ (l : List (Fin n)) (F : Fin n → Option BV) (acc : Acc),
      acc.le ν (l.foldl (fun (s : (Fin n → Option BV) × Acc) j =>
        ((fun i => if i = j then (exprBound c ρa (xs j) s.2).1 else s.1 i), (exprBound c ρa (xs j) s.2).2)) (F, acc)).2 ∧
      (Good ν M (l.foldl (fun (s : (Fin n → Option BV) × Acc) j =>
        ((fun i => if i = j then (exprBound c ρa (xs j) s.2).1 else s.1 i), (exprBound c ρa (xs j) s.2).2)) (F, acc)).2 →
        (∀ j, (xs j).CallsPre cx ρ) → (∀ i, ValOK ν (τs i) (F i) ((xs i).eval cx ρ)) →
        (∀ j ∈ l, (xs j).evalW nrm cx ρ = (xs j).eval cx ρ) ∧
        ∀ i, ValOK ν (τs i) ((l.foldl (fun (s : (Fin n → Option BV) × Acc) j =>
          ((fun i => if i = j then (exprBound c ρa (xs j) s.2).1 else s.1 i), (exprBound c ρa (xs j) s.2).2)) (F, acc)).1 i)
          ((xs i).eval cx ρ)) := by
  intro l
  induction l with
  | nil => intro F acc; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ hF => ⟨fun j hj => by simp at hj, hF⟩⟩
  | cons j l ihl =>
    intro F acc
    rw [List.foldl_cons]
    have h1 := ih j acc
    have h2 := ihl (fun i => if i = j then (exprBound c ρa (xs j) acc).1 else F i) (exprBound c ρa (xs j) acc).2
    refine ⟨Lemmas.Acc.le_trans ν h1.1 h2.1, fun g hp hF => ?_⟩
    have hj := h1.2 (Lemmas.Good.of_le ν g h2.1) (hp j)
    have h3 := h2.2 g hp (fun i => by
      by_cases e : i = j
      · subst e; simpa using hj.2
      · simpa [e] using hF i)
    refine ⟨fun j' hj' => ?_, h3.2⟩
    rcases List.mem_cons.mp hj' with rfl | hj'
    · exact hj.1
    · exact h3.1 j' hj'

include hc hn in
/-- **Soundness for expressions.** The accumulator grows; and when the accumulator after the expression is good
and every call of the expression satisfies its precondition, the machine value is the exact value, and a returned
bound of an `int` describes it. -/
theorem Lemmas.expr_sound {Γ : List Ty} (ρa : AEnv) (ρ : Env R Γ) (hρ : EnvOK ν Γ ρa ρ) {τ : Ty} (e : Expr S Γ τ) :
    ∀ acc : Acc, acc.le ν (exprBound c ρa e acc).2 ∧
      (Good ν M (exprBound c ρa e acc).2 → e.CallsPre cx ρ →
        e.evalW nrm cx ρ = e.eval cx ρ ∧ ValOK ν τ (exprBound c ρa e acc).1 (e.eval cx ρ)) := by
  induction e with
  | @var τ v =>
    intro acc
    cases τ with
    | int =>
      simp only [exprBound, note, Expr.evalW, Expr.eval]
      exact ⟨Lemmas.Acc.le_note ν _ _, fun _ _ => ⟨trivial, fun w hw => AbsEnv.Lemmas.EnvOK.get v ρa ρ hρ w hw w rfl⟩⟩
    | real => simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
    | bool => simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
    | arr n => simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
    | uint b => simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
    | iarr s =>
      simp only [exprBound, note, Expr.evalW, Expr.eval]
      exact ⟨Lemmas.Acc.le_note ν _ _, fun _ _ => ⟨trivial, fun w hw => AbsEnv.Lemmas.EnvOK.get v ρa ρ hρ w hw w rfl⟩⟩
  | @param τ v =>
    intro acc
    cases τ with
    | int =>
      simp only [exprBound, note, Expr.evalW, Expr.eval]
      refine ⟨Lemmas.Acc.le_note ν _ _, fun g _ => ?_⟩
      obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
      have hm := hc.param v w hw
      exact ⟨Lemmas.nrm_eq_of_mem ν nrm M hn hm hM, fun w' hw' => hc.param v w' hw'⟩
    | real => simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
    | bool => simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
    | arr n => simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
    | uint b => simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
    | iarr s =>
      simp only [exprBound, note, Expr.evalW, Expr.eval]
      exact ⟨Lemmas.Acc.le_note ν _ _, fun _ _ => ⟨trivial, fun w hw => absurd hw (by simp)⟩⟩
  | gid =>
    intro acc
    simp only [exprBound, note, Expr.evalW, Expr.eval]
    refine ⟨Lemmas.Acc.le_note ν _ _, fun g _ => ?_⟩
    obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
    simp only [Option.some.injEq] at hw
    subst hw
    have hm : BV.Mem ν (cx.gid : Int) c.gid := hc.gid
    exact ⟨Lemmas.nrm_eq_of_mem ν nrm M hn hm hM, fun w' hw' => by simp only [Option.some.injEq] at hw'; exact hw' ▸ hm⟩
  | len b =>
    intro acc
    simp only [exprBound, note, Expr.evalW, Expr.eval]
    refine ⟨Lemmas.Acc.le_note ν _ _, fun g _ => ?_⟩
    obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
    simp only [Option.some.injEq] at hw
    subst hw
    have hm := hc.size b
    exact ⟨Lemmas.nrm_eq_of_mem ν nrm M hn hm hM, fun w' hw' => by simp only [Option.some.injEq] at hw'; exact hw' ▸ hm⟩
  | dim b k =>
    intro acc
    simp only [exprBound, note, Expr.evalW, Expr.eval]
    refine ⟨Lemmas.Acc.le_note ν _ _, fun g _ => ?_⟩
    obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
    simp only [Option.some.injEq] at hw
    subst hw
    have hm := hc.dims b k
    exact ⟨Lemmas.nrm_eq_of_mem ν nrm M hn hm hM, fun w' hw' => by simp only [Option.some.injEq] at hw'; exact hw' ▸ hm⟩
  | odim k =>
    intro acc
    simp only [exprBound, note, Expr.evalW, Expr.eval]
    refine ⟨Lemmas.Acc.le_note ν _ _, fun g _ => ?_⟩
    obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
    simp only [Option.some.injEq] at hw
    subst hw
    have hm := hc.odims k
    exact ⟨Lemmas.nrm_eq_of_mem ν nrm M hn hm hM, fun w' hw' => by simp only [Option.some.injEq] at hw'; exact hw' ▸ hm⟩
  | gaxis r k =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    refine ⟨Lemmas.Acc.le_note ν _ _, fun g _ => ?_⟩
    obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
    simp only [Option.some.injEq] at hw
    subst hw
    have hm : BV.Mem ν ((axisIndex cx.odims cx.gid r k : Nat) : Int) (c.gaxis r k) := hc.gaxis r k
    refine ⟨hn _ ?_, fun w' hw' => by simp only [Option.some.injEq] at hw'; exact hw' ▸ hm⟩
    have h1 : (c.gaxis r k).p.eval ν ≤ M := Nat.le_trans (Lemmas.Poly.le_eval_cmax_right ν _ _) hM
    exact Nat.le_trans hm.1 h1
  | @load τ b i ih =>
    intro acc
    have hidx := ih acc
    -- the common part: the index is exact and the size is its own machine integer
    have key : Good ν M (((exprBound c ρa i acc).2).note (some (c.size b.idx))) → i.CallsPre cx ρ →
        Expr.evalW nrm cx ρ (.load b i) = Expr.eval cx ρ (.load b i) := by
      intro g hp
      obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
      simp only [Option.some.injEq] at hw
      subst hw
      have hs : nrm ((cx.bufs.get b).size : Int) = (cx.bufs.get b).size :=
        Lemmas.nrm_eq_of_mem ν nrm M hn (hc.size b) hM
      have he := (hidx.2 (Lemmas.Good.of_le ν g (Lemmas.Acc.le_note ν _ _)) hp).1
      simp only [Expr.evalW, Expr.eval, he, BufView.readW, BufView.read, hs]
      congr 1
      apply propext
      constructor <;> rintro ⟨h0, hlt⟩ <;> exact ⟨h0, by omega⟩
    cases τ with
    | int =>
      simp only [exprBound, note]
      refine ⟨Lemmas.Acc.le_trans ν hidx.1 (Lemmas.Acc.le_trans ν (Lemmas.Acc.le_note ν _ _) (Lemmas.Acc.le_note ν _ _)),
        fun g hp => ⟨key (Lemmas.Good.of_le ν g (Lemmas.Acc.le_note ν _ _)) hp, fun w hw => ?_⟩⟩
      exact hc.eload b w hw _
    | real => simp only [exprBound]; exact ⟨Lemmas.Acc.le_trans ν hidx.1 (Lemmas.Acc.le_note ν _ _), fun g hp => ⟨key g hp, trivial⟩⟩
    | bool => simp only [exprBound]; exact ⟨Lemmas.Acc.le_trans ν hidx.1 (Lemmas.Acc.le_note ν _ _), fun g hp => ⟨key g hp, trivial⟩⟩
    | arr n => simp only [exprBound]; exact ⟨Lemmas.Acc.le_trans ν hidx.1 (Lemmas.Acc.le_note ν _ _), fun g hp => ⟨key g hp, trivial⟩⟩
    | uint b => simp only [exprBound]; exact ⟨Lemmas.Acc.le_trans ν hidx.1 (Lemmas.Acc.le_note ν _ _), fun g hp => ⟨key g hp, trivial⟩⟩
    | iarr s =>
      simp only [exprBound, note]
      refine ⟨Lemmas.Acc.le_trans ν hidx.1 (Lemmas.Acc.le_note ν _ _), fun g _ => ?_⟩
      obtain ⟨w, hw, _⟩ := Lemmas.Good.of_note ν g
      exact absurd hw (by simp)
  | loadv b n i ih =>
    intro acc
    have hidx := ih acc
    simp only [exprBound]
    refine ⟨Lemmas.Acc.le_trans ν hidx.1 (Lemmas.Acc.le_trans ν (Lemmas.Acc.le_note ν _ _) (Lemmas.Acc.le_note ν _ _)),
      fun g hp => ⟨?_, trivial⟩⟩
    obtain ⟨ws, hws, hMs⟩ := Lemmas.Good.of_note ν g
    simp only [Option.some.injEq] at hws
    subst hws
    have hs : nrm ((cx.bufs.get b).size : Int) = (cx.bufs.get b).size :=
      Lemmas.nrm_eq_of_mem ν nrm M hn (hc.size b) hMs
    have g1 := Lemmas.Good.of_le ν g (Lemmas.Acc.le_note ν _ _)
    obtain ⟨J, hJ, hMJ⟩ := Lemmas.Good.of_note ν g1
    obtain ⟨he, hv⟩ := hidx.2 (Lemmas.Good.of_le ν g1 (Lemmas.Acc.le_note ν _ _)) hp
    cases ht : (exprBound c ρa i acc).1 with
    | none => rw [ht] at hJ; simp at hJ
    | some t =>
      rw [ht] at hJ
      simp only [Option.map_some, Option.some.injEq] at hJ
      subst hJ
      have hmt := hv t ht
      simp only [BV.ofPoly, Lemmas.Poly.eval_add, Lemmas.Poly.eval_mul, Lemmas.Poly.eval_const] at hMJ
      simp only [Expr.evalW, Expr.eval, he]
      congr 1
      funext k
      have hk : k.val < n := k.isLt
      have hbase : ((n : Int) * Expr.eval cx ρ i).natAbs ≤ n * t.p.eval ν := by
        rw [Int.natAbs_mul, Int.natAbs_natCast]; exact Nat.mul_le_mul_left _ hmt.1
      have e0 : nrm ((n : Int) * Expr.eval cx ρ i) = (n : Int) * Expr.eval cx ρ i := hn _ (by omega)
      have e1 : nrm ((n : Int) * Expr.eval cx ρ i + (k.val : Int)) = (n : Int) * Expr.eval cx ρ i + (k.val : Int) := by
        refine hn _ ?_
        have := Int.natAbs_add_le ((n : Int) * Expr.eval cx ρ i) (k.val : Int)
        rw [Int.natAbs_natCast] at this
        omega
      rw [e0, e1]
      simp only [BufView.readW, BufView.read, hs]
      congr 1
      apply propext
      constructor <;> rintro ⟨h0, hlt⟩ <;> exact ⟨h0, by omega⟩
  | litInt n =>
    intro acc
    simp only [exprBound, note, Expr.evalW, Expr.eval]
    refine ⟨Lemmas.Acc.le_note ν _ _, fun g _ => ?_⟩
    obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
    simp only [Option.some.injEq] at hw
    subst hw
    have hm : BV.Mem ν n (.ofItv (.point n)) := Lemmas.mem_ofItv ν (Range.Lemmas.Itv.mem_point n)
    exact ⟨Lemmas.nrm_eq_of_mem ν nrm M hn hm hM, fun w' hw' => by simp only [Option.some.injEq] at hw'; exact hw' ▸ hm⟩
  | litNat n => intro acc; simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
  | litSci m s e => intro acc; simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
  | litBool b => intro acc; simp only [exprBound, Expr.evalW, Expr.eval]; exact ⟨Lemmas.Acc.le_refl ν _, fun _ _ => ⟨trivial, trivial⟩⟩
  | runa op a iha =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    exact ⟨ha.1, fun g hp => ⟨by rw [(ha.2 g hp).1], trivial⟩⟩
  | rbin op a b iha ihb =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    have hb := ihb (exprBound c ρa a acc).2
    exact ⟨Lemmas.Acc.le_trans ν ha.1 hb.1, fun g hp => ⟨by rw [(ha.2 (Lemmas.Good.of_le ν g hb.1) hp.1).1, (hb.2 g hp.2).1], trivial⟩⟩
  | ineg a iha =>
    intro acc
    simp only [exprBound, note, Expr.evalW, Expr.eval]
    have ha := iha acc
    refine ⟨Lemmas.Acc.le_trans ν ha.1 (Lemmas.Acc.le_note ν _ _), fun g hp => ?_⟩
    obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
    obtain ⟨hea, hva⟩ := ha.2 (Lemmas.Good.of_le ν g (Lemmas.Acc.le_note ν _ _)) hp
    rcases hr : (exprBound c ρa a acc).1 with _ | va
    · rw [hr] at hw; simp at hw
    · rw [hr] at hw
      simp only [Option.map_some, Option.some.injEq] at hw
      subst hw
      have hm := Lemmas.mem_neg ν (hva va hr)
      rw [hea]
      exact ⟨Lemmas.nrm_eq_of_mem ν nrm M hn hm hM, fun w' hw' => by
        simp only [Option.map_some, Option.some.injEq] at hw'; exact hw' ▸ hm⟩
  | ibin op a b iha ihb =>
    intro acc
    simp only [exprBound, note, Expr.evalW, Expr.eval]
    have ha := iha acc
    have hb := ihb (exprBound c ρa a acc).2
    refine ⟨Lemmas.Acc.le_trans ν (Lemmas.Acc.le_trans ν ha.1 hb.1) (Lemmas.Acc.le_note ν _ _), fun g hp => ?_⟩
    obtain ⟨w, hw, hM⟩ := Lemmas.Good.of_note ν g
    have gb := Lemmas.Good.of_le ν g (Lemmas.Acc.le_note ν _ _)
    obtain ⟨hea, hva⟩ := ha.2 (Lemmas.Good.of_le ν gb hb.1) hp.1
    obtain ⟨heb, hvb⟩ := hb.2 gb hp.2
    cases hra : (exprBound c ρa a acc).1 with
    | none => rw [hra] at hw; simp at hw
    | some va =>
      cases hrb : (exprBound c ρa b (exprBound c ρa a acc).2).1 with
      | none => rw [hra, hrb] at hw; simp at hw
      | some vb =>
        rw [hra, hrb] at hw
        simp only [Option.bind_some] at hw
        obtain rfl := Lemmas.eq_ibin_of_ibinS hw
        have hm := Lemmas.mem_ibin ν op (hva va hra) (hvb vb hrb)
        rw [hea, heb]
        refine ⟨Lemmas.nrm_eq_of_mem ν nrm M hn hm hM, fun w' hw' => ?_⟩
        simp only [Option.bind_some] at hw'
        exact (Option.some.inj (hw'.symm.trans hw)) ▸ hm
  | rcmp op a b iha ihb =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    have hb := ihb (exprBound c ρa a acc).2
    exact ⟨Lemmas.Acc.le_trans ν ha.1 hb.1, fun g hp => ⟨by rw [(ha.2 (Lemmas.Good.of_le ν g hb.1) hp.1).1, (hb.2 g hp.2).1], trivial⟩⟩
  | icmp op a b iha ihb =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    have hb := ihb (exprBound c ρa a acc).2
    exact ⟨Lemmas.Acc.le_trans ν ha.1 hb.1, fun g hp => ⟨by rw [(ha.2 (Lemmas.Good.of_le ν g hb.1) hp.1).1, (hb.2 g hp.2).1], trivial⟩⟩
  | not a iha =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    exact ⟨ha.1, fun g hp => ⟨by rw [(ha.2 g hp).1], trivial⟩⟩
  | and a b iha ihb =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    have hb := ihb (exprBound c ρa a acc).2
    exact ⟨Lemmas.Acc.le_trans ν ha.1 hb.1, fun g hp => ⟨by rw [(ha.2 (Lemmas.Good.of_le ν g hb.1) hp.1).1, (hb.2 g hp.2).1], trivial⟩⟩
  | or a b iha ihb =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    have hb := ihb (exprBound c ρa a acc).2
    exact ⟨Lemmas.Acc.le_trans ν ha.1 hb.1, fun g hp => ⟨by rw [(ha.2 (Lemmas.Good.of_le ν g hb.1) hp.1).1, (hb.2 g hp.2).1], trivial⟩⟩
  | @select τ k a b ihk iha ihb =>
    intro acc
    have hk := ihk acc
    have ha := iha (exprBound c ρa k acc).2
    have hb := ihb (exprBound c ρa a (exprBound c ρa k acc).2).2
    have hle : acc.le ν (exprBound c ρa b (exprBound c ρa a (exprBound c ρa k acc).2).2).2 :=
      Lemmas.Acc.le_trans ν (Lemmas.Acc.le_trans ν hk.1 ha.1) hb.1
    have heq : Good ν M (exprBound c ρa b (exprBound c ρa a (exprBound c ρa k acc).2).2).2 →
        (Expr.select k a b).CallsPre cx ρ →
        Expr.evalW nrm cx ρ (.select k a b) = Expr.eval cx ρ (.select k a b) := by
      intro g hp
      have ga := Lemmas.Good.of_le ν g hb.1
      simp only [Expr.evalW, Expr.eval, (hk.2 (Lemmas.Good.of_le ν ga ha.1) hp.1).1, (ha.2 ga hp.2.1).1,
        (hb.2 g hp.2.2).1]
    cases τ with
    | int =>
      simp only [exprBound, note]
      refine ⟨Lemmas.Acc.le_trans ν hle (Lemmas.Acc.le_note ν _ _), fun g hp => ?_⟩
      have gb := Lemmas.Good.of_le ν g (Lemmas.Acc.le_note ν _ _)
      refine ⟨heq gb hp, fun w hw => ?_⟩
      have hva := (ha.2 (Lemmas.Good.of_le ν gb hb.1) hp.2.1).2
      have hvb := (hb.2 gb hp.2.2).2
      cases hra : (exprBound c ρa a (exprBound c ρa k acc).2).1 with
      | none => rw [hra] at hw; simp [lift2] at hw
      | some va =>
        cases hrb : (exprBound c ρa b (exprBound c ρa a (exprBound c ρa k acc).2).2).1 with
        | none => rw [hra, hrb] at hw; simp [lift2] at hw
        | some vb =>
          rw [hra, hrb] at hw
          simp only [lift2, Option.some.injEq] at hw
          subst hw
          simp only [Expr.eval]
          cases Expr.eval cx ρ k
          · exact Lemmas.mem_join_right ν (hvb vb hrb)
          · exact Lemmas.mem_join_left ν (hva va hra)
    | real => simp only [exprBound]; exact ⟨hle, fun g hp => ⟨heq g hp, trivial⟩⟩
    | bool => simp only [exprBound]; exact ⟨hle, fun g hp => ⟨heq g hp, trivial⟩⟩
    | arr n => simp only [exprBound]; exact ⟨hle, fun g hp => ⟨heq g hp, trivial⟩⟩
    | uint b => simp only [exprBound]; exact ⟨hle, fun g hp => ⟨heq g hp, trivial⟩⟩
    | iarr s =>
      simp only [exprBound, note]
      refine ⟨Lemmas.Acc.le_trans ν hle (Lemmas.Acc.le_note ν _ _), fun g hp => ?_⟩
      have gb := Lemmas.Good.of_le ν g (Lemmas.Acc.le_note ν _ _)
      refine ⟨heq gb hp, fun w hw kk => ?_⟩
      have hva := (ha.2 (Lemmas.Good.of_le ν gb hb.1) hp.2.1).2
      have hvb := (hb.2 gb hp.2.2).2
      cases hra : (exprBound c ρa a (exprBound c ρa k acc).2).1 with
      | none => rw [hra] at hw; simp [lift2] at hw
      | some va =>
        cases hrb : (exprBound c ρa b (exprBound c ρa a (exprBound c ρa k acc).2).2).1 with
        | none => rw [hra, hrb] at hw; simp [lift2] at hw
        | some vb =>
          rw [hra, hrb] at hw
          simp only [lift2, Option.some.injEq] at hw
          subst hw
          simp only [Expr.eval]
          cases Expr.eval cx ρ k
          · exact Lemmas.mem_join_right ν (hvb vb hrb kk)
          · exact Lemmas.mem_join_left ν (hva va hra kk)
  | toReal a iha =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    exact ⟨ha.1, fun g hp => ⟨by rw [(ha.2 g hp).1], trivial⟩⟩
  | vofFn f ih =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have hf := Lemmas.fold_sound ν c cx nrm M ρa ρ f
      (fun j acc => ⟨(ih j acc).1, fun g hp => ((ih j acc).2 g hp).1⟩) (List.finRange _) acc
    refine ⟨hf.1, fun g hp => ⟨?_, trivial⟩⟩
    congr 1
    funext j
    exact hf.2 g hp j (List.mem_finRange j)
  | @call args ret f xs ih =>
    intro acc
    have hf := Lemmas.fold_sound ν c cx nrm M ρa ρ xs
      (fun j acc => ⟨(ih j acc).1, fun g hp => ((ih j acc).2 g hp).1⟩) (List.finRange _) acc
    have heq : Good ν M ((List.finRange _).foldl (fun acc j => (exprBound c ρa (xs j) acc).2) acc) →
        (Expr.call f xs).CallsPre cx ρ → Expr.evalW nrm cx ρ (.call f xs) = Expr.eval cx ρ (.call f xs) := by
      intro g hp
      simp only [Expr.evalW, Expr.eval]
      congr 2
      funext j
      exact hf.2 g hp.1 j (List.mem_finRange j)
    -- with the bounds of the arguments: the range rule of the primitive
    have hfa := Lemmas.foldArgs_sound ν c cx nrm M ρa ρ xs ih (List.finRange _) (fun _ => none) acc
    have hint : Good ν M ((foldArgs (fun j acc => exprBound c ρa (xs j) acc) (List.finRange _) acc).2.note
          (callBound f (foldArgs (fun j acc => exprBound c ρa (xs j) acc) (List.finRange _) acc).1)) →
        (Expr.call f xs).CallsPre cx ρ → Expr.evalW nrm cx ρ (.call f xs) = Expr.eval cx ρ (.call f xs) ∧
          ValOK ν ret (callBound f (foldArgs (fun j acc => exprBound c ρa (xs j) acc) (List.finRange _) acc).1)
            (Expr.eval cx ρ (.call f xs)) := by
      intro g hp
      have g' := Lemmas.Good.of_le ν g (Lemmas.Acc.le_note ν _ _)
      obtain ⟨he, hv⟩ := hfa.2 g' hp.1 (fun i => Lemmas.ValOK.none ν _ _)
      refine ⟨?_, Lemmas.callBound_sound ν f _ (fun j => (xs j).eval cx ρ) hv hp.2⟩
      simp only [Expr.evalW, Expr.eval]
      congr 2
      funext j
      exact he j (List.mem_finRange j)
    cases ret with
    | int =>
      simp only [exprBound, note]
      exact ⟨Lemmas.Acc.le_trans ν hfa.1 (Lemmas.Acc.le_note ν _ _), hint⟩
    | iarr s =>
      simp only [exprBound, note]
      exact ⟨Lemmas.Acc.le_trans ν hfa.1 (Lemmas.Acc.le_note ν _ _), hint⟩
    | real => simp only [exprBound]; exact ⟨hf.1, fun g hp => ⟨heq g hp, trivial⟩⟩
    | bool => simp only [exprBound]; exact ⟨hf.1, fun g hp => ⟨heq g hp, trivial⟩⟩
    | arr n => simp only [exprBound]; exact ⟨hf.1, fun g hp => ⟨heq g hp, trivial⟩⟩
    | uint b => simp only [exprBound]; exact ⟨hf.1, fun g hp => ⟨heq g hp, trivial⟩⟩
  | vconst a iha =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    exact ⟨ha.1, fun g hp => ⟨by rw [(ha.2 g hp).1], trivial⟩⟩
  | vuna op a iha =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    exact ⟨ha.1, fun g hp => ⟨by rw [(ha.2 g hp).1], trivial⟩⟩
  | vbin op a b iha ihb =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    have hb := ihb (exprBound c ρa a acc).2
    exact ⟨Lemmas.Acc.le_trans ν ha.1 hb.1, fun g hp => ⟨by rw [(ha.2 (Lemmas.Good.of_le ν g hb.1) hp.1).1, (hb.2 g hp.2).1], trivial⟩⟩
  | comp a k iha ihk =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    have hk := ihk (exprBound c ρa a acc).2
    exact ⟨Lemmas.Acc.le_trans ν ha.1 hk.1, fun g hp => ⟨by rw [(ha.2 (Lemmas.Good.of_le ν g hk.1) hp.1).1, (hk.2 g hp.2).1], trivial⟩⟩
  | dot a b iha ihb =>
    intro acc
    simp only [exprBound, Expr.evalW, Expr.eval]
    have ha := iha acc
    have hb := ihb (exprBound c ρa a acc).2
    exact ⟨Lemmas.Acc.le_trans ν ha.1 hb.1, fun g hp => ⟨by rw [(ha.2 (Lemmas.Good.of_le ν g hb.1) hp.1).1, (hb.2 g hp.2).1], trivial⟩⟩

end Expr

/-! ### The accumulator only grows -/

section Le

variable {S : Sig} (c : Launch)

/-- The accumulator only grows along the fold over the arguments of a call or the components of a vector. -/
theorem Lemmas.fold_le {Γ : List Ty} {n : Nat} {τs : Fin n → Ty} (ρa : AEnv) (f : (j : Fin n) → Expr S Γ (τs j))
    (ih : ∀ (j : Fin n) (acc : Acc), acc.le ν (exprBound c ρa (f j) acc).2) :
    ∀ (l : List (Fin n)) (acc : Acc), acc.le ν (l.foldl (fun acc j => (exprBound c ρa (f j) acc).2) acc) := by
  intro l
  induction l with
  | nil => intro acc; exact Lemmas.Acc.le_refl ν _
  | cons a l ihl => intro acc; exact Lemmas.Acc.le_trans ν (ih a acc) (ihl _)

/-- The accumulator only grows along the fold over the arguments of a primitive that keeps their bounds. -/
theorem Lemmas.foldArgs_le {Γ : List Ty} {n : Nat} {τs : Fin n → Ty} (ρa : AEnv) (f : (j : Fin n) → Expr S Γ (τs j))
    (ih : ∀ (j : Fin n) (acc : Acc), acc.le ν (exprBound c ρa (f j) acc).2) :
    ∀ (l : List (Fin n)) (F : Fin n → Option BV) (acc : Acc),
      acc.le ν (l.foldl (fun (s : (Fin n → Option BV) × Acc) j =>
        ((fun i => if i = j then (exprBound c ρa (f j) s.2).1 else s.1 i), (exprBound c ρa (f j) s.2).2)) (F, acc)).2 := by
  intro l
  induction l with
  | nil => intro F acc; exact Lemmas.Acc.le_refl ν _
  | cons a l ihl => intro F acc; exact Lemmas.Acc.le_trans ν (ih a acc) (ihl _ _)

/-- The accumulator only grows along an expression. -/
theorem Lemmas.expr_le {Γ : List Ty} (ρa : AEnv) {τ : Ty} (e : Expr S Γ τ) :
    ∀ acc : Acc, acc.le ν (exprBound c ρa e acc).2 := by
  induction e with
  | @var τ v => intro acc; cases τ <;> simp only [exprBound, note] <;> first | exact Lemmas.Acc.le_refl ν _ | exact Lemmas.Acc.le_note ν _ _
  | @param τ v => intro acc; cases τ <;> simp only [exprBound, note] <;> first | exact Lemmas.Acc.le_refl ν _ | exact Lemmas.Acc.le_note ν _ _
  | gid => intro acc; exact Lemmas.Acc.le_note ν _ _
  | len b => intro acc; exact Lemmas.Acc.le_note ν _ _
  | dim b k => intro acc; exact Lemmas.Acc.le_note ν _ _
  | odim k => intro acc; exact Lemmas.Acc.le_note ν _ _
  | gaxis r k => intro acc; exact Lemmas.Acc.le_note ν _ _
  | loadv b n i ih =>
    intro acc
    exact Lemmas.Acc.le_trans ν (ih acc) (Lemmas.Acc.le_trans ν (Lemmas.Acc.le_note ν _ _) (Lemmas.Acc.le_note ν _ _))
  | @load τ b i ih =>
    intro acc
    cases τ <;> simp only [exprBound, note] <;>
      first
        | exact Lemmas.Acc.le_trans ν (ih acc) (Lemmas.Acc.le_note ν _ _)
        | exact Lemmas.Acc.le_trans ν (ih acc) (Lemmas.Acc.le_trans ν (Lemmas.Acc.le_note ν _ _) (Lemmas.Acc.le_note ν _ _))
  | litInt n => intro acc; exact Lemmas.Acc.le_note ν _ _
  | litNat n => intro acc; exact Lemmas.Acc.le_refl ν _
  | litSci m s e => intro acc; exact Lemmas.Acc.le_refl ν _
  | litBool b => intro acc; exact Lemmas.Acc.le_refl ν _
  | runa op a iha => intro acc; exact iha acc
  | rbin op a b iha ihb => intro acc; exact Lemmas.Acc.le_trans ν (iha acc) (ihb _)
  | ineg a iha => intro acc; exact Lemmas.Acc.le_trans ν (iha acc) (Lemmas.Acc.le_note ν _ _)
  | ibin op a b iha ihb => intro acc; exact Lemmas.Acc.le_trans ν (Lemmas.Acc.le_trans ν (iha acc) (ihb _)) (Lemmas.Acc.le_note ν _ _)
  | rcmp op a b iha ihb => intro acc; exact Lemmas.Acc.le_trans ν (iha acc) (ihb _)
  | icmp op a b iha ihb => intro acc; exact Lemmas.Acc.le_trans ν (iha acc) (ihb _)
  | not a iha => intro acc; exact iha acc
  | and a b iha ihb => intro acc; exact Lemmas.Acc.le_trans ν (iha acc) (ihb _)
  | or a b iha ihb => intro acc; exact Lemmas.Acc.le_trans ν (iha acc) (ihb _)
  | @select τ k a b ihk iha ihb =>
    intro acc
    cases τ <;> simp only [exprBound, note] <;>
      first
      | exact Lemmas.Acc.le_trans ν (Lemmas.Acc.le_trans ν (Lemmas.Acc.le_trans ν (ihk acc) (iha _)) (ihb _)) (Lemmas.Acc.le_note ν _ _)
      | exact Lemmas.Acc.le_trans ν (Lemmas.Acc.le_trans ν (ihk acc) (iha _)) (ihb _)
  | toReal a iha => intro acc; exact iha acc
  | vofFn f ih => intro acc; exact Lemmas.fold_le ν c ρa f ih _ acc
  | @call args ret f xs ih =>
    intro acc
    cases ret <;> simp only [exprBound, note] <;>
      first
        | exact Lemmas.fold_le ν c ρa xs ih _ acc
        | exact Lemmas.Acc.le_trans ν (Lemmas.foldArgs_le ν c ρa xs ih _ _ acc) (Lemmas.Acc.le_note ν _ _)
  | vconst a iha => intro acc; exact iha acc
  | vuna op a iha => intro acc; exact iha acc
  | vbin op a b iha ihb => intro acc; exact Lemmas.Acc.le_trans ν (iha acc) (ihb _)
  | comp a k iha ihk => intro acc; exact Lemmas.Acc.le_trans ν (iha acc) (ihk _)
  | dot a b iha ihb => intro acc; exact Lemmas.Acc.le_trans ν (iha acc) (ihb _)

end Le

end Bound

end NumLean.KernelLang
