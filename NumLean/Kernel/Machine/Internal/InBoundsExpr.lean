/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Machine.Internal.InBoundsLocals
public import NumLean.Kernel.Machine.CallsPre

/-!
# Soundness of the conditions of a launch: expressions

The walk over an expression (`InBounds.exprSV`, `Machine/InBounds.lean`) is sound: when the state after it is good
(`InBounds.St.Good`: every load had bounds, every condition holds in the launch), the facts it was given hold,
the bounds of the locals hold and the symbolic atoms of the locals are their values (`InBounds.LocOK`), then every
load that the evaluation performs is inside its buffer (`Expr.GLoads`, with lazy guards or without, as the walk
was run), and what the walk returns holds of the value: the bounds of an `int`, the facts of a condition for the
truth value it has (`InBounds.ValOK`).

* `InBounds.CtxOK`: the numbers `ν` are the numbers of the context of the work item;
* `InBounds.Lemmas.expr_good_before`: a good state after an expression is a good state before it;
* `InBounds.Lemmas.expr_sound`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace InBounds

open NumLean.KernelLang.Bound (Atom Mono Poly)

variable (ν : Atom → Nat) (pos epos : Nat → Bool)

/-- The bounds of `AV.ofSV`. -/
@[simp] theorem Lemmas.sv?_ofSV (r : Option SV) : (AV.ofSV r).sv? = r := by
  cases r <;> rfl

section Walk

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig}

/-- **The numbers `ν` are the numbers of the context of the work item**: the group is one of `ν .groups`, its
index along an axis is below the number of the axis and is the symbolic atom of the axis, the sizes and the
extents are those of the buffers and of the launch, the first parameters have the bounds `cx.pe`, an `int`
parameter of the launch that the launch found non-negative is its magnitude, the elements of a buffer of integers
that the launch found non-negative are between `0` and the magnitude of the launch, and the atoms of products and
quotients are the products and the quotients (`InBounds.Coh`). -/
structure CtxOK (cx : Cx) (c : Ctx R S) : Prop where
  gid : c.gid < ν .groups
  size : ∀ {τ : Ty} (b : Var S.bufs τ), (cx.size b.idx).eval ν = ((c.bufs.get b).size : Nat)
  dim : ∀ {τ : Ty} (b : Var S.bufs τ) (k : Nat), (cx.dim b.idx k).eval ν = ((c.bufs.get b).dims.getD k 1 : Nat)
  odim : ∀ k : Nat, ν (.gdim k) = c.odims.getD k 1
  axis0 : ∀ r : Nat, axisIndex c.odims c.gid r 0 < ν (.gaxis0 r)
  axis : ∀ r k : Nat, k ≠ 0 → axisIndex c.odims c.gid r k < ν (.gdim k)
  lead : ∀ x : Var S.params .int, x.idx < cx.pe.length → ∀ v, cx.pe.getD x.idx none = some v →
    v.Holds ν (c.params.get x : Int)
  param : ∀ x : Var S.params .int, cx.pe.length ≤ x.idx → pos (x.idx - cx.pe.length) = true →
    (c.params.get x : Int) = (ν (.param (x.idx - cx.pe.length)) : Nat)
  eload : ∀ b : Var S.bufs .int, cx.ns ≤ b.idx → epos (b.idx - cx.ns) = true → ∀ k : Int,
    0 ≤ ((c.bufs.get b).read k : Int) ∧ ((c.bufs.get b).read k : Int) ≤ (ν (.erange (b.idx - cx.ns)) : Nat)
  gix : ∀ r k : Nat, ν (.gix r k) = axisIndex c.odims c.gid r k
  coh : Coh ν

/-- What the walk returns holds of the value: the bounds of an `int`, and for a condition the facts of the truth
value it has. -/
def ValOK (c : Ctx R S) {Γ : List Ty} (ρ : Env R Γ) : (τ : Ty) → AV → τ.denote R → Prop
  | .int, r, x => ∀ v, r.sv? = some v → v.Holds ν (x : Int)
  | .bool, r, x => ((x : Bool) = true → FactsOK ν c ρ r.tt) ∧ ((x : Bool) = false → FactsOK ν c ρ r.ff)
  | .real, _, _ => True
  | .arr _, _, _ => True
  | .uint _, _, _ => True
  | .iarr _, _, _ => True

variable (cx : Cx) (c : Ctx R S)

omit [ROps R] in
/-- Nothing returned is always right. -/
theorem Lemmas.ValOK.none {Γ : List Ty} (ρ : Env R Γ) (τ : Ty) (x : τ.denote R) : ValOK ν c ρ τ .none x := by
  cases τ with
  | int => intro v hv; cases hv
  | bool => exact ⟨fun _ => Lemmas.factsOK_nil ν, fun _ => Lemmas.factsOK_nil ν⟩
  | real => trivial
  | arr _ => trivial
  | uint _ => trivial
  | iarr _ => trivial

omit [ROps R] in
/-- The bounds of what is returned hold. -/
theorem Lemmas.ValOK.sv {Γ : List Ty} {ρ : Env R Γ} {τ : Ty} {r : AV} {x : τ.denote R} (h : ValOK ν c ρ τ r x) :
    SValOK ν τ r.sv? x := by
  cases τ with
  | int => exact h
  | bool => trivial
  | real => trivial
  | arr _ => trivial
  | uint _ => trivial
  | iarr _ => trivial

/-- The value of an expression with a key is the value of the key. -/
theorem Lemmas.key?_heq {Γ : List Ty} (ρ : Env R Γ) {τ : Ty} (e : Expr S Γ τ) :
    ∀ k : IKey, e.key? = some k → HEq (e.eval c ρ) (k.eval c ρ) := by
  induction e with
  | @var τ v =>
    intro k hk
    cases τ <;> simp only [Expr.key?, Option.some.injEq, reduceCtorEq] at hk
    subst hk
    exact heq_of_eq (Env.Lemmas.intAt_idx v ρ).symm
  | @param τ v =>
    intro k hk
    cases τ <;> simp only [Expr.key?, Option.some.injEq, reduceCtorEq] at hk
    subst hk
    exact heq_of_eq (Env.Lemmas.intAt_idx v c.params).symm
  | gid => intro k hk; simp only [Expr.key?, Option.some.injEq] at hk; subst hk; exact HEq.rfl
  | litInt n => intro k hk; simp only [Expr.key?, Option.some.injEq] at hk; subst hk; exact HEq.rfl
  | ineg a ih =>
    intro k hk
    simp only [Expr.key?, Option.map_eq_some_iff] at hk
    obtain ⟨ka, hka, rfl⟩ := hk
    have := eq_of_heq (ih ka hka)
    exact heq_of_eq (congrArg (fun z : Int => -z) this)
  | ibin op a b iha ihb =>
    intro k hk
    cases ha : a.key? with
    | none => simp [Expr.key?, ha] at hk
    | some ka =>
      cases hb : b.key? with
      | none => simp [Expr.key?, ha, hb] at hk
      | some kb =>
        simp only [Expr.key?, ha, hb, Option.some.injEq] at hk
        subst hk
        have e1 := eq_of_heq (iha ka ha)
        have e2 := eq_of_heq (ihb kb hb)
        show HEq (op.eval (a.eval c ρ) (b.eval c ρ)) (op.eval (ka.eval c ρ) (kb.eval c ρ))
        rw [e1, e2]
  | gaxis r k => intro k' hk; simp only [Expr.key?, Option.some.injEq] at hk; subst hk; exact HEq.rfl
  | odim k => intro k' hk; simp only [Expr.key?, Option.some.injEq] at hk; subst hk; exact HEq.rfl
  | len b =>
    intro k hk; simp only [Expr.key?, Option.some.injEq] at hk; subst hk
    show HEq (((c.bufs.get b).size : Nat) : Int) (((c.bufs.sizeAt b.idx : Nat)) : Int)
    rw [Bufs.Lemmas.sizeAt_idx]
  | dim b a =>
    intro k hk; simp only [Expr.key?, Option.some.injEq] at hk; subst hk
    show HEq (((c.bufs.get b).dims.getD a 1 : Nat) : Int) (((c.bufs.dimAt b.idx a : Nat)) : Int)
    rw [Bufs.Lemmas.dimAt_idx]
  | load _ _ | loadv _ _ _ | litNat _ | litSci _ _ _ | litBool _ | runa _ _ | rbin _ _ _ | rcmp _ _ _ | icmp _ _ _
  | not _ | and _ _ | or _ _ | select _ _ _ | toReal _ | vofFn _ | vconst _ | vuna _ _ | vbin _ _ _ | comp _ _
  | call _ _ | dot _ _ =>
    intro k hk; simp [Expr.key?] at hk

/-- The key of an integer expression, if it has one, has its value. -/
theorem Lemmas.keyOK {Γ : List Ty} (ρ : Env R Γ) (e : Expr S Γ .int) : KeyOK c ρ e.key? (e.eval c ρ) :=
  fun k hk => (eq_of_heq (Lemmas.key?_heq c ρ e k hk)).symm

/-- Bounds of an expression with the facts about it in front still hold. -/
theorem Lemmas.holds_tightenE {Γ : List Ty} {ρ : Env R Γ} {F : Facts} (e : Expr S Γ .int) {r : Option SV}
    (hF : FactsOK ν c ρ F) (hr : ∀ v, r = some v → v.Holds ν (e.eval c ρ)) :
    ∀ v, tightenE F e r = some v → v.Holds ν (e.eval c ρ) := by
  intro v hv
  unfold tightenE at hv
  split at hv
  · exact hr v hv
  · exact Lemmas.holds_tighten ν hF (Lemmas.keyOK c ρ e) hr v hv

omit [ROps R] in
/-- The facts a guarded expression may use hold, when the facts of its guard hold if evaluation is lazy. -/
theorem Lemmas.factsOK_guard {Γ : List Ty} {ρ : Env R Γ} {G F : Facts} (hG : cx.lz = true → FactsOK ν c ρ G)
    (hF : FactsOK ν c ρ F) : FactsOK ν c ρ (cx.guard G F) := by
  unfold Cx.guard
  split
  · rename_i h; exact Lemmas.factsOK_append ν (hG h) hF
  · exact hF

omit [ROps R] in
/-- The bounds of a local with its symbolic atom in front hold of its value. -/
theorem Lemmas.holds_symVar {Γ : List Ty} (v : Var Γ .int) (ρ : Env R Γ) (hloc : LocOK ν Γ ρ) {r : Option SV}
    (hr : ∀ w, r = some w → w.Holds ν (ρ.get v : Int)) :
    ∀ w, symVar (Γ.length - 1 - v.idx) r = some w → w.Holds ν (ρ.get v : Int) := by
  intro w hw
  cases r with
  | none => simp [symVar] at hw
  | some u =>
    have hu := hr u rfl
    simp only [symVar] at hw
    split at hw
    · rename_i hnn
      injection hw with hw
      subst hw
      obtain ⟨p, hp, hp0⟩ := List.any_eq_true.mp hnn
      have x0 : 0 ≤ (ρ.get v : Int) := Int.le_trans (Lemmas.SPoly.nonneg_sound ν p hp0) (hu.1 p hp)
      have hlt := Lemmas.idx_lt v
      have e : (SPoly.atom (.loc (Γ.length - 1 - v.idx))).eval ν = (ρ.get v : Int) := by
        rw [Lemmas.SPoly.eval_atom, hloc _ (by omega), show Γ.length - 1 - (Γ.length - 1 - v.idx) = v.idx by omega,
          Env.Lemmas.intAt_idx]
        exact Int.toNat_of_nonneg x0
      refine ⟨fun l hl => ?_, fun h hh => ?_, hu.2.2⟩
      · rcases List.mem_cons.mp hl with rfl | hl
        · rw [e]
        · exact hu.1 l hl
      · rcases List.mem_cons.mp hh with rfl | hh
        · rw [e]
        · exact hu.2.1 h hh
    · injection hw with hw
      subst hw
      exact hu

/-- A load is inside its buffer when the conditions asked for it hold. -/
theorem Lemmas.checkLoad_sound {size : SPoly} {n m : Nat} (hsz : size.eval ν = (m : Nat)) {r : Option SV} {s : St}
    {x : Int} (hr : ∀ v, r = some v → v.Holds ν x) {quot : Bool} (g : (checkLoad size n r s quot).Good ν pos epos) :
    0 ≤ x ∧ (n : Int) * x + (n : Int) ≤ (m : Int) := by
  unfold checkLoad at g
  cases r with
  | none => exact absurd g.1 (by simp [St.fail])
  | some v =>
    simp only at g
    have hx := hr v rfl
    have g1 := Lemmas.need_good ν pos epos g
    have x0 := Lemmas.nonneg_of_need ν pos epos g1.1 hx
    obtain ⟨p, hp, hp0⟩ := g1.2
    refine ⟨x0, ?_⟩
    rcases List.mem_append.mp (Lemmas.mem_of_mem_uniq hp) with hp | hp
    case inr =>
      split at hp
      case isFalse => exact absurd hp List.not_mem_nil
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
      obtain ⟨h0, h1⟩ := hx.2.2 q (List.mem_filter.mp hq).1
      simp only [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_add, Lemmas.SPoly.eval_mul, Lemmas.SPoly.eval_const, hsz] at hp0
      generalize q.1.eval ν = d at *
      have h2 := Int.mul_le_mul_of_nonneg_left h1 (show (0 : Int) ≤ n by omega)
      have h3 : d * ((n : Int) * x + n) < d * ((m : Int) + 1) := by
        have e : d * ((n : Int) * x + n) = n * (d * x) + d * n := by ring
        rw [e, Int.mul_add d, Int.mul_one]
        omega
      have h4 := Int.lt_of_mul_lt_mul_left h3 h0
      omega
    rcases List.mem_append.mp hp with hp | hp
    · obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
      obtain ⟨hq1, hq2⟩ := List.mem_filter.mp hq
      have hqn : q.1 = SPoly.const n := by simpa using hq2
      have := (hx.2.2 q hq1).2
      rw [hqn, Lemmas.SPoly.eval_const] at this
      rw [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_const, hsz] at hp0
      omega
    · obtain ⟨h, hh, rfl⟩ := List.mem_map.mp hp
      rw [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_mul, Lemmas.SPoly.eval_const, hsz] at hp0
      have hxh := hx.2.1 h hh
      have : (n : Int) * x ≤ (n : Int) * h.eval ν := Int.mul_le_mul_of_nonneg_left hxh (by omega)
      omega

/-- A good state after the conditions of a load is a good state before. -/
theorem Lemmas.checkLoad_good_before {size : SPoly} {n : Nat} {r : Option SV} {s : St}
    {quot : Bool} (g : (checkLoad size n r s quot).Good ν pos epos) : s.Good ν pos epos := by
  unfold checkLoad at g
  cases r with
  | none => exact absurd g.1 (by simp [St.fail])
  | some v => exact Lemmas.good_of_need ν pos epos (Lemmas.good_of_need ν pos epos g)

/-- A store is inside its buffer when the conditions asked for it hold. -/
theorem Lemmas.checkStore_sound {size : SPoly} {r : Option SV} {s : St}
    {x : Int} (hr : ∀ v, r = some v → v.Holds ν x) (g : (checkStore size r s).Good ν pos epos) :
    0 ≤ x ∧ x < size.eval ν := by
  unfold checkStore at g
  cases r with
  | none => exact absurd g.1 (by simp [St.fail])
  | some v =>
    simp only at g
    have hx := hr v rfl
    have g1 := Lemmas.need_good ν pos epos g
    have x0 := Lemmas.nonneg_of_need ν pos epos g1.1 hx
    obtain ⟨p, hp, hp0⟩ := g1.2
    obtain ⟨h, hh, rfl⟩ := List.mem_map.mp hp
    rw [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_const] at hp0
    have hxh := hx.2.1 h hh
    exact ⟨x0, by omega⟩

/-- A good state after the conditions of a store is a good state before. -/
theorem Lemmas.checkStore_good_before {size : SPoly} {r : Option SV} {s : St}
    (g : (checkStore size r s).Good ν pos epos) : s.Good ν pos epos := by
  unfold checkStore at g
  cases r with
  | none => exact absurd g.1 (by simp [St.fail])
  | some v => exact Lemmas.good_of_need ν pos epos (Lemmas.good_of_need ν pos epos g)

/-! ### A good state after is a good state before -/

/-- The fold over the arguments of a call or the components of a vector: a good state after is one before. -/
theorem Lemmas.fold_good_before {Γ : List Ty} {n : Nat} {τs : Fin n → Ty} (ρa : AEnv) (F : Facts)
    (xs : (j : Fin n) → Expr S Γ (τs j))
    (ih : ∀ (j : Fin n) (s : St), ((exprSV cx ρa (xs j) F s).2).Good ν pos epos → s.Good ν pos epos) :
    ∀ (l : List (Fin n)) (s : St), (l.foldl (fun s j => (exprSV cx ρa (xs j) F s).2) s).Good ν pos epos →
      s.Good ν pos epos := by
  intro l
  induction l with
  | nil => intro s g; exact g
  | cons j l ihl => intro s g; rw [List.foldl_cons] at g; exact ih j s (ihl _ g)

/-- **A good state after an expression is a good state before it.** -/
theorem Lemmas.expr_good_before {Γ : List Ty} (ρa : AEnv) {τ : Ty} (e : Expr S Γ τ) :
    ∀ (F : Facts) (s : St), ((exprSV cx ρa e F s).2).Good ν pos epos → s.Good ν pos epos := by
  induction e with
  | @var τ v => intro F s g; cases τ <;> simp only [exprSV] at g <;> exact g
  | @param τ v =>
    intro F s g
    cases τ with
    | int =>
      simp only [exprSV] at g
      split at g
      · exact g
      · exact (Lemmas.ask_good ν pos epos g).1
    | real => simp only [exprSV] at g; exact g
    | bool => simp only [exprSV] at g; exact g
    | arr n => simp only [exprSV] at g; exact g
    | uint b => simp only [exprSV] at g; exact g
    | iarr sh => simp only [exprSV] at g; exact g
  | gid => intro F s g; simp only [exprSV] at g; exact g
  | len b => intro F s g; simp only [exprSV] at g; exact g
  | dim b k => intro F s g; simp only [exprSV] at g; exact g
  | odim k => intro F s g; simp only [exprSV] at g; exact g
  | gaxis r k => intro F s g; simp only [exprSV] at g; exact g
  | @load τ b i ih =>
    intro F s g
    cases τ with
    | int =>
      simp only [exprSV] at g
      split at g
      · exact ih F s (Lemmas.checkLoad_good_before ν pos epos (Lemmas.ask_good ν pos epos g).1)
      · exact ih F s (Lemmas.checkLoad_good_before ν pos epos g)
    | real => simp only [exprSV] at g; exact ih F s (Lemmas.checkLoad_good_before ν pos epos g)
    | bool => simp only [exprSV] at g; exact ih F s (Lemmas.checkLoad_good_before ν pos epos g)
    | arr n => simp only [exprSV] at g; exact ih F s (Lemmas.checkLoad_good_before ν pos epos g)
    | uint b => simp only [exprSV] at g; exact ih F s (Lemmas.checkLoad_good_before ν pos epos g)
    | iarr sh => simp only [exprSV] at g; exact ih F s (Lemmas.checkLoad_good_before ν pos epos g)
  | loadv b n i ih =>
    intro F s g; simp only [exprSV] at g; exact ih F s (Lemmas.checkLoad_good_before ν pos epos g)
  | litInt n => intro F s g; simp only [exprSV] at g; exact g
  | litNat n => intro F s g; simp only [exprSV] at g; exact g
  | litSci m sg e => intro F s g; simp only [exprSV] at g; exact g
  | litBool b => intro F s g; simp only [exprSV] at g; exact g
  | runa op a ih => intro F s g; simp only [exprSV] at g; exact ih F s g
  | rbin op a b iha ihb => intro F s g; simp only [exprSV] at g; exact iha F s (ihb _ _ g)
  | ineg a ih => intro F s g; simp only [exprSV] at g; exact ih F s g
  | ibin op a b iha ihb =>
    intro F s g; simp only [exprSV] at g
    cases hra : (exprSV cx ρa a F s).1.sv? with
    | none => simp only [hra] at g; exact iha F s (ihb _ _ g)
    | some x =>
      cases hrb : (exprSV cx ρa b F (exprSV cx ρa a F s).2).1.sv? with
      | none => simp only [hra, hrb] at g; exact iha F s (ihb _ _ g)
      | some y =>
        simp only [hra, hrb] at g
        exact iha F s (ihb _ _ (Lemmas.ibin_good_before ν pos epos op g))
  | rcmp op a b iha ihb => intro F s g; simp only [exprSV] at g; exact iha F s (ihb _ _ g)
  | icmp op a b iha ihb => intro F s g; simp only [exprSV] at g; exact iha F s (ihb _ _ g)
  | not a ih => intro F s g; simp only [exprSV] at g; exact ih F s g
  | and a b iha ihb => intro F s g; simp only [exprSV] at g; exact iha F s (ihb _ _ g)
  | or a b iha ihb => intro F s g; simp only [exprSV] at g; exact iha F s (ihb _ _ g)
  | @select τ k a b ihk iha ihb =>
    intro F s g
    cases τ with
    | int =>
      simp only [exprSV] at g
      cases hra : (exprSV cx ρa a (cx.guard (exprSV cx ρa k F s).1.tt F) (exprSV cx ρa k F s).2).1.sv? with
      | none => simp only [hra] at g; exact ihk F s (iha _ _ (ihb _ _ g))
      | some x =>
        cases hrb : (exprSV cx ρa b (cx.guard (exprSV cx ρa k F s).1.ff F)
            (exprSV cx ρa a (cx.guard (exprSV cx ρa k F s).1.tt F) (exprSV cx ρa k F s).2).2).1.sv? with
        | none => simp only [hra, hrb] at g; exact ihk F s (iha _ _ (ihb _ _ g))
        | some y =>
          simp only [hra, hrb] at g
          split at g
          · exact ihk F s (iha _ _ (ihb _ _ (Lemmas.lowerOfBoth_good_before ν pos epos
              (Lemmas.upperOfBothIn_good_before ν pos epos g))))
          · exact ihk F s (iha _ _ (ihb _ _ g))
    | real => simp only [exprSV] at g; exact ihk F s (iha _ _ (ihb _ _ g))
    | bool => simp only [exprSV] at g; exact ihk F s (iha _ _ (ihb _ _ g))
    | arr n => simp only [exprSV] at g; exact ihk F s (iha _ _ (ihb _ _ g))
    | uint b' => simp only [exprSV] at g; exact ihk F s (iha _ _ (ihb _ _ g))
    | iarr sh => simp only [exprSV] at g; exact ihk F s (iha _ _ (ihb _ _ g))
  | toReal a ih => intro F s g; simp only [exprSV] at g; exact ih F s g
  | vofFn f ih =>
    intro F s g; simp only [exprSV] at g
    exact Lemmas.fold_good_before ν pos epos cx ρa F f (fun j => ih j F) _ s g
  | vconst a ih => intro F s g; simp only [exprSV] at g; exact ih F s g
  | vuna op a ih => intro F s g; simp only [exprSV] at g; exact ih F s g
  | vbin op a b iha ihb => intro F s g; simp only [exprSV] at g; exact iha F s (ihb _ _ g)
  | comp a k iha ihk => intro F s g; simp only [exprSV] at g; exact iha F s (ihk _ _ g)
  | @call args ret f xs ih =>
    intro F s g
    cases ret <;> simp only [exprSV] at g <;>
      exact Lemmas.fold_good_before ν pos epos cx ρa F xs (fun j => ih j F) _ s g
  | dot a b iha ihb => intro F s g; simp only [exprSV] at g; exact iha F s (ihb _ _ g)

/-! ### Soundness -/

/-- The fold over the arguments of a call or the components of a vector: the loads of every one. -/
theorem Lemmas.fold_sound {Γ : List Ty} {n : Nat} {τs : Fin n → Ty} (ρa : AEnv) (ρ : Env R Γ) (F : Facts)
    (xs : (j : Fin n) → Expr S Γ (τs j))
    (hb : ∀ (j : Fin n) (s : St), ((exprSV cx ρa (xs j) F s).2).Good ν pos epos → s.Good ν pos epos)
    (ih : ∀ (j : Fin n) (s : St), ((exprSV cx ρa (xs j) F s).2).Good ν pos epos →
      (xs j).GLoads cx.lz (fun {_} b i => c.InBuf b i) c ρ) :
    ∀ (l : List (Fin n)) (s : St), (l.foldl (fun s j => (exprSV cx ρa (xs j) F s).2) s).Good ν pos epos →
      ∀ j ∈ l, (xs j).GLoads cx.lz (fun {_} b i => c.InBuf b i) c ρ := by
  intro l
  induction l with
  | nil => intro s g j hj; simp at hj
  | cons j l ihl =>
    intro s g j' hj'
    rw [List.foldl_cons] at g
    rcases List.mem_cons.mp hj' with rfl | hj'
    · exact ih _ s (Lemmas.fold_good_before ν pos epos cx ρa F xs hb l _ g)
    · exact ihl _ g j' hj'

variable {cx c} (hc : CtxOK ν pos epos cx c)

include hc in
/-- **Soundness for expressions.** When the state after the expression is good, the facts and the bounds of the
locals hold and every call of the expression satisfies its precondition, every load that its evaluation performs (with lazy guards or without, as the walk was run) is
inside its buffer, and what is returned holds of its value. -/
theorem Lemmas.expr_sound {Γ : List Ty} (ρa : AEnv) (ρ : Env R Γ) (hρ : EnvOK ν Γ ρa ρ) (hloc : LocOK ν Γ ρ)
    {τ : Ty} (e : Expr S Γ τ) :
    ∀ (F : Facts) (s : St), FactsOK ν c ρ F → ((exprSV cx ρa e F s).2).Good ν pos epos → e.CallsPre c ρ →
      e.GLoads cx.lz (fun {_} b i => c.InBuf b i) c ρ ∧ ValOK ν c ρ τ (exprSV cx ρa e F s).1 (e.eval c ρ) := by
  induction e with
  | @var τ v =>
    intro F s hF g _
    cases τ with
    | int =>
      simp only [exprSV] at g ⊢
      refine ⟨trivial, fun w hw => ?_⟩
      rw [Lemmas.sv?_ofSV] at hw
      exact Lemmas.holds_tightenE ν c (Expr.var v) hF
        (Lemmas.holds_symVar ν v ρ hloc fun w hw => AbsEnv.Lemmas.EnvOK.get v ρa ρ hρ w hw w rfl) w hw
    | real => simp only [exprSV]; exact ⟨trivial, trivial⟩
    | bool => simp only [exprSV]; exact ⟨trivial, Lemmas.ValOK.none ν c ρ _ _⟩
    | arr n => simp only [exprSV]; exact ⟨trivial, trivial⟩
    | uint b => simp only [exprSV]; exact ⟨trivial, trivial⟩
    | iarr sh => simp only [exprSV]; exact ⟨trivial, trivial⟩
  | @param τ v =>
    intro F s hF g _
    cases τ with
    | int =>
      simp only [exprSV] at g ⊢
      by_cases hlt : v.idx < cx.pe.length
      · simp only [hlt, ↓reduceIte] at g ⊢
        refine ⟨trivial, fun w hw => ?_⟩
        rw [Lemmas.sv?_ofSV] at hw
        exact hc.lead v hlt w hw
      · simp only [hlt, ↓reduceIte] at g ⊢
        have hpos : pos (v.idx - cx.pe.length) = true := (Lemmas.ask_good ν pos epos g).2
        refine ⟨trivial, fun w hw => ?_⟩
        simp only [AV.sv?, Option.some.injEq] at hw
        subst hw
        refine Lemmas.holds_point_of_eq ν ?_
        rw [Lemmas.SPoly.eval_atom]
        exact (hc.param v (Nat.le_of_not_lt hlt) hpos).symm
    | real => simp only [exprSV]; exact ⟨trivial, trivial⟩
    | bool => simp only [exprSV]; exact ⟨trivial, Lemmas.ValOK.none ν c ρ _ _⟩
    | arr n => simp only [exprSV]; exact ⟨trivial, trivial⟩
    | uint b => simp only [exprSV]; exact ⟨trivial, trivial⟩
    | iarr sh => simp only [exprSV]; exact ⟨trivial, trivial⟩
  | gid =>
    intro F s hF g _
    simp only [exprSV] at g ⊢
    refine ⟨trivial, fun w hw => ?_⟩
    rw [Lemmas.sv?_ofSV] at hw
    refine Lemmas.holds_tightenE ν c Expr.gid hF (fun w hw => ?_) w hw
    simp only [Option.some.injEq] at hw
    subst hw
    have := hc.gid
    refine Lemmas.holds_range ν ?_ ?_
    · rw [Lemmas.SPoly.eval_const]
      show (0 : Int) ≤ (c.gid : Int)
      omega
    · rw [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_atom, Lemmas.SPoly.eval_const]
      show (c.gid : Int) ≤ _
      omega
  | len b =>
    intro F s hF g _
    simp only [exprSV] at g ⊢
    refine ⟨trivial, fun w hw => ?_⟩
    simp only [AV.sv?, Option.some.injEq] at hw
    subst hw
    exact Lemmas.holds_point_of_eq ν (hc.size b)
  | dim b k =>
    intro F s hF g _
    simp only [exprSV] at g ⊢
    refine ⟨trivial, fun w hw => ?_⟩
    simp only [AV.sv?, Option.some.injEq] at hw
    subst hw
    exact Lemmas.holds_point_of_eq ν (hc.dim b k)
  | odim k =>
    intro F s hF g _
    simp only [exprSV] at g ⊢
    refine ⟨trivial, fun w hw => ?_⟩
    simp only [AV.sv?, Option.some.injEq] at hw
    subst hw
    refine Lemmas.holds_point_of_eq ν ?_
    rw [Lemmas.SPoly.eval_atom, hc.odim k]
    rfl
  | gaxis r k =>
    intro F s hF g _
    simp only [exprSV] at g ⊢
    refine ⟨trivial, fun w hw => ?_⟩
    rw [Lemmas.sv?_ofSV] at hw
    refine Lemmas.holds_tightenE ν c (Expr.gaxis r k) hF (fun w hw => ?_) w hw
    simp only [Option.some.injEq] at hw
    subst hw
    have hix : (SPoly.atom (.gix r k)).eval ν = ((axisIndex c.odims c.gid r k : Nat) : Int) := by
      rw [Lemmas.SPoly.eval_atom, hc.gix]
    refine Lemmas.holds_mk ν ?_ ?_
    · intro l hl
      show l.eval ν ≤ ((axisIndex c.odims c.gid r k : Nat) : Int)
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hl
      rcases hl with rfl | rfl
      · rw [hix]
      · rw [Lemmas.SPoly.eval_const]
        omega
    · intro h hh
      show ((axisIndex c.odims c.gid r k : Nat) : Int) ≤ h.eval ν
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hh
      rcases hh with rfl | rfl
      · rw [hix]
      · rw [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_atom, Lemmas.SPoly.eval_const]
        by_cases hk : k = 0
        · subst hk
          have := hc.axis0 r
          simp only [↓reduceIte]
          omega
        · have := hc.axis r k hk
          simp only [hk, ↓reduceIte]
          omega
  | @load τ b i ih =>
    intro F s hF g hp
    -- the loads of the index, and the load itself, from the conditions of the load
    have key : ∀ s' : St, (checkLoad (cx.size b.idx) 1 (exprSV cx ρa i F s).1.sv? (exprSV cx ρa i F s).2 i.isQuot) = s' →
        s'.Good ν pos epos →
        (Expr.load b i).GLoads cx.lz (fun {_} b i => c.InBuf b i) c ρ := by
      intro s' hs' g'
      subst hs'
      have hi := ih F s hF (Lemmas.checkLoad_good_before ν pos epos g') hp
      have h2 := Lemmas.checkLoad_sound ν pos epos (hc.size b) hi.2 g'
      exact ⟨hi.1, h2.1, by have := h2.2; omega⟩
    cases τ with
    | int =>
      simp only [exprSV] at g ⊢
      by_cases hns : cx.ns ≤ b.idx
      · simp only [hns, ↓reduceIte] at g ⊢
        have ga := Lemmas.ask_good ν pos epos g
        refine ⟨key _ rfl ga.1, fun w hw => ?_⟩
        simp only [AV.sv?, Option.some.injEq] at hw
        subst hw
        have he := hc.eload b hns ga.2 (i.eval c ρ)
        refine Lemmas.holds_range ν ?_ ?_
        · rw [Lemmas.SPoly.eval_const]; exact he.1
        · rw [Lemmas.SPoly.eval_atom]; exact he.2
      · simp only [hns, ↓reduceIte] at g ⊢
        exact ⟨key _ rfl g, Lemmas.ValOK.none ν c ρ _ _⟩
    | real => simp only [exprSV] at g ⊢; exact ⟨key _ rfl g, trivial⟩
    | bool => simp only [exprSV] at g ⊢; exact ⟨key _ rfl g, Lemmas.ValOK.none ν c ρ _ _⟩
    | arr n => simp only [exprSV] at g ⊢; exact ⟨key _ rfl g, trivial⟩
    | uint b' => simp only [exprSV] at g ⊢; exact ⟨key _ rfl g, trivial⟩
    | iarr sh => simp only [exprSV] at g ⊢; exact ⟨key _ rfl g, trivial⟩
  | loadv b n i ih =>
    intro F s hF g hp
    simp only [exprSV] at g ⊢
    have hi := ih F s hF (Lemmas.checkLoad_good_before ν pos epos g) hp
    have h2 := Lemmas.checkLoad_sound ν pos epos (hc.size b) hi.2 g
    refine ⟨⟨hi.1, fun k => ?_⟩, trivial⟩
    have hk := k.isLt
    have : (0 : Int) ≤ (n : Int) * i.eval c ρ := Int.mul_nonneg (by omega) h2.1
    exact ⟨by omega, by have := h2.2; omega⟩
  | litInt n =>
    intro F s hF g _
    simp only [exprSV] at g ⊢
    refine ⟨trivial, fun w hw => ?_⟩
    simp only [AV.sv?, Option.some.injEq] at hw
    subst hw
    exact Lemmas.holds_point_of_eq ν (Lemmas.SPoly.eval_const ν n)
  | litNat n => intro F s hF g _; simp only [exprSV]; exact ⟨trivial, trivial⟩
  | litSci m sg e => intro F s hF g _; simp only [exprSV]; exact ⟨trivial, trivial⟩
  | litBool b => intro F s hF g _; simp only [exprSV]; exact ⟨trivial, Lemmas.ValOK.none ν c ρ _ _⟩
  | runa op a ih =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    exact ⟨(ih F s hF g hp).1, trivial⟩
  | rbin op a b iha ihb =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have hb := ihb F _ hF g hp.2
    have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b F _ g) hp.1
    exact ⟨⟨ha.1, hb.1⟩, trivial⟩
  | ineg a ih =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have h := ih F s hF g hp
    refine ⟨h.1, fun w hw => ?_⟩
    rw [Lemmas.sv?_ofSV] at hw
    cases hr : (exprSV cx ρa a F s).1.sv? with
    | none => simp [hr] at hw
    | some v =>
      simp only [hr, Option.map_some, Option.some.injEq] at hw
      subst hw
      have hv := h.2 v hr
      refine Lemmas.holds_mk ν ?_ ?_
      · intro l hl
        obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hl
        rw [Lemmas.SPoly.eval_neg']
        exact Int.neg_le_neg (hv.2.1 p hp)
      · intro l hl
        obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hl
        rw [Lemmas.SPoly.eval_neg']
        exact Int.neg_le_neg (hv.1 p hp)
  | ibin op a b iha ihb =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    cases hra : (exprSV cx ρa a F s).1.sv? with
    | none =>
      simp only [hra] at g ⊢
      have hb := ihb F _ hF g hp.2
      have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b F _ g) hp.1
      refine ⟨⟨ha.1, hb.1⟩, fun w hw => ?_⟩
      rw [Lemmas.sv?_ofSV] at hw
      exact Lemmas.holds_tightenE ν c (Expr.ibin op a b) hF (fun w hw => by simp at hw) w hw
    | some x =>
      cases hrb : (exprSV cx ρa b F (exprSV cx ρa a F s).2).1.sv? with
      | none =>
        simp only [hra, hrb] at g ⊢
        have hb := ihb F _ hF g hp.2
        have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b F _ g) hp.1
        refine ⟨⟨ha.1, hb.1⟩, fun w hw => ?_⟩
        rw [Lemmas.sv?_ofSV] at hw
        exact Lemmas.holds_tightenE ν c (Expr.ibin op a b) hF (fun w hw => by simp at hw) w hw
      | some y =>
        simp only [hra, hrb] at g ⊢
        -- the state after `b` is good because the state after the operation is
        have hgb := Lemmas.ibin_good_before ν pos epos op g
        have hb := ihb F _ hF hgb hp.2
        have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b F _ hgb) hp.1
        have hv := Lemmas.ibin_sound ν pos epos hc.coh op g (ha.2 x hra) (hb.2 y hrb)
        refine ⟨⟨ha.1, hb.1⟩, fun w hw => ?_⟩
        rw [Lemmas.sv?_ofSV] at hw
        exact Lemmas.holds_tightenE ν c (Expr.ibin op a b) hF hv.2 w hw
  | rcmp op a b iha ihb =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have hb := ihb F _ hF g hp.2
    have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b F _ g) hp.1
    exact ⟨⟨ha.1, hb.1⟩, Lemmas.ValOK.none ν c ρ _ _⟩
  | icmp op a b iha ihb =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have hb := ihb F _ hF g hp.2
    have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b F _ g) hp.1
    refine ⟨⟨ha.1, hb.1⟩, fun ht => ?_, fun hf => ?_⟩
    · exact Lemmas.factsOK_cmpFacts ν ht (Lemmas.keyOK c ρ a) (Lemmas.keyOK c ρ b) ha.2 hb.2
    · exact Lemmas.factsOK_cmpFacts ν hf (Lemmas.keyOK c ρ a) (Lemmas.keyOK c ρ b) ha.2 hb.2
  | not a ih =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have h := ih F s hF g hp
    refine ⟨h.1, fun ht => ?_, fun hf => ?_⟩
    · exact h.2.2 (by simpa [Expr.eval] using ht)
    · exact h.2.1 (by simpa [Expr.eval] using hf)
  | and a b iha ihb =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b _ _ g) hp.1
    have hb : (cx.lz = true → a.eval c ρ = true) → _ := fun hlz =>
      ihb _ _ (Lemmas.factsOK_guard ν cx c (fun h => ha.2.1 (hlz h)) hF) g hp.2
    refine ⟨⟨ha.1, fun hlz => (hb hlz).1⟩, fun ht => ?_, fun _ => Lemmas.factsOK_nil ν⟩
    have ht' : a.eval c ρ = true ∧ b.eval c ρ = true := by simpa [Expr.eval] using ht
    exact Lemmas.factsOK_append ν (ha.2.1 ht'.1) ((hb fun _ => ht'.1).2.1 ht'.2)
  | or a b iha ihb =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b _ _ g) hp.1
    have hb : (cx.lz = true → a.eval c ρ = false) → _ := fun hlz =>
      ihb _ _ (Lemmas.factsOK_guard ν cx c (fun h => ha.2.2 (hlz h)) hF) g hp.2
    refine ⟨⟨ha.1, fun hlz => (hb hlz).1⟩, fun ht => ?_, fun hf => ?_⟩
    · split
      · rename_i hcst
        have haf : a.eval c ρ = false := Expr.Lemmas.eval_of_constBool? c ρ a hcst
        have hbt : b.eval c ρ = true := by simpa [Expr.eval, haf] using ht
        exact (hb fun _ => haf).2.1 hbt
      · exact Lemmas.factsOK_nil ν
    have hf' : a.eval c ρ = false ∧ b.eval c ρ = false := by simpa [Expr.eval] using hf
    exact Lemmas.factsOK_append ν (ha.2.2 hf'.1) ((hb fun _ => hf'.1).2.2 hf'.2)
  | @select τ k a b ihk iha ihb =>
    intro F s hF g hp
    -- the three subexpressions in order, whatever the type
    have chain : ((exprSV cx ρa b (cx.guard (exprSV cx ρa k F s).1.ff F)
          (exprSV cx ρa a (cx.guard (exprSV cx ρa k F s).1.tt F) (exprSV cx ρa k F s).2).2).2).Good ν pos epos →
        (Expr.select k a b).GLoads cx.lz (fun {_} b i => c.InBuf b i) c ρ ∧
          ((cx.lz = true → k.eval c ρ = true) →
            ValOK ν c ρ τ (exprSV cx ρa a (cx.guard (exprSV cx ρa k F s).1.tt F) (exprSV cx ρa k F s).2).1
              (a.eval c ρ)) ∧
          ((cx.lz = true → k.eval c ρ = false) →
            ValOK ν c ρ τ (exprSV cx ρa b (cx.guard (exprSV cx ρa k F s).1.ff F)
              (exprSV cx ρa a (cx.guard (exprSV cx ρa k F s).1.tt F) (exprSV cx ρa k F s).2).2).1
              (b.eval c ρ)) := fun gb => by
      have ga := Lemmas.expr_good_before ν pos epos cx ρa b _ _ gb
      have gk := Lemmas.expr_good_before ν pos epos cx ρa a _ _ ga
      have hk := ihk F s hF gk hp.1
      have ha := fun hlz : cx.lz = true → k.eval c ρ = true =>
        iha _ _ (Lemmas.factsOK_guard ν cx c (fun h => hk.2.1 (hlz h)) hF) ga hp.2.1
      have hb := fun hlz : cx.lz = true → k.eval c ρ = false =>
        ihb _ _ (Lemmas.factsOK_guard ν cx c (fun h => hk.2.2 (hlz h)) hF) gb hp.2.2
      exact ⟨⟨hk.1, fun h => (ha h).1, fun h => (hb h).1⟩, fun h => (ha h).2, fun h => (hb h).2⟩
    cases τ with
    | int =>
      simp only [exprSV] at g ⊢
      cases hra : (exprSV cx ρa a (cx.guard (exprSV cx ρa k F s).1.tt F) (exprSV cx ρa k F s).2).1.sv? with
      | none =>
        simp only [hra] at g ⊢
        exact ⟨(chain g).1, Lemmas.ValOK.none ν c ρ _ _⟩
      | some x =>
        cases hrb : (exprSV cx ρa b (cx.guard (exprSV cx ρa k F s).1.ff F)
            (exprSV cx ρa a (cx.guard (exprSV cx ρa k F s).1.tt F) (exprSV cx ρa k F s).2).2).1.sv? with
        | none =>
          simp only [hra, hrb] at g ⊢
          exact ⟨(chain g).1, Lemmas.ValOK.none ν c ρ _ _⟩
        | some y =>
          simp only [hra, hrb] at g ⊢
          split at g
          · rename_i hs hu
            have gl := Lemmas.upperOfBothIn_good_before ν pos epos g
            have h := chain (Lemmas.lowerOfBoth_good_before ν pos epos gl)
            refine ⟨h.1, fun w hw => ?_⟩
            simp only [AV.sv?, Option.some.injEq] at hw
            subst hw
            show SV.Holds ν _ (bif k.eval c ρ then a.eval c ρ else b.eval c ρ : Int)
            cases hkv : k.eval c ρ with
            | true =>
              have hx := h.2.1 (fun _ => hkv) x hra
              exact Lemmas.holds_mk ν (Lemmas.lowerOfBoth_sound ν pos epos gl (Or.inl hx.1))
                (Lemmas.upperOfBothIn_sound ν pos epos hu g (Or.inl hx.2.1))
            | false =>
              have hy := h.2.2 (fun _ => hkv) y hrb
              exact Lemmas.holds_mk ν (Lemmas.lowerOfBoth_sound ν pos epos gl (Or.inr hy.1))
                (Lemmas.upperOfBothIn_sound ν pos epos hu g (Or.inr hy.2.1))
          · exact ⟨(chain g).1, Lemmas.ValOK.none ν c ρ _ _⟩
    | real => simp only [exprSV] at g ⊢; exact ⟨(chain g).1, trivial⟩
    | bool => simp only [exprSV] at g ⊢; exact ⟨(chain g).1, Lemmas.ValOK.none ν c ρ _ _⟩
    | arr n => simp only [exprSV] at g ⊢; exact ⟨(chain g).1, trivial⟩
    | uint b' => simp only [exprSV] at g ⊢; exact ⟨(chain g).1, trivial⟩
    | iarr sh => simp only [exprSV] at g ⊢; exact ⟨(chain g).1, trivial⟩
  | toReal a ih =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    exact ⟨(ih F s hF g hp).1, trivial⟩
  | vofFn f ih =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have h := Lemmas.fold_sound ν pos epos cx c ρa ρ F f
      (fun j => Lemmas.expr_good_before ν pos epos cx ρa (f j) F) (fun j s g => (ih j F s hF g (hp j)).1) _ s g
    exact ⟨fun j => h j (List.mem_finRange j), trivial⟩
  | vconst a ih =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    exact ⟨(ih F s hF g hp).1, trivial⟩
  | vuna op a ih =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    exact ⟨(ih F s hF g hp).1, trivial⟩
  | vbin op a b iha ihb =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have hb := ihb F _ hF g hp.2
    have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b F _ g) hp.1
    exact ⟨⟨ha.1, hb.1⟩, trivial⟩
  | comp a k iha ihk =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have hk := ihk F _ hF g hp.2
    have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa k F _ g) hp.1
    exact ⟨⟨ha.1, hk.1⟩, trivial⟩
  | @call args ret f xs ih =>
    intro F s hF g hp
    have loads (g : ((List.finRange _).foldl (fun s j => (exprSV cx ρa (xs j) F s).2) s).Good ν pos epos) :
        ∀ j, (xs j).GLoads cx.lz (fun {_} b i => c.InBuf b i) c ρ := by
      have h := Lemmas.fold_sound ν pos epos cx c ρa ρ F xs
        (fun j => Lemmas.expr_good_before ν pos epos cx ρa (xs j) F) (fun j s g => (ih j F s hF g (hp.1 j)).1) _ s g
      exact fun j => h j (List.mem_finRange j)
    cases ret
    case int =>
      -- the range of the result without knowing the arguments, sound under the precondition of the call
      simp only [exprSV] at g ⊢
      refine ⟨loads g, fun w hw => ?_⟩
      rw [Lemmas.sv?_ofSV] at hw
      have hr := f.range_sound (fun i => (xs i).eval c ρ) (fun _ => none) (fun _ => Range.Lemmas.InR.none _ _) hp.2
      cases hrange : f.range (fun _ => none) with
      | none => simp [hrange, callSV] at hw
      | some r =>
        simp only [hrange, callSV, Option.some.injEq] at hw
        subst hw
        rw [hrange] at hr
        exact Lemmas.holds_range ν (by rw [Lemmas.SPoly.eval_const]; exact hr.1)
          (by rw [Lemmas.SPoly.eval_const]; exact hr.2)
    all_goals simp only [exprSV] at g ⊢; exact ⟨loads g, Lemmas.ValOK.none ν c ρ _ _⟩
  | dot a b iha ihb =>
    intro F s hF g hp; simp only [exprSV] at g ⊢
    have hb := ihb F _ hF g hp.2
    have ha := iha F s hF (Lemmas.expr_good_before ν pos epos cx ρa b F _ g) hp.1
    exact ⟨⟨ha.1, hb.1⟩, trivial⟩

end Walk

end InBounds

end NumLean.KernelLang
