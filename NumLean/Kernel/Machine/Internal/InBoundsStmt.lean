/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Machine.Internal.InBoundsExpr
public import NumLean.Kernel.IR.EvalLemmas

/-!
# Soundness of the conditions of a launch: statements

The walk over a statement (`InBounds.stmtSV`, `Machine/InBounds.lean`) is sound: when the state after it is good,
the facts it was given hold and the bounds of the locals hold before it, then

* every load that the run of the statement performs is inside its buffer (`Stmt.GLoads`, with lazy guards or
  without, as the walk was run);
* every store it issues has its index inside the buffer it goes to, of the size the walk was given
  (`InBounds.Cx.osize`);
* the bounds after it hold of the locals after it.

The numbers `ν` of the proof have the values of the locals at the symbolic atoms `Bound.Atom.loc`
(`InBounds.LocOK`), so they change with the environment: after the statement they are `InBounds.reloc ν` of the
environment after it. A bound that is kept across a change of a local does not mention it
(`Machine/Internal/InBoundsLocals.lean`), and the variable of a loop keeps bounds that mention the locals that the
body does not assign, which the body does not change (`Stmt.Lemmas.intAt_eval`).

`InBounds.Lemmas.stmt_good_before`, `InBounds.Lemmas.stmt_sound`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace InBounds

open NumLean.KernelLang.Bound (Atom Mono Poly)

variable (ν : Atom → Nat) (pos epos : Nat → Bool)

section Walk

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig}

variable (cx : Cx)

/-- **A good state after a statement is a good state before it.** -/
theorem Lemmas.stmt_good_before {Γ : List Ty} (st : Stmt S Γ) :
    ∀ (ρa : AEnv) (F : Facts) (s : St), ((stmtSV cx st ρa F s).2).Good ν pos epos → s.Good ν pos epos := by
  induction st with
  | skip => intro ρa F s g; exact g
  | seq a b iha ihb => intro ρa F s g; simp only [stmtSV] at g; exact iha _ _ _ (ihb _ _ _ g)
  | assign v e => intro ρa F s g; simp only [stmtSV] at g; exact Lemmas.expr_good_before ν pos epos cx ρa e F s g
  | setComp v k e =>
    intro ρa F s g; simp only [stmtSV] at g
    exact Lemmas.expr_good_before ν pos epos cx ρa k F s (Lemmas.expr_good_before ν pos epos cx ρa e F _ g)
  | letMut e rest ih =>
    intro ρa F s g; simp only [stmtSV] at g
    exact Lemmas.expr_good_before ν pos epos cx ρa e F s (ih _ _ _ g)
  | ite k t e iht ihe =>
    intro ρa F s g; simp only [stmtSV] at g
    split at g
    · exact Lemmas.expr_good_before ν pos epos cx ρa k F s (iht _ _ _ (ihe _ _ _ g))
    · exact (Lemmas.not_good_fail ν pos epos g).elim
  | forRange lo hi body ih =>
    intro ρa F s g; simp only [stmtSV] at g
    split at g
    · exact Lemmas.expr_good_before ν pos epos cx ρa lo F s
        (Lemmas.expr_good_before ν pos epos cx ρa hi F _ (ih _ _ _ g))
    · exact (Lemmas.not_good_fail ν pos epos g).elim
  | store b i e =>
    intro ρa F s g; simp only [stmtSV] at g
    exact Lemmas.expr_good_before ν pos epos cx ρa i F s
      (Lemmas.expr_good_before ν pos epos cx ρa e F _ (Lemmas.checkStore_good_before ν pos epos g))

variable {cx} {c : Ctx R S}

omit [ROps R] in
/-- The bounds of the variable of a loop hold of every value it takes. -/
theorem Lemmas.sValOK_loopVar {rl rh : Option SV} {l h : Int} (hl : ∀ v, rl = some v → v.Holds ν l)
    (hh : ∀ v, rh = some v → v.Holds ν h) (j : Nat) (hj : j < (h - l).toNat) :
    SValOK ν (R := R) .int (loopVar rl rh) (l + (j : Int) : Int) := by
  intro w hw
  cases rl with
  | none => simp [loopVar] at hw
  | some L =>
    cases rh with
    | none => simp [loopVar] at hw
    | some H =>
      simp only [loopVar, Option.some.injEq] at hw
      subst hw
      have hL := hl L rfl
      have hH := hh H rfl
      refine ⟨?_, ?_, ?_⟩
      · intro p hp
        have := hL.1 p hp
        omega
      · intro p hp
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
        rw [Lemmas.SPoly.eval_sub, Lemmas.SPoly.eval_const]
        have := hH.2.1 q hq
        omega
      · -- `d h ≤ q` and the variable is at most `h - 1`
        intro p hp
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
        have h1 := hH.2.2 q hq
        refine ⟨h1.1, ?_⟩
        show q.1.eval ν * (l + (j : Int)) ≤ (q.2.sub q.1).eval ν
        rw [Lemmas.SPoly.eval_sub]
        have h2 : q.1.eval ν * (l + (j : Int)) ≤ q.1.eval ν * (h - 1) :=
          Int.mul_le_mul_of_nonneg_left (by omega) h1.1
        have e : q.1.eval ν * (h - 1) = q.1.eval ν * h - q.1.eval ν := by ring
        linarith [h1.2]

omit [ROps R] in
/-- The size of a buffer that is stored to does not depend on the values of the locals. -/
theorem Lemmas.eval_osize_offLoc {ν ν' : Atom → Nat} (h : OffLoc ν ν') (cx : Cx) (j : Nat) :
    (cx.osize j).eval ν' = (cx.osize j).eval ν := by
  unfold Cx.osize
  split
  · rw [Lemmas.SPoly.eval_const, Lemmas.SPoly.eval_const]
  · rw [Lemmas.SPoly.eval_atom, Lemmas.SPoly.eval_atom, h _ rfl]

omit [ROps R] in
/-- A key without the locals at the positions `A` has the same value in an environment that has the values of `ρ`
off `A`. -/
theorem Lemmas.IKey.eval_frame {Γ : List Ty} {ρ ρ' : Env R Γ} {A : List Nat}
    (hfr : ∀ j, j ∉ A → ρ'.intAt j = ρ.intAt j) :
    ∀ k : IKey, (k.vars.all fun i => !A.contains i) = true → k.eval c ρ' = k.eval c ρ
  | .var i, h => by
    have hi : i ∉ A := by simpa [IKey.vars] using h
    exact hfr i hi
  | .neg a, h => by simp only [IKey.eval, Lemmas.IKey.eval_frame hfr a h]
  | .bin op a b, h => by
    simp only [IKey.vars, List.all_append, Bool.and_eq_true] at h
    simp only [IKey.eval, Lemmas.IKey.eval_frame hfr a h.1, Lemmas.IKey.eval_frame hfr b h.2]
  | .param _, _ => rfl
  | .gid, _ => rfl
  | .lit _, _ => rfl
  | .gaxis _ _, _ => rfl
  | .odim _, _ => rfl
  | .len _, _ => rfl
  | .dim _ _, _ => rfl

omit [ROps R] in
/-- **The facts that a statement keeps hold after it** (`keepFacts`): their keys have the same values, and their bounds do
not mention the locals that changed. -/
theorem Lemmas.factsOK_keep {Γ : List Ty} {ρ ρ' : Env R Γ} {A : List Nat} {F : Facts} (hloc : LocOK ν Γ ρ)
    (hfr : ∀ j, j ∉ A → ρ'.intAt j = ρ.intAt j) (hF : FactsOK ν c ρ F) :
    FactsOK (reloc ν ρ') c ρ' (keepFacts Γ.length A F) := by
  intro p hp
  obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hp
  obtain ⟨hqF, hqv⟩ := List.mem_filter.mp hq
  show (q.2.restrict _).Holds _ (q.1.eval c ρ')
  rw [Lemmas.IKey.eval_frame hfr q.1 hqv]
  exact Lemmas.holds_restrict (Lemmas.reloc_of_frame hloc A hfr) (hF q hqF)

/-- **Soundness for statements.** The numbers `ν` are those of the work item with the values of its locals
(`LocOK`), and describe its context whatever these values are. When the state after the statement is good, and
the facts and the bounds of the variables hold before it and every call of its run satisfies its precondition,
every load that the run of the statement performs is
inside its buffer, the bounds after it hold of the variables after it (for the numbers with the values the locals
then have, `reloc`), and every store it issues is inside the buffer it goes to. -/
theorem Lemmas.stmt_sound {Γ : List Ty} (st : Stmt S Γ) :
    ∀ (ν : Atom → Nat) (ρa : AEnv) (ρ : Env R Γ) (F : Facts) (s : St) (ws : List (Write R S.outs)),
      (∀ ν', OffLoc ν ν' → CtxOK ν' pos epos cx c) → LocOK ν Γ ρ → EnvOK ν Γ ρa ρ →
      FactsOK ν c ρ F → ((stmtSV cx st ρa F s).2).Good ν pos epos → st.CallsPre c ρ →
      st.GLoads cx.lz (fun _ {_} b i => c.InBuf b i) c ρ ws ∧
        EnvOK (reloc ν (st.eval c ρ)) Γ (stmtSV cx st ρa F s).1 (st.eval c ρ) ∧
        ∀ w ∈ st.writes c ρ, 0 ≤ w.idx ∧ w.idx < (cx.osize w.target.idx).eval ν := by
  induction st with
  | skip =>
    intro ν ρa ρ F s ws hc hloc hρ hF g _
    refine ⟨trivial, ?_, fun w hw => absurd hw List.not_mem_nil⟩
    show EnvOK (reloc ν ρ) _ ρa ρ
    rw [Lemmas.reloc_eq_self hloc]
    exact hρ
  | @seq Γ a b iha ihb =>
    intro ν ρa ρ F s ws hc hloc hρ hF g hpc
    simp only [stmtSV] at g ⊢
    have ga := Lemmas.stmt_good_before ν pos epos cx b _ _ _ g
    have ha := iha ν ρa ρ F s ws hc hloc hρ hF ga hpc.1
    have hoff := Lemmas.offLoc_reloc ν (a.eval c ρ)
    have hFb : FactsOK (reloc ν (a.eval c ρ)) c (a.eval c ρ)
        (if a.noAssign = true then F else keepFacts Γ.length a.assigned F) := by
      split
      · rename_i hna
        rw [Stmt.Lemmas.eval_of_noAssign c a hna ρ, Lemmas.reloc_eq_self hloc]
        exact hF
      · exact Lemmas.factsOK_keep ν hloc (fun j hj => Stmt.Lemmas.intAt_eval c a ρ j hj) hF
    have hb := ihb (reloc ν (a.eval c ρ)) _ _ _ _ (ws ++ a.writes c ρ)
      (fun ν' h => hc ν' (Lemmas.OffLoc.trans hoff h)) (Lemmas.locOK_reloc _ _) ha.2.1 hFb
      (Lemmas.good_offLoc pos epos hoff g) hpc.2
    refine ⟨⟨ha.1, hb.1⟩, ?_, fun w hw => ?_⟩
    · have := hb.2.1
      rw [Lemmas.reloc_reloc] at this
      exact this
    · rcases List.mem_append.mp hw with hw | hw
      · exact ha.2.2 w hw
      · have := hb.2.2 w hw
        rw [Lemmas.eval_osize_offLoc hoff] at this
        exact this
  | assign v e =>
    intro ν ρa ρ F s ws hc hloc hρ hF g hpc
    simp only [stmtSV] at g ⊢
    have he := Lemmas.expr_sound ν pos epos (hc ν (Lemmas.OffLoc.refl ν)) ρa ρ hρ hloc e F s hF g hpc
    refine ⟨he.1, ?_, fun w hw => absurd hw List.not_mem_nil⟩
    have h1 := AbsEnv.Lemmas.EnvOK.set v ρa ρ _ _ (Lemmas.ValOK.sv ν c he.2) hρ
    exact Lemmas.EnvOK.restrict
      (Lemmas.reloc_of_frame hloc [v.idx] (fun j hj => Env.Lemmas.intAt_set v _ ρ j (by simpa using hj))) _ _ h1
  | setComp v k e =>
    intro ν ρa ρ F s ws hc hloc hρ hF g hpc
    simp only [stmtSV] at g ⊢
    have hc0 := hc ν (Lemmas.OffLoc.refl ν)
    have he := Lemmas.expr_sound ν pos epos hc0 ρa ρ hρ hloc e F _ hF g hpc.2
    have hk := Lemmas.expr_sound ν pos epos hc0 ρa ρ hρ hloc k F s hF
      (Lemmas.expr_good_before ν pos epos cx ρa e F _ g) hpc.1
    refine ⟨⟨hk.1, he.1⟩, ?_, fun w hw => absurd hw List.not_mem_nil⟩
    show EnvOK (reloc ν (ρ.set v _)) _ ρa (ρ.set v _)
    rw [Lemmas.reloc_congr ν (fun j => Env.Lemmas.intAt_set_arr v _ ρ j), Lemmas.reloc_eq_self hloc]
    exact AbsEnv.Lemmas.EnvOK.setFree v ρa ρ hρ _ fun _ => trivial
  | @letMut Γ σ e rest ih =>
    intro ν ρa ρ F s ws hc hloc hρ hF g hpc
    simp only [stmtSV] at g ⊢
    have ge := Lemmas.stmt_good_before ν pos epos cx rest _ _ _ g
    have he := Lemmas.expr_sound ν pos epos (hc ν (Lemmas.OffLoc.refl ν)) ρa ρ hρ hloc e F s hF ge hpc.1
    -- the numbers with the new local
    have hag : ∀ a, notLocIn [Γ.length] a = true →
        reloc (Γ := σ :: Γ) ν (e.eval c ρ, ρ) a = ν a := fun a ha => by
      rw [Lemmas.reloc_tail (Γ := Γ) (σ := σ) ν (e.eval c ρ, ρ) a ha]
      show reloc ν ρ a = ν a
      rw [Lemmas.reloc_eq_self hloc]
    have hoff := Lemmas.offLoc_reloc (Γ := σ :: Γ) ν (e.eval c ρ, ρ)
    have hr := ih (reloc (Γ := σ :: Γ) ν (e.eval c ρ, ρ)) _ (e.eval c ρ, ρ) _ _ ws
      (fun ν' h => hc ν' (Lemmas.OffLoc.trans hoff h)) (Lemmas.locOK_reloc _ _)
      (AbsEnv.Lemmas.EnvOK.cons (Lemmas.SValOK.restrict hag (Lemmas.ValOK.sv ν c he.2))
        (Lemmas.EnvOK.restrict hag ρa ρ hρ))
      (Lemmas.factsOK_restrict hag (Lemmas.factsOK_shift ν _ hF)) (Lemmas.good_offLoc pos epos hoff g) hpc.2
    refine ⟨⟨he.1, hr.1⟩, ?_, fun w hw => ?_⟩
    · have h2 := hr.2.1
      rw [Lemmas.reloc_reloc] at h2
      exact Lemmas.EnvOK.restrict
        (fun a ha => (Lemmas.reloc_tail (Γ := Γ) (σ := σ) ν (rest.eval c (e.eval c ρ, ρ)) a ha).symm) _ _ h2.2
    · have := hr.2.2 w hw
      rw [Lemmas.eval_osize_offLoc hoff] at this
      exact this
  | ite k t e iht ihe =>
    intro ν ρa ρ F s ws hc hloc hρ hF g hpc
    simp only [stmtSV] at g ⊢
    split at g
    case isFalse => exact (Lemmas.not_good_fail ν pos epos g).elim
    case isTrue hkeep =>
      simp only [Bool.and_eq_true] at hkeep
      have gt := Lemmas.stmt_good_before ν pos epos cx e _ _ _ g
      have gk := Lemmas.stmt_good_before ν pos epos cx t _ _ _ gt
      have hk := Lemmas.expr_sound ν pos epos (hc ν (Lemmas.OffLoc.refl ν)) ρa ρ hρ hloc k F s hF gk hpc.1
      have hpb := hpc.2
      cases hkv : k.eval c ρ with
      | true =>
        rw [hkv] at hpb
        have ht := iht ν ρa ρ _ _ ws hc hloc hρ (Lemmas.factsOK_append ν (hk.2.1 hkv) hF) gt hpb
        refine ⟨⟨hk.1, ?_⟩, ?_, fun w hw => ?_⟩
        · rw [hkv]; exact ht.1
        · show EnvOK (reloc ν (bif k.eval c ρ then t.eval c ρ else e.eval c ρ)) _ _
            (bif k.eval c ρ then t.eval c ρ else e.eval c ρ)
          rw [hkv]; exact Lemmas.EnvOK.of_keeps _ _ _ _ hkeep.1 ht.2.1
        · have hw' : w ∈ (bif k.eval c ρ then t.writes c ρ else e.writes c ρ) := hw
          rw [hkv] at hw'
          exact ht.2.2 w hw'
      | false =>
        rw [hkv] at hpb
        have he := ihe ν ρa ρ _ _ ws hc hloc hρ (Lemmas.factsOK_append ν (hk.2.2 hkv) hF) g hpb
        refine ⟨⟨hk.1, ?_⟩, ?_, fun w hw => ?_⟩
        · rw [hkv]; exact he.1
        · show EnvOK (reloc ν (bif k.eval c ρ then t.eval c ρ else e.eval c ρ)) _ _
            (bif k.eval c ρ then t.eval c ρ else e.eval c ρ)
          rw [hkv]; exact Lemmas.EnvOK.of_keeps _ _ _ _ hkeep.2 he.2.1
        · have hw' : w ∈ (bif k.eval c ρ then t.writes c ρ else e.writes c ρ) := hw
          rw [hkv] at hw'
          exact he.2.2 w hw'
  | @forRange Γ lo hi body ih =>
    intro ν ρa ρ F s ws hc hloc hρ hF g hpc
    simp only [stmtSV] at g ⊢
    split at g
    case isFalse => exact (Lemmas.not_good_fail ν pos epos g).elim
    case isTrue hkeep =>
      have hc0 := hc ν (Lemmas.OffLoc.refl ν)
      have gh := Lemmas.stmt_good_before ν pos epos cx body _ _ _ g
      have gl := Lemmas.expr_good_before ν pos epos cx ρa hi F _ gh
      obtain ⟨hplo, hphi, hpbody⟩ := hpc
      have hl := Lemmas.expr_sound ν pos epos hc0 ρa ρ hρ hloc lo F s hF gl hplo
      have hh := Lemmas.expr_sound ν pos epos hc0 ρa ρ hρ hloc hi F _ hF gh hphi
      -- the locals that the body assigns, the atoms that stay, the environment of the loop
      generalize hA : ((Stmt.assigned body).filterMap fun j => if j = 0 then none else some (j - 1)) = A
        at g hkeep ⊢
      generalize hf : notLocIn (Γ.length :: levels Γ.length A) = f at g hkeep ⊢
      have hf1 : ∀ a, f a = true → notLocIn [Γ.length] a = true := fun a ha =>
        (Lemmas.notLocIn_cons (hf ▸ ha)).1
      have hf2 : ∀ a, f a = true → notLocIn (levels Γ.length A) a = true := fun a ha =>
        (Lemmas.notLocIn_cons (hf ▸ ha)).2
      -- one iteration from locals that the invariant describes
      have step : ∀ (j : Nat), j < (hi.eval c ρ - lo.eval c ρ).toNat → ∀ (a : Env R Γ) (ws' : List (Write R S.outs)),
          (∀ i, i ∉ A → a.intAt i = ρ.intAt i) →
          EnvOK (reloc ν a) Γ (restrictEnv f (forget ρa A)) a →
          body.CallsPre c (lo.eval c ρ + (j : Int), a) →
          body.GLoads cx.lz (fun _ {_} b i => c.InBuf b i) c (lo.eval c ρ + (j : Int), a) ws' ∧
          (∀ i, i ∉ A → Env.intAt (body.eval c (lo.eval c ρ + (j : Int), a)).2 i = ρ.intAt i) ∧
          EnvOK (reloc ν (body.eval c (lo.eval c ρ + (j : Int), a)).2) Γ (restrictEnv f (forget ρa A))
            (body.eval c (lo.eval c ρ + (j : Int), a)).2 ∧
          ∀ w ∈ body.writes c (lo.eval c ρ + (j : Int), a), 0 ≤ w.idx ∧ w.idx < (cx.osize w.target.idx).eval ν := by
        intro j hj a ws' hfr ha hpa
        -- the numbers in the body: `ν` on the atoms that stay
        have hin : ∀ x, f x = true →
            reloc (Γ := .int :: Γ) ν (lo.eval c ρ + (j : Int), a) x = ν x := fun x hx => by
          rw [Lemmas.reloc_tail (Γ := Γ) (σ := .int) ν (lo.eval c ρ + (j : Int), a) x (hf1 x hx)]
          exact Lemmas.reloc_of_frame hloc A hfr x (hf2 x hx)
        have hoff := Lemmas.offLoc_reloc (Γ := .int :: Γ) ν (lo.eval c ρ + (j : Int), a)
        have hta : EnvOK (reloc (Γ := .int :: Γ) ν (lo.eval c ρ + (j : Int), a)) Γ
            (restrictEnv f (forget ρa A)) a :=
          Lemmas.EnvOK.restrict'
            (fun x hx => Lemmas.reloc_tail (Γ := Γ) (σ := .int) ν (lo.eval c ρ + (j : Int), a) x (hf1 x hx)) _ _ ha
        have hb := ih (reloc (Γ := .int :: Γ) ν (lo.eval c ρ + (j : Int), a)) _
          ((lo.eval c ρ + (j : Int) : Int), a) [] _ ws'
          (fun ν' h => hc ν' (Lemmas.OffLoc.trans hoff h)) (Lemmas.locOK_reloc _ _)
          (AbsEnv.Lemmas.EnvOK.cons (Lemmas.SValOK.restrict hin (Lemmas.sValOK_loopVar ν hl.2 hh.2 j hj)) hta)
          (Lemmas.factsOK_nil _) (Lemmas.good_offLoc pos epos hoff g) hpa
        refine ⟨hb.1, fun i hi => ?_, ?_, fun w hw => ?_⟩
        · rw [Stmt.Lemmas.intAt_eval_tail c body _ i (hA ▸ hi)]
          exact hfr i hi
        · have h2 := hb.2.1
          rw [Lemmas.reloc_reloc] at h2
          exact Lemmas.EnvOK.restrict'
            (fun x hx => (Lemmas.reloc_tail (Γ := Γ) (σ := .int) ν
              (body.eval c (lo.eval c ρ + (j : Int), a)) x (hf1 x hx)).symm) _ _
            (Lemmas.EnvOK.of_keeps _ _ _ _ hkeep h2.2)
        · have := hb.2.2 w hw
          rw [Lemmas.eval_osize_offLoc hoff] at this
          exact this
      -- the locals after `j` iterations, whose calls satisfy their preconditions
      have hpj : ∀ j : Nat, j < (hi.eval c ρ - lo.eval c ρ).toNat →
          body.CallsPre c (lo.eval c ρ + (j : Int), (forLoop (lo.eval c ρ) j
            (fun i (st : Env R _ × List (Write R S.outs)) =>
              ((body.eval c (i, st.1)).2, st.2 ++ body.writes c (i, st.1))) (ρ, [])).1) := fun j hj => by
        rw [Stmt.Lemmas.writes_loop_fst (lo.eval c ρ) j (fun i a => (body.eval c (i, a)).2)
          (fun i a => body.writes c (i, a)) ρ []]
        exact hpbody j hj
      -- the locals and the stores after `j` iterations
      have inv : ∀ j : Nat, j ≤ (hi.eval c ρ - lo.eval c ρ).toNat →
          (∀ i, i ∉ A → (forLoop (lo.eval c ρ) j (fun i (st : Env R _ × List (Write R S.outs)) =>
              ((body.eval c (i, st.1)).2, st.2 ++ body.writes c (i, st.1))) (ρ, [])).1.intAt i = ρ.intAt i) ∧
          EnvOK (reloc ν (forLoop (lo.eval c ρ) j (fun i (st : Env R _ × List (Write R S.outs)) =>
              ((body.eval c (i, st.1)).2, st.2 ++ body.writes c (i, st.1))) (ρ, [])).1) Γ
            (restrictEnv f (forget ρa A))
            (forLoop (lo.eval c ρ) j (fun i (st : Env R _ × List (Write R S.outs)) =>
              ((body.eval c (i, st.1)).2, st.2 ++ body.writes c (i, st.1))) (ρ, [])).1 ∧
          ∀ w ∈ (forLoop (lo.eval c ρ) j (fun i (st : Env R _ × List (Write R S.outs)) =>
              ((body.eval c (i, st.1)).2, st.2 ++ body.writes c (i, st.1))) (ρ, [])).2,
            0 ≤ w.idx ∧ w.idx < (cx.osize w.target.idx).eval ν := by
        intro j
        induction j with
        | zero =>
          intro _
          refine ⟨fun _ _ => rfl, ?_, fun w hw => absurd hw List.not_mem_nil⟩
          show EnvOK (reloc ν ρ) Γ _ ρ
          rw [Lemmas.reloc_eq_self hloc]
          exact Lemmas.EnvOK.restrict (fun _ _ => rfl) _ _ (AbsEnv.Lemmas.EnvOK.forget (Lemmas.SValOK.none ν) ρ A ρa hρ)
        | succ j ihj =>
          intro hj
          rw [Lemmas.forLoop_succ]
          have hp := ihj (by omega)
          have hs := step j (by omega) _ [] hp.1 hp.2.1 (hpj j (by omega))
          refine ⟨hs.2.1, hs.2.2.1, fun w hw => ?_⟩
          rcases List.mem_append.mp hw with hw | hw
          · exact hp.2.2 w hw
          · exact hs.2.2.2 w hw
      refine ⟨⟨hl.1, hh.1, fun j hj => (step j hj _ _ (inv j (by omega)).1 (inv j (by omega)).2.1
        (hpj j hj)).1⟩, ?_, ?_⟩
      · have e : (forLoop (lo.eval c ρ) (hi.eval c ρ - lo.eval c ρ).toNat (fun i (st : Env R _ × List (Write R S.outs)) =>
              ((body.eval c (i, st.1)).2, st.2 ++ body.writes c (i, st.1))) (ρ, [])).1
            = forLoop (lo.eval c ρ) (hi.eval c ρ - lo.eval c ρ).toNat (fun i ρ => (body.eval c (i, ρ)).2) ρ :=
          Lemmas.forLoop_map Prod.fst _ _ _ _ (fun _ _ => rfl) _
        show EnvOK (reloc ν (forLoop (lo.eval c ρ) (hi.eval c ρ - lo.eval c ρ).toNat
            (fun i ρ => (body.eval c (i, ρ)).2) ρ)) _ _
          (forLoop (lo.eval c ρ) (hi.eval c ρ - lo.eval c ρ).toNat (fun i ρ => (body.eval c (i, ρ)).2) ρ)
        rw [← e]
        exact (inv _ (Nat.le_refl _)).2.1
      · exact (inv _ (Nat.le_refl _)).2.2
  | store b i e =>
    intro ν ρa ρ F s ws hc hloc hρ hF g hpc
    simp only [stmtSV] at g ⊢
    have hc0 := hc ν (Lemmas.OffLoc.refl ν)
    have ge := Lemmas.checkStore_good_before ν pos epos g
    have he := Lemmas.expr_sound ν pos epos hc0 ρa ρ hρ hloc e F _ hF ge hpc.2
    have hi := Lemmas.expr_sound ν pos epos hc0 ρa ρ hρ hloc i F s hF
      (Lemmas.expr_good_before ν pos epos cx ρa e F _ ge) hpc.1
    have hs := Lemmas.checkStore_sound ν pos epos hi.2 g
    refine ⟨⟨hi.1, he.1⟩, ?_, fun w hw => ?_⟩
    · show EnvOK (reloc ν ρ) _ ρa ρ
      rw [Lemmas.reloc_eq_self hloc]
      exact hρ
    · simp only [Stmt.writes, List.mem_singleton] at hw
      subst hw
      exact hs

end Walk

end InBounds

end NumLean.KernelLang
