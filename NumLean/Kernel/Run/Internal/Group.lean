/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.Group
public import NumLean.Kernel.Run.Internal.GroupState
public import NumLean.Kernel.Run.IndependentLemmas

/-!
# The values of a work-group, by work item: proofs

The proofs of the theorems of `Run/GroupLemmas.lean`, in the namespace `Prog.Internal`: the owner of a position of a
shared array (`get_sh_step_of_owner`, from `eq_of_filterMap_nodup` and `key_of_at?`), the three steps *compute,
share, use* (`out_eval_share`), and where the stores of a work item go (`mem_out_step`, `mem_outStores_of_group`);
the keys of a step from its stores (`Write.Internal.sharedKeysAll_eq_filter`, `Stmt.Internal.storeKeys_eq`) and
the independence of a tile program (`Kernel.Internal.independent_of_tileKeys`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Prog.Internal

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {shared : List Ty}

omit [ROps R] [SmallTensorOps R Rt] in
theorem eq_of_filterMap_nodup {α β : Type} (f : α → Option β) :
    ∀ (l : List α) {a b : α} {k : β}, (l.filterMap f).Nodup → a ∈ l → b ∈ l → f a = some k → f b = some k → a = b := by
  intro l
  induction l with
  | nil => intro a b k _ ha; cases ha
  | cons c l ih =>
    intro a b k hnd ha hb hfa hfb
    have hmem : ∀ {x}, x ∈ l → f x = some k → k ∈ l.filterMap f := fun hx hfx => List.mem_filterMap.mpr ⟨_, hx, hfx⟩
    cases hc : f c with
    | none =>
      rw [List.filterMap_cons, hc] at hnd
      rcases List.mem_cons.mp ha with rfl | ha
      · rw [hc] at hfa; cases hfa
      rcases List.mem_cons.mp hb with rfl | hb
      · rw [hc] at hfb; cases hfb
      exact ih hnd ha hb hfa hfb
    | some k' =>
      rw [List.filterMap_cons, hc] at hnd
      obtain ⟨hnot, hnd⟩ := List.nodup_cons.mp hnd
      rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb'
      · rfl
      · rw [hc] at hfa; cases hfa; exact absurd (hmem hb' hfb) hnot
      · rw [hc] at hfb; cases hfb; exact absurd (hmem ha' hfa) hnot
      · exact ih hnd ha' hb' hfa hfb

omit [ROps R] in
/-- A store that puts a value at a position of a shared array has that array and position as its key. -/
theorem key_of_at? {τ : Ty} (v : Var shared τ) (p : Nat) (w : Write R (shared ++ S.outs)) (x : τ.denote R)
    (h : Write.at? v p w = some x) :
    (match Var.split shared w.target with
      | .inl u => some (u.idx, w.idx)
      | .inr _ => none) = some (v.idx, (p : Int)) := by
  unfold Write.at? at h
  split at h
  · rename_i u hs
    simp only [hs]
    split at h
    · rename_i hi
      by_cases e : u.idx = v.idx
      · rw [e, hi]
      · rw [Var.Lemmas.castTo?_ne u v w.val e] at h; cases h
    · cases h
  · cases h

/-- **The owner of a position of a shared array, at one state**: when the stores of the work items of the step
from the state `st` go to different places (`hu`), the value one work item stores at a position inside the array
is what the array holds there after the step. -/
theorem get_sh_step_of_owner_of_nodup (groupSize : Nat) (gdims : List Nat) (params : Env R S.params)
    (bufs : Bufs R S.bufs) (g : Nat) {d : Nat} {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ)
    (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ)
    (hu : ((List.finRange groupSize).flatMap fun lid =>
      Write.sharedKeysAll (S := S) (s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid])).Nodup)
    {τ : Ty} (v : Var shared τ) (p : Nat) (hp : p < (Bufs.get v st.sh).size) (lid : Fin groupSize)
    (w : Write R (shared ++ S.outs)) (hw : w ∈ s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid])
    (x : τ.denote R) (hx : Write.at? v p w = some x) :
    (Bufs.get v ((Prog.step s).eval groupSize gdims params bufs g δ st).sh).get p = x := by
  rw [(get_sh_step groupSize gdims params bufs g s δ st v p hp).2]
  have hwl : w ∈ (List.finRange groupSize).flatMap fun lid =>
      s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid] :=
    List.mem_flatMap.mpr ⟨lid, List.mem_finRange lid, hw⟩
  refine valueAt_of_forall v p _ x (fun w' hw' y hy => ?_) ⟨w, hwl, by rw [hx]; rfl⟩ _
  have hnd := hu
  simp only [Write.sharedKeysAll, ← List.filterMap_flatMap] at hnd
  have e := eq_of_filterMap_nodup _ _ hnd hw' hwl (key_of_at? v p w' y hy) (key_of_at? v p w x hx)
  subst e
  rw [hx] at hy
  exact (Option.some.inj hy).symm

/-- **The owner of a position of a shared array**: in a safe step (`Stmt.StepSafe`, the stores go to different
places from every state), the value one work item stores at a position inside the array is what the array holds
there after the step. -/
theorem get_sh_step_of_owner (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs)
    (g : Nat) {d : Nat} {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ) (δ : Env R (counters d))
    (st : GroupState R shared S.outs groupSize Γ) (hsafe : Stmt.StepSafe groupSize gdims params bufs g s)
    {τ : Ty} (v : Var shared τ) (p : Nat) (hp : p < (Bufs.get v st.sh).size) (lid : Fin groupSize)
    (w : Write R (shared ++ S.outs)) (hw : w ∈ s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid])
    (x : τ.denote R) (hx : Write.at? v p w = some x) :
    (Bufs.get v ((Prog.step s).eval groupSize gdims params bufs g δ st).sh).get p = x :=
  get_sh_step_of_owner_of_nodup groupSize gdims params bufs g s δ st (hsafe δ st.sh st.pv) v p hp lid w hw x hx

/-- **Compute, share, use**: three steps of a group. In the first every work item computes its private
variables (`ρ lid`) and stores nothing; in the second it stores `W lid` (a safe step, no store to an output) and
assigns nothing; in the third it reads the shared arrays and stores to the outputs. The stores of the group to the
outputs are those of the third step from any shared arrays that hold what the second stored. -/
theorem out_eval_share (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs)
    (g : Nat) {d : Nat} {Γ : List Ty} (s₀ s₁ s₂ : Stmt (stepSig S shared d) Γ) (δ : Env R (counters d))
    (st : GroupState R shared S.outs groupSize Γ) (ρ : Fin groupSize → Env R Γ)
    (W : Fin groupSize → List (Write R (shared ++ S.outs))) (O : Fin groupSize → List (Write R S.outs))
    (h₀ : ∀ (sh : Bufs R shared) (lid : Fin groupSize),
      s₀.eval (stepCtx gdims params bufs g δ sh lid.val) st.pv[lid] = ρ lid ∧
      s₀.writes (stepCtx gdims params bufs g δ sh lid.val) st.pv[lid] = [])
    (h₁ : ∀ (sh : Bufs R shared) (lid : Fin groupSize),
      s₁.eval (stepCtx gdims params bufs g δ sh lid.val) (ρ lid) = ρ lid ∧
      s₁.writes (stepCtx gdims params bufs g δ sh lid.val) (ρ lid) = W lid)
    (hsafe : Stmt.StepSafe groupSize gdims params bufs g s₁) (hW : ∀ lid, Write.toOuts (S := S) (W lid) = [])
    (h₂ : ∀ sh : Bufs R shared, Prog.SharedHolds st.sh sh W → ∀ lid : Fin groupSize,
      Write.toOuts (S := S) (s₂.writes (stepCtx gdims params bufs g δ sh lid.val) (ρ lid)) = O lid) :
    ((Prog.step s₂).eval groupSize gdims params bufs g δ
        ((Prog.step s₁).eval groupSize gdims params bufs g δ
          ((Prog.step s₀).eval groupSize gdims params bufs g δ st))).out
      = st.out ++ (List.finRange groupSize).flatMap O := by
  set st₁ := (Prog.step s₀).eval groupSize gdims params bufs g δ st with hst₁
  set st₂ := (Prog.step s₁).eval groupSize gdims params bufs g δ st₁ with hst₂
  have hpv₁ : ∀ lid : Fin groupSize, st₁.pv[lid] = ρ lid := fun lid =>
    (pv_eval_step groupSize gdims params bufs g s₀ δ st lid.val lid.isLt).trans (h₀ st.sh lid).1
  have hpv₂ : ∀ lid : Fin groupSize, st₂.pv[lid] = ρ lid := fun lid =>
    (pv_eval_step groupSize gdims params bufs g s₁ δ st₁ lid.val lid.isLt).trans (by
      show s₁.eval _ st₁.pv[lid] = _
      rw [hpv₁ lid]
      exact (h₁ st₁.sh lid).1)
  have hsz₁ : ∀ {τ : Ty} (v : Var shared τ), (Bufs.get v st₁.sh).size = (Bufs.get v st.sh).size := fun v =>
    size_sh_eval groupSize gdims params bufs g v (Prog.step s₀) δ st
  have hholds : Prog.SharedHolds st.sh st₂.sh W := by
    refine ⟨fun v => (size_sh_eval groupSize gdims params bufs g v (Prog.step s₁) δ st₁).trans (hsz₁ v), ?_⟩
    intro τ v p hp lid w hw x hx
    refine get_sh_step_of_owner groupSize gdims params bufs g s₁ δ st₁ hsafe v p (by rw [hsz₁]; exact hp) lid w ?_ x hx
    show w ∈ s₁.writes _ st₁.pv[lid]
    rw [hpv₁ lid, (h₁ st₁.sh lid).2]
    exact hw
  rw [out_eval_step, out_eval_step, out_eval_step]
  have e₀ : ((List.finRange groupSize).flatMap fun lid : Fin groupSize =>
      Write.toOuts (S := S) (s₀.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid])) = [] :=
    List.flatMap_eq_nil_iff.mpr fun lid _ => by rw [(h₀ st.sh lid).2]; rfl
  have e₁ : ((List.finRange groupSize).flatMap fun lid : Fin groupSize =>
      Write.toOuts (S := S) (s₁.writes (stepCtx gdims params bufs g δ st₁.sh lid.val) st₁.pv[lid])) = [] :=
    List.flatMap_eq_nil_iff.mpr fun lid _ => by rw [hpv₁ lid, (h₁ st₁.sh lid).2]; exact hW lid
  have e₂ : ((List.finRange groupSize).flatMap fun lid : Fin groupSize =>
      Write.toOuts (S := S) (s₂.writes (stepCtx gdims params bufs g δ st₂.sh lid.val) st₂.pv[lid]))
      = (List.finRange groupSize).flatMap O :=
    List.flatMap_congr fun lid _ => by rw [hpv₂ lid]; exact h₂ st₂.sh hholds lid
  rw [e₀, e₁, e₂, List.append_nil, List.append_nil]

/-- A store of the last step of a group is among the stores of the group. -/
theorem mem_out_step (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat)
    {d : Nat} {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ) (δ : Env R (counters d))
    (st : GroupState R shared S.outs groupSize Γ) (lid : Fin groupSize) (w : Write R S.outs)
    (hw : w ∈ Write.toOuts (S := S) (s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid])) :
    w ∈ ((Prog.step s).eval groupSize gdims params bufs g δ st).out := by
  rw [out_eval_step]
  exact List.mem_append_right _ (List.mem_flatMap.mpr ⟨lid, List.mem_finRange lid, hw⟩)

end Prog.Internal

/-- A scalar that a store of the group `g` puts into the output `j` is a store of the launch to it. -/
theorem Kernel.Internal.mem_outStores_of_group {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type}
    [SmallTensorOps R Rt] (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims : List Nat)
    (j g : Nat) (hg : g < axesSize gdims) (w : Write R k.sig.outs) (hw : w ∈ k.evalGroup params bufs gdims g)
    (e : Int × R) (he : e ∈ Write.scalarsAt j w) : e ∈ k.outStores params bufs gdims j :=
  List.mem_flatMap.mpr ⟨w, List.mem_flatMap.mpr ⟨g, List.mem_range.mpr hg, hw⟩, he⟩

/-- The destinations of the stores to shared arrays are those of the stores whose buffer is one of the first. -/
theorem Write.Internal.sharedKeysAll_eq_filter {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    {S : Sig} {shared : List Ty} (ws : List (Write R (shared ++ S.outs))) :
    Write.sharedKeysAll (S := S) ws
      = (ws.filter fun w => decide (w.target.idx < shared.length)).map fun w => (w.target.idx, w.idx) := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    have hs := Var.Lemmas.split_idx shared w.target
    unfold Write.sharedKeysAll at ih ⊢
    rw [List.filterMap_cons, ih, List.filter_cons]
    revert hs
    cases Var.split shared w.target with
    | inl u =>
      intro hs
      simp only [hs.2, decide_true, ite_true, List.map_cons, hs.1]
    | inr u =>
      intro hs
      have : ¬ w.target.idx < shared.length := by omega
      simp only [this, decide_false, Bool.false_eq_true, ite_false]

/-! ### The keys of the stores of a statement -/

section Keys

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {T : Sig}

/-- The stores of a statement to the first `m` buffers, as (buffer, index), are `Stmt.storeKeys`. -/
theorem Stmt.Internal.storeKeys_eq (c : Ctx R T) (m : Nat) : ∀ {Γ : List Ty} (s : Stmt T Γ) (ρ : Env R Γ),
    ((s.writes c ρ).filter fun w => decide (w.target.idx < m)).map (fun w => (w.target.idx, w.idx))
      = s.storeKeys c m ρ
  | _, .skip, _ => rfl
  | _, .seq a b, ρ => by
    simp only [Stmt.writes, Stmt.storeKeys, List.filter_append, List.map_append]
    rw [Stmt.Internal.storeKeys_eq c m a ρ, Stmt.Internal.storeKeys_eq c m b]
  | _, .assign _ _, _ => rfl
  | _, .setComp _ _ _, _ => rfl
  | _, .letMut e rest, ρ => Stmt.Internal.storeKeys_eq c m rest _
  | _, .ite k t e, ρ => by
    simp only [Stmt.writes, Stmt.storeKeys]
    cases k.eval c ρ
    · exact Stmt.Internal.storeKeys_eq c m e ρ
    · exact Stmt.Internal.storeKeys_eq c m t ρ
  | _, .forRange lo hi body, ρ => by
    simp only [Stmt.writes, Stmt.storeKeys]
    let F : List (Write R T.outs) → List (Nat × Int) := fun ws =>
      (ws.filter fun w => decide (w.target.idx < m)).map (fun w => (w.target.idx, w.idx))
    have key := NumLean.KernelLang.Lemmas.forLoop_map (fun st : Env R _ × List (Write R T.outs) => (st.1, F st.2))
      (lo.eval c ρ) ((hi.eval c ρ) - (lo.eval c ρ)).toNat
      (fun i (st : Env R _ × List (Write R T.outs)) => ((body.eval c (i, st.1)).2, st.2 ++ body.writes c (i, st.1)))
      (fun i (st : Env R _ × List (Nat × Int)) => ((body.eval c (i, st.1)).2, st.2 ++ body.storeKeys c m (i, st.1)))
      (fun i st => by
        simp only [F, List.filter_append, List.map_append, Prod.mk.injEq, true_and]
        rw [Stmt.Internal.storeKeys_eq c m body])
      (ρ, [])
    exact congrArg Prod.snd key
  | _, .store b i e, ρ => by
    by_cases hb : b.idx < m <;> simp [Stmt.writes, Stmt.storeKeys, hb]

end Keys

/-! ### The independence of a tile program -/

/-- A destination of a work item of a tile is a scalar of its cell, and the work item owns one. -/
theorem Kernel.Internal.mem_tileKeys {L w : Nat} {n : Int} {g : Nat} {lid : Fin L} {x : Int}
    (hx : x ∈ Kernel.tileKeys L w n g lid) :
    lid.val < L - 1 ∧ ∃ c : Nat, c < w ∧ x = ((w * (g * (L - 1) + lid.val) + c : Nat) : Int) := by
  have hL : ((L : Int) - 1) = ((L - 1 : Nat) : Int) := by have := lid.isLt; omega
  unfold Kernel.tileKeys at hx
  rw [hL] at hx
  split_ifs at hx with h
  · refine ⟨by omega, ?_⟩
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hx
    exact ⟨c, List.mem_range.mp hc, by push_cast; ring⟩
  · simp at hx

/-- Two cells `g K + a` and `h K + b` with `a, b < K` are the same only in the same group, at the same offset. -/
theorem Kernel.Internal.group_of_cell {K g h a b : Nat} (ha : a < K) (hb : b < K) (e : g * K + a = h * K + b) :
    g = h ∧ a = b := by
  have hK : 0 < K := by omega
  have hg : (g * K + a) / K = g := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hK, Nat.div_eq_of_lt ha, Nat.zero_add]
  have hh : (h * K + b) / K = h := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hK, Nat.div_eq_of_lt hb, Nat.zero_add]
  have : g = h := by rw [← hg, ← hh, e]
  subst this
  exact ⟨rfl, by omega⟩

/-- **The launch of a tile program is independent** (`Kernel.Lemmas.independent_of_tileKeys`). -/
theorem Kernel.Internal.independent_of_tileKeys {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type}
    [SmallTensorOps R Rt] (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (L w : Nat)
    (n : Int) (groups m : Nat)
    (hrace : ∀ g, g < groups → k.body.RaceFree k.groupSize [groups] params bufs g () k.initState)
    (hk : ∀ g, ((k.evalGroup params bufs [groups] g).flatMap (Write.scalarsAt 0)).map Prod.fst
      = (List.finRange L).flatMap (Kernel.tileKeys L w n g)) :
    k.Independent params bufs [groups] m := by
  refine Kernel.Lemmas.independent_of (fun g hg => hrace g hg) ?_
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine Stores.Lemmas.independent_flatMap _ _ List.nodup_range (fun g _ => ?_)
    (fun i _ j _ a ha b hb _ hab => ?_)
  · unfold Stores.Independent
    refine List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) ?_
    rw [hk, List.nodup_flatMap]
    refine ⟨fun lid _ => ?_, ?_⟩
    · unfold Kernel.tileKeys
      split_ifs
      · refine List.Nodup.map (fun c c' e => ?_) List.nodup_range
        simpa using e
      · exact List.nodup_nil
    · refine List.Nodup.pairwise_of_forall_ne (List.nodup_finRange L) fun la _ lb _ hne x hx hx' => hne ?_
      obtain ⟨hla, ca, hca, rfl⟩ := Kernel.Internal.mem_tileKeys hx
      obtain ⟨hlb, cb, hcb, e⟩ := Kernel.Internal.mem_tileKeys hx'
      have e' : (g * (L - 1) + la.val) * w + ca = (g * (L - 1) + lb.val) * w + cb := by
        have := e; rw [Nat.mul_comm _ w, Nat.mul_comm _ w]; exact_mod_cast this
      have := (Kernel.Internal.group_of_cell hca hcb e').1
      exact Fin.ext (by omega)
  · have ha' : a.1 ∈ (List.finRange L).flatMap (Kernel.tileKeys L w n i) := hk i ▸ List.mem_map_of_mem ha
    have hb' : b.1 ∈ (List.finRange L).flatMap (Kernel.tileKeys L w n j) := hk j ▸ List.mem_map_of_mem hb
    obtain ⟨la, _, hla⟩ := List.mem_flatMap.mp ha'
    obtain ⟨lb, _, hlb⟩ := List.mem_flatMap.mp hb'
    obtain ⟨hla', ca, hca, ea⟩ := Kernel.Internal.mem_tileKeys hla
    obtain ⟨hlb', cb, hcb, eb⟩ := Kernel.Internal.mem_tileKeys hlb
    rw [hab, eb] at ea
    have e : (j * (L - 1) + lb.val) * w + cb = (i * (L - 1) + la.val) * w + ca := by
      rw [Nat.mul_comm _ w, Nat.mul_comm _ w]; exact_mod_cast ea
    have e2 := (Kernel.Internal.group_of_cell hcb hca e).1
    exact (Kernel.Internal.group_of_cell hla' hlb' (by omega : i * (L - 1) + la.val = j * (L - 1) + lb.val)).1

end NumLean.KernelLang
