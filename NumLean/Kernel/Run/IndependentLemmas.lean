/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.StoresLemmas
public import NumLean.Kernel.Run.BuffersLemmas
public import NumLean.Kernel.Run.Independent
public import NumLean.Kernel.Run.Internal.GroupState
public import NumLean.Kernel.IR.EvalLemmas

/-!
# Lemmas about race-freedom and independence


In the namespace `Prog.Lemmas`:

* `raceFree_of_allSteps`: **a program whose steps are all safe is race-free**, from any state. So the stores to
  shared arrays are checked step by step, without running the program;
* `sharedKeysAll_eq`: the destinations of the stores to shared arrays, by indices (it computes on a concrete list);
* `stepSafe_of_noShared`: a step that stores to no shared array is safe (decided from the statement);
* `stepSafe_of_disjoint`: a step is safe when the destinations of one work item are different from each other and
  from those of every other work item;
* `eval_skip`, `eval_seq`, `eval_letMut`: `Prog.eval` at the constructors; `out_eval_letMut`, `out_eval_step`: the stores to the
  outputs after a declaration and after a step;
* `out_eval_of_noOut`: a program without stores to the outputs leaves them as they are;
* `eval_forRange_inv`: the invariant of a loop of the group, by the number of iterations; `pv_eval_step`: the
  private variables after a step;
* `size_sh_eval`: a program does not change the size of a shared array;
* `get_sh_step`: **what a shared array holds after a step**, the value of the last store that goes to the location
  (`Write.valueAt`); `valueAt_of_forall` (the unique writer) and `valueAt_of_none` compute it;
  `foldl_applyShared`: the stores of the elements of a list, one after the other.

The lemmas about the state of a group are proved in `Run/Internal/GroupState.lean`.

* `independent_of`, `independent_out`: `Kernel.Independent` (independence for the one output `0`) from and to
  the race-freedom and the independence of the stores to the output `0`; `independentAll_cons`;
* `independent_of_groups`: `Kernel.Independent` from each group on its own and a destination that determines its
  group (for groups that store where tables say: disjoint ranges of the tables).

`Stores.Lemmas.independent_flatMap`: lists of stores indexed by a list (the groups, the work items) are independent
together when each is and a destination determines the index.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Prog.Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {shared : List Ty}

/-! ### The state of a group, step by step (proved in `Run/Internal/GroupState.lean`) -/

omit [ROps R] in
/-- **The destinations of the stores to shared arrays, by indices**: the stores whose buffer is one of the first
`shared.length` writable buffers, each with the position of its buffer and its index. On a concrete list of stores
this computes by `simp [Var.idx]`. -/
theorem sharedKeysAll_eq (ws : List (Write R (shared ++ S.outs))) :
    Write.sharedKeysAll ws
      = (ws.filter fun w => decide (w.target.idx < shared.length)).map fun w => (w.target.idx, w.idx) :=
  Internal.sharedKeysAll_eq ws

theorem eval_skip (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat} {Γ : List Ty}
    (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ) :
    (Prog.skip : Prog S shared d Γ).eval groupSize gdims params bufs g δ st = st :=
  Internal.eval_skip groupSize gdims params bufs g δ st

theorem eval_seq (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat} {Γ : List Ty}
    (a b : Prog S shared d Γ) (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ) :
    (Prog.seq a b).eval groupSize gdims params bufs g δ st
      = b.eval groupSize gdims params bufs g δ (a.eval groupSize gdims params bufs g δ st) :=
  Internal.eval_seq groupSize gdims params bufs g a b δ st

/-- The private variables after a step: every work item runs the statement on its own, with the shared arrays of
the beginning of the step. -/
theorem pv_eval_step (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ) (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ)
    (lid : Nat) (h : lid < groupSize) :
    ((Prog.step s).eval groupSize gdims params bufs g δ st).pv[lid]
      = s.eval (stepCtx gdims params bufs g δ st.sh lid) st.pv[lid] :=
  Internal.pv_eval_step groupSize gdims params bufs g s δ st lid h

/-- **The invariant of a loop of the group, by the number of iterations**: with `l` and `h` the values of the
bounds, what holds before the loop for `0` and is carried from `k` to `k + 1` by the iteration with the counter
`l + k` holds after the loop for `(h - l).toNat`. -/
theorem eval_forRange_inv (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} (lo hi : Expr (uniformSig S d) [] .int) (body : Prog S shared (d + 1) Γ) (δ : Env R (counters d))
    (st : GroupState R shared S.outs groupSize Γ) (P : Nat → GroupState R shared S.outs groupSize Γ → Prop) (h0 : P 0 st)
    (hs : ∀ k st', k < ((hi.eval (uniformCtx gdims params bufs g δ) () : Int)
          - (lo.eval (uniformCtx gdims params bufs g δ) () : Int)).toNat → P k st' →
        P (k + 1) (body.eval groupSize gdims params bufs g
          (((lo.eval (uniformCtx gdims params bufs g δ) () : Int) + k, δ)) st')) :
    P ((hi.eval (uniformCtx gdims params bufs g δ) () : Int) - (lo.eval (uniformCtx gdims params bufs g δ) () : Int)).toNat
      ((Prog.forRange lo hi body).eval groupSize gdims params bufs g δ st) :=
  Internal.eval_forRange_inv groupSize gdims params bufs g lo hi body δ st P h0 hs

/-- A private variable: the rest runs with it, then it goes out of scope. -/
theorem eval_letMut (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} {τ : Ty} (e : Expr (stepSig S shared d) Γ τ) (rest : Prog S shared d (τ :: Γ))
    (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ) :
    (Prog.letMut e rest).eval groupSize gdims params bufs g δ st
      = { rest.eval groupSize gdims params bufs g δ
            { st with pv := Vector.ofFn fun lid : Fin groupSize =>
                (e.eval (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid], st.pv[lid]) } with
          pv := (rest.eval groupSize gdims params bufs g δ
            { st with pv := Vector.ofFn fun lid : Fin groupSize =>
                (e.eval (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid], st.pv[lid]) }).pv.map (·.2) } :=
  Internal.eval_letMut groupSize gdims params bufs g e rest δ st

/-- The stores to the outputs after a private variable is declared: those of the rest, from the state with the
variable. -/
theorem out_eval_letMut (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} {τ : Ty} (e : Expr (stepSig S shared d) Γ τ) (rest : Prog S shared d (τ :: Γ))
    (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ) :
    ((Prog.letMut e rest).eval groupSize gdims params bufs g δ st).out
      = (rest.eval groupSize gdims params bufs g δ
          { st with pv := Vector.ofFn fun lid : Fin groupSize =>
              (e.eval (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid], st.pv[lid]) }).out :=
  Internal.out_eval_letMut groupSize gdims params bufs g e rest δ st

/-- The stores to the outputs after a step: those before it, then those the work items issue in the step, in the
order of the local index. -/
theorem out_eval_step (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ) (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ) :
    ((Prog.step s).eval groupSize gdims params bufs g δ st).out
      = st.out ++ (List.finRange groupSize).flatMap fun lid =>
          Write.toOuts (S := S) (s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid]) :=
  Internal.out_eval_step groupSize gdims params bufs g s δ st

/-- **A program without stores to the outputs leaves the stores to the outputs as they are.** `Prog.noOut` is
computed from the program, so the hypothesis is proved by `rfl` or `by decide`. -/
theorem out_eval_of_noOut (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} (w : Prog S shared d Γ) (h : w.noOut = true) :
    ∀ (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ),
      (w.eval groupSize gdims params bufs g δ st).out = st.out :=
  Internal.out_eval_of_noOut groupSize gdims params bufs g w h

omit [ROps R] in
/-- The stores of the elements of a list, one after the other. -/
theorem foldl_applyShared {ι : Type} (f : ι → List (Write R (shared ++ S.outs))) (l : List ι) :
    ∀ sh : Bufs R shared, l.foldl (fun sh i => Write.applyShared sh (f i)) sh = Write.applyShared sh (l.flatMap f) :=
  Internal.foldl_applyShared f l

/-- **What a shared array holds after a step**: at a position inside the array, the value of the last store of
the step that goes there (`Write.valueAt` of the stores of all work items, in the order of the local index), and
the value before the step when there is none. The sizes do not change. -/
theorem get_sh_step (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ) (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ)
    {τ : Ty} (v : Var shared τ) (p : Nat) (hp : p < (Bufs.get v st.sh).size) :
    (Bufs.get v ((Prog.step s).eval groupSize gdims params bufs g δ st).sh).size = (Bufs.get v st.sh).size ∧
    (Bufs.get v ((Prog.step s).eval groupSize gdims params bufs g δ st).sh).get p
      = Write.valueAt v p ((Bufs.get v st.sh).get p)
          ((List.finRange groupSize).flatMap fun lid => s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid]) :=
  Internal.get_sh_step groupSize gdims params bufs g s δ st v p hp

/-- **A program does not change the size of a shared array.** -/
theorem size_sh_eval (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {τ : Ty}
    (v : Var shared τ) {d : Nat} {Γ : List Ty} (w : Prog S shared d Γ) :
    ∀ (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ),
      (Bufs.get v (w.eval groupSize gdims params bufs g δ st).sh).size = (Bufs.get v st.sh).size :=
  Internal.size_sh_eval groupSize gdims params bufs g v w

omit [ROps R] in
/-- No store of the list goes to the location: it keeps its value. -/
theorem valueAt_of_none {τ : Ty} (v : Var shared τ) (p : Nat) (ws : List (Write R (shared ++ S.outs)))
    (h : ∀ w ∈ ws, Write.at? v p w = none) (old : τ.denote R) : Write.valueAt v p old ws = old :=
  Internal.valueAt_of_none v p ws h old

omit [ROps R] in
/-- **The unique writer**: when some store of the list goes to the location and every store that goes there has
the value `x`, the location holds `x`. -/
theorem valueAt_of_forall {τ : Ty} (v : Var shared τ) (p : Nat) (ws : List (Write R (shared ++ S.outs)))
    (x : τ.denote R) (h : ∀ w ∈ ws, ∀ y, Write.at? v p w = some y → y = x)
    (hex : ∃ w ∈ ws, (Write.at? v p w).isSome) (old : τ.denote R) : Write.valueAt v p old ws = x :=
  Internal.valueAt_of_forall v p ws x h hex old

/-! ### Race freedom -/

/-- **A program whose steps are all safe is race-free**, from any state. -/
theorem raceFree_of_allSteps (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} (w : Prog S shared d Γ)
    (h : w.AllSteps (fun s => Stmt.StepSafe groupSize gdims params bufs g s)) :
    ∀ (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ), w.RaceFree groupSize gdims params bufs g δ st := by
  induction w with
  | skip => intro δ st; trivial
  | seq a b iha ihb => intro δ st; exact ⟨iha h.1 δ st, ihb h.2 δ _⟩
  | step s =>
    intro δ st
    have hs := h δ st.sh st.pv
    simp only [Prog.RaceFree, Write.sharedKeys]
    rw [← List.filter_flatMap]
    exact hs.filter _
  | letMut e rest ih => intro δ st; exact ih h δ _
  | forRange lo hi body ih => intro δ st k _; exact ih h _ _

/-- **A step that stores to no shared array is safe.** `Stmt.sharedStores` is computed from the statement, so the
hypothesis is proved by `rfl` or `by decide`. -/
theorem stepSafe_of_noShared (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ) (h : s.sharedStores = []) :
    Stmt.StepSafe groupSize gdims params bufs g s := by
  intro δ sh pv
  have e : ∀ lid : Fin groupSize,
      Write.sharedKeysAll (s.writes (stepCtx gdims params bufs g δ sh lid.val) pv[lid]) = [] := by
    intro lid
    refine List.filterMap_eq_nil_iff.mpr fun w hw => ?_
    cases hs : Var.split shared w.target with
    | inr _ => rfl
    | inl u =>
      exfalso
      have hlt := Var.Lemmas.split_inl shared w.target u hs
      have hm := Stmt.Lemmas.writes_target_mem _ s _ w hw
      have : w.target.idx ∈ s.sharedStores := by
        unfold Stmt.sharedStores
        rw [List.mem_eraseDups, List.mem_filter]
        exact ⟨hm, by simpa using hlt⟩
      rw [h] at this
      cases this
  have e' : ((List.finRange groupSize).flatMap fun lid =>
      Write.sharedKeysAll (s.writes (stepCtx gdims params bufs g δ sh lid.val) pv[lid])) = [] :=
    List.flatMap_eq_nil_iff.mpr fun lid _ => e lid
  rw [e']
  exact List.nodup_nil

/-- A step is safe when the destinations of one work item are different from each other, and a destination
determines the work item. -/
theorem stepSafe_of_disjoint (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat}
    {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ)
    (h1 : ∀ (δ : Env R (counters d)) (sh : Bufs R shared) (ρ : Env R Γ) (lid : Fin groupSize),
      (Write.sharedKeysAll (s.writes (stepCtx gdims params bufs g δ sh lid.val) ρ)).Nodup)
    (h2 : ∀ (δ : Env R (counters d)) (sh : Bufs R shared) (ρ ρ' : Env R Γ) (lid lid' : Fin groupSize) (k : Nat × Int),
      k ∈ Write.sharedKeysAll (s.writes (stepCtx gdims params bufs g δ sh lid.val) ρ) →
      k ∈ Write.sharedKeysAll (s.writes (stepCtx gdims params bufs g δ sh lid'.val) ρ') → lid = lid') :
    Stmt.StepSafe groupSize gdims params bufs g s := by
  intro δ sh pv
  rw [List.nodup_flatMap]
  refine ⟨fun lid _ => h1 δ sh _ lid, ?_⟩
  refine List.Nodup.pairwise_of_forall_ne (List.nodup_finRange groupSize) fun lid _ lid' _ hne => ?_
  intro k hk hk'
  exact hne (h2 δ sh _ _ lid lid' k hk hk')

end Prog.Lemmas

/-- Lists of stores, one per element of a list without duplicates, are independent together when each is and a
destination inside the output determines the element. -/
theorem Stores.Lemmas.independent_flatMap {α ι : Type} {m : Nat} (l : List ι) (f : ι → List (Int × α))
    (hl : l.Nodup) (h1 : ∀ i ∈ l, Stores.Independent m (f i))
    (h2 : ∀ i ∈ l, ∀ j ∈ l, ∀ a ∈ f i, ∀ b ∈ f j, Stores.InB m a.1 → a.1 = b.1 → i = j) :
    Stores.Independent m (l.flatMap f) := by
  unfold Stores.Independent
  rw [List.filter_flatMap, List.map_flatMap, List.nodup_flatMap]
  refine ⟨fun i hi => h1 i hi, ?_⟩
  refine List.Nodup.pairwise_of_forall_ne hl fun i hi j hj hne => ?_
  intro d hd hd'
  obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hd
  obtain ⟨b, hb, hab⟩ := List.mem_map.mp hd'
  have ha' := List.mem_filter.mp ha
  have hb' := List.mem_filter.mp hb
  exact hne (h2 i hi j hj a ha'.1 b hb'.1 (by simpa using ha'.2) hab.symm)

/-- Nested lists of a table, as the list over the pairs. -/
theorem Lemmas.flatMap_flatMap_product {α β γ : Type} (l₁ : List α) (l₂ : List β) (f : α → β → List γ) :
    (l₁.flatMap fun a => l₂.flatMap fun b => f a b) = (l₁ ×ˢ l₂).flatMap fun p => f p.1 p.2 := by
  simp [SProd.sprod, List.product, List.flatMap_assoc, List.flatMap_map]

/-- Stores given one per index under a condition are independent when the destination determines the index. -/
theorem Stores.Lemmas.independent_flatMap_ite {α ι : Type} {m : Nat} (l : List ι) (hl : l.Nodup) (c : ι → Prop)
    [DecidablePred c] (d : ι → Int) (x : ι → α)
    (hinj : ∀ i ∈ l, ∀ j ∈ l, c i → c j → d i = d j → i = j) :
    Stores.Independent m (l.flatMap fun i => if c i then [(d i, x i)] else []) := by
  refine Stores.Lemmas.independent_flatMap l _ hl (fun i _ => ?_) (fun i hi j hj a ha b hb _ hab => ?_)
  · unfold Stores.Independent
    refine List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) ?_
    split <;> simp
  · split at ha
    · split at hb
      · rw [List.mem_singleton.mp ha, List.mem_singleton.mp hb] at hab
        exact hinj i hi j hj ‹_› ‹_› hab
      · cases hb
    · cases ha
/-- A step that stores only to outputs stores to no shared array. -/
theorem Prog.Lemmas.sharedStores_eq_nil {S : Sig} {shared : List Ty} {d : Nat} {Γ : List Ty}
    (s : Stmt (stepSig S shared d) Γ) (h : s.storesTo.all (fun x => !decide (x < shared.length)) = true) :
    s.sharedStores = [] := by
  unfold Stmt.sharedStores
  have : s.storesTo.filter (fun x => decide (x < shared.length)) = [] := by
    refine List.filter_eq_nil_iff.mpr fun x hx => ?_
    have := List.all_eq_true.mp h x hx
    simpa using this
  rw [this]
  rfl

/-! ### Independence -/

section AllOutputs

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- **Independence of a launch with one output**, from the race-freedom and the independence of the stores to
the output `0`. -/
theorem Kernel.Lemmas.independent_of {k : Kernel} {params : Env R k.sig.params} {bufs : Bufs R k.sig.bufs}
    {gdims : List Nat} {m : Nat}
    (hrace : ∀ g, g < axesSize gdims → k.body.RaceFree k.groupSize gdims params bufs g () k.initState)
    (h : Stores.Independent m (k.outStores params bufs gdims 0)) :
    k.Independent params bufs gdims m :=
  ⟨hrace, fun j hj => by
    have : j = 0 := by simpa using hj
    subst this
    exact h⟩

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- The stores of an independent launch to its output `0` are independent. -/
theorem Kernel.Lemmas.independent_out {k : Kernel} {params : Env R k.sig.params} {bufs : Bufs R k.sig.bufs}
    {gdims : List Nat} {m : Nat} (h : k.Independent params bufs gdims m) :
    Stores.Independent m (k.outStores params bufs gdims 0) :=
  h.2 0 (by simp)

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- Independence for every output, from the race-freedom and the independence of each output. -/
theorem Kernel.Lemmas.independentAll_cons (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims : List Nat) (m : Nat) (ms : List Nat)
    (hrace : ∀ g, g < axesSize gdims →
      k.body.RaceFree k.groupSize gdims params bufs g () k.initState)
    (h : ∀ (j : Nat) (hj : j < (m :: ms).length), Stores.Independent (m :: ms)[j] (k.outStores params bufs gdims j)) :
    k.IndependentAll params bufs gdims (m :: ms) := ⟨hrace, h⟩

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- **A launch whose groups store to their own places is independent** (one output): in every group the stores to
shared arrays are race-free (`hrace`) and the stores to the output go to different places (`hgroup`), and a
destination inside the output determines the group that stores to it (`hsep`). For a kernel whose groups store
where tables say (`out[off[blk[gid]] + lid]`), `hsep` is a fact about the tables: their ranges are disjoint. -/
theorem Kernel.Lemmas.independent_of_groups {k : Kernel} {params : Env R k.sig.params} {bufs : Bufs R k.sig.bufs}
    {gdims : List Nat} {m : Nat}
    (hrace : ∀ g, g < axesSize gdims → k.body.RaceFree k.groupSize gdims params bufs g () k.initState)
    (hgroup : ∀ g, g < axesSize gdims →
      Stores.Independent m ((k.evalGroup params bufs gdims g).flatMap (Write.scalarsAt 0)))
    (hsep : ∀ g g', g < axesSize gdims → g' < axesSize gdims →
      ∀ a ∈ (k.evalGroup params bufs gdims g).flatMap (Write.scalarsAt 0),
      ∀ b ∈ (k.evalGroup params bufs gdims g').flatMap (Write.scalarsAt 0),
        Stores.InB m a.1 → a.1 = b.1 → g = g') :
    k.Independent params bufs gdims m := by
  refine Kernel.Lemmas.independent_of hrace ?_
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine Stores.Lemmas.independent_flatMap _ _ List.nodup_range (fun g hg => hgroup g (List.mem_range.mp hg))
    (fun g hg g' hg' a ha b hb hin hab => hsep g g' (List.mem_range.mp hg) (List.mem_range.mp hg') a ha b hb hin hab)

end AllOutputs

end NumLean.KernelLang
