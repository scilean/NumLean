/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.ElemSplitLemmas
public import NumLean.Kernel.IR.OwnLoads
public import NumLean.Kernel.Run.Internal.ElemKernel
public import NumLean.Kernel.Run.InPlaceLemmas

/-!
# The launch of a per-element kernel with several outputs

The proofs behind `ElemKernel.runSplit` and `runSplitInPlace` (`Run/ElemSplit.lean`):

* `ElemKernel.Internal.outStores_toKernelSplit`: the launch stores, to the output `c`, the component `c` of the
  element of every work item `g` at `g`;
* `ElemKernel.Internal.independentAll_toKernelSplit`: the launch is independent for each of its `m` outputs;
* `ElemKernel.Internal.inPlaceAt_toKernelSplit`: the output `o` may be stored into the buffer `j` when every work item
  loads that buffer at its own position only.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {m : Nat}

omit [ROps R] in
/-- A store of the body, renamed behind the `m` outputs, stores nothing to any of them. -/
theorem ElemKernel.Internal.scalarsAt_inr (k : ElemKernel (.vec m)) (j : Nat) (hj : j < m)
    (w : Write R k.sig.outs) :
    Write.scalarsAt j
      ({ τ := w.τ, target := Var.inr (List.replicate m .real) w.target, idx := w.idx, val := w.val } :
        Write R k.splitSig.outs) = [] :=
  Write.Lemmas.scalarsAt_of_idx_ne j _ (by rw [Var.Lemmas.idx_inr, List.length_replicate]; omega)

/-- The store of the component `c` to the output `c`. -/
theorem ElemKernel.Internal.scalarsAt_comp (k : ElemKernel (.vec m)) (j : Nat) (c : Fin m) (g : Int) (x : R) :
    Write.scalarsAt j ({ τ := .real, target := Var.ofReplicate k.sig.outs m c, idx := g, val := x } :
      Write R k.splitSig.outs) = if c.val = j then [(g, x)] else [] := by
  rw [Write.Internal.scalarsAt_eq, Var.Lemmas.idx_ofReplicate]
  split <;> simp [Ty.outWidth, Ty.scalar]

/-- The stores of the work item `g` to the output `j < m`: its component `j` at `g`. -/
theorem ElemKernel.Internal.scalarsAt_splitStores (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (g : Nat) (j : Fin m) :
    (k.splitStores params bufs gdims g).flatMap (Write.scalarsAt j.val)
      = [((g : Int), (k.evalAt params bufs g gdims)[j])] := by
  unfold ElemKernel.splitStores
  rw [List.flatMap_append, List.flatMap_map, List.flatMap_map]
  rw [List.flatMap_eq_nil_iff.mpr fun w _ => ElemKernel.Internal.scalarsAt_inr k j.val j.isLt w, List.nil_append]
  simp only [ElemKernel.Internal.scalarsAt_comp]
  rw [List.flatMap_eq_foldl]
  have : ∀ (l : List (Fin m)), l.Nodup → (∀ c ∈ l, c = j ∨ True) →
      l.flatMap (fun c : Fin m => if c.val = j.val then [((g : Int), (k.evalAt params bufs g gdims)[c])] else [])
        = if j ∈ l then [((g : Int), (k.evalAt params bufs g gdims)[j])] else [] := by
    intro l hl _
    induction l with
    | nil => simp
    | cons c l ih =>
      rw [List.flatMap_cons, ih (List.nodup_cons.mp hl).2 (fun _ _ => .inr trivial)]
      by_cases hc : c = j
      · subst hc
        simp [(List.nodup_cons.mp hl).1]
      · have hc' : c.val ≠ j.val := fun e => hc (Fin.ext e)
        simp [hc', Ne.symm hc]
  rw [← List.flatMap_eq_foldl, this _ (List.nodup_finRange m) (fun _ _ => .inr trivial)]
  simp

/-- **What the launch of a per-element kernel with several outputs stores to the output `j`**: the component `j`
of the element of every work item `g`, at `g`. -/
theorem ElemKernel.Internal.outStores_toKernelSplit (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (j : Fin m) :
    k.toKernelSplit.outStores params bufs gdims j.val
      = (List.range (axesSize gdims)).map fun g : Nat => ((g : Int), (k.evalAt params bufs g gdims)[j]) := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc, List.map_eq_flatMap]
  refine List.flatMap_congr fun g _ => ?_
  rw [ElemKernel.Lemmas.evalGroup_toKernelSplit, ElemKernel.Internal.scalarsAt_splitStores]

/-- **The launch of a per-element kernel with several outputs is independent** for each of its `m` outputs,
whatever their sizes. -/
theorem ElemKernel.Internal.independentAll_toKernelSplit (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (ms : List Nat) (hms : ms.length ≤ m) :
    k.toKernelSplit.IndependentAll params bufs gdims ms := by
  refine ⟨fun g _ => ?_, fun j hj => ?_⟩
  · have hs : Stmt.StepSafe (S := k.splitSig) (shared := []) (d := 0) k.toKernelSplit.groupSize gdims params bufs g
        k.splitStep :=
      Prog.Lemmas.stepSafe_of_noShared _ _ _ _ _ _ (by simp [Stmt.sharedStores])
    have ha : (Prog.step k.splitStep : Prog k.splitSig [] 0 []).AllSteps
        (fun s => Stmt.StepSafe (S := k.splitSig) (shared := []) k.toKernelSplit.groupSize gdims params bufs g s) := hs
    exact Prog.Lemmas.raceFree_of_allSteps (S := k.splitSig) (shared := []) k.toKernelSplit.groupSize gdims params
      bufs g _ ha () _
  · have hj' : j < m := Nat.lt_of_lt_of_le hj hms
    rw [ElemKernel.Internal.outStores_toKernelSplit k params bufs gdims ⟨j, hj'⟩]
    unfold Stores.Independent
    refine List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) ?_
    rw [List.map_map]
    exact List.nodup_range.map fun a b e => by simpa using e

/-- The loads of a staged list of statements that load nothing. -/
theorem Stmt.Internal.loads_seqOf {S : Sig} {Γ : List Ty} (P : List (Write R S.outs) → {σ : Ty} → Var S.bufs σ → Int → Prop)
    (c : Ctx R S) : ∀ (l : List (Stmt S Γ)), (∀ s ∈ l, ∀ ρ ws, s.Loads P c ρ ws) →
      ∀ ρ ws, (Stmt.seqOf l).Loads P c ρ ws
  | [], _, _, _ => trivial
  | [s], h, ρ, ws => h s (List.mem_singleton_self s) ρ ws
  | s :: s' :: l, h, ρ, ws =>
    ⟨h s List.mem_cons_self ρ ws, Stmt.Internal.loads_seqOf P c (s' :: l)
      (fun t ht => h t (List.mem_cons_of_mem _ ht)) _ _⟩

/-- **A per-element kernel with several outputs in place**: the output `o` may be stored into the buffer `j` of
reals when the work item `g` loads that buffer at `g` only. -/
theorem ElemKernel.Internal.inPlaceAt_toKernelSplit (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (o : Fin m) (j n : Nat)
    (h : ∀ g, g < axesSize gdims →
      k.body.Loads (fun {_} b p => b.idx = j → p = (g : Int))
        { params := params, bufs := bufs, gid := g, odims := gdims } ()) :
    k.toKernelSplit.InPlaceAt params bufs gdims o.val 1 j n := by
  intro g hg lid
  have ha := ElemKernel.Internal.splitMap_agree k params bufs gdims g lid.val
  have hstores := ElemKernel.Internal.scalarsAt_splitStores k params bufs gdims g o
  rw [show k.toKernelSplit.initState.pv[lid] = () from rfl, show k.toKernelSplit.initState.sh = () from rfl,
    ElemKernel.Internal.writes_splitStep, Write.Internal.toOuts_nil_shared]
  unfold ElemKernel.splitStep
  refine ⟨by simp [Expr.zeroOf, Expr.Loads], ?_, ?_⟩
  · refine Body.Lemmas.loads_toAssign_nil (ha _) [] (fun ws {σ₁} b i hp => ?_) (fun _ _ _ => trivial)
      (fun _ => ⟨trivial, fun _ _ => trivial, fun _ => trivial⟩) .here k.body (h g hg)
    intro hb c hc _ _
    have hb' : b.idx = j := (by simpa using hb : (k.splitMap.buf b).idx = j)
    have hi : i = (g : Int) := hp hb'
    have hc0 : c = 0 := by omega
    subst hi hc0
    refine ⟨?_, ?_⟩
    · unfold Write.outDestsAt
      rw [hstores]
      simp
    · rw [List.nil_append, Write.Internal.toOuts_nil_shared]
      unfold Write.outDestsAt
      have e : (ws.flatMap fun a => Write.scalarsAt o.val (k.splitMap.mapWrite a)) = [] :=
        List.flatMap_eq_nil_iff.mpr fun w _ => ElemKernel.Internal.scalarsAt_inr k o.val o.isLt w
      rw [List.flatMap_map, e]
      simp
  · refine Stmt.Internal.loads_seqOf _ _ _ (fun s hs ρ ws => ?_) _ _
    obtain ⟨c, rfl⟩ := List.mem_ofFn.mp hs
    simp [Stmt.Loads, Expr.Loads]

/-- `inPlaceAt_toKernelSplit` from the check of the loads (`ElemKernel.Lemmas.inPlaceAt_split_of_ownLoads`). -/
theorem ElemKernel.Internal.inPlaceAt_split_of_ownLoads (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (o : Fin m) (j : Var k.sig.bufs .real) (n : Nat)
    (h : k.body.ownLoads j.idx 1 = true) : k.toKernelSplit.InPlaceAt params bufs gdims o.val 1 j.idx n :=
  ElemKernel.Internal.inPlaceAt_toKernelSplit k params bufs gdims o j.idx n fun g _ =>
    Body.Lemmas.loads_mono (fun {_} b p hp hb => by
      have e := Var.Lemmas.eq_of_idx b j hb
      cases e.1
      obtain ⟨c', hc', hi⟩ := hp hb 0 (by simp [Ty.outWidth])
      simp only [Ty.outWidth] at hi
      omega) k.body _ (Body.Lemmas.loads_of_ownLoads k.body _ h)

omit [ROps R] [SmallTensorOps R Rt] in
/-- The buffers of the outputs stored into the buffers `vs`. -/
theorem OutDecl.Internal.bufIdxs_map_buf {Γ : List Ty} : ∀ vs : List (Var Γ .real),
    OutDecl.bufIdxs (vs.map OutDecl.buf) = vs.map Var.idx
  | [] => rfl
  | v :: vs => congrArg (v.idx :: ·) (OutDecl.Internal.bufIdxs_map_buf vs)

section Tensor

variable {Rs : Type} [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

omit [ROps R] in
/-- One size per declared output. -/
theorem OutDecl.Internal.length_sizes {Γ : List Ty} (ins : Ins R Γ) : ∀ ds : List (OutDecl Γ),
    (OutDecl.sizes ins ds).length = ds.length
  | [] => rfl
  | _ :: ds => congrArg (· + 1) (OutDecl.Internal.length_sizes ins ds)

/-- **The outputs of a per-element kernel with several outputs may be stored into the buffers `vs`**
(`ElemKernel.Lemmas.inPlaceAll_split`). -/
theorem ElemKernel.Internal.inPlaceAll_split (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (vs : List (Var k.sig.bufs .real)) (hm : vs.length ≤ m)
    (hown : (vs.all fun v => k.body.ownLoads v.idx 1) = true) (hnd : (vs.map Var.idx).Nodup) :
    k.toKernelSplit.InPlaceAll params ins gdims (vs.map OutDecl.buf) := by
  rw [Kernel.Lemmas.inPlaceAll_iff]
  refine ⟨⟨fun o v hv => ?_, fun o r s v hv => ?_⟩, ?_⟩
  · rw [List.getElem?_map] at hv
    obtain ⟨a, ha, e⟩ := Option.map_eq_some_iff.mp hv
    have e' : a = v := by cases e; rfl
    subst e'
    obtain ⟨ho, hav⟩ := List.getElem?_eq_some_iff.mp ha
    have hmem : a ∈ vs := hav ▸ List.getElem_mem ho
    exact ElemKernel.Internal.inPlaceAt_split_of_ownLoads k params _ gdims ⟨o, Nat.lt_of_lt_of_le ho hm⟩ a _
      (List.all_eq_true.mp hown a hmem)
  · rw [List.getElem?_map] at hv
    obtain ⟨a, _, e⟩ := Option.map_eq_some_iff.mp hv
    cases e
  · rw [OutDecl.Internal.bufIdxs_map_buf]
    exact hnd

end Tensor

end NumLean.KernelLang
