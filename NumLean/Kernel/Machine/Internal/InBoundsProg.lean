/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Machine.Internal.InBoundsStmt
public import NumLean.Kernel.Machine.Internal.BoundProg

/-!
# Soundness of the conditions of a launch: programs and the launch

The proofs of `Machine/InBoundsLemmas.lean`. The theorems for the code of a work item
(`InBounds.Lemmas.stmt_sound`, `expr_sound`) are lifted through the steps of a group (`InBounds.Lemmas.prog_sound`):
when the state after the walk over a program is good, every load of every work item in every step is inside its
buffer (`Prog.GLoadsInBounds`) and every store inside the buffer it goes to (`Prog.StoresInBounds`). What is
carried along is what the sibling proof of `Kernel.bound` carries (`Machine/Internal/BoundProg.lean`): the
abstract environment describes the private variables of every work item (`InBounds.EnvOK`), the counters of the
loops of the group are described (`InBounds.ParamsOK`), and the shared arrays keep their sizes (`Bound.ShOK`).
`InBounds.LaunchOK` says that the numbers `ν` are the numbers of the launch, with the indices of the group at the
symbolic atoms `Bound.Atom.gix` (`InBounds.gixAt`); `InBounds.Lemmas.ctxOK_w` and `ctxOK_u` turn it into
`InBounds.CtxOK` for the code of a work item and for a uniform expression. What is carried from one step to the
next holds whatever the values of the symbolic atoms of the locals are (`InBounds.OffLoc`): a step is entered with
the values of the private variables of the work item at these atoms (`InBounds.reloc`), and the bounds it leaves
have none (`InBounds.restrictEnv`).

`Kernel.Lemmas.Internal.sound` is the theorem about a kernel, and `Prog.Lemmas.Internal.out_of_storesInBounds`
says that the stores a group issues to the outputs are stores of its steps.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace InBounds

open NumLean.KernelLang.Bound (Atom Mono Poly)

variable (ν : Atom → Nat) (pos epos : Nat → Bool)

/-! ### Parameters and counters -/

section Params

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The bounds `bvs` hold of the `int` values of the environment `ρ`, position by position: `AbsEnv.ParamsOK`
(`Internal/AbsEnv.lean`) for `SV.Holds`. -/
abbrev ParamsOK {Γ : List Ty} (bvs : List (Option SV)) (ρ : Env R Γ) : Prop := AbsEnv.ParamsOK (SV.Holds ν) bvs ρ

/-- The later parameters of two environments, one after the other, are the parameters of the second. -/
theorem Lemmas.param_append : {Γ Δ : List Ty} → (n : Nat) → (ρ1 : Env R Γ) → (ρ2 : Env R Δ) → n = Γ.length →
    (∀ x : Var Δ .int, pos x.idx = true → (ρ2.get x : Int) = (ν (.param x.idx) : Nat)) →
    ∀ x : Var (Γ ++ Δ) .int, n ≤ x.idx → pos (x.idx - n) = true →
      ((Env.append ρ1 ρ2).get x : Int) = (ν (.param (x.idx - n)) : Nat)
  | [], _, n, _, ρ2, hn, h, x, _, hp => by
    subst hn
    exact h x hp
  | σ :: Γ, _, n, ρ1, ρ2, hn, h, x, hx, hp => by
    subst hn
    cases x with
    | here => simp [Var.idx] at hx
    | there x =>
      have := Lemmas.param_append Γ.length ρ1.2 ρ2 rfl h x (by simpa [Var.idx] using hx)
        (by simpa [Var.idx] using hp)
      simpa [Var.idx, Env.append, Env.get] using this

end Params

/-! ### What a work item sees -/

section Ctx

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {shared : List Ty}

/-- **The numbers `ν` are the numbers of the launch**, for the group `g` of a grid of `gdims` groups: the group is
one of `ν .groups`, its index along an axis is below the number of the axis and is the symbolic atom of the axis,
the sizes and the extents are those of the buffers and of the grid, an `int` parameter that the launch found
non-negative is its magnitude, the elements of a buffer of integers that the launch found non-negative are
between `0` and its magnitude, and the atoms of products and quotients are the products and the quotients. -/
structure LaunchOK (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) : Prop where
  gid : g < ν .groups
  odim : ∀ k : Nat, ν (.gdim k) = gdims.getD k 1
  axis0 : ∀ r : Nat, axisIndex gdims g r 0 < ν (.gaxis0 r)
  axis : ∀ r k : Nat, k ≠ 0 → axisIndex gdims g r k < ν (.gdim k)
  size : ∀ j : Nat, ν (.size j) = bufs.sizeAt j
  dim : ∀ j a : Nat, ν (.dim j a) = bufs.dimAt j a
  param : ∀ x : Var S.params .int, pos x.idx = true → (params.get x : Int) = (ν (.param x.idx) : Nat)
  eload : ∀ b : Var S.bufs .int, epos b.idx = true → ∀ k : Int,
    0 ≤ ((bufs.get b).read k : Int) ∧ ((bufs.get b).read k : Int) ≤ (ν (.erange b.idx) : Nat)
  gix : ∀ r k : Nat, ν (.gix r k) = axisIndex gdims g r k
  coh : Coh ν

variable {sharedSizes : List Nat} {groupSize : Nat} {lz : Bool} {gdims : List Nat} {params : Env R S.params}
  {bufs : Bufs R S.bufs} {g : Nat}

/-- The numbers of the launch with other values of the locals are numbers of the launch. -/
theorem Lemmas.LaunchOK.offLoc {ν ν' : Atom → Nat} (hL : LaunchOK ν pos epos gdims params bufs g)
    (h : OffLoc ν ν') : LaunchOK ν' pos epos gdims params bufs g := by
  refine ⟨?_, fun k => ?_, fun r => ?_, fun r k hk => ?_, fun j => ?_, fun j a => ?_, fun x hx => ?_,
    fun b hb k => ?_, fun r k => ?_, fun a b ha hb => ?_, fun a c ha hc => ?_⟩
  · rw [h _ rfl]; exact hL.gid
  · rw [h _ rfl]; exact hL.odim k
  · rw [h _ rfl]; exact hL.axis0 r
  · rw [h _ rfl]; exact hL.axis r k hk
  · rw [h _ rfl]; exact hL.size j
  · rw [h _ rfl]; exact hL.dim j a
  · rw [h _ rfl]; exact hL.param x hx
  · rw [h _ rfl]; exact hL.eload b hb k
  · rw [h _ rfl]; exact hL.gix r k
  · rw [h _ rfl, h a (Lemmas.isLoc_of_isSym ha), h b (Lemmas.isLoc_of_isSym hb)]
    exact hL.coh.1 a b ha hb
  · rw [h _ rfl, h a (Lemmas.isLoc_of_isSym ha), h c (Lemmas.isLoc_of_isSym hc)]
    exact hL.coh.2 a c ha hc

/-- **What a work item sees is described by the walk over its code.** -/
theorem Lemmas.ctxOK_w (hL : LaunchOK ν pos epos gdims params bufs g) {d : Nat}
    (ctr : List (Option SV)) (δ : Env R (counters d)) (hlen : ctr.length = d) (hctr : ParamsOK ν ctr δ)
    (sh : Bufs R shared) (hsh : Bound.ShOK sharedSizes sh) (lid : Nat) (hlid : lid < groupSize) :
    CtxOK ν pos epos (wcx shared sharedSizes groupSize lz ctr) (stepCtx gdims params bufs g δ sh lid) := by
  have hcl : ctr.length = (counters d).length := by rw [hlen, Bound.Lemmas.counters_length]
  refine ⟨hL.gid, fun b => ?_, fun b a => ?_, hL.odim, hL.axis0, hL.axis, fun x hx v hv => ?_,
    fun x hx hp => ?_, fun b hb hp k => ?_, hL.gix, hL.coh⟩
  · show (if b.idx < shared.length then SPoly.const ((sharedSizes.getD b.idx 0 : Nat) : Int)
        else SPoly.atom (.size (b.idx - shared.length))).eval ν
      = (((Bufs.get b (Bufs.append sh bufs)).size : Nat) : Int)
    rw [← Bufs.Lemmas.sizeAt_idx, Bound.Lemmas.sizeAt_append]
    by_cases h : b.idx < shared.length
    · rw [ite_eq_left h, ite_eq_left h, (hsh _ h).1, Lemmas.SPoly.eval_const]
    · rw [ite_eq_right h, ite_eq_right h, Lemmas.SPoly.eval_atom, hL.size]
  · show (if b.idx < shared.length then (if a = 0 then SPoly.const ((sharedSizes.getD b.idx 0 : Nat) : Int) else SPoly.const 1)
        else SPoly.atom (.dim (b.idx - shared.length) a)).eval ν
      = (((Bufs.get b (Bufs.append sh bufs)).dims.getD a 1 : Nat) : Int)
    rw [← Bufs.Lemmas.dimAt_idx, Bound.Lemmas.dimAt_append]
    by_cases h : b.idx < shared.length
    · rw [ite_eq_left h, ite_eq_left h, (hsh _ h).2 a]
      by_cases ha : a = 0
      · rw [ite_eq_left ha, ite_eq_left ha, Lemmas.SPoly.eval_const]
      · rw [ite_eq_right ha, ite_eq_right ha, Lemmas.SPoly.eval_const]; rfl
    · rw [ite_eq_right h, ite_eq_right h, Lemmas.SPoly.eval_atom, hL.dim]
  · -- the local index, then the counters
    cases x with
    | here =>
      have hv' : some ({ lo := [SPoly.const 0], hi := [SPoly.const ((groupSize : Int) - 1)] } : SV) = some v := hv
      simp only [Option.some.injEq] at hv'
      subst hv'
      refine Lemmas.holds_range ν ?_ ?_
      · rw [Lemmas.SPoly.eval_const]; show (0 : Int) ≤ (lid : Int); omega
      · rw [Lemmas.SPoly.eval_const]; show (lid : Int) ≤ _; omega
    | there x =>
      exact AbsEnv.Lemmas.ParamsOK.append ctr [] δ params hcl hctr (fun _ _ hw => by simp at hw) x v
        (by simpa [wcx, Var.idx] using hv)
  · cases x with
    | here => simp [wcx, Var.idx] at hx
    | there x =>
      have h1 : ctr.length ≤ x.idx := by simpa [wcx, Var.idx] using hx
      have h2 : pos (x.idx - ctr.length) = true := by simpa [wcx, Var.idx] using hp
      have := Lemmas.param_append ν pos ctr.length δ params hcl hL.param x h1 h2
      simpa [wcx, stepCtx, Var.idx, Env.get] using this
  · have hb' : shared.length ≤ b.idx := hb
    have hp' : epos (b.idx - shared.length) = true := hp
    show (0 : Int) ≤ ((Bufs.get b (Bufs.append sh bufs)).read k : Int) ∧
      ((Bufs.get b (Bufs.append sh bufs)).read k : Int) ≤ (ν (.erange (b.idx - shared.length)) : Nat)
    rw [Bound.Lemmas.get_append]
    have hidx := Var.Lemmas.split_idx shared b
    cases hs : Var.split shared b with
    | inl u =>
      rw [hs] at hidx
      omega
    | inr u =>
      rw [hs] at hidx
      have e : b.idx - shared.length = u.idx := by omega
      rw [e] at hp' ⊢
      exact hL.eload u hp' k

/-- **What a uniform expression sees is described by the walk.** -/
theorem Lemmas.ctxOK_u (hL : LaunchOK ν pos epos gdims params bufs g) {d : Nat}
    (ctr : List (Option SV)) (δ : Env R (counters d)) (hlen : ctr.length = d) (hctr : ParamsOK ν ctr δ) :
    CtxOK ν pos epos (ucx lz ctr) (uniformCtx gdims params bufs g δ) := by
  have hcl : ctr.length = (counters d).length := by rw [hlen, Bound.Lemmas.counters_length]
  refine ⟨hL.gid, fun b => ?_, fun b a => ?_, hL.odim, hL.axis0, hL.axis, fun x hx v hv => ?_,
    fun x hx hp => ?_, fun b _ hp k => ?_, hL.gix, hL.coh⟩
  · show (SPoly.atom (.size (b.idx - 0))).eval ν = (((Bufs.get b bufs).size : Nat) : Int)
    rw [Lemmas.SPoly.eval_atom, Nat.sub_zero, hL.size, Bufs.Lemmas.sizeAt_idx]
  · show (SPoly.atom (.dim (b.idx - 0) a)).eval ν = (((Bufs.get b bufs).dims.getD a 1 : Nat) : Int)
    rw [Lemmas.SPoly.eval_atom, Nat.sub_zero, hL.dim, Bufs.Lemmas.dimAt_idx]
  · exact AbsEnv.Lemmas.ParamsOK.append ctr [] δ params hcl hctr (fun _ _ hw => by simp at hw) x v
      (by simpa [ucx] using hv)
  · exact Lemmas.param_append ν pos ctr.length δ params hcl hL.param x hx hp
  · have hp' : epos b.idx = true := hp
    exact hL.eload b hp' k

omit [ROps R] in
/-- The size of the buffer that the code of a work item stores to, as the walk sees it. -/
theorem Lemmas.eval_osize_wcx {osizes : List Nat} (hos : ∀ j, ν (.osize j) = osizes.getD j 0) (ctr : List (Option SV))
    (j : Nat) :
    ((wcx shared sharedSizes groupSize lz ctr).osize j).eval ν = ((storeSize shared sharedSizes osizes j : Nat) : Int) := by
  show (if j < shared.length then SPoly.const ((sharedSizes.getD j 0 : Nat) : Int)
      else SPoly.atom (.osize (j - shared.length))).eval ν = _
  unfold storeSize
  by_cases h : j < shared.length
  · rw [ite_eq_left h, ite_eq_left h, Lemmas.SPoly.eval_const]
  · rw [ite_eq_right h, ite_eq_right h, Lemmas.SPoly.eval_atom, hos]

end Ctx

/-! ### Programs -/

section Prog

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {shared : List Ty}
  {sharedSizes : List Nat} {groupSize : Nat} {lz : Bool}

omit [ROps R] in
/-- **A good state after a program is a good state before it.** -/
theorem Lemmas.prog_good_before {d : Nat} {Γ : List Ty} (w : Prog S shared d Γ) :
    ∀ (ctr : List (Option SV)) (ρa : AEnv) (s : St),
      ((progSV sharedSizes groupSize lz w ctr ρa s).2).Good ν pos epos → s.Good ν pos epos := by
  induction w with
  | skip => intro ctr ρa s g; exact g
  | seq a b iha ihb => intro ctr ρa s g; simp only [progSV] at g; exact iha _ _ _ (ihb _ _ _ g)
  | step st => intro ctr ρa s g; simp only [progSV] at g; exact Lemmas.stmt_good_before ν pos epos _ st _ _ _ g
  | letMut e rest ih =>
    intro ctr ρa s g; simp only [progSV] at g
    exact Lemmas.expr_good_before ν pos epos _ ρa e _ s (ih _ _ _ g)
  | forRange lo hi body ih =>
    intro ctr ρa s g; simp only [progSV] at g
    split at g
    · exact Lemmas.expr_good_before ν pos epos _ [] lo _ s
        (Lemmas.expr_good_before ν pos epos _ [] hi _ _ (ih _ _ _ g))
    · exact (Lemmas.not_good_fail ν pos epos g).elim

variable {gdims : List Nat} {params : Env R S.params} {bufs : Bufs R S.bufs} {g : Nat} {osizes : List Nat}
  (hL : LaunchOK ν pos epos gdims params bufs g) (hos : ∀ j, ν (.osize j) = osizes.getD j 0)

include hL hos in
/-- **Soundness for programs.** `ν` are the numbers of the launch for the group; the hypotheses about the
counters and the private variables hold whatever the values of the symbolic atoms of the locals are (`OffLoc`),
since a bound kept from one step to the next has none. When the state after the program is good, the counters and
the private variables of every work item are described, the shared arrays have their sizes and every call of the
run satisfies its precondition, every load of the run of the group is inside its buffer, every store inside the buffer it goes to, and the same holds after it. -/
theorem Lemmas.prog_sound {d : Nat} {Γ : List Ty} (w : Prog S shared d Γ) :
    ∀ (ctr : List (Option SV)) (δ : Env R (counters d)) (ρa : AEnv) (s : St)
      (st : GroupState R shared S.outs groupSize Γ),
      ((progSV sharedSizes groupSize lz w ctr ρa s).2).Good ν pos epos →
      ctr.length = d → (∀ ν', OffLoc ν ν' → ParamsOK ν' ctr δ) → Bound.ShOK sharedSizes st.sh →
      (∀ ν', OffLoc ν ν' → ∀ lid : Fin groupSize, EnvOK ν' Γ ρa st.pv[lid]) →
      w.CallsPre groupSize gdims params bufs g δ st →
      w.GLoadsInBounds lz groupSize gdims params bufs g δ st ∧
      w.StoresInBounds sharedSizes osizes groupSize gdims params bufs g δ st ∧
      Bound.ShOK sharedSizes (w.eval groupSize gdims params bufs g δ st).sh ∧
      ∀ ν', OffLoc ν ν' → ∀ lid : Fin groupSize, EnvOK ν' Γ (progSV sharedSizes groupSize lz w ctr ρa s).1
        (w.eval groupSize gdims params bufs g δ st).pv[lid] := by
  induction w with
  | skip => intro ctr δ ρa s st _ _ _ hsh hρ _; exact ⟨trivial, trivial, hsh, hρ⟩
  | seq a b iha ihb =>
    intro ctr δ ρa s st gd hlen hctr hsh hρ hpc
    simp only [progSV] at gd ⊢
    obtain ⟨la, sa, hsha, hρa⟩ := iha ctr δ ρa s st (Lemmas.prog_good_before ν pos epos b _ _ _ gd) hlen hctr hsh hρ
      hpc.1
    obtain ⟨lb, sb, hshb, hρb⟩ := ihb ctr δ _ _ _ gd hlen hctr hsha hρa hpc.2
    exact ⟨⟨la, lb⟩, ⟨sa, sb⟩, hshb, hρb⟩
  | step stm =>
    intro ctr δ ρa s st gd hlen hctr hsh hρ hpc
    simp only [progSV] at gd ⊢
    have hc : ∀ (lid : Fin groupSize) (ν' : Atom → Nat), OffLoc ν ν' →
        CtxOK ν' pos epos (wcx shared sharedSizes groupSize lz ctr) (stepCtx gdims params bufs g δ st.sh lid.val) :=
      fun lid ν' h => Lemmas.ctxOK_w ν' pos epos (Lemmas.LaunchOK.offLoc pos epos hL h) ctr δ hlen (hctr ν' h)
        st.sh hsh lid.val lid.isLt
    -- the numbers of a work item: with the values of its private variables
    have hs := fun lid : Fin groupSize =>
      Lemmas.stmt_sound pos epos stm (reloc ν st.pv[lid]) ρa st.pv[lid] [] s []
        (fun ν' h => hc lid ν' (Lemmas.OffLoc.trans (Lemmas.offLoc_reloc ν _) h)) (Lemmas.locOK_reloc _ _)
        (hρ _ (Lemmas.offLoc_reloc ν _) lid) (Lemmas.factsOK_nil _)
        (Lemmas.good_offLoc pos epos (Lemmas.offLoc_reloc ν _) gd) (hpc lid)
    refine ⟨fun lid => (hs lid).1, fun lid w hw => ?_, ?_, fun ν' h lid => ?_⟩
    · have := (hs lid).2.2 w hw
      rw [Lemmas.eval_osize_offLoc (Lemmas.offLoc_reloc ν _), Lemmas.eval_osize_wcx ν hos] at this
      exact this
    · intro j hj
      have h0 := hsh j hj
      refine ⟨?_, fun a => ?_⟩
      · show (Bufs.freeze (List.foldl _ st.sh (List.finRange groupSize))).sizeAt j = _
        rw [(Bound.Lemmas.shape_freeze _ j).1, Prog.Lemmas.foldl_applyShared,
          (Bound.Lemmas.shape_applyShared _ st.sh j).1]
        exact h0.1
      · show (Bufs.freeze (List.foldl _ st.sh (List.finRange groupSize))).dimAt j a = _
        rw [(Bound.Lemmas.shape_freeze _ j).2 a, Prog.Lemmas.foldl_applyShared,
          (Bound.Lemmas.shape_applyShared _ st.sh j).2 a]
        exact h0.2 a
    · -- the bounds kept after the step have no atom of a local
      have := Lemmas.EnvOK.restrict (f := fun a => !a.isLoc) (ν' := ν')
        (fun a ha => by
          have ha' : a.isLoc = false := by simpa using ha
          rw [h a ha', Lemmas.offLoc_reloc _ _ a ha', Lemmas.offLoc_reloc _ _ a ha']) _ _ (hs lid).2.1
      simpa [Prog.eval] using this
  | letMut e rest ih =>
    intro ctr δ ρa s st gd hlen hctr hsh hρ hpc
    simp only [progSV] at gd ⊢
    have hc : ∀ (lid : Fin groupSize) (ν' : Atom → Nat), OffLoc ν ν' →
        CtxOK ν' pos epos (wcx shared sharedSizes groupSize lz ctr) (stepCtx gdims params bufs g δ st.sh lid.val) :=
      fun lid ν' h => Lemmas.ctxOK_w ν' pos epos (Lemmas.LaunchOK.offLoc pos epos hL h) ctr δ hlen (hctr ν' h)
        st.sh hsh lid.val lid.isLt
    have ge := Lemmas.prog_good_before ν pos epos rest _ _ _ gd
    have he := fun lid : Fin groupSize =>
      Lemmas.expr_sound (reloc ν st.pv[lid]) pos epos (hc lid _ (Lemmas.offLoc_reloc ν _)) ρa st.pv[lid]
        (hρ _ (Lemmas.offLoc_reloc ν _) lid) (Lemmas.locOK_reloc _ _) e [] s (Lemmas.factsOK_nil _)
        (Lemmas.good_offLoc pos epos (Lemmas.offLoc_reloc ν _) ge) (hpc.1 lid)
    obtain ⟨lr, sr, hshr, hρr⟩ := ih ctr δ _ _
      { st with pv := Vector.ofFn fun lid : Fin groupSize =>
          (e.eval (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid], st.pv[lid]) }
      gd hlen hctr hsh (fun ν' h lid => by
        simpa using AbsEnv.Lemmas.EnvOK.cons
          (Lemmas.SValOK.restrict (f := fun a => !a.isLoc) (ν' := ν')
            (fun a ha => by
              have ha' : a.isLoc = false := by simpa using ha
              rw [h a ha', Lemmas.offLoc_reloc _ _ a ha'])
            (Lemmas.ValOK.sv _ _ (he lid).2)) (hρ ν' h lid)) hpc.2
    refine ⟨⟨fun lid => (he lid).1, lr⟩, sr, hshr, fun ν' h lid => ?_⟩
    have := (hρr ν' h lid).2
    simpa [Prog.eval] using this
  | forRange lo hi body ih =>
    intro ctr δ ρa s st gd hlen hctr hsh hρ hpc
    obtain ⟨hplo, hphi, hpbody⟩ := hpc
    simp only [progSV] at gd ⊢
    split at gd
    case isFalse => exact (Lemmas.not_good_fail ν pos epos gd).elim
    case isTrue hkeep =>
      have hcu : ∀ ν' : Atom → Nat, OffLoc ν ν' → CtxOK ν' pos epos (ucx lz ctr) (uniformCtx gdims params bufs g δ) :=
        fun ν' h => Lemmas.ctxOK_u ν' pos epos (Lemmas.LaunchOK.offLoc pos epos hL h) ctr δ hlen (hctr ν' h)
      have gh := Lemmas.prog_good_before ν pos epos body _ _ _ gd
      have gl := Lemmas.expr_good_before ν pos epos _ [] hi _ _ gh
      -- a uniform expression has no local: its bounds hold whatever the atoms of the locals are
      have hl := fun (ν' : Atom → Nat) (h : OffLoc ν ν') =>
        Lemmas.expr_sound ν' pos epos (hcu ν' h) (Γ := []) [] () trivial (fun l hl => absurd hl (Nat.not_lt_zero _))
          lo [] s (Lemmas.factsOK_nil _) (Lemmas.good_offLoc pos epos h gl) hplo
      have hh := fun (ν' : Atom → Nat) (h : OffLoc ν ν') =>
        Lemmas.expr_sound ν' pos epos (hcu ν' h) (Γ := []) [] () trivial (fun l hl => absurd hl (Nat.not_lt_zero _))
          hi [] _ (Lemmas.factsOK_nil _) (Lemmas.good_offLoc pos epos h gh) hphi
      -- one iteration from a state that the invariant describes
      have step : ∀ k : Nat, k < (hi.eval (uniformCtx gdims params bufs g δ) () - lo.eval (uniformCtx gdims params bufs g δ) ()).toNat →
          ∀ st' : GroupState R shared S.outs groupSize _, Bound.ShOK sharedSizes st'.sh →
          (∀ ν', OffLoc ν ν' → ∀ lid : Fin groupSize, EnvOK ν' _ (forget ρa body.assigned) st'.pv[lid]) →
          body.CallsPre groupSize gdims params bufs g
            ((lo.eval (uniformCtx gdims params bufs g δ) () + (k : Int) : Int), δ) st' →
          body.GLoadsInBounds lz groupSize gdims params bufs g
            ((lo.eval (uniformCtx gdims params bufs g δ) () + (k : Int) : Int), δ) st' ∧
          body.StoresInBounds sharedSizes osizes groupSize gdims params bufs g
            ((lo.eval (uniformCtx gdims params bufs g δ) () + (k : Int) : Int), δ) st' ∧
          Bound.ShOK sharedSizes (body.eval groupSize gdims params bufs g
            ((lo.eval (uniformCtx gdims params bufs g δ) () + (k : Int) : Int), δ) st').sh ∧
          ∀ ν', OffLoc ν ν' → ∀ lid : Fin groupSize, EnvOK ν' _ (forget ρa body.assigned)
            (body.eval groupSize gdims params bufs g
              ((lo.eval (uniformCtx gdims params bufs g δ) () + (k : Int) : Int), δ) st').pv[lid] := by
        intro k hk st' hsh' hρ' hpk
        obtain ⟨lb, sb, hshb, hρb⟩ := ih (_ :: ctr) ((lo.eval (uniformCtx gdims params bufs g δ) () + (k : Int) : Int), δ)
          _ _ st' gd (by simp [hlen])
          (fun ν' h => AbsEnv.Lemmas.ParamsOK.cons
            (Lemmas.sValOK_loopVar (R := R) ν' (hl ν' h).2 (hh ν' h).2 k hk) (hctr ν' h)) hsh' hρ' hpk
        exact ⟨lb, sb, hshb, fun ν' h lid => Lemmas.EnvOK.of_keeps ν' _ _ _ hkeep (hρb ν' h lid)⟩
      have inv : ∀ k : Nat, k ≤ (hi.eval (uniformCtx gdims params bufs g δ) () - lo.eval (uniformCtx gdims params bufs g δ) ()).toNat →
          Bound.ShOK sharedSizes (forLoop (lo.eval (uniformCtx gdims params bufs g δ) ()) k
            (fun i st => body.eval groupSize gdims params bufs g (i, δ) st) st).sh ∧
          ∀ ν', OffLoc ν ν' → ∀ lid : Fin groupSize, EnvOK ν' _ (forget ρa body.assigned)
            (forLoop (lo.eval (uniformCtx gdims params bufs g δ) ()) k
              (fun i st => body.eval groupSize gdims params bufs g (i, δ) st) st).pv[lid] := by
        intro k
        induction k with
        | zero => intro _; exact ⟨hsh, fun ν' h lid => AbsEnv.Lemmas.EnvOK.forget (Lemmas.SValOK.none ν') _ _ ρa (hρ ν' h lid)⟩
        | succ k ihk =>
          intro hk
          rw [Lemmas.forLoop_succ]
          have hp := ihk (by omega)
          have hs := step k (by omega) _ hp.1 hp.2 (hpbody k (by omega))
          exact ⟨hs.2.2.1, hs.2.2.2⟩
      refine ⟨⟨(hl ν (Lemmas.OffLoc.refl ν)).1, (hh ν (Lemmas.OffLoc.refl ν)).1, fun k hk => ?_⟩, fun k hk => ?_, ?_, ?_⟩
      · have hp := inv k (by omega)
        exact (step k hk _ hp.1 hp.2 (hpbody k hk)).1
      · have hp := inv k (by omega)
        exact (step k hk _ hp.1 hp.2 (hpbody k hk)).2.1
      · exact (inv _ (Nat.le_refl _)).1
      · exact (inv _ (Nat.le_refl _)).2

end Prog

end InBounds

/-! ### The stores a group issues to the outputs -/

section Out

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {shared : List Ty}

/-- **The stores a program issues to the outputs are stores of its steps**: when every store of every step is
inside its buffer, a store to an output that the run of the program adds has its index inside that output. -/
theorem Prog.Lemmas.Internal.out_of_storesInBounds (sharedSizes osizes : List Nat) (groupSize : Nat) (gdims : List Nat)
    (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) {d : Nat} {Γ : List Ty} (w : Prog S shared d Γ) :
    ∀ (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ),
      w.StoresInBounds sharedSizes osizes groupSize gdims params bufs g δ st →
      ∀ x ∈ (w.eval groupSize gdims params bufs g δ st).out,
        x ∈ st.out ∨ (0 ≤ x.idx ∧ x.idx < (osizes.getD x.target.idx 0 : Nat)) := by
  induction w with
  | skip => intro δ st _ x hx; exact Or.inl hx
  | seq a b iha ihb =>
    intro δ st h x hx
    rcases ihb δ _ h.2 x hx with hx | hx
    · exact iha δ st h.1 x hx
    · exact Or.inr hx
  | step s =>
    intro δ st h x hx
    simp only [Prog.eval, List.mem_append, List.mem_flatMap] at hx
    rcases hx with hx | ⟨lid, _, hx⟩
    · exact Or.inl hx
    · right
      simp only [Fin.getElem_fin, Vector.getElem_ofFn, Write.toOuts, List.mem_filterMap] at hx
      obtain ⟨w, hw, hwx⟩ := hx
      have hb := h lid w hw
      have hidx := Var.Lemmas.split_idx shared w.target
      cases hs : Var.split shared w.target with
      | inl u => rw [hs] at hwx; simp at hwx
      | inr u =>
        rw [hs] at hwx hidx
        simp only [Option.some.injEq] at hwx
        subst hwx
        have e : storeSize shared sharedSizes osizes w.target.idx = osizes.getD u.idx 0 := by
          unfold storeSize
          rw [ite_eq_right (by omega), show w.target.idx - shared.length = u.idx by omega]
        rw [e] at hb
        exact hb
  | letMut e rest ih =>
    intro δ st h x hx
    exact ih δ _ h x hx
  | forRange lo hi body ih =>
    intro δ st h x hx
    have key : ∀ k : Nat, k ≤ (hi.eval (uniformCtx gdims params bufs g δ) () - lo.eval (uniformCtx gdims params bufs g δ) ()).toNat →
        ∀ x ∈ (forLoop (lo.eval (uniformCtx gdims params bufs g δ) ()) k
          (fun i st => body.eval groupSize gdims params bufs g (i, δ) st) st).out,
          x ∈ st.out ∨ (0 ≤ x.idx ∧ x.idx < (osizes.getD x.target.idx 0 : Nat)) := by
      intro k
      induction k with
      | zero => intro _ x hx; exact Or.inl hx
      | succ k ihk =>
        intro hk x hx
        rw [Lemmas.forLoop_succ] at hx
        rcases ih _ _ (h k (by omega)) x hx with hx | hx
        · exact ihk (by omega) x hx
        · exact Or.inr hx
    exact key _ (Nat.le_refl _) x hx

end Out

section Kernel

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The numbers `ν` with the indices of the group `g` of a grid of `gdims` groups at the symbolic atoms `gix`. -/
def InBounds.gixAt (ν : Bound.Atom → Nat) (gdims : List Nat) (g : Nat) : Bound.Atom → Nat
  | .gix r k => axisIndex gdims g r k
  | a => ν a

/-- `gixAt` changes no atom that is not symbolic. -/
theorem InBounds.Lemmas.gixAt_of_not_sym (ν : Bound.Atom → Nat) (gdims : List Nat) (g : Nat) (a : Bound.Atom)
    (ha : a.isSym = false) : InBounds.gixAt ν gdims g a = ν a := by
  cases a <;> first | rfl | simp [Bound.Atom.isSym] at ha

/-- The numbers of a launch of a kernel, with the indices of a group at the symbolic atoms, are what the atoms
stand for: for a group of the grid, elements of the buffers of integers within the magnitudes given, and
non-negative where the launch says so. -/
theorem Kernel.Lemmas.Internal.sLaunchOK (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (g : Nat) (hg : g < axesSize gdims) :
    InBounds.LaunchOK (InBounds.gixAt (k.atoms params bufs gdims osizes eranges) gdims g)
      (fun j => decide (0 ≤ params.intAt j)) (fun b => enonneg.getD b false) gdims params bufs g := by
  have hgpos : ∀ j, 0 < gdims.getD j 1 := Bound.Lemmas.pos_of_axesSize_pos gdims (by omega)
  refine ⟨hg, fun _ => rfl, fun r => ?_, fun r a ha => ?_, fun _ => rfl, fun _ _ => rfl, fun x hx => ?_,
    fun b hb x => ?_, fun _ _ => rfl, fun a b ha hb => ?_, fun a c ha hc => ?_⟩
  · show axisIndex gdims g r 0 < (axesSize gdims - 1) / axisStride gdims r 0 + 1
    unfold axisIndex
    rw [ite_eq_left rfl]
    exact Nat.lt_succ_of_le (Nat.div_le_div_right (by omega))
  · show axisIndex gdims g r a < gdims.getD a 1
    unfold axisIndex
    rw [ite_eq_right ha]
    exact Nat.mod_lt _ (hgpos a)
  · have hx' : 0 ≤ params.intAt x.idx := by simpa using hx
    rw [Env.Lemmas.intAt_idx] at hx'
    show (params.get x : Int) = ((params.intAt x.idx).natAbs : Nat)
    rw [Env.Lemmas.intAt_idx]
    exact (Int.natAbs_of_nonneg hx').symm
  · have h1 := he b x
    have h2 := hnn b x hb
    refine ⟨h2, ?_⟩
    exact Int.le_trans Int.le_natAbs (Int.ofNat_le.mpr h1)
  · rw [InBounds.Lemmas.gixAt_of_not_sym _ _ _ a ha, InBounds.Lemmas.gixAt_of_not_sym _ _ _ b hb]
    rfl
  · rw [InBounds.Lemmas.gixAt_of_not_sym _ _ _ a ha, InBounds.Lemmas.gixAt_of_not_sym _ _ _ c hc]
    rfl

/-- **Soundness of one run of the analysis** (`Kernel.boundsState`), with the bounds under a condition of the launch or
without: when it had bounds for everything and its conditions hold at the launch, in every group every load that is
performed is inside its buffer and every store inside the buffer it goes to. -/
theorem Kernel.Lemmas.Internal.soundState (k : Kernel) (lz cond flip condMax : Bool)
    (hok : (k.boundsState lz cond flip condMax).ok = true)
    (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (hall : ∀ c ∈ (k.boundsState lz cond flip condMax).conds, c.holds (k.atoms params bufs gdims osizes eranges)
      (fun j => decide (0 ≤ params.intAt j)) (fun b => enonneg.getD b false) = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.GLoadsInBounds lz k.groupSize gdims params bufs g () k.initState ∧
      k.body.StoresInBounds k.sharedSizes osizes k.groupSize gdims params bufs g () k.initState := by
  have hL := Kernel.Lemmas.Internal.sLaunchOK k params bufs gdims osizes eranges enonneg he hnn g hg
  -- the conditions of the launch do not see the indices of the group
  have hgood := InBounds.Lemmas.good_congr (ν' := InBounds.gixAt (k.atoms params bufs gdims osizes eranges) gdims g)
    (fun j => decide (0 ≤ params.intAt j)) (fun b => enonneg.getD b false)
    (fun a ha => InBounds.Lemmas.gixAt_of_not_sym _ gdims g a ha)
    (s := k.boundsState lz cond flip condMax) ⟨hok, hall⟩
  have hs := InBounds.Lemmas.prog_sound _ _ _ (lz := lz) (osizes := osizes)
    hL (fun _ => rfl) k.body [] () _ _ k.initState hgood rfl
    (fun _ _ x => nomatch x) (Bound.Lemmas.ShOK.zerosN _ _) (fun ν' _ lid => ?_) (hpre g hg)
  · exact ⟨hs.1, hs.2.1⟩
  · have hlpos : ∀ j, 0 < k.groupAxes.getD j 1 :=
      Bound.Lemmas.pos_of_axesSize_pos k.groupAxes (Nat.lt_of_le_of_lt (Nat.zero_le _) lid.isLt)
    have := AbsEnv.Lemmas.EnvOK.axisEnvFrom (R := R) (ok := InBounds.SValOK ν')
      (fun j => some ({ lo := [InBounds.SPoly.const 0], hi := [InBounds.SPoly.const ((k.groupAxes.getD j 1 : Nat) - 1)] } :
        InBounds.SV)) k.groupAxes lid.val hlpos (fun j m hm v hv => by
          simp only [Option.some.injEq] at hv
          subst hv
          refine InBounds.Lemmas.holds_range ν' ?_ ?_ <;> rw [InBounds.Lemmas.SPoly.eval_const] <;> omega)
      k.groupAxes.length 0
    rw [← List.range_eq_range'] at this
    simpa [Kernel.initState, axisEnv] using this

/-- **Soundness of `Kernel.boundsWhen`**, with lazy guards or without. Let `cs` be the conditions of the kernel,
and take any launch over a grid of `gdims` groups in which they hold and whose calls satisfy their preconditions.
Then in every group, every load that is performed is inside its buffer and every store inside the buffer it goes
to. When the analysis took a bound under a condition, `cs` holds only where the conditions of the run with those bounds
or of the run without them hold (`InBounds.Lemmas.orConds_sound`), and that run is sound (`soundState`). -/
theorem Kernel.Lemmas.Internal.sound (k : Kernel) (lz : Bool) (cs : List InBounds.Cond) (h : k.boundsWhen lz = some cs)
    (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (hcs : k.condsHold cs params bufs gdims osizes eranges enonneg = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.GLoadsInBounds lz k.groupSize gdims params bufs g () k.initState ∧
      k.body.StoresInBounds k.sharedSizes osizes k.groupSize gdims params bufs g () k.initState := by
  have hall := List.all_eq_true.mp hcs
  -- the conditions of a run, from conditions `prune` kept of them
  have run : ∀ cond flip condMax : Bool, (k.boundsState lz cond flip condMax).ok = true →
      (∀ c ∈ InBounds.prune (k.boundsState lz cond flip condMax).conds.reverse,
        c.holds (k.atoms params bufs gdims osizes eranges) (fun j => decide (0 ≤ params.intAt j))
          (fun b => enonneg.getD b false) = true) →
      k.body.GLoadsInBounds lz k.groupSize gdims params bufs g () k.initState ∧
        k.body.StoresInBounds k.sharedSizes osizes k.groupSize gdims params bufs g () k.initState :=
    fun cond flip condMax hok hp =>
      Kernel.Lemmas.Internal.soundState k lz cond flip condMax hok params bufs gdims osizes eranges enonneg
      (fun c hc => InBounds.Lemmas.prune_sound _ _ _ _ hp c (List.mem_reverse.mpr hc)) he hnn hpre g hg
  simp only [Kernel.boundsWhen] at h
  split at h
  · split at h
    · exact absurd h (by simp)
    · rename_i hne
      simp only [Option.some.injEq] at h
      subst h
      obtain ⟨P, hP, hPh⟩ := InBounds.Lemmas.orAll_sound _ _ _
        (by simp only [List.isEmpty_iff] at hne; simpa using hne) (InBounds.Lemmas.prune_sound _ _ _ _ hall)
      obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hP
      obtain ⟨hrm, hrok⟩ := List.mem_filter.mp hr
      simp only [List.mem_cons, List.mem_nil_iff, or_false] at hrm
      rcases hrm with rfl | rfl | rfl | rfl <;> exact run _ _ _ hrok hPh
  · split at h
    · simp only [Option.some.injEq] at h
      subst h
      exact run true false true (by assumption) hall
    · exact absurd h (by simp)

end Kernel

end NumLean.KernelLang
