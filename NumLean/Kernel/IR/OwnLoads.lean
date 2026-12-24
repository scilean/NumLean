/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.ElemKernel
public import NumLean.Kernel.IR.LoadsLemmas

/-!
# A buffer that a kernel reads at its own element only

`Body.ownLoads j w`: the check, on the syntax, that a per-element kernel whose elements have `w` scalars loads the
buffer number `j` only at scalars of its own element: at `gid` from a buffer whose elements have `w` scalars, or at
`w * gid + c` (`c < w` a literal) from a buffer of reals. It is what an in-place launch needs
(`ElemKernel.Lemmas.inPlace_of_ownLoads`, `Run/ElemKernelLemmas.lean`). `Expr.ownLoads` and `Stmt.ownLoads` are the same
for an expression and a statement.

With the flag `ax` the check also accepts the load `x[i, j]` at the indices `@[i < m, j < n]` of a launch with two axes,
which the front end writes `gaxis 2 0 * dim(x, 1) + gaxis 2 1` (`Expr.isOwnAxesIndex`): the own element when the second
extent of the buffer is that of the launch (`AxesAgree`).

`Body.Lemmas.loads_of_ownLoads`: every load of the buffer that the body evaluates is then at scalars of the element of the
work item (`OwnLoad`); `Body.Lemmas.loads_of_ownLoadsAx` with the flag, when the extents agree.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {S : Sig}

/-- The index expression `i`, of a load of an element of `wb` scalars, is the syntax of a scalar of the own element, of `w`
scalars: `gid`, or `w * gid + c`. -/
def Expr.isOwnIndex {Γ : List Ty} (wb w : Nat) : {τ : Ty} → Expr S Γ τ → Bool
  | _, .gid => wb == w
  | _, .ibin .add (.ibin .mul (.litInt n) .gid) (.litInt c) =>
    wb == 1 && n == (w : Int) && decide (0 ≤ c) && decide (c < (w : Int))
  | _, _ => false

/-- The index expression `i`, of a load of an element of `wb` scalars, is the row-major position of the work item in a
launch with two axes, with the extent of the second axis of the buffer number `j`: `gaxis 2 0 * dim(b, 1) + gaxis 2 1`, what
`x[i, j]` at the indices `@[i < m, j < n]` of the launch is (`Expr.loadN`). It is the own element when that extent is the one
of the launch (`AxesAgree`). -/
def Expr.isOwnAxesIndex {Γ : List Ty} (j wb w : Nat) : {τ : Ty} → Expr S Γ τ → Bool
  | _, .ibin .add (.ibin .mul (.gaxis 2 0) (.dim b 1)) (.gaxis 2 1) => wb == w && b.idx == j
  | _, _ => false

/-- Every load of the buffer number `j` in the expression is at the own element, of `w` scalars. With `ax`, also a load at
the two axes of the launch (`isOwnAxesIndex`), which is the own element when the extents agree (`AxesAgree`). -/
def Expr.ownLoads (j w : Nat) (ax : Bool := false) {Γ : List Ty} : {τ : Ty} → Expr S Γ τ → Bool
  | _, .var _ | _, .param _ | _, .gid | _, .len _ | _, .litInt _ | _, .litNat _ | _, .litSci _ _ _
  | _, .litBool _ | _, .dim _ _ | _, .odim _ | _, .gaxis _ _ => true
  | _, @Expr.load _ _ σ b i => i.ownLoads j w ax && (b.idx != j || i.isOwnIndex σ.outWidth w ||
      (ax && i.isOwnAxesIndex j σ.outWidth w))
  | _, .loadv b _ i => i.ownLoads j w ax && b.idx != j
  | _, .runa _ a | _, .ineg a | _, .not a | _, .toReal a | _, .vconst a | _, .vuna _ a => a.ownLoads j w ax
  | _, .rbin _ a b | _, .ibin _ a b | _, .rcmp _ a b | _, .icmp _ a b | _, .and a b | _, .or a b
  | _, .vbin _ a b | _, .dot a b => a.ownLoads j w ax && b.ownLoads j w ax
  | _, .comp a k => a.ownLoads j w ax && k.ownLoads j w ax
  | _, .select c a b => c.ownLoads j w ax && (a.ownLoads j w ax && b.ownLoads j w ax)
  | _, .vofFn f => (List.finRange _).all fun l => (f l).ownLoads j w ax
  | _, .call _ xs => (List.finRange _).all fun l => (xs l).ownLoads j w ax

/-- `Expr.ownLoads` of every expression of the statement. -/
def Stmt.ownLoads (j w : Nat) (ax : Bool := false) : {Γ : List Ty} → Stmt S Γ → Bool
  | _, .skip => true
  | _, .seq a b => a.ownLoads j w ax && b.ownLoads j w ax
  | _, .assign _ e => e.ownLoads j w ax
  | _, .setComp _ k e => k.ownLoads j w ax && e.ownLoads j w ax
  | _, .letMut e rest => e.ownLoads j w ax && rest.ownLoads j w ax
  | _, .ite c t e => c.ownLoads j w ax && (t.ownLoads j w ax && e.ownLoads j w ax)
  | _, .forRange lo hi body => lo.ownLoads j w ax && (hi.ownLoads j w ax && body.ownLoads j w ax)
  | _, .store _ i e => i.ownLoads j w ax && e.ownLoads j w ax

/-- `Expr.ownLoads` of every expression of the body. -/
def Body.ownLoads (j w : Nat) (ax : Bool := false) : {Γ : List Ty} → {τ : Ty} → Body S Γ τ → Bool
  | _, _, .ret e => e.ownLoads j w ax
  | _, _, .letMut e rest => e.ownLoads j w ax && rest.ownLoads j w ax
  | _, _, .seq s rest => s.ownLoads j w ax && rest.ownLoads j w ax

/-- The load of the element `p` of `b` in the work item `g`: if `b` is the buffer number `j`, each of its scalars is one of
the `w` scalars of the element `g`. -/
def OwnLoad (j w g : Nat) {σ : Ty} (b : Var S.bufs σ) (p : Int) : Prop :=
  b.idx = j → ∀ c : Nat, c < σ.outWidth → ∃ c' : Nat, c' < w ∧ (σ.outWidth : Int) * p + (c : Int) = ((w * g + c' : Nat) : Int)

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- **The buffer number `j` has the extent of the second axis of the launch** as its own second extent (what makes
`x[i, j]` at the indices of a launch with two axes the own element). -/
def AxesAgree (c : Ctx R S) (j : Nat) : Prop :=
  ∀ {σ : Ty} (b : Var S.bufs σ), b.idx = j → (c.bufs.get b).dims.getD 1 1 = c.odims.getD 1 1

/-- An own index is at the own element. -/
theorem Expr.Lemmas.ownLoad_of_isOwnIndex {j w : Nat} {c : Ctx R S} {Γ : List Ty} (ρ : Env R Γ) {σ : Ty}
    (b : Var S.bufs σ) (i : Expr S Γ .int) (h : i.isOwnIndex σ.outWidth w = true) : OwnLoad j w c.gid b (i.eval c ρ) := by
  intro _ k hk
  unfold Expr.isOwnIndex at h
  split at h
  · have hw : σ.outWidth = w := by simpa using h
    exact ⟨k, hw ▸ hk, by rw [hw]; simp [Expr.eval]⟩
  · rename_i n l _
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨⟨hb, hn⟩, h0⟩, hl⟩ := h
    rw [hb] at hk ⊢
    refine ⟨l.toNat, by omega, ?_⟩
    simp only [Expr.eval, IBin.eval, hn]
    push_cast
    omega
  · cases h

/-- The row-major position of the indices of a work item on two axes is its position. -/
theorem Lemmas.axisIndex_two_add (odims : List Nat) (g : Nat) :
    axisIndex odims g 2 0 * odims.getD 1 1 + axisIndex odims g 2 1 = g := by
  simp only [axisIndex, axisStride]
  simpa using Nat.div_add_mod' g (odims.getD 1 1)

/-- An index at the two axes of the launch is at the own element when the extents agree. -/
theorem Expr.Lemmas.ownLoad_of_isOwnAxesIndex {j w : Nat} {c : Ctx R S} {Γ : List Ty} (ρ : Env R Γ) {σ : Ty}
    (b : Var S.bufs σ) (i : Expr S Γ .int) (hax : AxesAgree c j) (h : i.isOwnAxesIndex j σ.outWidth w = true) :
    OwnLoad j w c.gid b (i.eval c ρ) := by
  intro _ k hk
  unfold Expr.isOwnAxesIndex at h
  split at h
  · rename_i b' _
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨hw, hb'⟩ := h
    refine ⟨k, hw ▸ hk, ?_⟩
    have hp : ((axisIndex c.odims c.gid 2 0 : Nat) : Int) * (((c.bufs.get b').dims.getD 1 1 : Nat) : Int) +
        ((axisIndex c.odims c.gid 2 1 : Nat) : Int) = (c.gid : Int) := by
      rw [hax b' hb']
      exact_mod_cast Lemmas.axisIndex_two_add c.odims c.gid
    simp only [Expr.eval, IBin.eval, hp, hw]
    push_cast
    rfl
  · cases h

/-- The loads of an expression that passes the check with axes (`ax`) are at the own element, when the extents agree. -/
theorem Expr.Lemmas.loads_of_ownLoadsAx {j w : Nat} {ax : Bool} {c : Ctx R S} {Γ : List Ty} (ρ : Env R Γ) {τ : Ty}
    (e : Expr S Γ τ) (hax : ax = true → AxesAgree c j) :
    e.ownLoads j w ax = true → e.Loads (fun {_} b p => OwnLoad j w c.gid b p) c ρ := by
  induction e with
  | load b i ih =>
    intro h
    simp only [Expr.ownLoads, Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne] at h
    refine ⟨ih h.1, ?_⟩
    rcases h.2 with (hb | hi) | ⟨ha, hi⟩
    · exact fun e => absurd e hb
    · exact Expr.Lemmas.ownLoad_of_isOwnIndex ρ b i hi
    · exact Expr.Lemmas.ownLoad_of_isOwnAxesIndex ρ b i (hax ha) hi
  | loadv b n i ih =>
    intro h
    simp only [Expr.ownLoads, Bool.and_eq_true, bne_iff_ne] at h
    exact ⟨ih h.1, fun _ e => absurd e h.2⟩
  | select k a b ihk iha ihb =>
    intro h
    simp only [Expr.ownLoads, Bool.and_eq_true] at h
    exact ⟨ihk h.1, iha h.2.1, ihb h.2.2⟩
  | vofFn f ih =>
    intro h l
    simp only [Expr.ownLoads, List.all_eq_true] at h
    exact ih l (h l (List.mem_finRange l))
  | call fn xs ih =>
    intro h l
    simp only [Expr.ownLoads, List.all_eq_true] at h
    exact ih l (h l (List.mem_finRange l))
  | _ =>
    intro h
    first
      | trivial
      | (rename_i iha ihb; simp only [Expr.ownLoads, Bool.and_eq_true] at h; exact ⟨iha h.1, ihb h.2⟩)
      | (rename_i ih; exact ih h)

/-- The loads of a statement that passes the check with axes (`ax`) are at the own element, when the extents agree. -/
theorem Stmt.Lemmas.loads_of_ownLoadsAx {j w : Nat} {ax : Bool} {c : Ctx R S} {Γ : List Ty} (s : Stmt S Γ)
    (hax : ax = true → AxesAgree c j) :
    ∀ (ρ : Env R Γ) (ws : List (Write R S.outs)), s.ownLoads j w ax = true →
      s.Loads (fun _ {_} b p => OwnLoad j w c.gid b p) c ρ ws := by
  induction s with
  | skip => intro _ _ _; trivial
  | seq a b iha ihb =>
    intro ρ ws h
    simp only [Stmt.ownLoads, Bool.and_eq_true] at h
    exact ⟨iha ρ ws h.1, ihb _ _ h.2⟩
  | assign v e => intro ρ ws h; exact Expr.Lemmas.loads_of_ownLoadsAx ρ e hax h
  | setComp v k e =>
    intro ρ ws h
    simp only [Stmt.ownLoads, Bool.and_eq_true] at h
    exact ⟨Expr.Lemmas.loads_of_ownLoadsAx ρ k hax h.1, Expr.Lemmas.loads_of_ownLoadsAx ρ e hax h.2⟩
  | letMut e rest ih =>
    intro ρ ws h
    simp only [Stmt.ownLoads, Bool.and_eq_true] at h
    exact ⟨Expr.Lemmas.loads_of_ownLoadsAx ρ e hax h.1, ih _ _ h.2⟩
  | ite k t e iht ihe =>
    intro ρ ws h
    simp only [Stmt.ownLoads, Bool.and_eq_true] at h
    refine ⟨Expr.Lemmas.loads_of_ownLoadsAx ρ k hax h.1, ?_⟩
    cases k.eval c ρ with
    | true => exact iht ρ ws h.2.1
    | false => exact ihe ρ ws h.2.2
  | forRange lo hi body ih =>
    intro ρ ws h
    simp only [Stmt.ownLoads, Bool.and_eq_true] at h
    exact ⟨Expr.Lemmas.loads_of_ownLoadsAx ρ lo hax h.1, Expr.Lemmas.loads_of_ownLoadsAx ρ hi hax h.2.1, fun _ _ => ih _ _ h.2.2⟩
  | store v i e =>
    intro ρ ws h
    simp only [Stmt.ownLoads, Bool.and_eq_true] at h
    exact ⟨Expr.Lemmas.loads_of_ownLoadsAx ρ i hax h.1, Expr.Lemmas.loads_of_ownLoadsAx ρ e hax h.2⟩

/-- **The loads of a body that passes the check with axes (`ax`) are at the own element**, in every launch whose
extents agree with those of the buffer (`AxesAgree`, nothing to show without `ax`). -/
theorem Body.Lemmas.loads_of_ownLoadsAx {j w : Nat} {ax : Bool} {c : Ctx R S} {Γ : List Ty} {τ : Ty} (b : Body S Γ τ)
    (hax : ax = true → AxesAgree c j) :
    ∀ ρ : Env R Γ, b.ownLoads j w ax = true → b.Loads (fun {_} b p => OwnLoad j w c.gid b p) c ρ := by
  induction b with
  | ret e => intro ρ h; exact Expr.Lemmas.loads_of_ownLoadsAx ρ e hax h
  | letMut e rest ih =>
    intro ρ h
    simp only [Body.ownLoads, Bool.and_eq_true] at h
    exact ⟨Expr.Lemmas.loads_of_ownLoadsAx ρ e hax h.1, ih _ h.2⟩
  | seq s rest ih =>
    intro ρ h
    simp only [Body.ownLoads, Bool.and_eq_true] at h
    exact ⟨Stmt.Lemmas.loads_of_ownLoadsAx s hax ρ [] h.1, ih _ h.2⟩

/-- The loads of an expression that passes the check are at the own element. -/
theorem Expr.Lemmas.loads_of_ownLoads {j w : Nat} {c : Ctx R S} {Γ : List Ty} (ρ : Env R Γ) {τ : Ty} (e : Expr S Γ τ)
    (h : e.ownLoads j w = true) : e.Loads (fun {_} b p => OwnLoad j w c.gid b p) c ρ :=
  Expr.Lemmas.loads_of_ownLoadsAx (ax := false) ρ e Bool.false_ne_true.elim h

/-- The loads of a statement that passes the check are at the own element. -/
theorem Stmt.Lemmas.loads_of_ownLoads {j w : Nat} {c : Ctx R S} {Γ : List Ty} (s : Stmt S Γ) (ρ : Env R Γ)
    (ws : List (Write R S.outs)) (h : s.ownLoads j w = true) : s.Loads (fun _ {_} b p => OwnLoad j w c.gid b p) c ρ ws :=
  Stmt.Lemmas.loads_of_ownLoadsAx (ax := false) s Bool.false_ne_true.elim ρ ws h

/-- **The loads of a body that passes the check are at the own element**, in every launch. -/
theorem Body.Lemmas.loads_of_ownLoads {j w : Nat} {c : Ctx R S} {Γ : List Ty} {τ : Ty} (b : Body S Γ τ) (ρ : Env R Γ)
    (h : b.ownLoads j w = true) : b.Loads (fun {_} b p => OwnLoad j w c.gid b p) c ρ :=
  Body.Lemmas.loads_of_ownLoadsAx (ax := false) b Bool.false_ne_true.elim ρ h

end NumLean.KernelLang
