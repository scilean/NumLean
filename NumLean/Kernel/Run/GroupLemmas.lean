/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.Internal.Group
public import NumLean.Kernel.Run.IndependentLemmas

/-!
# The values of a work-group, by work item: lemmas

For a proof of the value of a work-group program that reads it one work item and one statement at a time, without
evaluating the group (`docs/design/kernels.md`, "Work-group programs that proofs read"). Proved in
`Run/Internal/Group.lean`.

In the namespace `Prog.Lemmas`:

* `get_sh_step_of_owner`: **the owner of a position**: in a safe step (`Stmt.StepSafe`, the hypothesis of the
  race-freedom proof), the value one work item stores at a position of a shared array is what the array holds there
  after the step; `get_sh_step_of_owner_of_nodup`: the same from the uniqueness of the destinations at the one
  state, for a step whose safety depends on the state;
* `out_eval_share`: **compute, share, use**: the stores to the outputs of three steps, the first computing private
  variables, the second storing into shared arrays, the third reading them (`Prog.SharedHolds`), from what each
  step does for one work item;
* `mem_out_step`: a store of the last step of a work item is a store of the group.

In the namespace `Kernel.Lemmas`: `mem_outStores_of_group`, a store of a group to an output is a store of the
launch (with `getElem_runNew_of_store`, the entry of the launch); `independent_of_tileKeys`, **the independence of a
tile program** from the destinations of its work items (`Kernel.tileKeys`).

Race-freedom from the stores alone: `Stmt.Lemmas.sharedKeysAll_writes` (the keys of a step are `Stmt.storeKeys`,
the index expressions of its stores) and `Prog.Lemmas.stepSafe_of_storeKeys`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Prog.Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {shared : List Ty}

/-- **The owner of a position of a shared array, at one state**: when the stores of the work items of the step
from the state `st` go to different places (`hu`, the condition of `Prog.RaceFree` at this step without the
bounds), the value one work item stores at a position inside the array is what the array holds there after the
step. For a step whose stores are disjoint only from some states; `get_sh_step_of_owner` asks it of every state. -/
theorem get_sh_step_of_owner_of_nodup (groupSize : Nat) (gdims : List Nat) (params : Env R S.params)
    (bufs : Bufs R S.bufs) (g : Nat) {d : Nat} {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ)
    (δ : Env R (counters d)) (st : GroupState R shared S.outs groupSize Γ)
    (hu : ((List.finRange groupSize).flatMap fun lid =>
      Write.sharedKeysAll (S := S) (s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid])).Nodup)
    {τ : Ty} (v : Var shared τ) (p : Nat) (hp : p < (Bufs.get v st.sh).size) (lid : Fin groupSize)
    (w : Write R (shared ++ S.outs)) (hw : w ∈ s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid])
    (x : τ.denote R) (hx : Write.at? v p w = some x) :
    (Bufs.get v ((Prog.step s).eval groupSize gdims params bufs g δ st).sh).get p = x :=
  Internal.get_sh_step_of_owner_of_nodup groupSize gdims params bufs g s δ st hu v p hp lid w hw x hx

/-- **The owner of a position of a shared array**: in a safe step (`Stmt.StepSafe`), the value that one work item
stores at a position inside the array is what the array holds there after the step, whatever the other work items
store. -/
theorem get_sh_step_of_owner (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs)
    (g : Nat) {d : Nat} {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ) (δ : Env R (counters d))
    (st : GroupState R shared S.outs groupSize Γ) (hsafe : Stmt.StepSafe groupSize gdims params bufs g s)
    {τ : Ty} (v : Var shared τ) (p : Nat) (hp : p < (Bufs.get v st.sh).size) (lid : Fin groupSize)
    (w : Write R (shared ++ S.outs)) (hw : w ∈ s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid])
    (x : τ.denote R) (hx : Write.at? v p w = some x) :
    (Bufs.get v ((Prog.step s).eval groupSize gdims params bufs g δ st).sh).get p = x :=
  Internal.get_sh_step_of_owner groupSize gdims params bufs g s δ st hsafe v p hp lid w hw x hx

/-- **Compute, share, use**: three steps of a group. In the first every work item computes its private variables
(`ρ lid`) and stores nothing; in the second it stores `W lid` (a safe step, no store to an output) and assigns
nothing; in the third it reads the shared arrays and stores `O lid` to the outputs, given only that the shared
arrays hold what the second step stored (`Prog.SharedHolds`). The hypotheses are about one work item and one
statement each, for any shared arrays where the statement does not read them. -/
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
      = st.out ++ (List.finRange groupSize).flatMap O :=
  Internal.out_eval_share groupSize gdims params bufs g s₀ s₁ s₂ δ st ρ W O h₀ h₁ hsafe hW h₂

/-- A store of the last step of a work item is among the stores of the group. -/
theorem mem_out_step (groupSize : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat)
    {d : Nat} {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ) (δ : Env R (counters d))
    (st : GroupState R shared S.outs groupSize Γ) (lid : Fin groupSize) (w : Write R S.outs)
    (hw : w ∈ Write.toOuts (S := S) (s.writes (stepCtx gdims params bufs g δ st.sh lid.val) st.pv[lid])) :
    w ∈ ((Prog.step s).eval groupSize gdims params bufs g δ st).out :=
  Internal.mem_out_step groupSize gdims params bufs g s δ st lid w hw

end Prog.Lemmas

/-- **A store of a group is a store of the launch**: a scalar that a store of the group `g` puts into the output
`j` is among the stores of the launch to it (`Kernel.outStores`), the hypothesis of
`Kernel.Lemmas.getElem_runNew_of_store`. -/
theorem Kernel.Lemmas.mem_outStores_of_group {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type}
    [SmallTensorOps R Rt] (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims : List Nat)
    (j g : Nat) (hg : g < axesSize gdims) (w : Write R k.sig.outs) (hw : w ∈ k.evalGroup params bufs gdims g)
    (e : Int × R) (he : e ∈ Write.scalarsAt j w) : e ∈ k.outStores params bufs gdims j :=
  Kernel.Internal.mem_outStores_of_group k params bufs gdims j g hg w hw e he

/-! ### Race-freedom from the store statements, the independence of a tile program -/

section Keys

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {shared : List Ty}

/-- **The keys of the stores of a step to shared arrays, from its stores alone**: the index expressions of the
stores to the first `shared.length` buffers, evaluated where the statement evaluates them (`Stmt.storeKeys`), and
not the values stored. -/
theorem Stmt.Lemmas.sharedKeysAll_writes {d : Nat} {Γ : List Ty} (c : Ctx R (stepSig S shared d))
    (s : Stmt (stepSig S shared d) Γ) (ρ : Env R Γ) :
    Write.sharedKeysAll (S := S) (s.writes c ρ) = s.storeKeys c shared.length ρ := by
  rw [Write.Internal.sharedKeysAll_eq_filter]
  exact Stmt.Internal.storeKeys_eq c shared.length s ρ

/-- A step whose stores to shared arrays go to different places, by their index expressions alone, is safe. -/
theorem Prog.Lemmas.stepSafe_of_storeKeys (groupSize : Nat) (gdims : List Nat) (params : Env R S.params)
    (bufs : Bufs R S.bufs) (g : Nat) {d : Nat} {Γ : List Ty} (s : Stmt (stepSig S shared d) Γ)
    (h : ∀ (δ : Env R (counters d)) (sh : Bufs R shared) (pv : Vector (Env R Γ) groupSize),
      ((List.finRange groupSize).flatMap fun lid =>
        s.storeKeys (stepCtx gdims params bufs g δ sh lid.val) shared.length pv[lid]).Nodup) :
    Stmt.StepSafe groupSize gdims params bufs g s := by
  intro δ sh pv
  simp only [Stmt.Lemmas.sharedKeysAll_writes]
  exact h δ sh pv

end Keys

/-- **The launch of a tile program is independent** (a launch over one axis of `groups` groups, its output `0`): a
program whose groups of `L` work items each store the
`w` scalars of the cells `g (L - 1) + lid`, `lid < L - 1`, below `n` (`Kernel.tileKeys`), with race-free steps, is
independent for every size of the output. The destinations come from the equation of a group, the one the value
proof states (`Prog.Lemmas.out_eval_share`). -/
theorem Kernel.Lemmas.independent_of_tileKeys {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type}
    [SmallTensorOps R Rt] (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (L w : Nat)
    (n : Int) (groups m : Nat)
    (hrace : ∀ g, g < groups → k.body.RaceFree k.groupSize [groups] params bufs g () k.initState)
    (hk : ∀ g, ((k.evalGroup params bufs [groups] g).flatMap (Write.scalarsAt 0)).map Prod.fst
      = (List.finRange L).flatMap (Kernel.tileKeys L w n g)) :
    k.Independent params bufs [groups] m :=
  Kernel.Internal.independent_of_tileKeys k params bufs L w n groups m hrace hk

end NumLean.KernelLang
