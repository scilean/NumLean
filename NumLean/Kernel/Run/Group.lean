/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.Independent

/-!
# The values of a work-group, by work item

What the lemmas of `Run/GroupLemmas.lean` speak of, for proofs that read the value of a work-group program one work
item and one statement at a time (`docs/design/kernels.md`, "Work-group programs that proofs read"):

* `Prog.SharedHolds sh₀ sh W`: the shared arrays `sh` hold what the stores `W lid` of the work items put there, and
  have the sizes of `sh₀`. The hypothesis of the step that reads them, in `Prog.Lemmas.out_eval_share`;
* `Stmt.storeKeys c m s ρ`: the destinations of the stores of `s` to its first `m` buffers, from the index
  expressions of its stores alone (`Stmt.Lemmas.sharedKeysAll_writes`);
* `Kernel.tileKeys L w n g lid`: the destinations of a work item of a tile program, `L - 1` cells of `w` scalars per
  group of `L` (`Kernel.Lemmas.independent_of_tileKeys`).

There are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {shared : List Ty}

/-- **The shared arrays hold what was stored**: `sh` has the sizes of `sh₀`, and at every position inside them
that a store of `W lid` (of any work item `lid`) goes to, the value of that store. -/
def Prog.SharedHolds {G : Nat} (sh₀ sh : Bufs R shared) (W : Fin G → List (Write R (shared ++ S.outs))) : Prop :=
  (∀ {τ : Ty} (v : Var shared τ), (Bufs.get v sh).size = (Bufs.get v sh₀).size) ∧
  ∀ {τ : Ty} (v : Var shared τ) (p : Nat), p < (Bufs.get v sh₀).size → ∀ (lid : Fin G), ∀ w ∈ W lid, ∀ x,
    Write.at? v p w = some x → (Bufs.get v sh).get p = x

/-! ### The keys of the stores of a statement, from its stores alone -/

section Keys

variable [ROps R] {T : Sig}

/-- **The destinations of the stores of a statement to the first `m` buffers it may store to**, as (buffer,
index): the index expressions of its stores, evaluated in the environment the statement builds, and not the stored
values. For a step (`stepSig`, `m` the number of shared arrays) these are `Write.sharedKeysAll` of its stores
(`Stmt.Lemmas.sharedKeysAll_writes`). The environment is still the evaluated one (`seq` passes `a.eval c ρ`,
`letMut` passes `e.eval c ρ`), so a proof by `simp` still meets the computations of the step, and a kernel function
called in it must be unfolded; only the stored values themselves are left out. -/
def Stmt.storeKeys (c : Ctx R T) (m : Nat) : {Γ : List Ty} → Stmt T Γ → Env R Γ → List (Nat × Int)
  | _, .skip, _ => []
  | _, .seq a b, ρ => a.storeKeys c m ρ ++ b.storeKeys c m (a.eval c ρ)
  | _, .assign _ _, _ => []
  | _, .setComp _ _ _, _ => []
  | _, .letMut e rest, ρ => rest.storeKeys c m (e.eval c ρ, ρ)
  | _, .ite k t e, ρ => bif k.eval c ρ then t.storeKeys c m ρ else e.storeKeys c m ρ
  | _, .forRange lo hi body, ρ =>
    let l : Int := lo.eval c ρ
    let h : Int := hi.eval c ρ
    (forLoop l (h - l).toNat
      (fun i (st : Env R _ × List (Nat × Int)) => ((body.eval c (i, st.1)).2, st.2 ++ body.storeKeys c m (i, st.1)))
      (ρ, [])).2
  | _, .store b i _, ρ => if b.idx < m then [(b.idx, i.eval c ρ)] else []

end Keys

/-! ### The cells of a tile -/

/-- **The destinations of the work item `lid` of the group `g` of a tile program**: the `w` scalars of the cell
`j = g (L - 1) + lid` when `lid < L - 1` and `j < n`, none otherwise. A group of `L` work items owns `L - 1` cells
(the last work item computes the halo of its neighbours), the shape of `Kernel.Lemmas.independent_of_tileKeys`. -/
def Kernel.tileKeys (L w : Nat) (n : Int) (g : Nat) (lid : Fin L) : List Int :=
  if (lid.val : Int) < (L : Int) - 1 ∧ (g : Int) * ((L : Int) - 1) + lid.val < n then
    (List.range w).map fun c : Nat => (w : Int) * ((g : Int) * ((L : Int) - 1) + lid.val) + (c : Int)
  else []

end NumLean.KernelLang
