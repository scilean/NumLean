/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean

/-!
# `vcgen` on statements of the kernel IR

Triples about statements built from the IR, proved with Lean's `vcgen` and the specifications of
`IR/WPLemmas.lean`, in every model (`∀ R … (c : Ctx R S)`):

* straight-line code: `vcgen` chains the specifications and leaves one equation;
* a loop: `acc := 0; for k in [0:n] do acc := acc + k` leaves `n (n - 1) / 2` in `acc`. The invariant is given
  after `invariants`; what is left is linear arithmetic;
* a body with a loop and a branch (`count_below`): the invariant after `invariants`, both branches walked;
* a staged loop of stores, and from its triple to `Stmt.writes` (`Stmt.Lemmas.of_triple`);
* a per-element kernel that calls a kernel function: `vcgen` takes the call by its specification, and
  `simp only [kernel_eval]` leaves the value in the model (`twiceK.spec_apply`, declared by `kernel_fn`); from the
  triple to `ElemKernel.evalAt` (`ElemKernel.Lemmas.evalAt_of_triple`).
-/

@[expose] public section

open Std.WP Lean.Order
open NumLean.KernelLang NumLean NumLean.Tensor

set_option experimental.vcgen true

namespace NumLean.Tests.KernelLang.Vcgen

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {eposts : EStack⟨⟩}

/-- `x := 1; y := x + x` leaves `2` in `y`, in every model (two integer locals; `x` is the innermost). -/
example (c : Ctx R { params := [], bufs := [] }) :
    Triple (Stmt.At.mk (c := c) (Stmt.seq (.assign .here (.litInt 1))
        (.assign (.there .here) (.ibin .add (.var .here) (.var .here))) : Stmt _ [.int, .int]))
      (fun _ => True) (fun _ σ => σ.ρ.2.1 = 2) eposts := by
  vcgen
  simp [Env.set, Expr.eval, Env.get, IBin.eval]

/-- `acc := 0; for k in [0:n] do acc := acc + k` leaves `n (n - 1) / 2` in `acc` (stated twice): the local is
`acc`, and the loop variable is the innermost local of the body. -/
theorem sum_loop (n : Nat) (c : Ctx R { params := [], bufs := [] }) :
    Triple (Stmt.At.mk (c := c) (Stmt.seq (.assign .here (.litInt 0))
        (.forRange (.litInt 0) (.litInt n)
          (.assign (.there .here) (.ibin .add (.var (.there .here)) (.var .here)))) : Stmt _ [.int]))
      (fun _ => True) (fun _ σ => 2 * σ.ρ.1 = (n : Int) * (n - 1)) eposts := by
  vcgen invariants
  | inv1 => fun l h i σ => l = 0 ∧ h = n ∧ 0 ≤ i ∧ i ≤ max 0 h ∧ 2 * σ.ρ.1 = i * (i - 1)
  all_goals simp_all [Env.set, Expr.eval, Env.get, IBin.eval]
  all_goals first
    | omega
    | (rename_i a; obtain ⟨_, _, h⟩ := a; linarith)

/--
info: 'NumLean.Tests.KernelLang.Vcgen.sum_loop' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms sum_loop

/-- A staged loop of stores, `for% i in [0:n] do out[i] := i`: it issues `n` stores (the triples speak about the
stores a statement issues; the invariant of a staged loop is by the number of statements done). -/
theorem staged_stores (n : Nat) (c : Ctx R { params := [], bufs := [], outs := [.int] }) :
    Triple (Stmt.At.mk (c := c)
        (Stmt.seqOf (List.ofFn fun i : Fin n => Stmt.store .here (.litInt i.val) (.litInt i.val)) : Stmt _ []))
      (fun σ => σ.ws = []) (fun _ σ => σ.ws.length = n) eposts := by
  vcgen invariants
  | inv1 => fun k σ => σ.ws.length = k
  all_goals simp_all

/-- From the triple to the semantics: the statement issues `n` stores (`Stmt.Lemmas.of_triple`). -/
theorem staged_stores_writes (n : Nat) (c : Ctx R { params := [], bufs := [], outs := [.int] }) :
    ((Stmt.seqOf (List.ofFn fun i : Fin n => Stmt.store .here (.litInt i.val) (.litInt i.val)) :
        Stmt { params := [], bufs := [], outs := [.int] } []).writes c ()).length = n :=
  Stmt.Lemmas.of_triple (eposts := ⟨⟩) (staged_stores n c) () rfl

/--
info: 'NumLean.Tests.KernelLang.Vcgen.staged_stores_writes' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms staged_stores_writes

/-- A body with a loop and a branch: `let mut acc := 0; for k in [0:n] do (if k < m then acc := acc + 1); return
acc` returns `min n m` (`0 ≤ n`, `0 ≤ m`). `vcgen` walks both branches under the undecided condition `k < m`. -/
theorem count_below (n m : Int) (hn : 0 ≤ n) (hm : 0 ≤ m) (c : Ctx R { params := [], bufs := [] }) :
    Triple (Body.At.mk (c := c) (.letMut (.litInt 0)
        (.seq (.forRange (.litInt 0) (.litInt n)
            (.ite (.icmp .lt (.var .here) (.litInt m))
              (.assign (.there .here) (.ibin .add (.var (.there .here)) (.litInt 1))) .skip))
          (.ret (.var .here))) : Body _ [] .int))
      (fun _ => True) (fun v _ => v = min n m) eposts := by
  vcgen invariants
  | inv1 => fun l h i σ => l = 0 ∧ h = n ∧ 0 ≤ i ∧ i ≤ max 0 h ∧ σ.ρ.1 = min i m
  all_goals simp only [kernel_eval, decide_eq_true_eq, decide_eq_false_iff_not] at *
  all_goals omega

/-- `x + x`, as a kernel function. -/
kernel_fn twiceK (x : real) : real where
  spec := x + x
  impl := return x + x
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    rfl

/-- `kernel_fn` declares the specification at the arguments, for `kernel_eval`. -/
example (x : R) : twiceK.spec (x, ()) = x + x := twiceK.spec_apply x

/-- An argument named `R`: the kernel function elaborates, and declares no `spec_apply` (it would shadow the
model). -/
kernel_fn negK (R : real) : real where
  spec := -R
  impl := return -R
  correct := by
    intro R' _ Rt _ S Γ c ρ xs d
    rfl

/-- A static binder named `Rt`: the same. -/
kernel_fn idK {Rt : Nat} (x : real[Rt]) : real[Rt] where
  spec := x
  impl := return x
  correct := by
    intro R' _ Rt' _ S Γ c ρ xs d
    rfl

/-- The twin of `idK` whose static binder has another name: it has its `spec_apply`. -/
kernel_fn idDimK {m : Nat} (x : real[m]) : real[m] where
  spec := x
  impl := return x
  correct := by
    intro R' _ Rt' _ S Γ c ρ xs d
    rfl

-- the environment is asked: `f.spec_apply` in a term may be read as a field of the type `KFun` of `f`
run_meta do
  let env ← Lean.getEnv
  for f in [``twiceK, ``idDimK] do
    unless env.contains (f ++ `spec_apply) do throwError "{f}.spec_apply is not declared"
  for f in [``negK, ``idK] do
    if env.contains (f ++ `spec_apply) then throwError "{f}.spec_apply is declared"

/-- A per-element kernel with a call: `2 a u[gid]`, as `twiceK(a) * u[gid]`. -/
@[kernel_body] def scaleK : ElemKernel .real := kernel% (a : real) [u] =>
  let y := twiceK(a)
  return y * u[gid]

/-- The value of a work item of `scaleK`, in every model: `vcgen` walks the `let`, the call and the `return`,
naming the value of each (`x✝ = …`, a hypothesis); the hypotheses are evaluated (`kernel_eval`), then used. -/
theorem scaleK_triple (c : Ctx R scaleK.sig) :
    Triple (Body.At.mk (c := c) scaleK.body) (fun _ => True)
      (fun v _ => v = (c.params.1 + c.params.1) * c.bufs.1.read (c.gid : Int)) eposts := by
  rw [scaleK.body_eq]
  vcgen
  simp only [kernel_eval] at *
  simp only [*]

/-- The same, with `unfold`: the body is the record of `kernel%`, reduced by `dsimp only`. -/
example (c : Ctx R scaleK.sig) :
    Triple (Body.At.mk (c := c) scaleK.body) (fun _ => True)
      (fun v _ => v = (c.params.1 + c.params.1) * c.bufs.1.read (c.gid : Int)) eposts := by
  unfold scaleK
  dsimp only
  vcgen
  simp only [kernel_eval] at *
  simp only [*]

theorem scaleK_evalAt (a : R) (u : BufView R .real) (i : Nat) :
    scaleK.evalAt (a, ()) (u, ()) i = (a + a) * u.read (i : Int) :=
  ElemKernel.Lemmas.evalAt_of_triple (eposts := ⟨⟩) scaleK _ _ i [] (scaleK_triple _)

/--
info: 'NumLean.Tests.KernelLang.Vcgen.scaleK_evalAt' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms scaleK_evalAt

end NumLean.Tests.KernelLang.Vcgen
