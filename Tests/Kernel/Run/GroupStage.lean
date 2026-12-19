/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Util
public meta import Tests.Kernel.Util

/-!
# A stage of a conservation law as a work-group program: faces once, in shared memory

Lanyon's K5 stage (`Lanyon/Euler/Internal/Impl/StageGroup.lean`, `eulerMinmodG`), reduced: three scalars per cell,
periodic neighbours, and the face function `faceK` in the place of the reconstruction and the Rusanov flux (a
kernel function, so the proofs read it through its specification only). `stageG L` is a group of `L` work items
that owns the cells `g (L - 1) … g (L - 1) + L - 2`:

* step 0: the work item `lid` computes the face `j = g (L - 1) + lid` from the cells `j - 2 … j + 1`;
* step 1: it stores the face at `s[3 lid … 3 lid + 2]`;
* step 2: the work item `lid < L - 1` with `j < n` stores the new cell `j`, `u_j + τ (-1/h (F_{j+1} - F_j))`, from
  the shared faces `lid` and `lid + 1`.

`stageK` is the same stage as a per-element kernel (every face computed twice), the reference of the bits.

Proved for every `L ≥ 2`, number of cells, input and model, from one lemma per step (`step0_eval`, `step1_eval`,
`step2_writes`, about `stageG.step0` … of `derive_steps`), without evaluating a group:

* `stageG_group`: the stores of a group are those of its work items, `itemOuts` (`Prog.Lemmas.out_eval_share`);
* `stageG_value`: **the entry `d` of the launch is the scalar `d % 3` of the new cell `d / 3`**, `stageCell`
  (`Kernel.Lemmas.getElem_runNew_of_store`, `mem_outStores_of_group`);
* `getElem_stageRun_stageK`: **the same entry is the scalar `d % 3` of the element of `stageK` at `d / 3`**, the
  per-element stage (`stageK_evalAt`: the element of `stageK` is `stageCell`);
* `stageG_independent`: the launch is independent (`Kernel.Lemmas.independent_of_tileKeys`, from `stageG_group`);
  the safety of the step that shares the faces is read from its store statements (`step1_safe`,
  `Stmt.Lemmas.sharedKeysAll_writes`), and so is that of a step that computes the face and stores it
  (`stageG1_step0_safe`, `Prog.Lemmas.stepSafe_of_storeKeys`, on `stageG1`, the first two steps merged).

`run`: the stores of `stageG` by the reference semantics are those of `stageK`, bit for bit, at `Float64`, on
1–17 cells and groups of 2, 3 and 8 work items; and so are the launches on the host (`stageRun`, `runFlat`), up
to 1000 cells in groups of 64, also through `Kernel.memo` (`stageRunMemo`).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.GroupStage

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang

/-- The face from the four cells around it (a stand-in for a numerical flux). -/
kernel_fn faceK (a : real[3]) (b : real[3]) (c : real[3]) (d : real[3]) : real[3] where
  spec := vzip RBin.sub.eval (vzip RBin.add.eval b c) (vzip RBin.sub.eval d a)
  impl := return (b + c) - (d - a)
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    rfl

/-- The stage as a work-group program of `L` work items, each face once (module documentation). -/
def stageG (L : Nat) : Kernel := kernel% (n : int) (h τ : real) [u] -> [out] shared [s[3 * L]] items L =>
  let j := gid * ↑(L - 1) + lid
  let jm2 := (j - 2 + 2 * n) % n
  let jm1 := (j - 1 + 2 * n) % n
  let j0 := (j + 2 * n) % n
  let jp1 := (j + 1 + 2 * n) % n
  let a := vec(u[3 * jm2], u[3 * jm2 + 1], u[3 * jm2 + 2])
  let b := vec(u[3 * jm1], u[3 * jm1 + 1], u[3 * jm1 + 2])
  let c := vec(u[3 * j0], u[3 * j0 + 1], u[3 * j0 + 2])
  let d := vec(u[3 * jp1], u[3 * jp1 + 1], u[3 * jp1 + 2])
  let f := faceK(a, b, c, d)
  syncgroup
  s[3 * lid] := f[0]
  s[3 * lid + 1] := f[1]
  s[3 * lid + 2] := f[2]
  syncgroup
  if lid < ↑(L - 1) then
    if gid * ↑(L - 1) + lid < n then
      let fL := vec(s[3 * lid], s[3 * lid + 1], s[3 * lid + 2])
      let fR := vec(s[3 * lid + 3], s[3 * lid + 4], s[3 * lid + 5])
      let r := c + τ * (-1 / h * (fR - fL))
      out[3 * (gid * ↑(L - 1) + lid)] := r[0]
      out[3 * (gid * ↑(L - 1) + lid) + 1] := r[1]
      out[3 * (gid * ↑(L - 1) + lid) + 2] := r[2]

derive_steps stageG

/-- `stageG` with its first two steps merged: one step computes the face and stores it into the shared array, the
case of `Stmt.Lemmas.sharedKeysAll_writes` (`stageG1_step0_safe`). -/
def stageG1 (L : Nat) : Kernel := kernel% (n : int) (h τ : real) [u] -> [out] shared [s[3 * L]] items L =>
  let j := gid * ↑(L - 1) + lid
  let jm2 := (j - 2 + 2 * n) % n
  let jm1 := (j - 1 + 2 * n) % n
  let j0 := (j + 2 * n) % n
  let jp1 := (j + 1 + 2 * n) % n
  let a := vec(u[3 * jm2], u[3 * jm2 + 1], u[3 * jm2 + 2])
  let b := vec(u[3 * jm1], u[3 * jm1 + 1], u[3 * jm1 + 2])
  let c := vec(u[3 * j0], u[3 * j0 + 1], u[3 * j0 + 2])
  let d := vec(u[3 * jp1], u[3 * jp1 + 1], u[3 * jp1 + 2])
  let f := faceK(a, b, c, d)
  s[3 * lid] := f[0]
  s[3 * lid + 1] := f[1]
  s[3 * lid + 2] := f[2]
  syncgroup
  if lid < ↑(L - 1) then
    if gid * ↑(L - 1) + lid < n then
      let fL := vec(s[3 * lid], s[3 * lid + 1], s[3 * lid + 2])
      let fR := vec(s[3 * lid + 3], s[3 * lid + 4], s[3 * lid + 5])
      let r := c + τ * (-1 / h * (fR - fL))
      out[3 * (gid * ↑(L - 1) + lid)] := r[0]
      out[3 * (gid * ↑(L - 1) + lid) + 1] := r[1]
      out[3 * (gid * ↑(L - 1) + lid) + 2] := r[2]

derive_steps stageG1


/-- The same stage, one work item per cell, both faces computed by the work item. -/
def stageK : ElemKernel (.vec 3) := kernel% (n : int) (h τ : real) [u] : real[3] =>
  let jm2 := (gid - 2 + 2 * n) % n
  let jm1 := (gid - 1 + 2 * n) % n
  let j0 := (gid + 2 * n) % n
  let jp1 := (gid + 1 + 2 * n) % n
  let jp2 := (gid + 2 + 2 * n) % n
  let a := vec(u[3 * jm2], u[3 * jm2 + 1], u[3 * jm2 + 2])
  let b := vec(u[3 * jm1], u[3 * jm1 + 1], u[3 * jm1 + 2])
  let c := vec(u[3 * j0], u[3 * j0 + 1], u[3 * j0 + 2])
  let d := vec(u[3 * jp1], u[3 * jp1 + 1], u[3 * jp1 + 2])
  let e := vec(u[3 * jp2], u[3 * jp2 + 1], u[3 * jp2 + 2])
  let fL := faceK(a, b, c, d)
  let fR := faceK(b, c, d, e)
  return c + τ * (-1 / h * (fR - fL))

/-- The number of groups of `L` work items over `n` cells, `L - 1` cells each. -/
def groupCount (L n : Nat) : Nat := (n + L - 2) / (L - 1)

section
variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
open Prog.Lemmas

/-- The cell `x` of a buffer of three scalars per cell. -/
def cellAt (u : BufView R .real) (x : Int) : SmallTensor R h(3) :=
  SmallTensor.ofFn1 fun k : Fin 3 => u.read (3 * x + k)

/-- The periodic neighbour index. -/
def wrap (n x : Int) : Int := (x + 2 * n).tmod n

/-- The face `j`. -/
def faceAt (n : Int) (u : BufView R .real) (j : Int) : SmallTensor R h(3) :=
  faceK.spec (cellAt u (wrap n (j - 2)), cellAt u (wrap n (j - 1)), cellAt u (wrap n j), cellAt u (wrap n (j + 1)), ())

/-- The private variables of the work item `lid` of the group `g` after the first step. -/
def item (L : Nat) (n : Int) (u : BufView R .real) (g lid : Nat) (a : Int) :
    Env R [.vec 3, .vec 3, .vec 3, .vec 3, .vec 3, .int, .int, .int, .int, .int, .int] :=
  let j : Int := (g : Int) * ((L : Int) - 1) + lid
  (faceAt n u j, cellAt u (wrap n (j + 1)), cellAt u (wrap n j), cellAt u (wrap n (j - 1)), cellAt u (wrap n (j - 2)),
    wrap n (j + 1), wrap n j, wrap n (j - 1), wrap n (j - 2), j, a, ())

theorem eval_cell3 {S : Sig} {Γ : List Ty} (C : Ctx R S) (ρ : Env R Γ) (b : Var S.bufs .real)
    (e : Expr S Γ .int) :
    Expr.eval C ρ (Expr.ofFn1 ![Expr.loadN b [Expr.ibin .mul (.litInt 3) e],
      Expr.loadN b [Expr.ibin .add (Expr.ibin .mul (.litInt 3) e) (.litInt 1)],
      Expr.loadN b [Expr.ibin .add (Expr.ibin .mul (.litInt 3) e) (.litInt 2)]]) = cellAt (C.bufs.get b) (e.eval C ρ) := by
  rw [Expr.Lemmas.eval_ofFn1]
  unfold cellAt
  congr 1
  funext k
  match k with
  | ⟨0, _⟩ => simp [Expr.loadN, Expr.eval, IBin.eval]
  | ⟨1, _⟩ => simp [Expr.loadN, Expr.eval, IBin.eval]
  | ⟨2, _⟩ => simp [Expr.loadN, Expr.eval, IBin.eval]

theorem step0_eval (L : Nat) (n : Int) (h τ : R) (u : BufView R .real) (gdims : List Nat) (g : Nat)
    (sh : Bufs R [.real]) (lid : Nat) (ρ : Env R [.vec 3, .vec 3, .vec 3, .vec 3, .vec 3, .int, .int, .int, .int, .int, .int]) :
    (stageG.step0 L).eval (stepCtx (R := R) gdims (S := { params := [.int, .real, .real], bufs := [.real], outs := [.real] }) (n, (h, (τ, ()))) (u, ()) g () sh lid) ρ
      = item L n u g lid ρ.2.2.2.2.2.2.2.2.2.2.1 := by
  delta stageG.step0
  simp only [Stmt.eval, Expr.eval, Env.get, Env.set, stepCtx, Env.append, Bufs.append, Bufs.get, faceK.correct, eval_cell3]
  simp only [Env.get, Vars.vals, IBin.eval]
  rfl

@[reducible] def stSig : Sig := { params := [.int, .real, .real], bufs := [.real], outs := [.real] }

/-- The store of a real to the shared array. -/
def shW (i : Int) (x : R) : Write R ([Ty.real] ++ [Ty.real]) := { τ := .real, target := .here, idx := i, val := x }
/-- The store of a real to the output. -/
def outW (i : Int) (x : R) : Write R ([Ty.real] ++ [Ty.real]) := { τ := .real, target := .there .here, idx := i, val := x }

theorem step1_eval (L : Nat) (n : Int) (h τ : R) (u : BufView R .real) (gdims : List Nat) (g : Nat)
    (sh : Bufs R [.real]) (lid : Nat) (a : Int) :
    (stageG.step1 L).eval (stepCtx (R := R) gdims (S := stSig) (n, (h, (τ, ()))) (u, ()) g () sh lid) (item L n u g lid a)
      = item L n u g lid a ∧
    (stageG.step1 L).writes (stepCtx (R := R) gdims (S := stSig) (n, (h, (τ, ()))) (u, ()) g () sh lid) (item L n u g lid a)
      = [shW (3 * lid) (vcomp (faceAt n u ((g : Int) * ((L : Int) - 1) + lid)) 0),
         shW (3 * lid + 1) (vcomp (faceAt n u ((g : Int) * ((L : Int) - 1) + lid)) 1),
         shW (3 * lid + 2) (vcomp (faceAt n u ((g : Int) * ((L : Int) - 1) + lid)) 2)] := by
  delta stageG.step1
  refine ⟨rfl, ?_⟩
  rfl
theorem eval_loads3 {S : Sig} {Γ : List Ty} (C : Ctx R S) (ρ : Env R Γ) (b : Var S.bufs .real)
    (i0 i1 i2 : Expr S Γ .int) :
    Expr.eval C ρ (Expr.ofFn1 ![Expr.load b i0, Expr.load b i1, Expr.load b i2])
      = SmallTensor.ofFn1 ![(C.bufs.get b).read (i0.eval C ρ), (C.bufs.get b).read (i1.eval C ρ),
          (C.bufs.get b).read (i2.eval C ρ)] := by
  rw [Expr.Lemmas.eval_ofFn1]
  congr 1
  funext k
  match k with
  | ⟨0, _⟩ => rfl
  | ⟨1, _⟩ => rfl
  | ⟨2, _⟩ => rfl

omit [ROps R] in
theorem ext1 {m : ℕ} {x y : SmallTensor R h(m)} (h : ∀ (k : ℕ) (hk : k < m), x[k] = y[k]) : x = y := by
  ext t
  rw [← show FinHTuple.ix1 (FinHTuple.toFin1 t) = t by
    rw [FinHTuple.Lemmas.toFin1_eq_toFin, FinHTuple.Lemmas.ix1_eq_ofFin, FinHTuple.Lemmas.ofFin_toFin]]
  simpa using h _ (FinHTuple.toFin1 t).2

omit [ROps R] in
theorem ofFn1_three_eq (v : SmallTensor R h(3)) (x0 x1 x2 : R) (h0 : x0 = v[(0 : Nat)]) (h1 : x1 = v[(1 : Nat)])
    (h2 : x2 = v[(2 : Nat)]) : SmallTensor.ofFn1 ![x0, x1, x2] = v := by
  refine ext1 fun k hk => ?_
  rw [SmallTensor.Lemmas.getElem_ofFn1 _ k hk]
  match k, hk with
  | 0, _ => exact h0
  | 1, _ => exact h1
  | 2, _ => exact h2

theorem vcomp3 (v : SmallTensor R h(3)) :
    vcomp v 0 = v[(0 : Nat)] ∧ vcomp v 1 = v[(1 : Nat)] ∧ vcomp v 2 = v[(2 : Nat)] :=
  ⟨NumLean.KernelLang.Expr.Lemmas.vcomp_vec v ⟨0, by decide⟩, NumLean.KernelLang.Expr.Lemmas.vcomp_vec v ⟨1, by decide⟩, NumLean.KernelLang.Expr.Lemmas.vcomp_vec v ⟨2, by decide⟩⟩

/-- The new cell `j` of the stage: `u_j + τ (-1/h (F_{j+1} - F_j))`. -/
def stageCell (n : Int) (h τ : R) (u : BufView R .real) (j : Int) : SmallTensor R h(3) :=
  vzip RBin.add.eval (cellAt u (wrap n j))
    (vzip RBin.mul.eval (SmallTensor.const τ)
      (vzip RBin.mul.eval (SmallTensor.const (RBin.div.eval (RUn.neg.eval (litNatVal 1)) h))
        (vzip RBin.sub.eval (faceAt n u (j + 1)) (faceAt n u j))))

/-- **The element of the per-element stage is the new cell**: `stageK` at the work item `i` is `stageCell` there. -/
theorem stageK_evalAt (n : Int) (h τ : R) (bufs : Bufs R [.real]) (i : Nat) (gdims : List Nat) :
    stageK.evalAt (R := R) (n, (h, (τ, ()))) bufs i gdims = stageCell n h τ bufs.1 i := by
  unfold ElemKernel.evalAt
  simp only [stageK, Body.eval, Expr.eval, Env.get, Env.set, Bufs.get, faceK.correct, eval_cell3]
  simp only [Env.get, Vars.vals, IBin.eval]
  unfold stageCell faceAt
  simp only [wrap, show (i : Int) + 1 - 2 = i - 1 by ring, show (i : Int) + 1 - 1 = i by ring,
    show (i : Int) + 1 + 1 = i + 2 by ring]

/-- The store of a real to the output, as a store of the launch. -/
def oW (i : Int) (x : R) : Write R [Ty.real] := { τ := .real, target := .here, idx := i, val := x }

theorem step2_writes (L : Nat) (n : Int) (h τ : R) (u : BufView R .real) (gdims : List Nat) (g : Nat)
    (sh : Bufs R [.real]) (hsz : sh.1.size = 3 * L)
    (hval : ∀ l : Nat, l < L → ∀ (k : Nat) (hk : k < 3),
      sh.1.get (3 * l + k) = (faceAt n u ((g : Int) * ((L : Int) - 1) + l))[k])
    (lid : Fin L) (a : Int) :
    Write.toOuts (S := stSig) ((stageG.step2 L).writes (stepCtx (R := R) gdims (S := stSig) (n, (h, (τ, ()))) (u, ()) g () sh lid)
      (item L n u g lid a))
      = if (lid.val : Int) < (L : Int) - 1 ∧ (g : Int) * ((L : Int) - 1) + lid.val < n then
          [oW (3 * ((g : Int) * ((L : Int) - 1) + lid.val)) (stageCell n h τ u ((g : Int) * ((L : Int) - 1) + lid.val))[0],
           oW (3 * ((g : Int) * ((L : Int) - 1) + lid.val) + 1) (stageCell n h τ u ((g : Int) * ((L : Int) - 1) + lid.val))[1],
           oW (3 * ((g : Int) * ((L : Int) - 1) + lid.val) + 2) (stageCell n h τ u ((g : Int) * ((L : Int) - 1) + lid.val))[2]]
        else [] := by
  have hread : ∀ (l : Nat) (i0 i1 i2 : Int), l < L → i0 = 3 * l → i1 = 3 * l + 1 → i2 = 3 * l + 2 →
      SmallTensor.ofFn1 ![sh.1.read i0, sh.1.read i1, sh.1.read i2]
        = faceAt n u ((g : Int) * ((L : Int) - 1) + l) := by
    intro l i0 i1 i2 hl e0 e1 e2
    refine ofFn1_three_eq _ _ _ _ ?_ ?_ ?_
    · rw [e0, show (3 * (l : Int)) = ((3 * l + 0 : Nat) : Int) by push_cast; ring,
        BufView.Lemmas.read_natCast _ _ (by rw [hsz]; omega), hval l hl 0 (by decide)]
    · rw [e1, show (3 * (l : Int) + 1) = ((3 * l + 1 : Nat) : Int) by push_cast; ring,
        BufView.Lemmas.read_natCast _ _ (by rw [hsz]; omega), hval l hl 1 (by decide)]
    · rw [e2, show (3 * (l : Int) + 2) = ((3 * l + 2 : Nat) : Int) by push_cast; ring,
        BufView.Lemmas.read_natCast _ _ (by rw [hsz]; omega), hval l hl 2 (by decide)]
  delta stageG.step2
  simp only [Stmt.writes, Stmt.eval, Expr.eval, Env.get, stepCtx, IBin.eval, item, Cmp.evalInt, Bufs.get,
    Bufs.append, Env.append, eval_loads3, Expr.loadN]
  by_cases c1 : (lid.val : Int) < (L : Int) - 1 <;> by_cases c2 : (g : Int) * ((L : Int) - 1) + lid.val < n <;>
    simp only [c1, c2, decide_true, decide_false, Bool.cond_true, Bool.cond_false, and_self, and_false, false_and, ite_true, ite_false]
  · rw [hread lid.val (3 * (lid.val : Int)) (3 * (lid.val : Int) + 1) (3 * (lid.val : Int) + 2) lid.isLt rfl rfl rfl,
      hread (lid.val + 1) (3 * (lid.val : Int) + 3) (3 * (lid.val : Int) + 4) (3 * (lid.val : Int) + 5) (by omega)
        (by push_cast; ring) (by push_cast; ring) (by push_cast; ring)]
    simp only [Write.toOuts, List.cons_append, List.nil_append, List.filterMap_cons, List.filterMap_nil, Var.split, oW,
      stageCell]
    push_cast
    simp only [(vcomp3 _).1, (vcomp3 _).2.1, (vcomp3 _).2.2, Int.add_assoc]
  all_goals rfl
theorem step0_writes (L : Nat) (n : Int) (h τ : R) (u : BufView R .real) (gdims : List Nat) (g : Nat)
    (sh : Bufs R [.real]) (lid : Nat) (ρ : Env R [.vec 3, .vec 3, .vec 3, .vec 3, .vec 3, .int, .int, .int, .int, .int, .int]) :
    (stageG.step0 L).writes (stepCtx (R := R) gdims (S := stSig) (n, (h, (τ, ()))) (u, ()) g () sh lid) ρ = [] := by
  delta stageG.step0
  simp only [Stmt.writes, List.append_nil]
  rfl

theorem step1_safe (L : Nat) (params : Env R [.int, .real, .real]) (u : BufView R .real) (groups g : Nat) :
    Stmt.StepSafe (R := R) (S := stSig) L [groups] params (u, ()) g (stageG.step1 L) := by
  refine Prog.Lemmas.stepSafe_of_disjoint _ _ _ _ _ _ ?_ ?_
  · intro δ sh ρ lid
    rw [Stmt.Lemmas.sharedKeysAll_writes]
    simp [stageG.step1, Stmt.storeKeys, Expr.eval, stepCtx, Env.get, IBin.eval, Var.idx]
  · intro δ sh ρ ρ' lid lid' k hk hk'
    rw [Stmt.Lemmas.sharedKeysAll_writes] at hk hk'
    simp [stageG.step1, Stmt.storeKeys, Expr.eval, stepCtx, Env.get, IBin.eval, Var.idx] at hk hk'
    apply Fin.ext
    rcases hk with rfl | rfl | rfl <;> simp only [Prod.ext_iff] at hk' <;> omega

/-- **A step that computes the face and stores it is safe**, from the index expressions of its stores alone
(`Prog.Lemmas.stepSafe_of_storeKeys`): the keys are the index expressions, evaluated in the environment the step
builds, so `simp` still walks the computation of the face and must unfold `faceK`. A proof by `Stmt.writes` and
`stepSafe_of_disjoint` is no slower here; the slow case of the Lanyon stage (over 3 minutes) is not reproduced by this
reduction. -/
theorem stageG1_step0_safe (L : Nat) (params : Env R [.int, .real, .real]) (u : BufView R .real) (groups g : Nat) :
    Stmt.StepSafe (R := R) (S := stSig) L [groups] params (u, ()) g (stageG1.step0 L) := by
  refine Prog.Lemmas.stepSafe_of_storeKeys _ _ _ _ _ _ fun δ sh pv => ?_
  rw [List.nodup_flatMap]
  refine ⟨fun lid _ => ?_,
    List.Nodup.pairwise_of_forall_ne (List.nodup_finRange L) fun lid _ lid' _ hne k hk hk' => hne ?_⟩
  · simp [stageG1.step0, faceK, Stmt.storeKeys, Expr.eval, stepCtx, Env.get, IBin.eval, Var.idx]
  · simp [stageG1.step0, faceK, Stmt.storeKeys, Expr.eval, stepCtx, Env.get, IBin.eval, Var.idx] at hk hk'
    apply Fin.ext
    rcases hk with rfl | rfl | rfl <;> simp only [Prod.ext_iff] at hk' <;> omega

/-- The stores of the work item `lid` of the group `g` to the output. -/
def itemOuts (L : Nat) (n : Int) (h τ : R) (u : BufView R .real) (g : Nat) (lid : Fin L) : List (Write R [Ty.real]) :=
  if (lid.val : Int) < (L : Int) - 1 ∧ (g : Int) * ((L : Int) - 1) + lid.val < n then
    [oW (3 * ((g : Int) * ((L : Int) - 1) + lid.val)) (stageCell n h τ u ((g : Int) * ((L : Int) - 1) + lid.val))[0],
     oW (3 * ((g : Int) * ((L : Int) - 1) + lid.val) + 1) (stageCell n h τ u ((g : Int) * ((L : Int) - 1) + lid.val))[1],
     oW (3 * ((g : Int) * ((L : Int) - 1) + lid.val) + 2) (stageCell n h τ u ((g : Int) * ((L : Int) - 1) + lid.val))[2]]
  else []

theorem stageG_group (L : Nat) (n : Int) (h τ : R) (u : BufView R .real) (groups g : Nat) :
    (stageG L).evalGroup (R := R) (n, (h, (τ, ()))) (u, ()) [groups] g
      = (List.finRange L).flatMap (itemOuts L n h τ u g) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
  simp only [stageG, out_eval_letMut, eval_seq, eval_skip]
  refine (Prog.Lemmas.out_eval_share (S := stSig) _ _ _ _ _ (stageG.step0 L) (stageG.step1 L) (stageG.step2 L) _ _
    _
    (fun lid => [shW (3 * lid.val) (vcomp (faceAt n u ((g : Int) * ((L : Int) - 1) + lid.val)) 0),
         shW (3 * lid.val + 1) (vcomp (faceAt n u ((g : Int) * ((L : Int) - 1) + lid.val)) 1),
         shW (3 * lid.val + 2) (vcomp (faceAt n u ((g : Int) * ((L : Int) - 1) + lid.val)) 2)])
    (itemOuts L n h τ u g)
    (fun sh lid => ⟨step0_eval L n h τ u [groups] g sh lid.val _, step0_writes L n h τ u [groups] g sh lid.val _⟩)
    ?_ ?_ ?_ ?_).trans ?_
  · intro sh lid
    exact step1_eval L n h τ u [groups] g sh lid.val _
  · exact step1_safe L _ u groups g
  · intro lid; rfl
  · intro sh hold lid
    refine (step2_writes L n h τ u [groups] g sh ((hold.1 Var.here).trans rfl) (fun l hl k hk => ?_) lid _).trans rfl
    have hsz0 : 3 * l + k < (Bufs.get Var.here (Bufs.zerosN (R := R) [Ty.real] [3 * L])).size := by
      show 3 * l + k < 3 * L
      omega
    have hk' : (k : Int) = ((⟨k, hk⟩ : Fin 3).val : Int) := rfl
    refine (hold.2 Var.here (3 * l + k) hsz0 ⟨l, hl⟩
      (shW (3 * l + k) (vcomp (faceAt n u ((g : Int) * ((L : Int) - 1) + l)) k)) ?_
      (vcomp (faceAt n u ((g : Int) * ((L : Int) - 1) + l)) k) ?_).trans ?_
    · match k, hk with
      | 0, _ => exact List.mem_cons_self ..
      | 1, _ => exact List.mem_cons_of_mem _ (List.mem_cons_self ..)
      | 2, _ => exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
    · simp [Write.at?, shW, Var.split, Var.castTo?]
    · exact NumLean.KernelLang.Expr.Lemmas.vcomp_vec _ ⟨k, hk⟩
  · exact List.nil_append _

/-- The cell `i < n` is the cell `i % (L - 1)` of the group `i / (L - 1)`, one of the groups of the launch. -/
theorem mem_group_of_cell (L n : Nat) (hL : 2 ≤ L) (i : Nat) (hi : i < n) :
    i / (L - 1) < groupCount L n ∧ i % (L - 1) < L - 1 ∧ i = i / (L - 1) * (L - 1) + i % (L - 1) := by
  have hK : 0 < L - 1 := by omega
  refine ⟨?_, Nat.mod_lt _ hK, (Nat.div_add_mod' i (L - 1)).symm⟩
  unfold groupCount
  have e : n + L - 2 = (n - 1) + (L - 1) := by omega
  rw [e, Nat.add_div_right _ hK]
  exact Nat.lt_succ_of_le (Nat.div_le_div_right (by omega))

/-- The steps of `stageG` are safe: only the second stores to the shared array. -/
theorem stageG_stepsSafe (L : Nat) (params : Env R [.int, .real, .real]) (u : BufView R .real) (groups g : Nat) :
    (stageG L).body.AllSteps (fun s => Stmt.StepSafe (R := R) (S := stSig) L [groups] params (u, ()) g s) := by
  rw [stageG.body_eq]
  simp only [Prog.AllSteps]
  obtain ⟨n, h, τ, ⟨⟩⟩ := params
  refine ⟨fun δ sh pv => ?_, step1_safe L _ u groups g,
    stepSafe_of_noShared _ _ _ _ _ _ (by
      simp [stageG.step2, Stmt.sharedStores, Stmt.storesTo, Var.idx, show (stageG L).shared.length = 1 from rfl]),
    trivial⟩
  convert List.nodup_nil
  exact List.flatMap_eq_nil_iff.mpr fun lid _ =>
    (congrArg (Write.sharedKeysAll (S := stSig) (shared := [.real]))
      (step0_writes L n h τ u [groups] g sh lid.val pv[lid])).trans rfl

/-- The destinations of the stores of the work items of a group are the tile keys of three scalars per cell. -/
theorem tileKeys_itemOuts (L : Nat) (n : Int) (h τ : R) (u : BufView R .real) (g : Nat) :
    (((List.finRange L).flatMap (itemOuts L n h τ u g)).flatMap (Write.scalarsAt 0)).map Prod.fst
      = (List.finRange L).flatMap (Kernel.tileKeys L 3 n g) := by
  rw [List.flatMap_assoc, List.map_flatMap]
  refine List.flatMap_congr fun lid _ => ?_
  unfold itemOuts Kernel.tileKeys
  split_ifs <;> simp [oW, Write.scalarsAt, Var.idx, List.range_succ]

/-- **The launch of `stageG L` is independent**, for every input, number of groups and size of the output: the
tile keys of the group equation (`Kernel.Lemmas.independent_of_tileKeys`). -/
theorem stageG_independent (L : Nat) (n : Int) (h τ : R) (u : BufView R .real) (groups m : Nat) :
    (stageG L).Independent (R := R) (n, (h, (τ, ()))) (u, ()) [groups] m := by
  refine Kernel.Lemmas.independent_of_tileKeys _ _ _ L 3 n groups m
    (fun g _ => raceFree_of_allSteps _ _ _ _ g _ (stageG_stepsSafe L _ u groups g) () _) (fun g => ?_)
  rw [stageG_group]
  exact tileKeys_itemOuts L n h τ u g

section Launch
variable {Rs : Type} [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R]

/-- **The value of the work-group stage**: the scalar `d` of the launch is the component `d % 3` of the new cell
`d / 3` of the stage. -/
theorem stageG_value (L : Nat) (hL : 2 ≤ L) (n : Nat) (h τ : R) (ins : Ins R [Ty.real])
    (hind : (stageG L).Independent (R := R) ((n : Int), (h, (τ, ()))) (Ins.views [Ty.real] ins) [groupCount L n] (n * 3))
    (d : Nat) (hd : d < n * 3) :
    ((stageG L).runNew ((n : Int), (h, (τ, ()))) ins [groupCount L n] (n * 3) hind)[(⟨d, hd⟩ : Fin (n * 3))]
      = (stageCell (n : Int) h τ (Ins.views [Ty.real] ins).1 ((d / 3 : Nat) : Int))[d % 3]'(Nat.mod_lt _ (by decide)) := by
  refine Kernel.Lemmas.getElem_runNew_of_store _ _ _ _ _ hind d _ hd ?_
  obtain ⟨hg, hl, hi⟩ := mem_group_of_cell L n hL (d / 3) (by omega)
  have hJ : (((d / 3 / (L - 1) : Nat) : Int) * ((L : Int) - 1) + ((d / 3 % (L - 1) : Nat) : Int)) = ((d / 3 : Nat) : Int) := by
    have e : ((L - 1 : Nat) : Int) = (L : Int) - 1 := by omega
    rw [← e]; exact_mod_cast hi.symm
  refine Kernel.Lemmas.mem_outStores_of_group (stageG L) _ _ [groupCount L n] 0 (d / 3 / (L - 1))
    (by simpa [axesSize] using hg)
    (oW (3 * ((d / 3 : Nat) : Int) + ((d % 3 : Nat) : Int))
      ((stageCell (n : Int) h τ (Ins.views [Ty.real] ins).1 ((d / 3 : Nat) : Int))[d % 3]'(Nat.mod_lt _ (by decide))))
    ?_ _ ?_
  · show _ ∈ (stageG L).evalGroup (R := R) ((n : Int), (h, (τ, ()))) (Ins.views [Ty.real] ins) [groupCount L n] _
    rw [stageG_group]
    refine List.mem_flatMap.mpr ⟨⟨d / 3 % (L - 1), by omega⟩, List.mem_finRange _, ?_⟩
    have c1 : (((d / 3 % (L - 1) : Nat) : Int)) < (L : Int) - 1 := by omega
    have c2 : (((d / 3 / (L - 1) : Nat) : Int) * ((L : Int) - 1) + ((d / 3 % (L - 1) : Nat) : Int)) < (n : Int) := by
      rw [hJ]; omega
    have c2' : ((d / 3 : Nat) : Int) < (n : Int) := by omega
    simp only [itemOuts, c1, and_self, ite_true, hJ, c2']
    obtain hK | hK | hK : d % 3 = 0 ∨ d % 3 = 1 ∨ d % 3 = 2 := by omega
    · simp only [hK, Nat.cast_zero, Int.add_zero]; exact List.mem_cons_self ..
    · simp only [hK, Nat.cast_one]; exact List.mem_cons_of_mem _ (List.mem_cons_self ..)
    · simp only [hK, Nat.cast_ofNat]; exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
  · simp only [oW, Write.scalarsAt, Var.idx, ite_true, List.mem_singleton, Prod.mk.injEq, and_true]
    omega

/-- The stage by the work-group program: `n` cells of three scalars, groups of `L` work items. The independence is
`stageG_independent`, so no hypothesis is left to the caller. -/
def stageRun (L n : Nat) (h τ : R) (ins : Ins R [Ty.real]) : Tensor R (Fin (n * 3)) :=
  (stageG L).runNew ((n : Int), (h, (τ, ()))) ins [groupCount L n] (n * 3)
    (stageG_independent L (n : Int) h τ _ _ _)

/-- `stageRun` through `Kernel.memo`: the kernel `stageG L` is made once per process and per `L`, so a launch with
a run-time `L` hands the backend the same object every time and does not walk a new kernel. Logically it is
`stageRun` (`stageRunMemo_eq`, by `rfl`). -/
def stageRunMemo (L n : Nat) (h τ : R) (ins : Ins R [Ty.real]) : Tensor R (Fin (n * 3)) :=
  (Kernel.memo stageG L).runNew ((n : Int), (h, (τ, ()))) ins [groupCount L n] (n * 3)
    (stageG_independent L (n : Int) h τ _ _ _)

theorem stageRunMemo_eq (L n : Nat) (h τ : R) (ins : Ins R [Ty.real]) :
    stageRunMemo L n h τ ins = stageRun L n h τ ins := rfl

/-- **The stage by the work-group program is the stage**: its entry `d` is the scalar `d % 3` of the new cell
`d / 3`. -/
theorem getElem_stageRun (L : Nat) (hL : 2 ≤ L) (n : Nat) (h τ : R) (ins : Ins R [Ty.real]) (d : Nat)
    (hd : d < n * 3) :
    (stageRun L n h τ ins)[(⟨d, hd⟩ : Fin (n * 3))]
      = (stageCell (n : Int) h τ (Ins.views [Ty.real] ins).1 ((d / 3 : Nat) : Int))[d % 3]'(Nat.mod_lt _ (by decide)) :=
  stageG_value L hL n h τ ins _ d hd

/-- **The work-group stage is the per-element stage**: its entry `d` is the scalar `d % 3` of the element of
`stageK` at the cell `d / 3` (`getElem_stageRun`, `stageK_evalAt`). -/
theorem getElem_stageRun_stageK (L : Nat) (hL : 2 ≤ L) (n : Nat) (h τ : R) (ins : Ins R [Ty.real]) (d : Nat)
    (hd : d < n * 3) :
    (stageRun L n h τ ins)[(⟨d, hd⟩ : Fin (n * 3))]
      = (stageK.evalAt ((n : Int), (h, (τ, ()))) (Ins.views [Ty.real] ins) (d / 3) [n])[d % 3]'(Nat.mod_lt _ (by decide)) := by
  rw [getElem_stageRun L hL n h τ ins d hd, stageK_evalAt]

end Launch

end

/--
info: 'NumLean.Tests.KernelLang.GroupStage.getElem_stageRun' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms getElem_stageRun

/--
info: 'NumLean.Tests.KernelLang.GroupStage.getElem_stageRun_stageK' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms getElem_stageRun_stageK

/--
info: 'NumLean.Tests.KernelLang.GroupStage.stageG_independent' depends on axioms: [propext, Classical.choice, Quot.sound]
-/
#guard_msgs in #print axioms stageG_independent

/-- The stores of the reference semantics of `stageG L` against the elements of `stageK`, at `Float64`. -/
def mismatches (L n : Nat) : Nat := Id.run do
  let xs : Array Float64 := Array.ofFn fun i : Fin (3 * n) => Util.g64 5 i.val
  let u : BufView Float64 .real := { size := xs.size, get := fun j => xs.getD j 0 }
  let h : Float64 := 0.125
  let τ : Float64 := 0.01
  let ws := (stageG L).outStores (R := Float64) ((n : Int), (h, (τ, ()))) (u, ()) [groupCount L n] 0
  let want : List (Int × Float64) := (List.range (3 * n)).map fun d : Nat =>
    ((d : Int), Ty.scalar (.vec 3) (stageK.evalAt (R := Float64) ((n : Int), (h, (τ, ()))) (u, ()) (d / 3) [n]) (d % 3))
  if ws.length != want.length then return ws.length + want.length + 1
  return (ws.zip want).foldl (fun acc (w, r) => if w.1 == r.1 && w.2.toBits == r.2.toBits then acc else acc + 1) 0

/-- The launches of `stageG L` (`stageRun`) and of `stageK`, at `Float64` on the host. -/
def launchMismatches (L n : Nat) : Nat :=
  let xs : Array Float64 := Array.ofFn fun i : Fin (3 * n) => Util.g64 5 i.val
  let ins : Ins Float64 [Ty.real] := (v64 xs, ())
  let viaGroup := (stageRun L n (0.125 : Float64) 0.01 ins).data.toArray
  let viaMemo := (stageRunMemo L n (0.125 : Float64) 0.01 ins).data.toArray
  let viaElem := (stageK.runFlat ((n : Int), ((0.125 : Float64), ((0.01 : Float64), ()))) ins [n]).data.toArray
  mism64 viaGroup viaElem + mism64 viaMemo viaElem

def run : IO Unit := do
  for L in [2, 3, 8] do
    for n in [1, 2, 5, 17] do
      let m := mismatches L n
      check (m == 0) s!"GroupStage: L = {L}, n = {n}: {m} stores differ from the per-element stage"
  for (L, n) in [(2, 5), (8, 17), (64, 1000)] do
    let m := launchMismatches L n
    check (m == 0) s!"GroupStage: launch L = {L}, n = {n}: {m} entries differ from the per-element stage"

#eval run

end NumLean.Tests.KernelLang.GroupStage
