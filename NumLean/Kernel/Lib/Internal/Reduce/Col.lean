/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Lib.Reduce.Col
public import NumLean.Kernel.Lib.Internal.Gemm.TileC
public import NumLean.Kernel.Lib.Internal.Gemm.TileCP
public import NumLean.Kernel.Lib.Reduce.ChunkLemmas
public import NumLean.Kernel.IR.MatrixLemmas
public import NumLean.Kernel.Lib.UpdateLemmas
public import NumLean.Kernel.Run.InPlaceLemmas
public import NumLean.Kernel.Run.Internal.ElemSplit

/-!
# The rows of a matrix stored by columns: the proofs

The proofs about `gemvCol` and `gemvColAdd` (`Lib/Reduce/Col.lean`), in the namespace `Gemv.Internal`; `Lib/Reduce/ColLemmas.lean` states
the ones to use. The step of a kernel is the start of the block (`Gemv.colStart`), the sums from zero (`Gemv.colZero`), the loop over the
columns (`Gemv.colSum`), all three statements of both kernels, and the stores (`Gemv.colPut`, `Gemv.colAddPut`); `Internal.col_step0_eq` and
`Internal.colAdd_step0_eq` are `rfl`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor
open NumLean.KernelLang.Prog.Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

namespace Gemv

/-! ### The statements of the steps, by name -/

/-- The private variables of the work item of `gemvCol` and `gemvColAdd`: `(acc, row0, t)`. -/
abbrev ColPriv (tr : Nat) : List Ty := Ty.vec tr :: Ty.int :: counters 1

/-- The sums start from zero. -/
def colZero {S : Sig} (tr : Nat) : Stmt S (ColPriv tr) := Stmt.assign Var.here (Expr.ofFn1 fun _r => Expr.litNat 0)

/-- The loop over the columns: one fused term to the sum of every row of the block. The parameters and the buffers are arguments: it is a
statement of both kernels. -/
def colSum {S : Sig} (tr : Nat) (K ao ac xo xs : Var S.params .int) (A x : Var S.bufs .real) : Stmt S (ColPriv tr) :=
  Stmt.forRange (Expr.litInt 0) (Expr.param K) (Stmt.assign Var.here.there (Expr.ofFn1 fun r => Lib.fma.call
    (Expr.loadN A [Expr.ibin IBin.add (Expr.ibin IBin.add (Expr.param ao) (Expr.ibin IBin.add (Expr.var Var.here.there.there) (Expr.litInt ((r.val : Nat) : Int)))) (Expr.ibin IBin.mul (Expr.var Var.here) (Expr.param ac))],
     Expr.loadN x [Expr.ibin IBin.add (Expr.param xo) (Expr.ibin IBin.mul (Expr.var Var.here) (Expr.param xs))],
     (Expr.var Var.here.there).vecGet r.val, PUnit.unit)))

/-- The start of the block, moved inward at the end of the rows. -/
def colStart {S : Sig} (tr : Nat) (I : Var S.params .int) : Stmt S (ColPriv tr) :=
  Stmt.assign Var.here.there (Expr.ibin IBin.min (Expr.ibin IBin.sub (Expr.param I) (Expr.litInt (tr : Int)))
    (Expr.ibin IBin.mul (Expr.gaxis 1 0) (Expr.litInt (tr : Int))))

/-- The block is not moved inward. -/
def colFull {S : Sig} (tr : Nat) (I : Var S.params .int) : Expr S (ColPriv tr) .bool :=
  Expr.icmp Cmp.le (Expr.ibin IBin.mul (Expr.gaxis 1 0) (Expr.litInt (tr : Int))) (Expr.ibin IBin.sub (Expr.param I) (Expr.litInt (tr : Int)))

/-- No block before this one has the row `r`. -/
def colOwn {S : Sig} (tr : Nat) (r : Fin tr) : Expr S (ColPriv tr) .bool :=
  Expr.icmp Cmp.le (Expr.ibin IBin.mul (Expr.gaxis 1 0) (Expr.litInt (tr : Int))) (Expr.ibin IBin.add (Expr.var Var.here.there) (Expr.litInt ((r.val : Nat) : Int)))

/-- The stores of `gemvCol`. -/
def colPut (tr : Nat) : Stmt (stepSig colSig [] 0) (ColPriv tr) :=
  Stmt.ite (colFull tr Var.here.there)
    (Stmt.seqOf (List.ofFn fun r : Fin tr => Stmt.store Var.here (Expr.ibin IBin.add (Expr.var Var.here.there) (Expr.litInt ((r.val : Nat) : Int)))
      (Expr.rbin RBin.mul (Expr.param Var.here.there.there.there.there.there.there.there) ((Expr.var Var.here).vecGet r.val))))
    (Stmt.seqOf (List.ofFn fun r : Fin tr => Stmt.ite (colOwn tr r) (Stmt.store Var.here (Expr.ibin IBin.add (Expr.var Var.here.there) (Expr.litInt ((r.val : Nat) : Int)))
      (Expr.rbin RBin.mul (Expr.param Var.here.there.there.there.there.there.there.there) ((Expr.var Var.here).vecGet r.val))) Stmt.skip))

/-- The position of the row `r` of the block in `y`. -/
def colAddDest (tr : Nat) (r : Fin tr) : Expr (stepSig colAddSig [] 0) (ColPriv tr) .int :=
  Expr.ibin IBin.add (Expr.param Var.here.there.there.there.there.there.there.there) (Expr.ibin IBin.add (Expr.var Var.here.there) (Expr.litInt ((r.val : Nat) : Int)))

/-- What `gemvColAdd` stores for the row `r` of the block: `beta` times the entry of `y` plus `alpha` times the sum, fused. -/
def colAddVal (tr : Nat) (r : Fin tr) : Expr (stepSig colAddSig [] 0) (ColPriv tr) .real :=
  Lib.fma.call (Expr.param Var.here.there.there.there.there.there.there.there.there.there, Expr.loadN Var.here [colAddDest tr r],
    Expr.rbin RBin.mul (Expr.param Var.here.there.there.there.there.there.there.there.there) ((Expr.var Var.here).vecGet r.val), PUnit.unit)

/-- The stores of `gemvColAdd`; a block that is not moved inward reads its entries of `y` before the first store. -/
def colAddPut (tr : Nat) : Stmt (stepSig colAddSig [] 0) (ColPriv tr) :=
  Stmt.ite (colFull tr Var.here.there)
    ((Stmt.assign Var.here (Expr.ofFn1 fun r => colAddVal tr r)).seq
      (Stmt.seqOf (List.ofFn fun r : Fin tr => Stmt.store Var.here (colAddDest tr r) ((Expr.var Var.here).vecGet r.val))))
    (Stmt.seqOf (List.ofFn fun r : Fin tr => Stmt.ite (colOwn tr r) (Stmt.store Var.here (colAddDest tr r) (colAddVal tr r)) Stmt.skip))

/-- The step of `gemvCol`: the start of the block, the sums from zero, the loop over the columns, the stores. -/
theorem Internal.col_step0_eq (tr : Nat) : gemvCol.step0 tr
    = (colStart tr Var.here.there).seq ((colZero tr).seq ((colSum tr Var.here.there.there Var.here.there.there.there Var.here.there.there.there.there Var.here.there.there.there.there.there Var.here.there.there.there.there.there.there Var.here Var.here.there).seq (colPut tr))) := rfl

/-- The step of `gemvColAdd`: as that of `gemvCol`, with its own stores. -/
theorem Internal.colAdd_step0_eq (tr : Nat) : gemvColAdd.step0 tr
    = (colStart tr Var.here.there).seq ((colZero tr).seq ((colSum tr Var.here.there.there Var.here.there.there.there Var.here.there.there.there.there Var.here.there.there.there.there.there Var.here.there.there.there.there.there.there Var.here.there Var.here.there.there).seq (colAddPut tr))) := rfl

/-! ### What the statements compute -/

/-- A loop that adds one fused term to every component of a vector of sums: every component is its fused fold. -/
theorem Internal.forLoop_vec {tm : Nat} (f h : Fin tm → Int → R) (N : Nat) (m : Fin tm) :
    (forLoop 0 N (fun i (acc : SmallTensor R h(tm)) => SmallTensor.ofFn1 fun a => ROps.fma (f a i) (h a i) acc[a])
      (SmallTensor.ofFn1 fun _ => (0 : R)))[m]
      = Update.fmaSum (fun k => f m (k : Int)) (fun k => h m (k : Int)) N := by
  induction N with
  | zero =>
    show (SmallTensor.ofFn1 fun _ => (0 : R))[m] = 0
    exact SmallTensor.Lemmas.getElem_ofFn1 _ m.val m.isLt
  | succ N ih =>
    rw [NumLean.KernelLang.Lemmas.forLoop_succ, Int.zero_add]
    refine (SmallTensor.Lemmas.getElem_ofFn1 _ m.val m.isLt).trans ?_
    show ROps.fma _ _ _ = ROps.fma _ _ _
    rw [← ih]

/-- **What the loop over the columns computes**, in any kernel; the start of the block is not changed. -/
theorem Internal.colSum_eval {S : Sig} (tr : Nat) (K ao ac xo xs : Var S.params .int) (A x : Var S.bufs .real) (c : Ctx R S)
    (acc0 : SmallTensor R h(tr)) (r0 : Int) (tl : Env R (counters 1)) :
    (colSum tr K ao ac xo xs A x).eval c (acc0, (r0, tl))
      = (forLoop 0 (Env.get K c.params).toNat (fun k (acc : SmallTensor R h(tr)) => SmallTensor.ofFn1 fun (r : Fin tr) =>
          ROps.fma ((Bufs.get A c.bufs).read (Env.get ao c.params + (r0 + (r.val : Int)) + k * Env.get ac c.params))
            ((Bufs.get x c.bufs).read (Env.get xo c.params + k * Env.get xs c.params)) acc[r]) acc0, (r0, tl)) := by
  simp only [colSum, Stmt.eval, Expr.eval, Env.get, Env.set, IBin.eval, Expr.loadN,
    Prim.Lemmas.eval_call, EArgs.eval, Lib.fma, NumLean.KernelLang.Expr.Lemmas.eval_ofFn1,
    NumLean.KernelLang.Expr.Lemmas.eval_vecGet]
  have key := NumLean.KernelLang.Lemmas.forLoop_fold_fst_dep 0 (Env.get K c.params - 0).toNat
    (fun (ρ : Int × Env R (counters 1)) k (acc : SmallTensor R h(tr)) => SmallTensor.ofFn1 fun (r : Fin tr) =>
      ROps.fma ((Bufs.get A c.bufs).read (Env.get ao c.params + (ρ.1 + (r.val : Int)) + k * Env.get ac c.params))
        ((Bufs.get x c.bufs).read (Env.get xo c.params + k * Env.get xs c.params)) acc[r])
    (acc0, (r0, tl))
  refine key.trans ?_
  rw [Int.sub_zero]

/-- **The sums after the loop** are the rows `Gemv.colRow` of the block that starts at `r0`. -/
theorem Internal.colSum_row (tr K : Nat) (ao ac xo xs : Int) (A x : BufView R .real) (r0 : Int) (r : Fin tr) :
    (forLoop 0 ((K : Int)).toNat (fun k (acc : SmallTensor R h(tr)) => SmallTensor.ofFn1 fun (r : Fin tr) =>
        ROps.fma (A.read (ao + (r0 + (r.val : Int)) + k * ac)) (x.read (xo + k * xs)) acc[r])
      (SmallTensor.ofFn1 fun _ => (0 : R)))[r]
      = colRow A x (K : Int) ao ac xo xs (r0 + (r.val : Int)) := by
  rw [Internal.forLoop_vec (fun (a : Fin tr) k => A.read (ao + (r0 + (a.val : Int)) + k * ac)) (fun _ k => x.read (xo + k * xs)) _ r]
  unfold colRow Reduce.matLane
  have hc : Reduce.laneCount (K : Int) 1 0 = ((K : Int)).toNat := by
    unfold Reduce.laneCount; simp
  rw [hc]
  have key := Update.Lemmas.forLoop_fmaSum
    (fun i => A.read (ao + (r0 + (r.val : Int)) * 1 + (0 + i * 1) * ac)) (fun i => x.read (xo + (0 + i * 1) * xs)) ((K : Int)).toNat
  refine Eq.trans ?_ key.symm
  exact Gemm.Internal.fmaSum_congr _ fun k _ => ⟨by simp, by simp⟩

/-- **The private variables after the sums**, in any kernel: the rows `Gemv.colRow` of the block of the group and its start. -/
theorem Internal.colState_eval {S : Sig} (tr K : Nat) (I' K' ao ac xo xs : Var S.params .int) (A x : Var S.bufs .real) (c : Ctx R S)
    (hK : Env.get K' c.params = (K : Int)) (I GY g : Nat) (hI : Env.get I' c.params = (I : Int)) (hg : c.gid = g) (hd : c.odims = [GY])
    (ρ : Env R (ColPriv tr)) : ∃ acc : SmallTensor R h(tr), ∃ tl,
      (colSum tr K' ao ac xo xs A x).eval c ((colZero tr).eval c ((colStart tr I').eval c ρ))
        = (acc, (Gemm.tileStart I tr g, tl)) ∧
      ∀ r : Fin tr, acc[r] = colRow (Bufs.get A c.bufs) (Bufs.get x c.bufs) (K : Int) (Env.get ao c.params) (Env.get ac c.params)
        (Env.get xo c.params) (Env.get xs c.params) (Gemm.tileStart I tr g + (r.val : Int)) := by
  obtain ⟨a0, r0, tl⟩ := ρ
  refine ⟨_, tl, ?_, fun r => Internal.colSum_row tr K _ _ _ _ _ _ (Gemm.tileStart I tr g) r⟩
  have h1 : (colStart tr I').eval c (a0, (r0, tl)) = (a0, (Gemm.tileStart I tr g, tl)) := by
    simp only [colStart, Stmt.eval, Expr.eval, Env.set, IBin.eval, hI, hd, hg]
    rw [show axisIndex [GY] g 1 0 = g by simp [axisIndex, axisStride], Gemm.Internal.start_swap]
  have h2 : (colZero tr).eval c (a0, (Gemm.tileStart I tr g, tl)) = (SmallTensor.ofFn1 fun _ => (0 : R), (Gemm.tileStart I tr g, tl)) := by
    simp only [colZero, Stmt.eval, Env.set, NumLean.KernelLang.Expr.Lemmas.eval_ofFn1]
    rfl
  rw [h1, h2, Internal.colSum_eval, hK]

/-- The loop over the columns stores nothing. -/
theorem Internal.colSum_writes {S : Sig} (tr : Nat) (K ao ac xo xs : Var S.params .int) (A x : Var S.bufs .real) (c : Ctx R S)
    (ρ : Env R (ColPriv tr)) : (colSum tr K ao ac xo xs A x).writes c ρ = [] :=
  Gemm.Internal.writes_forRange_assign _ _ _ _ _ ρ

/-- The test of a block that is not moved inward. -/
theorem Internal.colFull_eval {S : Sig} (tr I GY g : Nat) (I' : Var S.params .int) (c : Ctx R S) (hI : Env.get I' c.params = (I : Int))
    (hg : c.gid = g) (hd : c.odims = [GY]) (ρ : Env R (ColPriv tr)) :
    (colFull tr I').eval c ρ = decide ((g : Int) * (tr : Int) ≤ (I : Int) - (tr : Int)) := by
  simp only [colFull, Expr.eval, IBin.eval, Cmp.evalInt, hI, hd, hg]
  rw [show axisIndex [GY] g 1 0 = g by simp [axisIndex, axisStride]]

/-- The test of a row that no block before has. -/
theorem Internal.colOwn_eval {S : Sig} (tr GY g : Nat) (r : Fin tr) (c : Ctx R S) (hg : c.gid = g) (hd : c.odims = [GY])
    (acc : SmallTensor R h(tr)) (r0 : Int) (tl : Env R (counters 1)) :
    (colOwn tr r).eval c (acc, (r0, tl)) = decide ((g : Int) * (tr : Int) ≤ r0 + (r.val : Int)) := by
  simp only [colOwn, Expr.eval, IBin.eval, Cmp.evalInt, Env.get, hd, hg]
  rw [show axisIndex [GY] g 1 0 = g by simp [axisIndex, axisStride]]

/-- The start of a block that is not moved inward. -/
theorem Internal.tileStart_full {I tr g : Nat} (h : (g : Int) * (tr : Int) ≤ (I : Int) - (tr : Int)) : Gemm.tileStart I tr g = (g : Int) * (tr : Int) := by
  unfold Gemm.tileStart; split <;> omega

/-! ### The stores of a step -/

/-- The context of the work item of the group `g` of a launch of `gemvCol` over `GY` groups. -/
abbrev colCtx (I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat) (sh : Bufs R []) (lid : Nat) :
    Ctx R (stepSig colSig [] 0) :=
  stepCtx [GY] ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ())) g () sh lid

/-- The context of the work item of the group `g` of a launch of `gemvColAdd` over `GY` groups. -/
abbrev colAddCtx (I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY g : Nat) (sh : Bufs R []) (lid : Nat) :
    Ctx R (stepSig colAddSig [] 0) :=
  stepCtx [GY] ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ()))))))))) (y, (A, (x, ()))) g () sh lid

/-- **The stores of the step of `gemvCol`** are those of its block of rows, whatever its private variables hold before. -/
theorem Internal.col_step_writes (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat)
    (sh : Bufs R []) (lid : Nat) (ρ : Env R (ColPriv tr)) :
    Write.toOuts (S := colSig) ((gemvCol.step0 tr).writes (colCtx I K ao ac xo xs alpha A x GY g sh lid) ρ)
      = (colStores tr I 0 (fun i => alpha * colRow A x (K : Int) ao ac xo xs i) g).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  rw [Internal.col_step0_eq]
  simp only [Stmt.writes, colStart, colZero, List.nil_append]
  rw [Internal.colSum_writes, List.nil_append]
  obtain ⟨acc, tl, he, hacc⟩ := Internal.colState_eval tr K Var.here.there Var.here.there.there Var.here.there.there.there Var.here.there.there.there.there Var.here.there.there.there.there.there Var.here.there.there.there.there.there.there (S := stepSig colSig [] 0) Var.here Var.here.there
    (colCtx I K ao ac xo xs alpha A x GY g sh lid) rfl I GY g rfl rfl rfl ρ
  have he' := he
  simp only [colStart, colZero] at he'
  rw [he']
  unfold colPut
  simp only [Stmt.writes]
  rw [Internal.colFull_eval tr I GY g _ _ rfl rfl rfl]
  unfold colStores
  rw [List.map_flatMap]
  by_cases hfull : (g : Int) * (tr : Int) ≤ (I : Int) - (tr : Int)
  · rw [decide_eq_true hfull, Bool.cond_true, Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [Write.toOuts, List.filterMap_flatMap]
    refine List.flatMap_congr fun r _ => ?_
    have hs := Internal.tileStart_full hfull
    rw [ite_eq_left (by omega)]
    simp only [Stmt.writes]
    simp only [Expr.eval, Env.get, IBin.eval, RBin.eval, NumLean.KernelLang.Expr.Lemmas.eval_vecGet, hacc r]
    simp [stepCtx, Env.append, Bufs.append, Var.split, Bufs.get]
  · rw [decide_eq_false hfull, Bool.cond_false, Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [Write.toOuts, List.filterMap_flatMap]
    refine List.flatMap_congr fun r _ => ?_
    simp only [Stmt.writes]
    rw [Internal.colOwn_eval tr GY g r _ rfl rfl]
    by_cases hc : (g : Int) * (tr : Int) ≤ Gemm.tileStart I tr g + (r.val : Int)
    · rw [ite_eq_left hc, decide_eq_true hc, Bool.cond_true]
      simp only [Expr.eval, Env.get, IBin.eval, RBin.eval, NumLean.KernelLang.Expr.Lemmas.eval_vecGet, hacc r]
      simp [stepCtx, Env.append, Bufs.append, Var.split, Bufs.get]
    · rw [ite_eq_right hc, decide_eq_false hc]
      rfl

/-- The value of `colAddVal`. -/
theorem Internal.colAddVal_eval (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY g : Nat)
    (sh : Bufs R []) (lid : Nat) (acc : SmallTensor R h(tr)) (r0 : Int) (tl : Env R (counters 1)) (r : Fin tr) :
    (colAddVal tr r).eval (colAddCtx I K ao ac xo xs yo alpha beta y A x GY g sh lid) (acc, (r0, tl))
      = ROps.fma beta (y.read (yo + (r0 + (r.val : Int)))) (alpha * acc[r]) := by
  simp only [colAddVal, colAddDest, Expr.eval, Env.get, IBin.eval, RBin.eval, Expr.loadN, Prim.Lemmas.eval_call, EArgs.eval, Lib.fma,
    NumLean.KernelLang.Expr.Lemmas.eval_vecGet]
  rfl

/-- **The stores of the step of `gemvColAdd`** are those of its block of rows, whatever its private variables hold before. -/
theorem Internal.colAdd_step_writes (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY g : Nat)
    (sh : Bufs R []) (lid : Nat) (ρ : Env R (ColPriv tr)) :
    Write.toOuts (S := colAddSig) ((gemvColAdd.step0 tr).writes (colAddCtx I K ao ac xo xs yo alpha beta y A x GY g sh lid) ρ)
      = (colStores tr I yo (fun i => ROps.fma beta (y.read (yo + i)) (alpha * colRow A x (K : Int) ao ac xo xs i)) g).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  rw [Internal.colAdd_step0_eq]
  simp only [Stmt.writes, colStart, colZero, List.nil_append]
  rw [Internal.colSum_writes, List.nil_append]
  obtain ⟨acc, tl, he, hacc⟩ := Internal.colState_eval tr K Var.here.there Var.here.there.there Var.here.there.there.there Var.here.there.there.there.there Var.here.there.there.there.there.there Var.here.there.there.there.there.there.there (S := stepSig colAddSig [] 0) Var.here.there Var.here.there.there
    (colAddCtx I K ao ac xo xs yo alpha beta y A x GY g sh lid) rfl I GY g rfl rfl rfl ρ
  have he' := he
  simp only [colStart, colZero] at he'
  rw [he']
  unfold colAddPut
  simp only [Stmt.writes]
  rw [Internal.colFull_eval tr I GY g _ _ rfl rfl rfl]
  unfold colStores
  rw [List.map_flatMap]
  by_cases hfull : (g : Int) * (tr : Int) ≤ (I : Int) - (tr : Int)
  · rw [decide_eq_true hfull, Bool.cond_true, List.nil_append, Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [Write.toOuts, List.filterMap_flatMap]
    refine List.flatMap_congr fun r _ => ?_
    have hs := Internal.tileStart_full hfull
    rw [ite_eq_left (by omega)]
    simp only [Stmt.writes, Stmt.eval, Env.set, NumLean.KernelLang.Expr.Lemmas.eval_ofFn1, Expr.eval,
      NumLean.KernelLang.Expr.Lemmas.eval_vecGet, Env.get]
    have hv : (SmallTensor.ofFn1 fun i : Fin tr => (colAddVal tr i).eval (colAddCtx I K ao ac xo xs yo alpha beta y A x GY g sh lid)
          (acc, (Gemm.tileStart I tr g, tl)))[r]
        = ROps.fma beta (y.read (yo + (Gemm.tileStart I tr g + (r.val : Int))))
            (alpha * colRow A x (K : Int) ao ac xo xs (Gemm.tileStart I tr g + (r.val : Int))) :=
      (SmallTensor.Lemmas.getElem_ofFn1 _ r.val r.isLt).trans
        ((Internal.colAddVal_eval tr I K ao ac xo xs yo alpha beta y A x GY g sh lid acc _ tl r).trans (by rw [hacc r]; rfl))
    exact congrArg (fun v : R => [({ τ := .real, target := .here, idx := yo + (Gemm.tileStart I tr g + (r.val : Int)), val := v } :
      Write R [.real])]) hv
  · rw [decide_eq_false hfull, Bool.cond_false, Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [Write.toOuts, List.filterMap_flatMap]
    refine List.flatMap_congr fun r _ => ?_
    simp only [Stmt.writes]
    rw [Internal.colOwn_eval tr GY g r _ rfl rfl]
    by_cases hc : (g : Int) * (tr : Int) ≤ Gemm.tileStart I tr g + (r.val : Int)
    · rw [ite_eq_left hc, decide_eq_true hc, Bool.cond_true]
      rw [Internal.colAddVal_eval, hacc r]
      simp [colAddDest, Expr.eval, IBin.eval, stepCtx, Env.append, Bufs.append, Var.split, Env.get, Bufs.get]
    · rw [ite_eq_right hc, decide_eq_false hc]
      rfl

/-! ### The blocks of rows -/

omit [ROps R] in
/-- **Every row is stored** by a launch over `⌈I / tr⌉` blocks, for `0 < tr ≤ I`. -/
theorem Internal.mem_colStores {tr I : Nat} (htr : 0 < tr) (hI : tr ≤ I) (yo : Int) (val : Int → R) (i : Nat) (hi : i < I) :
    (yo + (i : Int), val (i : Int)) ∈ (List.range ((I + tr - 1) / tr)).flatMap fun g => colStores tr I yo val g := by
  obtain ⟨hr1, hr2, hr3⟩ := Gemm.Internal.tile_of I tr i htr hI hi
  refine List.mem_flatMap.mpr ⟨i / tr, List.mem_range.mpr hr3, ?_⟩
  unfold colStores
  refine List.mem_flatMap.mpr ⟨⟨i - min (i / tr * tr) (I - tr), hr2⟩, List.mem_finRange _, ?_⟩
  rw [Gemm.Internal.tileStart_eq I tr _ hI]
  have ei : ((min (i / tr * tr) (I - tr) : Nat) : Int) + ((i - min (i / tr * tr) (I - tr) : Nat) : Int) = (i : Int) := by omega
  have hgi : ((i / tr : Nat) : Int) * (tr : Int) ≤ (i : Int) := by exact_mod_cast Nat.div_mul_le_self i tr
  dsimp only
  rw [ei]
  simp only [hgi, ↓reduceIte, List.mem_singleton]

omit [ROps R] in
/-- The stores of the blocks go to different positions: a row is stored by the one block that has it and no block before it. -/
theorem Internal.colStores_independent (tr I : Nat) (yo : Int) (val : Int → R) (GY m : Nat) :
    Stores.Independent m ((List.range GY).flatMap fun g => colStores tr I yo val g) := by
  unfold colStores
  rw [NumLean.KernelLang.Lemmas.flatMap_flatMap_product]
  refine Stores.Lemmas.independent_flatMap_ite _ (List.nodup_range.product (List.nodup_finRange _)) _ _ _ ?_
  intro p _ q _ hcp hcq hd
  obtain ⟨g, a⟩ := p
  obtain ⟨g', a'⟩ := q
  simp only at hcp hcq hd
  obtain ⟨hr1, -⟩ := Gemm.Internal.start_le I tr g
  obtain ⟨hr1', -⟩ := Gemm.Internal.start_le I tr g'
  have ha := a.isLt
  have ha' := a'.isLt
  have hd' : Gemm.tileStart I tr g + (a.val : Int) = Gemm.tileStart I tr g' + (a'.val : Int) := by omega
  have hgg : g = g' := Gemm.Internal.tile_unique (t := tr) hcp (by omega) (hd' ▸ hcq) (by omega)
  subst hgg
  have haa : a = a' := Fin.ext (by omega)
  rw [haa]

omit [ROps R] in
/-- A row that no block before has is a destination of its block. -/
theorem Internal.mem_dests_colStores {tr I g : Nat} {yo : Int} {val : Int → R} (r : Fin tr)
    (h : (g : Int) * (tr : Int) ≤ Gemm.tileStart I tr g + (r.val : Int)) :
    yo + (Gemm.tileStart I tr g + (r.val : Int)) ∈ (colStores tr I yo val g).map Prod.fst := by
  unfold colStores
  refine List.mem_map.mpr ⟨(_, val (Gemm.tileStart I tr g + (r.val : Int))), List.mem_flatMap.mpr ⟨r, List.mem_finRange _, ?_⟩, rfl⟩
  rw [ite_eq_left h]
  exact List.mem_singleton_self _

/-! ### The launches -/

/-- **What a group of `gemvCol` stores**, in every model. -/
theorem Internal.evalGroup_col (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat) :
    (gemvCol tr).evalGroup (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ())) [GY] g
      = (colStores tr I 0 (fun i => alpha * colRow A x (K : Int) ao ac xo xs i) g).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
  simp only [gemvCol, out_eval_letMut, eval_seq, eval_skip]
  rw [out_eval_step]
  refine (List.nil_append _).trans ?_
  exact (Gemm.Internal.flatMap_finRange_one _).trans (Internal.col_step_writes tr I K ao ac xo xs alpha A x GY g _ 0 _)

/-- **What a group of `gemvColAdd` stores**, in every model. -/
theorem Internal.evalGroup_colAdd (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY g : Nat) :
    (gemvColAdd tr).evalGroup (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ()))))))))) (y, (A, (x, ()))) [GY] g
      = (colStores tr I yo (fun i => ROps.fma beta (y.read (yo + i)) (alpha * colRow A x (K : Int) ao ac xo xs i)) g).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
  simp only [gemvColAdd, out_eval_letMut, eval_seq, eval_skip]
  rw [out_eval_step]
  refine (List.nil_append _).trans ?_
  exact (Gemm.Internal.flatMap_finRange_one _).trans (Internal.colAdd_step_writes tr I K ao ac xo xs yo alpha beta y A x GY g _ 0 _)

/-- **The stores of a launch of `gemvCol`** over `GY` groups. -/
theorem Internal.outStores_col (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY : Nat) :
    (gemvCol tr).outStores (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ())) [GY] 0
      = (List.range GY).flatMap (colStores tr I 0 fun i => alpha * colRow A x (K : Int) ao ac xo xs i) := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  show List.flatMap _ (List.range GY) = _
  refine List.flatMap_congr fun g _ => ?_
  rw [Internal.evalGroup_col]
  show List.flatMap (Write.scalarsAt (R := R) (outs := [Ty.real]) 0) (List.map _ _) = _
  rw [List.flatMap_map]
  simp [Write.scalarsAt, Var.idx]

/-- **The stores of a launch of `gemvColAdd`** over `GY` groups. -/
theorem Internal.outStores_colAdd (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY : Nat) :
    (gemvColAdd tr).outStores (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ()))))))))) (y, (A, (x, ()))) [GY] 0
      = (List.range GY).flatMap (colStores tr I yo fun i => ROps.fma beta (y.read (yo + i)) (alpha * colRow A x (K : Int) ao ac xo xs i)) := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  show List.flatMap _ (List.range GY) = _
  refine List.flatMap_congr fun g _ => ?_
  rw [Internal.evalGroup_colAdd]
  show List.flatMap (Write.scalarsAt (R := R) (outs := [Ty.real]) 0) (List.map _ _) = _
  rw [List.flatMap_map]
  simp [Write.scalarsAt, Var.idx]

/-- The step of `gemvCol` stores to no shared array. -/
theorem Internal.col_stepsSafe (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat) :
    (gemvCol tr).body.AllSteps
      (fun s => Stmt.StepSafe (R := R) 1 [GY] ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ())) g s) := by
  rw [gemvCol.body_eq]
  simp only [Prog.AllSteps]
  exact ⟨stepSafe_of_noShared _ _ _ _ _ _
    (sharedStores_eq_nil _ (List.all_eq_true.mpr fun x _ => by show (!decide (x < 0)) = true; simp)), trivial⟩

/-- The step of `gemvColAdd` stores to no shared array. -/
theorem Internal.colAdd_stepsSafe (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY g : Nat) :
    (gemvColAdd tr).body.AllSteps
      (fun s => Stmt.StepSafe (R := R) 1 [GY] ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ()))))))))) (y, (A, (x, ()))) g s) := by
  rw [gemvColAdd.body_eq]
  simp only [Prog.AllSteps]
  exact ⟨stepSafe_of_noShared _ _ _ _ _ _
    (sharedStores_eq_nil _ (List.all_eq_true.mpr fun x _ => by show (!decide (x < 0)) = true; simp)), trivial⟩

/-- **The launch of `gemvCol` is independent.** -/
theorem Internal.col_independent (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY m : Nat) :
    (gemvCol tr).Independent (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ())) [GY] m := by
  refine Kernel.Lemmas.independent_of (fun g _ => raceFree_of_allSteps _ _ _ _ _ _
    (Internal.col_stepsSafe tr I K ao ac xo xs alpha A x GY g) () _) ?_
  rw [Internal.outStores_col]
  exact Internal.colStores_independent tr I 0 _ GY m

/-- **The launch of `gemvColAdd` is independent.** -/
theorem Internal.colAdd_independent (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY m : Nat) :
    (gemvColAdd tr).Independent (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ()))))))))) (y, (A, (x, ()))) [GY] m := by
  refine Kernel.Lemmas.independent_of (fun g _ => raceFree_of_allSteps _ _ _ _ _ _
    (Internal.colAdd_stepsSafe tr I K ao ac xo xs yo alpha beta y A x GY g) () _) ?_
  rw [Internal.outStores_colAdd]
  exact Internal.colStores_independent tr I yo _ GY m

/-! ### In place -/

/-- The loads of `for% i in [0:n] do f i` when no `f i` assigns: each may use that the stores before it are those before the loop and
those of the `f i'` with `i' < i`. -/
theorem Internal.loads_seqOf_ofFn {S : Sig} {Γ : List Ty} {P : List (Write R S.outs) → {σ : Ty} → Var S.bufs σ → Int → Prop} (c : Ctx R S)
    (ρ : Env R Γ) : ∀ {n : Nat} (f : Fin n → Stmt S Γ) (ws : List (Write R S.outs)), (∀ i, (f i).noAssign = true) →
      (∀ i ws', (∀ w ∈ ws', w ∈ ws ∨ ∃ i' < i, w ∈ (f i').writes c ρ) → (f i).Loads P c ρ ws') →
      (Stmt.seqOf (List.ofFn f)).Loads P c ρ ws
  | 0, _, _, _, _ => trivial
  | 1, _, ws, _, h => h 0 ws fun _ hw => .inl hw
  | n + 2, f, ws, hna, h => by
    rw [List.ofFn_succ, List.ofFn_succ]
    refine ⟨h 0 ws fun _ hw => .inl hw, ?_⟩
    rw [Stmt.Lemmas.eval_of_noAssign c _ (hna 0) ρ, ← List.ofFn_succ (f := fun i : Fin (n + 1) => f i.succ)]
    refine Internal.loads_seqOf_ofFn c ρ (fun i : Fin (n + 1) => f i.succ) _ (fun i => hna i.succ) fun i ws' hws => h i.succ ws' fun w hw => ?_
    rcases hws w hw with h1 | ⟨i', hi', h1⟩
    · rcases List.mem_append.mp h1 with h2 | h2
      · exact .inl h2
      · exact .inr ⟨0, Fin.succ_pos i, h2⟩
    · exact .inr ⟨i'.succ, Fin.succ_lt_succ_iff.mpr hi', h1⟩

omit [ROps R] in
/-- A position is no destination of stores that all go to other positions. -/
theorem Internal.not_mem_outDests {i : Int} {ws : List (Write R ([] ++ colAddSig.outs))}
    (h : ∀ w ∈ ws, ∃ (j : Int) (v : R), j ≠ i ∧ w = { τ := .real, target := .here, idx := j, val := v }) :
    i ∉ Write.outDestsAt 0 (Write.toOuts (S := colAddSig) (shared := []) ws) := by
  unfold Write.outDestsAt Write.toOuts
  intro hm
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hm
  obtain ⟨w', hw', hp⟩ := List.mem_flatMap.mp hp
  obtain ⟨w, hw, he⟩ := List.mem_filterMap.mp hw'
  obtain ⟨j, v, hj, rfl⟩ := h w hw
  simp only [Var.split, Option.some.injEq] at he
  subst he
  simp only [Write.scalarsAt, Var.idx, ↓reduceIte, List.mem_singleton] at hp
  exact hj (by rw [hp])

/-- **The step of `gemvColAdd` may run in place**: it reads the entry of `y` of a row that it stores, before that store; the stores before it
go to other rows. -/
theorem Internal.colAdd_stepInPlace (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY g m : Nat) (dests : List Int) :
    Stmt.StepInPlace (S := colAddSig) (shared := []) (d := 0) 1 [GY] ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ())))))))))
      (y, (A, (x, ()))) g 0 1 0 m dests (gemvColAdd.step0 tr) := by
  refine stepInPlace_of_loads _ _ _ _ _ _ _ _ _ _ fun δ sh ρ lid => ?_
  have hown := Internal.colAdd_step_writes tr I K ao ac xo xs yo alpha beta y A x GY g sh lid.val ρ
  have hdest : ∀ r : Fin tr, (g : Int) * (tr : Int) ≤ Gemm.tileStart I tr g + (r.val : Int) →
      yo + (Gemm.tileStart I tr g + (r.val : Int)) ∈ Write.outDestsAt 0 (Write.toOuts (S := colAddSig) (shared := [])
        ((gemvColAdd.step0 tr).writes (colAddCtx I K ao ac xo xs yo alpha beta y A x GY g sh lid.val) ρ)) := by
    intro r hr
    rw [hown]
    unfold Write.outDestsAt
    rw [List.flatMap_map]
    have := Internal.mem_dests_colStores (val := fun i => ROps.fma beta (y.read (yo + i)) (alpha * colRow A x (K : Int) ao ac xo xs i)) (yo := yo) r hr
    simpa [Write.scalarsAt, Var.idx] using this
  generalize hP : Write.outDestsAt 0 (Write.toOuts (S := colAddSig) (shared := [])
        ((gemvColAdd.step0 tr).writes (colAddCtx I K ao ac xo xs yo alpha beta y A x GY g sh lid.val) ρ)) = own at hdest
  show (gemvColAdd.step0 tr).Loads (fun ws {_} b i => b.idx = 0 → Stores.InB m i →
      (i ∈ Write.outDestsAt 0 (Write.toOuts (S := colAddSig) (shared := [])
        ((gemvColAdd.step0 tr).writes (colAddCtx I K ao ac xo xs yo alpha beta y A x GY g sh lid.val) ρ))
        ∧ i ∉ Write.outDestsAt 0 (Write.toOuts (S := colAddSig) (shared := []) ws)) ∨ i ∉ dests)
    (colAddCtx I K ao ac xo xs yo alpha beta y A x GY g sh lid.val) ρ []
  rw [hP, Internal.colAdd_step0_eq]
  obtain ⟨acc, tl, he, -⟩ := Internal.colState_eval tr K Var.here.there Var.here.there.there Var.here.there.there.there Var.here.there.there.there.there Var.here.there.there.there.there.there Var.here.there.there.there.there.there.there (S := stepSig colAddSig [] 0) Var.here.there Var.here.there.there
    (colAddCtx I K ao ac xo xs yo alpha beta y A x GY g sh lid.val) rfl I GY g rfl rfl rfl ρ
  refine ⟨⟨⟨trivial, trivial⟩, trivial, trivial⟩, fun _ => trivial, ?_, ?_⟩
  · -- the sums load `A` and `x`
    exact ⟨trivial, trivial, fun _ _ (r : Fin tr) => (Prim.Lemmas.loads_call _ _ _).mpr
      ⟨⟨⟨⟨trivial, trivial, trivial⟩, trivial, trivial⟩, fun hb => absurd hb (by simp [Var.idx])⟩,
        ⟨⟨trivial, trivial, trivial⟩, fun hb => absurd hb (by simp [Var.idx])⟩, ⟨trivial, trivial⟩, trivial⟩⟩
  · rw [Internal.colSum_writes, he]
    refine ⟨⟨⟨trivial, trivial⟩, trivial, trivial⟩, ?_⟩
    rw [Internal.colFull_eval tr I GY g _ _ rfl rfl rfl]
    by_cases hfull : (g : Int) * (tr : Int) ≤ (I : Int) - (tr : Int)
    · rw [decide_eq_true hfull, Bool.cond_true]
      have hs := Internal.tileStart_full hfull
      refine ⟨fun (r : Fin tr) => (Prim.Lemmas.loads_call _ _ _).mpr ⟨trivial, ⟨⟨trivial, trivial, trivial⟩, fun _ _ => .inl ⟨hdest r (by omega), ?_⟩⟩,
        ⟨trivial, trivial, trivial⟩, trivial⟩, ?_⟩
      · refine Internal.not_mem_outDests fun w hw => ?_
        simp [Stmt.writes, colStart, colZero] at hw
      · refine Stmt.Internal.loads_seqOf _ _ _ (fun s hs ρ ws => ?_) _ _
        obtain ⟨c, rfl⟩ := List.mem_ofFn.mp hs
        exact ⟨⟨trivial, trivial, trivial⟩, trivial, trivial⟩
    · rw [decide_eq_false hfull, Bool.cond_false]
      refine Internal.loads_seqOf_ofFn _ _ _ _ (fun _ => by stmt_noassign) fun r ws hws => ?_
      refine ⟨⟨⟨trivial, trivial⟩, trivial, trivial⟩, ?_⟩
      rw [Internal.colOwn_eval tr GY g r _ rfl rfl]
      by_cases hc : (g : Int) * (tr : Int) ≤ Gemm.tileStart I tr g + (r.val : Int)
      · rw [decide_eq_true hc, Bool.cond_true]
        refine ⟨⟨trivial, trivial, trivial⟩, (Prim.Lemmas.loads_call _ _ _).mpr ⟨trivial, ⟨⟨trivial, trivial, trivial⟩, fun _ _ => .inl ⟨hdest r hc, ?_⟩⟩, ⟨trivial, trivial, trivial⟩, trivial⟩⟩
        show yo + (Gemm.tileStart I tr g + (r.val : Int)) ∉ _
        refine Internal.not_mem_outDests fun w hw => ?_
        rcases hws w hw with h1 | ⟨r', hr', h1⟩
        · simp [Stmt.writes, colStart, colZero] at h1
        · simp only [Stmt.writes] at h1
          rw [Internal.colOwn_eval tr GY g r' _ rfl rfl] at h1
          by_cases hc' : (g : Int) * (tr : Int) ≤ Gemm.tileStart I tr g + (r'.val : Int)
          · rw [decide_eq_true hc', Bool.cond_true] at h1
            refine ⟨yo + (Gemm.tileStart I tr g + (r'.val : Int)), _, ?_, List.mem_singleton.mp h1⟩
            have : r'.val < r.val := hr'
            omega
          · rw [decide_eq_false hc'] at h1
            simp at h1
      · rw [decide_eq_false hc]
        trivial

/-- **A launch of `gemvColAdd` may store into the `y` that it reads.** -/
theorem Internal.colAdd_inPlace (tr I K : Nat) (ao ac xo xs yo : Int) (alpha beta : R) (y A x : BufView R .real) (GY m : Nat) :
    (gemvColAdd tr).InPlace (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (yo, (alpha, (beta, ()))))))))) (y, (A, (x, ()))) [GY] 0 m := by
  refine Kernel.Lemmas.inPlace_of_steps _ _ _ _ _ _ fun g _ => ?_
  refine inPlaceSteps_of_allSteps _ _ _ _ _ _ _ _ _ _ _ rfl ?_
  rw [gemvColAdd.body_eq]
  simp only [Prog.AllSteps]
  exact ⟨Internal.colAdd_stepInPlace tr I K ao ac xo xs yo alpha beta y A x GY g m _, trivial⟩

end Gemv

end NumLean.KernelLang
