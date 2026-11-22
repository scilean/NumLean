module

public import NumLean.Kernel.Lib.Reduce.Col
public import NumLean.Kernel.Lib.Internal.Gemm.TileC
public import NumLean.Kernel.Lib.Internal.Gemm.TileCP
public import NumLean.Kernel.Lib.Reduce.ChunkLemmas
public import NumLean.Kernel.IR.MatrixLemmas
public import NumLean.Kernel.Lib.UpdateLemmas

/-!
# The rows of a matrix stored by columns: the proofs

The proofs about `gemvCol` (`Lib/Reduce/Col.lean`), in the namespace `Gemv.Internal`; `Lib/Reduce/ColLemmas.lean`
states the ones to use. The step of the kernel is one statement: the start of the block, the sums from zero, the
loop over the whole blocks of columns (`Gemv.colLoop`), the step for the columns left (`Gemv.colTail`), the stores
(`Gemv.colPut`); `Internal.col_step0_eq` is `rfl`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor
open NumLean.KernelLang.Prog.Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

namespace Gemv

/-! ### The statements of the step, by name -/

/-- The private variables of the work item of `gemvCol`: `(acc, row0, t)`. -/
abbrev ColPriv (tr : Nat) : List Ty := Ty.mat 16 tr :: Ty.int :: counters 1

/-- The signature of the step of `gemvCol`. -/
abbrev ColStep : Sig := wsig colSig [] 0

/-- The loop over the whole blocks of `16` columns of `gemvCol`. -/
def colLoop (tr : Nat) : Stmt ColStep (ColPriv tr) :=
  Stmt.forRange (Expr.litInt 0) (Expr.ibin IBin.div (Expr.param Var.here.there.there) (Expr.litInt 16)) (Stmt.assign Var.here.there (Expr.ofFn2 fun v r => Lib.fma.call (Expr.loadN Var.here [Expr.ibin IBin.add (Expr.ibin IBin.add (Expr.param Var.here.there.there.there) (Expr.ibin IBin.add (Expr.var Var.here.there.there) (Expr.litInt ((r.val : Nat) : Int)))) (Expr.ibin IBin.mul (Expr.ibin IBin.add (Expr.ibin IBin.mul (Expr.var Var.here) (Expr.litInt 16)) (Expr.litInt ((v.val : Nat) : Int))) (Expr.param Var.here.there.there.there.there))], Expr.loadN Var.here.there [Expr.ibin IBin.add (Expr.param Var.here.there.there.there.there.there) (Expr.ibin IBin.mul (Expr.ibin IBin.add (Expr.ibin IBin.mul (Expr.var Var.here) (Expr.litInt 16)) (Expr.litInt ((v.val : Nat) : Int))) (Expr.param Var.here.there.there.there.there.there.there))], (Expr.var Var.here.there).matGet ↑v ↑r, PUnit.unit)))

/-- The step for the columns after the whole blocks of `gemvCol`. -/
def colTail (tr : Nat) : Stmt ColStep (ColPriv tr) :=
  Stmt.assign Var.here (Expr.ofFn2 fun v r => (Expr.icmp Cmp.lt (Expr.litInt ((v.val : Nat) : Int)) (Expr.ibin IBin.mod (Expr.param Var.here.there.there) (Expr.litInt 16))).select (Lib.fma.call (Expr.loadN Var.here [Expr.ibin IBin.add (Expr.ibin IBin.add (Expr.param Var.here.there.there.there) (Expr.ibin IBin.add (Expr.var Var.here.there) (Expr.litInt ((r.val : Nat) : Int)))) (Expr.ibin IBin.mul (Expr.ibin IBin.min (Expr.ibin IBin.add (Expr.ibin IBin.mul (Expr.ibin IBin.div (Expr.param Var.here.there.there) (Expr.litInt 16)) (Expr.litInt 16)) (Expr.litInt ((v.val : Nat) : Int))) (Expr.ibin IBin.sub (Expr.param Var.here.there.there) (Expr.litInt 1))) (Expr.param Var.here.there.there.there.there))], Expr.loadN Var.here.there [Expr.ibin IBin.add (Expr.param Var.here.there.there.there.there.there) (Expr.ibin IBin.mul (Expr.ibin IBin.min (Expr.ibin IBin.add (Expr.ibin IBin.mul (Expr.ibin IBin.div (Expr.param Var.here.there.there) (Expr.litInt 16)) (Expr.litInt 16)) (Expr.litInt ((v.val : Nat) : Int))) (Expr.ibin IBin.sub (Expr.param Var.here.there.there) (Expr.litInt 1))) (Expr.param Var.here.there.there.there.there.there.there))], (Expr.var Var.here).matGet ↑v ↑r, PUnit.unit)) ((Expr.var Var.here).matGet ↑v ↑r))

/-- The value stored for the row `r` of the block: `alpha` times the tree of its lanes. -/
def colVal (tr : Nat) (r : Fin tr) : Expr ColStep (ColPriv tr) .real :=
  (Expr.rbin RBin.mul (Expr.param Var.here.there.there.there.there.there.there.there) (Expr.rbin RBin.add (Expr.rbin RBin.add (Expr.rbin RBin.add (Expr.rbin RBin.add ((Expr.var Var.here).matEntry (Expr.litInt 0) (Expr.litInt ((r.val : Nat) : Int))) ((Expr.var Var.here).matEntry (Expr.litInt 8) (Expr.litInt ((r.val : Nat) : Int)))) (Expr.rbin RBin.add ((Expr.var Var.here).matEntry (Expr.litInt 4) (Expr.litInt ((r.val : Nat) : Int))) ((Expr.var Var.here).matEntry (Expr.litInt 12) (Expr.litInt ((r.val : Nat) : Int))))) (Expr.rbin RBin.add (Expr.rbin RBin.add ((Expr.var Var.here).matEntry (Expr.litInt 2) (Expr.litInt ((r.val : Nat) : Int))) ((Expr.var Var.here).matEntry (Expr.litInt 10) (Expr.litInt ((r.val : Nat) : Int)))) (Expr.rbin RBin.add ((Expr.var Var.here).matEntry (Expr.litInt 6) (Expr.litInt ((r.val : Nat) : Int))) ((Expr.var Var.here).matEntry (Expr.litInt 14) (Expr.litInt ((r.val : Nat) : Int)))))) (Expr.rbin RBin.add (Expr.rbin RBin.add (Expr.rbin RBin.add ((Expr.var Var.here).matEntry (Expr.litInt 1) (Expr.litInt ((r.val : Nat) : Int))) ((Expr.var Var.here).matEntry (Expr.litInt 9) (Expr.litInt ((r.val : Nat) : Int)))) (Expr.rbin RBin.add ((Expr.var Var.here).matEntry (Expr.litInt 5) (Expr.litInt ((r.val : Nat) : Int))) ((Expr.var Var.here).matEntry (Expr.litInt 13) (Expr.litInt ((r.val : Nat) : Int))))) (Expr.rbin RBin.add (Expr.rbin RBin.add ((Expr.var Var.here).matEntry (Expr.litInt 3) (Expr.litInt ((r.val : Nat) : Int))) ((Expr.var Var.here).matEntry (Expr.litInt 11) (Expr.litInt ((r.val : Nat) : Int)))) (Expr.rbin RBin.add ((Expr.var Var.here).matEntry (Expr.litInt 7) (Expr.litInt ((r.val : Nat) : Int))) ((Expr.var Var.here).matEntry (Expr.litInt 15) (Expr.litInt ((r.val : Nat) : Int))))))))

/-- The position of the row `r` of the block. -/
def colDest (tr : Nat) (r : Fin tr) : Expr ColStep (ColPriv tr) .int :=
  (Expr.ibin IBin.add (Expr.var Var.here.there) (Expr.litInt ((r.val : Nat) : Int)))

/-- The block is not moved inward. -/
def colFull (tr : Nat) : Expr ColStep (ColPriv tr) .bool :=
  (Expr.icmp Cmp.le (Expr.ibin IBin.mul (Expr.gaxis 1 0) (Expr.litInt (tr : Int))) (Expr.ibin IBin.sub (Expr.param Var.here.there) (Expr.litInt (tr : Int))))

/-- No block before this one has the row `r`. -/
def colOwn (tr : Nat) (r : Fin tr) : Expr ColStep (ColPriv tr) .bool :=
  (Expr.icmp Cmp.le (Expr.ibin IBin.mul (Expr.gaxis 1 0) (Expr.litInt (tr : Int))) (Expr.ibin IBin.add (Expr.var Var.here.there) (Expr.litInt ((r.val : Nat) : Int))))

/-- The stores of `gemvCol`. -/
def colPut (tr : Nat) : Stmt ColStep (ColPriv tr) :=
  Stmt.ite (colFull tr)
    (Stmt.seqOf (List.ofFn fun r => Stmt.store Var.here (colDest tr r) (colVal tr r)))
    (Stmt.seqOf (List.ofFn fun r => Stmt.ite (colOwn tr r) (Stmt.store Var.here (colDest tr r) (colVal tr r)) Stmt.skip))

/-- The step of `gemvCol` is the start of the block, the sums from zero, the loop, the step for the columns left
and the stores. -/
theorem Internal.col_step0_eq (tr : Nat) :
    gemvCol.step0 tr
      = (Stmt.assign Var.here.there
          (Expr.ibin IBin.min (Expr.ibin IBin.sub (Expr.param Var.here.there) (Expr.litInt (tr : Int)))
            (Expr.ibin IBin.mul (Expr.gaxis 1 0) (Expr.litInt (tr : Int))))).seq
        ((Stmt.assign Var.here (Expr.ofFn2 fun _v _r => Expr.litNat 0)).seq
          ((colLoop tr).seq ((colTail tr).seq (colPut tr)))) := rfl

/-! ### What the statements compute -/

/-- The context of the work item of the group `g` of a launch of `gemvCol` over `GY` groups. -/
abbrev colCtx (I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat) (sh : Bufs R [])
    (lid : Nat) : Ctx R ColStep :=
  wctx [GY] ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ()))))))) (A, (x, ())) g () sh lid

/-- **The loop of `gemvCol`** adds, for every whole block `j < K / 16` in order, one fused term to every lane of
every row: the column `j * 16 + v` to the lane `v`. The start of the block is not changed. -/
theorem Internal.colLoop_eval (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat)
    (sh : Bufs R []) (lid : Nat) (acc0 : SmallTensor R h(16, tr)) (r0 : Int) (tl : Env R (counters 1)) :
    (colLoop tr).eval (colCtx I K ao ac xo xs alpha A x GY g sh lid) (acc0, (r0, tl))
      = (forLoop 0 (K / 16) (fun j (acc : SmallTensor R h(16, tr)) =>
            SmallTensor.ofFn2 fun (v : Fin 16) (r : Fin tr) =>
              ROps.fma (A.read (ao + (r0 + (r.val : Int)) + (j * 16 + (v.val : Int)) * ac))
                (x.read (xo + (j * 16 + (v.val : Int)) * xs)) acc[(v, r)]) acc0, (r0, tl)) := by
  simp only [colLoop, colCtx, Stmt.eval, Expr.eval, Env.get, Env.set, Bufs.get, IBin.eval, Expr.loadN,
    Prim.Lemmas.eval_call, EArgs.eval, Lib.fma, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
    NumLean.KernelLang.Expr.Lemmas.eval_matGet, wctx, Env.append, Bufs.append]
  have key := NumLean.KernelLang.Lemmas.forLoop_fold_fst_dep 0 (((K : Int).tdiv 16) - 0).toNat
    (fun (ρ : Int × Env R (counters 1)) j (acc : SmallTensor R h(16, tr)) =>
      SmallTensor.ofFn2 fun (v : Fin 16) (r : Fin tr) =>
        ROps.fma (A.read (ao + (ρ.1 + (r.val : Int)) + (j * 16 + (v.val : Int)) * ac))
          (x.read (xo + (j * 16 + (v.val : Int)) * xs)) acc[(v, r)])
    (acc0, (r0, tl))
  refine key.trans ?_
  have hK : (((K : Int).tdiv 16) - 0).toNat = K / 16 := by
    rw [Int.sub_zero, show (16 : Int) = ((16 : Nat) : Int) from rfl, ← Int.ofNat_tdiv, Int.toNat_natCast]
  rw [hK]

/-- **The step for the columns left of `gemvCol`**: the lanes `v < K mod 16` take the fused term of the column
`K / 16 * 16 + v`; the other lanes are kept. -/
theorem Internal.colTail_eval (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat)
    (sh : Bufs R []) (lid : Nat) (acc : SmallTensor R h(16, tr)) (r0 : Int) (tl : Env R (counters 1)) :
    (colTail tr).eval (colCtx I K ao ac xo xs alpha A x GY g sh lid) (acc, (r0, tl))
      = (SmallTensor.ofFn2 fun (v : Fin 16) (r : Fin tr) =>
            if v.val < K % 16 then
              ROps.fma (A.read (ao + (r0 + (r.val : Int)) + ((K / 16 * 16 + v.val : Nat) : Int) * ac))
                (x.read (xo + ((K / 16 * 16 + v.val : Nat) : Int) * xs)) acc[(v, r)]
            else acc[(v, r)], (r0, tl)) := by
  simp only [colTail, colCtx, Stmt.eval, Expr.eval, Env.get, Env.set, Bufs.get, IBin.eval, Expr.loadN,
    Prim.Lemmas.eval_call, EArgs.eval, Lib.fma, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
    NumLean.KernelLang.Expr.Lemmas.eval_matGet, wctx, Env.append, Bufs.append, Cmp.evalInt]
  congr 1
  refine congrArg SmallTensor.ofFn2 (funext fun v => funext fun r => ?_)
  have hm : (K : Int).tmod 16 = ((K % 16 : Nat) : Int) := (Int.ofNat_tmod K 16).symm
  by_cases hv : v.val < K % 16
  · have c1 : ((v.val : Nat) : Int) < (K : Int) % 16 := by omega
    have c2 : ¬ ((K : Int) ≤ (K : Int) / 16 * 16 + ((v.val : Nat) : Int)) := by omega
    simp [hv, c1, c2, hm]
  · have c1 : ¬ ((v.val : Nat) : Int) < (K : Int) % 16 := by omega
    simp [hv, c1, hm]

/-- The halving tree of `16` lanes as `gemvCol` writes it: the levels `8, 4, 2, 1`. -/
def tree16 (a : Fin 16 → R) : R :=
  (((a 0 + a 8) + (a 4 + a 12)) + ((a 2 + a 10) + (a 6 + a 14)))
    + (((a 1 + a 9) + (a 5 + a 13)) + ((a 3 + a 11) + (a 7 + a 15)))

/-- **The tree that `gemvCol` writes is `Reduce.tree 4`**, the tree of `gemvMatChunk`. -/
theorem Internal.tree16_eq (f : Nat → R) : tree16 (fun c => f c.val) = Reduce.tree 4 f 4 0 := by
  simp [tree16, Reduce.tree]

/-- An entry of the accumulators at the literal lane `c`. -/
theorem Internal.vcomp_at {tr : Nat} (acc : SmallTensor R h(16, tr)) (r : Fin tr) (c : Nat) (hc : c < 16) :
    vcomp acc ((c : Int) * (tr : Int) + ((r.val : Nat) : Int)) = acc[((⟨c, hc⟩ : Fin 16), r)] := by
  have h := NumLean.KernelLang.Expr.Lemmas.vcomp_mat acc (⟨c, hc⟩ : Fin 16) r
  push_cast at h
  exact h

set_option linter.unusedSimpArgs false in
/-- **The value that `gemvCol` stores for the row `r` of its block**: `alpha` times the tree of the lanes of the
row. -/
theorem Internal.colVal_eval (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat)
    (sh : Bufs R []) (lid : Nat) (acc : SmallTensor R h(16, tr)) (r0 : Int) (tl : Env R (counters 1)) (r : Fin tr) :
    (colVal tr r).eval (colCtx I K ao ac xo xs alpha A x GY g sh lid) (acc, (r0, tl))
      = alpha * tree16 (fun c => acc[(c, r)]) := by
  have e0 := Internal.vcomp_at acc r 0 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e0
  have e1 := Internal.vcomp_at acc r 1 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e1
  have e2 := Internal.vcomp_at acc r 2 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e2
  have e3 := Internal.vcomp_at acc r 3 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e3
  have e4 := Internal.vcomp_at acc r 4 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e4
  have e5 := Internal.vcomp_at acc r 5 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e5
  have e6 := Internal.vcomp_at acc r 6 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e6
  have e7 := Internal.vcomp_at acc r 7 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e7
  have e8 := Internal.vcomp_at acc r 8 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e8
  have e9 := Internal.vcomp_at acc r 9 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e9
  have e10 := Internal.vcomp_at acc r 10 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e10
  have e11 := Internal.vcomp_at acc r 11 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e11
  have e12 := Internal.vcomp_at acc r 12 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e12
  have e13 := Internal.vcomp_at acc r 13 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e13
  have e14 := Internal.vcomp_at acc r 14 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e14
  have e15 := Internal.vcomp_at acc r 15 (by decide)
  simp only [Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one, zero_mul, zero_add, one_mul] at e15
  simp [colVal, colCtx, Expr.matEntry, Expr.eval, Env.get, Cmp.evalInt, IBin.eval, RBin.eval, wctx, Env.append,
    e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15, tree16]

/-- **The stores of `gemvCol`**, from the lanes `acc` of the block of the group `g`, which starts at the row of
`Gemm.tileStart`: `alpha` times the tree of the lanes of every row that no block before this one has, at the
row. A block that is not moved inward has all its rows. -/
theorem Internal.colPut_writes (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat)
    (sh : Bufs R []) (lid : Nat) (acc : SmallTensor R h(16, tr)) (tl : Env R (counters 1)) :
    Write.toOuts (S := colSig)
        ((colPut tr).writes (colCtx I K ao ac xo xs alpha A x GY g sh lid)
          (acc, (Gemm.tileStart I tr (axisIndex [GY] g 1 0), tl)))
      = (List.finRange tr).flatMap fun (r : Fin tr) =>
          if ((axisIndex [GY] g 1 0 : Nat) : Int) * (tr : Int) ≤ Gemm.tileStart I tr (axisIndex [GY] g 1 0) + (r.val : Int)
          then
            [({ τ := .real, target := .here, idx := Gemm.tileStart I tr (axisIndex [GY] g 1 0) + (r.val : Int),
                val := alpha * tree16 (fun c => acc[(c, r)]) } : Write R [.real])]
          else [] := by
  generalize hr0 : Gemm.tileStart I tr (axisIndex [GY] g 1 0) = r0
  unfold colPut
  simp only [Stmt.writes]
  cases hfull : (colFull tr).eval (colCtx I K ao ac xo xs alpha A x GY g sh lid) (acc, (r0, tl))
  · simp only [Bool.cond_false]
    rw [Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [Write.toOuts, List.filterMap_flatMap]
    refine List.flatMap_congr fun r _ => ?_
    have hown : (colOwn tr r).eval (colCtx I K ao ac xo xs alpha A x GY g sh lid) (acc, (r0, tl))
        = decide (((axisIndex [GY] g 1 0 : Nat) : Int) * (tr : Int) ≤ r0 + (r.val : Int)) := by
      rw [Bool.eq_iff_iff]
      simp only [colOwn, Expr.eval, Env.get, Cmp.evalInt, IBin.eval, colCtx, wctx, Env.append]
      exact ⟨fun h => decide_eq_true (of_decide_eq_true h), fun h => decide_eq_true (of_decide_eq_true h)⟩
    by_cases hc : ((axisIndex [GY] g 1 0 : Nat) : Int) * (tr : Int) ≤ r0 + (r.val : Int)
    · rw [ite_eq_left hc]
      simp only [Stmt.writes, hown, decide_eq_true hc, Bool.cond_true]
      simp [colDest, Expr.eval, Env.get, IBin.eval, colCtx, wctx, Env.append, Var.split]
      exact Internal.colVal_eval tr I K ao ac xo xs alpha A x GY g sh lid acc r0 tl r
    · rw [ite_eq_right hc]
      simp only [Stmt.writes, hown, decide_eq_false hc, Bool.cond_false]
      rfl
  · have hf : ((axisIndex [GY] g 1 0 : Nat) : Int) * (tr : Int) ≤ (I : Int) - (tr : Int) := by
      simp only [colFull, Expr.eval, Env.get, Cmp.evalInt, IBin.eval, colCtx, wctx, Env.append] at hfull
      exact of_decide_eq_true hfull
    have hr : r0 = ((axisIndex [GY] g 1 0 : Nat) : Int) * (tr : Int) := by
      rw [← hr0]
      unfold Gemm.tileStart
      split <;> omega
    simp only [Bool.cond_true]
    rw [Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [Write.toOuts, List.filterMap_flatMap]
    refine List.flatMap_congr fun r _ => ?_
    rw [ite_eq_left (by omega)]
    simp only [Stmt.writes]
    simp [colDest, Expr.eval, Env.get, IBin.eval, colCtx, wctx, Env.append, Var.split]
    exact Internal.colVal_eval tr I K ao ac xo xs alpha A x GY g sh lid acc r0 tl r

/-- The number of terms of the lane `v < 16` over `K` columns: the whole blocks, and one more for `v < K mod 16`. -/
theorem Internal.laneCount_16 (K v : Nat) (hv : v < 16) :
    Reduce.laneCount (K : Int) (2 ^ 4) (v : Int) = K / 16 + (if v < K % 16 then 1 else 0) := by
  unfold Reduce.laneCount
  have h0 : (0 : Int) ≤ (K : Int) - (v : Int) + 2 ^ 4 - 1 := by omega
  rw [Int.tdiv_eq_ediv_of_nonneg h0]
  split <;> omega

/-- **The lanes of `gemvCol`**: after the loop over the whole blocks and the step for the columns left, the lane
`v` of the row `r` of the block that starts at `r0` is `Reduce.matLane` of that row, with rows of stride `1`: the
lane of `gemvMatChunk`. -/
theorem Internal.col_lanes (tr K : Nat) (ao ac xo xs : Int) (A x : BufView R .real) (r0 : Int) (v : Fin 16)
    (r : Fin tr) :
    (SmallTensor.ofFn2 fun (v : Fin 16) (r : Fin tr) =>
        if v.val < K % 16 then
          ROps.fma (A.read (ao + (r0 + (r.val : Int)) + ((K / 16 * 16 + v.val : Nat) : Int) * ac))
            (x.read (xo + ((K / 16 * 16 + v.val : Nat) : Int) * xs))
            (forLoop 0 (K / 16) (fun j (acc : SmallTensor R h(16, tr)) =>
                SmallTensor.ofFn2 fun (v : Fin 16) (r : Fin tr) =>
                  ROps.fma (A.read (ao + (r0 + (r.val : Int)) + (j * 16 + (v.val : Int)) * ac))
                    (x.read (xo + (j * 16 + (v.val : Int)) * xs)) acc[(v, r)])
              (SmallTensor.ofFn2 fun _ _ => (0 : R)))[(v, r)]
        else (forLoop 0 (K / 16) (fun j (acc : SmallTensor R h(16, tr)) =>
                SmallTensor.ofFn2 fun (v : Fin 16) (r : Fin tr) =>
                  ROps.fma (A.read (ao + (r0 + (r.val : Int)) + (j * 16 + (v.val : Int)) * ac))
                    (x.read (xo + (j * 16 + (v.val : Int)) * xs)) acc[(v, r)])
              (SmallTensor.ofFn2 fun _ _ => (0 : R)))[(v, r)])[(v, r)]
      = Reduce.matLane A x (K : Int) (2 ^ 4) ao 1 ac xo xs (r0 + (r.val : Int)) (v.val : Int) := by
  refine (SmallTensor.Lemmas.getElem_ofFn2 _ v.val r.val v.isLt r.isLt).trans ?_
  simp only [Fin.eta]
  rw [Gemm.Internal.forLoop_mat
    (fun (a : Fin 16) (b : Fin tr) j => A.read (ao + (r0 + (b.val : Int)) + (j * 16 + (a.val : Int)) * ac))
    (fun (a : Fin 16) _ j => x.read (xo + (j * 16 + (a.val : Int)) * xs)) (K / 16) v r]
  unfold Reduce.matLane
  rw [Internal.laneCount_16 K v.val v.isLt]
  have hL : ((2 : Int) ^ 4) = 16 := by norm_num
  -- the lane of the specification as a fused fold
  have key := Update.Lemmas.forLoop_fmaSum
    (fun i => A.read (ao + (r0 + (r.val : Int)) * 1 + ((v.val : Int) + i * 2 ^ 4) * ac))
    (fun i => x.read (xo + ((v.val : Int) + i * 2 ^ 4) * xs))
    (K / 16 + (if v.val < K % 16 then 1 else 0))
  refine Eq.trans ?_ key.symm
  have hterms : ∀ k : Nat, k < K / 16 + 1 →
      A.read (ao + (r0 + (r.val : Int)) + ((k : Int) * 16 + (v.val : Int)) * ac)
        = A.read (ao + (r0 + (r.val : Int)) * 1 + ((v.val : Int) + (k : Int) * 2 ^ 4) * ac)
      ∧ x.read (xo + ((k : Int) * 16 + (v.val : Int)) * xs) = x.read (xo + ((v.val : Int) + (k : Int) * 2 ^ 4) * xs) :=
    fun k _ => ⟨by congr 1; rw [hL]; ring, by congr 1; rw [hL]; ring⟩
  split
  · show ROps.fma _ _ _ = Update.fmaSum _ _ (K / 16 + 1)
    show _ = ROps.fma _ _ (Update.fmaSum _ _ (K / 16))
    rw [Gemm.Internal.fmaSum_congr (K / 16) fun k hk => hterms k (by omega)]
    have e : ((K / 16 * 16 + v.val : Nat) : Int) = ((K / 16 : Nat) : Int) * 16 + (v.val : Int) := by push_cast; ring
    rw [e, (hterms (K / 16) (by omega)).1, (hterms (K / 16) (by omega)).2]
  · rw [Nat.add_zero]
    exact Gemm.Internal.fmaSum_congr (K / 16) fun k hk => hterms k (by omega)

/-- **The stores of the step of `gemvCol`**, for the work item of the group `g` of a grid of `GY` groups: the
stores of its block of rows (`Gemv.colStores`), whatever its private variables hold before. -/
theorem Internal.col_step_writes (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat)
    (sh : Bufs R []) (lid : Nat) (ρ : Env R (ColPriv tr)) :
    Write.toOuts (S := colSig) ((gemvCol.step0 tr).writes (colCtx I K ao ac xo xs alpha A x GY g sh lid) ρ)
      = (colStores tr I K ao ac xo xs alpha A x (axisIndex [GY] g 1 0)).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  rw [Internal.col_step0_eq]
  have hw : ∀ ρ' : Env R (ColPriv tr), (colLoop tr).writes (colCtx I K ao ac xo xs alpha A x GY g sh lid) ρ' = [] :=
    fun ρ' => Gemm.Internal.writes_forRange_assign _ _ _ _ _ ρ'
  have hw2 : ∀ ρ' : Env R (ColPriv tr), (colTail tr).writes (colCtx I K ao ac xo xs alpha A x GY g sh lid) ρ' = [] :=
    fun ρ' => rfl
  simp only [Stmt.writes, Stmt.eval, hw, hw2, List.nil_append, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2]
  show Write.toOuts (S := colSig) ((colPut tr).writes (colCtx I K ao ac xo xs alpha A x GY g sh lid)
    ((colTail tr).eval (colCtx I K ao ac xo xs alpha A x GY g sh lid)
      ((colLoop tr).eval (colCtx I K ao ac xo xs alpha A x GY g sh lid)
        (SmallTensor.ofFn2 (fun _ _ => (litNatVal 0 : R)),
          ((if ((axisIndex [GY] g 1 0 : Nat) : Int) * (tr : Int) < (I : Int) - (tr : Int)
              then ((axisIndex [GY] g 1 0 : Nat) : Int) * (tr : Int) else (I : Int) - (tr : Int)), ρ.2.2))))) = _
  rw [Gemm.Internal.start_swap, Internal.colLoop_eval, Internal.colTail_eval, Internal.colPut_writes]
  unfold colStores
  rw [List.map_flatMap]
  refine List.flatMap_congr fun r _ => ?_
  split
  · refine congrArg (fun y => [(⟨Var.here, _, alpha * y⟩ : Write R [.real])]) ?_
    rw [← Internal.tree16_eq]
    exact congrArg tree16 (funext fun v => Internal.col_lanes tr K ao ac xo xs A x _ v r)
  · rfl

/-- **What a group of `gemvCol` stores**, in every model and for every grid of `GY` groups: the stores of its
block of rows, `Gemv.colStores` for the block `g`. -/
theorem Internal.evalGroup_col (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat) :
    (gemvCol tr).evalGroup (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ())))))))
        (A, (x, ())) [GY] g
      = (colStores tr I K ao ac xo xs alpha A x (axisIndex [GY] g 1 0)).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.lsize
  simp only [gemvCol, out_eval_letMut, eval_seq, eval_skip]
  rw [out_eval_step]
  refine (List.nil_append _).trans ?_
  exact (Gemm.Internal.flatMap_finRange_one _).trans
    (Internal.col_step_writes tr I K ao ac xo xs alpha A x GY g _ 0 _)

/-! ### The launch: its stores, independence, every row is stored -/

omit [ROps R] [SmallTensorOps R Rt] in
/-- The block of the group `g` of a grid of one axis is `g`. -/
theorem Internal.axisIndex_one (GY g : Nat) : axisIndex [GY] g 1 0 = g := by
  simp [axisIndex, axisStride]

/-- **The stores of a launch of `gemvCol`** over a grid of `GY` groups: the stores of the blocks of rows. -/
theorem Internal.outStores_col (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY : Nat) :
    (gemvCol tr).outStores (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ())))))))
        (A, (x, ())) [GY] 0
      = (List.range GY).flatMap fun g => colStores tr I K ao ac xo xs alpha A x g := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  show List.flatMap _ (List.range GY) = _
  refine List.flatMap_congr fun g _ => ?_
  rw [Internal.evalGroup_col, Internal.axisIndex_one]
  show List.flatMap (Write.scalarsAt (R := R) (outs := [Ty.real]) 0) (List.map _ _) = _
  rw [List.flatMap_map]
  simp [Write.scalarsAt, Var.idx]

/-- The step of `gemvCol` is safe: it stores to no shared array (there is none). -/
theorem Internal.col_stepsSafe (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY g : Nat) :
    (gemvCol tr).body.AllSteps
      (fun s => Stmt.StepSafe (R := R) 1 [GY] ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ())))))))
        (A, (x, ())) g s) := by
  rw [gemvCol.body_eq]
  simp only [Prog.AllSteps]
  exact ⟨stepSafe_of_noShared _ _ _ _ _ _
    (sharedStores_eq_nil _ (List.all_eq_true.mpr fun x _ => by show (!decide (x < 0)) = true; simp)), trivial⟩

/-- **The launch of `gemvCol` is independent**, for every size of block, extents, inputs, grid and output size:
a row is stored by the one block that has it and no block before it. -/
theorem Internal.col_independent (tr I K : Nat) (ao ac xo xs : Int) (alpha : R) (A x : BufView R .real) (GY m : Nat) :
    (gemvCol tr).Independent (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ())))))))
      (A, (x, ())) [GY] m := by
  refine Kernel.Lemmas.independent_of (fun g _ => raceFree_of_allSteps _ _ _ _ _ _
    (Internal.col_stepsSafe tr I K ao ac xo xs alpha A x GY g) () _) ?_
  rw [Internal.outStores_col]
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
  have hgg : g = g' := Gemm.Internal.tile_unique (t := tr) hcp (by omega) (hd ▸ hcq) (by omega)
  subst hgg
  have haa : a = a' := Fin.ext (by omega)
  rw [haa]

/-- **The launch of `gemvCol` stores every row**: for `0 < tr ≤ I` and the grid of `⌈I / tr⌉` groups, the store of
`alpha` times the tree of the lanes of the row `i`, at `i`, is one of the stores of the launch. -/
theorem Internal.col_store_mem (tr I K : Nat) (htr : 0 < tr) (hI : tr ≤ I) (ao ac xo xs : Int) (alpha : R)
    (A x : BufView R .real) (i : Nat) (hi : i < I) :
    (((i : Nat) : Int), alpha * Reduce.tree 4 (fun v => Reduce.matLane A x (K : Int) (2 ^ 4) ao 1 ac xo xs
        ((i : Nat) : Int) (v : Int)) 4 0)
      ∈ (gemvCol tr).outStores (R := R) ((I : Int), ((K : Int), (ao, (ac, (xo, (xs, (alpha, ())))))))
          (A, (x, ())) [(I + tr - 1) / tr] 0 := by
  obtain ⟨hr1, hr2, hr3⟩ := Gemm.Internal.tile_of I tr i htr hI hi
  rw [Internal.outStores_col]
  refine List.mem_flatMap.mpr ⟨i / tr, List.mem_range.mpr hr3, ?_⟩
  unfold colStores
  refine List.mem_flatMap.mpr ⟨⟨i - min (i / tr * tr) (I - tr), hr2⟩, List.mem_finRange _, ?_⟩
  rw [Gemm.Internal.tileStart_eq I tr _ hI]
  have ei : ((min (i / tr * tr) (I - tr) : Nat) : Int) + ((i - min (i / tr * tr) (I - tr) : Nat) : Int)
      = (i : Int) := by omega
  have hgi : ((i / tr : Nat) : Int) * (tr : Int) ≤ (i : Int) := by exact_mod_cast Nat.div_mul_le_self i tr
  dsimp only
  rw [ei]
  simp only [hgi, ↓reduceIte, List.mem_singleton]

end Gemv

end NumLean.KernelLang
