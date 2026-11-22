module

public import NumLean.Kernel.Lib.Gemm.TileCP
public import NumLean.Kernel.Lib.Internal.Gemm.TileC

/-!
# The tiles on packed panels of `B`: the proofs

The proofs about `gemmPackB` and `gemmTileCP` (`Lib/Gemm/TileCP.lean`), in the namespace `Gemm.Internal`;
`Lib/Gemm/TileCPLemmas.lean` states the ones to use. `gemmTileCP` is `gemmTileC` with the loads of `B` replaced by
loads of its panels, over a grid of three axes `[YB, GX, MB]`: the group `g` is the tile in the row
`Gemm.blockRow gd g = yb MB + yi` and the column `axisIndex gd g 3 1` of tiles. Its statements by name are those
of `gemmTileC` with that row and column (`tileCPLoop`, `tileCPPut`, …):

* `tileCPLoop_eval`: the loop issues no store and adds one fused term to every sum, the term `k` of the column `n`
  read at `(gx K + k) tn + n` of the panels; `tileCPPut_writes`: the stores of the tile;
* `tileCP_step_writes`, `evalGroup_tileCP`, `outStores_tileCP`: what the step, a group and a launch store
  (`Gemm.tileCPStores`), for every grid;
* `tileCP_independent`: the launch over `[YB, GX, MB]` is independent: two groups are two tiles
  (`block_inj`), whose positions are those of `gemmTileC`;
* `tileCP_store_mem`: every entry of the product is stored, with its terms read from the panels, when the blocks
  cover the rows of tiles (`block_of`: the group of a tile).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor
open NumLean.KernelLang.Prog.Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

namespace Gemm

/-! ### The statements of the step, by name -/

/-- The private variables of the work item of `gemmTileCP`: `(acc, col0, row0, tz, ty, tx)`. -/
abbrev TileCPPriv (tm tn : Nat) : List Ty := Ty.mat tm tn :: Ty.int :: Ty.int :: counters 3

/-- The row of tiles of the group as `gemmTileCP` writes it: `yb MB + yi`, `MB` the extent of the last axis of the
grid. -/
def tileCPRow {Γ : List Ty} : Expr TileCStep Γ .int :=
  Expr.ibin IBin.add (Expr.ibin IBin.mul (Expr.gaxis 3 0) (Expr.odim 2)) (Expr.gaxis 3 2)

/-- **The row of tiles of the group `g`** of a grid `gd = [YB, GX, MB]`: `yb MB + yi`. -/
def blockRow (gd : List Nat) (g : Nat) : Nat := axisIndex gd g 3 0 * gd.getD 2 1 + axisIndex gd g 3 2

/-- The loop over `k` of `gemmTileCP`: every sum takes its term, from the panels. -/
def tileCPLoop (tm tn : Nat) : Stmt TileCStep (TileCPPriv tm tn) :=
  Stmt.forRange (Expr.litInt 0) (Expr.param Var.here.there.there.there)
    (Stmt.assign Var.here.there
      (Expr.ofFn2 fun m n =>
        Lib.fma.call
          (Expr.loadN Var.here
              [Expr.ibin IBin.add
                  (Expr.ibin IBin.mul
                    (Expr.ibin IBin.add (Expr.var Var.here.there.there.there) (Expr.litInt ((m.val : Nat) : Int)))
                    (Expr.param Var.here.there.there.there))
                  (Expr.var Var.here)],
            Expr.loadN Var.here.there
              [Expr.ibin IBin.add
                  (Expr.ibin IBin.mul
                    (Expr.ibin IBin.add (Expr.ibin IBin.mul (Expr.gaxis 3 1) (Expr.param Var.here.there.there.there))
                      (Expr.var Var.here))
                    (Expr.litInt (tn : Int)))
                  (Expr.litInt ((n.val : Nat) : Int))],
            (Expr.var Var.here.there).matGet m.val n.val, PUnit.unit)))

/-- The position of the entry `(m, n)` of the tile in the product. -/
def tileCPDest (tm tn : Nat) (m : Fin tm) (n : Fin tn) : Expr TileCStep (TileCPPriv tm tn) .int :=
  Expr.ibin IBin.add
    (Expr.ibin IBin.mul (Expr.ibin IBin.add (Expr.var Var.here.there.there) (Expr.litInt ((m.val : Nat) : Int)))
      (Expr.param Var.here.there.there))
    (Expr.ibin IBin.add (Expr.var Var.here.there) (Expr.litInt ((n.val : Nat) : Int)))

/-- The value stored for the entry `(m, n)` of the tile. -/
def tileCPVal (tm tn : Nat) (m : Fin tm) (n : Fin tn) : Expr TileCStep (TileCPPriv tm tn) .real :=
  Expr.rbin RBin.mul (Expr.param Var.here.there.there.there.there) ((Expr.var Var.here).matGet m.val n.val)

/-- The tile is not moved inward. -/
def tileCPFull (tm tn : Nat) : Expr TileCStep (TileCPPriv tm tn) .bool :=
  (Expr.icmp Cmp.le (Expr.ibin IBin.mul tileCPRow (Expr.litInt (tm : Int)))
      (Expr.ibin IBin.sub (Expr.param Var.here.there) (Expr.litInt (tm : Int)))).and
    (Expr.icmp Cmp.le (Expr.ibin IBin.mul (Expr.gaxis 3 1) (Expr.litInt (tn : Int)))
      (Expr.ibin IBin.sub (Expr.param Var.here.there.there) (Expr.litInt (tn : Int))))

/-- No tile before this one has the entry `(m, n)`. -/
def tileCPOwn (tm tn : Nat) (m : Fin tm) (n : Fin tn) : Expr TileCStep (TileCPPriv tm tn) .bool :=
  (Expr.icmp Cmp.le (Expr.ibin IBin.mul tileCPRow (Expr.litInt (tm : Int)))
      (Expr.ibin IBin.add (Expr.var Var.here.there.there) (Expr.litInt ((m.val : Nat) : Int)))).and
    (Expr.icmp Cmp.le (Expr.ibin IBin.mul (Expr.gaxis 3 1) (Expr.litInt (tn : Int)))
      (Expr.ibin IBin.add (Expr.var Var.here.there) (Expr.litInt ((n.val : Nat) : Int))))

/-- The stores of `gemmTileCP`. -/
def tileCPPut (tm tn : Nat) : Stmt TileCStep (TileCPPriv tm tn) :=
  Stmt.ite (tileCPFull tm tn)
    (Stmt.seqOf (List.ofFn fun m => Stmt.seqOf (List.ofFn fun n =>
      Stmt.store Var.here (tileCPDest tm tn m n) (tileCPVal tm tn m n))))
    (Stmt.seqOf (List.ofFn fun m => Stmt.seqOf (List.ofFn fun n =>
      Stmt.ite (tileCPOwn tm tn m n) (Stmt.store Var.here (tileCPDest tm tn m n) (tileCPVal tm tn m n)) Stmt.skip)))

/-- The step of `gemmTileCP` is the start of the tile, the sums from zero, the loop and the stores. -/
theorem Internal.tileCP_step0_eq (tm tn : Nat) :
    gemmTileCP.step0 tm tn
      = (Stmt.assign Var.here.there.there
          (Expr.ibin IBin.min (Expr.ibin IBin.sub (Expr.param Var.here.there) (Expr.litInt (tm : Int)))
            (Expr.ibin IBin.mul tileCPRow (Expr.litInt (tm : Int))))).seq
        ((Stmt.assign Var.here.there
            (Expr.ibin IBin.min (Expr.ibin IBin.sub (Expr.param Var.here.there.there) (Expr.litInt (tn : Int)))
              (Expr.ibin IBin.mul (Expr.gaxis 3 1) (Expr.litInt (tn : Int))))).seq
          ((Stmt.assign Var.here (Expr.ofFn2 fun _m _n => Expr.litNat 0)).seq
            ((tileCPLoop tm tn).seq (tileCPPut tm tn)))) := rfl

/-! ### What the statements compute -/

/-- **The row of tiles as the kernel writes it is `blockRow`.** -/
theorem Internal.eval_tileCPRow {Γ : List Ty} (c : Ctx R TileCStep) (ρ : Env R Γ) :
    (tileCPRow : Expr TileCStep Γ .int).eval c ρ = ((blockRow c.odims c.gid : Nat) : Int) := by
  simp [tileCPRow, blockRow, Expr.eval, IBin.eval]

/-- **The loop of `gemmTileCP`** adds, for every `k` below `K` in order, one fused term to every sum, the term of
the column `b` read from the panels at `(gx K + k) tn + b`; the starts of the tile are not changed. -/
theorem Internal.tileCPLoop_eval (tm tn I J K : Nat) (gd : List Nat) (g : Nat) (alpha : R) (A Bp : BufView R .real)
    (sh : Bufs R []) (lid : Nat) (acc0 : SmallTensor R h(tm, tn)) (c0 r0 : Int) (tl : Env R (counters 3)) :
    (tileCPLoop tm tn).eval
        (wctx gd ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid)
        (acc0, (c0, (r0, tl)))
      = (forLoop 0 K (fun i (acc : SmallTensor R h(tm, tn)) =>
            SmallTensor.ofFn2 fun (a : Fin tm) (b : Fin tn) =>
              ROps.fma (A.read ((r0 + (a.val : Int)) * (K : Int) + i))
                (Bp.read ((((axisIndex gd g 3 1 : Nat) : Int) * (K : Int) + i) * (tn : Int) + (b.val : Int)))
                acc[(a, b)]) acc0, (c0, (r0, tl))) := by
  simp only [tileCPLoop, Stmt.eval, Expr.eval, Env.get, Env.set, Bufs.get, IBin.eval, Expr.loadN,
    Prim.Lemmas.eval_call, EArgs.eval, Lib.fma, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
    NumLean.KernelLang.Expr.Lemmas.eval_matGet, wctx, Env.append, Bufs.append]
  have key := NumLean.KernelLang.Lemmas.forLoop_fold_fst_dep 0 ((K : Int) - 0).toNat
    (fun (ρ : Int × Int × Env R (counters 3)) i (acc : SmallTensor R h(tm, tn)) =>
      SmallTensor.ofFn2 fun (a : Fin tm) (b : Fin tn) =>
        ROps.fma (A.read ((ρ.2.1 + (a.val : Int)) * (K : Int) + i))
          (Bp.read ((((axisIndex gd g 3 1 : Nat) : Int) * (K : Int) + i) * (tn : Int) + (b.val : Int)))
          acc[(a, b)])
    (acc0, (c0, (r0, tl)))
  refine key.trans ?_
  rw [Int.sub_zero, Int.toNat_natCast]

/-- **The stores of `gemmTileCP`**, from the sums `acc` of the tile of the group `g`, which starts at the row `r0`
and the column `c0` of `Gemm.tileStart`: `alpha` times the sum of every entry that no tile before this one has, at
its position of the product. A tile that is not moved inward has all its entries. -/
theorem Internal.tileCPPut_writes (tm tn I J K : Nat) (gd : List Nat) (g : Nat) (alpha : R) (A Bp : BufView R .real)
    (sh : Bufs R []) (lid : Nat) (acc : SmallTensor R h(tm, tn)) (tl : Env R (counters 3)) :
    Write.toOuts (S := tileCSig)
        ((tileCPPut tm tn).writes
          (wctx gd ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid)
          (acc, (Gemm.tileStart J tn (axisIndex gd g 3 1), (Gemm.tileStart I tm (blockRow gd g), tl))))
      = (List.finRange tm).flatMap fun (m : Fin tm) => (List.finRange tn).flatMap fun (n : Fin tn) =>
          if ((blockRow gd g : Nat) : Int) * (tm : Int) ≤ Gemm.tileStart I tm (blockRow gd g) + (m.val : Int)
              ∧ ((axisIndex gd g 3 1 : Nat) : Int) * (tn : Int)
                ≤ Gemm.tileStart J tn (axisIndex gd g 3 1) + (n.val : Int) then
            [({ τ := .real, target := .here,
                idx := (Gemm.tileStart I tm (blockRow gd g) + (m.val : Int)) * (J : Int)
                  + (Gemm.tileStart J tn (axisIndex gd g 3 1) + (n.val : Int)),
                val := alpha * acc[(m, n)] } : Write R [.real])]
          else [] := by
  generalize hr0 : Gemm.tileStart I tm (blockRow gd g) = r0
  generalize hc0 : Gemm.tileStart J tn (axisIndex gd g 3 1) = c0
  unfold tileCPPut
  simp only [Stmt.writes]
  cases hfull : (tileCPFull tm tn).eval
      (wctx gd ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid)
      (acc, (c0, (r0, tl)))
  · simp only [Bool.cond_false]
    rw [Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [Write.toOuts, List.filterMap_flatMap]
    refine List.flatMap_congr fun m _ => ?_
    rw [Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [List.filterMap_flatMap]
    refine List.flatMap_congr fun n _ => ?_
    simp [tileCPOwn, tileCPDest, tileCPVal, Stmt.writes, Expr.eval, Internal.eval_tileCPRow, Env.get, Cmp.evalInt,
      IBin.eval, RBin.eval, wctx, Env.append]
    split
    · rename_i h
      simp [Var.split, Expr.Lemmas.eval_matGet, Expr.eval, Env.get]
      exact ⟨h.1, of_decide_eq_true h.2⟩
    · rename_i h
      simp [Var.split]
      intro h1
      exact Int.not_le.mp fun h2 => h ⟨h1, decide_eq_true h2⟩
  · simp [tileCPFull, Expr.eval, Internal.eval_tileCPRow, Env.get, Cmp.evalInt, IBin.eval, wctx, Env.append] at hfull
    have hf : ((blockRow gd g : Nat) : Int) * (tm : Int) ≤ (I : Int) - (tm : Int)
        ∧ ((axisIndex gd g 3 1 : Nat) : Int) * (tn : Int) ≤ (J : Int) - (tn : Int) :=
      ⟨hfull.1, of_decide_eq_true hfull.2⟩
    -- the tile is not moved inward: it starts at its own row and column
    have hr : r0 = ((blockRow gd g : Nat) : Int) * (tm : Int) := by
      rw [← hr0]
      unfold Gemm.tileStart
      split <;> omega
    have hc : c0 = ((axisIndex gd g 3 1 : Nat) : Int) * (tn : Int) := by
      rw [← hc0]
      unfold Gemm.tileStart
      split <;> omega
    simp only [Bool.cond_true]
    rw [Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [Write.toOuts, List.filterMap_flatMap]
    refine List.flatMap_congr fun m _ => ?_
    rw [Stmt.Lemmas.writes_seqOf_ofFn _ _ _ (fun _ => by stmt_noassign)]
    simp only [List.filterMap_flatMap]
    refine List.flatMap_congr fun n _ => ?_
    split
    · simp [tileCPDest, tileCPVal, Stmt.writes, Expr.eval, Env.get, IBin.eval, RBin.eval, wctx, Env.append, Var.split,
        Expr.Lemmas.eval_matGet]
    · rename_i h
      exact absurd ⟨by omega, by omega⟩ h

/-- **The stores of the step of `gemmTileCP`**, for the work item of the group `g` of a grid `gd`: the stores of
its tile (`Gemm.tileCPStores`) in the row `blockRow gd g` and the column `axisIndex gd g 3 1` of tiles, whatever its
private variables hold before. -/
theorem Internal.tileCP_step_writes (tm tn I J K : Nat) (gd : List Nat) (g : Nat) (alpha : R) (A Bp : BufView R .real)
    (sh : Bufs R []) (lid : Nat) (ρ : Env R (TileCPPriv tm tn)) :
    Write.toOuts (S := tileCSig)
        ((gemmTileCP.step0 tm tn).writes
          (wctx gd ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid) ρ)
      = (tileCPStores tm tn I J K alpha A Bp (blockRow gd g) (axisIndex gd g 3 1)).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  rw [Internal.tileCP_step0_eq]
  have hw : ∀ ρ' : Env R (TileCPPriv tm tn), (tileCPLoop tm tn).writes
      (wctx gd ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid) ρ' = [] :=
    fun ρ' => Internal.writes_forRange_assign _ _ _ _ _ ρ'
  simp only [Stmt.writes, Stmt.eval, hw, List.nil_append, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2]
  have hrow : ∀ ρ : Env R (TileCPPriv tm tn), (Expr.ibin IBin.min (Expr.ibin IBin.sub (Expr.param Var.here.there) (Expr.litInt (tm : Int)))
        (Expr.ibin IBin.mul tileCPRow (Expr.litInt (tm : Int))) : Expr TileCStep (TileCPPriv tm tn) .int).eval
        (wctx gd ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid) ρ
      = Gemm.tileStart I tm (blockRow gd g) := fun ρ => by
    rw [← Internal.start_swap]
    simp [Expr.eval, Internal.eval_tileCPRow, IBin.eval, Env.get, wctx, Env.append]
  have hcol : ∀ ρ' : Env R (TileCPPriv tm tn),
      (Expr.ibin IBin.min (Expr.ibin IBin.sub (Expr.param Var.here.there.there) (Expr.litInt (tn : Int)))
        (Expr.ibin IBin.mul (Expr.gaxis 3 1) (Expr.litInt (tn : Int))) : Expr TileCStep (TileCPPriv tm tn) .int).eval
        (wctx gd ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid) ρ'
      = Gemm.tileStart J tn (axisIndex gd g 3 1) := fun ρ' => by
    rw [← Internal.start_swap]
    simp [Expr.eval, IBin.eval, Env.get, wctx, Env.append]
  rw [hrow, hcol]
  show Write.toOuts (S := tileCSig) ((tileCPPut tm tn).writes
    (wctx gd ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid)
    ((tileCPLoop tm tn).eval
      (wctx gd ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid)
      (SmallTensor.ofFn2 (fun _ _ => (litNatVal 0 : R)),
        (Gemm.tileStart J tn (axisIndex gd g 3 1), (Gemm.tileStart I tm (blockRow gd g), ρ.2.2.2))))) = _
  rw [Internal.tileCPLoop_eval, Internal.tileCPPut_writes]
  unfold tileCPStores
  rw [List.map_flatMap]
  refine List.flatMap_congr fun m _ => ?_
  rw [List.map_flatMap]
  refine List.flatMap_congr fun n _ => ?_
  split
  · exact congrArg (fun x => [(⟨Var.here, _, alpha * x⟩ : Write R [.real])])
      (Gemm.Internal.forLoop_mat
        (fun a _ i => A.read ((Gemm.tileStart I tm (blockRow gd g) + (a.val : Int)) * (K : Int) + i))
        (fun _ b i => Bp.read ((((axisIndex gd g 3 1 : Nat) : Int) * (K : Int) + i) * (tn : Int)
          + (b.val : Int)))
        K m n)
  · rfl

/-- **What a group of `gemmTileCP` stores**, in every model and for every grid `gd`: the stores of its tile,
`Gemm.tileCPStores` for the row `blockRow gd g` and the column `axisIndex gd g 3 1` of tiles. -/
theorem Internal.evalGroup_tileCP (tm tn I J K : Nat) (gd : List Nat) (alpha : R) (A Bp : BufView R .real) (g : Nat) :
    (gemmTileCP tm tn).evalGroup (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) gd g
      = (tileCPStores tm tn I J K alpha A Bp (blockRow gd g) (axisIndex gd g 3 1)).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.lsize
  simp only [gemmTileCP, out_eval_letMut, eval_seq, eval_skip]
  rw [out_eval_step]
  refine (List.nil_append _).trans ?_
  exact (Internal.flatMap_finRange_one _).trans (Internal.tileCP_step_writes tm tn I J K gd g alpha A Bp _ 0 _)

/-- **The stores of a launch of `gemmTileCP`** to the product, over a grid `gd`: the stores of the tiles, the group
`g` being the tile in the row `blockRow gd g` and the column `axisIndex gd g 3 1` of tiles. -/
theorem Internal.outStores_tileCP (tm tn I J K : Nat) (gd : List Nat) (alpha : R) (A Bp : BufView R .real) :
    (gemmTileCP tm tn).outStores (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) gd 0
      = (List.range (axesSize gd)).flatMap fun g =>
          tileCPStores tm tn I J K alpha A Bp (blockRow gd g) (axisIndex gd g 3 1) := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine List.flatMap_congr fun g _ => ?_
  rw [Internal.evalGroup_tileCP]
  show List.flatMap (Write.scalarsAt (R := R) (outs := [Ty.real]) 0) (List.map _ _) = _
  rw [List.flatMap_map]
  simp [Write.scalarsAt, Var.idx]

/-- The step of `gemmTileCP` is safe: it stores to no shared array (there is none). -/
theorem Internal.tileCP_stepsSafe (tm tn I J K : Nat) (gd : List Nat) (alpha : R) (A Bp : BufView R .real)
    (g : Nat) :
    (gemmTileCP tm tn).body.AllSteps
      (fun s => Stmt.StepSafe (R := R) 1 gd
        ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g s) := by
  rw [gemmTileCP.body_eq]
  simp only [Prog.AllSteps]
  exact ⟨stepSafe_of_noShared _ _ _ _ _ _
    (sharedStores_eq_nil _ (List.all_eq_true.mpr fun x _ => by show (!decide (x < 0)) = true; simp)), trivial⟩

omit [ROps R] [SmallTensorOps R Rt] in
/-- The indices of the group `g` of a grid `[YB, GX, MB]`: the block, the column of tiles, the row in the block. -/
theorem Internal.axisIndex_block (YB GX MB g : Nat) :
    axisIndex [YB, GX, MB] g 3 0 = g / (GX * MB) ∧ axisIndex [YB, GX, MB] g 3 1 = g / MB % GX
      ∧ axisIndex [YB, GX, MB] g 3 2 = g % MB := by
  refine ⟨?_, ?_, ?_⟩ <;> simp [axisIndex, axisStride, List.range', Nat.mul_comm]

omit [ROps R] [SmallTensorOps R Rt] in
/-- **Two groups of a grid `[YB, GX, MB]` with the same tile are the same group.** -/
theorem Internal.block_inj (YB GX MB g g' : Nat) (hg : g < axesSize [YB, GX, MB]) (hg' : g' < axesSize [YB, GX, MB])
    (hr : blockRow [YB, GX, MB] g = blockRow [YB, GX, MB] g')
    (hc : axisIndex [YB, GX, MB] g 3 1 = axisIndex [YB, GX, MB] g' 3 1) : g = g' := by
  obtain ⟨a0, a1, a2⟩ := Internal.axisIndex_block YB GX MB g
  obtain ⟨b0, b1, b2⟩ := Internal.axisIndex_block YB GX MB g'
  simp only [blockRow, a0, a2, b0, b2, List.getD_cons_succ, List.getD_cons_zero] at hr
  rw [a1, b1] at hc
  have hMB : 0 < MB := by
    rcases Nat.eq_zero_or_pos MB with h | h
    · subst h; simp [axesSize] at hg
    · exact h
  have key : ∀ q r : Nat, r < MB → (q * MB + r) / MB = q ∧ (q * MB + r) % MB = r := fun q r h =>
    ⟨by rw [Nat.add_comm, Nat.add_mul_div_right _ _ hMB, Nat.div_eq_of_lt h, Nat.zero_add],
     by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h]⟩
  have hq : g / (GX * MB) = g' / (GX * MB) := by
    have this : (g / (GX * MB) * MB + g % MB) / MB = (g' / (GX * MB) * MB + g' % MB) / MB := by rw [hr]
    rwa [(key _ _ (Nat.mod_lt g hMB)).1, (key _ _ (Nat.mod_lt g' hMB)).1] at this
  have hm : g % MB = g' % MB := by
    have this : (g / (GX * MB) * MB + g % MB) % MB = (g' / (GX * MB) * MB + g' % MB) % MB := by rw [hr]
    rwa [(key _ _ (Nat.mod_lt g hMB)).2, (key _ _ (Nat.mod_lt g' hMB)).2] at this
  have hd : ∀ x : Nat, x / MB = x / (GX * MB) * GX + x / MB % GX := fun x => by
    rw [Nat.mul_comm GX MB, ← Nat.div_div_eq_div_mul]
    exact (Nat.div_add_mod' (x / MB) GX).symm
  rw [← Nat.div_add_mod' g MB, ← Nat.div_add_mod' g' MB, hd g, hd g', hq, hc, hm]

/-- **The launch of `gemmTileCP` is independent** over a grid `[YB, GX, MB]`, for every size of tile, extents and
inputs, and output size: the groups are distinct tiles (`Internal.block_inj`), whose positions are those of
`gemmTileC`. -/
theorem Internal.tileCP_independent (tm tn I J K YB GX MB : Nat) (alpha : R) (A Bp : BufView R .real) (m : Nat) :
    (gemmTileCP tm tn).Independent (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ()))
      [YB, GX, MB] m := by
  refine Kernel.Lemmas.independent_of
    (fun g _ => raceFree_of_allSteps _ _ _ _ _ _ (Internal.tileCP_stepsSafe tm tn I J K _ alpha A Bp g) () _) ?_
  · rw [Internal.outStores_tileCP]
    unfold tileCPStores
    rw [NumLean.KernelLang.Lemmas.flatMap_flatMap_product, NumLean.KernelLang.Lemmas.flatMap_flatMap_product]
    refine Stores.Lemmas.independent_flatMap_ite _
      ((List.nodup_range.product (List.nodup_finRange _)).product (List.nodup_finRange _)) _ _ _ ?_
    intro p hp q hq hcp hcq hd
    obtain ⟨⟨g, a⟩, b⟩ := p
    obtain ⟨⟨g', a'⟩, b'⟩ := q
    have hgl := List.mem_range.mp (List.mem_product.mp (List.mem_product.mp hp).1).1
    have hgl' := List.mem_range.mp (List.mem_product.mp (List.mem_product.mp hq).1).1
    simp only at hcp hcq hd
    obtain ⟨hr1, -⟩ := Internal.start_le I tm (blockRow [YB, GX, MB] g)
    obtain ⟨hr1', -⟩ := Internal.start_le I tm (blockRow [YB, GX, MB] g')
    obtain ⟨hc1, hc2⟩ := Internal.start_le J tn (axisIndex [YB, GX, MB] g 3 1)
    obtain ⟨hc1', hc2'⟩ := Internal.start_le J tn (axisIndex [YB, GX, MB] g' 3 1)
    have ha := a.isLt
    have ha' := a'.isLt
    have hb := b.isLt
    have hb' := b'.isLt
    obtain ⟨hrow, hcol⟩ := Internal.pos_inj_int
      (c := Gemm.tileStart J tn (axisIndex [YB, GX, MB] g 3 1) + (b.val : Int))
      (c' := Gemm.tileStart J tn (axisIndex [YB, GX, MB] g' 3 1) + (b'.val : Int))
      (by have := Int.mul_nonneg (Int.natCast_nonneg (axisIndex [YB, GX, MB] g 3 1)) (Int.natCast_nonneg tn); omega)
      (by omega)
      (by have := Int.mul_nonneg (Int.natCast_nonneg (axisIndex [YB, GX, MB] g' 3 1)) (Int.natCast_nonneg tn); omega)
      (by omega) hd
    have hgy : blockRow [YB, GX, MB] g = blockRow [YB, GX, MB] g' :=
      Internal.tile_unique (t := tm) hcp.1 (by omega) (hrow ▸ hcq.1) (by omega)
    have hgx : axisIndex [YB, GX, MB] g 3 1 = axisIndex [YB, GX, MB] g' 3 1 :=
      Internal.tile_unique (t := tn) hcp.2 (by omega) (hcol ▸ hcq.2) (by omega)
    rw [hgy] at hrow
    rw [hgx] at hcol
    have hgg : g = g' := Internal.block_inj YB GX MB g g' hgl hgl' hgy hgx
    subst hgg
    have haa : a = a' := Fin.ext (by omega)
    have hbb : b = b' := Fin.ext (by omega)
    rw [haa, hbb]

omit [ROps R] [SmallTensorOps R Rt] in
/-- **The group of the tile `(gy, gx)`** in a grid `[YB, GX, MB]` that covers the rows of tiles (`GY ≤ YB MB`):
`gy / MB` the block, `gy mod MB` the row in it. -/
theorem Internal.block_of (YB GX MB gy gx : Nat) (hMB : 0 < MB) (hgy : gy < YB * MB) (hgx : gx < GX) :
    gy / MB * (GX * MB) + gx * MB + gy % MB < axesSize [YB, GX, MB]
      ∧ blockRow [YB, GX, MB] (gy / MB * (GX * MB) + gx * MB + gy % MB) = gy
      ∧ axisIndex [YB, GX, MB] (gy / MB * (GX * MB) + gx * MB + gy % MB) 3 1 = gx := by
  obtain ⟨a0, a1, a2⟩ := Internal.axisIndex_block YB GX MB (gy / MB * (GX * MB) + gx * MB + gy % MB)
  have hm := Nat.mod_lt gy hMB
  have hb : gy / MB < YB := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hgy)
  have hin : gx * MB + gy % MB < GX * MB := by
    have := Nat.mul_le_mul_right MB (show gx + 1 ≤ GX by omega)
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  have e0 : (gy / MB * (GX * MB) + gx * MB + gy % MB) / (GX * MB) = gy / MB := by
    rw [Nat.add_assoc, Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hin, Nat.add_zero]
  have e2 : (gy / MB * (GX * MB) + gx * MB + gy % MB) % MB = gy % MB := by
    rw [Nat.add_mod, show gy / MB * (GX * MB) + gx * MB = (gy / MB * GX + gx) * MB by ring, Nat.mul_mod_left,
      Nat.zero_add, Nat.mod_mod]
    all_goals simp
  have e1 : (gy / MB * (GX * MB) + gx * MB + gy % MB) / MB % GX = gx := by
    rw [show gy / MB * (GX * MB) + gx * MB + gy % MB = gy % MB + (gy / MB * GX + gx) * MB by ring,
      Nat.add_mul_div_right _ _ hMB, Nat.div_eq_of_lt hm, Nat.zero_add, Nat.mul_add_mod_of_lt hgx]
  refine ⟨?_, ?_, ?_⟩
  · show _ < YB * (GX * MB)
    have := Nat.mul_le_mul_right (GX * MB) (show gy / MB + 1 ≤ YB by omega)
    rw [Nat.add_mul, Nat.one_mul] at this
    omega
  · simp only [blockRow, a0, a2, e0, e2, List.getD_cons_succ, List.getD_cons_zero]
    exact Nat.div_add_mod' gy MB
  · rw [a1, e1]

/-- **The launch of `gemmTileCP` stores every entry of the product**: for `0 < tm ≤ I`, `0 < tn ≤ J` and a grid
`[YB, ⌈J / tn⌉, MB]` whose blocks cover the rows of tiles (`0 < MB`, `⌈I / tm⌉ ≤ YB MB`), the store of `alpha` times
the fused fold of the terms of the entry `(i, j)`, at `i * J + j`, the term `k` read from the panel of the tile
column `j / tn` at its column `j - start`. -/
theorem Internal.tileCP_store_mem (tm tn I J K YB MB : Nat) (htm : 0 < tm) (htn : 0 < tn) (hI : tm ≤ I)
    (hJ : tn ≤ J) (hMB : 0 < MB) (hcov : (I + tm - 1) / tm ≤ YB * MB)
    (alpha : R) (A Bp : BufView R .real) (i j : Nat) (hi : i < I) (hj : j < J) :
    ((((i * J + j : Nat)) : Int), alpha * Update.fmaSum (fun k => A.read (((i * K + k : Nat) : Int)))
        (fun k => Bp.read ((((j / tn : Nat) : Int) * (K : Int) + (k : Int)) * (tn : Int)
          + ((j - min (j / tn * tn) (J - tn) : Nat) : Int))) K)
      ∈ (gemmTileCP tm tn).outStores (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ()))
          [YB, (J + tn - 1) / tn, MB] 0 := by
  obtain ⟨hr1, hr2, hr3⟩ := Gemm.Internal.tile_of I tm i htm hI hi
  obtain ⟨hc1, hc2, hc3⟩ := Gemm.Internal.tile_of J tn j htn hJ hj
  obtain ⟨hg, hrow, hcol⟩ := Internal.block_of YB ((J + tn - 1) / tn) MB (i / tm) (j / tn) hMB (by omega) hc3
  rw [Internal.outStores_tileCP]
  refine List.mem_flatMap.mpr ⟨_, List.mem_range.mpr hg, ?_⟩
  rw [hrow, hcol]
  unfold tileCPStores
  refine List.mem_flatMap.mpr ⟨⟨i - min (i / tm * tm) (I - tm), hr2⟩, List.mem_finRange _, ?_⟩
  refine List.mem_flatMap.mpr ⟨⟨j - min (j / tn * tn) (J - tn), hc2⟩, List.mem_finRange _, ?_⟩
  rw [Gemm.Internal.tileStart_eq I tm _ hI, Gemm.Internal.tileStart_eq J tn _ hJ]
  have ei : ((min (i / tm * tm) (I - tm) : Nat) : Int) + ((i - min (i / tm * tm) (I - tm) : Nat) : Int) = (i : Int) := by
    omega
  have ej : ((min (j / tn * tn) (J - tn) : Nat) : Int) + ((j - min (j / tn * tn) (J - tn) : Nat) : Int) = (j : Int) := by
    omega
  have hgi : ((i / tm : Nat) : Int) * (tm : Int) ≤ (i : Int) := by exact_mod_cast Nat.div_mul_le_self i tm
  have hgj : ((j / tn : Nat) : Int) * (tn : Int) ≤ (j : Int) := by exact_mod_cast Nat.div_mul_le_self j tn
  dsimp only
  rw [ei, ej]
  simp only [hgi, hgj, and_self, ↓reduceIte, List.mem_singleton, Nat.cast_add, Nat.cast_mul]

end Gemm

/-- The fused fold depends on its terms below the count only (as `Ops.Internal.fmaSum_congr`, which `Ops/` proves
over this file). -/
theorem Gemm.Internal.fmaSum_congr {f g f' g' : Nat → R} : ∀ (n : Nat), (∀ k, k < n → f k = f' k ∧ g k = g' k) →
    Update.fmaSum f g n = Update.fmaSum f' g' n
  | 0, _ => rfl
  | n + 1, h => by
    show ROps.fma (f n) (g n) (Update.fmaSum f g n) = ROps.fma (f' n) (g' n) (Update.fmaSum f' g' n)
    rw [(h n (by omega)).1, (h n (by omega)).2, Gemm.Internal.fmaSum_congr n fun k hk => h k (by omega)]

namespace Gemm

/-! ### The panels: `gemmPackB` -/

omit [ROps R] [SmallTensorOps R Rt] in
/-- The smaller of two integers, written with either comparison (for any decision procedures). -/
theorem Internal.ite_lt_swap (x y : Int) [d1 : Decidable (x < y)] [d2 : Decidable (y < x)] :
    @ite Int (x < y) d1 x y = @ite Int (y < x) d2 y x := by
  by_cases h : x < y
  · rw [ite_eq_left h, ite_eq_right (by omega)]
  · by_cases h' : y < x
    · rw [ite_eq_right h, ite_eq_left h']
    · rw [ite_eq_right h, ite_eq_right h']; omega

/-- The private variables of the work item of `gemmPackB`: `(col0, ty, tx)`. -/
abbrev PackPriv : List Ty := Ty.int :: counters 2

/-- **The stores of the step of `gemmPackB`**, for the work item of the group `g` of a grid of `GK x GX` groups:
the stores of its row and column of tiles (`Gemm.packStores`), whatever its private variables hold before. -/
theorem Internal.pack_step_writes (tn J K GK GX g : Nat) (B : BufView R .real) (sh : Bufs R []) (lid : Nat)
    (ρ : Env R PackPriv) :
    Write.toOuts (S := packSig)
        ((gemmPackB.step0 tn).writes (wctx [GK, GX] ((J : Int), ((K : Int), ())) (B, ()) g () sh lid) ρ)
      = (packStores tn J K B (axisIndex [GK, GX] g 2 0) (axisIndex [GK, GX] g 2 1)).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  simp only [gemmPackB.step0, Stmt.writes, Stmt.eval, List.nil_append]
  rw [Stmt.Lemmas.writes_seqOf_ofFn_store]
  simp only [Write.toOuts, List.filterMap_map, packStores, List.map_map]
  rw [← List.filterMap_eq_map]
  refine List.filterMap_congr fun n _ => ?_
  simp [Var.split, Expr.eval, Env.get, Env.set, Bufs.get, IBin.eval, wctx, Env.append, Bufs.append, Expr.loadN]
  congr 3
  unfold Gemm.tileStart
  exact Internal.ite_lt_swap _ _

/-- **What a group of `gemmPackB` stores**, in every model and for every grid of `GK x GX` groups: the stores of
the row `g / GX` and the column of tiles `g mod GX`. -/
theorem Internal.evalGroup_packB (tn J K GK GX : Nat) (B : BufView R .real) (g : Nat) :
    (gemmPackB tn).evalGroup (R := R) ((J : Int), ((K : Int), ())) (B, ()) [GK, GX] g
      = (packStores tn J K B (axisIndex [GK, GX] g 2 0) (axisIndex [GK, GX] g 2 1)).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.lsize
  simp only [gemmPackB, out_eval_letMut, eval_seq, eval_skip]
  rw [out_eval_step]
  refine (List.nil_append _).trans ?_
  exact (Internal.flatMap_finRange_one _).trans (Internal.pack_step_writes tn J K GK GX g B _ 0 _)

/-- **The stores of a launch of `gemmPackB`** over a grid of `GK x GX` groups. -/
theorem Internal.outStores_packB (tn J K GK GX : Nat) (B : BufView R .real) :
    (gemmPackB tn).outStores (R := R) ((J : Int), ((K : Int), ())) (B, ()) [GK, GX] 0
      = (List.range (GK * GX)).flatMap fun g =>
          packStores tn J K B (axisIndex [GK, GX] g 2 0) (axisIndex [GK, GX] g 2 1) := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  show List.flatMap _ (List.range (GK * GX)) = _
  refine List.flatMap_congr fun g _ => ?_
  rw [Internal.evalGroup_packB]
  show List.flatMap (Write.scalarsAt (R := R) (outs := [Ty.real]) 0) (List.map _ _) = _
  rw [List.flatMap_map]
  simp [Write.scalarsAt, Var.idx]

/-- The step of `gemmPackB` is safe: it stores to no shared array (there is none). -/
theorem Internal.packB_stepsSafe (tn J K GK GX : Nat) (B : BufView R .real) (g : Nat) :
    (gemmPackB tn).body.AllSteps
      (fun s => Stmt.StepSafe (R := R) 1 [GK, GX] ((J : Int), ((K : Int), ())) (B, ()) g s) := by
  rw [gemmPackB.body_eq]
  simp only [Prog.AllSteps]
  exact ⟨stepSafe_of_noShared _ _ _ _ _ _
    (sharedStores_eq_nil _ (List.all_eq_true.mpr fun x _ => by show (!decide (x < 0)) = true; simp)), trivial⟩

/-- **The launch of `gemmPackB` is independent** over the grid `[K, GX]`, for every size of panel, extents and
input: the group `(k, gx)` and the column `n < tn` of the panel give the position `(gx K + k) tn + n`, and these
are different for different `(k, gx, n)`. -/
theorem Internal.packB_independent (tn J K GX : Nat) (B : BufView R .real) (m : Nat) :
    (gemmPackB tn).Independent (R := R) ((J : Int), ((K : Int), ())) (B, ()) [K, GX] m := by
  refine Kernel.Lemmas.independent_of
    (fun g _ => raceFree_of_allSteps _ _ _ _ _ _ (Internal.packB_stepsSafe tn J K K GX B g) () _) ?_
  rw [Internal.outStores_packB]
  unfold packStores
  have hpos : ∀ g : Nat, axisIndex [K, GX] g 2 0 = g / GX ∧ axisIndex [K, GX] g 2 1 = g % GX :=
    Internal.axisIndex_tileC K GX
  simp only [List.map_eq_flatMap]
  rw [NumLean.KernelLang.Lemmas.flatMap_flatMap_product]
  refine Stores.Lemmas.independent_flatMap _ _ (List.nodup_range.product (List.nodup_finRange _))
    (fun p _ => by
      unfold Stores.Independent
      exact List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) (by simp)) (fun p hp q hq a ha b hb _ hab => ?_)
  obtain ⟨g, n⟩ := p
  obtain ⟨g', n'⟩ := q
  rw [List.mem_singleton.mp ha, List.mem_singleton.mp hb] at hab
  have hg := List.mem_range.mp (List.mem_product.mp hp).1
  have hg' := List.mem_range.mp (List.mem_product.mp hq).1
  simp only at hab
  rw [(hpos g).1, (hpos g).2, (hpos g').1, (hpos g').2] at hab
  have hn := n.isLt
  have hn' := n'.isLt
  have hk : g / GX < K := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hg)
  have hk' : g' / GX < K := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hg')
  -- the column of the panel, then the row and the column of tiles
  obtain ⟨h1, h2⟩ := Internal.pos_inj_int (J := tn) (Int.natCast_nonneg _) (by exact_mod_cast hn)
    (Int.natCast_nonneg _) (by exact_mod_cast hn') hab
  obtain ⟨h3, h4⟩ := Internal.pos_inj_int (J := K) (Int.natCast_nonneg _) (by exact_mod_cast hk)
    (Int.natCast_nonneg _) (by exact_mod_cast hk') h1
  have e1 : g / GX = g' / GX := by exact_mod_cast h4
  have e2 : g % GX = g' % GX := by exact_mod_cast h3
  have hgg : g = g' := by rw [← Nat.div_add_mod g GX, ← Nat.div_add_mod g' GX, e1, e2]
  have hnn : n = n' := Fin.ext (by exact_mod_cast h2)
  rw [hgg, hnn]

/-- **The launch of `gemmPackB` stores every scalar of the panels that `gemmTileCP` reads**: for a column `j < J`
(with `0 < tn ≤ J`) and `k < K`, the entry `B[k, j]` at `((j / tn) K + k) tn + (j - start)`. -/
theorem Internal.packB_store_mem (tn J K : Nat) (htn : 0 < tn) (hJ : tn ≤ J) (B : BufView R .real) (j k : Nat)
    (hj : j < J) (hk : k < K) :
    ((((j / tn * K + k) * tn + (j - min (j / tn * tn) (J - tn)) : Nat) : Int), B.read (((k * J + j : Nat) : Int)))
      ∈ (gemmPackB tn).outStores (R := R) ((J : Int), ((K : Int), ())) (B, ()) [K, (J + tn - 1) / tn] 0 := by
  obtain ⟨hc1, hc2, hc3⟩ := Gemm.Internal.tile_of J tn j htn hJ hj
  rw [Internal.outStores_packB]
  refine List.mem_flatMap.mpr ⟨k * ((J + tn - 1) / tn) + j / tn,
    List.mem_range.mpr (Nat.mul_add_lt_mul_of_lt_of_lt_right hk hc3), ?_⟩
  rw [(Gemm.Internal.axisIndex_pair _ _ k (j / tn) hc3).1, (Gemm.Internal.axisIndex_pair _ _ k (j / tn) hc3).2]
  unfold packStores
  refine List.mem_map.mpr ⟨⟨j - min (j / tn * tn) (J - tn), hc2⟩, List.mem_finRange _, ?_⟩
  rw [Gemm.Internal.tileStart_eq J tn _ hJ]
  have ej : ((min (j / tn * tn) (J - tn) : Nat) : Int) + ((j - min (j / tn * tn) (J - tn) : Nat) : Int) = (j : Int) := by
    omega
  simp only [ej, Prod.mk.injEq]
  constructor
  · push_cast; ring
  · congr 1

end Gemm

end NumLean.KernelLang
