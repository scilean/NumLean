module

public import NumLean.Kernel.Lib.Gemm.TileCP
public import NumLean.Kernel.Lib.Internal.Gemm.TileC

/-!
# The tiles on packed panels of `B`: the proofs

The proofs about `gemmPackB` and `gemmTileCP` (`Lib/Gemm/TileCP.lean`), in the namespace `Gemm.Internal`;
`Lib/Gemm/TileCPLemmas.lean` states the ones to use. `gemmTileCP` is `gemmTileC` with the loads of `B` replaced by
loads of its panels, so its step has the private variables, the signature and the stores of `gemmTileC`
(`Gemm.tileCPut`, `Gemm.Internal.tileCPut_writes` of `Lib/Internal/Gemm/TileC.lean` serve both); only the loop
differs:

* `tileCPLoop_eval`: the loop issues no store and adds one fused term to every sum, the term `k` of the column `n`
  read at `(gx K + k) tn + n` of the panels;
* `tileCP_step_writes`, `evalGroup_tileCP`, `outStores_tileCP`: what the step, a group and a launch store
  (`Gemm.tileCPStores`);
* `tileCP_independent`: the launch is independent (the positions are those of `gemmTileC`);
* `tileCP_store_mem`: every entry of the product is stored, with its terms read from the panels.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor
open NumLean.KernelLang.Prog.Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

namespace Gemm

/-- The loop over `k` of `gemmTileCP`: every sum takes its term, from the panels. -/
def tileCPLoop (tm tn : Nat) : Stmt TileCStep (TileCPriv tm tn) :=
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
                    (Expr.ibin IBin.add (Expr.ibin IBin.mul (Expr.gaxis 2 0) (Expr.param Var.here.there.there.there))
                      (Expr.var Var.here))
                    (Expr.litInt (tn : Int)))
                  (Expr.litInt ((n.val : Nat) : Int))],
            (Expr.var Var.here.there).matGet m.val n.val, PUnit.unit)))

/-- The step of `gemmTileCP` is the start of the tile, the sums from zero, the loop and the stores of `gemmTileC`. -/
theorem Internal.tileCP_step0_eq (tm tn : Nat) :
    gemmTileCP.step0 tm tn
      = (Stmt.assign Var.here.there.there
          (Expr.ibin IBin.min (Expr.ibin IBin.sub (Expr.param Var.here.there) (Expr.litInt (tm : Int)))
            (Expr.ibin IBin.mul (Expr.gaxis 2 1) (Expr.litInt (tm : Int))))).seq
        ((Stmt.assign Var.here.there
            (Expr.ibin IBin.min (Expr.ibin IBin.sub (Expr.param Var.here.there.there) (Expr.litInt (tn : Int)))
              (Expr.ibin IBin.mul (Expr.gaxis 2 0) (Expr.litInt (tn : Int))))).seq
          ((Stmt.assign Var.here (Expr.ofFn2 fun _m _n => Expr.litNat 0)).seq
            ((tileCPLoop tm tn).seq (tileCPut tm tn)))) := rfl

/-- **The loop of `gemmTileCP`** adds, for every `k` below `K` in order, one fused term to every sum, the term of
the column `b` read from the panels at `(gx K + k) tn + b`; the starts of the tile are not changed. -/
theorem Internal.tileCPLoop_eval (tm tn I J K GX GY g : Nat) (alpha : R) (A Bp : BufView R .real) (sh : Bufs R [])
    (lid : Nat) (acc0 : SmallTensor R h(tm, tn)) (c0 r0 : Int) (tl : Env R (counters 2)) :
    (tileCPLoop tm tn).eval
        (wctx [GX, GY] ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid)
        (acc0, (c0, (r0, tl)))
      = (forLoop 0 K (fun i (acc : SmallTensor R h(tm, tn)) =>
            SmallTensor.ofFn2 fun (a : Fin tm) (b : Fin tn) =>
              ROps.fma (A.read ((r0 + (a.val : Int)) * (K : Int) + i))
                (Bp.read ((((axisIndex [GX, GY] g 2 0 : Nat) : Int) * (K : Int) + i) * (tn : Int) + (b.val : Int)))
                acc[(a, b)]) acc0, (c0, (r0, tl))) := by
  simp only [tileCPLoop, Stmt.eval, Expr.eval, Env.get, Env.set, Bufs.get, IBin.eval, Expr.loadN,
    Prim.Lemmas.eval_call, EArgs.eval, Lib.fma, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
    NumLean.KernelLang.Expr.Lemmas.eval_matGet, wctx, Env.append, Bufs.append]
  have key := NumLean.KernelLang.Lemmas.forLoop_fold_fst_dep 0 ((K : Int) - 0).toNat
    (fun (ρ : Int × Int × Env R (counters 2)) i (acc : SmallTensor R h(tm, tn)) =>
      SmallTensor.ofFn2 fun (a : Fin tm) (b : Fin tn) =>
        ROps.fma (A.read ((ρ.2.1 + (a.val : Int)) * (K : Int) + i))
          (Bp.read ((((axisIndex [GX, GY] g 2 0 : Nat) : Int) * (K : Int) + i) * (tn : Int) + (b.val : Int)))
          acc[(a, b)])
    (acc0, (c0, (r0, tl)))
  refine key.trans ?_
  rw [Int.sub_zero, Int.toNat_natCast]

/-- **The stores of the step of `gemmTileCP`**, for the work item of the group `g` of a grid of `GX x GY` groups:
the stores of its tile (`Gemm.tileCPStores`), whatever its private variables hold before. -/
theorem Internal.tileCP_step_writes (tm tn I J K GX GY g : Nat) (alpha : R) (A Bp : BufView R .real)
    (sh : Bufs R []) (lid : Nat) (ρ : Env R (TileCPriv tm tn)) :
    Write.toOuts (S := tileCSig)
        ((gemmTileCP.step0 tm tn).writes
          (wctx [GX, GY] ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid) ρ)
      = (tileCPStores tm tn I J K alpha A Bp (axisIndex [GX, GY] g 2 1) (axisIndex [GX, GY] g 2 0)).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  rw [Internal.tileCP_step0_eq]
  have hw : ∀ ρ' : Env R (TileCPriv tm tn), (tileCPLoop tm tn).writes
      (wctx [GX, GY] ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid) ρ' = [] :=
    fun ρ' => Internal.writes_forRange_assign _ _ _ _ _ ρ'
  simp only [Stmt.writes, Stmt.eval, hw, List.nil_append, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2]
  show Write.toOuts (S := tileCSig) ((tileCPut tm tn).writes
    (wctx [GX, GY] ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid)
    ((tileCPLoop tm tn).eval
      (wctx [GX, GY] ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g () sh lid)
      (SmallTensor.ofFn2 (fun _ _ => (litNatVal 0 : R)),
        ((if ((axisIndex [GX, GY] g 2 0 : Nat) : Int) * (tn : Int) < (J : Int) - (tn : Int)
            then ((axisIndex [GX, GY] g 2 0 : Nat) : Int) * (tn : Int) else (J : Int) - (tn : Int)),
        ((if ((axisIndex [GX, GY] g 2 1 : Nat) : Int) * (tm : Int) < (I : Int) - (tm : Int)
            then ((axisIndex [GX, GY] g 2 1 : Nat) : Int) * (tm : Int) else (I : Int) - (tm : Int)), ρ.2.2.2))))) = _
  rw [Internal.start_swap, Internal.start_swap, Internal.tileCPLoop_eval, Internal.tileCPut_writes]
  unfold tileCPStores
  rw [List.map_flatMap]
  refine List.flatMap_congr fun m _ => ?_
  rw [List.map_flatMap]
  refine List.flatMap_congr fun n _ => ?_
  split
  · exact congrArg (fun x => [(⟨Var.here, _, alpha * x⟩ : Write R [.real])])
      (Gemm.Internal.forLoop_mat
        (fun a _ i => A.read ((Gemm.tileStart I tm (axisIndex [GX, GY] g 2 1) + (a.val : Int)) * (K : Int) + i))
        (fun _ b i => Bp.read ((((axisIndex [GX, GY] g 2 0 : Nat) : Int) * (K : Int) + i) * (tn : Int)
          + (b.val : Int)))
        K m n)
  · rfl

/-- **What a group of `gemmTileCP` stores**, in every model and for every grid of `GX x GY` groups: the stores of
its tile, `Gemm.tileCPStores` for the row `g mod GY` and the column `g / GY` of tiles. -/
theorem Internal.evalGroup_tileCP (tm tn I J K GX GY : Nat) (alpha : R) (A Bp : BufView R .real) (g : Nat) :
    (gemmTileCP tm tn).evalGroup (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) [GX, GY] g
      = (tileCPStores tm tn I J K alpha A Bp (axisIndex [GX, GY] g 2 1) (axisIndex [GX, GY] g 2 0)).map fun p =>
          ({ τ := .real, target := .here, idx := p.1, val := p.2 } : Write R [.real]) := by
  unfold Kernel.evalGroup Kernel.initState Kernel.lsize
  simp only [gemmTileCP, out_eval_letMut, eval_seq, eval_skip]
  rw [out_eval_step]
  refine (List.nil_append _).trans ?_
  exact (Internal.flatMap_finRange_one _).trans (Internal.tileCP_step_writes tm tn I J K GX GY g alpha A Bp _ 0 _)

/-- **The stores of a launch of `gemmTileCP`** to the product, over a grid of `GX x GY` groups: the stores of the
tiles, the group `g` being the tile in the row `g mod GY` and the column `g / GY` of tiles. -/
theorem Internal.outStores_tileCP (tm tn I J K GX GY : Nat) (alpha : R) (A Bp : BufView R .real) :
    (gemmTileCP tm tn).outStores (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) [GX, GY] 0
      = (List.range (GX * GY)).flatMap fun g =>
          tileCPStores tm tn I J K alpha A Bp (axisIndex [GX, GY] g 2 1) (axisIndex [GX, GY] g 2 0) := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  show List.flatMap _ (List.range (GX * GY)) = _
  refine List.flatMap_congr fun g _ => ?_
  rw [Internal.evalGroup_tileCP]
  show List.flatMap (Write.scalarsAt (R := R) (outs := [Ty.real]) 0) (List.map _ _) = _
  rw [List.flatMap_map]
  simp [Write.scalarsAt, Var.idx]

/-- The step of `gemmTileCP` is safe: it stores to no shared array (there is none). -/
theorem Internal.tileCP_stepsSafe (tm tn I J K GX GY : Nat) (alpha : R) (A Bp : BufView R .real) (g : Nat) :
    (gemmTileCP tm tn).body.AllSteps
      (fun s => Stmt.StepSafe (R := R) 1 [GX, GY]
        ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ())) g s) := by
  rw [gemmTileCP.body_eq]
  simp only [Prog.AllSteps]
  exact ⟨stepSafe_of_noShared _ _ _ _ _ _
    (sharedStores_eq_nil _ (List.all_eq_true.mpr fun x _ => by show (!decide (x < 0)) = true; simp)), trivial⟩

/-- **The launch of `gemmTileCP` is independent**, for every size of tile, extents, inputs, grid of groups and
output size: the positions are those of `gemmTileC` (`Internal.tileC_independent`). -/
theorem Internal.tileCP_independent (tm tn I J K GX GY : Nat) (alpha : R) (A Bp : BufView R .real) (m : Nat) :
    (gemmTileCP tm tn).Independent (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ()))
      [GX, GY] m := by
  refine Kernel.Lemmas.independent_of
    (fun g _ => raceFree_of_allSteps _ _ _ _ _ _ (Internal.tileCP_stepsSafe tm tn I J K GX GY alpha A Bp g) () _) ?_
  · rw [Internal.outStores_tileCP]
    unfold tileCPStores
    rw [NumLean.KernelLang.Lemmas.flatMap_flatMap_product, NumLean.KernelLang.Lemmas.flatMap_flatMap_product]
    refine Stores.Lemmas.independent_flatMap_ite _
      ((List.nodup_range.product (List.nodup_finRange _)).product (List.nodup_finRange _)) _ _ _ ?_
    intro p _ q _ hcp hcq hd
    obtain ⟨⟨g, a⟩, b⟩ := p
    obtain ⟨⟨g', a'⟩, b'⟩ := q
    simp only at hcp hcq hd
    obtain ⟨hr1, -⟩ := Internal.start_le I tm (axisIndex [GX, GY] g 2 1)
    obtain ⟨hr1', -⟩ := Internal.start_le I tm (axisIndex [GX, GY] g' 2 1)
    obtain ⟨hc1, hc2⟩ := Internal.start_le J tn (axisIndex [GX, GY] g 2 0)
    obtain ⟨hc1', hc2'⟩ := Internal.start_le J tn (axisIndex [GX, GY] g' 2 0)
    have ha := a.isLt
    have ha' := a'.isLt
    have hb := b.isLt
    have hb' := b'.isLt
    obtain ⟨hrow, hcol⟩ := Internal.pos_inj_int
      (c := Gemm.tileStart J tn (axisIndex [GX, GY] g 2 0) + (b.val : Int))
      (c' := Gemm.tileStart J tn (axisIndex [GX, GY] g' 2 0) + (b'.val : Int))
      (by have := Int.mul_nonneg (Int.natCast_nonneg (axisIndex [GX, GY] g 2 0)) (Int.natCast_nonneg tn); omega)
      (by omega)
      (by have := Int.mul_nonneg (Int.natCast_nonneg (axisIndex [GX, GY] g' 2 0)) (Int.natCast_nonneg tn); omega)
      (by omega) hd
    have hgy : axisIndex [GX, GY] g 2 1 = axisIndex [GX, GY] g' 2 1 :=
      Internal.tile_unique (t := tm) hcp.1 (by omega) (hrow ▸ hcq.1) (by omega)
    have hgx : axisIndex [GX, GY] g 2 0 = axisIndex [GX, GY] g' 2 0 :=
      Internal.tile_unique (t := tn) hcp.2 (by omega) (hcol ▸ hcq.2) (by omega)
    rw [hgy] at hrow
    rw [hgx] at hcol
    have hgg : g = g' := by
      rw [(Internal.axisIndex_tileC GX GY g).2, (Internal.axisIndex_tileC GX GY g').2] at hgy
      rw [(Internal.axisIndex_tileC GX GY g).1, (Internal.axisIndex_tileC GX GY g').1] at hgx
      rw [← Nat.div_add_mod g GY, ← Nat.div_add_mod g' GY, hgy, hgx]
    subst hgg
    have haa : a = a' := Fin.ext (by omega)
    have hbb : b = b' := Fin.ext (by omega)
    rw [haa, hbb]

/-- **The launch of `gemmTileCP` stores every entry of the product**: for `0 < tm ≤ I`, `0 < tn ≤ J` and the grid
of `⌈J / tn⌉ x ⌈I / tm⌉` groups, the store of `alpha` times the fused fold of the terms of the entry `(i, j)`, at
`i * J + j`, the term `k` read from the panel of the tile column `j / tn` at its column `j - start`. -/
theorem Internal.tileCP_store_mem (tm tn I J K : Nat) (htm : 0 < tm) (htn : 0 < tn) (hI : tm ≤ I) (hJ : tn ≤ J)
    (alpha : R) (A Bp : BufView R .real) (i j : Nat) (hi : i < I) (hj : j < J) :
    ((((i * J + j : Nat)) : Int), alpha * Update.fmaSum (fun k => A.read (((i * K + k : Nat) : Int)))
        (fun k => Bp.read ((((j / tn : Nat) : Int) * (K : Int) + (k : Int)) * (tn : Int)
          + ((j - min (j / tn * tn) (J - tn) : Nat) : Int))) K)
      ∈ (gemmTileCP tm tn).outStores (R := R) ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (Bp, ()))
          [(J + tn - 1) / tn, (I + tm - 1) / tm] 0 := by
  obtain ⟨hr1, hr2, hr3⟩ := Gemm.Internal.tile_of I tm i htm hI hi
  obtain ⟨hc1, hc2, hc3⟩ := Gemm.Internal.tile_of J tn j htn hJ hj
  rw [Internal.outStores_tileCP]
  refine List.mem_flatMap.mpr ⟨j / tn * ((I + tm - 1) / tm) + i / tm,
    List.mem_range.mpr (Nat.mul_add_lt_mul_of_lt_of_lt_right hc3 hr3), ?_⟩
  rw [(Gemm.Internal.axisIndex_pair _ _ (j / tn) (i / tm) hr3).1,
    (Gemm.Internal.axisIndex_pair _ _ (j / tn) (i / tm) hr3).2]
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
