/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.ElemSplit
public import NumLean.Kernel.IR.Internal.ElemKernel
public import NumLean.Kernel.IR.MatrixLemmas

/-!
# The kernel of a per-element kernel with several outputs stores the components of its elements

The proof of `ElemKernel.Lemmas.evalGroup_toKernelSplit` (`IR/ElemSplitLemmas.lean`), with
`Var.Internal.idx_ofReplicate`, `Var.Internal.idx_inr` and `ElemKernel.Internal.splitMap_agree`: the group `g` of
`k.toKernelSplit` issues `k.splitStores params bufs gdims g`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {m : Nat}

/-- The variable `c` of `m` in front has the index `c`. -/
theorem Var.Internal.idx_ofReplicate {τ : Ty} (Γ : List Ty) : ∀ (m : Nat) (c : Fin m),
    (Var.ofReplicate (τ := τ) Γ m c).idx = c.val
  | _ + 1, ⟨0, _⟩ => rfl
  | m + 1, ⟨c + 1, h⟩ => by
    simp only [Var.ofReplicate, Var.idx]
    rw [Var.Internal.idx_ofReplicate Γ m ⟨c, Nat.lt_of_succ_lt_succ h⟩]

/-- A variable of the second of two lists has its index shifted by the length of the first. -/
theorem Var.Internal.idx_inr : ∀ (Γ : List Ty) {Δ : List Ty} {τ : Ty} (v : Var Δ τ),
    (Var.inr Γ v).idx = Γ.length + v.idx
  | [], _, _, v => by simp [Var.inr]
  | _ :: Γ, _, _, v => by
    simp only [Var.inr, Var.idx, List.length_cons, Var.Internal.idx_inr Γ v]
    omega

/-- The context of the one step of `k.toKernelSplit`, with the element as its private variable, agrees with the
context of the body of `k`. -/
theorem ElemKernel.Internal.splitMap_agree (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (g lid : Nat) (δ : Env R [.vec m]) :
    k.splitMap.Agree (R := R) { params := params, bufs := bufs, gid := g, odims := gdims }
      (stepCtx (S := k.splitSig) (shared := []) (d := 0) gdims params bufs g () () lid) δ :=
  { param := fun _ => rfl, buf := fun _ => rfl, gid := rfl, gaxis := fun _ _ => rfl, odim := fun _ => rfl }

/-- The stores of the components of the element `v`, at the position `g`. -/
theorem ElemKernel.Internal.writes_splitStoresStmt (k : ElemKernel (.vec m)) (c : Ctx R (stepSig k.splitSig [] 0))
    (v : SmallTensor R h(m)) :
    k.splitStoresStmt.writes c (v, ()) = (List.finRange m).map fun j =>
      ({ τ := .real, target := Var.ofReplicate k.sig.outs m j, idx := (c.gid : Int), val := v[j] } :
        Write R (stepSig k.splitSig [] 0).outs) := by
  unfold ElemKernel.splitStoresStmt
  rw [Stmt.Lemmas.writes_seqOf_ofFn c _ _ (fun _ => rfl), List.map_eq_flatMap]
  refine List.flatMap_congr fun j _ => ?_
  simp only [Stmt.writes, Expr.eval, Env.get, Expr.Lemmas.vcomp_vec]

/-- What the one step of the work item stores, in every context of a step of the group `g`. -/
theorem ElemKernel.Internal.writes_splitStep (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (g lid : Nat) :
    k.splitStep.writes (stepCtx (S := k.splitSig) (shared := []) (d := 0) gdims params bufs g () () lid) ()
      = k.splitStores params bufs gdims g := by
  let c := stepCtx (S := k.splitSig) (shared := []) (d := 0) gdims params bufs g () () lid
  let z : Env R [.vec m] := ((Expr.zeroOf (.vec m) : Expr (stepSig k.splitSig [] 0) [] _).eval c (), ())
  have ha := ElemKernel.Internal.splitMap_agree k params bufs gdims g lid z
  show (k.body.toAssign k.splitMap .here).writes c z ++
    k.splitStoresStmt.writes c ((k.body.toAssign k.splitMap .here).eval c z) = _
  rw [Body.Lemmas.writes_toAssign_nil ha, Body.Lemmas.eval_toAssign_nil ha]
  show _ ++ k.splitStoresStmt.writes c (k.evalAt params bufs g gdims, ()) = _
  rw [ElemKernel.Internal.writes_splitStoresStmt]
  rfl

/-- **What a group of the kernel with several outputs stores** (`ElemKernel.Lemmas.evalGroup_toKernelSplit`). -/
theorem ElemKernel.Internal.evalGroup_toKernelSplit (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (g : Nat) :
    k.toKernelSplit.evalGroup params bufs gdims g = k.splitStores params bufs gdims g := by
  show (([] : List (Write R k.splitSig.outs)) ++ (List.finRange 1).flatMap fun lid : Fin 1 =>
      Write.toOuts (S := k.splitSig) (shared := [])
        (Vector.ofFn fun lid : Fin 1 => k.splitStep.writes
          (stepCtx (S := k.splitSig) (shared := []) (d := 0) gdims params bufs g () () lid.val) ())[lid]) = _
  simp only [List.nil_append, List.finRange_succ, List.finRange_zero, List.map_nil, List.flatMap_cons,
    List.flatMap_nil, List.append_nil, Write.Internal.toOuts_nil_shared, Fin.getElem_fin, Vector.getElem_ofFn]
  exact ElemKernel.Internal.writes_splitStep k params bufs gdims g 0

end NumLean.KernelLang
