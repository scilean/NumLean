/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Complex.Internal.Dense
public import NumLean.Kernel.Complex.Lib.Strip
public import NumLean.Kernel.Complex.PairLemmas
public import NumLean.Kernel.IR.EvalLemmas
public import NumLean.Kernel.IR.IndexLemmas
public import NumLean.Kernel.IR.KFunLemmas
public import NumLean.Kernel.IR.MatrixLemmas
public import NumLean.Kernel.Lib.Internal.Gemm.Entry
public import NumLean.Kernel.Lib.Internal.Reduce
public import NumLean.Kernel.Run.BuffersLemmas
public import NumLean.Kernel.Run.ElemKernelLemmas

/-!
# The complex products by strips: the proofs

The theorems about the kernels and the launches of `Complex/Lib/Strip.lean`, in the namespace `Cx.Internal`;
`Complex/Lib/StripLemmas.lean` lists the ones to use.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Cx.Internal

open Cx.Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The component `0` of a pair is its real part. -/
theorem vcomp_zero (v : SmallTensor R h(2)) : vcomp v 0 = Cx.re v := by
  unfold vcomp
  split
  · rfl
  · rename_i h
    exact absurd ⟨Int.le_refl 0, by decide⟩ h

/-- The component `1` of a pair is its imaginary part. -/
theorem vcomp_one (v : SmallTensor R h(2)) : vcomp v 1 = Cx.im v := by
  unfold vcomp
  split
  · rfl
  · rename_i h
    exact absurd ⟨by decide, by decide⟩ h

/-- The scalar `c` of `acc + a * b`, as the kernel `cgemmStrip` writes it: the scalar of `acc` plus the real or
the imaginary part of the product. -/
theorem getFlat_muladd (acc a b : SmallTensor R h(2)) (c : Fin 2) :
    SmallTensor.getFlat (Cx.muladd acc a b) c
      = RBin.add.eval (SmallTensor.getFlat acc c)
          (bif Cmp.eq.evalInt ((c.val : Nat) : Int) 0 then
            RBin.sub.eval (RBin.mul.eval (Cx.re a) (Cx.re b)) (RBin.mul.eval (Cx.im a) (Cx.im b))
          else RBin.add.eval (RBin.mul.eval (Cx.re a) (Cx.im b)) (RBin.mul.eval (Cx.im a) (Cx.re b))) := by
  match c with
  | ⟨0, _⟩ =>
    show Cx.re (Cx.muladd acc a b)
      = RBin.add.eval (Cx.re acc) (RBin.sub.eval (RBin.mul.eval (Cx.re a) (Cx.re b)) (RBin.mul.eval (Cx.im a) (Cx.im b)))
    simp only [Cx.muladd, Cx.add, Cx.mul, Cx.Lemmas.re_mk]
    rfl
  | ⟨1, _⟩ =>
    show Cx.im (Cx.muladd acc a b)
      = RBin.add.eval (Cx.im acc) (RBin.add.eval (RBin.mul.eval (Cx.re a) (Cx.im b)) (RBin.mul.eval (Cx.im a) (Cx.re b)))
    simp only [Cx.muladd, Cx.add, Cx.mul, Cx.Lemmas.im_mk]
    rfl
  | ⟨n + 2, h⟩ => exact absurd (show n + 2 < 2 from h) (by omega)

/-- One pass of the loop of `cgemmStrip` over the `tn` pairs of the strip, for the locals `ρ` of the work item
(the first column of the strip, the batch element, the strip, the row): the entry of `A` through `FA` (the
identity or the conjugate), the imaginary part of the entry of `B` through `bim` (the identity or the
negation). -/
def stripStep (tn : Nat) (K J : Int) (A B : BufView R (.vec 2)) (FA : SmallTensor R h(2) → SmallTensor R h(2))
    (bim : R → R) (ρ : Int × Int × Int × Int × Unit) (i : Int) (acc : SmallTensor R h(tn, 2)) :
    SmallTensor R h(tn, 2) :=
  SmallTensor.ofFn2 fun (a : Fin tn) (b : Fin 2) =>
    RBin.add.eval acc[(a, b)]
      (bif Cmp.eq.evalInt ((b.val : Nat) : Int) 0 then
        RBin.sub.eval
          (RBin.mul.eval (vcomp (FA (A.read (ρ.2.2.2.1 * K + i))) 0)
            (vcomp (B.read (ρ.2.1 * (K * J) + i * J + (ρ.1 + (a.val : Int)))) 0))
          (RBin.mul.eval (vcomp (FA (A.read (ρ.2.2.2.1 * K + i))) 1)
            (bim (vcomp (B.read (ρ.2.1 * (K * J) + i * J + (ρ.1 + (a.val : Int)))) 1)))
      else
        RBin.add.eval
          (RBin.mul.eval (vcomp (FA (A.read (ρ.2.2.2.1 * K + i))) 0)
            (bim (vcomp (B.read (ρ.2.1 * (K * J) + i * J + (ρ.1 + (a.val : Int)))) 1)))
          (RBin.mul.eval (vcomp (FA (A.read (ρ.2.2.2.1 * K + i))) 1)
            (vcomp (B.read (ρ.2.1 * (K * J) + i * J + (ρ.1 + (a.val : Int)))) 0)))

/-- **The loop of `cgemmStrip` computes, for every pair of the strip, the fold `Cx.mulSum`**: the scalar `c` of
the pair `n` after `N` passes is the scalar `c` of the unfused fold of the `N` products. -/
theorem forLoop_stripStep (tn : Nat) (K J : Int) (A B : BufView R (.vec 2))
    (FA FB : SmallTensor R h(2) → SmallTensor R h(2)) (bim : R → R) (h0 : ∀ b, Cx.re (FB b) = Cx.re b)
    (h1 : ∀ b, Cx.im (FB b) = bim (Cx.im b)) (ρ : Int × Int × Int × Int × Unit) (N : Nat) (n : Fin tn)
    (c : Fin 2) :
    (forLoop 0 N (stripStep tn K J A B FA bim ρ) (SmallTensor.ofFn2 fun _ _ => (0 : R)))[(n, c)]
      = SmallTensor.getFlat (Cx.mulSum (fun k => FA (A.read (ρ.2.2.2.1 * K + (k : Int))))
          (fun k => FB (B.read (ρ.2.1 * (K * J) + (k : Int) * J + (ρ.1 + (n.val : Int))))) N) c := by
  induction N with
  | zero =>
    show (SmallTensor.ofFn2 fun _ _ => (0 : R))[(n, c)] = _
    refine (SmallTensor.Lemmas.getElem_ofFn2 _ n.val c.val n.isLt c.isLt).trans ?_
    exact (KernelLang.Lemmas.getFlat_zero (s := h(2)) c).symm
  | succ N ih =>
    rw [NumLean.KernelLang.Lemmas.forLoop_succ, Int.zero_add]
    refine (SmallTensor.Lemmas.getElem_ofFn2 _ n.val c.val n.isLt c.isLt).trans ?_
    show _ = SmallTensor.getFlat (Cx.muladd _ _ _) c
    rw [getFlat_muladd, ← ih, h0, h1]
    simp only [vcomp_zero, vcomp_one]

omit [ROps R] [SmallTensorOps R Rt] in
/-- The start of a strip, as the kernels write it (the bound by the extent first). -/
theorem start_eq_ite (ext t a : Nat) :
    (if (a : Int) * (t : Int) < (ext : Int) - (t : Int) then (a : Int) * (t : Int) else (ext : Int) - (t : Int))
      = Gemm.tileStart ext t a := by
  unfold Gemm.tileStart
  split <;> split <;> omega

/-- The imaginary part of a conjugate, as the kernels write it. -/
theorem im_conj_neg (b : SmallTensor R h(2)) : Cx.im (Cx.conj b) = RUn.neg.eval (Cx.im b) := by
  unfold Cx.conj
  rw [Cx.Lemmas.im_mk]
  rfl

/-- **What a work item of `cgemmStrip` computes**: the scalar `c` of the pair `n` of its strip is the scalar `c`
of the fold of the `K` terms `op(A[r, k]) * op(B[b, k, col0 + n])` in the order of `k` (`Cx.mulSum`), where `r`
and the strip `gx` are the indices of the work item on the two axes of the launch, `b = r / I` and `col0` is the
first column of the strip (`Gemm.tileStart J tn gx`). -/
theorem cgemmStrip_evalAt_get (conjA conjB : Bool) (tn : Nat) (I J K : Nat) (A B : BufView R (.vec 2)) (g : Nat)
    (odims : List Nat) (n : Fin tn) (c : Fin 2) :
    ((cgemmStrip conjA conjB tn).evalAt (R := R) ((I : Int), ((J : Int), ((K : Int), ()))) (A, (B, ())) g odims)[(n, c)]
      = SmallTensor.getFlat (Cx.mulSum
          (fun k => Cx.conjIf conjA (A.read (((axisIndex odims g 2 0 : Nat) : Int) * (K : Int) + (k : Int))))
          (fun k => Cx.conjIf conjB (B.read (((axisIndex odims g 2 0 : Nat) : Int).tdiv (I : Int) * ((K : Int) * (J : Int))
            + (k : Int) * (J : Int) + (Gemm.tileStart J tn (axisIndex odims g 2 1) + (n.val : Int))))) K) c := by
  rw [← start_eq_ite J tn (axisIndex odims g 2 1)]
  have fold : ∀ (FA FB : SmallTensor R h(2) → SmallTensor R h(2)) (bim : R → R)
      (_h0 : ∀ b, Cx.re (FB b) = Cx.re b) (_h1 : ∀ b, Cx.im (FB b) = bim (Cx.im b)) (col0 : Int),
      (forLoop 0 ((K : Int) - 0).toNat
          (fun i (s : SmallTensor R h(tn, 2) × Int × Int × Int × Int × Unit) =>
            (stripStep tn (K : Int) (J : Int) A B FA bim s.2 i s.1, s.2))
          (SmallTensor.ofFn2 fun _ _ => (litNatVal 0 : R), col0,
            ((axisIndex odims g 2 0 : Nat) : Int).tdiv (I : Int), ((axisIndex odims g 2 1 : Nat) : Int),
            ((axisIndex odims g 2 0 : Nat) : Int), ())).1[(n, c)]
        = SmallTensor.getFlat (Cx.mulSum
            (fun k => FA (A.read (((axisIndex odims g 2 0 : Nat) : Int) * (K : Int) + (k : Int))))
            (fun k => FB (B.read (((axisIndex odims g 2 0 : Nat) : Int).tdiv (I : Int) * ((K : Int) * (J : Int))
              + (k : Int) * (J : Int) + (col0 + (n.val : Int))))) K) c := by
    intro FA FB bim h0 h1 col0
    have key := NumLean.KernelLang.Lemmas.forLoop_fold_fst_dep 0 ((K : Int) - 0).toNat
      (stripStep tn (K : Int) (J : Int) A B FA bim)
      (SmallTensor.ofFn2 fun _ _ => (litNatVal 0 : R), col0,
        ((axisIndex odims g 2 0 : Nat) : Int).tdiv (I : Int), ((axisIndex odims g 2 1 : Nat) : Int),
        ((axisIndex odims g 2 0 : Nat) : Int), ())
    refine (congrArg (fun t : SmallTensor R h(tn, 2) × _ => t.1[(n, c)]) key).trans ?_
    rw [Int.sub_zero, Int.toNat_natCast]
    exact forLoop_stripStep tn _ _ A B FA FB bim h0 h1 _ K n c
  cases conjA <;> cases conjB
  · simp only [cgemmStrip, cgemmStrip.nn, ElemKernel.evalAt, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set,
      Bufs.get, IBin.eval, Expr.loadN, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
      NumLean.KernelLang.Expr.Lemmas.eval_matGet]
    exact fold id id id (fun _ => rfl) (fun _ => rfl) _
  · simp only [cgemmStrip, cgemmStrip.nc, ElemKernel.evalAt, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set,
      Bufs.get, IBin.eval, Expr.loadN, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
      NumLean.KernelLang.Expr.Lemmas.eval_matGet]
    exact fold id Cx.conj RUn.neg.eval (fun _ => Cx.Lemmas.re_mk _ _) im_conj_neg _
  · simp only [cgemmStrip, cgemmStrip.cn, ElemKernel.evalAt, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set,
      Bufs.get, IBin.eval, Expr.loadN, KFun.correct, Vars.vals, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
      NumLean.KernelLang.Expr.Lemmas.eval_matGet]
    exact fold Cx.conj id id (fun _ => rfl) (fun _ => rfl) _
  · simp only [cgemmStrip, cgemmStrip.cc, ElemKernel.evalAt, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set,
      Bufs.get, IBin.eval, Expr.loadN, KFun.correct, Vars.vals, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
      NumLean.KernelLang.Expr.Lemmas.eval_matGet]
    exact fold Cx.conj Cx.conj RUn.neg.eval (fun _ => Cx.Lemmas.re_mk _ _) im_conj_neg _

/-- The pair of two expressions: the value of `vec(e₀, e₁)`. -/
theorem ofFlat_eval_pair {S : Sig} {Γ : List Ty} (c : Ctx R S) (ρ : Env R Γ) (e₀ e₁ : Expr S Γ .real) :
    (Expr.ofFn1 ![e₀, e₁]).eval c ρ = Cx.mk (e₀.eval c ρ) (e₁.eval c ρ) :=
  Expr.Lemmas.eval_cmk c ρ e₀ e₁

/-- **What a work item of `cuntile` computes**: for the entry `(r, j)` of a launch over `Rn x J`, `alpha` times
the pair of the strip `(r, j / tn)` at the position of `j` in that strip. -/
theorem cuntile_evalAt (tn : Nat) (GX : Nat) (alpha : SmallTensor R h(2)) (T : BufView R .real) (Rn J r j : Nat)
    (hj : j < J) :
    (cuntile tn).evalAt (R := R) ((GX : Int), (alpha, ())) (T, ()) (r * J + j) [Rn, J]
      = Cx.mul alpha (Cx.mk
          (T.read ((((r : Int) * (GX : Int) + ((j / tn : Nat) : Int)) * (tn : Int)
            + ((j : Int) - Gemm.tileStart J tn (j / tn))) * 2))
          (T.read ((((r : Int) * (GX : Int) + ((j / tn : Nat) : Int)) * (tn : Int)
            + ((j : Int) - Gemm.tileStart J tn (j / tn))) * 2 + 1))) := by
  rw [← start_eq_ite J tn (j / tn)]
  simp only [cuntile, ElemKernel.evalAt, Body.eval, Expr.eval, Env.get, Env.set, IBin.eval,
    Expr.loadN, KFun.correct, Vars.vals, ofFlat_eval_pair]
  simp only [(Gemm.Internal.axisIndex_pair Rn J r j hj).1, (Gemm.Internal.axisIndex_pair Rn J r j hj).2,
    Int.ofNat_tdiv, List.getD_cons_zero, List.getD_cons_succ]
  rfl

section

variable {Rs : Type} [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R]

/-- **The scalars of the launch of the strips**: the scalar `c` of the pair `n` of the strip `(r, gx)` of
`Cx.strips`, at the position `tn * 2 * (r GX + gx) + (n * 2 + c)` with `GX = ⌈J / tn⌉` strips a row, is the
scalar `c` of the fold over `k` of the products of the entries of the row `r` of `A` and the column `start + n` of
`B` (of the batch element `r / I`). For every extent. -/
theorem getElem_strips (conjA conjB : Bool) (tn Rn I J K : Nat) (A B : AnyBuf R (.vec 2)) (r gx : Nat)
    (hr : r < Rn) (hgx : gx < (J + tn - 1) / tn) (n : Fin tn) (c : Fin 2)
    (hp : tn * 2 * (r * ((J + tn - 1) / tn) + gx) + (n.val * 2 + c.val)
      < axesSize [Rn, (J + tn - 1) / tn] * (tn * 2)) :
    (Cx.strips conjA conjB tn Rn I J K A B)[(⟨tn * 2 * (r * ((J + tn - 1) / tn) + gx) + (n.val * 2 + c.val), hp⟩ : Fin _)]
      = SmallTensor.getFlat (Cx.mulSum
          (fun k => Cx.conjIf conjA (A.view.read ((r : Int) * (K : Int) + (k : Int))))
          (fun k => Cx.conjIf conjB (B.view.read ((r : Int).tdiv (I : Int) * ((K : Int) * (J : Int))
            + (k : Int) * (J : Int) + (Gemm.tileStart J tn gx + (n.val : Int))))) K) c := by
  have hg : r * ((J + tn - 1) / tn) + gx < axesSize [Rn, (J + tn - 1) / tn] :=
    Nat.mul_add_lt_mul_of_lt_of_lt_right hr hgx
  have hc : n.val * 2 + c.val < (Ty.mat tn 2).outWidth := Nat.mul_add_lt_mul_of_lt_of_lt_right n.isLt c.isLt
  have h := ElemKernel.Lemmas.getElem_runFlat (cgemmStrip conjA conjB tn) ((I : Int), ((J : Int), ((K : Int), ())))
    (A, (B, ())) [Rn, (J + tn - 1) / tn] (hK := rfl) _ _ hg hc
  refine Eq.trans ?_ (h.trans ?_)
  · rfl
  · have hs : ∀ v : SmallTensor R h(tn, 2), Ty.scalar (R := R) (.mat tn 2) v (n.val * 2 + c.val) = v[(n, c)] := by
      intro v
      show (if h : n.val * 2 + c.val < tn * 2 then SmallTensor.getFlat v ⟨n.val * 2 + c.val, h⟩ else 0) = _
      have hlt : n.val * 2 + c.val < tn * 2 := Nat.mul_add_lt_mul_of_lt_of_lt_right n.isLt c.isLt
      simp only [hlt, ↓reduceDIte]
      show v.get (SmallTensor.unflatten (SmallTensor.flatIndex (FinHTuple.ix2 n c))) = _
      rw [SmallTensor.Lemmas.unflatten_flatIndex]
      rfl
    rw [hs]
    show ((cgemmStrip conjA conjB tn).evalAt ((I : Int), ((J : Int), ((K : Int), ())))
      (A.view, (B.view, ())) (r * ((J + tn - 1) / tn) + gx) [Rn, (J + tn - 1) / tn])[(n, c)] = _
    rw [cgemmStrip_evalAt_get, (Gemm.Internal.axisIndex_pair _ _ r gx hgx).1,
      (Gemm.Internal.axisIndex_pair _ _ r gx hgx).2]

/-- **The entries of the product by strips, in every model**: `alpha` times the fold over `k` of the products
`op(A[r, k]) * op(B[r / I, k, j])` of the entries of the two row-major operands (`Cx.mulSum`: unfused, in the
order of `k`). -/
theorem getElem_stripped (conjA conjB : Bool) (tn Rn I J K : Nat) (htn : 0 < tn) (hJ : tn ≤ J)
    (alpha : SmallTensor R h(2)) (A B : AnyBuf R (.vec 2)) (r : Fin Rn) (j : Fin J) :
    (Cx.stripped conjA conjB tn Rn I J K alpha A B)[(r, j)]
      = Cx.mul alpha (Cx.mulSum
          (fun k => Cx.conjIf conjA (A.view.read ((r.val : Int) * (K : Int) + (k : Int))))
          (fun k => Cx.conjIf conjB (B.view.read ((r.val : Int).tdiv (I : Int) * ((K : Int) * (J : Int))
            + (k : Int) * (J : Int) + (j.val : Int)))) K) := by
  unfold Cx.stripped
  refine (ElemKernel.Lemmas.getElem_runArr (cuntile tn) _ _ (Fin Rn × Fin J) (r, j)).trans ?_
  obtain ⟨hc1, hc2, hc3⟩ := Gemm.Internal.tile_of J tn j.val htn hJ j.isLt
  let n : Fin tn := ⟨j.val - min (j.val / tn * tn) (J - tn), hc2⟩
  have hg : (IndexType.toFin (r, j)).val = r.val * J + j.val := IndexType.val_toFin_pair r j
  show (cuntile tn).evalAt ((((J + tn - 1) / tn : Nat) : Int), (alpha, ()))
    ((AnyBuf.ofTensor (Cx.strips conjA conjB tn Rn I J K A B)).view, ()) (IndexType.toFin (r, j)).val [Rn, J] = _
  rw [hg, cuntile_evalAt tn _ alpha _ Rn J r.val j.val j.isLt, Gemm.Internal.tileStart_eq J tn _ hJ]
  congr 1
  have hlt : ∀ c : Fin 2, tn * 2 * (r.val * ((J + tn - 1) / tn) + j.val / tn) + (n.val * 2 + c.val)
      < axesSize [Rn, (J + tn - 1) / tn] * (tn * 2) := fun c =>
    ElemKernel.Lemmas.scalar_lt (Nat.mul_add_lt_mul_of_lt_of_lt_right r.isLt hc3)
      (Nat.mul_add_lt_mul_of_lt_of_lt_right n.isLt c.isLt)
  -- the two positions read are the scalars `(n, 0)` and `(n, 1)` of the strip `(r, j / tn)`
  have hpos : ∀ c : Fin 2, (((r.val : Int) * (((J + tn - 1) / tn : Nat) : Int) + ((j.val / tn : Nat) : Int)) * (tn : Int)
        + ((j.val : Int) - ((min (j.val / tn * tn) (J - tn) : Nat) : Int))) * 2 + (c.val : Int)
      = ((tn * 2 * (r.val * ((J + tn - 1) / tn) + j.val / tn) + (n.val * 2 + c.val) : Nat) : Int) := by
    intro c
    show _ = ((tn * 2 * (r.val * ((J + tn - 1) / tn) + j.val / tn)
      + ((j.val - min (j.val / tn * tn) (J - tn)) * 2 + c.val) : Nat) : Int)
    push_cast [Nat.cast_sub hc1]
    ring
  have ej : ((min (j.val / tn * tn) (J - tn) : Nat) : Int) + ((n.val : Nat) : Int) = (j.val : Int) := by
    show ((min (j.val / tn * tn) (J - tn) : Nat) : Int) + ((j.val - min (j.val / tn * tn) (J - tn) : Nat) : Int) = _
    omega
  have h0 := hpos ⟨0, by decide⟩
  have h1 := hpos ⟨1, by decide⟩
  simp only [Nat.cast_zero, Int.add_zero, Nat.cast_one] at h0 h1
  rw [h1, h0, AnyBuf.Lemmas.read_ofTensor (Cx.strips conjA conjB tn Rn I J K A B) ⟨_, hlt ⟨0, by decide⟩⟩,
    AnyBuf.Lemmas.read_ofTensor (Cx.strips conjA conjB tn Rn I J K A B) ⟨_, hlt ⟨1, by decide⟩⟩,
    getElem_strips conjA conjB tn Rn I J K A B _ _ r.isLt hc3 n ⟨0, by decide⟩ (hlt ⟨0, by decide⟩),
    getElem_strips conjA conjB tn Rn I J K A B _ _ r.isLt hc3 n ⟨1, by decide⟩ (hlt ⟨1, by decide⟩),
    Gemm.Internal.tileStart_eq J tn _ hJ, ej]
  exact Cx.Lemmas.mk_re_im _

/-- **The product by strips is the launch of `cgemmK`**: the same tensor, in every model and on every backend.
The entry `e = r J + j` of both is `alpha` times the fold `Cx.mulSum` of the terms
`op(A[r, k]) * op(B[r / I, k, j])`, `k < K`. For `0 < tn ≤ J`. -/
theorem stripped_eq (conjA conjB : Bool) (tn nb I J K : Nat) (htn : 0 < tn) (hJ : tn ≤ J)
    (alpha : SmallTensor R h(2)) (A B : AnyBuf R (.vec 2)) {N : Nat} (hN : nb * I * J = N) :
    (Cx.stripped conjA conjB tn (nb * I) I J K alpha A B).reindex (J := Fin N) hN
      = (cgemmK conjA conjB).runArr ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A, (B, ())) (Fin N) := by
  refine Tensor.Lemmas.ext fun e => ?_
  rw [Tensor.Lemmas.getElem_reindex]
  refine Eq.trans ?_ (ElemKernel.Lemmas.getElem_runArr (cgemmK conjA conjB) _ _ (Fin N) e).symm
  show _ = (cgemmK conjA conjB).evalAt ((I : Int), ((J : Int), ((K : Int), (alpha, ())))) (A.view, (B.view, ()))
    e.val [N]
  rw [cgemmK_evalAt]
  generalize hrj : (IndexType.fromFin (Fin.cast hN.symm (IndexType.toFin e)) : Fin (nb * I) × Fin J) = rj
  obtain ⟨r, j⟩ := rj
  have he : e.val = r.val * J + j.val := by
    have h1 := congrArg (fun p : Fin (nb * I) × Fin J => (IndexType.toFin p).val) hrj
    simp only [IndexType.toFin_fromFin] at h1
    rw [IndexType.val_toFin_pair] at h1
    exact h1
  have hJpos : 0 < J := Nat.lt_of_le_of_lt (Nat.zero_le _) j.isLt
  have hdiv : e.val / J = r.val := by
    rw [he, Nat.mul_comm, Nat.mul_add_div hJpos, Nat.div_eq_of_lt j.isLt, Nat.add_zero]
  have hmod : e.val % J = j.val := by
    rw [he, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
  have hb : e.val / (I * J) = r.val / I := by
    rw [Nat.mul_comm I J, ← Nat.div_div_eq_div_mul, hdiv]
  rw [getElem_stripped conjA conjB tn (nb * I) I J K htn hJ alpha A B r j, hb, hdiv, hmod]
  have hA : ∀ k : Nat, (((r.val / I * (I * K) + r.val % I * K + k : Nat)) : Int) = (r.val : Int) * (K : Int) + (k : Int) := by
    intro k
    have h := Nat.div_add_mod r.val I
    have h2 : r.val / I * (I * K) + r.val % I * K = (I * (r.val / I) + r.val % I) * K := by ring
    rw [h2, h]
    push_cast
    rfl
  have hB : ∀ k : Nat, (((r.val / I * (K * J) + k * J + j.val : Nat)) : Int)
      = (r.val : Int).tdiv (I : Int) * ((K : Int) * (J : Int)) + (k : Int) * (J : Int) + (j.val : Int) := by
    intro k
    rw [← Int.ofNat_tdiv]
    push_cast
    rfl
  simp only [hA, hB]

end

/-! ### The matrix-vector product by strips -/

/-- One pass of the loop of `cgemvStrip` over the `tm` pairs of the strip, for the locals `ρ` of the work item
(the first row of the strip, the strip): the imaginary part of the entry of `A` through `aim` (the identity or the
negation). -/
def vstripStep (tm : Nat) (K : Int) (A x : BufView R (.vec 2)) (aim : R → R) (ρ : Int × Int × Unit) (i : Int)
    (acc : SmallTensor R h(tm, 2)) : SmallTensor R h(tm, 2) :=
  SmallTensor.ofFn2 fun (a : Fin tm) (b : Fin 2) =>
    RBin.add.eval acc[(a, b)]
      (bif Cmp.eq.evalInt ((b.val : Nat) : Int) 0 then
        RBin.sub.eval (RBin.mul.eval (vcomp (A.read ((ρ.1 + (a.val : Int)) * K + i)) 0) (vcomp (x.read i) 0))
          (RBin.mul.eval (aim (vcomp (A.read ((ρ.1 + (a.val : Int)) * K + i)) 1)) (vcomp (x.read i) 1))
      else
        RBin.add.eval (RBin.mul.eval (vcomp (A.read ((ρ.1 + (a.val : Int)) * K + i)) 0) (vcomp (x.read i) 1))
          (RBin.mul.eval (aim (vcomp (A.read ((ρ.1 + (a.val : Int)) * K + i)) 1)) (vcomp (x.read i) 0)))

/-- **The loop of `cgemvStrip` computes, for every pair of the strip, the fold `Cx.mulSum`.** -/
theorem forLoop_vstripStep (tm : Nat) (K : Int) (A x : BufView R (.vec 2))
    (FA : SmallTensor R h(2) → SmallTensor R h(2)) (aim : R → R) (h0 : ∀ a, Cx.re (FA a) = Cx.re a)
    (h1 : ∀ a, Cx.im (FA a) = aim (Cx.im a)) (ρ : Int × Int × Unit) (N : Nat) (m : Fin tm) (c : Fin 2) :
    (forLoop 0 N (vstripStep tm K A x aim ρ) (SmallTensor.ofFn2 fun _ _ => (0 : R)))[(m, c)]
      = SmallTensor.getFlat (Cx.mulSum (fun k => FA (A.read ((ρ.1 + (m.val : Int)) * K + (k : Int))))
          (fun k => x.read (k : Int)) N) c := by
  induction N with
  | zero =>
    show (SmallTensor.ofFn2 fun _ _ => (0 : R))[(m, c)] = _
    refine (SmallTensor.Lemmas.getElem_ofFn2 _ m.val c.val m.isLt c.isLt).trans ?_
    exact (KernelLang.Lemmas.getFlat_zero (s := h(2)) c).symm
  | succ N ih =>
    rw [NumLean.KernelLang.Lemmas.forLoop_succ, Int.zero_add]
    refine (SmallTensor.Lemmas.getElem_ofFn2 _ m.val c.val m.isLt c.isLt).trans ?_
    show _ = SmallTensor.getFlat (Cx.muladd _ _ _) c
    rw [getFlat_muladd, ← ih, h0, h1]
    simp only [vcomp_zero, vcomp_one]

/-- **What a work item of `cgemvStrip` computes**: the scalar `c` of the pair `m` of the strip `g` is the scalar
`c` of the fold of the `K` terms `op(A[row0 + m, k]) * x[k]` in the order of `k` (`Cx.mulSum`), where `row0` is
the first row of the strip (`Gemm.tileStart I tm g`). -/
theorem cgemvStrip_evalAt_get (conjA : Bool) (tm : Nat) (I K : Nat) (A x : BufView R (.vec 2)) (g : Nat)
    (odims : List Nat) (m : Fin tm) (c : Fin 2) :
    ((cgemvStrip conjA tm).evalAt (R := R) ((I : Int), ((K : Int), ())) (A, (x, ())) g odims)[(m, c)]
      = SmallTensor.getFlat (Cx.mulSum
          (fun k => Cx.conjIf conjA (A.read ((Gemm.tileStart I tm g + (m.val : Int)) * (K : Int) + (k : Int))))
          (fun k => x.read (k : Int)) K) c := by
  rw [← start_eq_ite I tm g]
  have fold : ∀ (FA : SmallTensor R h(2) → SmallTensor R h(2)) (aim : R → R)
      (_h0 : ∀ a, Cx.re (FA a) = Cx.re a) (_h1 : ∀ a, Cx.im (FA a) = aim (Cx.im a)) (row0 : Int),
      (forLoop 0 ((K : Int) - 0).toNat
          (fun i (s : SmallTensor R h(tm, 2) × Int × Int × Unit) => (vstripStep tm (K : Int) A x aim s.2 i s.1, s.2))
          (SmallTensor.ofFn2 fun _ _ => (litNatVal 0 : R), row0, (g : Int), ())).1[(m, c)]
        = SmallTensor.getFlat (Cx.mulSum
            (fun k => FA (A.read ((row0 + (m.val : Int)) * (K : Int) + (k : Int)))) (fun k => x.read (k : Int)) K) c := by
    intro FA aim h0 h1 row0
    have key := NumLean.KernelLang.Lemmas.forLoop_fold_fst_dep 0 ((K : Int) - 0).toNat
      (vstripStep tm (K : Int) A x aim) (SmallTensor.ofFn2 fun _ _ => (litNatVal 0 : R), row0, (g : Int), ())
    refine (congrArg (fun t : SmallTensor R h(tm, 2) × _ => t.1[(m, c)]) key).trans ?_
    rw [Int.sub_zero, Int.toNat_natCast]
    exact forLoop_vstripStep tm _ A x FA aim h0 h1 _ K m c
  cases conjA
  · simp only [cgemvStrip, cgemvStrip.n, ElemKernel.evalAt, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set,
      Bufs.get, IBin.eval, Expr.loadN, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
      NumLean.KernelLang.Expr.Lemmas.eval_matGet, Reduce.Internal.axisIndex_one]
    exact fold id id (fun _ => rfl) (fun _ => rfl) _
  · simp only [cgemvStrip, cgemvStrip.c, ElemKernel.evalAt, Body.eval, Stmt.eval, Expr.eval, Env.get, Env.set,
      Bufs.get, IBin.eval, Expr.loadN, NumLean.KernelLang.Expr.Lemmas.eval_ofFn2,
      NumLean.KernelLang.Expr.Lemmas.eval_matGet, Reduce.Internal.axisIndex_one]
    exact fold Cx.conj RUn.neg.eval (fun _ => Cx.Lemmas.re_mk _ _) im_conj_neg _

/-- **What a work item of `cuntileV` computes**: for the entry `i` of a launch over `I` rows, `alpha` times the
pair of the strip `i / tm` at the position of `i` in that strip. -/
theorem cuntileV_evalAt (tm : Nat) (alpha : SmallTensor R h(2)) (T : BufView R .real) (I i : Nat) :
    (cuntileV tm).evalAt (R := R) (alpha, ()) (T, ()) i [I]
      = Cx.mul alpha (Cx.mk
          (T.read ((((i / tm : Nat) : Int) * (tm : Int) + ((i : Int) - Gemm.tileStart I tm (i / tm))) * 2))
          (T.read ((((i / tm : Nat) : Int) * (tm : Int) + ((i : Int) - Gemm.tileStart I tm (i / tm))) * 2 + 1))) := by
  rw [← start_eq_ite I tm (i / tm)]
  simp only [cuntileV, ElemKernel.evalAt, Body.eval, Expr.eval, Env.get, Env.set, IBin.eval,
    Expr.loadN, KFun.correct, Vars.vals, ofFlat_eval_pair]
  simp only [Reduce.Internal.axisIndex_one, Int.ofNat_tdiv, List.getD_cons_zero]
  rfl

section

variable {Rs : Type} [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [KernelOps R]

/-- **The scalars of the launch of the strips of the matrix-vector product**: the scalar `c` of the pair `m` of
the strip `gy` of `Cx.vstrips`, at the position `tm * 2 * gy + (m * 2 + c)`. -/
theorem getElem_vstrips (conjA : Bool) (tm I K : Nat) (A x : AnyBuf R (.vec 2)) (gy : Nat)
    (hgy : gy < (I + tm - 1) / tm) (m : Fin tm) (c : Fin 2)
    (hp : tm * 2 * gy + (m.val * 2 + c.val) < axesSize [(I + tm - 1) / tm] * (tm * 2)) :
    (Cx.vstrips conjA tm I K A x)[(⟨tm * 2 * gy + (m.val * 2 + c.val), hp⟩ : Fin _)]
      = SmallTensor.getFlat (Cx.mulSum
          (fun k => Cx.conjIf conjA (A.view.read ((Gemm.tileStart I tm gy + (m.val : Int)) * (K : Int) + (k : Int))))
          (fun k => x.view.read (k : Int)) K) c := by
  have hg : gy < axesSize [(I + tm - 1) / tm] := by simpa [axesSize] using hgy
  have hc : m.val * 2 + c.val < (Ty.mat tm 2).outWidth := Nat.mul_add_lt_mul_of_lt_of_lt_right m.isLt c.isLt
  have h := ElemKernel.Lemmas.getElem_runFlat (cgemvStrip conjA tm) ((I : Int), ((K : Int), ()))
    (A, (x, ())) [(I + tm - 1) / tm] (hK := rfl) _ _ hg hc
  refine Eq.trans ?_ (h.trans ?_)
  · rfl
  · have hs : ∀ v : SmallTensor R h(tm, 2), Ty.scalar (R := R) (.mat tm 2) v (m.val * 2 + c.val) = v[(m, c)] := by
      intro v
      show (if h : m.val * 2 + c.val < tm * 2 then SmallTensor.getFlat v ⟨m.val * 2 + c.val, h⟩ else 0) = _
      have hlt : m.val * 2 + c.val < tm * 2 := Nat.mul_add_lt_mul_of_lt_of_lt_right m.isLt c.isLt
      simp only [hlt, ↓reduceDIte]
      show v.get (SmallTensor.unflatten (SmallTensor.flatIndex (FinHTuple.ix2 m c))) = _
      rw [SmallTensor.Lemmas.unflatten_flatIndex]
      rfl
    rw [hs]
    exact cgemvStrip_evalAt_get conjA tm I K A.view x.view gy _ m c

/-- **The product by strips of rows is the launch of `cgemvK`**: the same tensor, in every model and on every
backend. The entry `i` of both is `alpha` times the fold `Cx.mulSum` of the terms `op(A[i, k]) * x[k]`, `k < K`.
For `0 < tm ≤ I`. -/
theorem vstripped_eq (conjA : Bool) (tm I K : Nat) (htm : 0 < tm) (hI : tm ≤ I) (alpha : SmallTensor R h(2))
    (A x : AnyBuf R (.vec 2)) :
    Cx.vstripped conjA tm I K alpha A x
      = (cgemvK conjA).runArr ((K : Int), (alpha, ())) (A, (x, ())) (Fin I) := by
  refine Tensor.Lemmas.ext fun i => ?_
  refine Eq.trans ?_ (ElemKernel.Lemmas.getElem_runArr (cgemvK conjA) _ _ (Fin I) i).symm
  show _ = (cgemvK conjA).evalAt ((K : Int), (alpha, ())) (A.view, (x.view, ())) i.val [I]
  rw [cgemvK_evalAt]
  unfold Cx.vstripped
  refine (ElemKernel.Lemmas.getElem_runArr (cuntileV tm) _ _ (Fin I) i).trans ?_
  obtain ⟨hr1, hr2, hr3⟩ := Gemm.Internal.tile_of I tm i.val htm hI i.isLt
  let m : Fin tm := ⟨i.val - min (i.val / tm * tm) (I - tm), hr2⟩
  show (cuntileV tm).evalAt (alpha, ()) ((AnyBuf.ofTensor (Cx.vstrips conjA tm I K A x)).view, ()) i.val [I] = _
  rw [cuntileV_evalAt tm alpha _ I i.val, Gemm.Internal.tileStart_eq I tm _ hI]
  congr 1
  have hlt : ∀ c : Fin 2, tm * 2 * (i.val / tm) + (m.val * 2 + c.val) < axesSize [(I + tm - 1) / tm] * (tm * 2) :=
    fun c => ElemKernel.Lemmas.scalar_lt (by simpa [axesSize] using hr3)
      (Nat.mul_add_lt_mul_of_lt_of_lt_right m.isLt c.isLt)
  have hpos : ∀ c : Fin 2, (((i.val / tm : Nat) : Int) * (tm : Int)
        + ((i.val : Int) - ((min (i.val / tm * tm) (I - tm) : Nat) : Int))) * 2 + (c.val : Int)
      = ((tm * 2 * (i.val / tm) + (m.val * 2 + c.val) : Nat) : Int) := by
    intro c
    show _ = ((tm * 2 * (i.val / tm) + ((i.val - min (i.val / tm * tm) (I - tm)) * 2 + c.val) : Nat) : Int)
    push_cast [Nat.cast_sub hr1]
    ring
  have ei : ((min (i.val / tm * tm) (I - tm) : Nat) : Int) + ((m.val : Nat) : Int) = (i.val : Int) := by
    show ((min (i.val / tm * tm) (I - tm) : Nat) : Int) + ((i.val - min (i.val / tm * tm) (I - tm) : Nat) : Int) = _
    omega
  have h0 := hpos ⟨0, by decide⟩
  have h1 := hpos ⟨1, by decide⟩
  simp only [Nat.cast_zero, Int.add_zero, Nat.cast_one] at h0 h1
  rw [h1, h0, AnyBuf.Lemmas.read_ofTensor (Cx.vstrips conjA tm I K A x) ⟨_, hlt ⟨0, by decide⟩⟩,
    AnyBuf.Lemmas.read_ofTensor (Cx.vstrips conjA tm I K A x) ⟨_, hlt ⟨1, by decide⟩⟩,
    getElem_vstrips conjA tm I K A x _ hr3 m ⟨0, by decide⟩ (hlt ⟨0, by decide⟩),
    getElem_vstrips conjA tm I K A x _ hr3 m ⟨1, by decide⟩ (hlt ⟨1, by decide⟩),
    Gemm.Internal.tileStart_eq I tm _ hI, ei]
  refine (Cx.Lemmas.mk_re_im _).trans ?_
  exact mulSum_congr K fun k _ => ⟨rfl, rfl⟩

end

end Cx.Internal

end NumLean.KernelLang
