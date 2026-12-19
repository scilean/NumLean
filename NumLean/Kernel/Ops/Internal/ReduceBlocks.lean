/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Ops.ReduceBlocks
public import NumLean.Kernel.OfFnLemmas
public import NumLean.Kernel.Ops.ReduceDenseLemmas
public import NumLean.Kernel.Ring.ReduceDenseLemmas

/-!
# The threaded sum and dot product of the host: the proofs

The entries of the launches (`getElem_blockSums`, `getElem_blockDots`, `getElem_foldSums`: their folds, in every
model); the blocks cut the range `0, …, N - 1` (`sum_blocks`); a row-major layout is the range from its offset
(`sum_rowMajor`); over `ℝ` the operations are the sums of NumLean; on floats the bounds of
`LawfulRoundingTensorRingOps`, from the loop bounds of `Mathlib/Rounding/Loop.lean`: a block is a loop of at most
`4096` additions, the partial sums a loop of `⌈N / 4096⌉`, and `⌈N / 4096⌉ - 1 + 4095 ≤ N - 1` from `Blocks.min` on.
-/

@[expose] public section

namespace NumLean.KernelLang.Ops.Internal.Blocks

open NumLean.Tensor

/-! ### The blocks cut the range -/

/-- The first `K` blocks of `N`: the entries below `min N (4096 K)`. -/
theorem sum_blocks_range {M : Type} [AddCommMonoid M] (N : Nat) (f : Nat → M) (K : Nat) :
    ∑ c ∈ Finset.range K, ∑ u ∈ Finset.range (Nat.min 4096 (N - c * 4096)), f (c * 4096 + u)
      = ∑ e ∈ Finset.range (Nat.min N (K * 4096)), f e := by
  induction K with
  | zero => simp
  | succ K ih =>
    rw [Finset.sum_range_succ, ih]
    have hsplit : Nat.min N ((K + 1) * 4096) = Nat.min N (K * 4096) + Nat.min 4096 (N - K * 4096) := by
      simp only [Nat.min_def]; split <;> split <;> split <;> omega
    rw [hsplit, Finset.sum_range_add]
    congr 1
    by_cases hN : N ≤ K * 4096
    · have : Nat.min 4096 (N - K * 4096) = 0 := by simp only [Nat.min_def]; split <;> omega
      rw [this]; simp
    · have : Nat.min N (K * 4096) = K * 4096 := by simp only [Nat.min_def]; split <;> omega
      rw [this]

/-- **The blocks cut the range**: the sums of the blocks of `N` entries are the sum of the `N` entries. -/
theorem sum_blocks {M : Type} [AddCommMonoid M] (N : Nat) (f : Nat → M) :
    ∑ c : Fin (Blocks.count N), ∑ u : Fin (Nat.min 4096 (N - c.val * 4096)), f (c.val * 4096 + u.val)
      = ∑ e : Fin N, f e.val := by
  rw [Fin.sum_univ_eq_sum_range (fun c => ∑ u : Fin (Nat.min 4096 (N - c * 4096)), f (c * 4096 + u.val)),
    Fin.sum_univ_eq_sum_range f]
  rw [Finset.sum_congr rfl fun c _ => Fin.sum_univ_eq_sum_range (fun u => f (c * 4096 + u)) _, sum_blocks_range]
  rw [show Nat.min N (Blocks.count N * 4096) = N by simp only [Blocks.count, Nat.min_def]; split <;> omega]

/-! ### A row-major layout is the range from its offset -/

/-- The entry a row-major layout sends the index at the row-major position `e` to: `offset + e`. -/
theorem pos_rowMajor {q : Rank} {shape : Shape q} {m : Nat} (l : Layout shape h(m)) (h : Layout.isRowMajor l = true)
    (e : Fin shape.numel) :
    ((l (IndexType.fromFin (I := FinHTuple shape) e).val).toScalar : Nat) = (l.offset.toScalar : Nat) + e.val := by
  have hp := Layout.Lemmas.pos_rowMajorStrides l (Layout.Lemmas.rowMajorStrides_of_rowGo l
      (by simpa [Layout.isRowMajor] using h)) e.val e.isLt
  have ho : Layout.offZ l = ((l.offset.toScalar : Nat) : Int) := rfl
  rw [ho] at hp
  exact_mod_cast hp

/-- **A sum over the indices of a row-major layout is the sum over its range.** -/
theorem sum_rowMajor {M : Type} [AddCommMonoid M] {q : Rank} {shape : Shape q} {m : Nat} (l : Layout shape h(m))
    (h : Layout.isRowMajor l = true) (F : Nat → M) :
    ∑ j : FinHTuple shape, F ((l j.val).toScalar : Nat) = ∑ e : Fin shape.numel, F ((l.offset.toScalar : Nat) + e.val) := by
  rw [← (IndexType.equivFin (I := FinHTuple shape)).symm.sum_comp]
  exact Finset.sum_congr rfl fun e _ => by
    show F ((l (IndexType.fromFin (I := FinHTuple shape) e).val).toScalar : Nat) = _
    rw [pos_rowMajor l h e]

/-! ### The entries of the launches, in every model -/

section Generic

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

theorem getElem_blockSums {n : Nat} (N off : Nat) (h : off + N ≤ n) (xs : R^[n]) (c : Fin (Blocks.count N)) :
    (blockSums N off h xs)[c] = Fin.foldl (Nat.min 4096 (N - c.val * 4096)) (fun acc u =>
      acc + xs[(⟨off + (c.val * 4096 + u.val), Blocks.Lemmas.pos_lt h u.isLt⟩ : Fin n)]) 0 := by
  unfold blockSums
  rw [Tensor.Lemmas.getElem_ofFnK]

theorem getElem_blockDots {n m : Nat} (N xo yo : Nat) (hx : xo + N ≤ n) (hy : yo + N ≤ m) (xs : R^[n]) (ys : R^[m])
    (c : Fin (Blocks.count N)) :
    (blockDots N xo yo hx hy xs ys)[c] = Fin.foldl (Nat.min 4096 (N - c.val * 4096)) (fun acc u =>
      acc + xs[(⟨xo + (c.val * 4096 + u.val), Blocks.Lemmas.pos_lt hx u.isLt⟩ : Fin n)]
        * ys[(⟨yo + (c.val * 4096 + u.val), Blocks.Lemmas.pos_lt hy u.isLt⟩ : Fin m)]) 0 := by
  unfold blockDots
  rw [Tensor.Lemmas.getElem_ofFnK]

theorem getElem_foldSums {G : Nat} (p : R^[G]) :
    (foldSums p)[(0 : Fin 1)] = Fin.foldl G (fun acc u => acc + p[u]) 0 := by
  unfold foldSums
  rw [Tensor.Lemmas.getElem_ofFnK]

end Generic

/-! ### Two loops: a loop over the blocks of loops over the entries -/

section TwoLoops

open NumLean.Rounding

variable {R : Type} [Add R] [Sub R] [Mul R] [Div R] [Zero R] {toReal : R → ℝ} {IsFinite : R → Prop} {u η : ℝ}

/-- **A loop of `G` loops of at most `B` approximate terms each**: the loop from `0` of the loops from `0` of the
terms `h c i`, each within `ε c i` of `g c i`, is within `γ (G - 1 + (B - 1)) Σ (|g| + ε) + Σ ε` of `Σ g`: one
loop of `G - 1 + B - 1` additions deep (`(1 + γₐ)(1 + γ_b) - 1 ≤ γ_{a+b}`). -/
theorem two_loops_error_le (hR : IsRoundingModel toReal IsFinite u η) (G B : Nat) (L : Fin G → Nat)
    (hL : ∀ c, L c ≤ B) (h : (c : Fin G) → Fin (L c) → R) (g ε : (c : Fin G) → Fin (L c) → ℝ)
    (hε : ∀ c i, 0 ≤ ε c i)
    (hleaf : ∀ c i, IsFinite (h c i) → |toReal (h c i) - g c i| ≤ ε c i)
    (hfin : IsFinite (Fin.foldl G (fun acc c => acc + Fin.foldl (L c) (fun acc i => acc + h c i) 0) 0))
    (hn : GammaValid u (G - 1 + (B - 1))) :
    |toReal (Fin.foldl G (fun acc c => acc + Fin.foldl (L c) (fun acc i => acc + h c i) 0) 0)
        - ∑ c, ∑ i, g c i|
      ≤ gamma u (G - 1 + (B - 1)) * ∑ c, ∑ i, (|g c i| + ε c i) + ∑ c, ∑ i, ε c i := by
  have hu := hR.u_nonneg
  have hva : GammaValid u (G - 1) := hn.mono hu (by omega)
  have hvb : GammaValid u (B - 1) := hn.mono hu (by omega)
  have ga := gamma_nonneg hu hva
  have gb := gamma_nonneg hu hvb
  set a := gamma u (G - 1)
  set b := gamma u (B - 1)
  let T : Fin G → ℝ := fun c => ∑ i, (|g c i| + ε c i)
  let E : Fin G → ℝ := fun c => ∑ i, ε c i
  have hT : ∀ c, 0 ≤ T c := fun c => Finset.sum_nonneg fun i _ => add_nonneg (abs_nonneg _) (hε c i)
  have hE : ∀ c, 0 ≤ E c := fun c => Finset.sum_nonneg fun i _ => hε c i
  -- the loop of a block
  have hin : ∀ c, IsFinite (Fin.foldl (L c) (fun acc i => acc + h c i) 0) →
      |toReal (Fin.foldl (L c) (fun acc i => acc + h c i) 0) - ∑ i, g c i| ≤ b * T c + E c := by
    intro c hf
    have := finFoldl_zero_add_error_le_of_approx hR (h c) (g c) (ε c) (hleaf c) hf
      (hvb.mono hu (by have := hL c; omega))
    have hm : gamma u (L c - 1) ≤ b := gamma_mono hu (by have := hL c; omega) hvb
    refine this.trans ?_
    show gamma u (L c - 1) * T c + E c ≤ b * T c + E c
    nlinarith [hT c]
  have hout := finFoldl_zero_add_error_le_of_approx hR (fun c => Fin.foldl (L c) (fun acc i => acc + h c i) 0)
    (fun c => ∑ i, g c i) (fun c => b * T c + E c) hin hfin hva
  refine hout.trans ?_
  have hg : ∀ c, |∑ i, g c i| ≤ T c - E c := fun c => by
    simp only [T, E, ← Finset.sum_sub_distrib, add_sub_cancel_right]
    exact Finset.abs_sum_le_sum_abs _ _
  have h1 : ∑ c, (|∑ i, g c i| + (b * T c + E c)) ≤ (1 + b) * ∑ c, T c := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun c _ => by have := hg c; nlinarith [hT c]
  have h2 : ∑ c, (b * T c + E c) = b * ∑ c, T c + ∑ c, E c := by
    rw [Finset.sum_add_distrib, Finset.mul_sum]
  have hab := gamma_add_le hu hn
  have hS : 0 ≤ ∑ c, T c := Finset.sum_nonneg fun c _ => hT c
  rw [h2]
  show a * _ + (b * ∑ c, T c + ∑ c, E c) ≤ gamma u (G - 1 + (B - 1)) * ∑ c, T c + ∑ c, E c
  nlinarith [mul_le_mul_of_nonneg_left h1 ga, mul_nonneg ga gb, mul_le_mul_of_nonneg_right hab hS]

end TwoLoops

/-! ### Over `ℝ` -/

/-- A function of `Fin n` at a position, `0` past `n`. -/
def ext0 {M : Type} [Zero M] {n : Nat} (f : Fin n → M) (k : Nat) : M := if h : k < n then f ⟨k, h⟩ else 0

theorem ext0_of_lt {M : Type} [Zero M] {n : Nat} (f : Fin n → M) {k : Nat} (h : k < n) : ext0 f k = f ⟨k, h⟩ :=
  dite_eq_left h

/-- A fold of additions over `Fin n` from `0` is the sum. -/
theorem foldl_add_real (n : Nat) (f : Fin n → ℝ) : Fin.foldl n (fun acc u => acc + f u) 0 = ∑ u, f u := by
  suffices ∀ a, Fin.foldl n (fun acc u => acc + f u) a = a + ∑ u, f u by simpa using this 0
  induction n with
  | zero => simp
  | succ n ih =>
    intro a
    rw [Fin.foldl_succ_last, Fin.sum_univ_castSucc, ih (fun u => f u.castSucc)]
    ring

/-- **The blocks of two row-major layouts are their indices**: a sum over the blocks of a function of the two
entries is the sum over the indices of the shape. -/
theorem sum_blocks_layout2 {M : Type} [AddCommMonoid M] {q : Rank} {shape : Shape q} {n m : Nat}
    (xmap : Layout shape h(n)) (ymap : Layout shape h(m)) (hx : Blocks.worth xmap = true)
    (hy : Blocks.worth ymap = true) (F : Fin n → Fin m → M) :
    ∑ c : Fin (Blocks.count shape.numel), ∑ i : Fin (Nat.min 4096 (shape.numel - c.val * 4096)),
        F ⟨(xmap.offset.toScalar : Nat) + (c.val * 4096 + i.val), Blocks.Lemmas.pos_lt (Blocks.Lemmas.worth_bound xmap hx) i.isLt⟩
          ⟨(ymap.offset.toScalar : Nat) + (c.val * 4096 + i.val), Blocks.Lemmas.pos_lt (Blocks.Lemmas.worth_bound ymap hy) i.isLt⟩
      = ∑ j : FinHTuple shape, F ⟨(xmap j.val).toScalar, FinHTupleMap.Lemmas.eval_toScalar_lt_fin xmap j⟩
          ⟨(ymap j.val).toScalar, FinHTupleMap.Lemmas.eval_toScalar_lt_fin ymap j⟩ := by
  have hrx : Layout.isRowMajor xmap = true := by simp only [Blocks.worth, Bool.and_eq_true] at hx; exact hx.1
  have hry : Layout.isRowMajor ymap = true := by simp only [Blocks.worth, Bool.and_eq_true] at hy; exact hy.1
  have hbx := Blocks.Lemmas.worth_bound xmap hx
  have hby := Blocks.Lemmas.worth_bound ymap hy
  let F' : Nat → M := fun k => if h : (xmap.offset.toScalar : Nat) + k < n ∧ (ymap.offset.toScalar : Nat) + k < m then
    F ⟨_, h.1⟩ ⟨_, h.2⟩ else 0
  have e1 := sum_blocks shape.numel F'
  rw [← (IndexType.equivFin (I := FinHTuple shape)).symm.sum_comp]
  have e3 : ∀ e : Fin shape.numel,
      F ⟨(xmap ((IndexType.equivFin (I := FinHTuple shape)).symm e).val).toScalar,
          FinHTupleMap.Lemmas.eval_toScalar_lt_fin xmap _⟩
        ⟨(ymap ((IndexType.equivFin (I := FinHTuple shape)).symm e).val).toScalar,
          FinHTupleMap.Lemmas.eval_toScalar_lt_fin ymap _⟩ = F' e.val := fun e => by
    have px := pos_rowMajor xmap hrx e
    have py := pos_rowMajor ymap hry e
    have hk : (xmap.offset.toScalar : Nat) + e.val < n ∧ (ymap.offset.toScalar : Nat) + e.val < m := by omega
    simp only [F', hk, and_self, dite_true]
    congr 1 <;> exact Fin.ext (by assumption)
  rw [Finset.sum_congr rfl fun e _ => e3 e, ← e1]
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun i _ => ?_
  have hk : (xmap.offset.toScalar : Nat) + (c.val * 4096 + i.val) < n ∧
      (ymap.offset.toScalar : Nat) + (c.val * 4096 + i.val) < m :=
    ⟨Blocks.Lemmas.pos_lt hbx i.isLt, Blocks.Lemmas.pos_lt hby i.isLt⟩
  simp only [F', hk, and_self, dite_true]

section Real

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ]


theorem sumByBlocks_real {q : Rank} {shape : Shape q} {n : Nat} (xs : ℝ^[n]) (xmap : Layout shape h(n))
    (h : Blocks.worth xmap = true) :
    (foldSums (blockSums shape.numel (xmap.offset.toScalar : Nat) (Blocks.Lemmas.worth_bound xmap h) xs))[(0 : Fin 1)]
      = ∑ j : FinHTuple shape, xs.atLayout xmap j := by
  have hr : Layout.isRowMajor xmap = true := by
    simp only [Blocks.worth, Bool.and_eq_true] at h; exact h.1
  rw [getElem_foldSums, foldl_add_real]
  simp only [getElem_blockSums, foldl_add_real]
  have e1 := sum_blocks shape.numel (fun k => ext0 (fun i : Fin n => xs[i]) ((xmap.offset.toScalar : Nat) + k))
  have e2 := sum_rowMajor xmap hr (ext0 (fun i : Fin n => xs[i]))
  have hb := Blocks.Lemmas.worth_bound xmap h
  rw [show (∑ j : FinHTuple shape, xs.atLayout xmap j)
      = ∑ j : FinHTuple shape, ext0 (fun i : Fin n => xs[i]) ((xmap j.val).toScalar : Nat) from
    Finset.sum_congr rfl fun j _ => (ext0_of_lt (fun i : Fin n => xs[i])
      (FinHTupleMap.Lemmas.eval_toScalar_lt_fin xmap j)).symm, e2, ← e1]
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun u _ => ?_
  rw [ext0_of_lt _ (Blocks.Lemmas.pos_lt hb u.isLt)]

theorem dotByBlocks_real {q : Rank} {shape : Shape q} {n m : Nat} (xs : ℝ^[n]) (xmap : Layout shape h(n)) (ys : ℝ^[m])
    (ymap : Layout shape h(m)) (hx : Blocks.worth xmap = true) (hy : Blocks.worth ymap = true) :
    (foldSums (blockDots shape.numel (xmap.offset.toScalar : Nat) (ymap.offset.toScalar : Nat)
      (Blocks.Lemmas.worth_bound xmap hx) (Blocks.Lemmas.worth_bound ymap hy) xs ys))[(0 : Fin 1)]
      = ∑ j : FinHTuple shape, xs.atLayout xmap j * ys.atLayout ymap j := by
  rw [getElem_foldSums, foldl_add_real]
  simp only [getElem_blockDots, foldl_add_real]
  exact sum_blocks_layout2 xmap ymap hx hy (fun a b => xs[a] * ys[b])

end Real

/-! ### The rounding bounds -/

section Rounding

open NumLean.Rounding NumLean.LawfulRoundingROps

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] [ToReal R] [LawfulRoundingROps R]

/-- From `Blocks.min` entries on, the two loops are at most `N - 1` additions deep. -/
theorem depth_le {N : Nat} (h : Blocks.min ≤ N) : Blocks.count N - 1 + (4096 - 1) ≤ N - 1 := by
  simp only [Blocks.count, Blocks.min] at *
  omega

theorem worth_min {q : Rank} {shape : Shape q} {n : Nat} (xmap : Layout shape h(n)) (h : Blocks.worth xmap = true) :
    Blocks.min ≤ shape.numel := by
  simp only [Blocks.worth, Bool.and_eq_true, decide_eq_true_eq] at h; exact h.2

theorem sumByBlocks_error_le {q : Rank} {shape : Shape q} {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n))
    (h : Blocks.worth xmap = true) :
    let N := shape.numel
    let u := unitRoundoff R
    let γ := Rounding.gamma u
    let s := (foldSums (blockSums shape.numel (xmap.offset.toScalar : Nat) (Blocks.Lemmas.worth_bound xmap h) xs))[(0 : Fin 1)]
    let x := fun j : FinHTuple shape => toReal (xs.atLayout xmap j)
    ROps.IsFinite s → Rounding.GammaValid u (N - 1) →
    |toReal s - ∑ j : FinHTuple shape, x j| ≤ γ (N - 1) * ∑ j : FinHTuple shape, |x j| := by
  intro N u γ s x hfin hn
  have hR := isRoundingModel (R := R)
  have hu := hR.u_nonneg
  have hd := depth_le (worth_min xmap h)
  simp only [s, getElem_foldSums, getElem_blockSums] at hfin ⊢
  have key := two_loops_error_le hR (Blocks.count shape.numel) 4096
    (fun c => Nat.min 4096 (shape.numel - c.val * 4096)) (fun c => Nat.min_le_left _ _)
    (fun c i => xs[(⟨(xmap.offset.toScalar : Nat) + (c.val * 4096 + i.val),
      Blocks.Lemmas.pos_lt (Blocks.Lemmas.worth_bound xmap h) i.isLt⟩ : Fin n)])
    (fun c i => toReal xs[(⟨(xmap.offset.toScalar : Nat) + (c.val * 4096 + i.val),
      Blocks.Lemmas.pos_lt (Blocks.Lemmas.worth_bound xmap h) i.isLt⟩ : Fin n)])
    (fun _ _ => 0) (fun _ _ => le_refl 0) (fun c i _ => by simp) hfin (hn.mono hu hd)
  simp only [add_zero, Finset.sum_const_zero] at key
  rw [sum_blocks_layout2 xmap xmap h h (fun a _ => toReal xs[a]),
    sum_blocks_layout2 xmap xmap h h (fun a _ => |toReal xs[a]|)] at key
  refine key.trans (mul_le_mul_of_nonneg_right (gamma_mono hu hd hn)
    (Finset.sum_nonneg fun j _ => abs_nonneg _))

/-- The number of indices of a shape. -/
theorem card_finHTuple {q : Rank} (shape : Shape q) : Fintype.card (FinHTuple shape) = shape.numel := by
  rw [Fintype.card_congr (FinHTuple.equivFin _), Fintype.card_fin]

theorem dotByBlocks_error_le {q : Rank} {shape : Shape q} {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n))
    (ys : R^[m]) (ymap : Layout shape h(m)) (hx : Blocks.worth xmap = true) (hy : Blocks.worth ymap = true) :
    let N := shape.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let s := (foldSums (blockDots shape.numel (xmap.offset.toScalar : Nat) (ymap.offset.toScalar : Nat)
      (Blocks.Lemmas.worth_bound xmap hx) (Blocks.Lemmas.worth_bound ymap hy) xs ys))[(0 : Fin 1)]
    let p := fun j : FinHTuple shape => toReal (xs.atLayout xmap j) * toReal (ys.atLayout ymap j)
    ROps.IsFinite s → Rounding.GammaValid u N →
    |toReal s - ∑ j : FinHTuple shape, p j| ≤
      γ N * ∑ j : FinHTuple shape, |p j| + Rounding.loopUnderflow u η N := by
  intro N u η γ s p hfin hn
  have hR := isRoundingModel (R := R)
  have hu := hR.u_nonneg
  have hη := hR.η_nonneg
  have hd := depth_le (worth_min xmap hx)
  have hbx := Blocks.Lemmas.worth_bound xmap hx
  have hby := Blocks.Lemmas.worth_bound ymap hy
  simp only [s, getElem_foldSums, getElem_blockDots] at hfin ⊢
  have key := two_loops_error_le hR (Blocks.count shape.numel) 4096
    (fun c => Nat.min 4096 (shape.numel - c.val * 4096)) (fun c => Nat.min_le_left _ _)
    (fun c i => xs[(⟨(xmap.offset.toScalar : Nat) + (c.val * 4096 + i.val), Blocks.Lemmas.pos_lt hbx i.isLt⟩ : Fin n)]
      * ys[(⟨(ymap.offset.toScalar : Nat) + (c.val * 4096 + i.val), Blocks.Lemmas.pos_lt hby i.isLt⟩ : Fin m)])
    (fun c i => toReal xs[(⟨(xmap.offset.toScalar : Nat) + (c.val * 4096 + i.val), Blocks.Lemmas.pos_lt hbx i.isLt⟩ : Fin n)]
      * toReal ys[(⟨(ymap.offset.toScalar : Nat) + (c.val * 4096 + i.val), Blocks.Lemmas.pos_lt hby i.isLt⟩ : Fin m)])
    (fun c i => u * |toReal xs[(⟨(xmap.offset.toScalar : Nat) + (c.val * 4096 + i.val), Blocks.Lemmas.pos_lt hbx i.isLt⟩ : Fin n)]
      * toReal ys[(⟨(ymap.offset.toScalar : Nat) + (c.val * 4096 + i.val), Blocks.Lemmas.pos_lt hby i.isLt⟩ : Fin m)]| + η)
    (fun _ _ => by positivity) (fun c i hf => hR.mul_error_le hf) hfin
    (GammaValid.mono hu (m := Blocks.count shape.numel - 1 + (4096 - 1)) (n := shape.numel) (by omega) hn)
  rw [sum_blocks_layout2 xmap ymap hx hy (fun a b => toReal xs[a] * toReal ys[b]),
    sum_blocks_layout2 xmap ymap hx hy (fun a b => |toReal xs[a] * toReal ys[b]| + (u * |toReal xs[a] * toReal ys[b]| + η)),
    sum_blocks_layout2 xmap ymap hx hy (fun a b => u * |toReal xs[a] * toReal ys[b]| + η)] at key
  set k := Blocks.count shape.numel - 1 + (4096 - 1)
  set P := ∑ j : FinHTuple shape, |p j|
  have e2 : ∑ j : FinHTuple shape, (|p j| + (u * |p j| + η)) = (1 + u) * P + N * η := by
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, card_finHTuple,
      nsmul_eq_mul, P, N]
    ring
  have e3 : ∑ j : FinHTuple shape, (u * |p j| + η) = u * P + N * η := by
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, card_finHTuple,
      nsmul_eq_mul, P, N]
  have hP : 0 ≤ P := Finset.sum_nonneg fun j _ => abs_nonneg _
  change |_ - ∑ j : FinHTuple shape, p j| ≤ gamma u k * ∑ j : FinHTuple shape, (|p j| + (u * |p j| + η))
    + ∑ j : FinHTuple shape, (u * |p j| + η) at key
  rw [e2, e3] at key
  refine key.trans ?_
  have hk1 : k + 1 ≤ N := by omega
  have hvk : GammaValid u (k + 1) := hn.mono hu hk1
  have hs := gamma_succ hu hvk
  have hm1 : gamma u (k + 1) ≤ gamma u N := gamma_mono hu hk1 hn
  have hm2 : gamma u k ≤ gamma u (N - 1) := gamma_mono hu (by omega) (GammaValid.mono hu (m := N - 1) (n := N) (by omega) hn)
  have gk := gamma_nonneg hu (GammaValid.mono hu (m := k) (n := k + 1) (by omega) hvk)
  have hNη : 0 ≤ (N : ℝ) * η := by positivity
  unfold loopUnderflow
  nlinarith [mul_le_mul_of_nonneg_right hm2 hNη, mul_le_mul_of_nonneg_right (hs.trans hm1) hP]

end Rounding

end NumLean.KernelLang.Ops.Internal.Blocks
