/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Ops.ReduceBlocks
public import NumLean.Kernel.OfFnLemmas
public import NumLean.Kernel.Ops.ReduceDenseLemmas
public import NumLean.Kernel.Ring.ReduceDenseLemmas
public import NumLean.Mathlib.Algebra.BigOperators.Blocks

/-!
# The threaded sum and dot product of the host: the proofs

The entries of the launches, in every model: the fold of the partial sums of the lanes is a loop over the
`4 ⌈N / 4096⌉` partials of loops of `1024` terms, the term `u` of the partial `v` the entry `v 1024 + u` of the range,
`0` from `N` on (`getElem_foldSums_blockSums`, `getElem_foldSums_blockDots`; the component of a fold of small-tensor
additions is the fold of the component additions, `getElem_foldl_ofFn1`). The partials cut the range `0, …, N - 1`
(`Finset.sum_range_blocks_mul`), and a row-major layout is the range from its offset (`sum_rowMajor`), so over `ℝ` the
operations are the sums of NumLean (`sum_lanes_layout2`). On floats the bounds of `LawfulRoundingTensorRingOps`, from
the loop bounds of `Mathlib/Rounding/Loop.lean`: a partial is a loop of `1024` additions, the partials a loop of
`4 ⌈N / 4096⌉`, and `4 ⌈N / 4096⌉ - 1 + 1023 ≤ N - 1` from `Blocks.min` on (`two_loops_error_le`).
-/

@[expose] public section

namespace NumLean.KernelLang.Ops.Internal.Blocks

open NumLean.Tensor

/-! ### The blocks cut the range -/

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

section SmallFold

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- **The component `k` of a fold of small-tensor additions** is the fold of the additions of the components `k`. -/
theorem getElem_foldl_ofFn1 [Add R] [Zero R] {n : Nat} (L : Nat) (t : Fin L → Fin n → R) (k : Fin n) :
    (Fin.foldl L (fun (acc : R^⟦n⟧) u => acc + SmallTensor.ofFn1 (t u)) 0)[k]
      = Fin.foldl L (fun a u => a + t u k) 0 := by
  induction L with
  | zero => exact SmallTensor.Lemmas.getElem_zero _
  | succ L ih =>
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last]
    rw [show ∀ x y : R^⟦n⟧, (x + y)[k] = x[k] + y[k] from fun x y => SmallTensor.Lemmas.getElem_add x y _,
      show (SmallTensor.ofFn1 (t (Fin.last L)) : R^⟦n⟧)[k] = t (Fin.last L) k from
        SmallTensor.Lemmas.getElem_ofFn1 _ k.val k.isLt, ih (fun u => t u.castSucc)]

/-- The component `v % 4` of a small tensor of four, by the tests of `foldSums`. -/
theorem comp4 (q : R^⟦4⟧) (v : Nat) :
    (if v % 4 = 0 then q[(0 : Fin 4)] else if v % 4 = 1 then q[(1 : Fin 4)]
      else if v % 4 = 2 then q[(2 : Fin 4)] else q[(3 : Fin 4)]) = q[(⟨v % 4, Nat.mod_lt _ (by decide)⟩ : Fin 4)] := by
  obtain h | h | h | h : v % 4 = 0 ∨ v % 4 = 1 ∨ v % 4 = 2 ∨ v % 4 = 3 := by omega
  · rw [show (⟨v % 4, Nat.mod_lt _ (by decide)⟩ : Fin 4) = 0 from Fin.ext h]; simp [h]
  · rw [show (⟨v % 4, Nat.mod_lt _ (by decide)⟩ : Fin 4) = 1 from Fin.ext h]; simp [h]
  · rw [show (⟨v % 4, Nat.mod_lt _ (by decide)⟩ : Fin 4) = 2 from Fin.ext h]; simp [h]
  · rw [show (⟨v % 4, Nat.mod_lt _ (by decide)⟩ : Fin 4) = 3 from Fin.ext h]; simp [h]

end SmallFold

section Generic

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- The term `u` of the partial `v` of the sum of the range `off, …, off + N - 1` of `xs`: `0` from `N` on. -/
def term {n : Nat} (N off : Nat) (h : off + N ≤ n) (xs : R^[n]) (v u : Nat) : R :=
  if hu : v * 1024 + u < N then xs[(⟨off + (v * 1024 + u), Blocks.Lemmas.lane_lt h hu⟩ : Fin n)] else 0

/-- The term `u` of the partial `v` of the dot product: the rounded product, `0` from `N` on. -/
def termDot {n m : Nat} (N xo yo : Nat) (hx : xo + N ≤ n) (hy : yo + N ≤ m) (xs : R^[n]) (ys : R^[m])
    (v u : Nat) : R :=
  if hu : v * 1024 + u < N then
    xs[(⟨xo + (v * 1024 + u), Blocks.Lemmas.lane_lt hx hu⟩ : Fin n)]
      * ys[(⟨yo + (v * 1024 + u), Blocks.Lemmas.lane_lt hy hu⟩ : Fin m)] else 0

/-- **The fold of the partial sums of the lanes**, in every model: the loop over the `4 ⌈N / 4096⌉` partials of the
loops of their `1024` terms. -/
theorem getElem_foldSums_blockSums {n : Nat} (N off : Nat) (h : off + N ≤ n) (xs : R^[n]) :
    (foldSums (blockSums N off h xs))[(0 : Fin 1)] = Fin.foldl (Blocks.count N * 4) (fun acc v =>
      acc + Fin.foldl 1024 (fun a u => a + term N off h xs v.val u.val) 0) 0 := by
  unfold foldSums
  rw [Tensor.Lemmas.getElem_ofFnK]
  refine congrArg (fun f => Fin.foldl (Blocks.count N * 4) f 0) (funext fun acc => funext fun v => ?_)
  show acc + _ = acc + _
  rw [comp4]
  unfold blockSums
  rw [Tensor.Lemmas.getElem_ofFnK, getElem_foldl_ofFn1]
  have key : ∀ a, a = v.val → ∀ u : Fin 1024,
      (if hu : a * 1024 + u.val < N then xs[(⟨off + (a * 1024 + u.val), Blocks.Lemmas.lane_lt h hu⟩ : Fin n)] else 0)
        = term N off h xs v.val u.val := by
    rintro a rfl u; rfl
  exact congrArg (acc + ·) (congrArg (fun f => Fin.foldl 1024 f 0) (funext fun a => funext fun u =>
    congrArg (a + ·) (key (v.val / 4 * 4 + v.val % 4) (Nat.div_add_mod' v.val 4) u)))

/-- **The fold of the partial dot products of the lanes**, in every model, as `getElem_foldSums_blockSums`. -/
theorem getElem_foldSums_blockDots {n m : Nat} (N xo yo : Nat) (hx : xo + N ≤ n) (hy : yo + N ≤ m) (xs : R^[n])
    (ys : R^[m]) :
    (foldSums (blockDots N xo yo hx hy xs ys))[(0 : Fin 1)] = Fin.foldl (Blocks.count N * 4) (fun acc v =>
      acc + Fin.foldl 1024 (fun a u => a + termDot N xo yo hx hy xs ys v.val u.val) 0) 0 := by
  unfold foldSums
  rw [Tensor.Lemmas.getElem_ofFnK]
  refine congrArg (fun f => Fin.foldl (Blocks.count N * 4) f 0) (funext fun acc => funext fun v => ?_)
  show acc + _ = acc + _
  rw [comp4]
  unfold blockDots
  rw [Tensor.Lemmas.getElem_ofFnK, getElem_foldl_ofFn1]
  have key : ∀ a, a = v.val → ∀ u : Fin 1024,
      (if hu : a * 1024 + u.val < N then xs[(⟨xo + (a * 1024 + u.val), Blocks.Lemmas.lane_lt hx hu⟩ : Fin n)]
          * ys[(⟨yo + (a * 1024 + u.val), Blocks.Lemmas.lane_lt hy hu⟩ : Fin m)] else 0)
        = termDot N xo yo hx hy xs ys v.val u.val := by
    rintro a rfl u; rfl
  exact congrArg (acc + ·) (congrArg (fun f => Fin.foldl 1024 f 0) (funext fun a => funext fun u =>
    congrArg (a + ·) (key (v.val / 4 * 4 + v.val % 4) (Nat.div_add_mod' v.val 4) u)))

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

/-- **The partials of two row-major layouts are their indices**: a sum over the partials of the lanes and their
terms of a function of the two entries (`0` from `N` on) is the sum over the indices of the shape. -/
theorem sum_lanes_layout2 {M : Type} [AddCommMonoid M] {q : Rank} {shape : Shape q} {n m : Nat}
    (xmap : Layout shape h(n)) (ymap : Layout shape h(m)) (hx : Blocks.worth xmap = true)
    (hy : Blocks.worth ymap = true) (F : Fin n → Fin m → M) :
    ∑ v : Fin (Blocks.count shape.numel * 4), ∑ u : Fin 1024,
        (if hu : v.val * 1024 + u.val < shape.numel then
          F ⟨(xmap.offset.toScalar : Nat) + (v.val * 1024 + u.val),
              Blocks.Lemmas.lane_lt (Blocks.Lemmas.worth_bound xmap hx) hu⟩
            ⟨(ymap.offset.toScalar : Nat) + (v.val * 1024 + u.val),
              Blocks.Lemmas.lane_lt (Blocks.Lemmas.worth_bound ymap hy) hu⟩ else 0)
      = ∑ j : FinHTuple shape, F ⟨(xmap j.val).toScalar, FinHTupleMap.Lemmas.eval_toScalar_lt_fin xmap j⟩
          ⟨(ymap j.val).toScalar, FinHTupleMap.Lemmas.eval_toScalar_lt_fin ymap j⟩ := by
  have hrx : Layout.isRowMajor xmap = true := by simp only [Blocks.worth, Bool.and_eq_true] at hx; exact hx.2
  have hry : Layout.isRowMajor ymap = true := by simp only [Blocks.worth, Bool.and_eq_true] at hy; exact hy.2
  have hbx := Blocks.Lemmas.worth_bound xmap hx
  have hby := Blocks.Lemmas.worth_bound ymap hy
  set N := shape.numel
  let F' : Nat → M := fun k => if h : k < N then F ⟨(xmap.offset.toScalar : Nat) + k, by omega⟩
    ⟨(ymap.offset.toScalar : Nat) + k, by omega⟩ else 0
  -- the terms are `F'` at the position in the range
  have e1 : ∀ (v : Fin (Blocks.count N * 4)) (u : Fin 1024),
      (if hu : v.val * 1024 + u.val < N then
          F ⟨(xmap.offset.toScalar : Nat) + (v.val * 1024 + u.val), Blocks.Lemmas.lane_lt hbx hu⟩
            ⟨(ymap.offset.toScalar : Nat) + (v.val * 1024 + u.val), Blocks.Lemmas.lane_lt hby hu⟩ else 0)
        = F' (v.val * 1024 + u.val) := fun v u => rfl
  rw [Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun u _ => e1 v u]
  rw [Fin.sum_univ_eq_sum_range (fun c => ∑ u : Fin 1024, F' (c * 1024 + u.val)),
    Finset.sum_congr rfl fun c _ => Fin.sum_univ_eq_sum_range (fun u => F' (c * 1024 + u)) 1024,
    Finset.sum_range_blocks_mul 1024 (Blocks.count N * 4) F']
  -- the range past `N` adds `0`
  have hle : N ≤ Blocks.count N * 4 * 1024 := by simp only [Blocks.count]; omega
  obtain ⟨d, hd⟩ : ∃ d, Blocks.count N * 4 * 1024 = N + d := ⟨_, (Nat.add_sub_cancel' hle).symm⟩
  rw [hd, Finset.sum_range_add,
    Finset.sum_eq_zero (s := Finset.range d) fun e _ => by simp [F'], add_zero,
    ← Fin.sum_univ_eq_sum_range F' N]
  rw [← (IndexType.equivFin (I := FinHTuple shape)).symm.sum_comp]
  refine Finset.sum_congr rfl fun e _ => ?_
  have px : ((xmap ((IndexType.equivFin (I := FinHTuple shape)).symm e).val).toScalar : Nat)
      = (xmap.offset.toScalar : Nat) + e.val := pos_rowMajor xmap hrx e
  have py : ((ymap ((IndexType.equivFin (I := FinHTuple shape)).symm e).val).toScalar : Nat)
      = (ymap.offset.toScalar : Nat) + e.val := pos_rowMajor ymap hry e
  simp only [F', e.isLt, dite_true]
  congr 1 <;> exact Fin.ext (by simp only []; omega)

section Real

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ]

theorem sumByBlocks_real {q : Rank} {shape : Shape q} {n : Nat} (xs : ℝ^[n]) (xmap : Layout shape h(n))
    (h : Blocks.worth xmap = true) :
    (foldSums (blockSums shape.numel (xmap.offset.toScalar : Nat) (Blocks.Lemmas.worth_bound xmap h) xs))[(0 : Fin 1)]
      = ∑ j : FinHTuple shape, xs.atLayout xmap j := by
  rw [getElem_foldSums_blockSums, Fin.foldl_add_eq_sum]
  simp only [Fin.foldl_add_eq_sum]
  exact sum_lanes_layout2 xmap xmap h h (fun a _ => xs[a])

theorem dotByBlocks_real {q : Rank} {shape : Shape q} {n m : Nat} (xs : ℝ^[n]) (xmap : Layout shape h(n)) (ys : ℝ^[m])
    (ymap : Layout shape h(m)) (hx : Blocks.worth xmap = true) (hy : Blocks.worth ymap = true) :
    (foldSums (blockDots shape.numel (xmap.offset.toScalar : Nat) (ymap.offset.toScalar : Nat)
      (Blocks.Lemmas.worth_bound xmap hx) (Blocks.Lemmas.worth_bound ymap hy) xs ys))[(0 : Fin 1)]
      = ∑ j : FinHTuple shape, xs.atLayout xmap j * ys.atLayout ymap j := by
  rw [getElem_foldSums_blockDots, Fin.foldl_add_eq_sum]
  simp only [Fin.foldl_add_eq_sum]
  exact sum_lanes_layout2 xmap ymap hx hy (fun a b => xs[a] * ys[b])

end Real

/-! ### The rounding bounds -/

section Rounding

open NumLean.Rounding NumLean.LawfulRoundingROps

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] [ToReal R] [LawfulRoundingROps R]

/-- From `Blocks.min` entries on, the two loops are at most `N - 1` additions deep. -/
theorem depth_le {N : Nat} (h : Blocks.min ≤ N) : Blocks.count N * 4 - 1 + (1024 - 1) + 1 ≤ N := by
  simp only [Blocks.count, Blocks.min] at *
  omega

/-- `|d| = |x|` when `d` is `x` or `0`, `0` otherwise: the absolute value of a term of a partial. -/
theorem abs_dite_zero {p : Prop} [Decidable p] (a : p → ℝ) :
    |(if h : p then a h else 0)| = if h : p then |a h| else 0 := by
  split <;> simp

theorem worth_min {q : Rank} {shape : Shape q} {n : Nat} (xmap : Layout shape h(n)) (h : Blocks.worth xmap = true) :
    Blocks.min ≤ shape.numel := by
  simp only [Blocks.worth, Bool.and_eq_true, decide_eq_true_eq] at h; exact h.1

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
  have hb := Blocks.Lemmas.worth_bound xmap h
  simp only [s, getElem_foldSums_blockSums] at hfin ⊢
  have key := two_loops_error_le hR (Blocks.count shape.numel * 4) 1024 (fun _ => 1024) (fun _ => le_refl _)
    (fun v i => term shape.numel (xmap.offset.toScalar : Nat) hb xs v.val i.val)
    (fun v i => if hi : v.val * 1024 + i.val < shape.numel then
      toReal xs[(⟨(xmap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hb hi⟩ : Fin n)] else 0)
    (fun _ _ => 0) (fun _ _ => le_refl 0)
    (fun v i _ => by unfold term; split <;> simp [toReal_zero]) hfin (hn.mono hu (by omega))
  simp only [add_zero, Finset.sum_const_zero, abs_dite_zero] at key
  rw [sum_lanes_layout2 xmap xmap h h (fun a _ => toReal xs[a]),
    sum_lanes_layout2 xmap xmap h h (fun a _ => |toReal xs[a]|)] at key
  refine key.trans (mul_le_mul_of_nonneg_right (gamma_mono hu (by omega) hn)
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
  simp only [s, getElem_foldSums_blockDots] at hfin ⊢
  -- the real product of a term, and its bound, `0` from `N` on
  let P : (v : Fin (Blocks.count shape.numel * 4)) → Fin 1024 → ℝ := fun v i =>
    if hi : v.val * 1024 + i.val < shape.numel then
      toReal xs[(⟨(xmap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hbx hi⟩ : Fin n)]
        * toReal ys[(⟨(ymap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hby hi⟩ : Fin m)]
    else 0
  let E : (v : Fin (Blocks.count shape.numel * 4)) → Fin 1024 → ℝ := fun v i =>
    if hi : v.val * 1024 + i.val < shape.numel then
      u * |toReal xs[(⟨(xmap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hbx hi⟩ : Fin n)]
        * toReal ys[(⟨(ymap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hby hi⟩ : Fin m)]| + η
    else 0
  have hE : ∀ v i, 0 ≤ E v i := fun v i => by simp only [E]; split <;> positivity
  have hleaf : ∀ v i, ROps.IsFinite (termDot shape.numel (xmap.offset.toScalar : Nat) (ymap.offset.toScalar : Nat)
      hbx hby xs ys v.val i.val) → |toReal (termDot shape.numel (xmap.offset.toScalar : Nat)
        (ymap.offset.toScalar : Nat) hbx hby xs ys v.val i.val) - P v i| ≤ E v i := fun v i hf => by
    simp only [P, E]
    unfold termDot at hf ⊢
    split
    · rename_i hi
      simp only [hi, dite_true] at hf
      exact hR.mul_error_le hf
    · simp [toReal_zero]
  have key := two_loops_error_le hR (Blocks.count shape.numel * 4) 1024 (fun _ => 1024) (fun _ => le_refl _)
    (fun v i => termDot shape.numel (xmap.offset.toScalar : Nat) (ymap.offset.toScalar : Nat) hbx hby xs ys
      v.val i.val) P E hE hleaf hfin
    (GammaValid.mono hu (m := Blocks.count shape.numel * 4 - 1 + (1024 - 1)) (n := shape.numel) (by omega) hn)
  have eP : ∀ v i, P v i = if hi : v.val * 1024 + i.val < shape.numel then
      toReal xs[(⟨(xmap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hbx hi⟩ : Fin n)]
        * toReal ys[(⟨(ymap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hby hi⟩ : Fin m)]
      else 0 := fun _ _ => rfl
  have eA : ∀ v i, |P v i| + E v i = if hi : v.val * 1024 + i.val < shape.numel then
      |toReal xs[(⟨(xmap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hbx hi⟩ : Fin n)]
        * toReal ys[(⟨(ymap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hby hi⟩ : Fin m)]|
      + (u * |toReal xs[(⟨(xmap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hbx hi⟩ : Fin n)]
        * toReal ys[(⟨(ymap.offset.toScalar : Nat) + (v.val * 1024 + i.val), Blocks.Lemmas.lane_lt hby hi⟩ : Fin m)]| + η)
      else 0 := fun v i => by simp only [P, E]; split <;> simp
  rw [Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun i _ => eP v i,
    Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun i _ => eA v i,
    sum_lanes_layout2 xmap ymap hx hy (fun a b => toReal xs[a] * toReal ys[b]),
    sum_lanes_layout2 xmap ymap hx hy (fun a b => |toReal xs[a] * toReal ys[b]| + (u * |toReal xs[a] * toReal ys[b]| + η)),
    sum_lanes_layout2 xmap ymap hx hy (fun a b => u * |toReal xs[a] * toReal ys[b]| + η)] at key
  set k := Blocks.count shape.numel * 4 - 1 + (1024 - 1)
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
