module

public import NumLean.Kernel.Ops.ReduceDense
public import NumLean.Kernel.Ops.ReduceLemmas
public import NumLean.Interface.TensorAlgebraLemmas
public import Mathlib.Data.Fintype.BigOperators

/-!
# Reductions of a matrix stored by columns: the theorems

About `Ops/ReduceDense.lean`:

* `Layout.denseIdx`: the index `(a, b)` of a matrix stored by columns as the position `a + b I` of the contiguous
  range; `Layout.Lemmas.denseIdx_bijective`; `Layout.Lemmas.atLayout_denseRange`: the entry of the matrix at
  `(a, b)` is the entry of the range at `a + b I`;
* `Layout.Lemmas.sum_denseIdx`: a sum over the indices of the matrix is the sum over the range;
* `Ops.Lemmas.sumByChunksDense_eq_tensorSum`, `dotByChunksDense_eq_tensorDot`: over `ℝ` NumLean's `tensorSum`, `tensorDot`.

The rounding bounds are in `Ring/ReduceDenseLemmas.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- **The position in the contiguous range of the index `(a, b)` of a matrix stored by columns**: `a + b I`. -/
def Layout.denseIdx {I K : Nat} : FinHTuple h(I, K) → FinHTuple h(I * K)
  | ⟨.prod (.leaf a) (.leaf b), h⟩ =>
    ⟨.leaf (a + b * I), by
      have ha : a < I := h.1
      have hb : b < K := h.2
      show a + b * I < I * K
      have : b * I + I ≤ K * I := by
        have := Nat.mul_le_mul_right I (show b + 1 ≤ K by omega)
        rwa [Nat.add_mul, Nat.one_mul] at this
      rw [Nat.mul_comm I K]
      omega⟩

/-- `Layout.denseIdx` is a bijection: the positions `a + b I` with `a < I`, `b < K` are `0, …, I K - 1`, each once. -/
theorem Layout.Lemmas.denseIdx_bijective (I K : Nat) : Function.Bijective (Layout.denseIdx (I := I) (K := K)) := by
  constructor
  · intro j j' hjj
    obtain ⟨v, hv⟩ := j
    obtain ⟨v', hv'⟩ := j'
    cases v with | prod x y => cases x with | leaf a => cases y with | leaf b =>
    cases v' with | prod x' y' => cases x' with | leaf a' => cases y' with | leaf b' =>
    have ha : a < I := hv.1
    have ha' : a' < I := hv'.1
    simp only [Layout.denseIdx, FinHTuple.mk.injEq, HTuple.leaf.injEq] at hjj
    have e1 : (a + b * I) % I = a := by rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha]
    have e2 : (a' + b' * I) % I = a' := by rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha']
    have hI : 0 < I := by omega
    have e3 : (a + b * I) / I = b := by rw [Nat.add_mul_div_right _ _ hI, Nat.div_eq_of_lt ha, Nat.zero_add]
    have e4 : (a' + b' * I) / I = b' := by rw [Nat.add_mul_div_right _ _ hI, Nat.div_eq_of_lt ha', Nat.zero_add]
    have haa : a = a' := by rw [← e1, ← e2, hjj]
    have hbb : b = b' := by rw [← e3, ← e4, hjj]
    subst haa; subst hbb
    rfl
  · intro k
    obtain ⟨v, hv⟩ := k
    cases v with | leaf c =>
    have hc : c < I * K := hv
    have hI : 0 < I := Nat.pos_of_ne_zero fun h => by subst h; simp at hc
    refine ⟨⟨.prod (.leaf (c % I)) (.leaf (c / I)), ⟨Nat.mod_lt _ hI, Nat.div_lt_of_lt_mul hc⟩⟩, ?_⟩
    show (⟨.leaf (c % I + c / I * I), _⟩ : FinHTuple h(I * K)) = ⟨.leaf c, hv⟩
    congr 2
    exact Nat.mod_add_div' c I

/-- **The entry of a matrix stored by columns at `(a, b)` is the entry of its range at `a + b I`.** -/
theorem Layout.Lemmas.atLayout_denseRange {X Xs : Type} [HasDefaultFlatRepr X Xs] [ArrayType Xs X] {I K m : Nat}
    (xs : Tensor X (Fin m))
    (l : Layout (.prod (.leaf I) (.leaf K)) h(m)) (h : Layout.colDense l = true) (j : FinHTuple h(I, K)) :
    xs.atLayout l j = xs.atLayout (Layout.denseRange l h) (Layout.denseIdx j) := by
  obtain ⟨v, hv⟩ := j
  cases v with | prod x y => cases x with | leaf a => cases y with | leaf b =>
  unfold Tensor.atLayout
  congr 1
  have hp := Layout.Lemmas.pos_mat l a b
  have h' := h
  simp only [Layout.colDense, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h'
  rw [h'.1.2, h'.2] at hp
  have hr : (((Layout.denseRange l h).eval (.leaf (a + b * I))).toScalar : Nat)
      = (l.offset.toScalar : Nat) + (a + b * I) := by
    have hv := Layout.Lemmas.pos_vec (Layout.denseRange l h) (a + b * I)
    have e1 : Layout.offZ (Layout.denseRange l h) = ((l.offset.toScalar : Nat) : Int) := rfl
    have e2 : Layout.leafStride (Layout.denseRange l h) = 1 := rfl
    rw [e1, e2] at hv
    have : ((((Layout.denseRange l h).eval (.leaf (a + b * I))).toScalar : Nat) : Int)
        = (((l.offset.toScalar : Nat) + (a + b * I) : Nat) : Int) := by rw [hv]; push_cast; ring
    exact_mod_cast this
  have ho : Layout.offZ l = ((l.offset.toScalar : Nat) : Int) := rfl
  rw [ho] at hp
  show (l.eval (.prod (.leaf a) (.leaf b))).toScalar = ((Layout.denseRange l h).eval (.leaf (a + b * I))).toScalar
  rw [hr]
  have : (((l.eval (.prod (.leaf a) (.leaf b))).toScalar : Nat) : Int)
      = (((l.offset.toScalar : Nat) + (a + b * I) : Nat) : Int) := by rw [hp]; push_cast; ring
  exact_mod_cast this

/-- **A sum over the indices of a matrix stored by columns is the sum over its range**, of any function of the
position in the range. -/
theorem Layout.Lemmas.sum_denseIdx {β : Type} [AddCommMonoid β] (I K : Nat) (G : FinHTuple h(I * K) → β) :
    ∑ j : FinHTuple h(I, K), G (Layout.denseIdx j) = ∑ k : FinHTuple h(I * K), G k :=
  Fintype.sum_bijective _ (Layout.Lemmas.denseIdx_bijective I K) _ _ fun _ => rfl

namespace Ops.Lemmas

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ] [TensorRingOps Rs ℝ] [LawfulTensorRingOps Rs ℝ]

/-- Over `ℝ`, `sumByChunksDenseMat` is NumLean's `tensorSum`. -/
theorem sumByChunksDenseMat_eq_tensorSum {shape : Shape (.prod .leaf .leaf)} {n : Nat} (xs : ℝ^[n]) (xmap : Layout shape h(n)) : (sumByChunksDenseMat xs xmap)[(0 : Fin 1)] = TensorRingOps.tensorSum (Ks := Rs) xs xmap := by
  match shape, xmap with
  | .prod (.leaf I) (.leaf K), xmap =>
    by_cases h : Layout.colDense xmap = true
    · simp only [sumByChunksDenseMat, h, dite_true]
      rw [sumByChunks_eq_tensorSum (Rs := Rs), TensorRingOps.tensorSum_eq_sum, TensorRingOps.tensorSum_eq_sum,
        ← Layout.Lemmas.sum_denseIdx]
      refine Finset.sum_congr rfl fun j _ => ?_
      exact (Layout.Lemmas.atLayout_denseRange xs xmap h j).symm
    · simp only [sumByChunksDenseMat, h, dite_false, Bool.false_eq_true]
      exact sumByChunks_eq_tensorSum xs _

/-- **Over `ℝ`, `sumByChunksDense` is NumLean's `tensorSum`**: for a matrix stored by columns the sum over the range is the sum
over the matrix (the same entries); otherwise `sumByChunks_eq_tensorSum`. -/
theorem sumByChunksDense_eq_tensorSum {q : Rank} {shape : Shape q} {n : Nat} (xs : ℝ^[n]) (xmap : Layout shape h(n)) : (sumByChunksDense xs xmap)[(0 : Fin 1)] = TensorRingOps.tensorSum (Ks := Rs) xs xmap := by
  unfold sumByChunksDense
  split
  · exact sumByChunksDenseMat_eq_tensorSum xs _
  · exact sumByChunks_eq_tensorSum xs _

/-- Over `ℝ`, `dotByChunksDenseMat` is NumLean's `tensorDot` (where `star` is the identity). -/
theorem dotByChunksDenseMat_eq_tensorDot (hstar : ∀ x : ℝ, star x = x) {shape : Shape (.prod .leaf .leaf)} {n m : Nat}
    (xs : ℝ^[n]) (xmap : Layout shape h(n)) (ys : ℝ^[m]) (ymap : Layout shape h(m)) :
    (dotByChunksDenseMat xs xmap ys ymap)[(0 : Fin 1)] = TensorRingOps.tensorDot (Ks := Rs) xs xmap ys ymap := by
  match shape, xmap, ymap with
  | .prod (.leaf I) (.leaf K), xmap, ymap =>
    by_cases h : Layout.colDense xmap = true ∧ Layout.colDense ymap = true
    · simp only [dotByChunksDenseMat, h, and_self, dite_true]
      rw [dotByChunks_eq_tensorDot (Rs := Rs) hstar, TensorRingOps.tensorDot_eq_sum, TensorRingOps.tensorDot_eq_sum,
        ← Layout.Lemmas.sum_denseIdx]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [show xs[xmap j] = xs.atLayout xmap j from rfl, show ys[ymap j] = ys.atLayout ymap j from rfl,
        Layout.Lemmas.atLayout_denseRange xs xmap h.1 j, Layout.Lemmas.atLayout_denseRange ys ymap h.2 j]
      rfl
    · rw [show dotByChunksDenseMat xs xmap ys ymap = dotByChunks xs xmap ys ymap from dite_eq_right h]
      exact dotByChunks_eq_tensorDot hstar xs _ ys _

/-- **Over `ℝ`, `dotByChunksDense` is NumLean's `tensorDot`** (where `star` is the identity). -/
theorem dotByChunksDense_eq_tensorDot (hstar : ∀ x : ℝ, star x = x) {q : Rank} {shape : Shape q} {n m : Nat} (xs : ℝ^[n])
    (xmap : Layout shape h(n)) (ys : ℝ^[m]) (ymap : Layout shape h(m)) :
    (dotByChunksDense xs xmap ys ymap)[(0 : Fin 1)] = TensorRingOps.tensorDot (Ks := Rs) xs xmap ys ymap := by
  unfold dotByChunksDense
  split
  · exact dotByChunksDenseMat_eq_tensorDot hstar xs _ ys _
  · exact dotByChunks_eq_tensorDot hstar xs _ ys _

end Ops.Lemmas

end NumLean.KernelLang
