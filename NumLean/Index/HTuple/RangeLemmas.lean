/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Index.HTuple.Notation
public import NumLean.Mathlib.Data.Nat.Block
public import NumLean.Index.HTuple.Range

/-!
# Lemmas on ranges of hierarchical tuples

The simp lemmas of `HTuple.numel` and `numel_eq_prod` (the product of the leaves), `dot_map_mul_left`, the
agreement of `rowMajorIndex`, `colMajorIndex` with the dot product against their strides, the lemmas on the
membership in `lo...hi` (`lt_of_mem_zero_range`, `mem_zero_iff_lt`, `mem_prod_iff`, `mem_rco_mono`, …) and on
`Range.card` and `Range.linearIndex`. They are tagged `grind_htuple_order` where the tactic in
`NumLean/Tactic/GetTensorElem.lean` uses them. It serves `NumLean/Index/HTuple/Range.lean`.
-/

@[expose] public section

namespace NumLean

namespace HTuple

/-- The number of indices of one axis is its extent. Proved by a rewrite, not `rfl`, on purpose: `simp` then
rewrites `h(n).numel` where it stands alone, but not inside the implicit arguments of a term whose instances mention
it (as `Tensor.ofFn f : Tensor (R^⟦n⟧) I` does through `HasFlatRepr (R^⟦n⟧) Ks h(n).numel`); a rewrite there would
leave a term that is type-correct only at default transparency, on which `rw` and `simp` find no lemma. -/
@[simp]
theorem Lemmas.numel_leaf (n : Nat) : (h(n) : HTuple Nat .leaf).numel = n := by rw [HTuple.numel]

open NumLean.HTuple.Lemmas

/-- The number of indices of no axis. A rewrite, not `rfl`, as `numel_leaf`. -/
@[simp]
theorem Lemmas.numel_unit : (h() : HTuple Nat .unit).numel = 1 := by rw [HTuple.numel]

/-- The number of indices of a product of shapes. A rewrite, not `rfl`, as `numel_leaf`: `simp` leaves the extent
`h(m, p).numel` inside the implicit arguments of `Tensor.ofFn f : Tensor (R^⟦m, p⟧) I`. -/
@[simp]
theorem Lemmas.numel_prod {p q : Profile} (ns : HTuple Nat p) (ms : HTuple Nat q) :
    (HTuple.prod ns ms).numel = ns.numel * ms.numel := by rw [HTuple.numel]

/-- The number of indices of a shape is the product of its leaves. -/
theorem Lemmas.numel_eq_prod {p : Profile} (s : HTuple Nat p) : s.numel = s.toList.prod := by
  induction s with
  | unit => rfl
  | leaf n => simp [HTuple.numel, HTuple.toList]
  | prod l r hl hr => simp [HTuple.numel, hl, hr]

@[simp]
theorem Lemmas.rowMajorIndex_prod_leaf_leaf (i j n m : Nat) :
    (HTuple.prod (HTuple.leaf i) (HTuple.leaf j)).rowMajorIndex
      (HTuple.prod (HTuple.leaf n) (HTuple.leaf m)) = j + m * i := rfl

theorem Lemmas.dot_map_mul_left (n : Nat) {p : Profile} (i stride : HTuple Nat p) :
    i.dot (stride.map (fun x => n * x)) = n * i.dot stride := by
  induction p with
  | unit =>
      cases i
      cases stride
      rfl
  | leaf =>
      cases i with | leaf i =>
      cases stride with | leaf stride =>
      change i * (n * stride) = n * (i * stride)
      ac_rfl
  | prod p q hp hq =>
      cases i with | prod il ir =>
      cases stride with | prod sl sr =>
      change il.dot (sl.map (fun x => n * x)) + ir.dot (sr.map (fun x => n * x)) =
        n * (il.dot sl + ir.dot sr)
      rw [hp il sl, hq ir sr, Nat.left_distrib]

/-- Recursive row-major indexing agrees with evaluating against the row-major stride. -/
theorem Lemmas.rowMajorIndex_eq_dot_rowMajorStride {p : Profile} (i shape : HTuple Nat p) :
    rowMajorIndex i shape = i.dot (rowMajorStride shape) := by
  induction p with
  | unit =>
      cases i
      cases shape
      simp [rowMajorIndex, rowMajorStride, dot, dotWith]
  | leaf =>
      cases i with | leaf i =>
      cases shape with | leaf shape =>
      simp [rowMajorIndex, rowMajorStride, dot, dotWith]
  | prod p q hp hq =>
      cases i with | prod il ir =>
      cases shape with | prod sl sr =>
      change rowMajorIndex ir sr + sr.numel * rowMajorIndex il sl =
        il.dot ((rowMajorStride sl).map (fun x => sr.numel * x)) + ir.dot (rowMajorStride sr)
      rw [hp il sl, hq ir sr, dot_map_mul_left]
      omega

/-- Recursive column-major indexing agrees with evaluating against the column-major stride. -/
theorem Lemmas.colMajorIndex_eq_dot_colMajorStride {p : Profile} (i shape : HTuple Nat p) :
    colMajorIndex i shape = i.dot (colMajorStride shape) := by
  induction p with
  | unit =>
      cases i
      cases shape
      simp [colMajorIndex, colMajorStride, dot, dotWith]
  | leaf =>
      cases i with | leaf i =>
      cases shape with | leaf shape =>
      simp [colMajorIndex, colMajorStride, dot, dotWith]
  | prod p q hp hq =>
      cases i with | prod il ir =>
      cases shape with | prod sl sr =>
      change colMajorIndex il sl + sl.numel * colMajorIndex ir sr =
        il.dot (colMajorStride sl) + ir.dot ((colMajorStride sr).map (fun x => sl.numel * x))
      rw [hp il sl, hq ir sr, dot_map_mul_left]

variable {α : Type u}

private theorem Lemmas.sub_zero_nat {p : Profile} (x : HTuple Nat p) : x - 0 = x := by
  induction p with
  | unit =>
      cases x
      rfl
  | leaf =>
      cases x with | leaf x => simp
  | prod p q hp hq =>
      cases x with | prod x₀ x₁ =>
      simp [hp, hq]

namespace Range

theorem lt_of_mem_zero_range {p : Profile} {ns i : HTuple Nat p}
    (h : i ∈ ((0 : HTuple Nat p)...ns)) : i <ₑ ns :=
  (mem_iff_le_lt.mp h).2

@[grind =, grind_htuple_order =]
theorem mem_rcc_iff {p : Profile} [LE α]
    {idx : HTuple α p} {lo hi : HTuple α p} :
    idx ∈ (lo...=hi) ↔ lo ≤ₑ idx ∧ idx ≤ₑ hi := Iff.rfl

@[simp, grind =, grind_htuple_order =]
theorem mem_zero_iff_lt {p : Profile} {idx shape : HTuple Nat p} :
    idx ∈ ((0 : HTuple Nat p)...shape) ↔ idx <ₑ shape := by
  rw [mem_iff_le_lt]
  exact ⟨fun h => h.2, fun h => ⟨elementwiseLE_zero_nat idx, h⟩⟩

@[simp, grind =, grind_htuple_order =]
theorem mem_leaf_iff {α : Type u} [LE α] [LT α] {idx lo hi : α} :
    (HTuple.leaf idx) ∈ ((HTuple.leaf lo)...(HTuple.leaf hi) : Std.Rco (HTuple α .leaf)) ↔
      idx ∈ (lo...hi : Std.Rco α) := by
  rw [mem_iff_le_lt, Std.Rco.mem_iff]
  simp

@[simp, grind =, grind_htuple_order =]
theorem mem_zero_leaf_iff {idx hi : Nat} :
    (HTuple.leaf idx) ∈ ((0 : HTuple Nat .leaf)...(HTuple.leaf hi)) ↔ idx < hi := by
  rw [mem_zero_iff_lt]
  rfl

@[simp, grind =, grind_htuple_order =]
theorem mem_prod_iff {α : Type u} [LE α] [LT α] {p q : Profile}
    {idx₀ lo₀ hi₀ : HTuple α p} {idx₁ lo₁ hi₁ : HTuple α q} :
    (HTuple.prod idx₀ idx₁) ∈
      ((HTuple.prod lo₀ lo₁)...(HTuple.prod hi₀ hi₁) : Std.Rco (HTuple α (.prod p q))) ↔
        idx₀ ∈ (lo₀...hi₀ : Std.Rco (HTuple α p)) ∧
          idx₁ ∈ (lo₁...hi₁ : Std.Rco (HTuple α q)) := by
  rw [mem_iff_le_lt]
  simp only [elementwiseLE_prod, elementwiseLT_prod, mem_iff_le_lt]
  tauto

@[simp, grind =, grind_htuple_order =]
theorem mem_zero_prod_iff {p q : Profile}
    {idx₀ hi₀ : HTuple Nat p} {idx₁ hi₁ : HTuple Nat q} :
    (HTuple.prod idx₀ idx₁) ∈
      ((0 : HTuple Nat (.prod p q))...(HTuple.prod hi₀ hi₁)) ↔
        idx₀ ∈ ((0 : HTuple Nat p)...hi₀) ∧
          idx₁ ∈ ((0 : HTuple Nat q)...hi₁) := by
  simp

theorem mem_rco_mono {α : Type u} [Preorder α] {p : Profile}
    {lo hi lo' hi' idx : HTuple α p} :
    idx ∈ (lo...hi) → lo' ≤ₑ lo → hi ≤ₑ hi' → idx ∈ (lo'...hi') := by
  induction p with
  | unit =>
      intro _ _ _
      cases lo
      cases hi
      cases lo'
      cases hi'
      cases idx
      exact ⟨True.intro, True.intro⟩
  | leaf =>
      intro hmem hlo hhi
      cases lo with | leaf lo =>
      cases hi with | leaf hi =>
      cases lo' with | leaf lo' =>
      cases hi' with | leaf hi' =>
      cases idx with | leaf idx =>
      rw [HTuple.Lemmas.elementwiseLE_leaf] at hlo hhi
      rw [mem_iff_le_lt, HTuple.Lemmas.elementwiseLE_leaf, HTuple.Lemmas.elementwiseLT_leaf] at hmem ⊢
      exact ⟨_root_.le_trans hlo hmem.1, _root_.lt_of_lt_of_le hmem.2 hhi⟩
  | prod p q hp hq =>
      intro hmem hlo hhi
      cases lo with | prod lo₀ lo₁ =>
      cases hi with | prod hi₀ hi₁ =>
      cases lo' with | prod lo₀' lo₁' =>
      cases hi' with | prod hi₀' hi₁' =>
      cases idx with | prod idx₀ idx₁ =>
      rw [mem_iff_le_lt, HTuple.Lemmas.elementwiseLE_prod, HTuple.Lemmas.elementwiseLT_prod] at hmem ⊢
      rw [HTuple.Lemmas.elementwiseLE_prod] at hlo hhi
      have hleft := mem_iff_le_lt.mp (hp (mem_iff_le_lt.2 ⟨hmem.1.1, hmem.2.1⟩) hlo.1 hhi.1)
      have hright := mem_iff_le_lt.mp (hq (mem_iff_le_lt.2 ⟨hmem.1.2, hmem.2.2⟩) hlo.2 hhi.2)
      exact ⟨⟨hleft.1, hright.1⟩, ⟨hleft.2, hright.2⟩⟩

attribute [grind_htuple_order →] Nat.lt_of_mem_zero_div

/-- Product of two zero-origin range members is a member of the zero-origin product range. -/
theorem mem_zero_prod {p q : Profile} {idx₀ : HTuple Nat p} {idx₁ : HTuple Nat q}
    {hi₀ : HTuple Nat p} {hi₁ : HTuple Nat q}
    (hidx₀ : idx₀ ∈ ((0 : HTuple Nat p)...hi₀))
    (hidx₁ : idx₁ ∈ ((0 : HTuple Nat q)...hi₁)) :
    idx₀.prod idx₁ ∈ ((0 : HTuple Nat (.prod p q))...(hi₀.prod hi₁)) := by
  exact mem_zero_prod_iff.2 ⟨hidx₀, hidx₁⟩

/-- The number of elements of `0...ns` is the cardinality of the range. -/
theorem numel_eq_range_card_zero {p : Profile} (ns : HTuple Nat p) :
    ns.numel = card 0 ns := by
  change ns.numel = (ns - 0).numel
  rw [sub_zero_nat]

@[simp] theorem card_leaf (lo hi : Nat) : card (.leaf lo) (.leaf hi) = hi - lo := rfl

@[simp] theorem card_unit : card (HTuple.unit : HTuple Nat .unit) HTuple.unit = 1 := rfl

@[simp] theorem card_prod {p q : Profile}
    (lo₀ hi₀ : HTuple Nat p) (lo₁ hi₁ : HTuple Nat q) :
    card (.prod lo₀ lo₁) (.prod hi₀ hi₁) = card lo₀ hi₀ * card lo₁ hi₁ := rfl

theorem linearIndex_zero {p : Profile} (shape idx : HTuple Nat p) :
    linearIndex 0 shape idx = idx.rowMajorIndex shape := by
  induction p with
  | unit =>
      cases shape
      cases idx
      rfl
  | leaf =>
      cases shape with | leaf shape =>
      cases idx with | leaf idx =>
      simp [linearIndex, HTuple.rowMajorIndex]
  | prod p q hp hq =>
      cases shape with | prod shape₀ shape₁ =>
      cases idx with | prod idx₀ idx₁ =>
      simp [linearIndex, HTuple.rowMajorIndex, sub_zero_nat]

end Range

end HTuple

end NumLean
