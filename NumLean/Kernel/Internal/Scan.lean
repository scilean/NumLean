/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Scan
public import NumLean.Kernel.OfFnLemmas
public import NumLean.Kernel.Ops.UpdateLemmas
public import NumLean.Kernel.Lib.GatherLemmas

/-!
# The prefix sums: the proofs

Over `ℝ`, `Tensor.scanRows` is the prefix sum of every row (`getElem_scanRows_real`), by strong induction on the
length of the rows: a fold of a block is the sum of its entries (`foldl_add_eq`), the sums of the blocks before the
block of an entry are the sum of the entries before the block (`sum_blocks`), and the entries before an entry are
those before its block and those of its block before it.
-/

@[expose] public section

namespace NumLean.Tensor.Scan.Internal

open NumLean.KernelLang

/-- A fold of additions over `Fin n` from `a` is `a` plus the sum. -/
theorem foldl_add_eq (n : Nat) (f : Nat → ℝ) (a : ℝ) :
    Fin.foldl n (fun acc u => acc + f u.val) a = a + ∑ u ∈ Finset.range n, f u := by
  induction n generalizing a with
  | zero => simp
  | succ n ih =>
    rw [Fin.foldl_succ_last, Finset.sum_range_succ]
    simp only [Fin.val_last, Fin.val_castSucc] at *
    rw [ih]; ring

/-- The sums of `4` consecutive values, of the first `C` runs, are the sum of the first `4 C` values. -/
theorem sum_blocks (C : Nat) (g : Nat → ℝ) :
    ∑ c ∈ Finset.range C, ∑ u ∈ Finset.range 4, g (c * 4 + u) = ∑ j ∈ Finset.range (C * 4), g j := by
  induction C with
  | zero => simp
  | succ C ih =>
    rw [Finset.sum_range_succ, ih, Nat.succ_mul, Finset.sum_range_add]

/-- The entries of a row with a position below `m ≤ S`, as a sum over a range. -/
theorem sum_range_row {S : Nat} (m : Nat) (hm : m ≤ S) (x : Fin S → ℝ) :
    ∑ j ∈ Finset.range m, (if h : j < S then x ⟨j, h⟩ else 0) = ∑ j : Fin S with j.val < m, x j := by
  rw [Finset.sum_filter]
  have e : ∀ a : Fin S, (if a.val < m then x a else 0)
      = (fun j : Nat => if j < m then (if h : j < S then x ⟨j, h⟩ else 0) else 0) a.val := fun a => by
    simp only [a.isLt, dite_true]
  rw [Finset.sum_congr rfl fun a _ => e a, Fin.sum_univ_eq_sum_range (fun j : Nat =>
    if j < m then (if h : j < S then x ⟨j, h⟩ else 0) else 0) S]
  obtain ⟨d, rfl⟩ : ∃ d, S = m + d := ⟨S - m, by omega⟩
  rw [Finset.sum_range_add]
  have h2 : ∑ u ∈ Finset.range d, (if m + u < m then (if h : m + u < m + d then x ⟨m + u, h⟩ else 0) else 0) = 0 :=
    Finset.sum_eq_zero fun u _ => by simp
  rw [h2, add_zero]
  exact Finset.sum_congr rfl fun j hj => by simp [Finset.mem_range.mp hj]

/-- A fold of additions over `Fin n` from `a` is `a` plus the sum, for a term that sees the index. -/
theorem foldl_add_eq_fin (n : Nat) (f : Fin n → ℝ) (a : ℝ) :
    Fin.foldl n (fun acc u => acc + f u) a = a + ∑ u, f u := by
  induction n generalizing a with
  | zero => simp
  | succ n ih =>
    rw [Fin.foldl_succ_last, Fin.sum_univ_castSucc, ih (fun u => f u.castSucc)]
    ring

section Generic

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- An entry of `blockSums`, in every model: the fold of its block. -/
theorem getElem_blockSums_eq {nb S : Nat} (x : R^[nb, S]) (β : Fin nb) (c : Fin (numBlocks S)) :
    (blockSums x)[β, c] = Fin.foldl 4 (fun acc u =>
      acc + if h : c.val * 4 + u.val < S then x[β, (⟨c.val * 4 + u.val, h⟩ : Fin S)] else 0) 0 := by
  unfold blockSums
  rw [Tensor.Lemmas.getElem_ofFnK]

/-- An entry of `blocks`, in every model: the four steps of its block from the offset. -/
theorem getElem_blocks_eq {nb S : Nat} (e : Nat) (he : e ≤ 1) (x : R^[nb, S]) (offs : R^[nb, numBlocks S])
    (β : Fin nb) (i : Fin S) :
    (blocks e he x offs)[β, i] = Fin.foldl 4 (fun acc u =>
        acc + if h : u.val < i.val % 4 + e then
          x[β, (⟨i.val / 4 * 4 + u.val, Lemmas.block_lt i.isLt h he⟩ : Fin S)] else 0)
      (offs[β, (⟨i.val / 4, Lemmas.blockIdx_lt i.isLt⟩ : Fin (numBlocks S))]) := by
  unfold blocks
  rw [Tensor.Lemmas.getElem_ofFnK]

/-- An entry of `blocks0`, in every model: the four steps of its block from `0`. -/
theorem getElem_blocks0_eq {nb S : Nat} (e : Nat) (he : e ≤ 1) (x : R^[nb, S]) (β : Fin nb) (i : Fin S) :
    (blocks0 e he x)[β, i] = Fin.foldl 4 (fun acc u =>
        acc + if h : u.val < i.val % 4 + e then
          x[β, (⟨i.val / 4 * 4 + u.val, Lemmas.block_lt i.isLt h he⟩ : Fin S)] else 0) 0 := by
  unfold blocks0
  rw [Tensor.Lemmas.getElem_ofFnK]

end Generic

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ]

/-- The row `β` of `x` as a function on the positions, `0` past its end. -/
def G {nb S : Nat} (x : ℝ^[nb, S]) (β : Fin nb) (j : Nat) : ℝ := if h : j < S then x[β, (⟨j, h⟩ : Fin S)] else 0

/-- The first `m ≤ 4` steps of the block `c`, of the four, as a sum of the row. -/
theorem sum_block {nb S : Nat} (x : ℝ^[nb, S]) (β : Fin nb) (c m : Nat) (hm : m ≤ 4) (h : ∀ u < m, c * 4 + u < S) :
    ∑ u : Fin 4, (if h' : u.val < m then x[β, (⟨c * 4 + u.val, h u.val h'⟩ : Fin S)] else 0)
      = ∑ u ∈ Finset.range m, G x β (c * 4 + u) := by
  have e : ∀ u : Fin 4, (if h' : u.val < m then x[β, (⟨c * 4 + u.val, h u.val h'⟩ : Fin S)] else 0)
      = (fun v : Nat => if v < m then G x β (c * 4 + v) else 0) u.val := fun u => by
    by_cases h' : u.val < m
    · simp [h', G, h u.val h']
    · simp [h']
  rw [Finset.sum_congr rfl fun u _ => e u, Fin.sum_univ_eq_sum_range (fun v => if v < m then G x β (c * 4 + v) else 0)]
  obtain ⟨d, hd⟩ : ∃ d, 4 = m + d := ⟨4 - m, by omega⟩
  rw [show Finset.range 4 = Finset.range (m + d) from by rw [hd], Finset.sum_range_add]
  have h2 : ∑ u ∈ Finset.range d, (if m + u < m then G x β (c * 4 + (m + u)) else 0) = 0 :=
    Finset.sum_eq_zero fun u _ => by simp
  rw [h2, add_zero]
  exact Finset.sum_congr rfl fun j hj => by simp [Finset.mem_range.mp hj]

/-- **The block sums over `ℝ`**: the sums of the `4` entries of the blocks, `0` past the end of the row. -/
theorem getElem_blockSums {nb S : Nat} (x : ℝ^[nb, S]) (β : Fin nb) (c : Fin (numBlocks S)) :
    (blockSums x)[β, c] = ∑ u ∈ Finset.range 4, G x β (c.val * 4 + u) := by
  rw [getElem_blockSums_eq]
  have := foldl_add_eq 4 (G x β ∘ (c.val * 4 + ·)) 0
  simp only [Function.comp, G] at this
  simp only [G]
  rw [this, zero_add]

/-- **The entries of the blocks over `ℝ`**: the offset of the block and the sum of the `i % 4 + e` first entries of
the block. -/
theorem getElem_blocks {nb S : Nat} (e : Nat) (he : e ≤ 1) (x : ℝ^[nb, S]) (offs : ℝ^[nb, numBlocks S]) (β : Fin nb)
    (i : Fin S) :
    (blocks e he x offs)[β, i] = offs[β, (⟨i.val / 4, Lemmas.blockIdx_lt i.isLt⟩ : Fin (numBlocks S))]
      + ∑ u ∈ Finset.range (i.val % 4 + e), G x β (i.val / 4 * 4 + u) := by
  rw [getElem_blocks_eq, foldl_add_eq_fin (f := fun u : Fin 4 => if h : u.val < i.val % 4 + e then
      x[β, (⟨i.val / 4 * 4 + u.val, Lemmas.block_lt i.isLt h he⟩ : Fin S)] else 0),
    sum_block x β (i.val / 4) _ (by have := Nat.mod_lt i.val (show 4 > 0 by omega); omega)
      fun u hu => Lemmas.block_lt i.isLt hu he]

/-- **The entries of a row of one block over `ℝ`**: the sum of the `i % 4 + e` first entries of the block. -/
theorem getElem_blocks0 {nb S : Nat} (e : Nat) (he : e ≤ 1) (x : ℝ^[nb, S]) (β : Fin nb) (i : Fin S) :
    (blocks0 e he x)[β, i] = ∑ u ∈ Finset.range (i.val % 4 + e), G x β (i.val / 4 * 4 + u) := by
  rw [getElem_blocks0_eq, foldl_add_eq_fin (f := fun u : Fin 4 => if h : u.val < i.val % 4 + e then
      x[β, (⟨i.val / 4 * 4 + u.val, Lemmas.block_lt i.isLt h he⟩ : Fin S)] else 0),
    sum_block x β (i.val / 4) _ (by have := Nat.mod_lt i.val (show 4 > 0 by omega); omega)
      fun u hu => Lemmas.block_lt i.isLt hu he, zero_add]

/-- **`scanRows` over `ℝ`**: the entry `(β, i)` is the sum of the first `i + e` entries of the row `β` (`e = 1` for the
inclusive scan, `0` for the exclusive one). Strong induction on the length of the rows. -/
theorem scanRows_real (k : ScanKind) {nb : Nat} : ∀ (S : Nat) (x : ℝ^[nb, S]) (β : Fin nb) (i : Fin S),
    (scanRows k x)[β, i] = ∑ j ∈ Finset.range (i.val + k.extra), G x β j := by
  intro S
  induction S using Nat.strong_induction_on generalizing k with
  | _ S ih =>
    intro x β i
    rw [scanRows]
    split
    · rename_i h
      rw [getElem_blocks0]
      have h0 : i.val / 4 = 0 := by have := i.isLt; omega
      have h1 : i.val % 4 = i.val := by have := i.isLt; omega
      simp only [h0, h1, zero_mul, zero_add]
    · rename_i h
      rw [getElem_blocks, ih _ (Lemmas.numBlocks_lt h) .exclusive]
      simp only [show ScanKind.exclusive.extra = 0 from rfl, add_zero]
      have hb : ∀ c ∈ Finset.range (i.val / 4), G (blockSums x) β c
          = ∑ u ∈ Finset.range 4, G x β (c * 4 + u) := fun c hc => by
        have hc' : c < numBlocks S := by
          have := Finset.mem_range.mp hc; have := Lemmas.blockIdx_lt i.isLt; omega
        simp only [G, hc', dite_true]
        exact getElem_blockSums x β ⟨c, hc'⟩
      rw [Finset.sum_congr rfl hb, sum_blocks, ← Finset.sum_range_add]
      congr 2
      have := Nat.div_add_mod i.val 4
      omega

end NumLean.Tensor.Scan.Internal

namespace NumLean.Tensor.Scan.Internal

open NumLean.KernelLang

section Layout

variable {pb ps q : Rank} {b : Shape pb} {s : Shape ps} {shape : Shape q} {nI : Nat} {I : Type} [IndexType I nI]
  [TensorIndexType I nI q shape] [TensorIndexType.RowMajor I nI q shape]

/-- The storage position of the entry `(β, i)`: the row-major position of `L (β, i)`. -/
theorem pos_index (L : Layout (b.prod s) shape) (β : FinHTuple b) (i : FinHTuple s) :
    (IndexType.toFin (Scan.index I L β i)).val = ((Scan.linear I L).eval (β.prod i).val).toScalar := by
  rw [TensorIndexType.RowMajor.toFin_eq_rowMajorIndex (I := I)]
  simp [Scan.index, Scan.linear, TensorIndexType.fromFinHTuple, FinHTupleMap.Lemmas.eval_comp,
    FinHTupleMap.Lemmas.evalFin_val]

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps ℝ Rt] [HasDefaultFlatRepr ℝ Rs]
  [ArrayType Rs ℝ] [KernelOps ℝ]

omit [TensorIndexType.RowMajor I nI q shape] in
/-- **The scan of the entries in row-major `(β, i)` order is the prefix sum through the layout**: if `g` holds the
entry `(β', j')` of the logical tensor, the scan of its rows at `(β, i)` is the sum of the entries of `x` at `(β, j)`
with `j` before `i` (`toFin j < toFin i + e`). -/
theorem scanRows_index (k : ScanKind) (L : Layout (b.prod s) shape) (x : Tensor ℝ I) (g : ℝ^[b.numel, s.numel])
    (hg : ∀ (β' : Fin b.numel) (j' : Fin s.numel),
      g[β', j'] = x[Scan.index I L (IndexType.fromFin β') (IndexType.fromFin j')])
    (β : FinHTuple b) (i : FinHTuple s) :
    (scanRows k g)[IndexType.toFin β, IndexType.toFin i]
      = ∑ j : FinHTuple s with (IndexType.toFin j).val < (IndexType.toFin i).val + k.extra,
          x[Scan.index I L β j] := by
  have hm : (IndexType.toFin i).val + k.extra ≤ s.numel := by
    have := (IndexType.toFin i).isLt; cases k <;> simp [ScanKind.extra]
  rw [scanRows_real]
  unfold G
  rw [sum_range_row (x := fun j => g[IndexType.toFin β, j]) _ hm]
  simp only [hg, IndexType.fromFin_toFin]
  rw [Finset.sum_filter, Finset.sum_filter]
  exact (IndexType.equivFin (I := FinHTuple s)).sum_comp
    (fun j' => if j'.val < (IndexType.toFin i).val + k.extra then x[Scan.index I L β (IndexType.fromFin j')] else 0)
    |>.symm.trans (Finset.sum_congr rfl fun j _ => by simp [IndexType.equivFin, IndexType.fromFin_toFin])

omit [TensorIndexType I nI q shape] [TensorIndexType.RowMajor I nI q shape] in
/-- Two indices at the same flat position are equal. -/
theorem eq_of_toFin {J : Type} {n : Nat} [IndexType J n] {a c : J}
    (h : (IndexType.toFin a).val = (IndexType.toFin c).val) : a = c :=
  (IndexType.equivFin (I := J)).injective (Fin.ext h)

omit [TensorIndexType I nI q shape] [TensorIndexType.RowMajor I nI q shape] in
/-- The flat position of `(β, i)` in `b.prod s` is the position of the pair of their positions. -/
theorem toFin_prod_pair (β : FinHTuple b) (i : FinHTuple s) :
    (IndexType.toFin (β.prod i)).val
      = (IndexType.toFin ((IndexType.toFin β, IndexType.toFin i) : Fin b.numel × Fin s.numel)).val := by
  rw [Axes.Lemmas.toFin_prod]
  rfl

/-- **The scan over `ℝ`, at the entries of the layout**, for any of its two implementations: where `g` holds the
logical tensor `(β, j) ↦ x[L (β, j)]`. -/
theorem getElem_scan (k : ScanKind) (L : Layout (b.prod s) shape) (hL : L.Bijective) (x : Tensor ℝ I)
    (β : FinHTuple b) (i : FinHTuple s) :
    (scan k L hL x)[Scan.index I L β i]
      = ∑ j : FinHTuple s with (IndexType.toFin j).val < (IndexType.toFin i).val + k.extra,
          x[Scan.index I L β j] := by
  unfold scan
  simp only
  split
  · rename_i hp
    have hpos : ∀ (β : FinHTuple b) (i : FinHTuple s), (IndexType.toFin (Scan.index I L β i)).val
        = (IndexType.toFin ((IndexType.toFin β, IndexType.toFin i) : Fin b.numel × Fin s.numel)).val := by
      intro β i
      rw [pos_index, ← toFin_prod_pair, ← Layout.Lemmas.pos_plain _ hp, IndexType.fromFin_toFin]
    rw [Tensor.Lemmas.getElem_reindex]
    have hidx : (IndexType.fromFin (Fin.cast (Scan.Lemmas.numel_eq I L hL).symm.symm
        (IndexType.toFin (Scan.index I L β i))) : Fin b.numel × Fin s.numel)
        = (IndexType.toFin β, IndexType.toFin i) :=
      eq_of_toFin (by rw [IndexType.toFin_fromFin, Fin.val_cast, hpos])
    rw [hidx]
    refine (scanRows_index k L x _ ?_ β i)
    intro β' j'
    rw [Tensor.Lemmas.getElem_reindex]
    rw [flatT, Tensor.Lemmas.getElem_reindex]
    congr 1
    refine eq_of_toFin ?_
    rw [IndexType.toFin_fromFin, Fin.val_cast, IndexType.toFin_fromFin, Fin.val_cast, hpos,
      IndexType.toFin_fromFin, IndexType.toFin_fromFin]
  · have hinj := Scan.Lemmas.injective_linear I L hL.1
    rw [Tensor.Lemmas.getElem_reindex_of_fin, KernelLang.Ops.scatterSet,
      KernelLang.Ops.Lemmas.getElem_scatterOp_dest _ _ _ _ _ hinj (IndexType.toFin (β.prod i))
        (IndexType.toFin (Scan.index I L β i)) (by rw [IndexType.fromFin_toFin, pos_index])]
    simp only [Update.Op.eval]
    rw [Tensor.Lemmas.getElem_reindex]
    have hidx : ∀ p : Fin (b.numel * s.numel), p.val = (IndexType.toFin (β.prod i)).val →
        (IndexType.fromFin p : Fin b.numel × Fin s.numel) = (IndexType.toFin β, IndexType.toFin i) :=
      fun p hp => eq_of_toFin (by rw [IndexType.toFin_fromFin, hp, toFin_prod_pair])
    rw [hidx _ (by simp [IndexType.toFin])]
    refine (scanRows_index k L x _ ?_ β i)
    intro β' j'
    have hnat : ∀ (n : Nat) (h : n < nI), (x.reindex (J := Fin nI) rfl)[n]'h = x[(IndexType.fromFin ⟨n, h⟩ : I)] :=
      fun n h => Tensor.Lemmas.getElem_reindex_to_fin x ⟨n, h⟩
    rw [Tensor.Lemmas.getElem_reindex, Layout.Lemmas.getElem_gather, flatT]
    refine (hnat _ _).trans ?_
    congr 1
    refine eq_of_toFin ?_
    have hp : ∀ p : Fin (b.prod s).numel, p.val = (IndexType.toFin (β', j')).val →
        (IndexType.fromFin p : FinHTuple (b.prod s))
          = (IndexType.fromFin β' : FinHTuple b).prod (IndexType.fromFin j' : FinHTuple s) :=
      fun p hp => eq_of_toFin (by rw [IndexType.toFin_fromFin, hp, toFin_prod_pair, IndexType.toFin_fromFin,
        IndexType.toFin_fromFin])
    rw [IndexType.toFin_fromFin, pos_index, hp _ (by simp [IndexType.toFin]; rfl)]

end Layout

end NumLean.Tensor.Scan.Internal
