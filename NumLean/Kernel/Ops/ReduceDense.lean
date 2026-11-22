module

public import NumLean.Kernel.Ops.Reduce
public import NumLean.Kernel.Run.LayoutLemmas

/-!
# Reductions of a matrix stored by columns, in the order of its memory

`Ops.sumByChunks` and `Ops.dotByChunks` (`Ops/Reduce.lean`) add the entries of a layout in the order of its row-major
positions: `16` lanes over consecutive positions, then their tree. For a matrix stored by columns (the rows have
the stride `1`, the columns the stride `I`) the entry at a row-major position is found by a division and a
remainder, and consecutive positions lie a column apart: on an i7-9750H the sum of `10^6` entries of `Float32` took
5.1 ms, against 65 us for the same entries contiguous.

**Such a layout selects exactly the entries of a contiguous range**, `offset, …, offset + I K - 1`, in another
order. A sum or a dot product promises only the rounding laws (`LawfulRoundingTensorRingOps`): its error is bounded
by `γ (N - 1) Σ |xⱼ|`, which does not depend on the order of the entries. So `Ops.sumByChunksDense` and `Ops.dotByChunksDense` reduce
such a layout over the contiguous range (the fast path of `sumByChunks`, `dotByChunks`) and every other layout as `sumByChunks`,
`dotByChunks` do. The result is a function of the shapes and the layouts, as before; the bits of a matrix stored by
columns are those of the contiguous range, no longer those of the row-major order.

* `Layout.colDense l`: the layout of an `I x K` matrix is stored by columns with nothing between the columns
  (strides `1` and `I`), `I` and `K` positive; `Layout.Lemmas.colDense_bound`: it fits, `offset + I K ≤ m`;
* `Layout.denseRange l h`: the contiguous range as a layout of one axis;
* `Ops.sumByChunksDense`, `Ops.dotByChunksDense`.

The theorems (the entries are the same multiset: the sums over the two layouts are the same, the rounding bounds,
over `ℝ` NumLean's `tensorSum`, `tensorDot`) are in `Ops/ReduceDenseLemmas.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- **The layout of an `I x K` matrix is stored by columns, the columns one after the other**: the rows have the
stride `1`, the columns the stride `I`, and the matrix has entries. -/
def Layout.colDense {I K m : Nat} (l : Layout (.prod (.leaf I) (.leaf K)) h(m)) : Bool :=
  decide (0 < I) && decide (0 < K) && Layout.rowStride l == 1 && Layout.colStride l == (I : Int)

/-- A matrix stored by columns fits its storage: its last entry, at `offset + I K - 1`, is inside. -/
theorem Layout.Lemmas.colDense_bound {I K m : Nat} (l : Layout (.prod (.leaf I) (.leaf K)) h(m))
    (h : Layout.colDense l = true) : (l.offset.toScalar : Nat) + I * K ≤ m := by
  simp only [Layout.colDense, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨hI, hK⟩, hr⟩, hc⟩ := h
  have hlt := FinHTupleMap.Lemmas.eval_toScalar_lt l (.prod (.leaf (I - 1)) (.leaf (K - 1)))
    (by constructor <;> (show _ < _; omega))
  have hp := Layout.Lemmas.pos_mat l (I - 1) (K - 1)
  rw [hr, hc] at hp
  have ho : Layout.offZ l = ((l.offset.toScalar : Nat) : Int) := rfl
  rw [ho] at hp
  have : ((l.eval (.prod (.leaf (I - 1)) (.leaf (K - 1)))).toScalar : Int) < (m : Int) := by exact_mod_cast hlt
  have e1 : ((I - 1 : Nat) : Int) = (I : Int) - 1 := by omega
  have e2 : ((K - 1 : Nat) : Int) = (K : Int) - 1 := by omega
  rw [e1, e2] at hp
  have key : ((l.offset.toScalar : Nat) : Int) + (I : Int) * (K : Int) ≤ (m : Int) := by nlinarith
  exact_mod_cast key

/-- **The contiguous range that a matrix stored by columns selects**, as a layout of one axis: the entries
`offset, …, offset + I K - 1`. -/
def Layout.denseRange {I K m : Nat} (l : Layout (.prod (.leaf I) (.leaf K)) h(m)) (h : Layout.colDense l = true) :
    Layout h(I * K) h(m) :=
  FinHTupleMap.contiguous1D (l.offset.toScalar : Nat) (Layout.Lemmas.colDense_bound l h)

/-- `Layout.colDense` of a layout of a shape of two axes. -/
def Layout.colDenseMat {shape : Shape (.prod .leaf .leaf)} {m : Nat} (l : Layout shape h(m)) : Bool :=
  match shape, l with
  | .prod (.leaf _) (.leaf _), l => Layout.colDense l

/-- **The layout is a matrix stored by columns** (`Layout.colDense`), for a layout of any shape: `false` for a
shape of another rank. The dispatch of the host counts such a layout as consecutive memory for the sums and dot
products (`Host.Choice.ofTable`), which `Ops.sumByChunksDense`, `Ops.dotByChunksDense` read as the contiguous range. -/
def Layout.isColDense {q : Rank} {shape : Shape q} {m : Nat} (l : Layout shape h(m)) : Bool :=
  match q, shape, l with
  | .prod .leaf .leaf, _, l => Layout.colDenseMat l
  | _, _, _ => false

namespace Ops

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- `sumByChunksDense` for a shape of two axes: the sum over the range for a matrix stored by columns, `sumByChunks` otherwise. -/
def sumByChunksDenseMat {shape : Shape (.prod .leaf .leaf)} {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) :
    R^[1] :=
  match shape, xmap with
  | .prod (.leaf _) (.leaf _), xmap =>
    if h : Layout.colDense xmap = true then sumByChunks xs (Layout.denseRange xmap h) else sumByChunks xs xmap

/-- **The sum of the entries of a layout, in the order of the host**: for a matrix stored by columns
(`Layout.colDense`) the sum of the contiguous range it selects (`Layout.denseRange`), in the order of `sumByChunks` on
that range; for every other layout `sumByChunks`. What NumLean's `tensorSum` takes on the host. -/
def sumByChunksDense {q : Rank} {shape : Shape q} {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) : R^[1] :=
  match q, shape, xmap with
  | .prod .leaf .leaf, _, xmap => sumByChunksDenseMat xs xmap
  | _, _, xmap => sumByChunks xs xmap

/-- `dotByChunksDense` for a shape of two axes: the dot product of the ranges for two matrices stored by columns, `dotByChunks`
otherwise. -/
def dotByChunksDenseMat {shape : Shape (.prod .leaf .leaf)} {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) : R^[1] :=
  match shape, xmap, ymap with
  | .prod (.leaf _) (.leaf _), xmap, ymap =>
    if h : Layout.colDense xmap = true ∧ Layout.colDense ymap = true then
      dotByChunks xs (Layout.denseRange xmap h.1) ys (Layout.denseRange ymap h.2)
    else dotByChunks xs xmap ys ymap

/-- **The dot product of the entries of two layouts, in the order of the host**: for two matrices stored by
columns the dot product of the two contiguous ranges, in the order of `dotByChunks` on them; otherwise `dotByChunks`. What
NumLean's `tensorDot` takes on the host. -/
def dotByChunksDense {q : Rank} {shape : Shape q} {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) : R^[1] :=
  match q, shape, xmap, ymap with
  | .prod .leaf .leaf, _, xmap, ymap => dotByChunksDenseMat xs xmap ys ymap
  | _, _, xmap, ymap => dotByChunks xs xmap ys ymap

end Ops

end NumLean.KernelLang
