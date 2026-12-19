/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.OfFn
public import NumLean.Kernel.OfFn.Compile
public import NumLean.Kernel.Host.Jit.Precompile
public import NumLean.Kernel.Ops.ReduceDense
public meta import NumLean.Kernel.OfFn.Compile
public meta import NumLean.Kernel.Host.Jit.Precompile

/-!
# The threaded sum and dot product of the host: `sumByBlocks`, `dotByBlocks`

`Ops.sumByChunks` and `Ops.dotByChunks` run one group: one thread adds every entry. Over a **contiguous range**
(`Layout.isRowMajor`: the entries `offset, …, offset + N - 1`) the sum is cut into blocks of `Blocks.len = 4096`
consecutive entries, and the order is fixed by `N` alone:

1. the partial sums `p[c]`, one work item per block `c`, each the left fold from `0` of the entries of its block
   (`Ops.blockSums`, `Ops.blockDots`: the product `x * y` rounded, then added; the translator has no `fma`);
2. the left fold from `0` of the `⌈N / 4096⌉` partial sums, by one work item (`Ops.foldSums`).

The work items of the first launch are independent, so any thread runs any block: the result has the same bits at
every number of threads. No value is read on the host between the two launches.

`Ops.sumByBlocksDense`, `Ops.dotByBlocksDense` take the blocks for a row-major layout of at least `Blocks.min`
entries and `sumByChunksDense`, `dotByChunksDense` otherwise: what the host specification's `tensorSum`, `tensorDot`
are (`Host/Ring.lean`). The theorems (over `ℝ` the sums of NumLean, on floats the rounding laws of the host) are in
`Ops/ReduceBlocksLemmas.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang.Ops

open NumLean.Tensor

namespace Blocks

/-- The entries of a block of the threaded sums. -/
def len : Nat := 4096

/-- The number of blocks of `N` entries: `⌈N / 4096⌉`. -/
def count (N : Nat) : Nat := (N + 4095) / 4096

/-- Below this many entries the sums are those of one group (`sumByChunksDense`): two blocks per thread of a
team of 16 threads. -/
def min : Nat := 2 ^ 18

/-- Proof obligation of the read of a block: the entry `u` of the block `c` is in the range. -/
theorem Lemmas.pos_lt {N off n c u : Nat} (h : off + N ≤ n) (hu : u < Nat.min 4096 (N - c * 4096)) :
    off + (c * 4096 + u) < n := by
  have := Nat.lt_min.mp hu
  omega

/-- **A row-major layout fits its storage**: its last entry, at `offset + N - 1`, is inside. (Proof obligation of
the blocked sums.) -/
theorem Lemmas.rowMajor_bound {q : Rank} {shape : Shape q} {m : Nat} (l : Layout shape h(m))
    (h : Layout.isRowMajor l = true) (hpos : 0 < shape.numel) : (l.offset.toScalar : Nat) + shape.numel ≤ m := by
  · have hp := Layout.Lemmas.pos_rowMajorStrides l (Layout.Lemmas.rowMajorStrides_of_rowGo l
      (by simpa [Layout.isRowMajor] using h)) (shape.numel - 1) (by omega)
    have hlt := FinHTupleMap.Lemmas.eval_toScalar_lt l
      (IndexType.fromFin (I := FinHTuple shape) ⟨shape.numel - 1, by omega⟩).val
      (IndexType.fromFin (I := FinHTuple shape) ⟨shape.numel - 1, by omega⟩).isLt
    have ho : Layout.offZ l = ((l.offset.toScalar : Nat) : Int) := rfl
    rw [ho] at hp
    omega

/-- A layout takes the blocked sums: of at least `Blocks.min` entries (tested first: one comparison for a small
call), row-major. -/
def worth {q : Rank} {shape : Shape q} {m : Nat} (l : Layout shape h(m)) : Bool :=
  decide (Blocks.min ≤ shape.numel) && Layout.isRowMajor l

/-- A layout that takes the blocked sums fits its storage. -/
theorem Lemmas.worth_bound {q : Rank} {shape : Shape q} {m : Nat} (l : Layout shape h(m)) (h : worth l = true) :
    (l.offset.toScalar : Nat) + shape.numel ≤ m := by
  simp only [worth, Bool.and_eq_true, decide_eq_true_eq] at h
  have h2 := h.1
  have : 0 < Blocks.min := by decide
  exact rowMajor_bound l h.2 (by omega)

end Blocks

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The partial sums of the blocks** of the range `off, …, off + N - 1` of `xs`: the work item `c` is the left fold
from `0` of the `min 4096 (N - 4096 c)` entries of its block. -/
@[inline, jit_precompile Float32, Float64]
def blockSums {n : Nat} (N off : Nat) (h : off + N ≤ n) (xs : R^[n]) : R^[Blocks.count N] :=
  Tensor.ofFnK fun c => Fin.foldl (Nat.min 4096 (N - c.val * 4096)) (fun acc u =>
    acc + xs[(⟨off + (c.val * 4096 + u.val), Blocks.Lemmas.pos_lt h u.isLt⟩ : Fin n)]) 0

/-- **The partial dot products of the blocks** of the ranges `xo, …` of `xs` and `yo, …` of `ys`: the work item `c`
is the left fold from `0` of the rounded products of its block. -/
@[inline, jit_precompile Float32, Float64]
def blockDots {n m : Nat} (N xo yo : Nat) (hx : xo + N ≤ n) (hy : yo + N ≤ m) (xs : R^[n]) (ys : R^[m]) :
    R^[Blocks.count N] :=
  Tensor.ofFnK fun c => Fin.foldl (Nat.min 4096 (N - c.val * 4096)) (fun acc u =>
    acc + xs[(⟨xo + (c.val * 4096 + u.val), Blocks.Lemmas.pos_lt hx u.isLt⟩ : Fin n)]
      * ys[(⟨yo + (c.val * 4096 + u.val), Blocks.Lemmas.pos_lt hy u.isLt⟩ : Fin m)]) 0

/-- **The left fold from `0` of the partial sums**, by one work item. -/
@[inline, jit_precompile Float32, Float64]
def foldSums {G : Nat} (p : R^[G]) : R^[1] :=
  Tensor.ofFnK fun _ => Fin.foldl G (fun acc u => acc + p[u]) 0

/-- **The blocked sum** of the `shape.numel` entries of `xs` from the offset of `xmap`: the fold of the partial sums of
the blocks. A function of its own (`noinline`), so that a caller of `sumByBlocksDense` below `Blocks.min` does not
carry the arguments of the launches (`Tests/Kernel/Host/CallerIR.lean`). -/
@[noinline, jit_unfold]
def sumBlocked {q : Rank} {shape : Shape q} {n : Nat} (xs : @& R^[n]) (xmap : @& Layout shape h(n))
    (h : Blocks.worth xmap = true) : R^[1] :=
  foldSums (blockSums shape.numel (xmap.offset.toScalar : Nat) (Blocks.Lemmas.worth_bound xmap h) xs)

/-- **The blocked dot product** of the `shape.numel` entries of `xs` and `ys` from the offsets of `xmap` and `ymap`.
A function of its own, as `sumBlocked`. -/
@[noinline, jit_unfold]
def dotBlocked {q : Rank} {shape : Shape q} {n m : Nat} (xs : @& R^[n]) (xmap : @& Layout shape h(n)) (ys : @& R^[m])
    (ymap : @& Layout shape h(m)) (h : Blocks.worth xmap = true ∧ Blocks.worth ymap = true) : R^[1] :=
  foldSums (blockDots shape.numel (xmap.offset.toScalar : Nat) (ymap.offset.toScalar : Nat)
    (Blocks.Lemmas.worth_bound xmap h.1) (Blocks.Lemmas.worth_bound ymap h.2) xs ys)

/-- **The sum of the entries of a layout on the host**: for a row-major layout of at least `Blocks.min` entries the
fold of the partial sums of the blocks (`sumBlocked`, threaded, the same bits at every thread count); otherwise
`sumByChunksDense`. What the host specification's `tensorSum` takes. -/
@[inline, jit_unfold]
def sumByBlocksDense {q : Rank} {shape : Shape q} {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) : R^[1] :=
  if h : Blocks.worth xmap = true then sumBlocked xs xmap h else sumByChunksDense xs xmap

/-- **The dot product of the entries of two layouts on the host**: for two row-major layouts of at least
`Blocks.min` entries the fold of the partial dot products of the blocks (`dotBlocked`); otherwise
`dotByChunksDense`. What the host specification's `tensorDot` takes. -/
@[inline, jit_unfold]
def dotByBlocksDense {q : Rank} {shape : Shape q} {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) : R^[1] :=
  if h : Blocks.worth xmap = true ∧ Blocks.worth ymap = true then dotBlocked xs xmap ys ymap h
  else dotByChunksDense xs xmap ys ymap

end NumLean.KernelLang.Ops
