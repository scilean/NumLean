/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.OfFn
public import NumLean.Kernel.OfFn.Compile
public meta import NumLean.Kernel.OfFn.Compile
public import NumLean.Kernel.Host.Jit.Precompile
public meta import NumLean.Kernel.Host.Jit.Precompile
public import NumLean.Kernel.Lib.Gather
public import NumLean.Kernel.Ops.Update
public import NumLean.Index.Internal.LayoutPermute

/-!
# Prefix sums over the axes a layout selects: `Tensor.scan`

`Tensor.scan k L hL x` reads the tensor `x` of shape `shape` as **batch axes × summed axes** through the bijective
layout `L : Layout (b.prod s) shape`, and computes for every batch index `β` the prefix sums over the summed index
`i`, in the row-major order of `s`:

```
(x.scan .inclusive L hL)[Scan.index I L β i] = ∑ j ≤ i, x[Scan.index I L β j]
(x.scan .exclusive L hL)[Scan.index I L β i] = ∑ j < i, x[Scan.index I L β j]
```

where `Scan.index I L β i : I` is the entry `L (β, i)`; `≤` and `<` compare the row-major positions in `s`.

The rows of a matrix are `L = Layout.id h(m, n)` (`b = h(m)`, `s = h(n)`), its columns `L = Layout.swap h(n) h(m)`, a
vector `b = h()`; any permutation of the axes of any tensor is a layout from the swap, the associators
(`Index/FinHTuple/Permute.lean`), `pair` and `comp`, and bijective by `grind` from its parts.

**The order of the additions is part of the definition** (`docs/design/scan.md`): blocks of `4` entries of the
summed index; the block sums are folds of their entries; the offsets of the blocks are the exclusive scan of the
block sums by the same algorithm one level down; an entry is four steps from the offset of its block, adding the
entries of its block before it (or up to it) and `0` for the others. Every grouping depends on the sizes only, so the bits do not depend on the threads.

* `Tensor.ScanKind`: `inclusive`, `exclusive`;
* `Tensor.Scan.blockSums x`, `Scan.blocks e x O`, `Scan.blocks0 e x`: the launches of one level (`Tensor.ofFnK`), on a
  row-major `R^[nb, S]` (`nb` batch rows of `S` summed entries);
* `Tensor.scanRows k x`: the scan of every row of `R^[nb, S]`, by levels;
* `Tensor.Scan.index I L β i`: the entry of `I` where `L` puts `(β, i)`; `Scan.linear I L`: `L` followed by the
  row-major position in `I`;
* `Tensor.scan k L hL x`: the scan through a layout: `scanRows` on the entries in row-major `(β, i)` order, read from the
  storage of `x` when the layout is the plain row-major one (`Layout.plain`), else gathered (`Layout.gather`) and scattered
  back (`Ops.scatterSet`).

The theorems are in `Kernel/ScanLemmas.lean` (the laws over `ℝ`), proved in `Kernel/Internal/Scan.lean`. Proof
obligations kept here: `Scan.Lemmas.block_lt`, `Scan.Lemmas.blockIdx_lt`, `Scan.Lemmas.extra_le`,
`Scan.Lemmas.numBlocks_lt` (the indices of the launches and the termination of `scanRows`), `Scan.Lemmas.numel_eq`,
`Scan.Lemmas.numel_prod` (the reindexings), `Scan.Lemmas.injective_linear` (the scatter).
-/

@[expose] public section

namespace NumLean.Tensor

open NumLean.KernelLang

/-- **Which prefix sum**: `inclusive` (the entry `i` itself counts) or `exclusive` (the entries before `i`). -/
inductive ScanKind where
  /-- `out[i] = ∑ j ≤ i, x[j]`. -/
  | inclusive
  /-- `out[i] = ∑ j < i, x[j]`. -/
  | exclusive
deriving DecidableEq, Repr, Inhabited

/-- The number of entries of its block that an entry adds beyond the ones before it: `1` for the inclusive scan, `0`
for the exclusive one. -/
def ScanKind.extra : ScanKind → Nat
  | .inclusive => 1
  | .exclusive => 0

namespace Scan

/-- The number of blocks of `4` entries of `S` entries, the last one shorter: `⌈S / 4⌉`. -/
def numBlocks (S : Nat) : Nat := (S + 3) / 4

/-! ### Proof obligations of the launches and of the recursion -/

/-- The entry `u` of the block of `i`, with `u < i % 4 + e` and `e ≤ 1`, is an entry before or at `i`. (Proof
obligation of `Scan.blocks`, `Scan.blocks0`.) -/
theorem Lemmas.block_lt {S i u e : Nat} (hi : i < S) (hu : u < i % 4 + e) (he : e ≤ 1) : i / 4 * 4 + u < S := by
  omega

/-- The block of an entry is a block. (Proof obligation of `Scan.blocks`.) -/
theorem Lemmas.blockIdx_lt {S i : Nat} (hi : i < S) : i / 4 < numBlocks S := by
  unfold numBlocks; omega

/-- There are fewer blocks than entries when there are more than `4` entries. (The termination of
`Tensor.scanRows`.) -/
theorem Lemmas.numBlocks_lt {S : Nat} (h : ¬ S ≤ 4) : numBlocks S < S := by
  unfold numBlocks; omega

/-- `ScanKind.extra` is `0` or `1`. (Proof obligation of the launches of `Tensor.scanRows`.) -/
theorem Lemmas.extra_le (k : ScanKind) : k.extra ≤ 1 := by cases k <;> decide

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-! ### The launches of one level -/

/-- **The block sums**: the entry `(β, c)` is the fold `0 + x[β, 4 c] + … + x[β, 4 c + 3]` of the entries of the
block `c` of the row `β` (the entries past `S` are `0`). One launch, a work item per block. -/
@[inline, jit_precompile Float32, Float64]
def blockSums {nb S : Nat} (x : R^[nb, S]) : R^[nb, numBlocks S] :=
  Tensor.ofFnK fun bc =>
    Fin.foldl 4 (fun acc u =>
      acc + if h : bc.2.val * 4 + u.val < S then x[bc.1, (⟨bc.2.val * 4 + u.val, h⟩ : Fin S)] else 0) 0

/-- **The entries of the blocks, from their offsets**: the entry `(β, i)` is the fold from `offs[β, i / 4]` of the
four steps `u = 0, …, 3` of its block, the step `u` adding `x[β, 4 (i / 4) + u]` for the `i % 4 + e` first steps and
`0` for the others. With `e = 1` the entry itself is the last added (inclusive), with `e = 0` the one before it
(exclusive). Four steps of the same kind in every work item, with no branch on the position. One launch, a work item
per entry. -/
@[inline, jit_precompile Float32, Float64]
def blocks {nb S : Nat} (e : Nat) (he : e ≤ 1) (x : R^[nb, S]) (offs : R^[nb, numBlocks S]) : R^[nb, S] :=
  Tensor.ofFnK fun bi =>
    let o := offs[bi.1, (⟨bi.2.val / 4, Lemmas.blockIdx_lt bi.2.isLt⟩ : Fin (numBlocks S))]
    Fin.foldl 4 (fun acc u =>
      acc + if h : u.val < bi.2.val % 4 + e then
        x[bi.1, (⟨bi.2.val / 4 * 4 + u.val, Lemmas.block_lt bi.2.isLt h he⟩ : Fin S)] else 0) o

/-- **The entries of a row of one block**: `Scan.blocks` from the offset `0`, for rows of at most `4` entries. -/
@[inline, jit_precompile Float32, Float64]
def blocks0 {nb S : Nat} (e : Nat) (he : e ≤ 1) (x : R^[nb, S]) : R^[nb, S] :=
  Tensor.ofFnK fun bi =>
    Fin.foldl 4 (fun acc u =>
      acc + if h : u.val < bi.2.val % 4 + e then
        x[bi.1, (⟨bi.2.val / 4 * 4 + u.val, Lemmas.block_lt bi.2.isLt h he⟩ : Fin S)] else 0) 0

end Scan

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **The prefix sums of every row of a row-major `R^[nb, S]`**, in the order of the definition: a row of at most `4`
entries is one block (`Scan.blocks0`); a longer one is cut into blocks, whose offsets are the exclusive scan of the
block sums by `scanRows` itself (`⌈S / 4⌉ < S` entries), and its entries are folded from them (`Scan.blocks`). The
law over `ℝ` is `Tensor.Lemmas.getElem_scanRows_real` (`Kernel/ScanLemmas.lean`). -/
def scanRows (k : ScanKind) {nb S : Nat} (x : R^[nb, S]) : R^[nb, S] :=
  if h : S ≤ 4 then Scan.blocks0 k.extra (Scan.Lemmas.extra_le k) x
  else
    have : Scan.numBlocks S < S := Scan.Lemmas.numBlocks_lt h
    Scan.blocks k.extra (Scan.Lemmas.extra_le k) x (scanRows .exclusive (Scan.blockSums x))
termination_by S

section Layout

variable {pb ps q : Rank} {b : Shape pb} {s : Shape ps} {shape : Shape q} {nI : Nat}

/-- The layout `L` followed by the row-major position in the storage of a tensor of index type `I`: where the entry
`(β, i)` of the logical tensor is stored. -/
def Scan.linear (I : Type) [IndexType I nI] [TensorIndexType I nI q shape] (L : Layout (b.prod s) shape) :
    Layout (b.prod s) h(nI) :=
  ((FinHTupleMap.rowMajorMap shape).cast shape h(nI) rfl
    (by rw [(TensorIndexTypeOfRank.card_eq_numel (I := I) : nI = shape.numel)])).comp L

/-- **The entry of `I` that `L` sends the batch index `β` and the summed index `i` to**: where the entry `(β, i)` of the
logical tensor `b.prod s` is. The laws of `Tensor.scan` are stated at these entries. -/
def Scan.index (I : Type) [IndexType I nI] [TensorIndexType I nI q shape] (L : Layout (b.prod s) shape)
    (β : FinHTuple b) (i : FinHTuple s) : I :=
  TensorIndexType.fromFinHTuple (L.evalFin (β.prod i))

/-- The size of the logical tensor `b.prod s`: batch times summed. -/
theorem Scan.Lemmas.numel_prod (b : Shape pb) (s : Shape ps) : (b.prod s).numel = b.numel * s.numel := rfl

/-- The storage position of an injective layout is injective. (Proof obligation of `Tensor.scan`.) -/
theorem Scan.Lemmas.injective_linear (I : Type) [IndexType I nI] [TensorIndexType I nI q shape]
    (L : Layout (b.prod s) shape) (hL : L.Injective) : (Scan.linear I L).Injective :=
  FinHTupleMap.Lemmas.injective_comp _ _
    (FinHTupleMap.Lemmas.injective_of_cast _ _ (FinHTupleMap.Lemmas.injective_rowMajorMap shape)) hL

/-- A bijective layout has as many entries as its target: `nI = b.numel * s.numel`. (Proof obligation of the
plain case of `Tensor.scan`, which reads the storage of `x` as a row-major `R^[b.numel, s.numel]`.) -/
theorem Scan.Lemmas.numel_eq (I : Type) [IndexType I nI] [TensorIndexType I nI q shape] (L : Layout (b.prod s) shape)
    (hL : L.Bijective) : nI = b.numel * s.numel := by
  have h := Fintype.card_of_bijective hL
  rw [Fintype.card_congr (FinHTuple.equivFin _), Fintype.card_congr (FinHTuple.equivFin _), Fintype.card_fin,
    Fintype.card_fin] at h
  rw [(TensorIndexTypeOfRank.card_eq_numel (I := I) : nI = shape.numel), ← h]
  rfl

-- the gather and the scatter launch kernels compiled in `Host/Precompiled.lean` (`gatherN`, `updN .set`)
set_option linter.numlean.jitSites false in
/-- **The prefix sums of `x` over the axes `s` that `L` selects, for every batch index of `b`** (the module
docstring): `scanRows` on the entries in the row-major order of `b.prod s`. They are the storage of `x` itself when the
layout is the plain row-major one (`Layout.plain`: the summed axes are the last ones and nothing is permuted), else
they are gathered (`Layout.gather`) and the result is scattered back (`Ops.scatterSet`); both are launches. The laws
over `ℝ` are `Tensor.Lemmas.getElem_scan_inclusive_real` and `getElem_scan_exclusive_real`. -/
@[inline]
def scan {I : Type} [IndexType I nI] [TensorIndexType I nI q shape] (k : ScanKind) (L : Layout (b.prod s) shape) (hL : L.Bijective) (x : Tensor R I) : Tensor R I :=
  let lin := Scan.linear I L
  if Layout.plain lin then
    (scanRows k ((flatT x).reindex (J := Fin b.numel × Fin s.numel) (Scan.Lemmas.numel_eq I L hL))).reindex
      (Scan.Lemmas.numel_eq I L hL).symm
  else
    let g : R^[b.numel, s.numel] :=
      Tensor.reindex (I := Fin (b.prod s).numel) (J := Fin b.numel × Fin s.numel) (Layout.gather (flatT x) lin)
        (Scan.Lemmas.numel_prod b s)
    let y : R^[(b.prod s).numel] :=
      Tensor.reindex (I := Fin b.numel × Fin s.numel) (J := Fin (b.prod s).numel) (scanRows k g)
        (Scan.Lemmas.numel_prod b s).symm
    (KernelLang.Ops.scatterSet y (Tensor.replicate 0 : R^[nI]) lin (Scan.Lemmas.injective_linear I L hL.1)).reindex rfl

end Layout

end NumLean.Tensor
