/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.OfFn
public import NumLean.Kernel.Run.ElemSplit

/-!
# `Tensor.ofFnK₂`, `Tensor.ofFnK₃`: one launch, several outputs

`Tensor.ofFnK₂ f` with `f : J → R × R` is the pair of tensors `(ofFn fun j => (f j).1, ofFn fun j => (f j).2)`
(`Tensor.Lemmas.ofFnK₂_eq`, `Kernel/OfFnSplitLemmas.lean`), computed by **one launch** of a per-element kernel with two
outputs; `Tensor.ofFnK₃` the same for `f : J → R × R × R`. The components share what the body computes once (its `let`s,
the reads of a captured tensor): a half step of Yee's scheme, three fields from the same loads, is one pass over memory.

The kernel is that of `Tensor.ofFnK` for the element `KernelLang.vec₂ (f j)` (a small vector of the components),
translated by `compile_ofFn` when the term is elaborated, and launched by `ElemKernel.runSplit`, which stores the
component `c` of the work item `j` at the position of `j` in the output `c` (`Kernel/Run/ElemSplit.lean`). Its kernel object is
another than that of `Tensor.ofFnK` (`ElemKernel.toKernelSplit`), so the kernel is a `SplitKernel`, which carries it.

The components are scalars (`ElemKernel.runSplit` splits elements of reals).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- **The two components of a pair, as a small vector**: the element of the kernel of `Tensor.ofFnK₂`. The component `k`
is selected by a test on the literal `k`, which `compile_ofFn` decides when it translates (`Lemmas.getElem_vec₂`). -/
@[inline] def vec₂ (p : R × R) : SmallTensor R h(2) :=
  SmallTensor.ofFn1 fun k => if k.val = 0 then p.1 else p.2

/-- **The three components of a triple, as a small vector**: the element of the kernel of `Tensor.ofFnK₃`. -/
@[inline] def vec₃ (p : R × R × R) : SmallTensor R h(3) :=
  SmallTensor.ofFn1 fun k => if k.val = 0 then p.1 else if k.val = 1 then p.2.1 else p.2.2

/-- **A per-element kernel that computes the `m` components of `f`**, with the kernel object of its launch into `m` outputs,
built once (as `OfFnKernel.object`). `compile_ofFn` makes one. -/
structure SplitKernel (R : Type) {Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q}
    [TensorIndexType J nJ q sh] (m : Nat) (f : J → SmallTensor R h(m)) : Type 2 where
  /-- The kernel, its parameters and its input buffers. -/
  toOfFn : OfFnKernel R f
  /-- The kernel object, built once. -/
  object : Kernel
  /-- It is that of the kernel with `m` outputs. -/
  object_eq : object = ElemKernel.toKernelSplit (m := m) toOfFn.kernel

end NumLean.KernelLang

namespace NumLean.Tensor

open NumLean.KernelLang

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh]

/-! ### Proof obligations: the sizes of the outputs -/

/-- An output of a launch of `m` outputs over the axes of `J` has the size of `J`: the reindexing of `Tensor.ofFnK₂`,
`Tensor.ofFnK₃`. -/
theorem Lemmas.replicate_axesSize (J : Type) {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q}
    [TensorIndexType J nJ q sh] (m : Nat) (c : Fin (List.replicate m (axesSize sh.toList)).length) :
    (List.replicate m (axesSize sh.toList))[c.val] = nJ := by
  rw [List.getElem_replicate, Lemmas.axesSize_shape J]

/-- The output `c` of a launch of a per-element kernel with `m` outputs over the axes of `J`, as a tensor over `J`. -/
@[inline, jit_unfold] def splitOut {m : Nat} (o : Outs R (List.replicate m (axesSize sh.toList)))
    (c : Nat) (hc : c < m) : Tensor R J :=
  (o.get ⟨c, by rw [List.length_replicate]; exact hc⟩).reindex (Lemmas.replicate_axesSize J m _)

/-- **`(ofFn fun j => (f j).1, ofFn fun j => (f j).2)` as one launch** (`Tensor.Lemmas.ofFnK₂_eq`): the kernel of the
element `vec₂ (f j)`, translated by `compile_ofFn`, with two outputs. -/
@[inline, jit_unfold] def ofFnK₂ [KernelOps R] (f : J → R × R)
    (c : SplitKernel R 2 (fun j => vec₂ (f j)) := by compile_ofFn) : Tensor R J × Tensor R J :=
  have o := ElemKernel.runSplit (m := 2) c.toOfFn.kernel c.toOfFn.params c.toOfFn.ins sh.toList c.object c.object_eq
  (splitOut (J := J) o 0 (by decide), splitOut (J := J) o 1 (by decide))

/-- **The three tensors `ofFn fun j => (f j).1`, `(f j).2.1`, `(f j).2.2` as one launch** (`Tensor.Lemmas.ofFnK₃_eq`): the
kernel of the element `vec₃ (f j)`, translated by `compile_ofFn`, with three outputs. -/
@[inline, jit_unfold] def ofFnK₃ [KernelOps R] (f : J → R × R × R)
    (c : SplitKernel R 3 (fun j => vec₃ (f j)) := by compile_ofFn) : Tensor R J × Tensor R J × Tensor R J :=
  have o := ElemKernel.runSplit (m := 3) c.toOfFn.kernel c.toOfFn.params c.toOfFn.ins sh.toList c.object c.object_eq
  (splitOut (J := J) o 0 (by decide), splitOut (J := J) o 1 (by decide), splitOut (J := J) o 2 (by decide))

end NumLean.Tensor
