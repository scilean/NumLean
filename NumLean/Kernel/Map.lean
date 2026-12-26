/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.OfFn
public import NumLean.Kernel.OfFnLemmas
public import NumLean.Tensor.Internal.EntryLoop

/-!
# Element-wise maps and their reductions, each as one launch

`Tensor.map f x`, `x.zipWith f y`: `f` at every entry, written into the storage of `x`. `x.mapSum f`, `x.mapMax f`: the sum and
the maximum of `f` over the entries, in the order of the Lean fold. They are for every element that a kernel computes
(`KernelElem`): a scalar, a complex scalar, a small tensor.

Each is **a Lean loop and a launch of equal value**, and `KernelOps.loopOr` (`Kernel/Run/Launch.lean`) chooses: the loop of
`f` for a small tensor and where the backend has no compiled code, else one launch of the per-element kernel that
`compile_map` translates from `f` when the term is elaborated (the translator of `Tensor.ofFnK`). The laws
(`Kernel/MapLemmas.lean`) are about `f` only.

* `MapKernel R f x`: an `OfFnKernel R f` and, when the kernel loads the storage of `x` at its own element only, that input
  buffer (`OfFnKernel.OwnBuf`): the launch then stores into it, in place when nothing else holds `x`. When `f` captures `x`, or in
  `x.zipWith f x`, the launch itself holds `x` a second time and the storage is copied first. A map that does not read `x` is
  launched into a fresh tensor;
* `ReduceKernel R v`: a per-element kernel whose one work item computes the number `v`, a fold;

`Tensor.updateK u f` is the update of `u` by `f j u[j]` at every index `j` of `u`, one launch of the `MapKernel` of
`fun j => f j u[j]`: in place when the kernel reads `u` at its own entry only, so `f` may read other tensors at any entry (a
stencil step `B ← B - a (E[i, j + 1] - E[i, j])`). It needs no loop: its kernel is over the index type of `u`.

The Lean loops are `Tensor.updateLoop`, `foldLoop` and `foldTailLoop` (`Tensor/Internal/EntryLoop.lean`).

The entries are in the flat order of the storage, so a map needs no shape.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- `compile_map`: the default argument of `Tensor.map`, `Tensor.zipWith` (a `MapKernel` for every
tensor), `Tensor.mapSum` and `Tensor.mapMax` (a `ReduceKernel` for every tensor). The elaborator is in `Kernel/Map/Compile.lean`. -/
syntax (name := compileMap) "compile_map" : tactic

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] {X : Type} {Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX]
  [ke : KernelElem X R] {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh]

/-- **An input buffer that the kernel `c` may store its result into**: it has the size of the result, and the kernel loads it
at its own element only. -/
structure OfFnKernel.OwnBuf {f : J → X} (c : OfFnKernel R f) : Type 2 where
  /-- The buffer. -/
  buf : Var c.kernel.sig.bufs .real
  /-- It is loaded at the own element only. -/
  own : c.kernel.body.ownLoads buf.idx ke.out.outWidth = true
  /-- It has the size of the result. -/
  size : (c.ins.get buf).size = ke.bufSize nJ

/-- **A per-element kernel that computes `f`**, with the buffer it may store into, if there is one. `x` is the tensor whose
storage that buffer is meant to be: it says which buffer `compile_map` looks for, and no law mentions it. -/
structure MapKernel (R : Type) {Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] {X : Type} {Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks]
    [ArrayType Ks K] [HasFlatRepr X Ks nX] [ke : KernelElem X R] {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank}
    {sh : Shape q} [TensorIndexType J nJ q sh] (f : J → X) (x : Tensor X J) : Type 2 where
  /-- The kernel, its parameters and its input buffers. -/
  toOfFn : OfFnKernel R f
  /-- The buffer it stores into. -/
  buf : Option toOfFn.OwnBuf

/-- **The launch**: into the buffer, or into a fresh tensor when there is none. -/
@[inline, jit_unfold] def MapKernel.run [KernelOps R] {f : J → X} {x : Tensor X J} (c : MapKernel R f x) : Tensor X J :=
  match c.buf with
  | some b => ke.runOn c.toOfFn.kernel c.toOfFn.params c.toOfFn.ins b.buf b.own J b.size c.toOfFn.object c.toOfFn.object_eq
  | none => ke.run c.toOfFn.kernel c.toOfFn.params c.toOfFn.ins J c.toOfFn.object c.toOfFn.object_eq

/-- An entry of the launch. -/
theorem MapKernel.Lemmas.getElem_run [KernelOps R] {f : J → X} {x : Tensor X J} (c : MapKernel R f x) (j : J) :
    c.run[j] = f j := by
  unfold MapKernel.run
  split
  · rw [ke.getElem_runOn]; exact c.toOfFn.evalAt_eq j
  · rw [ke.getElem_run]; exact c.toOfFn.evalAt_eq j

/-- **A per-element kernel whose one work item computes `v`**: a reduction in the order of its fold. -/
structure ReduceKernel (R : Type) {Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] (v : R) : Type 2 where
  /-- The kernel, its parameters and its input buffers. -/
  toOfFn : OfFnKernel R (fun _ : Fin 1 => v)

/-- The launch of one work item, and its element. -/
@[inline, jit_unfold] def ReduceKernel.run [KernelOps R] {v : R} (c : ReduceKernel R v) : R :=
  (Tensor.ofFnK (fun _ : Fin 1 => v) c.toOfFn)[(0 : Fin 1)]

/-- The element is the number. -/
theorem ReduceKernel.Lemmas.run_eq [KernelOps R] {v : R} (c : ReduceKernel R v) : c.run = v := by
  unfold ReduceKernel.run
  rw [Tensor.Lemmas.getElem_ofFnK]

end

end NumLean.KernelLang

namespace NumLean.Tensor

open NumLean.KernelLang

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] {X : Type} {Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K]
  [HasFlatRepr X Ks nX] [ke : KernelElem X R] {I : Type} {nI : Nat} [IndexType I nI]

/-- **`f` applied to every entry of `x`**, written into the storage of `x` (in place when nothing else holds `x`). Use it
instead of `Tensor.ofFn fun i => f x[i]`. The kernel `c` is translated from `f` by `compile_map`; what `f` may use is listed at
`compile_ofFn` (`Kernel/OfFn/Compile.lean`). It is a kernel for every tensor, so that neither its type nor its term mentions `x`: in
`(x.map f).map g` each copy of the argument would copy the maps inside it, and elaboration would be exponential in their number.

Bind a reduction that `f` uses outside of `f`: `have s := x.sum; x.map fun v => v - s`. The Lean loop evaluates `f` at every entry,
so it computes a reduction written inside `f` once per entry. -/
@[inline, jit_unfold] def map (f : X → X) (x : Tensor X I)
    (c : ∀ x : Tensor X (Fin nI), MapKernel R (fun i : Fin nI => f x[i]) x := by compile_map) : Tensor X I :=
  have c := c (flatT x)
  (KernelOps.loopOr R .entries nI c.toOfFn.object
    (fun _ => updateLoop (fun _ v => f v) (fun _ _ _ v => f v) (fun _ _ _ => rfl) (flatT x)) (fun _ => c.run)
    (Lemmas.ext fun i => by rw [Lemmas.getElem_updateLoop, MapKernel.Lemmas.getElem_run])).reindex rfl

/-- **`f x[i] y[i]` for every entry `i`**, written into the storage of `x` (in place when nothing else holds `x`). Use it
instead of `Tensor.ofFn fun i => f x[i] y[i]`. The kernel as for `Tensor.map`. -/
@[inline, jit_unfold] def zipWith (f : X → X → X) (x y : Tensor X I)
    (c : ∀ x y : Tensor X (Fin nI), MapKernel R (fun i : Fin nI => f x[i] y[i]) x := by compile_map) : Tensor X I :=
  have c := c (flatT x) (flatT y)
  (KernelOps.loopOr R .entries nI c.toOfFn.object
    (fun _ => updateLoop (fun i v => f v (flatT y)[i]) (fun hf i hi v => f v (ugetEntry (flatT y) i hi hf))
      (fun hf i hi => by funext v; rw [Lemmas.ugetEntry_eq]) (flatT x))
    (fun _ => c.run) (Lemmas.ext fun i => by rw [Lemmas.getElem_updateLoop, MapKernel.Lemmas.getElem_run])).reindex rfl

/-- **The sum of `f x[i]`**, from `0`, in the order of the entries (`Lemmas.mapSum_eq_foldl`). No mapped tensor is built. The
kernel `c` is one work item that runs the fold. -/
@[inline, jit_unfold] def mapSum (f : X → R) (x : Tensor X I)
    (c : ∀ x : Tensor X (Fin nI), ReduceKernel R (Fin.foldl nI (fun s i => s + f x[i]) 0) := by compile_map) : R :=
  have c := c (flatT x)
  KernelOps.loopOr R .sum nI c.toOfFn.object (fun _ => foldLoop (fun s v => s + f v) 0 (flatT x))
    (fun _ => c.run) (by rw [Lemmas.foldLoop_eq, ReduceKernel.Lemmas.run_eq])

/-- **The maximum of `f x[i]`** over the entries of a nonempty `x`: the left fold of `ROps.max` from `f x[0]`
(`Lemmas.mapMax_eq_foldl`), `NaN`-propagating as `ROps.max` is. No mapped tensor is built. The kernel as for
`Tensor.mapSum`. -/
@[inline, jit_unfold] def mapMax (f : X → R) {n : Nat} (x : Tensor X (Fin (n + 1)))
    (c : ∀ x : Tensor X (Fin (n + 1)),
      ReduceKernel R (Fin.foldl n (fun m i => ROps.max m (f x[i.succ])) (f x[(0 : Fin (n + 1))])) := by compile_map) : R :=
  have c := c x
  KernelOps.loopOr R .max n c.toOfFn.object
    (fun _ => foldTailLoop (fun m v => ROps.max m (f v)) (f x[(0 : Fin (n + 1))]) x)
    (fun _ => c.run) (by rw [Lemmas.foldTailLoop_eq, ReduceKernel.Lemmas.run_eq])

/-- **`ofFn fun j => f j u[j]`, stored into the storage of `u`** when the kernel reads `u` at the entry it writes only and
nothing else holds `u`, else into a fresh tensor (`Tensor.Lemmas.getElem_updateK`). `f` may read other tensors at any entry,
and `u` through its argument (a read of `u` at another entry is allowed too, and the launch then stores into a fresh tensor). The
kernel `c` is translated by `compile_map` from `fun j => f j u[j]` for every `u`, as for `Tensor.map`; what `f` may use is listed at
`compile_ofFn` (`Kernel/OfFn/Compile.lean`). It is one launch at every size, as `Tensor.ofFnK`. -/
@[inline, jit_unfold] def updateK {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q}
    [TensorIndexType J nJ q sh] (u : Tensor X J) (f : J → X → X)
    (c : ∀ u : Tensor X J, MapKernel R (fun j => f j u[j]) u := by compile_map) : Tensor X J :=
  (c u).run

end NumLean.Tensor
