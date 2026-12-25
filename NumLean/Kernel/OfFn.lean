/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Complex.ReprLemmas
public import NumLean.Kernel.Run.ElemKernel
public import NumLean.Kernel.Run.ElemKernelLemmas

/-!
# `Tensor.ofFnK`: `Tensor.ofFn` as one kernel launch

`Tensor.ofFnK f` is `Tensor.ofFn f` (`Tensor.Lemmas.ofFnK_eq`, `Kernel/OfFnLemmas.lean`), computed by **one launch
of a per-element kernel** that the tactic `compile_ofFn` (`Kernel/OfFn/Compile.lean`) translates from the body of `f`
when the term is elaborated:

```lean
def cell (input hidden cell : R^[b]) (W : R^[l, 2, 4, b]) (i : Fin l) : R^[b] :=
  Tensor.ofFnK fun j =>
    let f := sigmoid (input[j] * W[i, 0, 0, j] + W[i, 1, 0, j])
    cell[j] * f
```

The translation is a meta-program; it proves what it produces, so `Tensor.ofFnK f` is `Tensor.ofFn f` in every
model, with no trusted step. The launch is `ElemKernel.run` (`Kernel/Run/ElemKernel.lean`), so it goes through `KernelOps R`
as that of every kernel: the host at `Float32` and `Float64` (its JIT, or the code that `@[jit_precompile]` on the declaration
compiled with the module), the device on device tensors, the interpreter by default.

* `OfFnKernel R f`: a per-element kernel with its parameters and input buffers, and the proof that the element of
  the work item `j` is `f j`. `compile_ofFn` builds one from `f`: the captured scalars and numbers become the
  parameters of the kernel, the captured tensors its input buffers, and the work item reads its index from the
  axes of the launch. It knows no backend and has no code;
* `Tensor.ofFnK f (c := by compile_ofFn)`: the launch.

What the body of `f` may use is listed at `compile_ofFn` (`Kernel/OfFn/Compile.lean`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- `compile_ofFn`: proves `OfFnKernel R f` by translating the body of `f` to a per-element kernel. The elaborator
is in `Kernel/OfFn/Compile.lean`; the syntax is declared here so that `Tensor.ofFnK` can name it as its default. -/
syntax (name := compileOfFn) "compile_ofFn" : tactic

/-- **The elements a per-element kernel computes**: the scalar `R` (IR `real`), the small tensors
`SmallTensor R s` (IR `real[s]`) and a complex scalar over `R` (IR `real[2]`, its parts). `out` is the IR type, `toX` reads its
value as an `X` (the identity at the first two, `Cx.ofPair` at a complex scalar), `run` is the launch over the axes of `J`
(`ElemKernel.run`, `ElemKernel.runArr`) of the kernel object `K`, which is `k.toKernel` built once, and `getElem_run` says that its entry `j` is the element of the work item `j`.

**In place**: a tensor of `X` is a buffer of reals, its flat storage, with `bufSize n` scalars for `n` entries (`n`, and `n` times
the number of components of a small tensor or a complex scalar), and `runOn` is the launch that stores into such an input
buffer `b` of the kernel. It takes the check that the kernel loads `b` at its own element only (`Body.ownLoads`, `IR/OwnLoads.lean`).
Logically it is the launch `run` (`getElem_runOn`). -/
class KernelElem (X : Type) (R : outParam Type) {Rs : outParam Type}
    {Rt : outParam ({r : Rank} → Shape r → Type)} [ROps R] [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
    [ArrayType Rs R] {Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX] where
  /-- The IR type of an element. -/
  out : Ty
  /-- An element of the IR type as an `X`. -/
  toX : out.denote R → X
  /-- The launch over the axes of `J`. -/
  run [KernelOps R] (k : ElemKernel out) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (J : Type) {nJ : Nat}
    [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh] (K : Kernel) (hK : K = k.toKernel) : Tensor X J
  /-- The entry `j` of the launch is the element of the work item `j`. -/
  getElem_run [KernelOps R] (k : ElemKernel out) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (J : Type)
    {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh] (K : Kernel) (hK : K = k.toKernel)
    (j : J) :
    (run k params ins J K hK)[j] = toX (k.evalAt params (Ins.views k.sig.bufs ins) (IndexType.toFin j).val sh.toList)
  /-- The number of scalars of the flat storage of a tensor of `n` entries. -/
  bufSize : Nat → Nat
  /-- The launch over the axes of `J` that stores into the input buffer `b`. -/
  runOn [KernelOps R] (k : ElemKernel out) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (b : Var k.sig.bufs .real) (own : k.body.ownLoads b.idx out.outWidth = true) (J : Type) {nJ : Nat}
    [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh] (size : (ins.get b).size = bufSize nJ)
    (K : Kernel) (hK : K = k.toKernel) : Tensor X J
  /-- The entry `j` of the launch in place is the element of the work item `j`, from the contents of the buffers before the
  launch. -/
  getElem_runOn [KernelOps R] (k : ElemKernel out) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (b : Var k.sig.bufs .real) (own : k.body.ownLoads b.idx out.outWidth = true) (J : Type) {nJ : Nat}
    [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh] (size : (ins.get b).size = bufSize nJ)
    (K : Kernel) (hK : K = k.toKernel) (j : J) :
    (runOn k params ins b own J size K hK)[j]
      = toX (k.evalAt params (Ins.views k.sig.bufs ins) (IndexType.toFin j).val sh.toList)

attribute [jit_unfold] KernelElem.run KernelElem.runOn

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- Scalars: a kernel of `real`, `ElemKernel.run`. -/
@[jit_unfold]
instance KernelElem.instReal : KernelElem R R where
  out := .real
  toX x := x
  run k params ins J _ _ _ _ _ K hK := k.run params ins J K hK
  getElem_run := by intros; exact ElemKernel.Lemmas.getElem_run ..
  bufSize n := n
  runOn k params ins b own J _ _ _ sh _ size K hK :=
    (k.runFlatInPlace params ins sh.toList b (ElemKernel.Lemmas.inPlace_of_ownLoads k _ _ _ b _ own) K hK).reindex size
  getElem_runOn := by
    intro _ k params ins b own J _ _ _ sh _ size K hK j
    have hg : (IndexType.toFin j).val < axesSize sh.toList := by rw [Lemmas.axesSize_shape J]; exact (IndexType.toFin j).isLt
    have hd : Ty.outWidth .real * (IndexType.toFin j).val + 0 < (ins.get b).size := by
      rw [size]; have := (IndexType.toFin j).isLt; simp only [Ty.outWidth]; omega
    have h := ElemKernel.Lemmas.getElem_runFlatInPlace k params ins sh.toList b
      (ElemKernel.Lemmas.inPlace_of_ownLoads k _ _ _ b _ own) (K := K) (hK := hK) _ 0 hg Nat.one_pos hd
    rw [Tensor.Lemmas.getElem_reindex]
    refine Eq.trans ?_ h
    congr 1
    exact Fin.ext (by simp [IndexType.fromFin, Ty.outWidth])

/-- Small tensors: a kernel of `real[s]`, `ElemKernel.runArr`. -/
@[jit_unfold]
instance KernelElem.instSmall {r : Rank} {s : Shape r} : KernelElem (SmallTensor R s) R where
  out := .arr s
  toX x := x
  run k params ins J _ _ _ _ _ K hK := k.runArr params ins J K hK
  getElem_run := by intros; exact ElemKernel.Lemmas.getElem_runArr ..
  bufSize n := n * s.numel
  runOn k params ins b own J nJ _ _ sh _ size K hK :=
    (Tensor.ofFlat (I := Fin nJ) ((k.runFlatInPlace params ins sh.toList b
      (ElemKernel.Lemmas.inPlace_of_ownLoads k _ _ _ b _ own) K hK).reindex size)).reindex rfl
  getElem_runOn := by
    intro _ k params ins b own J _ _ _ sh _ size K hK j
    have hg : (IndexType.toFin j).val < axesSize sh.toList := by rw [Lemmas.axesSize_shape J]; exact (IndexType.toFin j).isLt
    apply Lemmas.SmallTensor.ext_flat
    intro c
    rw [Tensor.Lemmas.getElem_reindex, Lemmas.getFlat_getElem_ofFlat, Tensor.Lemmas.getElem_reindex]
    have hd : s.numel * (IndexType.toFin j).val + c.val < (ins.get b).size := by
      rw [size]
      calc s.numel * (IndexType.toFin j).val + c.val
        _ < s.numel * (IndexType.toFin j).val + s.numel := by have := c.isLt; omega
        _ = s.numel * ((IndexType.toFin j).val + 1) := (Nat.mul_succ ..).symm
        _ ≤ s.numel * _ := Nat.mul_le_mul_left _ (IndexType.toFin j).isLt
        _ = _ := Nat.mul_comm ..
    refine Eq.trans ?_ ((ElemKernel.Lemmas.getElem_runFlatInPlace k params ins sh.toList b
      (ElemKernel.Lemmas.inPlace_of_ownLoads k _ _ _ b _ own) (K := K) (hK := hK) _ c.val hg c.isLt hd).trans
        (by simp [Ty.scalar]))
    congr 1

/-- Complex scalars: a kernel of `real[2]`, `ElemKernel.runArr`, whose result is read as complex scalars (the same storage
on packed buffers, `PairStorage`). `ComplexPairOps R K` keeps the instance off the real scalars. -/
@[jit_unfold]
instance KernelElem.instComplex {K Ks : Type} [RCOps R K] [ComplexPairOps R K] [ArrayType Ks K] [HasDefaultFlatRepr K Ks]
    [PairStorage R K Rs Ks] : KernelElem K R where
  out := .arr h(2)
  toX p := Cx.ofPair p
  run k params ins J _ _ _ _ _ K hK := Cx.ofPairs (k.runArr params ins J K hK)
  getElem_run := by
    intro _ k params ins J _ _ _ _ _ K hK j
    rw [Cx.Lemmas.getElem_ofPairs, ElemKernel.Lemmas.getElem_runArr]
  bufSize n := n * 2
  runOn k params ins b own J _ _ _ sh _ size K hK :=
    (Cx.ofFlatPairs ((k.runFlatInPlace params ins sh.toList b
      (ElemKernel.Lemmas.inPlace_of_ownLoads k _ _ _ b _ own) K hK).reindex size)).reindex rfl
  getElem_runOn := by
    intro _ k params ins b own J _ _ _ sh _ size K hK j
    have hj := (IndexType.toFin j).isLt
    have hg : (IndexType.toFin j).val < axesSize sh.toList := by rw [Lemmas.axesSize_shape J]; exact hj
    have h : ∀ c : Nat, (hc : c < 2) → _ := fun c hc => ElemKernel.Lemmas.getElem_runFlatInPlace k params ins sh.toList b
      (ElemKernel.Lemmas.inPlace_of_ownLoads k _ _ _ b _ own) (K := K) (hK := hK) _ c hg hc
      (by rw [size]; show 2 * _ + c < _; omega)
    rw [Tensor.Lemmas.getElem_reindex, Cx.Lemmas.getElem_ofFlatPairs]
    congr 1
    refine Cx.Lemmas.ext ?_ ?_
    · rw [Cx.Lemmas.re_mk, Tensor.Lemmas.getElem_reindex]
      exact h 0 Nat.two_pos
    · rw [Cx.Lemmas.im_mk, Tensor.Lemmas.getElem_reindex]
      exact h 1 Nat.one_lt_two

/-- **A per-element kernel that computes `f`**: the kernel, its parameters and its input buffers, and the proof
that the work item at the position of `j : J`, in a launch over the axes of `J`, computes `f j`.

It carries the **kernel object** that a launch hands to the backend: `kernel.toKernel`, which `compile_ofFn` declares as a
constant beside the kernel, so that a launch in a definition that is generic, or inside a lambda, does not build it again
(`docs/design/kernels.md`, "The launch object of a site"). Every launch of an `OfFnKernel` gives `object` as the `K` of
`ElemKernel.run`. -/
structure OfFnKernel (R : Type) {Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] {X : Type} {Ks K : Type} {nX : Nat}
    [HasDefaultFlatRepr X Ks] [ArrayType Ks K] [HasFlatRepr X Ks nX] [ke : KernelElem X R] {J : Type} {nJ : Nat}
    [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh] (f : J → X) : Type 2 where
  /-- The kernel. -/
  kernel : ElemKernel ke.out
  /-- Its parameters: the captured scalars and numbers. -/
  params : Env R kernel.sig.params
  /-- Its input buffers: the captured tensors. -/
  ins : Ins R kernel.sig.bufs
  /-- The work item `j` computes `f j`. -/
  evalAt_eq : ∀ j : J,
    ke.toX (kernel.evalAt params (Ins.views kernel.sig.bufs ins) (IndexType.toFin j).val sh.toList) = f j
  /-- The kernel object, built once. -/
  object : Kernel
  /-- It is that of the kernel. -/
  object_eq : object = kernel.toKernel

end NumLean.KernelLang

namespace NumLean.Tensor

open NumLean.KernelLang

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q} [TensorIndexType J nJ q sh]

/-- **`Tensor.ofFn f` as one kernel launch** (`Tensor.Lemmas.ofFnK_eq`): the kernel is translated from the body of
`f` by `compile_ofFn` when the term is elaborated, and launched over the axes of `J` (`ElemKernel.run`, or `ElemKernel.runArr`
for small tensors). -/
@[inline, jit_unfold] def ofFnK [KernelOps R] {X : Type} {Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K]
    [HasFlatRepr X Ks nX] [ke : KernelElem X R] (f : J → X) (c : OfFnKernel R f := by compile_ofFn) : Tensor X J :=
  ke.run c.kernel c.params c.ins J c.object c.object_eq

end NumLean.Tensor
