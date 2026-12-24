/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.Internal.ElemSplit

/-!
# A per-element kernel with several outputs on tensors

A per-element kernel whose element is a small array of `m` reals, launched once into `m` outputs of reals
(`ElemKernel.toKernelSplit`, `IR/ElemSplit.lean`): the work item `g` stores the component `c` of its element at
the position `g` of the output `c`. For updates that compute several fields from the same loads (the three
components of a Yee half step), one launch instead of `m`.

* `ElemKernel.runSplit k params ins gdims`: into `m` fresh outputs of `axesSize gdims` reals;
* `ElemKernel.runSplitInPlace k params ins gdims vs hown hnd`: the output `c` is the storage of the input buffer
  `vs[c]`, which the work item may read at its own position (`Body.ownLoads`, checked by `decide`).

As for one output, the launch takes no proof of independence (`ElemKernel.Lemmas.independentAll_toKernelSplit`,
for every kernel); in place takes the check of the loads, one `decide`. The values:
`ElemKernel.Lemmas.getElem_runSplit`, `getElem_runSplitInPlace`, the component `c` of `ElemKernel.evalAt`. Proved in
`Run/Internal/ElemSplit.lean`; every launch takes a kernel object `K` built once, as `ElemKernel.runFlat`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {m : Nat}

/-- **What a launch of a per-element kernel with several outputs stores to the output `j`**: the component `j` of
the element of every work item `g`, at `g`. -/
theorem ElemKernel.Lemmas.outStores_toKernelSplit (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (j : Fin m) :
    k.toKernelSplit.outStores params bufs gdims j.val
      = (List.range (axesSize gdims)).map fun g : Nat => ((g : Int), (k.evalAt params bufs g gdims)[j]) :=
  ElemKernel.Internal.outStores_toKernelSplit k params bufs gdims j

/-- **A per-element kernel with several outputs is independent** for each of its `m` outputs, whatever their
sizes. -/
theorem ElemKernel.Lemmas.independentAll_toKernelSplit (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (ms : List Nat) (hms : ms.length ≤ m) :
    k.toKernelSplit.IndependentAll params bufs gdims ms :=
  ElemKernel.Internal.independentAll_toKernelSplit k params bufs gdims ms hms

/-- The output `o` of a per-element kernel with several outputs may be stored into the input buffer `j` of reals
when the body loads that buffer at the position of the work item only (`Body.ownLoads`, by `decide`). -/
theorem ElemKernel.Lemmas.inPlaceAt_split_of_ownLoads (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (o : Fin m) (j : Var k.sig.bufs .real) (n : Nat)
    (h : k.body.ownLoads j.idx 1 = true) : k.toKernelSplit.InPlaceAt params bufs gdims o.val 1 j.idx n :=
  ElemKernel.Internal.inPlaceAt_split_of_ownLoads k params bufs gdims o j n h

section Tensor

variable {Rs : Type} [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- The initial contents of outputs that are all the storage of buffers: none. -/
def OutDecl.bufInits {Γ : List Ty} : (vs : List (Var Γ .real)) → OutDecl.Inits R (vs.map OutDecl.buf)
  | [] => ()
  | _ :: vs => OutDecl.bufInits vs

/-- The declarations of the outputs stored into the buffers `vs`. -/
@[reducible] def ElemKernel.splitDecls (k : ElemKernel (.vec m)) (vs : List (Var k.sig.bufs .real)) :
    List (OutDecl k.sig.bufs) :=
  vs.map .buf

/-- **The outputs of a per-element kernel with several outputs may be stored into the buffers `vs`**, when the
body loads each of them at the position of the work item only and they are different buffers. -/
theorem ElemKernel.Lemmas.inPlaceAll_split (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (vs : List (Var k.sig.bufs .real)) (hm : vs.length ≤ m)
    (hown : (vs.all fun v => k.body.ownLoads v.idx 1) = true) (hnd : (vs.map Var.idx).Nodup) :
    k.toKernelSplit.InPlaceAll params ins gdims (k.splitDecls vs) :=
  ElemKernel.Internal.inPlaceAll_split k params ins gdims vs hm hown hnd

section Launch

variable [KernelOps R]

/-- **A per-element kernel with several outputs**: one launch over the axes `gdims` into `m` fresh outputs of
`axesSize gdims` reals; the entry `g` of the output `c` is the component `c` of the element of the work item `g`
(`ElemKernel.Lemmas.getElem_runSplit`). -/
@[inline, jit_unfold] def ElemKernel.runSplit (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (K : Kernel := k.toKernelSplit)
    (hK : K = k.toKernelSplit := by rfl) : Outs R (List.replicate m (axesSize gdims)) :=
  (Kernel.built k.toKernelSplit K hK).runAllNew params ins gdims _
    (ElemKernel.Lemmas.independentAll_toKernelSplit k params (Ins.views k.sig.bufs ins) gdims _
      (by rw [List.length_replicate]))

/-- **A per-element kernel with several outputs, in place**: the output `c` is the storage of the input buffer
`vs[c]`, which the work items read at their own positions. Logically the elements are computed from the contents
of the buffers before the launch (`ElemKernel.Lemmas.getElem_runSplitInPlace`). -/
@[inline, jit_unfold] def ElemKernel.runSplitInPlace (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (vs : List (Var k.sig.bufs .real)) (hm : vs.length ≤ m)
    (hown : (vs.all fun v => k.body.ownLoads v.idx 1) = true) (hnd : (vs.map Var.idx).Nodup)
    (K : Kernel := k.toKernelSplit) (hK : K = k.toKernelSplit := by rfl) :
    Outs R (OutDecl.sizes ins (k.splitDecls vs)) :=
  (Kernel.built k.toKernelSplit K hK).runAllInPlace params ins gdims (k.splitDecls vs) (OutDecl.bufInits vs)
    (ElemKernel.Lemmas.independentAll_toKernelSplit k params (Ins.views k.sig.bufs ins) gdims _
      (by rw [OutDecl.Internal.length_sizes, List.length_map]; exact hm))
    (ElemKernel.Lemmas.inPlaceAll_split k params ins gdims vs hm hown hnd)

end Launch

end Tensor

end NumLean.KernelLang
