/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.ElemSplit
public import NumLean.Kernel.Run.LaunchLemmas

/-!
# A per-element kernel with several outputs on tensors: the values

* `ElemKernel.Lemmas.getElem_runSplit`: the entry `g` of the output `c` of `ElemKernel.runSplit` is the component
  `c` of the element of the work item `g`;
* `ElemKernel.Lemmas.getElem_runSplitInPlace`: the same in place, the element computed from the contents of the
  buffers before the launch.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] {m : Nat}

/-- An entry of an output of a launch is the value of the store of the launch there. -/
theorem ElemKernel.Internal.stores_run_split (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (n : Nat) (c : Fin m) (g : Nat) (hg : g < axesSize gdims)
    (hn : g < n) (f : Nat → R) :
    Stores.run n (k.toKernelSplit.outStores params bufs gdims c.val) f g = (k.evalAt params bufs g gdims)[c] := by
  have key := (ElemKernel.Lemmas.independentAll_toKernelSplit k params bufs gdims (List.replicate (c.val + 1) n)
    (by simp)).2 c.val (by simp)
  simp only [List.getElem_replicate] at key
  have hmem : ((g : Int), (k.evalAt params bufs g gdims)[c]) ∈ k.toKernelSplit.outStores params bufs gdims c.val := by
    rw [ElemKernel.Lemmas.outStores_toKernelSplit]
    exact List.mem_map.mpr ⟨g, List.mem_range.mpr hg, rfl⟩
  have := Stores.Lemmas.run_eq_writer key f hmem ⟨Int.natCast_nonneg _, by show (g : Int) < (n : Int); exact_mod_cast hn⟩
  simpa using this

/-- **The entry `g` of the output `c` of a per-element kernel with several outputs** is the component `c` of the
element of the work item `g`. -/
theorem ElemKernel.Lemmas.getElem_runSplit (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {K : Kernel} {hK : K = k.toKernelSplit}
    (c : Fin (List.replicate m (axesSize gdims)).length) (g : Fin (List.replicate m (axesSize gdims))[c.val]) :
    ((k.runSplit params ins gdims K hK).get c)[g]
      = (k.evalAt params (Ins.views k.sig.bufs ins) g.val gdims)[(⟨c.val, by simpa using c.isLt⟩ : Fin m)] := by
  unfold ElemKernel.runSplit
  rw [Kernel.Lemmas.getElem_runAllNew]
  have hg : g.val < axesSize gdims := by simpa using g.isLt
  exact ElemKernel.Internal.stores_run_split k params _ gdims _ ⟨c.val, by simpa using c.isLt⟩ g.val hg g.isLt _

omit [ROps R] [KernelOps R] in
/-- An output of the launch into the buffers `vs` is one of the `m` components. -/
theorem ElemKernel.Internal.lt_of_sizes {k : ElemKernel (.vec m)} (ins : Ins R k.sig.bufs)
    (vs : List (Var k.sig.bufs .real)) (hm : vs.length ≤ m) (c : Fin (OutDecl.sizes ins (k.splitDecls vs)).length) :
    c.val < m := by
  have h2 : (OutDecl.sizes ins (k.splitDecls vs)).length = vs.length :=
    (OutDecl.Internal.length_sizes ins _).trans (List.length_map _)
  have := c.isLt
  omega

/-- **The entry `g` of the output `c` of a per-element kernel with several outputs in place** (the storage of
`vs[c]`) is the component `c` of the element of the work item `g`, from the contents of the buffers before the
launch, for `g` a work item of the launch. -/
theorem ElemKernel.Lemmas.getElem_runSplitInPlace (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (vs : List (Var k.sig.bufs .real)) (hm : vs.length ≤ m)
    (hown : (vs.all fun v => k.body.ownLoads v.idx 1) = true) (hnd : (vs.map Var.idx).Nodup)
    {K : Kernel} {hK : K = k.toKernelSplit} (c : Fin (OutDecl.sizes ins (k.splitDecls vs)).length)
    (g : Fin (OutDecl.sizes ins (k.splitDecls vs))[c.val]) (hg : g.val < axesSize gdims) :
    ((k.runSplitInPlace params ins gdims vs hm hown hnd K hK).get c)[g]
      = (k.evalAt params (Ins.views k.sig.bufs ins) g.val gdims)[(⟨c.val, ElemKernel.Internal.lt_of_sizes ins vs hm c⟩ :
          Fin m)] := by
  unfold ElemKernel.runSplitInPlace
  rw [Kernel.Lemmas.getElem_runAllInPlace]
  exact ElemKernel.Internal.stores_run_split k params (Ins.views k.sig.bufs ins) gdims _
    ⟨c.val, ElemKernel.Internal.lt_of_sizes ins vs hm c⟩ g.val hg g.isLt _

end NumLean.KernelLang
