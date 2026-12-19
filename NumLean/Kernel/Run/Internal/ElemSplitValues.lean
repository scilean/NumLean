/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.ElemSplit
public import NumLean.Kernel.Run.LaunchLemmas

/-!
# The values of a launch of a per-element kernel with several outputs

The proofs behind `Run/ElemSplitLemmas.lean`:

* `ElemKernel.Internal.stores_run_split`: an entry of an output of the launch is the value of its store there;
* `ElemKernel.Internal.lt_of_sizes`: an output of the launch into the buffers `vs` is one of the `m` components.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] {m : Nat}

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

omit [ROps R] in
/-- An output of the launch into the buffers `vs` is one of the `m` components. -/
theorem ElemKernel.Internal.lt_of_sizes {k : ElemKernel (.vec m)} (ins : Ins R k.sig.bufs)
    (vs : List (Var k.sig.bufs .real)) (hm : vs.length ≤ m) (c : Fin (OutDecl.sizes ins (k.splitDecls vs)).length) :
    c.val < m := by
  have h2 : (OutDecl.sizes ins (k.splitDecls vs)).length = vs.length :=
    (OutDecl.Internal.length_sizes ins _).trans (List.length_map _)
  have := c.isLt
  omega


end NumLean.KernelLang
