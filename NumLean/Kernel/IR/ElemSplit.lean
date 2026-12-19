/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.ElemKernel
public import NumLean.Kernel.IR.Index

/-!
# A per-element kernel with several outputs

`ElemKernel.toKernelSplit k`, for a per-element kernel `k` whose element is a small array of `m` reals: the kernel
with `m` outputs of reals in which the work item `g` stores the component `c` of its element at the position `g`
of the output `c`. One launch computes every output, and what a work item computes for one output it reuses for
the others (`docs/design/kernels.md`, "Work-group programs that proofs read"). Like `ElemKernel.toKernel`: a group
of one work item, no shared array, one step, which runs the body into a private variable and stores its
components.

The specification stays `ElemKernel.evalAt`: `ElemKernel.splitStores` is what a work item stores, and
`ElemKernel.Lemmas.evalGroup_toKernelSplit` (`IR/ElemSplitLemmas.lean`) says that the group `g` issues exactly
these stores.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {m : Nat}

/-- The variable `c` of `m` variables of the type `τ` in front of `Γ`. -/
def Var.ofReplicate {τ : Ty} (Γ : List Ty) : (m : Nat) → Fin m → Var (List.replicate m τ ++ Γ) τ
  | _ + 1, ⟨0, _⟩ => .here
  | m + 1, ⟨c + 1, h⟩ => .there (Var.ofReplicate Γ m ⟨c, Nat.lt_of_succ_lt_succ h⟩)

/-- The signature of the kernel of a per-element kernel with `m` outputs: its own, with the `m` outputs of reals
as the first buffers to store to. -/
@[reducible] def ElemKernel.splitSig (k : ElemKernel (.vec m)) : Sig :=
  { k.sig with outs := List.replicate m .real ++ k.sig.outs }

/-- The signature of the body as that of the one step, with the element as the one private variable: the
parameters behind the local index, the buffers as they are, the buffers to store to behind the outputs. -/
def ElemKernel.splitMap (k : ElemKernel (.vec m)) : Subst k.sig (stepSig k.splitSig [] 0) [.vec m] where
  param v := .param (.there v)
  buf b := b
  out o := Var.inr (List.replicate m .real) o

/-- The stores of the components of the element, the private variable, at the position of the work item. -/
def ElemKernel.splitStoresStmt (k : ElemKernel (.vec m)) : Stmt (stepSig k.splitSig [] 0) [.vec m] :=
  Stmt.seqOf (List.ofFn fun c : Fin m =>
    .store (Var.ofReplicate k.sig.outs m c) .gid (.comp (.var .here) (.litInt (c.val : Int))))

/-- The one step: the body into the private variable, then the stores of its components. -/
def ElemKernel.splitStep (k : ElemKernel (.vec m)) : Stmt (stepSig k.splitSig [] 0) [] :=
  .letMut (Expr.zeroOf (.vec m)) (.seq (k.body.toAssign k.splitMap .here) k.splitStoresStmt)

/-- **The kernel of a per-element kernel with several outputs**: one work item per group, and one step that runs
the body into a private variable and stores its component `c` at the position of the work item in the output
`c`. Reducible, as `ElemKernel.toKernel`. -/
@[reducible] def ElemKernel.toKernelSplit (k : ElemKernel (.vec m)) : Kernel where
  sig := k.splitSig
  shared := []
  sharedSizes := []
  groupAxes := []
  body := .step k.splitStep

section Eval

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- **What the work item `g` of the kernel with several outputs stores**: the stores of the statements of the
body, to the renamed buffers, then the component `c` of its element at the position `g` of the output `c`. -/
@[nospecialize] def ElemKernel.splitStores (k : ElemKernel (.vec m)) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (g : Nat) : List (Write R k.splitSig.outs) :=
  ((k.body.writes { params := params, bufs := bufs, gid := g, odims := gdims } ()).map fun w =>
      { τ := w.τ, target := Var.inr (List.replicate m .real) w.target, idx := w.idx, val := w.val }) ++
    (List.finRange m).map fun c =>
      { τ := .real, target := Var.ofReplicate k.sig.outs m c, idx := (g : Int),
        val := (k.evalAt params bufs g gdims)[c] }

end Eval

end NumLean.KernelLang
