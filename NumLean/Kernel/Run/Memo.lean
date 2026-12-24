/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Lean
public meta import Lean
public import NumLean.Kernel.IR.Prog

/-!
# A kernel made from run-time parameters, built once: `Kernel.memo`

A kernel that depends on numbers known at run time (`blockValue d p`, for the degree `p` of a user) is a new object at
every call of the function that makes it. A launch finds what it prepared of a kernel by the address of the object, or else
by walking the object graph, which for a large kernel takes longer than a small launch, or exceeds what the memo walks.
`Kernel.memo fam a` is the kernel `fam a`, made once per process and per value of `a`: every launch is given the same object.

```lean
(blockValue d p).runFlat params ins gdims (K := Kernel.memo (fun (d, p) => (blockValue d p).toKernel) (d, p))
```

The memo compares `fam` with the values it captures, and `a`, at every launch: what the kernel depends on belongs in `a`, and a
family that captures a large object pays a walk over it. Keys that share a bucket of the memo all stay; of more than 16384 the
oldest goes (`MEMO_CAP`).

**Compiled code only.** Where the interpreter of Lean runs the launch (`#eval` in a module without native code, the editor), a
closure is an object that the memo cannot compare, so the kernel may be built at every launch. The result is the same.

A launch that stops the program names the kernel by the family and the argument (`Kernel.MemoName`).

`memoForImpl` is the memo of the runtime (`c/numlean_jit.c`), used here and by `Host.Jit.Prepared.ofKernelMemo`. Its tags:
`0` a prepared kernel of a kernel object, `1` a kernel of a family and an argument, `2` the name of a kernel object, `3` the
description of a kernel object in messages and counts (`Host.Jit.describe`, a `String`). There
are no theorems here.
-/

@[expose] public section

namespace NumLean.KernelLang

universe u v

/-- **What is computed once per object**: `make key`, computed once per object `key` and tag, while the entry stays in
a table of the runtime (`numlean_jit_memo`, `c/numlean_jit.c`, the memo of NumLeanOpenCL: by the address of the
object, or else by its structure, a hash and a comparison of the object graphs). `unsafe`: the value kept is
returned at the type of the caller, so two callers with one key and tag and two types would confuse them. Every tag has
one caller and one type (module documentation). -/
@[extern "numlean_jit_memo"] unsafe def memoForImpl {α : Type u} {β : Type v} (key : @& α) (_tag : UInt64)
    (make : α → β) : β :=
  make key

/-- The kernel object `k`, with `name` kept as the value of `memoForImpl k 2` from now on, while the entry stays. `unsafe`
as `memoForImpl`. -/
@[extern "numlean_jit_memo_name"] unsafe def memoName (k : Kernel) (_name : @& String) : Kernel := k

/-- The name that `Kernel.memo` gave the kernel object `k`, `""` when there is none (or its entry is gone). `unsafe`: the
value depends on what ran before, so only the message of a program that stops may read it. -/
@[noinline, nospecialize] unsafe def Kernel.memoNameOf (k : Kernel) : String := memoForImpl k 2 fun _ => ""

/-- **The name of the kernels of a family** `fam`, for the message of a launch that stops the program: logically of no
importance, found by `kernel_memo_name`. -/
def Kernel.MemoName {α : Type u} (_fam : α → Kernel) : Type u := α → String

open Lean Meta Elab Lean.Elab.Tactic in
/-- The name of a family of kernels (`Kernel.MemoName fam`): the text of `fam`, on one line, and the argument when its type
has a `ToString`. -/
elab "kernel_memo_name" : tactic => do
  let goal ← getMainGoal
  goal.withContext do
    let t ← instantiateMVars (← goal.getType)
    let t ← whnfR t
    let .app (.app (.const ``Kernel.MemoName [u]) α) fam := t
      | throwError "kernel_memo_name: the goal is not `Kernel.MemoName fam`:{indentExpr t}"
    let words := (((← ppExpr fam).pretty (width := 100000)).split Char.isWhitespace).toStringList.filter (!·.isEmpty)
    let text := " ".intercalate words
    let shown ← withLocalDeclD `a α fun a => do
      let body ← try
          let inst ← synthInstance (mkApp (mkConst ``ToString [u]) α)
          let s := mkApp3 (mkConst ``toString [u]) α inst a
          mkAppM ``HAppend.hAppend #[toExpr s!"{text} at ", s]
        catch _ => pure (toExpr text)
      mkLambdaFVars #[a] body
    goal.assign (← mkExpectedTypeHint shown t)

/-- The run-time body of `Kernel.memoNamed`: the kernel kept in the memo of the runtime under the key `(fam, a)` and the tag `1`,
and its name noted under the kernel object. -/
@[inline] unsafe def Kernel.memoImpl {α : Type u} (fam : α → Kernel) (a : α) (name : Kernel.MemoName fam) : Kernel :=
  memoForImpl (fam, a) 1 fun x => memoName (x.1 x.2) (name x.2)

/-- `Kernel.memo` with the name of the kernels given. Logically `fam a`. Trusted: the memo compares `fam` by its code and
the values it captures and `a` by its structure, so the kernel it returns was made by an equal function from an equal
argument. -/
@[reducible, implemented_by Kernel.memoImpl]
def Kernel.memoNamed {α : Type u} (fam : α → Kernel) (a : α) (_name : Kernel.MemoName fam) : Kernel := fam a

/-- **The kernel `fam a` of a family, made once per process and per value of `a`** (module documentation). Logically it is
`fam a`, and it is reducible, so its signature is seen to be that of `fam a` and a launch of it is the launch of
`fam a` by `rfl`. An argument that cannot be compared (one that holds a thunk or a reference) gains nothing: its kernel is
made at every call, and each stays in the memo until the table is full (`MEMO_CAP`). -/
@[reducible, inline]
def Kernel.memo {α : Type u} (fam : α → Kernel) (a : α) (name : Kernel.MemoName fam := by kernel_memo_name) : Kernel :=
  Kernel.memoNamed fam a name

end NumLean.KernelLang
