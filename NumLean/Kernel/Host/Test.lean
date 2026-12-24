/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Codegen.Sig
public import NumLean.Kernel.Machine.CallsPre
public import NumLean.Kernel.Machine.InBounds
public import NumLean.Kernel.Run.Buffers

/-!
# The test of a launch of a compiled kernel

Before the C of a kernel runs, a launch decides (`Host.verdict`, a `Host.Verdict`):

* whether the C may run at all. It may when
  * the kernel calls no primitive with a precondition (`Kernel.hasPre`, `Machine/CallsPre.lean`), or the caller
    of the launch gives a proof that every call satisfies its precondition (`Kernel.CallsPre`; the flag `proved`
    of the test): the analyses below and the texts of the library operations are sound only under the
    preconditions of the calls;
  * the grid of the launch has no more axes than the nested loops of the host code serve (`Codegen.gridRank`);
  * every buffer of integers is stored on the host as the text reads it: an `int` buffer as 32-bit signed
    integers, a `u32`/`u64` buffer as such (`Host.storesOK`);
  * the integers of the launch fit 64 bits: `Kernel.launchWidth` gives a width (the polynomial bound of
    `Machine/Bound.lean` at the numbers of the launch), and so do the numbers of scalars of the outputs.

  Otherwise the verdict is `Verdict.semantics`: the launch runs the semantics instead;
* whether the code without bounds tests may run: `Kernel.launchInBounds … (lz := true)`, the conditions of
  `Machine/InBounds.lean` at the numbers of the launch, with the lazy guards that the generated code has: all the conditions
  of one of their lists hold.

**The test that runs is C**, printed for each kernel (`Host.Jit.entryPiece`, `Host/Jit/Entry.lean`): it is `Host.verdict`, or safer.
`Host.Plan` is what a kernel contributes to it, computed once per kernel: whether it calls a primitive with a precondition, its
bound, its conditions, the rank of its host grid, the numbers of scalars of the elements of its outputs.

**The sizes of the outputs.** `Kernel.launchWidth` is asked with `⌈m / w⌉` elements for an output of `m` scalars (`w` the scalars of
an element), so that its bound covers the `m` scalars; `Kernel.launchInBounds` with `⌊m / w⌋` elements, so that an element
inside has all its scalars inside.

The theorems are in `Host/TestLemmas.lean`: what a verdict other than `semantics` says of the launch.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

namespace Host

/-- **What a launch of a compiled kernel does**: run the semantics, or run the C with 64-bit integers, with its bounds tests or
without them (`In`). -/
inductive Verdict where
  /-- The semantics runs: the C may not. -/
  | semantics
  /-- The C with bounds tests. -/
  | i64
  /-- The C without bounds tests. -/
  | i64In
  deriving DecidableEq, Repr, Inhabited

/-- **What a kernel contributes to the test of its launches**, computed once (see the module documentation). -/
structure Plan where
  /-- `Kernel.hasPre`: the kernel calls a primitive with a precondition. -/
  pre : Bool
  /-- `Kernel.bound`. -/
  bound : Option Bound.Poly
  /-- `Kernel.boundsWhen` with lazy guards, lists of conditions of which one must hold, each condition without the
  alternatives that are no polynomials in the numbers of a launch (`Host.condLaunch`). -/
  conds : Option (List (List InBounds.Cond))
  /-- `Codegen.gridRank`. -/
  grid : Option Nat
  /-- The numbers of scalars of the elements of the outputs. -/
  owidths : List Nat
  deriving DecidableEq, Repr

/-- A condition without the alternatives that are no polynomials in the numbers of a launch
(`InBounds.SPoly.launch`): `InBounds.Cond.holds` does not count them, and the test of a launch then need not look. -/
def condLaunch : InBounds.Cond → InBounds.Cond
  | .any alts => .any (alts.filter InBounds.SPoly.launch)
  | c => c

/-- **The plan of a kernel.** `c`: its conditions, for a caller that also prints its text (`Host.bodyText`). -/
def Plan.of (k : Kernel) (c : k.GuardedConds := k.guardedConds) : Plan where
  pre := k.hasPre
  bound := k.bound
  conds := c.conds.map (List.map (List.map condLaunch))
  grid := Codegen.gridRank k
  owidths := k.sig.outs.map Ty.width

/-- The buffer is stored on the host as the text of a compiled kernel reads it: reals as they are, `int` as
32-bit signed integers, `u32` and `u64` as such. -/
def storeOK : {τ : Ty} → AnyBuf R τ → Bool
  | _, .scalar _ _ => true
  | _, .array _ _ => true
  | _, .ints (.host (.i32 _)) _ _ _ _ => true
  | _, .u32s (.host (.u32 _)) _ _ => true
  | _, .u64s (.host (.u64 _)) _ _ => true
  | _, _ => false

/-- **Every input is stored on the host as the text of a compiled kernel reads it.** -/
def storesOK : (Γ : List Ty) → Ins R Γ → Bool
  | [], _ => true
  | _ :: Γ, ins => storeOK ins.1 && storesOK Γ ins.2

/-- The grid of the launch has no more axes than the host code serves (`grid`, `Codegen.gridRank`). -/
def gridOK (grid : Option Nat) (gdims : List Nat) : Bool :=
  match grid with
  | some r => decide (gdims.length ≤ r)
  | none => true

/-- The elements of the outputs of a launch, rounded up: `ms` their scalars, `owidths` the scalars of their elements. -/
def elemsUp (owidths ms : List Nat) : List Nat :=
  ms.mapIdx fun j m => (m + owidths.getD j 1 - 1) / owidths.getD j 1

/-- The elements of the outputs of a launch, rounded down (`elemsUp`). -/
def elemsDown (owidths ms : List Nat) : List Nat := ms.mapIdx fun j m => m / owidths.getD j 1

/-- **The test of a launch** that stores to every output (`ms`: the numbers of scalars of the outputs): the semantics unless the
preconditions of the primitives are proved (`proved`) or there are none, the grid and the storages are those that the text reads,
the outputs are below `2 ^ 63` scalars, and the integers of the launch fit 64 bits; without bounds tests when the conditions of
`Machine/InBounds.lean` hold. The test that runs (`Host.Jit.entryPiece`) is this, or safer.

It decides about this launch and assumes that the kernel has compiled code, which it does not look at: for a kernel with
`Kernel.codegenIssues`, or in a process without the JIT, it may say `i64In` and the interpreter runs. Whether a launch runs compiled
code is this together with `k.codegenIssues.isEmpty` (no process can compile a kernel with issues) or, for the process that asks,
`KernelOps.compiled k`. -/
def verdict (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims ms : List Nat)
    (proved : Bool) : Verdict :=
  let ws := k.sig.outs.map Ty.width
  if k.hasPre && !proved then .semantics else
  if gridOK (Codegen.gridRank k) gdims && storesOK k.sig.bufs ins && ms.all (· < 2 ^ 63) then
    match k.launchWidth params ins gdims (elemsUp ws ms) with
    | none => .semantics
    | some _ => if k.launchInBounds params ins gdims (elemsDown ws ms) true then .i64In else .i64
  else .semantics

/-- The number of the first input that is not stored as the text of a compiled kernel reads it (`storeOK`). -/
@[nospecialize] def firstBadStore : (Γ : List Ty) → Ins R Γ → Nat → Option Nat
  | [], _, _ => none
  | _ :: Γ, ins, i => if storeOK ins.1 then firstBadStore Γ ins.2 (i + 1) else some i

/-- **Why the test of a launch gives `semantics`**, in words, for the message of the stop. The conditions are those of `verdict`, in
its order. The last reason is not one of `verdict`: the test in C (`Host.Jit.entryPiece`) computes the bound in 64 bits and also
refuses a launch whose bound fits and some number on the way to it does not (the product `2 ^ 40 * 0 * 2 ^ 40` with its factors in
another order). -/
@[nospecialize] def whySemantics (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims ms : List Nat)
    (proved : Bool) : String :=
  if k.hasPre && !proved then
    "the kernel calls primitives with preconditions (" ++ ", ".intercalate k.body.prePrims.eraseDups ++
      "), whose calls the test of a launch does not check: launch it with a proof of `Kernel.CallsPre` " ++
      "(`KernelOps.launchPre`, `launchNewPre`)"
  else if !gridOK (Codegen.gridRank k) gdims then
    s!"the grid of the launch has {gdims.length} axes and the compiled code serves {(Codegen.gridRank k).getD 0}"
  else match firstBadStore k.sig.bufs ins 0 with
  | some i => s!"the input buffer {i} is integers not stored as the compiled code reads them (on the host: `int` " ++
      "as 32-bit signed integers, `u32` and `u64` as such)"
  | none =>
    match ms.find? (2 ^ 63 ≤ ·), k.bound with
    | some m, _ => s!"an output has {m} scalars, not below 2^63"
    | none, none => "the kernel has no polynomial bound of its integers (`Kernel.bound` is `none`)"
    | none, some q =>
      let b := q.eval (k.atoms params (Ins.views k.sig.bufs ins) gdims (elemsUp (k.sig.outs.map Ty.width) ms)
        (Ins.emags k.sig.bufs ins))
      if 2 ^ 63 ≤ b then s!"the integers of this launch are bounded by {b}, not below 2^63 (no integer width fits)"
      else s!"the integers of this launch are bounded by {b}, but a number from which the compiled code computes that " ++
        "bound does not fit 64 bits"

end Host

end NumLean.KernelLang
