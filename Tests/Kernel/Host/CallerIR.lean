/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Meta.CodegenCheck
public meta import NumLean.Meta.CodegenCheck
public import NumLean
public meta import NumLean

/-!
# The code of the callers of a launch on operands

Checks on the Lean IR (`NumLean/Meta/CodegenCheck.lean`) of code that calls the operations of the host at `Float64`, **as a user's
code compiles them**: on the path that runs the C of a launch on operands (`Host.Jit.launchOn`), **no closure is built, no float
is boxed, and no tuple or list is built**.

* `callerScal`, `callerAxpy`: the real action on the flat storage of a `Complex64` tensor (`Complex64.realScalK`, `realAxpyK`,
  `Host/Complex/RealAction.lean`): a branch (the reinterpretation of the storage) before the launch;
* `opsScal`, `opsAxpy`, `opsDot`: the operations `Ops.scal`, `Ops.axpy`, `Ops.dotByChunks` over a layout of one axis;
* `instScal`, `instAxpy`, `instDot`, `instGemv`: the methods of the instance `TensorRingOps (Buffer Float64)
  Float64` over layouts of one axis (a matrix for `instGemv`): NumLean's loops below the thresholds, the launches from them on
  (`Host.tensorRingOpsAuto64`); the loops are functions of the library (`Loops64.scal₁`, …), not copies in the caller;
* `instScalAny`, `instAxpyAny`: the same methods for a shape that the caller does not know: no closure at all is built, the
  walk over several axes is in the functions for two axes and for any rank (`Loops64.scal₂`, `scalAny`).

What the preset `assertHotPath` forbids and these functions do, allowed by name: the arithmetic on natural
numbers and integers (exact), and the shape of one axis (`HTuple.leaf n`). The check is of each function itself
(`family := false`): the functions it calls on the cold paths (the launch on tuples, the copy of a shared storage) are functions of
their own.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.CallerIR

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.CodegenCheck

/-- `y := a y` on a `Complex64` tensor, by the kernel on its flat storage. -/
@[noinline] def callerScal {n : Nat} (a : Float64) (y : Complex64^[n]) : Complex64^[n] := Complex64.realScalK a y

/-- `y := a x + y` on `Complex64` tensors, by the kernel on their flat storage. -/
@[noinline] def callerAxpy {n : Nat} (a : Float64) (x : @& Complex64^[n]) (y : Complex64^[n]) : Complex64^[n] :=
  Complex64.realAxpyK a x y

/-- `Ops.scal` at `Float64` over a layout of one axis. -/
@[noinline] def opsScal {n : Nat} (a : Float64) (l : @& Layout h(n) h(n)) (hl : l.Injective) (y : Float64^[n]) :
    Float64^[n] :=
  Ops.scal a y l hl

/-- `Ops.axpy` at `Float64` over layouts of one axis. -/
@[noinline] def opsAxpy {n m : Nat} (a : Float64) (xl : @& Layout h(n) h(n)) (yl : @& Layout h(n) h(m))
    (hl : yl.Injective) (x : @& Float64^[n]) (y : Float64^[m]) : Float64^[m] :=
  Ops.axpy a x xl y yl hl

/-- `Ops.dotByChunks` at `Float64` over layouts of one axis. -/
@[noinline] def opsDot {n : Nat} (l : @& Layout h(n) h(n)) (x y : @& Float64^[n]) : Float64^[1] :=
  Ops.dotByChunks x l y l

/-- The method `tensorScal` of the instance at `Float64`, over a layout of one axis. -/
@[noinline] def instScal {n : Nat} (a : Float64) (l : @& Layout h(n) h(n)) (hl : l.Injective) (y : Float64^[n]) :
    Float64^[n] :=
  TensorRingOps.tensorScal a y l hl

/-- The method `tensorAxpy` of the instance at `Float64`, over layouts of one axis. -/
@[noinline] def instAxpy {n : Nat} (a : Float64) (l : @& Layout h(n) h(n)) (hl : l.Injective) (x : @& Float64^[n])
    (y : Float64^[n]) : Float64^[n] :=
  TensorRingOps.tensorAxpy a x l y l hl

/-- The method `tensorDot` of the instance at `Float64`, over layouts of one axis. -/
@[noinline] def instDot {n : Nat} (l : @& Layout h(n) h(n)) (x y : @& Float64^[n]) : Float64 :=
  TensorRingOps.tensorDot x l y l

/-- The method `tensorGemv` of the instance at `Float64`, for a matrix. -/
@[noinline] def instGemv {n : Nat} (m : @& Layout h(n, n) h(n * n)) (l : @& Layout h(n) h(n)) (hl : l.Injective)
    (A : @& Float64^[n * n]) (x : @& Float64^[n]) (y : Float64^[n]) : Float64^[n] :=
  TensorRingOps.tensorGemv false 1 (some 1) A m x l y l hl

/-- The method `tensorScal` of the instance at `Float64`, for a shape the caller does not know. -/
@[noinline] def instScalAny {r : Rank} {shape : Shape r} {n : Nat} (a : Float64) (l : @& Layout shape h(n))
    (hl : l.Injective) (y : Float64^[n]) : Float64^[n] :=
  TensorRingOps.tensorScal a y l hl

/-- The method `tensorAxpy` of the instance at `Float64`, for a shape the caller does not know. -/
@[noinline] def instAxpyAny {r : Rank} {shape : Shape r} {n : Nat} (a : Float64) (l : @& Layout shape h(n))
    (hl : l.Injective) (x : @& Float64^[n]) (y : Float64^[n]) : Float64^[n] :=
  TensorRingOps.tensorAxpy a x l y l hl

/-- `assertHotPath` on `decl` and on its copy without the arguments that are only types (`decl._redArg`), when
the compiler made one: the function itself, not the functions it calls. -/
meta def assertHot (decl : Lean.Name) (allow : List String) : Lean.CoreM Unit := do
  assertHotPath decl (allow := allow) (family := false)
  let r := decl ++ `_redArg
  if (Lean.IR.findEnvDecl (← Lean.getEnv) r).isSome then
    assertHotPath r (allow := allow) (family := false)

/-- `assertIRLacks` on the IR of `decl` without the names of closed constants (`…_closed_<k>`): such a constant
runs once, at initialization, and the compiler shares it between functions under the name of the
specialization that made it first (a name that may contain a word looked for though the constant is a number). -/
meta def assertLacks (decl : Lean.Name) (needles : List String) : Lean.CoreM Unit := do
  let ir ← irOf decl
  let words := (ir.split (fun c => c == ' ' || c == '\n' || c == ';' || c == '(' || c == ')')).toList.map (·.toString)
  let kept := " ".intercalate (words.filter fun w => !containsStr w "_closed_")
  for s in needles do
    if containsStr kept s then throwError "IR of {decl} mentions `{s}`:\n{ir}"

run_meta do
  for d in [``callerScal, ``callerAxpy, ``opsScal, ``opsAxpy, ``opsDot, ``instScal, ``instAxpy, ``instDot,
      ``instGemv] do
    assertHot d ["Nat.", "Int.", "ctor_1[NumLean.HTuple.leaf]", "ctor_2[NumLean.HTuple.prod]"]
  -- for a shape the caller does not know, no closure is built, whatever the axes; the loops are the library's
  for (d, loop) in [(``instScalAny, "Loops64.scal"), (``instAxpyAny, "Loops64.axpy")] do
    let ir ← irOf (d ++ `_redArg)
    for s in ["₁", "₂", "Any"] do
      unless containsStr ir (loop ++ s) do throwError "{d} does not call {loop ++ s}:\n{ir}"
    if containsStr ir "pap " then throwError "{d}: a closure is built:\n{ir}"
  -- the launch is on operands
  for d in [``callerScal, ``callerAxpy, ``opsScal, ``opsAxpy, ``opsDot] do
    assertIRHas d ["Host.Jit.launchOn"] (family := true)

end NumLean.Tests.KernelLang.Host.CallerIR
