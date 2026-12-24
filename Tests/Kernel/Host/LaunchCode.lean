/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Meta.CodegenCheck
public meta import NumLean.Meta.CodegenCheck
public import NumLean
public meta import NumLean
public import Tests.Kernel.Run.MultiOut

/-!
# The code of a definition that launches kernels: one call per launch

Checks on the Lean IR (`NumLean/Meta/CodegenCheck.lean`) of definitions at `Float64` that call code generic in the scalar, which is
specialised to them (SciLeanAMR's gap amr-126: a definition with many launches exceeded the heartbeats of the compiler, each launch
was inlined into it with the interpreter).

* `callFresh`, `callFrom`: a launch into a fresh output and from initial contents: the code compiled with
  the caller calls `launchNewImpl` or `launchImpl`, and has neither the steps of a launch nor the interpreter;
* `callMany`, `callSixteen`: a definition with sixteen launches, inlined into it or through generic code, has less than `codePerLaunch` bytes of IR for
  each, the arguments of the launches included.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.LaunchCode

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.CodegenCheck

/-- `a * x[gid] + y[gid]`. -/
def axpyK : ElemKernel .real := kernel% (a : real) [x, y] => return a * x[gid] + y[gid]

section Generic

variable {R Rs : Type} [RealModelOps R Rs]

/-- A launch into a fresh output. -/
def fresh (a : R) {n : Nat} (x y : R^[n]) : R^[n] :=
  axpyK.run (a, ()) (AnyBuf.ofTensor x, AnyBuf.ofTensor y, ()) (Fin n)

/-- `fresh`, inlined into its callers. -/
@[inline] def freshInline (a : R) {n : Nat} (x y : R^[n]) : R^[n] :=
  axpyK.run (a, ()) (AnyBuf.ofTensor x, AnyBuf.ofTensor y, ()) (Fin n)

/-- A launch with two outputs, from initial contents. -/
def fromTwo {n : Nat} (x y z : R^[n]) : R^[n] :=
  (MultiOut.pair.runAll (ms := [n, n]) () (AnyBuf.ofTensor x, ()) [n / 4] (y, z, ()) (MultiOut.pair_independentAll _ _ n n)).1

/-- Four launches. -/
def four (a : R) {n : Nat} (x y : R^[n]) : R^[n] := fresh a (fresh a (fresh a (fresh a x y) y) y) y

/-- Sixteen launches. -/
def sixteen (a : R) {n : Nat} (x y : R^[n]) : R^[n] := four a (four a (four a (four a x y) y) y) y

end Generic

/-- `fresh` at `Float64`. -/
@[noinline] def callFresh {n : Nat} (a : Float64) (x y : Float64^[n]) : Float64^[n] := fresh a x y

/-- `fromTwo` at `Float64`. -/
@[noinline] def callFrom {n : Nat} (x y z : Float64^[n]) : Float64^[n] := fromTwo x y z

/-- Sixteen launches written into one definition at `Float64`. -/
@[noinline] def callMany {n : Nat} (a : Float64) (x y : Float64^[n]) : Float64^[n] :=
  freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a (freshInline a x y) y) y) y) y) y) y) y) y) y) y) y) y) y) y) y

/-- `sixteen` at `Float64`. -/
@[noinline] def callSixteen {n : Nat} (a : Float64) (x y : Float64^[n]) : Float64^[n] := sixteen a x y

/-- The most IR of a launch in the code of its caller, in bytes. -/
meta def codePerLaunch : Nat := 700

/-- What only the code of a launch or of the interpreter mentions. -/
meta def stepsOfLaunch : List String :=
  ["dfltLaunch", "Outs.zeros", "Kernel.stores", "Prepared", "launchWithImpl", "launchNewWithImpl", "launchOuts", "whyRefused"]

/-- The IR of `d` and of what the compiler made for it, without the closed terms, which are evaluated once. -/
meta def codeOf (d : Lean.Name) : Lean.CoreM String := do
  let ds := (← irDeclsOfFamily d).filter fun d => !containsStr d.name.toString "_closed_"
  return ds.foldl (fun s d => s ++ toString d ++ "\n") ""

run_meta do
  for (d, call) in [(``callFresh, "launchNewImpl"), (``callFrom, "launchImpl"), (``callMany, "runNewCovered"),
      (``callSixteen, "LaunchCode.four")] do
    let ir ← codeOf d
    for s in stepsOfLaunch do
      if containsStr ir s then throwError "the code of {d} has a step of a launch, `{s}`:\n{ir}"
    unless containsStr ir call do throwError "the code of {d} does not call `{call}`:\n{ir}"
  let size := (← codeOf ``callMany).length
  unless size < 16 * codePerLaunch do throwError "sixteen launches: {size} bytes of IR"
  let size' := (← codeOf ``callSixteen).length
  unless size' < 8 * codePerLaunch do throwError "sixteen launches through generic code: {size'} bytes of IR"

end NumLean.Tests.KernelLang.Host.LaunchCode
