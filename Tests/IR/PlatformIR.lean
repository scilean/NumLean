/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import NumLean.Meta.CodegenCheck
public meta import NumLean
public meta import NumLean.Meta.CodegenCheck

/-!
# IR of `Platform.select`

`Platform.select` is `@[macro_inline]`: where the scalar is known (`Float64`) the compiled code has no test
of the platform and no code of the `gpu` branch; in code generic in the model it is a read of the
dictionary and a branch to the code of both. Checked on the final IR (`NumLean.CodegenCheck`):

* `sumKnown` (at `Float64`) does not call `gpuOnlySum`, the `gpu` branch, and its family mentions no
  `HasPlatform` and no `Platform`;
* `sumGeneric` (generic in the model) calls both branches, `cpuOnlySum` and `gpuOnlySum`;
* `mapKnown` (a `Tensor.map` in each branch, at `Float64`) has the kernel of the `cpu` branch (`mapKnown.ofFnK_1`) and one launch; the
  kernel of the `gpu` branch (`mapKnown.ofFnK_2`) and its function (`Float.cos`, as `ElementaryCalls.cos64`) are not in the code;
* `ofSel64` (`ofSelG` at `Float64`: code generic in the model, `@[jit_precompile Float64]`, a `Tensor.ofFnK` in each
  branch) has one launch (`Host.Jit.launchNewImpl`), that of one branch, and no test of the platform (the kernels
  are closed terms of `ofSelG`, so their names are not in its code); which branch it is, `run` checks by the value;
* `mapSel64` (`mapSelG` at `Float64`: a `Tensor.map` in each branch, generic in the model) has one launch and no test of the platform.
-/

namespace NumLean.Tests.PlatformIR

open NumLean NumLean.CodegenCheck

/-- The `gpu` branch: a sum right to left. -/
@[noinline] def gpuOnlySum {R Rs : Type} [RealModelOps R Rs] {n : Nat} (x : R^[n]) : R :=
  (List.finRange n).foldr (fun i s => x[i] + s) 0

/-- The `cpu` branch: `Tensor.sum`. -/
@[noinline] def cpuOnlySum {R Rs : Type} [RealModelOps R Rs] {n : Nat} (x : R^[n]) : R :=
  x.sum

/-- The selection at a known scalar. -/
@[noinline] def sumKnown (x : Float64^[1024]) : Float64 :=
  Platform.select Float64 (cpu := cpuOnlySum x) (gpu := gpuOnlySum x)

/-- The selection generic in the model. -/
@[noinline] def sumGeneric {R Rs : Type} [RealModelOps R Rs] (x : R^[1024]) : R :=
  Platform.select R (cpu := cpuOnlySum x) (gpu := gpuOnlySum x)

/-- A map in each branch at a known scalar. -/
@[noinline] def mapKnown (x : Float64^[1024]) : Float64^[1024] :=
  Platform.select Float64
    (cpu := x.map fun v => ROps.sin v * 2 + ROps.exp v)
    (gpu := x.map fun v => ROps.cos v * 2 + ROps.exp v)

/-- A `Tensor.ofFnK` in each branch, generic in the model, precompiled at `Float64`. -/
@[jit_precompile Float64]
def ofSelG {R Rs : Type} [RealModelOps R Rs] {n : Nat} (x : R^[n]) : R^[n] :=
  Platform.select R
    (cpu := Tensor.ofFnK fun i => x[i] * x[i] + x[i])
    (gpu := Tensor.ofFnK fun i => x[i] + x[i])

/-- `ofSelG` at `Float64`. -/
@[noinline] def ofSel64 (x : Float64^[1024]) : Float64^[1024] := ofSelG x

/-- A `Tensor.map` in each branch, generic in the model. -/
def mapSelG {R Rs : Type} [RealModelOps R Rs] {n : Nat} (x : R^[n]) : R^[n] :=
  Platform.select R
    (cpu := x.map fun v => v * v + v)
    (gpu := x.map fun v => v + v)

/-- `mapSelG` at `Float64`. -/
@[noinline] def mapSel64 (x : Float64^[1024]) : Float64^[1024] := mapSelG x

run_meta do
  assertIRHas ``sumKnown ["cpuOnlySum"] (family := true)
  assertIRLacks ``sumKnown ["gpuOnlySum", "HasPlatform", "NumLean.Platform."] (family := true)
  assertIRHas ``sumGeneric ["cpuOnlySum", "gpuOnlySum", "NumLean.Platform.gpu"] (family := true)
  assertIRHas ``mapKnown ["mapKnown.ofFnK_1", "updateLoop.go", "ElementaryCalls.sin64", "ElementaryCalls.exp64"] (family := true)
  assertIRLacks ``mapKnown ["mapKnown.ofFnK_2", "Float.cos", "ElementaryCalls.cos64", "NumLean.Platform."] (family := true)
  let launches ← countIn ``ofSel64 "Host.Jit.launchNewImpl"
  unless launches == 1 do throwError "`ofSel64` has {launches} launches, expected that of one branch"
  assertIRLacks ``ofSel64 ["NumLean.Platform."] (family := true)
  for decl in [``mapKnown, ``mapSel64] do
    -- in the function and its specializations, without those of the launch itself
    let ds := (← irDeclsOfFamily decl (boxed := false) (closed := false)).filter fun d =>
      !containsStr d.name.toString "Kernel.runInPlace"
    let launches := ds.foldl (init := 0) fun n d =>
      n + ((toString d).splitOn ":= NumLean.KernelLang.Kernel.runInPlace").length - 1
    unless launches == 1 do throwError "`{decl}` has {launches} maps, expected that of one branch"
  assertIRLacks ``mapSel64 ["NumLean.Platform."] (family := true)

/-- **The group**: `ofSel64` and `mapSel64` run the `cpu` branch, `2 * 2 + 2` at `2` (the `gpu` branch gives `2 + 2`). -/
public def run : IO Unit := do
  let x : Float64^[1024] := Tensor.ofFn fun _ => 2
  for (what, y) in [("ofSel64", ofSel64 x), ("mapSel64", mapSel64 x)] do
    for i in List.finRange 1024 do
      unless y[i] == 6 do throw <| IO.userError s!"platform: {what} at {i}: {y[i]}, expected 6, the `cpu` branch"
  IO.println "platform: a selection at Float64 runs its cpu branch"

end NumLean.Tests.PlatformIR
