/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
-- no `meta import`: the interpreter of this module has no compiled code of the kernel functions
public import Tests.Kernel.Host.JitPrecompile.KFunDecl
public import Tests.Kernel.Host.JitCore

/-!
# `@[jit_precompile]` of a kernel that calls kernel functions of another module

The attribute evaluates the kernel by the interpreter. `jkSq` and `jkCube` are declared in a module imported without
`meta import`, so their compiled code is not there (`Could not find native implementation of external declaration`);
the attribute writes out the definitions that the interpreter may not run (`Host.Jit.inlineUncompiled`) and
needs none. `jkRun` launches a kernel with a call of each (one nested in the other); the attribute registers its
entry (checked below). `run` (the group `KernelLang.Host.JitPrecompile.KFunCall.run`) checks that the launch runs that
entry (nothing compiled or loaded by the JIT) and has the bits of plain Lean.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitPrecompile.KFunCall

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang.Host.JitPrecompile.KFunDecl

/-- `jkSq(x, 1) + jkCube(x)` per element. -/
def jkKernel : ElemKernel .real := kernel% [x] => return jkSq(x[gid], 1.0) + jkCube(x[gid])

/-- The launch, compiled with the module at `Float64`. -/
@[jit_precompile Float64]
def jkRun {n : Nat} (x : Float64^[n]) : Float64^[n] := jkKernel.run () (AnyBuf.ofTensor x, ()) (Fin n)

-- the entry of the default build is registered
#guard_msgs in
run_meta do
  let n := `Tests.Kernel.Host.JitPrecompile.KFunCall ++ ``jkRun ++ `jitEntry_1 ++ `registered
  unless (← Lean.getEnv).contains n do throwError "no entry {n}"

/-- **The launch is the precompiled entry, with the bits of plain Lean**: above the size up to which the semantics run
(`semanticsSmall`), so the launch runs C; nothing is compiled or loaded from the disk cache in the meantime
(`JitCore.counts`), which a JIT compile or a cache hit would count: the entry of the attribute is the code that runs. -/
def run : IO Unit := do
  let n := semanticsSmall + 1000
  let x : Float64^[n] := Tensor.ofFn fun i => 0.25 * Float.ofNat (i.val % 97) - 3.0
  let base ← NumLean.Tests.KernelLang.Host.JitCore.counts
  let y := jkRun x
  -- the entries are read before the counters, so the launch has run
  for i in List.finRange n do
    let a := x[i]
    let want := (a * a + 1.0) + (a * a + 0) * a
    unless y[i].toBits == want.toBits do
      throw <| IO.userError s!"KFunCall: entry {i}: {y[i]} ≠ {want}"
  let (c, l) ← NumLean.Tests.KernelLang.Host.JitCore.since base
  unless c + l == 0 do
    throw <| IO.userError s!"KFunCall: compiled {c}, loaded {l}: the precompiled entry was not used"
  IO.println "jit precompile: a kernel calling kernel functions of another module runs its precompiled entry"

end NumLean.Tests.KernelLang.Host.JitPrecompile.KFunCall
