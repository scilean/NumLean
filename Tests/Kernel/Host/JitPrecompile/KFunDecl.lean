/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# A kernel function of a package, for `JitPrecompile/KFunCall.lean`

`jkSq` and `jkCube` (which calls `jkSq`) are declared here; `JitPrecompile/KFunCall.lean` imports this module
without `meta import`, so the interpreter there has no compiled code of them.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitPrecompile.KFunDecl

open NumLean NumLean.KernelLang

/-- `a * a + b`. -/
kernel_fn jkSq (a b : real) : real where
  spec := a * a + b
  impl := return a * a + b
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    rfl

/-- `(a * a + 0) * a`, by a call of `jkSq`. -/
kernel_fn jkCube (a : real) : real where
  spec := (a * a + 0) * a
  impl :=
    let z : real := 0
    let s := jkSq(a, z)
    return s * a
  correct := by
    intro R _ Rt _ S Γ c ρ xs d
    simp only [Stmt.eval, KFun.correct, Expr.eval, Env.set, Env.get, Vars.vals, RBin.eval]
    rfl

end NumLean.Tests.KernelLang.Host.JitPrecompile.KFunDecl
