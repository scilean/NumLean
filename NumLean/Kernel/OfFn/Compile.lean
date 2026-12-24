/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.KernelOps
public import NumLean.Kernel.OfFn.Internal.Meta
public meta import NumLean.Kernel.OfFn.Internal.Meta

/-!
# The `compile_ofFn` tactic

`compile_ofFn` proves `OfFnKernel R f` (`Kernel/OfFn.lean`): it translates the body of `f : J → R` to the IR of a
per-element kernel, collects what the body captures as the parameters and the input buffers of the kernel, and
proves that the work item `j` of a launch over the axes of `J` computes `f j`. It is the default argument of
`Tensor.ofFnK`. The import of the host (`Kernel/Host/Jit/KernelOps.lean`) is for its instance of `KernelOps`: without it a module that
imports only this file would launch on the interpreter, without an error.

**What the body may use** (anything else is an error that names the term):

* `let x := v; b` with `v` a scalar: a local of the kernel. A `let` of another type is substituted;
* on scalars: `+ - * /`, unary `-`, `ROps.exp`, `log`, `sqrt`, `sin`, `cos`, `abs`, `min`, `max`, numeric
  literals, `if c then a else b` and `if h : c then a else b` (both branches are computed);
* reads `x[t]` of a captured tensor of scalars `x : Tensor R I` over any index type: a load at the flat position of
  `t`;
* on indices: the index of the work item, pairs `(a, b)` and their projections `.1`, `.2` (the components of the
  work item are its indices along the axes of the launch: no division), `Fin.val`, `Fin.succ`, `Fin.castSucc`,
  `⟨n, h⟩`, `if`;
* on natural numbers: `+ - * / %` (truncated subtraction), literals, `if`; a closed number that reduces to a literal
  (`4 * 3`, a constant, the index of a component) is that literal, any other closed number a launch parameter;
* conditions: `< ≤ =` on natural numbers and on `Fin n`, `< ≤` on scalars, `¬ ∧ ∨`, and `b = true` for a boolean `b`
  built from `decide p`, `!`, `&&`, `||`, `ROps.isNaN`, `ROps.isInf`, `==` on scalars, or computed by the caller (a launch
  parameter); a closed condition that reduces to `true` or `false` (`4 * 3 < 13`, a test on the literal index of a
  component) is decided when translating, and only its branch is translated;
* folds `Fin.foldl n (fun acc i => …) init` of scalars (loops, nested, with `let`s in their bodies), also behind
  definitions (`sum n f`), and the equations tagged `@[kernel_rewrite]`;
* small tensors of literal shapes (`SmallTensor R s`, `R^⟦3⟧`, `R^⟦2, 2⟧`), kept as their components: `⊞`,
  `const`, `+ - •`, unary `-`, `dot` (up to 16 components), `if`, components `x[k]` at literal indices, `let`s
  (one local `real[s]` of the kernel); `cross₃` and other definitions are unfolded;
* a subterm that does not mention the index of the work item, nor a `let` of the body, is **closed**: it is
  computed by the caller, once, and is a parameter of the kernel (a scalar or an integer);
* any other definition is unfolded.

**A kernel over a function argument.** A body that applies a function given as an argument (`law.flux`, of
`law : ConservationLaw R`) cannot be translated where that argument is a variable. A definition that is generic in it takes its kernel
as an argument with this tactic as its default, for every value of what the body reads, so that the kernel is translated at each
call, where the function is known:

```lean
def rhs (law : Law R) (u : R^[n]) (c : ∀ u : R^[n], OfFnKernel R (rhsBody law u) := by compile_ofFn) : R^[n] :=
  Tensor.ofFnK _ (c u)
def rhsBurgers (u : R^[n]) : R^[n] := rhs burgers u   -- `burgers.flux` is unfolded here
```

The goal is then `∀ u, OfFnKernel R (rhsBody burgers u)`: the tactic translates for a variable `u`, whose tensor is an input buffer
(as `compile_map`). `rhsBody` names the body once (`Tests/Kernel/OfFn/FrontEnd.lean`).

The index type `J` of the launch is `Fin n` or a product of them (its axes are the axes of the launch). The
elements are scalars, or small tensors of a literal shape (`KernelElem`, a kernel of `real[s]`).

The user's definitions in the body are inlined first (`prepare`), so that their `let`s are shared by the kernel.

**The kernel of a site.** In a declaration `d` the kernel is declared as the constant `d.ofFnK_<i>`: one object for every launch,
and a name for `kernel_precompile` and for tests. It does not depend on the values that the body captures, which are its
parameters and buffers, so one kernel serves every call. No code is made for it here: it is launched as every kernel
(`Tensor.ofFnK`), and compiled with the module by `@[jit_precompile …]` on `d` (`Kernel/Host/Jit/Precompile.lean`), or at its
first launch.

The translator is in `Kernel/OfFn/Internal/Meta.lean`, its step lemmas in `Kernel/OfFn/Internal/Rules.lean`.
-/

public section

namespace NumLean.KernelLang

open Lean Meta Elab Lean.Elab.Tactic

/-- The closed kernel `k` as the constant `d.ofFnK_<i>` of the declaration `d` that is elaborated; `k` itself outside a
declaration. -/
meta def Compile.kernelConst (k : Lean.Expr) : TermElabM Lean.Expr := do
  let some decl ← Term.getDeclName? | return k
  -- a name that a module may use, also of a private declaration
  let decl := privateToUserName decl
  let env ← getEnv
  let mut i := 1
  while env.contains (decl ++ Name.mkSimple s!"ofFnK_{i}") do i := i + 1
  let name := decl ++ Name.mkSimple s!"ofFnK_{i}"
  let type ← inferType k
  -- exported with its body, whatever the visibility of the declaration: `@[jit_precompile]` reads it, and a caller in another
  -- module that inlines the declaration launches it
  withExporting <| addAndCompile <|
    .defnDecl (mkDefinitionValEx name [] type k (.regular 0) .safe [name])
  enableRealizationsForConst name
  return mkConst name

/-- **`compile_ofFn`** on the main goal `OfFnKernel R f`, or one for every value of some variables
(`∀ u, OfFnKernel R (g u)`): the translation (`Compile.compileOfFn`) for those variables, its kernel a constant. -/
@[tactic compileOfFn] meta def evalCompileOfFn : Tactic := fun _ => do
  let (_, goal) ← (← getMainGoal).intros
  goal.withContext do
  let r ← Compile.compileOfFn (← goal.getType)
  let kernel ← Compile.kernelConst r.kernel
  goal.assign (mkAppN (mkConst ``OfFnKernel.mk) (r.goal.toArray ++ #[kernel, r.params, r.ins, r.evalAtEq]))
  replaceMainGoal []

end NumLean.KernelLang
