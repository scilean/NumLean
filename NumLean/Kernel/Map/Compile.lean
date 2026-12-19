/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Map
public import NumLean.Kernel.OfFn.Compile
public meta import NumLean.Kernel.OfFn.Compile
public meta import NumLean.Kernel.Map

/-!
# The `compile_map` tactic

`compile_map` proves the kernels of `Kernel/Map.lean`, with the translator of `compile_ofFn` (what a function may use is listed
there, `Kernel/OfFn/Compile.lean`):

The goal is a kernel for every tensor, `∀ x, MapKernel R f x` (`Tensor.map`): the tactic translates for a variable `x`. So the translation
does not depend on the tensor that is mapped, and the input buffer of that tensor is the one that mentions the variable.

* `MapKernel R f x`: the per-element kernel of `f`, and its input buffer that is the storage of `x`, when the kernel loads it
  at its own element only (`Body.ownLoads`, computed on the kernel) and it has the size of the result; none otherwise;
* `ReduceKernel R v`: the kernel of the one work item that computes the fold `v`.

As for `compile_ofFn`, the kernel of a declaration `d` is a constant `d.ofFnK_<i>`.
-/

public section

namespace NumLean.KernelLang

open Lean Meta Elab Lean.Elab.Tactic

/-- The term of `OfFnKernel R f` of a translation, its kernel a constant. -/
meta def Compile.Result.toTerm (r : Compile.Result) : TermElabM (Lean.Expr × Lean.Expr) := do
  let kernel ← Compile.kernelConst r.kernel
  return (kernel, mkAppN (mkConst ``OfFnKernel.mk) (r.goal.toArray ++ #[kernel, r.params, r.ins, r.evalAtEq]))

/-- **The buffer that the launch of `c : OfFnKernel R f` stores into**, a term of `OfFnKernel.OwnBuf c`: the first input buffer
of reals that is the storage of `x`, if the kernel loads it at its own element only. -/
meta def Compile.ownBuf? (r : Compile.Result) (kernel c x : Lean.Expr) : MetaM (Option Lean.Expr) := do
  let args := r.goal.toArray
  let g := r.goal
  let keArgs := #[g.X, g.R, g.Rs, g.Rt, g.instROps, g.instST, g.instFlat, g.instArr, g.Ks, g.K, g.nX, g.instFlatX,
    g.instArrX, g.instReprX, g.ke]
  let outWidth := mkApp (mkConst ``Ty.outWidth) (mkAppN (mkConst ``KernelElem.out) keArgs)
  let tys := r.bufs.map (·.2)
  for ((any, τ), i) in r.bufs.zipIdx do
    unless contains any x && τ.isConstOf ``Ty.real do continue
    let v ← Compile.mkVar tys i
    let own := mkAppN (mkConst ``Body.ownLoads) #[← mkAppM ``ElemKernel.sig #[kernel], ← mkAppM ``Var.idx #[v], outWidth,
      mkConst ``Bool.false, mkApp (mkConst ``List.nil [0]) (mkConst ``Ty), mkAppN (mkConst ``KernelElem.out) keArgs, ← mkAppM ``ElemKernel.body #[kernel]]
    unless (← ofExceptKernelException (Kernel.whnf (← getEnv) (← getLCtx) (← instantiateMVars own))).isConstOf ``Bool.true do continue
    let hown := Compile.hint (← mkEqRefl (mkConst ``Bool.true)) (← mkEq own (mkConst ``Bool.true))
    let size ← mkAppM ``AnyBuf.size #[← mkAppM ``Ins.get #[v, r.ins]]
    let size' := mkApp (mkAppN (mkConst ``KernelElem.bufSize) keArgs) r.goal.nJ
    unless ← withDefault (isDefEq size size') do continue
    let hsize := Compile.hint (← mkEqRefl size') (← mkEq size size')
    return some (mkAppN (mkConst ``OfFnKernel.OwnBuf.mk) (args ++ #[c, v, hown, hsize]))
  return none
where
  /-- `x` is a subterm of `e`. -/
  contains (e x : Lean.Expr) : Bool := (e.find? (· == x)).isSome

/-- **`compile_map`** on the main goal `MapKernel R f x` or `ReduceKernel R v`, or one of them for every tensor. -/
@[tactic compileMap] meta def evalCompileMap : Tactic := fun _ => do
  let (_, goal) ← (← getMainGoal).intros
  goal.withContext do
    let ty ← whnfR (← instantiateMVars (← goal.getType))
    let args := ty.getAppArgs
    if ty.isAppOfArity ``MapKernel 23 then
      let x := args[22]!
      let args := args.pop
      let r ← Compile.compileOfFn (mkAppN (mkConst ``OfFnKernel) args)
      let (kernel, c) ← r.toTerm
      let bufTy := mkAppN (mkConst ``OfFnKernel.OwnBuf) (args ++ #[c])
      let buf := match ← Compile.ownBuf? r kernel c x with
        | some b => mkApp2 (mkConst ``Option.some [2]) bufTy b
        | none => mkApp (mkConst ``Option.none [2]) bufTy
      goal.assign (mkAppN (mkConst ``MapKernel.mk) (args ++ #[x, c, buf]))
    else if ty.isAppOf ``ReduceKernel then
      -- the type of the field
      let ofnTy ← inferType (mkApp (mkAppN (mkConst ``ReduceKernel.toOfFn) args) (mkMVar goal))
      let r ← Compile.compileOfFn ofnTy (reduce := true)
      let (_, c) ← r.toTerm
      goal.assign (mkAppN (mkConst ``ReduceKernel.mk) (args.push c))
    else throwError "compile_map: the goal is neither `MapKernel R f x` nor `ReduceKernel R v`:{indentExpr ty}"
  replaceMainGoal []

end NumLean.KernelLang
