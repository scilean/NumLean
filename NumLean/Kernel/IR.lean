/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Axes
public import NumLean.Kernel.IR.AxesLemmas
public import NumLean.Kernel.IR.Basic
public import NumLean.Kernel.IR.Builtin
public import NumLean.Kernel.IR.BuiltinLemmas
public import NumLean.Kernel.IR.ElemKernel
public import NumLean.Kernel.IR.ElemKernelLemmas
public import NumLean.Kernel.IR.ElemSplit
public import NumLean.Kernel.IR.ElemSplitLemmas
public import NumLean.Kernel.IR.Eval
public import NumLean.Kernel.IR.EvalLemmas
public import NumLean.Kernel.IR.Index
public import NumLean.Kernel.IR.IndexLemmas
public import NumLean.Kernel.IR.Internal.Axes
public import NumLean.Kernel.IR.Internal.ElemKernel
public import NumLean.Kernel.IR.Internal.ElemSplit
public import NumLean.Kernel.IR.Internal.Eval
public import NumLean.Kernel.IR.Internal.Interval
public import NumLean.Kernel.IR.Internal.KernelBodyAttr
public import NumLean.Kernel.IR.Internal.KernelEvalAttr
public import NumLean.Kernel.IR.Internal.Loads
public import NumLean.Kernel.IR.Internal.Subst
public import NumLean.Kernel.IR.Internal.WP
public import NumLean.Kernel.IR.Interval
public import NumLean.Kernel.IR.IntervalLemmas
public import NumLean.Kernel.IR.KFun
public import NumLean.Kernel.IR.KFunLemmas
public import NumLean.Kernel.IR.KProc
public import NumLean.Kernel.IR.KProcLemmas
public import NumLean.Kernel.IR.KernelEvalLemmas
public import NumLean.Kernel.IR.Loads
public import NumLean.Kernel.IR.LoadsLemmas
public import NumLean.Kernel.IR.Matrix
public import NumLean.Kernel.IR.MatrixLemmas
public import NumLean.Kernel.IR.Prim
public import NumLean.Kernel.IR.Prog
public import NumLean.Kernel.IR.Steps
public import NumLean.Kernel.IR.Subst
public import NumLean.Kernel.IR.SubstLemmas
public import NumLean.Kernel.IR.Ty
public import NumLean.Kernel.IR.Uses
public import NumLean.Kernel.IR.WP
public import NumLean.Kernel.IR.WPLemmas

/-!
# IR: the kernel language and its semantics

A kernel is a typed tree (intrinsically typed, de Bruijn variables) with a meaning in every model. This folder
has the trees, their semantics and the tools that work on them. Namespace `NumLean.KernelLang`. A file `X.lean`
has definitions, `XLemmas.lean` the theorems about them, `Internal/` the long proofs.

## Words

* **Model**: a scalar type `R` with `[ROps R]` and its small tensors (`SmallTensorOps`). The language names no
  scalar type: `Ty.real` is a symbol and `Ty.denote R` its values, so one tree has a meaning at `ℝ`, `Float32`
  and `Float64`.
* **Launch**, **grid**: a launch runs a kernel once per position of a grid. The grid has any number of axes,
  with the extents `Ctx.odims` (`Expr.odim k`); positions are numbered in row-major order (`Expr.gid`), and
  `Expr.gaxis r k` is the index along the axis `k` of `r`.
* **Work-group**: what runs at one position of the grid: a line, a rectangle or a box of work items
  (`Kernel.groupAxes`) with arrays they share (`Kernel.shared`).
* **Work item**: one run of the program of a kernel, with its private variables. In a per-element kernel and in
  a store kernel every work-group is one work item, so the positions of the grid are the work items.
* **Step**: a statement that every work item of a group runs (`Prog.step`). It reads the shared arrays as they
  were when the step began; its stores to them take effect together when the step ends.
* **Store**: `b[i] := e` to a buffer the kernel may store to (`Stmt.store`). A statement only issues its stores:
  `Stmt.eval` is the locals after the statement, and `Stmt.writes` is the list of the stores it issued. A store
  is recorded as a `Write` (buffer, index, value). "Store" and "write" name the same thing.

## The forms of a kernel

A kernel is written in one of two forms of this folder, and a third one of `Run/`:

| form | who stores where | what the caller of a launch proves | how it becomes a `Kernel` |
|---|---|---|---|
| `ElemKernel out` (`IR/Basic.lean`) | the work item `gid` returns one element, stored at the position `gid` of the output | nothing | `ElemKernel.toKernel` (`IR/ElemKernel.lean`) |
| `StoreKernel out P` (`Run/StoreKernel.lean`) | a work item stores a computed number of values at computed positions of the output | `StoreKernel.Independent`: no two stores go to one position | `StoreKernel.toKernel` |
| `Kernel` (`IR/Prog.lean`) | every work item of a work-group, in every step, to shared arrays and to any output | `Kernel.IndependentAll` (`Run/Independent.lean`) | it is one |

`Kernel` is the form that analyses, the code generator and a backend know. `ElemKernel` and `StoreKernel` are
ways to write and to specify a kernel; elsewhere in the library they are called the front types.

## Reading order

1. `Ty`: the types, `Ty.denote`, environments (`Env`), variables (`Var`), signatures (`Sig`).
2. `Prim`: primitives, the functions a kernel calls that the language does not define (`Prim`, `LibOp`).
3. `Basic`: the trees `Expr`, `Stmt`, `Body`, and `ElemKernel`.
4. `Eval`: the semantics `Expr.eval`, `Stmt.eval`, `Stmt.writes`, `Body.eval`, `ElemKernel.evalAt`, and the
   conventions a backend must follow (integers, loads out of bounds, the order of sums).
5. `Prog`: `Kernel`, its program `Prog`, and the semantics of a work-group (`Kernel.evalGroup`).
6. `ElemKernel`: `ElemKernel.toKernel`; `ElemSplit`: `ElemKernel.toKernelSplit`, an element of `m` reals into `m`
   outputs.

Tools on the trees:

* `Subst`: substitution, how a tree is placed in another signature (`Expr.subst`, `Body.toStore`);
* `Loads`: propositions about every load a tree performs (`Expr.Loads`, `Stmt.Loads`);
* `KFun`: kernel functions, a specification with an implementation in the language and a proof (`KFun`);
* `KProc`: kernel procedures, kernel functions with buffer arguments and several results (`KProc`, `VarList`);
* `WP`: Hoare triples about statements for the tactic `vcgen`;
* `Uses`: lists read off a tree (`Expr.dimUses`, `Expr.userPrims`, `Stmt.storesTo`).

Derived forms, the terms the notation `kernel%` expands to:

* `Matrix`: sums, vectors and matrices (`Expr.sumFin`, `Expr.ofFn2`, `Expr.det`);
* `Index`: loads at a multi-index (`Expr.loadN`);
* `Axes`: positions on the axes of a launch (`Expr.layoutPos`, `Expr.posAt`, `Axes.norm`); its module docstring
  has the table of the definitions of "the index along an axis".

The rest:

* `Interval`: the arithmetic of intervals of integers (`Range.Itv`), for the range rule of a primitive;
* `Builtin`: definitions that the editor shows for core names of the notation;
* `Steps`: `derive_steps`, which gives the steps of a `Kernel` names.

## An example

The kernel `axpy` of `Tests/Kernel/IR/Examples.lean`, with a parameter `a` and the input buffers `x` and `y`:

```lean
def axpy : ElemKernel .real := kernel% (a : real) [x, y] =>
  return a * x[gid] + y[gid]
```

The theorem `axpy_evalAt` of that file says what the work item `i` computes, in every model `R`, by `rfl`:

```lean
axpy.evalAt (a, ()) (x, y, ()) i = a * x.read (i : Int) + y.read (i : Int)
```

`BufView.read` is zero outside the buffer. The same file has kernels with loops, branches and staging constants,
and a theorem that holds over `ℝ` and not over the floats (`sumLoop_real`).
-/
