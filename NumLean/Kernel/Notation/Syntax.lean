/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Lean
public import NumLean.Kernel.IR.Uses
public import NumLean.Kernel.IR.Matrix
public import NumLean.Kernel.IR.Index
public import NumLean.Kernel.IR.Builtin
public import NumLean.Kernel.IR.KFun
public import NumLean.Kernel.IR.KernelEvalLemmas
public import NumLean.Kernel.IR.KProcLemmas
public import NumLean.Kernel.Lib.UInt
public import NumLean.Kernel.Lib.IVec

/-!
# The `kernel%` syntax

The grammar of `kernel%` and `kernel_fn`, and what each form means. The syntax declarations are here; the front
end that produces the IR is in `Notation/Internal/`. The sections below cover the per-element form, kernel
functions, relations as inputs, and work-group programs.

```lean
def horner : ElemKernel .real := kernel% (a : real) (m : int) [x, y] =>
  let mut acc := 0.0
  for k in [0:m] do
    acc := acc * a + x[gid + k]
  if acc < 0.0 then
    acc := -acc
  return acc + y[gid]
```

* **The head.** `(a : real) (m : int)` are the parameters and `[x, y]` the input buffers. A buffer has elements
  `real` unless a type is given (`[p : real[3], q]`), and may name its axes (`u[my, mx]`: then `u[i, j]` is a load
  at two indices, zero outside an axis, and `my`, `mx` are the extents). `: real[n]` before `=>` is the element
  type of the output (`real` when omitted; `real[n]` and `real[m, n]` are the others). `@[iy < ny, ix < nx]`
  after it names the indices of the work item along the axes of the launch and the extents of these axes
  (`Expr.gaxis`, `Expr.odim`; a name of an extent that starts with `_` is not bound).
* **A group of axes.** `@[ib < nb, i[d] < e]` is a launch over `1 + d` axes, `d` any Lean term of type `Nat` (a variable of the
  definition around the kernel): `i : int[d]` has the indices of the work item along the `d` axes, `e : int[d]` their extents.
  A component at an index known when the kernel is built (`i[a]` in `for% a in [0:d] do`) is the index of the launch itself
  (`Expr.axisIn`), with its bound `i[a] < e[a]` for the analysis. One kernel serves every dimension, launched over
  `nb :: [e₀, …]`.
* **Types**: `real`, `int`, `bool`, `u32` and `u64` (unsigned integers with arithmetic modulo `2^32` and
  `2^64`), `real[n]` (a vector), `int[n]` (a vector of integers), `real[m, n]` (a matrix, stored row-major). A
  size is any Lean term of type `Nat`, also a variable of the definition around the kernel:
  `def k (d : Nat) := kernel% …`.
* **Statements**: `let x := e`, `let mut x := e` (optionally with a type, `let mut x : ty := e`), `x := e`,
  `v[k] := e` for a component of a vector, `A[i, j] := e` for an entry of a matrix, `for i in [lo:hi] do …`,
  `if c then … else …`, and a final `return e`: the output element of the work item.
* **Expressions**: variables, literals, `x[i]` (a load, zero out of bounds), the operators and the functions of
  the tables below, and `↑(t)` for a Lean term `t : Int` computed when the kernel is built (a staging constant).
* **Numerals**: a numeral is an `int`, or a `real` where a real is expected (`acc + 1`,
  `let mut s : real := 0`), an unsigned integer where one is expected, and `0` is the zero vector where a vector
  of integers is expected.
* **Vectors**: `vec(a, b, c)`, `v[k]`, `dot(u, v)`; arithmetic and the real functions act on every component, and
  a real next to a vector is broadcast (`2.0 * v`, `let mut s : real[d] := 0`). Vectors of integers:
  `ivec(a, b, c)`, `v[k]`, `v[k] := e`, and `+ - *` by component.
* **Matrices**: `[[a, b], [c, d]]`, `A[i, j]`, a row `A[i]`, and the functions of the library `matmul(A, B)`,
  `matvec(A, v)`, `transpose(A)`, `outer(u, v)`, `eye()`, and `det(A)`, `inv(A)` for a square matrix
  `real[n, n]` of any size `n` (`Lib/LinAlg.lean`; the expansion is written out for the size). Arithmetic on
  matrices is componentwise. Pass variables to the matrix functions: an operand is repeated once per use of an
  entry.
* **Staged loops**: `for% a in [0:d] do …` is unrolled when the kernel is built: `d` is any Lean term of type
  `Nat`, and `a` is an integer known at build time in the body. The body is repeated `d` times, so a variable
  updated in it (`stride := stride * w`) is a sequence of assignments, not a loop, for the range analysis.
* **Staged conditionals**: `if% c then … else …` keeps one of its branches, chosen when the kernel is built: `c` is a
  Lean term of type `Bool` or a decidable `Prop` (a variable of the definition around the kernel, or of a staged
  loop, which is a `Fin d` there: `if% a.val ≠ 0 then …`). It is a statement (its declarations are local to the
  branch), the last statement of a kernel or of a kernel function (both branches end in `return`), an expression
  `if% c then a else b`, and in a work-group program it may contain `syncgroup`s. The IR is a Lean `if`, which
  reduces to the branch. In a work-group program an `if%` that holds a `syncgroup` is steps of its own, as a loop of
  the group is: it ends the step before it and the step after it, whichever branch is taken. So it is not the same
  program as its branch written in its place when the statements around it would share a step (an `else` without a
  `syncgroup` still puts a step boundary there).
* **Staged expressions**: `sum% i in [0:d], e` is the sum of `e` over `i < d`, `vec% i in [0:n] => e` the vector
  with the components `e`, and `mat% i in [0:m], j in [0:n] => e` the matrix with the entries `e`. They are
  written out for the sizes (`Expr.sumFin`, `Expr.ofFn1`, `Expr.ofFn2`, `IR/Matrix.lean`), and a component at
  such an index (`A[i, l]`) has no bounds test. A body that calls a kernel function is computed by statements
  before the expression: `vec% a in [0:d] => e` is a local `v : real[d]` filled by `for% a in [0:d] do v[a] := e`
  (`mat%` by two staged loops), and `sum% a in [0:d], e` is `sum% a in [0:d], v[a]` of that local.

**Operators.**

| operators | on |
|---|---|
| `+ - * /` | reals, ints, unsigned integers; vectors and matrices by component |
| `%` | ints, unsigned integers |
| unary `-` | reals, ints, vectors, matrices |
| `< <= > >= == !=` (also `≤ ≥ ≠`) | reals, ints, unsigned integers |
| `&& \|\| !` | bools |
| `<<< >>> &&& \|\|\| ^^^` | unsigned integers of one width (shifts and bitwise and, or, xor) |

Integer `/` and `%` round toward zero, with `a / 0 = 0` and `a % 0 = a` (`IBin`).

**Built-in functions.**

| form | value |
|---|---|
| `gid` | the row-major position of the work item in the launch |
| `len(x)` | the number of elements of the buffer `x` |
| `extent(x, a)` | the extent of the axis `a` of the buffer `x` (`Expr.dim`); `a` is a numeral or the variable of a staged loop |
| `oextent(a)` | the extent of the axis `a` of the launch (`Expr.odim`) |
| `sqrt exp log sin cos abs` | the real function; by component on a vector or a matrix |
| `min(a, b)`, `max(a, b)` | on reals (`ROps.min`, `ROps.max`), on ints, or by component |
| `real(i)` | the integer `i` as a real |
| `select(c, a, b)` | `a` if `c`, else `b`; both are evaluated |
| `dot(u, v)` | the dot product of two vectors |
| `vec(a, b, …)`, `ivec(a, b, …)` | the vector of reals, of integers, with these components |
| `vload(x, n, i)` | the vector of the `n` elements `x[n i], …, x[n i + n - 1]` of a buffer of reals |
| `floorIn[lo, hi](x)` | the floor `⌊x⌋` of a real whose floor is in `[lo, hi)` |
| `x ^ k` | the power of the model, `k` a natural known when the kernel is built (a numeral, a staged index, `↑(n)`) |
| `prodPow(x, k)` | `k` products from `1`, `((1 * x) * x) ⋯ * x` (`KernelLang.prodPow`, `x ^ k` at `ℝ`); `k` as for `^` |

`floorIn[lo, hi](x)` takes Lean terms `lo hi : Int`. It is the primitive `Lib.floorIn lo hi`: one conversion in
the compiled code, with the range `[lo, hi - 1]` for the bound analyses, and a launch needs a proof that every
call satisfies the precondition (`Kernel.CallsPre`).

Every other function name is a primitive (`Prim`) or a kernel function (`KFun`): the name as written, if it is
one in scope, else the name in the namespace `KernelLang.KFun` (the functions of `Lib/LinAlg.lean`), else in
`KernelLang.Lib` (`fma`, `tanh`; for unsigned integers `u32(i)`, `u64(i)`, `int(u)`, `ureal(u)`, `widen(u)`,
`narrow(u)`).

The front end resolves names and checks types itself, and produces a term of the typed IR (`ElemKernel out`); a type
error is reported at the offending subterm. The dimensions of vectors are checked by Lean (they are Lean terms).

**In the editor** (the Lean language server): a kernel variable shows its kernel type on hover (`a : real`,
`v : vec 3`, `x : buffer real`), go-to-definition jumps to its `let`, loop or parameter, find references and
rename work, and a built-in name (`sqrt`, `dot`, `gid`, …) shows its documentation.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

open Lean

declare_syntax_cat kexpr
declare_syntax_cat kstmt
declare_syntax_cat kty

syntax ident : kty
syntax ident noWs "[" term "]" : kty
syntax ident noWs "[" term ", " term "]" : kty

syntax:max ident : kexpr
syntax:max num : kexpr
syntax:max scientific : kexpr
syntax:max "(" kexpr ")" : kexpr
syntax:max ident noWs "(" kexpr,* ")" : kexpr
syntax:max kexpr:max noWs "[" kexpr,+ "]" : kexpr
syntax krow := "[" kexpr,* "]"
syntax:max "[" krow,* "]" : kexpr
syntax:max "↑" "(" term ")" : kexpr
/-- A call of a primitive with two Lean arguments known when the kernel is built: `floorIn[lo, hi](x)`, the floor
of the real `x`, whose floor the caller proves to be in `[lo, hi)` (`Lib.floorIn lo hi`; `lo`, `hi` Lean terms of
type `Int`). `floorIn` is the only such name. -/
syntax:max (name := kexprFloorIn) atomic(ident noWs "[" term ", " term "]" noWs "(") kexpr ")" : kexpr
syntax:max "sum% " ident " in " "[" num ":" term "]" ", " kexpr:66 : kexpr
syntax:max "vec% " ident " in " "[" num ":" term "]" " => " kexpr : kexpr
syntax:max "mat% " ident " in " "[" num ":" term "]" ", " ident " in " "[" num ":" term "]" " => " kexpr : kexpr
/-- A staged conditional expression: `if% c then a else b` is `a` or `b`, chosen when the kernel is built; `c` is a Lean
term of type `Bool` or a decidable `Prop` (the variable of a staged loop is a `Fin d` there). The calls of kernel
functions in both branches, with the loads in their arguments, are computed before the choice and stay in the kernel;
the statement `if%` keeps those of the chosen branch only. -/
syntax:max (name := kexprIfStaged) "if% " term " then " kexpr " else " kexpr : kexpr
syntax:max "!" kexpr:max : kexpr
syntax:75 "-" kexpr:75 : kexpr
/-- A power by a natural known when the kernel is built: `x ^ k`, `k` a numeral, the variable of a staged loop or
`↑(n)` (a Lean term of type `Nat`). It is the power of the model (`RUn.npow k`, as `Tensor.ofFnK` translates `x ^ k`):
products for `k ≤ 3` and C's `pow` above at the floats; `prodPow(x, k)` is `k` products at every `k`. -/
syntax:75 kexpr:76 " ^ " kexpr:75 : kexpr
syntax:70 kexpr:70 " * " kexpr:71 : kexpr
syntax:70 kexpr:70 " / " kexpr:71 : kexpr
syntax:70 kexpr:70 " % " kexpr:71 : kexpr
syntax:65 kexpr:65 " + " kexpr:66 : kexpr
syntax:65 kexpr:65 " - " kexpr:66 : kexpr
syntax:50 kexpr:51 " < " kexpr:51 : kexpr
syntax:50 kexpr:51 " <= " kexpr:51 : kexpr
syntax:50 kexpr:51 " ≤ " kexpr:51 : kexpr
syntax:50 kexpr:51 " > " kexpr:51 : kexpr
syntax:50 kexpr:51 " >= " kexpr:51 : kexpr
syntax:50 kexpr:51 " ≥ " kexpr:51 : kexpr
syntax:50 kexpr:51 " == " kexpr:51 : kexpr
syntax:50 kexpr:51 " != " kexpr:51 : kexpr
syntax:50 kexpr:51 " ≠ " kexpr:51 : kexpr
syntax:75 kexpr:75 " <<< " kexpr:76 : kexpr
syntax:75 kexpr:75 " >>> " kexpr:76 : kexpr
syntax:60 kexpr:60 " &&& " kexpr:61 : kexpr
syntax:58 kexpr:58 " ^^^ " kexpr:59 : kexpr
syntax:56 kexpr:56 " ||| " kexpr:57 : kexpr
syntax:35 kexpr:36 " && " kexpr:35 : kexpr
syntax:30 kexpr:31 " || " kexpr:30 : kexpr

syntax kseq := sepByIndentSemicolon(kstmt)

syntax "let " "mut " ident (" : " kty)? " := " kexpr : kstmt
syntax "let " ident (" : " kty)? " := " kexpr : kstmt
syntax ident " := " kexpr : kstmt
syntax ident noWs "[" kexpr "]" " := " kexpr : kstmt
syntax ident noWs "[" kexpr ", " kexpr "]" " := " kexpr : kstmt
syntax "for " ident " in " "[" kexpr ":" kexpr "]" " do " kseq : kstmt
syntax "for% " ident " in " "[" num ":" term "]" " do " kseq : kstmt
/-- `for% p in group [0:n] do …` (in `kernel%`): the iterations `p < n` shared by the work items of the group;
each is run by exactly one work item (`Stmt.groupFor`). `n` is a Lean number. -/
syntax "for% " ident " in " &"group" "[" num ":" term "]" " do " kseq : kstmt
/-- A loop over the slots of the row `i` of a relation `r` that is an input of the kernel (`r : rel[s]`): for
every pair `(e, a)` of that row, in the order of the table. -/
syntax "for " "(" ident ", " ident ")" " in " ident noWs "[" kexpr "]" " do " kseq : kstmt
/-- The same loop with a name for the item itself: `for p@(e, a) in r[i] do body` also binds `p = e * s + a`, the
position of the pair in a table with rows of `s` slots (so `t[p]` is the entry of slot `a` of the row `e`). -/
syntax "for " ident noWs "@" noWs "(" ident ", " ident ")" " in " ident noWs "[" kexpr "]" " do " kseq : kstmt
/-- A loop over a point of a grid, if it exists: `for (jy, jx) in grid[my, mx](ey, ex) do body` runs `body` once with
`(jy, jx) = (ey, ex)` when `0 ≤ ey < my` and `0 ≤ ex < mx`, and not at all otherwise. Any number of axes. -/
syntax "for " "(" ident,+ ")" " in " &"grid" noWs "[" kexpr,+ "]" noWs "(" kexpr,+ ")" " do " kseq : kstmt
syntax "if " kexpr " then " kseq (" else " kseq)? : kstmt
/-- A staged conditional: `if% c then … else …` keeps one of its branches, chosen when the kernel is built (`c` a Lean term
of type `Bool` or a decidable `Prop`). At the end of a kernel or of a kernel function both branches end in `return`. In a
work-group program an `if%` that holds a `syncgroup` ends the step before it and the step after it, in either branch. -/
syntax (name := kstmtIfStaged) "if% " term " then " kseq (" else " kseq)? : kstmt
syntax "return " kexpr : kstmt
/-- The results of a kernel function with several results (`kernel_fn f … : (real[m], real[m])`). -/
syntax "return " "(" kexpr ", " kexpr,+ ")" : kstmt
/-- The results of a call of a kernel function with several results, as new locals. -/
syntax "let " "(" ident,+ ")" " := " kexpr : kstmt
/-- The end of a step of a work-group program (`kernel%`): the stores to shared arrays issued since the last
`syncgroup` take effect, for all work items together. -/
syntax (name := ksync) "syncgroup" : kstmt
/-- Internal: the call of a kernel function with locals as arguments, declaring the local that gets the result.
The front end rewrites every call of a kernel function into this form. -/
syntax "kcall% " ident " := " ident "(" ident,* ")" : kstmt
/-- Internal: the call of a kernel procedure (`KProc`: buffer arguments, several results) with buffers of the caller
and locals as arguments, declaring the locals that get the results. The front end rewrites every call of a kernel
procedure into this form. -/
syntax "kproc% " "(" ident,* ")" " := " ident "[" ident,* "]" "(" ident,* ")" : kstmt

syntax kparam := "(" ident+ " : " kty ")"
syntax kbuf := ident (noWs "[" ident,+ "]")? (" : " kty)?
/-- An axis of the launch, `ix < nx`, or a group of `d` axes, `i[d] < e` (`d` a Lean term of type `Nat`). -/
syntax kaxis := ident (noWs "[" term "]")? " < " ident

/-- A per-element kernel; see the module documentation of `NumLean.Kernel.Notation.Syntax`. -/
syntax (name := kernelTerm) "kernel% " kparam* ("[" kbuf,* "]")? (" : " kty)? (" @[" kaxis,+ "]")? " => " kseq : term

syntax kshared := ident noWs "[" term "]" (" : " kty)?

/-- An axis of a work-group: the name of the local index along it and its extent (a Lean number). -/
syntax kwaxis := ident " < " term:51

/-- A work-group program; see "Work-group programs" in the module documentation of
`NumLean.Kernel.Notation.Syntax`. -/
syntax (name := workgroupTerm) "kernel% " kparam* "[" kbuf,* "]" " -> " "[" ident,* "]"
  (&" shared " "[" kshared,* "]")? &" items " (("[" kwaxis,+ "]") <|> term:max) (&" groups " "[" ident,+ "]")?
  " => " kseq : term

/-! ### What the editor shows

The types below are only for display: a kernel variable is shown on hover with one of them (`a : real`,
`v : vec 3`, `x : buffer real`). A core name is shown with its definition: NumLean's where it is an operation of
NumLean (`sqrt` is `ROps.sqrt`, `dot` is `SmallTensor.dot`), else the one in `NumLean.KernelLang.Builtin`. A function of
the library or of the user is shown with its `kernel_fn` declaration. -/

namespace Hover

/-- The model's scalar. -/
def real : Type := Unit
/-- An integer without a bound (the backend picks a machine width per launch). -/
def int : Type := Unit
/-- A boolean. -/
def bool : Type := Unit
/-- An unsigned 32-bit integer; its arithmetic is modulo `2^32`. -/
def u32 : Type := Unit
/-- An unsigned 64-bit integer; its arithmetic is modulo `2^64`. -/
def u64 : Type := Unit
/-- A small vector of `n` integers. -/
def ivec (_n : Nat) : Type := Unit
/-- A small vector of `n` reals. -/
def vec (_n : Nat) : Type := Unit
/-- A small matrix of `m x n` reals, stored row-major. -/
def mat (_m _n : Nat) : Type := Unit
/-- A read-only input buffer with elements of the given type. -/
def buffer (_elem : Type) : Type := Unit

end Hover

/-! ### Kernel functions

```lean
kernel_fn rayleigh {n : Nat} (A : real[n, n]) (v : real[n]) : real where
  spec := SmallTensor.dot v (SmallTensor.matVecMul A v) / SmallTensor.dot v v
  impl :=
    let w := matvec(A, v)
    return dot(v, w) / dot(v, v)
  correct := by …
```

declares `rayleigh : KFun [.mat n n, .vec n] .real`: the binders in braces or square brackets are static
parameters (Lean values and instances), the others are the arguments. `spec` is a Lean term in which the arguments
are the values of the model (`A : SmallTensor R h(n, n)`). `impl` is written in the kernel notation, with
everything a kernel body may have (`let`, `let mut`, loops, branches, calls of other functions) and a final
`return`. `correct` proves, for the statement `impl xs d` that the notation produces,
`∀ c ρ xs d, (impl xs d).eval c ρ = ρ.set d (spec (xs.vals ρ))`.

It also declares `@[kernel_eval] theorem rayleigh.spec_apply (A v) : rayleigh.spec (A, v, ()) = …` (the
specification at its arguments, for `simp only [kernel_eval]` after `vcgen`), in the model named `R` (and `Rt`), as
in `spec`. With an argument or a static binder named `R` or `Rt` (it would clash with the model), it does not.

**Buffers and several results** (`docs/design/kernel-functions.md`): `kernel_fn cell3 [u] (j : int) : real[3]`
reads the input buffer `u` (reals; `[u : int]` for another type) and `kernel_fn faces (a b c : real[m]) :
(real[m], real[m])` has two results; either declares a kernel procedure (`KProc [.real] [.int] [.vec 3]`,
`IR/KProc.lean`), whose `spec` takes the views of the buffers (`u : BufView R .real`, read with `u.read k`) and is
the tuple of the results, `return (e₁, e₂)` in `impl`. `correct` proves
`∀ c ρ bs xs ds, (impl bs xs ds).eval c ρ = ds.setAll ρ (spec (bs.views c.bufs) (xs.vals ρ))`. A call has the
buffers first, names of buffers of the kernel or of the function around: `cell3(u, j)` (one result, also in an
expression) and `let (x, y) := faces(a, b, c)` (several). `spec_apply` takes the buffers and the arguments as
tuples, `f.spec (u, ()) (j, ())`.

**Function arguments**: a static binder may be a kernel function, `{p : KFun [.vec 3] .real}`, called as `p(U)`;
its instance is a Lean application, `def g := f (p := q)`. **At a model**: `kernel_fn f … at RealModelOps where`
states `spec` and `correct` at the models `[RealModelOps R Rs]` (`KProcM`, `Kernel/ModelProc.lean`), so that the
specification may be a function of code generic in the model. -/

syntax kfnField := ident " := "
/-- The buffer arguments of a kernel function: `[u, v : real[3]]` (reals unless a type is given). -/
syntax kfnBufs := "[" kbuf,* "]"
/-- A static parameter of a kernel function: `{n : Nat}` or an instance `[NeZero n]`; a bracket that reads as a
list of buffers (`[u]`, `[u, v : int]`) is the buffer arguments. So an instance of a class without arguments,
`[Foo]`, reads as a buffer `Foo`: write it `[_ : Foo]` or `[inst : Foo]`. -/
syntax kfnStatic := ("{" ident+ " : " term "}") <|> (notFollowedBy(atomic(kfnBufs)) "[" term "]")
/-- The result type of a kernel function: one type, or a tuple `(real[m], real[m])` of several results. -/
syntax kfnRet := kty <|> ("(" kty ", " kty,+ ")")
/-- `at RealModelOps`: the specification is stated at the models `RealModelOps R Rs` (a `KProcM`,
`Kernel/ModelProc.lean`), so that it may be a function of code generic in the model. -/
syntax kfnAt := " at " ident
/-- A kernel function: its specification, its implementation in the kernel notation, and the proof that they
agree. -/
syntax (name := kernelFn) (docComment)? "kernel_fn " ident kfnStatic* (kfnBufs)? kparam* " : " kfnRet (kfnAt)? " where"
  ppLine withPosition(kfnField term) ppLine withPosition(kfnField kseq) ppLine withPosition(kfnField term) : command

/-! ### Fragments

`kernel_frag loads (n : int) [u] => let a := …; let b := …` declares a fragment: statements to put in kernels and
kernel functions, with the names of its header (the parameters, then the buffers) as holes. It is checked once, as
the body of a kernel with that header. `splice% loads(m, v)` in a sequence of statements is its statements, with
`n` and `u` replaced by the names `m` and `v` (of a local or a parameter, and of a buffer); the locals that the
fragment declares are in scope after it, under their names. A fragment may splice another. Errors in the spliced
statements are reported at the `splice%`.

The names are replaced without hygiene, so a name given at the splice may not be a local of the fragment (a name it
binds that is not in its header): with `kernel_frag addOne (x : real) => let t := 1.0; let r := x + t`,
`splice% addOne(t)` is refused ("'t' is a local of the fragment 'addOne'"), as the fragment's `t` would take the
place of the caller's. A header name that the fragment binds is a result: the name given for it names the result,
and may not also be given for another header name (`splice% step(U, U)` with a fragment that sets its second name
is refused, as the first would read the result); names read only may repeat (`f(u, u)`). A Lean term bounding a
range (`[0:n]`) is not a local.
The check is of a kernel body (`gid`, the parameters and buffers of the header): a fragment for a `kernel_fn` that
uses what only a kernel has is accepted here and refused at its splice.
-/

/-- A fragment of kernel statements (the section on fragments). -/
syntax (name := kernelFrag) (docComment)? "kernel_frag " ident kparam* (kfnBufs)? " => " kseq : command

/-- The statements of the fragment `f` (`kernel_frag`), with the names of its header replaced by `a`, `b`, …. -/
syntax "splice% " ident "(" ident,* ")" : kstmt

/-! ### IR built by Lean

`ir%(t : τ)(e₁, e₂)` is the expression `t e₁' e₂'` of type `τ`, with `e₁'`, `e₂'` the IR of the arguments and
`t` a Lean term (`Expr S Γ τ₁ → Expr S Γ τ₂ → Expr S Γ τ`): IR built when the kernel is built, by a Lean recursion
for example. As a statement, `ir%(t)(e₁, …)` is the statement `t e₁' …` (`… → Stmt S Γ`). The arguments may call
kernel functions; `t` sees their values only.

`kernel_expr% (x y : real) : real => e` is the Lean function `fun {S Γ} (x y : Expr S Γ .real) => e'` of type
`Expr S Γ .real`, `e'` the IR of `e`: the steps of such a recursion written in the notation. Its names are its
binders only (no parameters, buffers or locals); it may use `gid` and primitives, not kernel functions (their
calls are statements).
-/

/-- An expression built by Lean (the section on IR built by Lean). -/
syntax:max (name := kexprIr) "ir% " "(" term " : " kty ")" "(" kexpr,* ")" : kexpr

/-- A statement built by Lean (the section on IR built by Lean). -/
syntax (name := kstmtIr) "ir% " "(" term ")" "(" kexpr,* ")" : kstmt

/-- A Lean function of IR expressions, written in the notation (the section on IR built by Lean). -/
syntax (name := kernelExprTerm) "kernel_expr% " kparam* " : " kty " => " kexpr : term

/-! ### Relations as inputs

An input `r : rel[s]` is a relation in CSR form between the rows of the launch and pairs `(e, a)` with `a < s`:
two buffers of integers, the pointer `r.ptr` (the items of the row `i` are at `r.ptr[i] ≤ q < r.ptr[i + 1]`) and
the items `r.items` (an item `p = e * s + a`). It takes two places in the tuple of inputs, the pointer first.
Both forms of `kernel%` take it (the per-element form and the program form with `-> [outputs]`).

    for (e, a) in r[i] do body

runs `body` for every pair of the row `i`, in the order of the table. It is notation for the loop over the items
with `e = r.items[q] / s` and `a = r.items[q] % s`: the kernel is an ordinary kernel.

    for p@(e, a) in r[i] do body

also names the item, `p = r.items[q]`. A table with rows of `s` slots, flat, has the entry of the pair at `p`:
write `t[p]`, not `t[e * s + a]`.

**The grid shift** is a relation without data: slot `k` of the node `i` reads the node `i + off k` of another
grid, when that node exists, and the transpose reads `j - off k`. Its loop has zero or one iteration:

    for (jy, jx) in grid[my, mx](iy + dy, ix + dx) do body

runs `body` with the point `(jy, jx) = (iy + dy, ix + dx)` when it is a point of the grid `my x mx`, and not at
all otherwise (`Rel.shift2`, and `Rel.shiftAxes` for any number of axes). The adjoint of a kernel that gathers
through it is the same loop with the offsets negated and the two grids exchanged (`Rel.Lemmas.shift2_transposed`).
It is notation for `let`s and one `if` on the bounds. `Relation/Rel.lean` has the
specification side (`Rel.table`), the check that a table is the transpose of a connectivity (`Table.check`) and
the law that makes a gather over the rows the adjoint of a gather over the connectivity. -/

/-! ### Work-group programs

```lean
def tiledSum (ts : Nat) : Kernel := kernel% (n : int) [x] -> [y] shared [s[ts]] items ts =>
  let mut acc : real := 0
  for t in [0 : n] do
    s[lid] := x[gid * ↑ts + lid] * real(t)
    syncgroup
    acc := acc + s[(lid + 1) % ↑ts]
  y[gid * ↑ts + lid] := acc
```

The same keyword with `-> [outputs]` is a program with stores, the general form (the form above, with a body
that ends in `return`, is an `ElemKernel`, and `ElemKernel.toKernel` is its kernel).
`kernel% (params) [inputs] -> [outputs] shared [arrays] items l => body` is a `Kernel`
(`IR/Prog.lean`): the program of one work item of a group of `l` (a Lean number). The shared arrays have
their sizes in brackets (Lean numbers) and elements of type `real` unless a type is given.

* `lid` is the local index of the work item. **The position in the launch is the position of the group**: `gid`
  (also written `group`) is the row-major position of the group in the grid of groups, as `gid` is the position
  of the work item in a per-element kernel; the position of a work item among all is `gid * l + lid`.
* **Axes.** `items [ty < wy, tx < wx]` is a work-group of `wy x wx` work items (one to three axes) with the local
  indices `ty` and `tx`, and `groups [gy, gx]` names the indices of the group along the axes of the grid of groups
  (`Expr.gaxis`, the indices `@[iy < ny, ix < nx]` names in a per-element kernel). `lid` and `gid` are the
  row-major positions (the last axis runs fastest). On a device these are its own indices: nothing is divided.
* `b[i] := e` with `b` a shared array or an output is a **store**. A store to a shared array takes effect at the
  next `syncgroup`, for all work items together; until then every work item reads the array as it was.
* `syncgroup` ends a step. The printer decides whether a barrier is needed there; the author never writes one.
* **A step that reads a shared array it stores to** (`tile[c] := min(tile[c], u)`, other than every work item at
  its own entry `[lid]`) reads it as it was when the step began, as every step does. The notation writes it as two
  steps: the group copies the array into a shared array `_prev_tile` of its own, `syncgroup`, then the step reading
  the copy (`Elab.copyShared`, `Notation/Internal/Expand.lean`): one store per entry and one barrier more, and the
  copy is a shared array as large as the one copied, once per array copied (`Kernel.shared`, `sharedSizes` list it):
  on a device the shared memory of the group may then exceed the local memory where the program without it fits.
* A `let` or `let mut` at the level of the steps is a **private variable** of the work item: it lives until the end
  of the block it is declared in, across `syncgroup`s.
* A `for` loop with a `syncgroup` inside is run by the whole group together: its bounds may only mention `group`, the
  counters of the enclosing loops of this kind, the parameters and the inputs. Its counter cannot be assigned. The
  end of its body ends a step.
* **A loop shared by the group.** `for% p in group [0:n] do …` runs its body for every `p < n`, each `p` by exactly
  one work item (the one with `lid = p mod l`), whatever `n` and the size of the group are: the way to fill a
  shared array of `n` slots. `n` is a Lean number; the loop is unrolled (`⌈n / l⌉` guarded iterations per item).
* **Vector loads.** `vload(b, n, i)` is the vector `real[n]` of the `n` elements `b[n i], …, b[n i + n - 1]` of a
  buffer or shared array of reals (`n` a numeral or a Lean number `↑(n)`); an element outside the buffer is zero.
  The index counts vectors, so the vector is aligned. For `n` 2, 4, 8 or 16, in a launch where the range analysis
  shows the vector inside the buffer, the device reads it with one vector load. It is also available in
  `kernel%`.
* **The inputs** are declared as in the per-element form: `x` (reals), `x : ty` (`int`, `u32`, `u64`,
  `real[n]`, `real[m, n]`), `x[my, mx]` (an input with axes: `x[i, j]` is a load at two indices, and `my`, `mx`
  name its extents, `Expr.dim`, also in the bounds of a loop of the group; a name that starts with `_` only
  counts the axis), and `r : rel[s]` (a relation: the two buffers of integers `r.ptr` and `r.items`, in this
  order, see "Relations as inputs").
* **Loops over a relation and over a point of a grid** (`for (e, a) in r[i] do …`, `for p@(e, a) in r[i] do …`,
  `for (jy, jx) in grid[my, mx](ey, ex) do …`) are available inside a step: they are notation for an ordinary
  loop and an ordinary `if`, so they cannot contain a `syncgroup`.
* **Calls of kernel functions** (`kernel_fn`, the library, primitives) are available in the statements of a
  step, as in the per-element form: in the value of a declaration, of an assignment and of a store, in a
  condition, in the bounds and the body of a loop of a step. The arguments and the result of a call are locals of
  a block inside the step, which ends with the statement the call occurs in: they are no private variables. The
  bounds of a loop of the whole group (a `for` with a `syncgroup` inside) are expressions without calls of
  kernel functions.
* Everything else (expressions, `if`, loops without `syncgroup`, staged loops) is as in `kernel%`. -/

end NumLean.KernelLang
