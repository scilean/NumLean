/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Codegen.LibCall
public import NumLean.Kernel.Codegen.Share
public import NumLean.Kernel.Codegen.Sig
public import NumLean.Kernel.Machine.InBounds

/-!
# The lowering of a kernel to the C tree

One lowering of expressions and statements (`Codegen.expr`, `Codegen.stmt`), and two schedules of a program,
because the two targets differ in structure and not only in spelling:

* `Kernel.lowerHost k`: **sequential**. Loops over the groups of the launch (nested loops over the axes of the
  grid when the kernel reads its position on them, `LaunchSig.hostGrid`); in a group, a step is a loop over the
  work items in the order of their local index; a private variable is an array with one entry per work item, so
  it lives across the steps; a shared array is a local array, zeroed for every group. A kernel with one work
  item per group has no item loop and its private variables are scalars: a per-element kernel
  (`ElemKernel.toKernel`) or a store kernel (`StoreKernel.toKernel`) is a plain loop nest that a C compiler
  vectorises. `Kernel.lowerHostRange k` (`Codegen/Range.lean`) is the same code for a range of groups.
* `Kernel.lowerDevice k`, from `Kernel.lowerSpmd k`: the code of one work item (OpenCL). The position of the work
  item comes from the device, the shared arrays are work-group memory, zeroed by the work items in turn, and a
  barrier goes before a step exactly when it stores to a shared array that may still be read, reads one that may
  still be stored to, or stores to one that an earlier step stores to (`Codegen.Pend`).

Both give a `C.Fn` with the arguments of `Kernel.launchSig` (`Codegen/Sig.lean`); `Codegen/Print.lean` prints it.
`Kernel.codegenIssues k` lists what `k` uses for which the generated code is not known to compute what the semantics does.

## What the generated code computes

The specification is `IR/Eval.lean` and `IR/Prog.lean`. The lowering follows it construct by construct:

* integers are machine integers of the width chosen when the tree is printed. `+ - *` and unary `-` go through
  the unsigned type, so nothing is undefined in C whatever the launch. The exception is the host's code without
  bounds tests (the copy under `all_in`, `Cfg.pidx`), where they are plain signed arithmetic at the index type
  `P` (`ptrdiff_t`), so that a C compiler can vectorise the loops. That copy runs only for launches whose
  integers fit the width (`Kernel.bound` bounds every integer of the kernel, of every branch, and the scalar
  positions a backend forms), so no operation of it overflows `P`. On a device the wrap is kept in both copies.
  The quotient and the remainder are the helpers `idiv`/`imod` (`a / 0 = 0`, `a % 0 = a`, toward zero), or C's
  operators for a literal divisor other than `0` and `-1`, and, in the host's copy without bounds tests, for a divisor
  that is an `int` parameter at least `1` wherever that copy runs (`Kernel.positiveParams`: the conditions that the host
  tests before it runs the copy imply it, `Kernel.Lemmas.one_le_of_mem_positiveParams`; C's operators round toward
  zero, as `Int.tdiv` and `Int.tmod`). Without the guards a C compiler can move a residue of the outer counter of a
  loop out of the inner loop. The result is the semantics on `Int` only for a launch whose integers fit the width
  (`Machine/Int.lean`, `Kernel.evalGroupW`); deciding that is the caller's;
* a load outside its buffer is zero and a store outside is dropped; a store of a small array to an output is the
  stores of its scalars, each tested on its own (`Write.scalarsAt`); a store to an output of another type than
  reals does nothing, as in the semantics;
* `min`/`max` on reals are the helpers `rmin`/`rmax` (`ROps.min`/`ROps.max`), never `fmin`/`fmax`;
* a small array is its components (a C array for a local, one expression per component otherwise), the dot
  product is NumLean's left-associated sum (no leading `0 +` up to 16 terms);
* nothing is fused, reordered or relaxed: a product and a sum stay a product and a sum (the text must be compiled
  with contraction off), and a fused multiply-add appears only where the kernel calls the primitive `fma`;
* both sides of a `select` are *values* of the semantics, and C evaluates only the selected one: this is the same
  value because expressions have no effects and every operation is total. The same holds for `&&`, `||` and for
  a component of a small array chosen by a computed index;
* an argument of an elementary function that reads no memory is printed behind `Helper.opaque` (`elemArg`; on a
  device a `volatile` local, on the host the value), so that a device compiler does not evaluate the call when it
  builds the kernel, with other bits than the device computes at run time.

**The code is there twice**, under the flag `all_in`: with a bounds test at every load and store, and without
any. (On a device, a kernel with shared arrays is two kernels instead, `kmain` with the tests and `kmain_in`
without, and the driver chooses by the flag, `LaunchSig.deviceEntry`; the reason is in `Codegen/Sig.lean`.) The
second is for the launches in which every load and store *that the semantics performs under its guards* is
inside its buffer: in it a load guarded by a `select`, an `if`, `&&` or `||` of the kernel stays under that guard
(the sharing of subexpressions does not move it out, `Codegen/Share.lean`), so a load that the guard excludes is
not performed. **On the host there may be a third copy**, for `all_in = Codegen.flagOwn` (`2`): a launch inside its buffers
whose outputs no input shares (the phase `1` of the entry decides it from where the storages of the outputs come,
`Host.Jit.Entry.finish`). In the other two copies the components of a store of a small array to an output that load are
loaded into temporaries before the first is stored (`bindLoads`), since the output may be the storage of an input that
they load; in the third they are stored as they are computed (`Cfg.fresh`). It is printed only when it differs
(`Codegen.ownCopy`). Whether a launch may set the flag is the caller's to decide; the specification of "inside" that
this code needs is `Prog.GuardedLoadsInBounds` and `Prog.StoresInBounds` of `Machine/InBounds.lean`, which
`Kernel.inBounds … (lz := true)` decides. There the size of an output counts **elements**: for an output of small
arrays of `n` scalars it is `wn / n` (rounded down), so that an element inside has all its scalars inside.

**A step is the step of the semantics** when it reads no shared array that it stores to, or every work item touches its own
entry `lid` of that array only and loads it before it stores it (`Prog.stepsOK`):
this lowering requires it (`Kernel.codegenIssues` reports a kernel without it). The semantics lets a step read
the shared arrays as they were when it began and applies its stores when it ends, in the order of the local
index; the code stores at once, and no load of such a step finds a location that the step has stored to. On a device the stores of a step must also go to different locations
(`Kernel.Independent`, which a launch demands).

## What is trusted

That this lowering and the printers compute the semantics is tested, not proved (`Tests/Kernel/Codegen/`: the
host text is compiled and compared bit for bit with `Kernel.evalTensor`). The overview of the trusted base is
`docs/TRUSTED.md`. What this file adds to it:

* the lowering itself, with `Codegen/Share.lean`, `Codegen/Dialect.lean` and `Codegen/Print.lean`;
* the text of every library primitive (`LibOp.tag`, a closed set), which must compute its meaning `LibOp.spec`
  whenever its condition `LibOp.Pre` holds of the arguments. The docstring of `LibOp.Pre` (`IR/Prim.lean`) has
  the argument from the C standard for the conversions to `int`; a launch runs them only with a proof of the
  conditions (`Kernel.CallsPre`);
* the C compiler with contraction off, and the C library's `exp`, `log`, `sin`, `cos`, `fma`, `tanh` being the
  model's. The host text undoes or refuses the compiler flags that change the floating-point meaning of the
  text (`Dialect.bodyPragmas`, `Dialect.hostGuards` in `Codegen/Dialect.lean`);
* the decisions of the caller: the integers of the launch fit the width, and the flag `all_in` (`2` only when no output
  is the storage of an input). On the host the flag also promises that the parameters of `Kernel.positiveParams` are
  at least `1`: the copy without tests divides by them with C's operators. The conditions of a launch
  (`Kernel.condsHold`, `Kernel.inBounds … (lz := true)`) imply it: `Kernel.Lemmas.one_le_of_mem_positiveParams`,
  `one_le_of_inBounds`.

## Primitives

Only the primitives of NumLean's library are printed: `Prim.tag` is the text of the library operation
(`LibOp.tag`), and a primitive that is not one (`lib := none`, any primitive a user makes) is printed as an
undeclared name, so that a text with it does not compile; `Kernel.codegenIssues` reports it, and no backend runs
such a kernel. The text is a template (`Codegen.primC`), in one of these forms:

* a constant (no arguments);
* `#set:K` and `#setd`: a small array with a component replaced;
* a text with `{i}` (argument `i`), `{i@}` (the component of argument `i` that is being computed) and `{i@k}`
  (its component `k`), which becomes a verbatim node `C.Expr.tmpl`;
* the name of a function;
* `#floor32` (the floor of a real by a conversion to `int` and a correction, `LibOp.floorI32`): the text
  `t - (I)(x < (T)t)` with `t = (I)(int)(x)` one node, which `C.share` computes once.

The templates of `Lib/` use the type names `T`, `I`, `U`, `uint`, `ulong`, which every dialect defines.

## Names

| name | what it is |
|---|---|
| `v<l>` | the local at the de Bruijn level `l` (the private variables first) |
| `c<l>`, `lo<l>`, `hi<l>` | the counter and the bounds of a loop of a statement |
| `u<d>`, `ulo<d>`, `uhi<d>` | the counter and the bounds of a loop of the group |
| `t<n>` | a temporary |
| `s<a>` | the shared array `a` |
| `gid`, `g<a>` | the position of the group and its index along the axis `a` |
| `lid`, `p` | the local index (device, host) |

The arguments are named in `Codegen/Sig.lean`. There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Codegen

/-! ### Building blocks -/

/-- The C type of the scalars of a value of the type `τ`. -/
def tyOf : Ty → C.Ty
  | .real | .arr _ => .real
  | .int | .iarr _ => .int
  | .bool => .bool
  | .uint b => .uint b

/-- The number `n` as it is, for an index or a size known when the kernel is built. -/
def nat (n : Nat) : C.Expr := .atom (.litInt n .cint)

/-- `a + b` on the integers of the launch, wrapping. -/
def iadd (a b : C.Expr) : C.Expr := .cast .int (.bin .add (.cast .uns a) (.cast .uns b))
/-- An integer at the index type `P`: a literal is the literal at `P`, an expression of the type `P` itself,
anything else converted. -/
def toP : C.Expr → C.Expr
  | .atom (.litInt n _) => .atom (.litInt n .pdiff)
  | e => if e.ty == .pdiff then e else .cast .pdiff e
/-- `a op b` at the index type `P`, plain signed arithmetic: the arithmetic of the copy without bounds tests,
where every integer of the semantics fits the width of the launch (so no operation overflows). -/
def pbin (op : C.BinOp) (a b : C.Expr) : C.Expr := .bin op (toP a) (toP b)
/-- `a - b` on the integers of the launch, wrapping. -/
def isub (a b : C.Expr) : C.Expr := .cast .int (.bin .sub (.cast .uns a) (.cast .uns b))
/-- `a * b` on the integers of the launch, wrapping. -/
def imul (a b : C.Expr) : C.Expr := .cast .int (.bin .mul (.cast .uns a) (.cast .uns b))

/-- The row-major position from the indices `id a` and the extents `ext a` of `r` axes (`0` for none). -/
def rowMajor (r : Nat) (id ext : Nat → C.Expr) : C.Expr :=
  (List.range r).foldl (fun acc a => if a == 0 then id 0 else .bin .add (.bin .mul acc (ext a)) (id a)) (C.Expr.int 0)

/-- A buffer as the generated code sees it. -/
structure BufRef where
  /-- The pointer or the array. -/
  ptr : C.Expr
  /-- The number of elements (for an output: of scalars). -/
  size : C.Expr
  space : C.Space
  /-- The type of its scalars in memory. -/
  elem : C.Ty
  /-- The extent of an axis. -/
  dim : Nat → C.Expr

/-- The parameter number that an integer expression is, if it is one. -/
def _root_.NumLean.KernelLang.Expr.paramIdx? {S : Sig} {Γ : List Ty} : Expr S Γ .int → Option Nat
  | .param v => some v.idx
  | _ => none

/-- How a statement is lowered: what its context names. -/
structure Cfg where
  /-- Loads and stores are tested against the bounds of their buffers. -/
  tests : Bool
  /-- A vector load of 2, 4, 8 or 16 scalars without a test is one load of a device vector. -/
  vecLoad : Bool := false
  /-- The integer arithmetic is plain signed arithmetic at the index type `P` (the host's copy without bounds
  tests), not the wrap through `U`. -/
  pidx : Bool := false
  /-- The position of the group in the launch. -/
  gid : C.Expr := .var "gid" .int
  /-- `some r`: the indices of the group along `r` axes of the grid are the variables `g0`, …; otherwise an
  index is computed from `gid` and the extents. -/
  grid : Option Nat := none
  /-- The parameter number `i` of the signature, of scalars of the given type. -/
  param : Nat → C.Ty → C.Expr
  /-- The parameter number `i` of the signature is an `int` that is at least `1` wherever this code runs: the copy
  without bounds tests divides by it with C's operators (`Kernel.positiveParams`). -/
  posParam : Nat → Bool := fun _ => false
  /-- The number of private variables: the locals at the levels below it. -/
  npriv : Nat := 0
  /-- `some p`: a private variable is an array, and `p` is the work item. -/
  item : Option C.Expr := none
  /-- The readable buffer number `i` of the signature. -/
  bufs : Nat → BufRef
  /-- The writable buffer number `i` of the signature, and whether it is a shared array (a store to it is
  tested by element; a store to an output by scalar). -/
  outs : Nat → BufRef × Bool
  /-- No output is the storage of an input (the copy of the host code under `all_in = 2`, `Codegen.flagOwn`): a store of
  a small array to an output stores each component as it is computed, as no component can load what an earlier one
  stored. -/
  fresh : Bool := false

/-- The local at the level `l`, of scalars of the type `ty`: `v<l>`, or `v<l>[p]` for a private variable of a
group with several work items. -/
def Cfg.localVar (c : Cfg) (l : Nat) (ty : C.Ty) : C.Expr :=
  let v := C.Expr.var s!"v{l}" ty
  match c.item with
  | some p => if l < c.npriv then .index v p ty else v
  | none => v

/-- The extent of the axis `a` of the grid. -/
def gdim (a : Nat) : C.Expr := .var (gdimName a) .int

/-- The index of the group along the axis `k` of `r`: the variable of the grid, or `gid / (the product of the
later extents)`, modulo the extent of the axis after the first axis (`axisIndex`). -/
def Cfg.gaxis (c : Cfg) (r k : Nat) : C.Expr :=
  if c.grid == some r && k < r then .var s!"g{k}" .int
  else
    let q := match List.range' (k + 1) (r - (k + 1)) with
      | [] => c.gid
      | l :: ls => .call .idiv .int [c.gid, ls.foldl (fun acc l => imul acc (gdim l)) (gdim l)]
    if k == 0 then q else .call .imod .int [q, gdim k]

/-- The scalar at the position `pos` of a buffer of scalars: zero outside when tested. -/
def Cfg.loadAt (c : Cfg) (b : BufRef) (pos : C.Expr) : C.Expr :=
  if c.tests then .call (.load b.space b.elem) b.elem [b.ptr, b.size, pos] else .load b.ptr pos b.elem

/-- The component `j` of the element `i` of a buffer of elements of `n` scalars: zero outside when tested. -/
def Cfg.loadComp (c : Cfg) (b : BufRef) (i : C.Expr) (n j : Nat) : C.Expr :=
  if c.tests then .call (.loadv b.space b.elem) b.elem [b.ptr, b.size, i, C.Expr.int n, C.Expr.int j]
  else .load b.ptr (.bin .add (.bin .mul i (nat n)) (nat j)) b.elem

/-- The expression at the type `ty`. -/
def castTo (ty : C.Ty) (e : C.Expr) : C.Expr := if e.ty == ty then e else .cast ty e

/-- **A primitive, from its tag**: component `j` of the result of the primitive with the tag `tag` and the result
type `ty`, from the components of its arguments (`comps[i][k]` is the component `k` of the argument `i`). See the
module documentation for the forms of a tag. -/
def primC (ty : C.Ty) (tag : String) (j : Nat) (comps : List (List C.Expr)) : C.Expr :=
  let zero : C.Expr := C.Expr.int 0
  let args := comps.map fun l => l.headD zero
  let comp (i k : Nat) : C.Expr := (comps.getD i []).getD k zero
  if args.isEmpty then .tmpl ty [tag] []
  else if tag.startsWith "#set:" then
    if j == ((tag.splitOn ":").getD 1 "").toNat?.getD 0 then args.getD 1 zero else comp 0 j
  else if tag == "#setd" then
    .cond (.bin .eq (args.getD 1 zero) (C.Expr.int j)) (args.getD 2 zero) (comp 0 j)
  else if tag == "#floor32" then
    -- `t - (x < t)` with `t = (int)x`: the conversion is one node that occurs twice, so that `C.share` computes
    -- it once (a temporary), as the argument `x`
    let x := args.getD 0 zero
    let t : C.Expr := .tmpl .int ["((I)(int)(", "))"] [x]
    .tmpl .int ["(", " - (I)((", ") < (T)", "))"] [t, x, t]
  else if (tag.splitOn "{").length > 1 then
    let pieces := tag.splitOn "{"
    let (texts, as, cur) := (pieces.drop 1).foldl
      (fun (acc : Array String × Array C.Expr × String) piece =>
        match piece.splitOn "}" with
        | key :: rest =>
          let val := match key.splitOn "@" with
            | [i] => args.getD (i.toNat?.getD 0) zero
            | [i, ""] => comp (i.toNat?.getD 0) j
            | [i, k] => comp (i.toNat?.getD 0) (k.toNat?.getD 0)
            | _ => zero
          (acc.1.push acc.2.2, acc.2.1.push val, "}".intercalate rest)
        | [] => acc)
      ((#[] : Array String), (#[] : Array C.Expr), pieces.headD "")
    .tmpl ty (texts.push cur).toList as.toList
  else libCall tag ty args

/-! ### Expressions -/

variable {S : Sig}

/-- **The C expression of an expression of the kernel.** A small array is lowered component by component: `j`
selects the component (it is ignored for the other types), so no C value of array type is ever needed. `Γ.length`
gives the level of each local. -/
def expr (c : Cfg) {Γ : List Ty} (j : Nat) : {τ : Ty} → Expr S Γ τ → C.Expr
  | .arr _, .var v => .index (c.localVar (Γ.length - 1 - v.idx) .real) (nat j) .real
  | .iarr _, .var v => .index (c.localVar (Γ.length - 1 - v.idx) .int) (nat j) .int
  | τ, .var v => c.localVar (Γ.length - 1 - v.idx) (tyOf τ)
  | .arr _, .param v => .index (c.param v.idx .real) (nat j) .real
  | .iarr _, .param v => .index (c.param v.idx .int) (nat j) .int
  | τ, .param v => c.param v.idx (tyOf τ)
  | _, .gid => c.gid
  | _, .len b => (c.bufs b.idx).size
  | _, .dim b k => (c.bufs b.idx).dim k
  | _, .odim k => gdim k
  | _, .gaxis r k => c.gaxis r k
  -- A vector load: the scalars `n i + j`, each tested on its own. Without tests, on a device, 2, 4, 8 or 16
  -- scalars are one load of a device vector (the position is a multiple of the width and the buffer is
  -- aligned); the components share it (`C.share`).
  | _, .loadv b n i =>
    let B := c.bufs b.idx
    let i' := expr c 0 i
    if c.tests then c.loadAt B (iadd (imul (C.Expr.int n) i') (C.Expr.int j))
    else if c.vecLoad && [2, 4, 8, 16].contains n then
      .comp (.vload B.space B.ptr n (.bin .mul (C.Expr.int n) i')) j
    else .load B.ptr (.bin .add (.bin .mul (C.Expr.int n) i') (nat j)) B.elem
  | .arr sh, .load b i => c.loadComp (c.bufs b.idx) (expr c 0 i) sh.numel j
  | .iarr sh, .load b i => castTo .int (c.loadComp (c.bufs b.idx) (expr c 0 i) sh.numel j)
  -- a buffer of integers is stored as machine integers of its own width: the element is read at its storage
  -- type and converted
  | τ, .load b i => castTo (tyOf τ) (c.loadAt (c.bufs b.idx) (expr c 0 i))
  | _, .litInt n => C.Expr.int n
  | _, .litNat n => .atom (.litNat n)
  | _, .litSci m s e => .atom (.litSci m s e)
  | _, .litBool b => .atom (.litBool b)
  | _, .runa op a =>
    let a' := expr c 0 a
    match op with
    | .neg => .un .neg a'
    | .abs => .call (.lib "fabs") .real [a']
    | .sqrt => libCall "sqrt" .real [a']
    | .exp => libCall "exp" .real [a']
    | .log => libCall "log" .real [a']
    | .sin => libCall "sin" .real [a']
    | .cos => libCall "cos" .real [a']
    | .npow n => npowC n a'
  | _, .rbin op a b =>
    let a' := expr c 0 a
    let b' := expr c 0 b
    match op with
    | .add => .bin .add a' b'
    | .sub => .bin .sub a' b'
    | .mul => .bin .mul a' b'
    | .div => .bin .div a' b'
    | .min => .call .rmin .real [a', b']
    | .max => .call .rmax .real [a', b']
  | _, .ineg a => if c.pidx then .un .neg (toP (expr c 0 a)) else isub (.atom (.litInt 0 .int)) (expr c 0 a)
  -- an integer made of literals is its value
  | _, .ibin op a b =>
    match (Expr.ibin op a b).constInt? with
    | some n => C.Expr.int n
    | none =>
      let a' := expr c 0 a
      let b' := expr c 0 b
      -- a quotient or a remainder by a literal other than `0` and `-1` is the C operator itself, and so is one by a
      -- parameter that is at least `1` wherever the copy without bounds tests runs (`Cfg.posParam`)
      let plain : Bool := match b.constInt? with
        | some n => n != 0 && n != -1
        | none => c.pidx && (match b.paramIdx? with
          | some i => c.posParam i
          | none => false)
      match op with
      | .add => if c.pidx then pbin .add a' b' else iadd a' b'
      | .sub => if c.pidx then pbin .sub a' b' else isub a' b'
      | .mul => if c.pidx then pbin .mul a' b' else imul a' b'
      | .div => if plain then .bin .div a' b' else .call .idiv .int [a', b']
      | .mod => if plain then .bin .mod a' b' else .call .imod .int [a', b']
      | .min => .call .imin .int [a', b']
      | .max => .call .imax .int [a', b']
  | _, .rcmp op a b =>
    let a' := expr c 0 a
    let b' := expr c 0 b
    match op with
    | .lt => .bin .lt a' b'
    | .le => .bin .le a' b'
    | .eq => .bin .eq a' b'
    | .ne => .bin .ne a' b'
  | _, .icmp op a b =>
    let a' := expr c 0 a
    let b' := expr c 0 b
    match op with
    | .lt => .bin .lt a' b'
    | .le => .bin .le a' b'
    | .eq => .bin .eq a' b'
    | .ne => .bin .ne a' b'
  | _, .not a => .un .not (expr c 0 a)
  -- a side that its literals decide, and that does not decide the whole, is not printed
  | _, .and a b =>
    match a.constBool?, b.constBool? with
    | some false, _ | _, some false => .atom (.litBool false)
    | some true, some true => .atom (.litBool true)
    | some true, none => expr c 0 b
    | none, some true => expr c 0 a
    | _, _ => .bin .and (expr c 0 a) (expr c 0 b)
  | _, .or a b =>
    match a.constBool?, b.constBool? with
    | some true, _ | _, some true => .atom (.litBool true)
    | some false, some false => .atom (.litBool false)
    | some false, none => expr c 0 b
    | none, some false => expr c 0 a
    | _, _ => .bin .or (expr c 0 a) (expr c 0 b)
  -- a selection whose condition its literals decide is the selected side
  | _, .select k a b =>
    match k.constBool? with
    | some true => expr c j a
    | some false => expr c j b
    | none => .cond (expr c 0 k) (expr c j a) (expr c j b)
  | _, .toReal a => .cast .real (expr c 0 a)
  | _, @Expr.vofFn _ _ _ sh f => if h : j < sh.numel then expr c 0 (f ⟨j, h⟩) else C.Expr.rzero
  | _, .vconst a => expr c 0 a
  | _, .vuna op a =>
    let a' := expr c j a
    match op with
    | .neg => .un .neg a'
    | .abs => .call (.lib "fabs") .real [a']
    | .sqrt => libCall "sqrt" .real [a']
    | .exp => libCall "exp" .real [a']
    | .log => libCall "log" .real [a']
    | .sin => libCall "sin" .real [a']
    | .cos => libCall "cos" .real [a']
    | .npow n => npowC n a'
  | _, .vbin op a b =>
    let a' := expr c j a
    let b' := expr c j b
    match op with
    | .add => .bin .add a' b'
    | .sub => .bin .sub a' b'
    | .mul => .bin .mul a' b'
    | .div => .bin .div a' b'
    | .min => .call .rmin .real [a', b']
    | .max => .call .rmax .real [a', b']
  | _, @Expr.comp _ _ _ sh a k =>
    -- a literal component is that component; otherwise a chain of selections on the index
    match k.constInt? with
    | some n => if 0 ≤ n ∧ n.toNat < sh.numel then expr c n.toNat a else C.Expr.rzero
    | none =>
      let k' := expr c 0 k
      (List.range sh.numel).foldr (fun (cc : Nat) rest => .cond (.bin .eq k' (C.Expr.int cc)) (expr c cc a) rest)
        C.Expr.rzero
  -- a primitive is the text of its tag, on the components of its arguments
  | τ, @Expr.call _ _ args _ f xs =>
    let comps : List (List C.Expr) :=
      (List.finRange args.length).map fun i =>
        (List.range (max 1 (args.get i).width)).map fun cc => expr c cc (xs i)
    if f.isLib then primC (tyOf τ) f.tag j comps
    else .tmpl (tyOf τ) ["numlean_not_a_library_primitive"] []
  | _, @Expr.dot _ _ _ sh a b =>
    -- NumLean's `unrolledSum`: no leading `0 +` up to 16 terms, a fold from `0` beyond
    let term (cc : Nat) : C.Expr := .bin .mul (expr c cc a) (expr c cc b)
    if sh.numel = 0 then C.Expr.rzero
    else if sh.numel ≤ 16 then (List.range (sh.numel - 1)).foldl (fun acc cc => .bin .add acc (term (cc + 1))) (term 0)
    else (List.range sh.numel).foldl (fun acc cc => .bin .add acc (term cc)) C.Expr.rzero

/-! ### Statements -/

/-- The name of a new temporary. -/
def fresh : StateM Nat String := fun n => (s!"t{n}", n + 1)

/-- The declarations `ds` and the statement `s`, as one block when there are declarations and `braces` is set
(their scope is then the statement). -/
def withDecls (braces : Bool) (ds : List C.Stmt) (s : C.Stmt) : C.Stmt :=
  if ds.isEmpty then s
  else if braces then .block (C.Stmt.seqOf (ds ++ [s]))
  else C.Stmt.seqOf (ds ++ [s])

/-- The expression is the array `name`, or its entry of a work item. -/
def isArrayBase (name : String) : C.Expr → Bool
  | .atom (.var n _) => n == name
  | .index (.atom (.var n _)) _ _ => n == name
  | _ => false

mutual

/-- Every read of the array `name` in the expression is a read of its component `cc`. -/
def readsOwn (name : String) (cc : Nat) : C.Expr → Bool
  | .atom (.var n _) => n != name
  | .atom _ => true
  | .un _ a => readsOwn name cc a
  | .bin _ a b => readsOwn name cc a && readsOwn name cc b
  | .call _ _ args => readsOwnList name cc args
  | .cond k a b => readsOwn name cc k && readsOwn name cc a && readsOwn name cc b
  | .index a i _ =>
    if isArrayBase name a then
      match i with
      | .atom (.litInt k _) => k == (cc : Int)
      | _ => false
    else readsOwn name cc a && readsOwn name cc i
  | .load a i _ => readsOwn name cc a && readsOwn name cc i
  | .cast _ a => readsOwn name cc a
  | .tmpl _ _ args => readsOwnList name cc args
  | .vload _ buf _ pos => readsOwn name cc buf && readsOwn name cc pos
  | .comp a _ => readsOwn name cc a

/-- `readsOwn` of every expression of a list. -/
def readsOwnList (name : String) (cc : Nat) : List C.Expr → Bool
  | [] => true
  | e :: es => readsOwn name cc e && readsOwnList name cc es

end

/-- The assignment of the components `comps` to the array local at the level `l`. All components are computed
before any is stored, because a component may read the others; when every component reads no other component of
the array than its own (an update entry by entry), each is stored as it is computed. -/
def assignArr (c : Cfg) (l : Nat) (ty : C.Ty) (comps : List C.Expr) : StateM Nat C.Stmt := do
  let (ds, rs) ← C.share comps
  let base := c.localVar l ty
  if rs.zipIdx.all (fun (r, cc) => readsOwn s!"v{l}" cc r) then
    pure (.block (C.Stmt.seqOf (ds ++ rs.zipIdx.map fun (r, cc) => .assign (.index base (nat cc) ty) r)))
  else
    let n0 ← get
    set (n0 + rs.length)
    let tmp (cc : Nat) : String := s!"t{n0 + cc}"
    pure (.block (C.Stmt.seqOf (ds ++
      (rs.zipIdx.map fun (r, cc) => .decl true .priv ty (tmp cc) [] (.expr r)) ++
      (List.range rs.length).map fun cc => .assign (.index base (nat cc) ty) (C.Expr.var (tmp cc) ty))))

/-- **The components of a store, loaded before any is stored**: the declarations of temporaries of the type `ty`, and the
components in terms of them. In the semantics the value of a store is computed, with all its components, before it is stored,
and the buffer may be one that the components load (a launch in place: the output is the storage of an input). A component
that reads no buffer (`C.Expr.reads`) stays as it is. -/
def bindLoads (ty : C.Ty) : List C.Expr → StateM Nat (List C.Stmt × List C.Expr)
  | [] => pure ([], [])
  | e :: es => do
    if e.reads then
      let t ← fresh
      let (ds, rs) ← bindLoads ty es
      pure (.decl true .priv ty t [] (.expr e) :: ds, C.Expr.var t ty :: rs)
    else
      let (ds, rs) ← bindLoads ty es
      pure (ds, e :: rs)

/-- The declaration of the local at the level `l` with the value of `e` (a C array for a small array). The
temporaries of shared subexpressions stay in the enclosing block. -/
def declLocal (c : Cfg) (l : Nat) {Γ : List Ty} : {τ : Ty} → Expr S Γ τ → StateM Nat C.Stmt
  | .arr sh, e => do
    let (ds, rs) ← C.share ((List.range sh.numel).map fun cc => expr c cc e)
    pure (withDecls false ds
      (.decl false .priv .real s!"v{l}" [max sh.numel 1] (.list (if sh.numel == 0 then [C.Expr.rzero] else rs))))
  | .iarr sh, e => do
    let (ds, rs) ← C.share ((List.range sh.numel).map fun cc => expr c cc e)
    pure (withDecls false ds
      (.decl false .priv .int s!"v{l}" [max sh.numel 1] (.list (if sh.numel == 0 then [C.Expr.int 0] else rs))))
  | τ, e => do
    let (ds, rs) ← C.share [expr c 0 e]
    pure (withDecls false ds (.decl false .priv (tyOf τ) s!"v{l}" [] (.expr (rs.headD default))))

/-- **The C statement of a statement of the kernel.** A declaration opens a block, so that its scope is the
IR's. The common subexpressions of the expressions of one statement are shared (`C.share`). The state is the
number of the next temporary. -/
def stmt (c : Cfg) : {Γ : List Ty} → Stmt S Γ → StateM Nat C.Stmt
  | _, .skip => pure .skip
  | _, .seq a b => do
    let a' ← stmt c a
    let b' ← stmt c b
    pure (.seq a' b')
  | Γ, @Stmt.assign _ _ τ v e =>
    let l := Γ.length - 1 - v.idx
    match τ with
    | .arr sh => assignArr c l .real ((List.range sh.numel).map fun cc => expr c cc e)
    | .iarr sh => assignArr c l .int ((List.range sh.numel).map fun cc => expr c cc e)
    | τ => do
      let (ds, rs) ← C.share [expr c 0 e]
      pure (withDecls true ds (.assign (c.localVar l (tyOf τ)) (rs.headD default)))
  | Γ, @Stmt.setComp _ _ _ sh v k e =>
    let l := Γ.length - 1 - v.idx
    let base := c.localVar l .real
    -- a component known when the kernel is built: a plain assignment, or nothing when it is outside the array
    match k.constInt? with
    | some n =>
      if 0 ≤ n ∧ n < sh.numel then do
        let (ds, rs) ← C.share [expr c 0 e]
        pure (withDecls true ds (.assign (.index base (nat n.toNat) .real) (rs.headD default)))
      else pure .skip
    | none => do
      let (ds, rs) ← C.share [expr c 0 k, expr c 0 e]
      let kc ← fresh
      let kx ← fresh
      let kcv := C.Expr.var kc .int
      pure (.block (C.Stmt.seqOf (ds ++
        [.decl true .priv .int kc [] (.expr (rs.headD default)),
         .decl true .priv .real kx [] (.expr (rs.getD 1 default)),
         .ite (.bin .and (.bin .le (C.Expr.int 0) kcv) (.bin .lt kcv (C.Expr.int sh.numel)))
           (.assign (.index base kcv .real) (C.Expr.var kx .real)) .skip])))
  | Γ, .letMut e rest => do
    let d ← declLocal c Γ.length e
    let r ← stmt c rest
    pure (.block (.seq d r))
  | _, .ite k t e =>
    -- a condition that its literals decide: only its branch
    match k.constBool? with
    | some true => stmt c t
    | some false => stmt c e
    | none => do
      let (ds, rs) ← C.share [expr c 0 k]
      let t' ← stmt c t
      let e' ← stmt c e
      pure (withDecls true ds (.ite (rs.headD default) t' e'))
  | Γ, .forRange lo hi body => do
    let l := Γ.length
    let (ds, rs) ← C.share [expr c 0 lo, expr c 0 hi]
    let b ← stmt c body
    -- the bounds are evaluated once; the loop variable is a local of the body, set at every iteration
    pure (.block (C.Stmt.seqOf (ds ++
      [.decl true .priv .int s!"lo{l}" [] (.expr (rs.headD default)),
       .decl true .priv .int s!"hi{l}" [] (.expr (rs.getD 1 default)),
       .loop .int s!"c{l}" (C.Expr.var s!"lo{l}" .int) (C.Expr.var s!"hi{l}" .int) 1
         (.seq (.decl false .priv .int s!"v{l}" [] (.expr (C.Expr.var s!"c{l}" .int))) b)])))
  | _, @Stmt.store _ _ τ b i e =>
    let (B, isShared) := c.outs b.idx
    let width : Option Nat := match τ with
      | .arr sh | .iarr sh => some sh.numel
      | _ => none
    -- an output is a buffer of reals: a store of another type to it does nothing
    let stored : Bool := isShared || (match τ with
      | .real | .arr _ => true
      | _ => false)
    if !stored then pure .skip
    else do
      let comps := match width with
        | some n => (List.range n).map fun cc => expr c cc e
        | none => [expr c 0 e]
      let (ds, rs) ← C.share (expr c 0 i :: comps)
      -- the index is computed once: a variable as it is, anything else in a temporary
      let (ds, wiv) ← (match rs.headD default with
        | .atom (.var n t) => pure (ds, C.Expr.var n t)
        | i' => do
          let wi ← fresh
          let ty : C.Ty := if i'.ty == .pdiff then .pdiff else .int
          pure (ds ++ [C.Stmt.decl true .priv ty wi [] (.expr i')], C.Expr.var wi ty) : StateM Nat _)
      let inside := C.Expr.bin .and (.bin .le (C.Expr.int 0) wiv) (.bin .lt wiv B.size)
      let body : C.Stmt ← (match width with
        | none =>
          let st := C.Stmt.store B.ptr wiv (rs.getD 1 default)
          pure (if c.tests then .ite inside st .skip else st)
        | some n => do
          -- the components loaded first, unless the output is one that no input shares (`Cfg.fresh`)
          let (ts, vals) ← if c.fresh && !isShared then pure ([], rs.drop 1) else bindLoads B.elem (rs.drop 1)
          if !c.tests then
            pure (C.Stmt.seqOf (ts ++ vals.zipIdx.map fun (r, cc) =>
              .store B.ptr (.bin .add (.bin .mul wiv (nat n)) (nat cc)) r))
          else if isShared then
            -- a shared array is tested by element
            pure (.ite inside (C.Stmt.seqOf (ts ++ vals.zipIdx.map fun (r, cc) =>
              .store B.ptr (.bin .add (.bin .mul wiv (nat n)) (nat cc)) r)) .skip)
          else
            -- an output is tested by scalar: the scalar `n i + cc` against the number of scalars
            pure (.ite (.bin .le (C.Expr.int 0) wiv) (C.Stmt.seqOf (ts ++ vals.zipIdx.map fun (r, cc) =>
              let pos := iadd (imul wiv (C.Expr.int n)) (C.Expr.int cc)
              .ite (.bin .and (.bin .le (C.Expr.int 0) pos) (.bin .lt pos B.size)) (.store B.ptr pos r) .skip)) .skip)
          : StateM Nat C.Stmt)
      pure (withDecls true ds body)

/-! ### The barriers of a work-group program -/

/-- The shared arrays read and stored since the last barrier. -/
structure Pend where
  rd : List Nat := []
  wr : List Nat := []
  deriving BEq

/-- The arrays pending on either side. -/
def Pend.join (p q : Pend) : Pend :=
  { rd := ((p.rd ++ q.rd).eraseDups.mergeSort (· ≤ ·)), wr := ((p.wr ++ q.wr).eraseDups.mergeSort (· ≤ ·)) }

/-- A barrier is needed before work items read `r` and store to `w`: they would store to an array that may still
be read, read one that may still be stored to, or store to one that is being stored to. -/
def Pend.conflict (p : Pend) (r w : List Nat) : Bool :=
  w.any (p.rd.contains ·) || r.any (p.wr.contains ·) || w.any (p.wr.contains ·)

/-- What is pending after work items read `r` and store to `w`, with the barrier that it may need first. -/
def Pend.after (p : Pend) (r w : List Nat) : Pend :=
  (if p.conflict r w then {} else p).join { rd := r, wr := w }

/-- The entry of a loop whose body turns the pending arrays `q` into `step q`: whether a barrier goes before the
loop, and an invariant of the loop (pending before the first iteration, and again after an iteration that starts
from it). A barrier before the loop is worth it when the arrays pending before the loop would otherwise force
barriers inside it. -/
def Pend.loopEntry (nl : Nat) (step : Pend → Pend) (p : Pend) : Bool × Pend :=
  let inv (p : Pend) : Pend := (List.range (2 * nl + 1)).foldl (fun q _ => q.join (step q)) (p.join {})
  if inv p == inv {} then (false, inv p) else (true, inv {})

variable {shared : List Ty}

/-- The shared arrays (by position) that an expression of a step reads. -/
def sharedLoads {d : Nat} {Γ : List Ty} {τ : Ty} (e : Expr (stepSig S shared d) Γ τ) : List Nat :=
  (e.loadBufs.filter (· < shared.length)).eraseDups

/-- The shared arrays pending after the program, when `p` is pending before it. -/
def progPend : {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → Pend → Pend
  | _, _, .skip, p => p
  | _, _, .seq a b, p => progPend b (progPend a p)
  | _, _, .step s, p => p.after s.sharedReads s.sharedStores
  | _, _, .letMut e rest, p => progPend rest (p.after (sharedLoads e) [])
  | _, _, .forRange _ _ body, p => (Pend.loopEntry shared.length (fun q => progPend body q) p).2

/-! ### Programs -/

/-- The loop of the group `for u<d> in [lo:hi]` around `body`, with the bounds evaluated once. -/
def groupLoop (uc : Cfg) (d : Nat) (lo hi : Expr (uniformSig S d) [] .int) (body : C.Stmt) : StateM Nat C.Stmt := do
  let (ds, rs) ← C.share [expr uc 0 lo, expr uc 0 hi]
  pure (.block (C.Stmt.seqOf (ds ++
    [.decl true .priv .int s!"ulo{d}" [] (.expr (rs.headD default)),
     .decl true .priv .int s!"uhi{d}" [] (.expr (rs.getD 1 default)),
     .loop .int s!"u{d}" (C.Expr.var s!"ulo{d}" .int) (C.Expr.var s!"uhi{d}" .int) 1 body])))

/-- **A program, sequentially**: the code of one group of `groupSize` work items. `wc d n` is the configuration of a
step inside `d` loops of the group with `n` private variables, `uc d` the one of a bound of a loop of the group.
With one work item, a step is its statement and a private variable is a local; otherwise a step is a loop over
the work items `p` and a private variable is an array indexed by `p`. -/
def progSeq (wc : Nat → Nat → Cfg) (uc : Nat → Cfg) (groupSize : Nat) :
    {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → StateM Nat C.Stmt
  | _, _, .skip => pure .skip
  | _, _, .seq a b => do
    let a' ← progSeq wc uc groupSize a
    let b' ← progSeq wc uc groupSize b
    pure (.seq a' b')
  | d, Γ, .step s => do
    let body ← stmt (wc d Γ.length) s
    pure (if groupSize == 1 then body else .loop .int "p" (C.Expr.int 0) (C.Expr.int groupSize) 1 body)
  | d, Γ, @Prog.letMut _ _ _ _ τ e rest => do
    let c := wc d Γ.length
    let l := Γ.length
    if groupSize == 1 then
      let dcl ← declLocal c l e
      let r ← progSeq wc uc groupSize rest
      pure (.block (.seq dcl r))
    else
      -- the new private variable: one entry per work item, each set to the value of `e` for that work item
      let width : Option Nat := match τ with
        | .arr sh | .iarr sh => some sh.numel
        | _ => none
      let ty := tyOf τ
      let comps := match width with
        | some n => (List.range n).map fun cc => expr c cc e
        | none => [expr c 0 e]
      let (ds, rs) ← C.share comps
      let entry := C.Expr.index (C.Expr.var s!"v{l}" ty) (C.Expr.var "p" .int) ty
      let sets := match width with
        | some _ => rs.zipIdx.map fun (r, cc) => C.Stmt.assign (.index entry (nat cc) ty) r
        | none => [C.Stmt.assign entry (rs.headD default)]
      let r ← progSeq wc uc groupSize rest
      pure (.block (C.Stmt.seqOf
        [.decl false .priv ty s!"v{l}" (groupSize :: (match width with | some n => [max n 1] | none => [])) .none,
         .loop .int "p" (C.Expr.int 0) (C.Expr.int groupSize) 1 (C.Stmt.seqOf (ds ++ sets)),
         r]))
  | d, _, .forRange lo hi body => do
    let b ← progSeq wc uc groupSize body
    groupLoop (uc d) d lo hi b

/-- **A program, as the code of one work item**, with the barriers: `pe` is what is pending before it
(`Codegen.Pend`). A private variable is a local of the work item. -/
def progSpmd (wc : Nat → Nat → Cfg) (uc : Nat → Cfg) :
    {d : Nat} → {Γ : List Ty} → Prog S shared d Γ → Pend → StateM Nat C.Stmt
  | _, _, .skip, _ => pure .skip
  | _, _, .seq a b, pe => do
    let a' ← progSpmd wc uc a pe
    let b' ← progSpmd wc uc b (progPend a pe)
    pure (.seq a' b')
  | d, Γ, .step s, pe => do
    let body ← stmt (wc d Γ.length) s
    pure (if pe.conflict s.sharedReads s.sharedStores then .seq .barrier body else body)
  | d, Γ, .letMut e rest, pe => do
    let r := sharedLoads e
    let dcl ← declLocal (wc d Γ.length) Γ.length e
    let rest' ← progSpmd wc uc rest (pe.after r [])
    let blk := C.Stmt.block (.seq dcl rest')
    pure (if pe.conflict r [] then .seq .barrier blk else blk)
  | d, _, .forRange lo hi body, pe => do
    let (bar, q) := Pend.loopEntry shared.length (fun q => progPend body q) pe
    let b ← progSpmd wc uc body q
    let loop ← groupLoop (uc d) d lo hi b
    pure (if bar then .seq .barrier loop else loop)

end Codegen

/-! ### Kernels -/

namespace Codegen

/-- The shared array `a` of `k`, in the address space `space`. -/
def sharedRef (k : Kernel) (space : C.Space) (a : Nat) : BufRef :=
  let n := k.sharedSizes.getD a 0
  { ptr := .var s!"s{a}" (tyOf (k.shared.getD a .real)), size := C.Expr.int n, space := space
    elem := tyOf (k.shared.getD a .real), dim := fun ax => C.Expr.int (if ax == 0 then n else 1) }

/-- The input buffer `i` of `k`. -/
def inputRef (k : Kernel) (istore : List (Nat × Bool)) (i : Nat) : BufRef :=
  let elem := bufElem (istore.getD i (4, true)) (k.sig.bufs.getD i .real)
  { ptr := .var (bufName i) elem, size := .var (sizeName i) .int, space := .global, elem := elem
    dim := fun ax => .var (dimName i ax) .int }

/-- The output `j` of `k`. -/
def outputRef (j : Nat) : BufRef :=
  { ptr := .var (outName j) .real, size := .var (outSizeName j) .int, space := .global, elem := .real
    dim := fun _ => C.Expr.int 1 }

/-- What is fixed for the whole of a kernel in one of its two copies. -/
structure KCfg where
  k : Kernel
  istore : List (Nat × Bool)
  tests : Bool
  vecLoad : Bool
  /-- Plain signed index arithmetic at `P` (`Cfg.pidx`). -/
  pidx : Bool := false
  /-- The address space of the shared arrays. -/
  space : C.Space
  grid : Option Nat
  /-- The local index of the work item. -/
  lid : C.Expr
  item : Option C.Expr
  /-- No output is the storage of an input (`Cfg.fresh`). -/
  fresh : Bool := false
  /-- The parameters of the kernel that are at least `1` wherever this copy runs (`Cfg.posParam`): computed when the code
  of a quotient or a remainder by a parameter asks for them. -/
  posParams : Thunk (List Nat) := .mk fun _ => []

/-- The configuration of a step inside `d` loops of the group, with `n` private variables: the parameters are the
local index, the counters `u<d-1>`, …, `u0` (the innermost first), then the kernel's; the buffers are the shared
arrays, then the kernel's. -/
def KCfg.step (K : KCfg) (d n : Nat) : Cfg :=
  let nl := K.k.shared.length
  { tests := K.tests, vecLoad := K.vecLoad, pidx := K.pidx, grid := K.grid, npriv := n, item := K.item, fresh := K.fresh
    param := fun i ty =>
      if i == 0 then K.lid else if i < 1 + d then .var s!"u{d - 1 - (i - 1)}" .int else .var (paramName (i - 1 - d)) ty
    posParam := fun i => 1 + d ≤ i && K.posParams.get.contains (i - 1 - d)
    bufs := fun a => if a < nl then sharedRef K.k K.space a else inputRef K.k K.istore (a - nl)
    outs := fun a => if a < nl then (sharedRef K.k K.space a, true) else (outputRef (a - nl), false) }

/-- The configuration of a bound of a loop of the group, inside `d` such loops: the counters and the kernel's
parameters; the kernel's buffers. -/
def KCfg.uniform (K : KCfg) (d : Nat) : Cfg :=
  { tests := K.tests, vecLoad := K.vecLoad, pidx := K.pidx, grid := K.grid
    param := fun i ty => if i < d then .var s!"u{d - 1 - i}" .int else .var (paramName (i - d)) ty
    posParam := fun i => d ≤ i && K.posParams.get.contains (i - d)
    bufs := fun a => inputRef K.k K.istore a
    outs := fun a => (outputRef a, false) }

/-- The locals that hold the parameters which are not passed as they are: a `bool` (passed as an `int`) and a
small array (passed as its components). -/
def paramLocals (k : Kernel) : List C.Stmt :=
  k.sig.params.zipIdx.filterMap fun (τ, i) =>
    match τ with
    | .bool =>
      some (.decl true .priv .bool (paramName i) []
        (.expr (.bin .ne (.var (paramArgName i none) .cint) (.atom (.litInt 0 .cint)))))
    | .arr sh =>
      some (.decl true .priv .real (paramName i) [max sh.numel 1]
        (.list (if sh.numel == 0 then [C.Expr.rzero]
          else (List.range sh.numel).map fun cc => .var (paramArgName i (some cc)) .real)))
    | .iarr sh =>
      some (.decl true .priv .int (paramName i) [max sh.numel 1]
        (.list (if sh.numel == 0 then [C.Expr.int 0]
          else (List.range sh.numel).map fun cc => .var (paramArgName i (some cc)) .int)))
    | _ => none

/-- The parameters of the generated function: the arguments of the launch (`Kernel.launchSig`). `noAlias`: the
outputs are buffers that nothing else points into. -/
def fnParams (k : Kernel) (istore : List (Nat × Bool)) (noAlias : Bool) : List C.Param :=
  (k.launchArgs istore).map fun a =>
    { ty := a.ty, name := a.name
      restrict := noAlias && (match a.role with
        | .output _ => true
        | _ => false) }

/-- The two copies of the code under the flag: without bounds tests when the flag is set, with them otherwise.
`copy = some tests`: that copy alone, and the flag is not read. -/
def underFlag (code : (tests : Bool) → C.Stmt) (copy : Option Bool := none) : C.Stmt :=
  match copy with
  | some tests => code tests
  | none => .ite (.bin .ne (.var flagName .cint) (.atom (.litInt 0 .cint))) (code false) (code true)

/-- The value of the flag `all_in` for a launch on the host in which every load and store is inside its buffer and **no output
is the storage of an input** (the phase `1` of the entry knows it, `Host.Jit.Entry.finish`; a device is passed `0` or `1`
only). The host code has a third copy for it when that differs (`Codegen.underFlagHost`): the components of a store of a
small array to an output are stored as they are computed, not loaded first (`Cfg.fresh`). -/
def flagOwn : Nat := 2

/-- The two copies of the code under the flag on the host, and a third for `all_in = flagOwn` when `own` is set: `code tests
fresh`, without bounds tests when the flag is set, with them otherwise; the copy for `flagOwn` with `fresh`. -/
def underFlagHost (code : (tests fresh : Bool) → C.Stmt) (own : Bool) : C.Stmt :=
  let flag : C.Expr := .var flagName .cint
  if own then
    .ite (.bin .ne flag (.atom (.litInt 0 .cint)))
      (.ite (.bin .eq flag (.atom (.litInt flagOwn .cint))) (code false true) (code false false)) (code true false)
  else .ite (.bin .ne flag (.atom (.litInt 0 .cint))) (code false false) (code true false)

/-- The code of one group on the host and the number of its temporaries: its shared arrays (zero), the local indices of
its work items (the first private variables: the variable at the level `l` is the index along the axis `r - 1 - l`), then
its program. `fresh`: no output is the storage of an input (`Cfg.fresh`). `posParams`: `Kernel.positiveParams k`, which the
copy without bounds tests divides by with C's operators; the caller makes one `Thunk` for all copies, because the bounds
analysis takes longer than the lowering (it changes no temporary). -/
def hostGroupTemps (k : Kernel) (istore : List (Nat × Bool)) (tests : Bool) (fresh : Bool := false)
    (posParams : Thunk (List Nat) := .mk fun _ => []) : C.Stmt × Nat :=
  let r := k.groupAxes.length
  let single := k.groupSize == 1
  let p := C.Expr.var "p" .int
  let K : KCfg :=
    { k := k, istore := istore, tests := tests, vecLoad := false, pidx := !tests, space := .priv, grid := gridRank k
      lid := if single then C.Expr.int 0 else p, item := if single then none else some p, fresh := fresh
      posParams := posParams }
  let sharedDecls := k.shared.zipIdx.map fun (τ, a) =>
    C.Stmt.decl false .priv (tyOf τ) s!"s{a}" [max (k.sharedSizes.getD a 0 * τ.width) 1] .zero
  let lidx := (List.range r).flatMap fun l =>
    let j := r - 1 - l
    if single then [C.Stmt.decl false .priv .int s!"v{l}" [] (.expr (C.Expr.int 0))]
    else
      [C.Stmt.decl false .priv .int s!"v{l}" [k.groupSize] .none,
       .loop .int "p" (C.Expr.int 0) (C.Expr.int k.groupSize) 1
         (.assign (.index (.var s!"v{l}" .int) p .int)
           (.bin .mod (.bin .div p (C.Expr.int (max (axesSize (k.groupAxes.drop (j + 1))) 1)))
             (C.Expr.int (max (k.groupAxes.getD j 1) 1))))]
  let (prog, temps) := (progSeq K.step K.uniform k.groupSize k.body).run 0
  (C.Stmt.seqOf (sharedDecls ++ lidx ++ [prog]), temps)

/-- The code of one group on the host (`hostGroupTemps`). -/
def hostGroup (k : Kernel) (istore : List (Nat × Bool)) (posParams : Thunk (List Nat)) (tests : Bool)
    (fresh : Bool := false) : C.Stmt :=
  (hostGroupTemps k istore tests fresh posParams).1

/-- The copy of the host code for `all_in = flagOwn` differs from the one for `all_in = 1`: some store of a small array to
an output has a component that loads, so that the copy for `1` loads it into a temporary first (`bindLoads`) and the copy
for `flagOwn` does not, and has fewer temporaries. -/
def ownCopy (k : Kernel) (istore : List (Nat × Bool)) : Bool :=
  (hostGroupTemps k istore false true).2 != (hostGroupTemps k istore false false).2

end Codegen

/-- **The kernel as a sequential C function** (see the module documentation): the groups of the launch one after
the other in row-major order, twice under the flag. Its arguments are those of `Kernel.launchSig k istore`.
`noAlias`: the outputs are declared `restrict` (not for a launch that stores into a buffer it reads).
`conds`: the conditions of the kernel, asked only when it divides by a parameter. -/
def Kernel.lowerHost (k : Kernel) (istore : List (Nat × Bool) := []) (noAlias : Bool := false)
    (conds : Thunk k.GuardedConds := .mk fun _ => k.guardedConds) : C.Fn :=
  let posParams : Thunk (List Nat) := .mk fun _ => conds.get.positiveParams
  let nest (tests fresh : Bool) : C.Stmt :=
    let group := Codegen.hostGroup k istore posParams tests fresh
    match Codegen.gridRank k with
    | some r =>
      -- nested loops over the axes of the grid: no index is recovered from `gid` by a division
      let gidDecl := C.Stmt.decl true .priv .int "gid" []
        (.expr (Codegen.rowMajor r (fun a => .var s!"g{a}" .int) Codegen.gdim))
      (List.range r).foldr
        (fun a body => .loop .int s!"g{a}" (C.Expr.int 0) (Codegen.gdim a) 1 body) (.seq gidDecl group)
    | none => .loop .int "gid" (C.Expr.int 0) (.var Codegen.groupsName .int) 1 group
  { name := Codegen.fnName
    params := Codegen.fnParams k istore noAlias
    body := C.Stmt.seqOf (Codegen.paramLocals k ++ [Codegen.underFlagHost nest (Codegen.ownCopy k istore)]) }

/-- **The kernel as the code of one work item** of a device (see the module documentation), twice under the
flag. Its arguments are those of `Kernel.launchSig k istore`, and it must be launched as that signature says
(`LaunchSig.deviceRank`, `deviceGrid`, `wgSize`). `copy = some tests`: one copy of the code alone, with or
without bounds tests, which does not read the flag (`Kernel.lowerDevice` gives it its name). -/
def Kernel.lowerSpmd (k : Kernel) (istore : List (Nat × Bool) := []) (copy : Option Bool := none) : C.Fn :=
  let D := Codegen.deviceRank k
  let dgrid := Codegen.deviceGrid k
  let r := k.groupAxes.length
  let I (e : C.Expr) : C.Expr := .cast .int e
  let dev (h : C.Helper) (d : Nat) : C.Expr := I (.call h .uns [Codegen.nat d])
  let g (a : Nat) : C.Expr := .var s!"g{a}" .int
  let prog (lid : C.Expr) (tests : Bool) : C.Stmt :=
    let K : Codegen.KCfg :=
      { k := k, istore := istore, tests := tests, vecLoad := true, space := .wgroup
        grid := if dgrid then some D else none, lid := lid, item := none }
    ((Codegen.progSpmd K.step K.uniform k.body {}).run 0).1
  if Codegen.elementwise k then
    -- one work item per group, in work-groups of any size: the position is the global one, and the work items
    -- beyond the grid (the global size may be rounded up) do nothing
    let pos : List C.Stmt :=
      if dgrid then
        (List.range D).map (fun a => C.Stmt.decl true .priv .int s!"g{a}" [] (.expr (dev .globalId (D - 1 - a)))) ++
        [.ite ((List.range D).foldl (fun acc a =>
            let t := C.Expr.bin .le (Codegen.gdim a) (g a)
            if a == 0 then t else .bin .or acc t) (.atom (.litBool false))) .ret .skip,
         .decl true .priv .int "gid" [] (.expr (Codegen.rowMajor D g Codegen.gdim))]
      else
        [.decl true .priv .int "gid" [] (.expr (dev .globalId 0)),
         .ite (.bin .le (.var Codegen.groupsName .int) (.var "gid" .int)) .ret .skip]
    { name := Codegen.fnName
      params := Codegen.fnParams k istore false
      body := C.Stmt.seqOf (pos ++ Codegen.paramLocals k ++ [Codegen.underFlag (prog (C.Expr.int 0)) copy]) }
  else
    -- the axis `a` of the group, and of the grid of groups, is the device dimension `D - 1 - a`
    let ext (a : Nat) : Nat := k.groupAxes.getD a 1
    let lidAt (a : Nat) : C.Expr := .call .localId .int [Codegen.nat (D - 1 - a), Codegen.nat (ext a - 1)]
    let pos : List C.Stmt :=
      [.decl true .priv .int "lid" [] (.expr (Codegen.rowMajor r lidAt (fun a => C.Expr.int (ext a)))),
       .decl true .priv .int "gid" []
         (.expr (Codegen.rowMajor D (fun a => dev .groupId (D - 1 - a)) (fun a => dev .numGroups (D - 1 - a))))] ++
      (if dgrid then (List.range D).map fun a =>
        C.Stmt.decl true .priv .int s!"g{a}" [] (.expr (dev .groupId (D - 1 - a))) else []) ++
      -- the local indices are the first private variables: the variable at the level `l` is the axis `r - 1 - l`
      (List.range r).map fun l => C.Stmt.decl false .priv .int s!"v{l}" [] (.expr (lidAt (r - 1 - l)))
    let lid := C.Expr.var "lid" .int
    -- a shared array: its scalars are zeroed by the work items in turn
    let sharedDecls := k.shared.zipIdx.flatMap fun (τ, a) =>
      let n := k.sharedSizes.getD a 0 * τ.width
      let elem := Codegen.tyOf τ
      [C.Stmt.decl false .wgroup elem s!"s{a}" [max n 1] .none (aligned := true),
       .loop .int "z" lid (C.Expr.int n) (max k.groupSize 1)
         (.store (.var s!"s{a}" elem) (.var "z" .int) (.atom (.litInt 0 elem)))]
    { name := Codegen.fnName
      params := Codegen.fnParams k istore false
      wgSize := some ((List.range 3).map fun d => if d < r then ext (r - 1 - d) else 1)
      body := C.Stmt.seqOf (pos ++ Codegen.paramLocals k ++ sharedDecls ++
        (if k.shared.isEmpty then [] else [.barrier]) ++ [Codegen.underFlag (prog lid) copy]) }

/-- **The kernels of the device text**, in the order they are printed (see `Kernel.launchSig`,
`LaunchSig.deviceEntry`). A kernel without shared arrays: the one kernel `kmain` of `Kernel.lowerSpmd`, twice
under the flag. A kernel with shared arrays, whose code has barriers: `kmain`, the copy with bounds tests, and
`kmain_in`, the copy without, with the same arguments; the flag is an argument of both and neither reads it. -/
def Kernel.lowerDevice (k : Kernel) (istore : List (Nat × Bool) := []) : List C.Fn :=
  if Codegen.twoEntries k then
    [k.lowerSpmd istore (some true), { k.lowerSpmd istore (some false) with name := Codegen.fnNameIn }]
  else [k.lowerSpmd istore]

/-- The issue of a kernel with a step that fails `Prog.stepsOK`. -/
def Kernel.stepIssue : String :=
  "a step that reads a shared array it stores to (other than each work item its own entry `[lid]`, before it stores there): " ++
    "load into a private variable, syncgroup, then store"

/-- **What the kernel uses for which the generated code is not known to compute what the semantics does**, each once; empty
for a kernel that can be compiled. `device`: for `Kernel.lowerSpmd` (a device has at most three dimensions). -/
def Kernel.codegenIssues (k : Kernel) (device : Bool := false) : List String :=
  ((if k.body.stepsOK then [] else [Kernel.stepIssue]) ++
    (if k.shared.any (fun τ => match τ with | .bool => true | _ => false) then ["a shared array of bool"] else []) ++
    (if k.sig.bufs.any (fun τ => match τ with | .bool | .iarr _ => true | _ => false) then
      ["a buffer of bool or of small arrays of integers"] else []) ++
    (if k.sig.outs.any (fun τ => match τ with | .real | .arr _ => false | _ => true) then
      ["an output that is not of reals or of small arrays of reals (its stores do nothing)"] else []) ++
    (if device && k.groupAxes.length > 3 then ["a work-group with more than three axes"] else []) ++
    (k.body.userPrims.eraseDups.map fun n =>
      s!"a call of the primitive `{n}`, which is not one of NumLean's library (`LibOp`): no backend prints it")).eraseDups

end NumLean.KernelLang
