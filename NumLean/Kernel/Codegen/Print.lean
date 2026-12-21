/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Codegen.Dialect
public import NumLean.Kernel.Codegen.Range
public import NumLean.Scalar.Float32
public import NumLean.Scalar.Float64

/-!
# The printer: C tree to text, and the entry points of the code generator

`C.Fn.print d p w f` is the text of the function `f` in the dialect `d`, at the precision `p` and with the
integers `w`. It only builds a string.

**The entry points:**

* `Kernel.toOpenCL k p w`: the whole OpenCL C source of the kernel: the prelude of the dialect and the kernel
  `kmain`, the code of one work item (`Kernel.lowerDevice`: for a kernel with shared arrays two kernels, `kmain`
  and `kmain_in`, of which a driver launches `LaunchSig.deviceEntry`);
* `Kernel.toHostCFn k p w`: the kernel as one GNU C function `static void kmain(…)`, sequential
  (`Kernel.lowerHost`), with nothing before it;
* `Kernel.toHostC k p w`: the body of that function alone, a block `{ … }`: this is the text for the inline
  `extern` of a Lean function, as `({ <bindings of the arguments> <the block> <the result> })`. It reads its
  arguments by their names;
* `Kernel.toHostCRange k p w`: the same block for the groups of a range (`Kernel.lowerHostRange`), the body of
  a parallel launch.

The arguments, their names, order and types are `Kernel.launchSig k istore` (`Codegen/Sig.lean`) in every case;
`LaunchSig.proto` prints the C declaration of an argument for a dialect. `istore` is the storage of the buffers
of integers (`Ins.istore`), which the text depends on.

The text must be compiled with contraction of floating-point expressions off (`-ffp-contract=off`; the OpenCL
prelude has the pragma). What it computes, and what is trusted, is in the module documentation of
`Codegen/Lower.lean`.

Printing conventions: a real literal is the exact hexadecimal constant of the model's value at the precision
(`litNatVal`, `litSciVal` at `Float32`/`Float64`); an integer literal is `(I)n`; every binary operation,
conditional and negation is in parentheses; the types `real`, `int`, `uns`, `pdiff` of the tree are the names `T`,
`I`, `U`, `P`, which the prelude (OpenCL) or the first lines of the body (host) define. There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang

/-- What a text is printed for: the dialect, the precision and the integer width. -/
structure PrintCfg where
  d : Dialect
  prec : Prec
  w : IntW

namespace PrintCfg

/-- The name of a type. `raw`: by the machine names of the dialect, where `T`, `I`, `U` are not defined (the
declaration of the function in a dialect without a prelude). -/
def ty (x : PrintCfg) (raw : Bool := false) : C.Ty → String
  | .real => if raw then x.d.real x.prec else "T"
  | .int => if raw then x.d.sint (x.w == .i64) else "I"
  | .uns => if raw then x.d.uint (x.w == .i64) else "U"
  | .pdiff => if raw then x.d.pdiff (x.w == .i64) else "P"
  | .sint b => x.d.sint b
  | .uint b => if raw then x.d.uint b else if b then "ulong" else "uint"
  | .bool => x.d.bool
  | .cint => "int"
  | .rvec n => x.d.rvec x.prec n
  | .ptr space const elem => s!"{x.d.space space}{if const then "const " else ""}{x.ty raw elem}*"

/-- A real constant: the exact hexadecimal constant of the value at the precision. -/
def real (x : PrintCfg) (lit32 : Float32) (lit64 : Float64) : String :=
  let s := match x.prec with
    | .f32 => NumLean.Float32.toCHexLiteral lit32
    | .f64 => NumLean.Float64.toCHexLiteral lit64
  (s.replace "INFINITY" (x.d.inf x.prec)).replace "NAN" (x.d.nan x.prec)

/-- An atom. `tight`: in a position that takes a primary expression only. -/
def atom (x : PrintCfg) (tight : Bool) : C.Atom → String
  | .var name _ => name
  | .litNat n => x.real (litNatVal n) (litNatVal n)
  | .litSci m s e => x.real (litSciVal m s e) (litSciVal m s e)
  | .litInt n .cint => if n < 0 then s!"({n})" else toString n
  | .litInt n t =>
    let v :=
      if n == -(2 ^ 63 : Int) then "(-9223372036854775807L - 1L)"
      else if n < 0 then s!"({n})" else toString n
    if tight then s!"(({x.ty false t}){v})" else s!"({x.ty false t}){v}"
  | .litBool b => if b then x.d.litTrue else x.d.litFalse

end PrintCfg

namespace C

/-- The text of a helper or of a primitive: the pieces with the printed arguments in place. -/
def splice (pieces : List Dialect.Piece) (args : List String) : String :=
  String.join (pieces.map fun
    | .text s => s
    | .arg i => args.getD i "")

/-- The texts `texts[0], texts[1], …` with `args[i]` between `texts[i]` and `texts[i + 1]`. -/
def interleave : List String → List String → String
  | [], _ => ""
  | [t], _ => t
  | t :: ts, [] => t ++ interleave ts []
  | t :: ts, a :: as => t ++ a ++ interleave ts as

mutual

/-- **The text of an expression.** `lvl` is the position: `0` where any expression can stand without parentheses
(an initial value, an argument, an index), `1` as an operand of an operator, `2` where only a primary
expression can stand (before `[…]`). -/
def Expr.print (x : PrintCfg) (lvl : Nat) : Expr → String
  | .atom a => x.atom (lvl ≥ 2) a
  | .un op a =>
    s!"({match op with | .neg => "-" | .not => "!"}{a.print x 1})"
  | .bin op a b =>
    let s := s!"{a.print x 1} {op.sym} {b.print x 1}"
    if lvl == 0 then s else s!"({s})"
  | .call f _ args => splice (x.d.helper x.prec f args.length) (printList x args)
  | .cond c a b =>
    let s := s!"{c.print x 1} ? {a.print x 1} : {b.print x 1}"
    if lvl == 0 then s else s!"({s})"
  | .index a i _ => s!"{a.print x 2}[{i.print x 0}]"
  | .load a i _ => s!"{a.print x 2}[{i.print x 0}]"
  | .cast t a =>
    let s := s!"({x.ty false t}){a.print x 1}"
    if lvl ≥ 2 then s!"({s})" else s
  -- the arguments of a verbatim text stand as operands: the text has its own parentheses
  | .tmpl _ texts args => interleave texts (printOperands x args)
  | .vload space buf n pos =>
    s!"(*({x.d.space space}const {x.d.rvec x.prec n}*)({buf.print x 1} + {pos.print x 1}))"
  | .comp a j => s!"{a.print x 2}.s{String.ofList (Nat.toDigits 16 j)}"

/-- The texts of the arguments of a call. -/
def printList (x : PrintCfg) : List Expr → List String
  | [] => []
  | e :: es => e.print x 0 :: printList x es

/-- The texts of expressions that stand as operands. -/
def printOperands (x : PrintCfg) : List Expr → List String
  | [] => []
  | e :: es => e.print x 1 :: printOperands x es

end

/-- The indentation of the level `n`. -/
def indent (n : Nat) : String := String.ofList (List.replicate (4 * n) ' ')

/-- The statement is empty. -/
def Stmt.isSkip : Stmt → Bool
  | .skip => true
  | .seq a b => a.isSkip && b.isSkip
  | _ => false

/-- **The text of a statement**, one statement per line at the indentation `ind`. -/
def Stmt.print (x : PrintCfg) (ind : Nat) : Stmt → String
  | .skip => ""
  | .seq a b => a.print x ind ++ b.print x ind
  | .decl const space ty name dims init aligned =>
    let ds := String.join (dims.map fun n => s!"[{n}]")
    let i := match init with
      | .none => ""
      | .expr e => s!" = {e.print x 0}"
      | .list es => s!" = \{ {", ".intercalate (printList x es)} }"
      | .zero => " = { 0 }"
    s!"{indent ind}{x.d.space space}{if const then "const " else ""}{x.ty false ty} {name}{ds}" ++
      s!"{if aligned then x.d.aligned else ""}{i};\n"
  | .assign lhs rhs => s!"{indent ind}{lhs.print x 2} = {rhs.print x 0};\n"
  | .store buf i v => s!"{indent ind}{buf.print x 2}[{i.print x 0}] = {v.print x 0};\n"
  | .ite c t e =>
    s!"{indent ind}if ({c.print x 0}) \{\n" ++ t.print x (ind + 1) ++
      (if e.isSkip then "" else s!"{indent ind}} else \{\n" ++ e.print x (ind + 1)) ++ s!"{indent ind}}\n"
  | .loop ty v lo hi step body =>
    let inc := if step == 1 then s!"{v}++" else s!"{v} += {step}"
    s!"{indent ind}for ({x.ty false ty} {v} = {lo.print x 0}; {v} < {hi.print x 1}; {inc}) \{\n" ++
      body.print x (ind + 1) ++ s!"{indent ind}}\n"
  | .block body => s!"{indent ind}\{\n" ++ body.print x (ind + 1) ++ s!"{indent ind}}\n"
  | .barrier => if x.d.barrier.isEmpty then "" else s!"{indent ind}{x.d.barrier}\n"
  | .ret => s!"{indent ind}return;\n"

/-- The declaration of a parameter. -/
def Param.print (x : PrintCfg) (p : Param) : String :=
  s!"{x.ty (!x.d.hasPrelude) p.ty}{if p.restrict then x.d.restrict else ""} {p.name}"

/-- **The body of a function as a block** `{ … }`: it starts with the pragmas of the dialect (`Dialect.bodyPragmas`:
on the host, the floating-point semantics of the text under the flags they cover), then, in a dialect without a
prelude, the definitions of the type names, then the checks of the dialect (`Dialect.guards`: on the host, the
refusal of the flags the pragmas do not cover, `Dialect.hostGuards`). -/
def Fn.printBody (x : PrintCfg) (f : Fn) : String :=
  "{\n" ++ String.join ((x.d.bodyPragmas ++ x.d.typedefs x.prec x.w ++ x.d.guards).map fun l => s!"{indent 1}{l}\n") ++
    f.body.print x 1 ++ "}\n"

/-- The head of a function: the qualifiers, the result type, the name and the parameters. -/
def Fn.printHead (x : PrintCfg) (f : Fn) : String :=
  s!"{x.d.fnHead f.wgSize} {f.name}({", ".intercalate (f.params.map (·.print x))})"

/-- The text of a function without the prelude of the dialect: the head and the body. -/
def Fn.printFn (x : PrintCfg) (f : Fn) : String := f.printHead x ++ " " ++ f.printBody x

/-- **The text of a function**: the prelude of the dialect, the head and the body. -/
def Fn.print (d : Dialect) (p : Prec) (w : IntW) (f : Fn) : String :=
  d.prelude p w ++ f.printFn { d := d, prec := p, w := w }

end C

/-- The C declaration of every argument of a launch in the dialect `d`, in order: `const double* b0`,
`__INT64_TYPE__ n0`, …. -/
def LaunchSig.proto (s : LaunchSig) (d : Dialect) (p : Prec) (w : IntW) : List String :=
  s.args.map fun a => C.Param.print { d := d, prec := p, w := w } { ty := a.ty, name := a.name }

/-- **The whole OpenCL C source of the kernel** at the precision `p` with the integers `w`: the prelude and the
kernels of `Kernel.lowerDevice`, with the arguments of `Kernel.launchSig k istore`: the kernel `kmain`, and for a
kernel with shared arrays also `kmain_in` (the kernel to launch is `LaunchSig.deviceEntry`). It must be launched
as that signature says. -/
def Kernel.toOpenCL (k : Kernel) (p : Prec) (w : IntW) (istore : List (Nat × Bool) := []) : String :=
  Dialect.openCL.prelude p w ++
    "\n".intercalate ((k.lowerDevice istore).map (·.printFn { d := .openCL, prec := p, w := w }))

/-- **The kernel as one GNU C function** `static void kmain(…)` at the precision `p` with the integers `w`,
with the arguments of `Kernel.launchSig k istore`. It runs the launch sequentially. `noAlias`: the outputs are
`restrict` (not for a launch that stores into a buffer it reads). -/
def Kernel.toHostCFn (k : Kernel) (p : Prec) (w : IntW) (istore : List (Nat × Bool) := [])
    (noAlias : Bool := false) : String :=
  (k.lowerHost istore noAlias).print .hostC p w

/-- **The kernel as a block of GNU C** `{ … }` at the precision `p` with the integers `w`: the body of
`Kernel.toHostCFn`, for the statement expression of an inline `extern`. It has no preprocessor line and calls no
function but built-ins of the compiler. It reads the arguments of `Kernel.launchSig k istore` by their names, at
the types of `LaunchSig.proto`, and stores into the outputs. `conds`: as for `Kernel.lowerHost`. -/
def Kernel.toHostC (k : Kernel) (p : Prec) (w : IntW) (istore : List (Nat × Bool) := [])
    (conds : Thunk k.GuardedConds := .mk fun _ => k.guardedConds) : String :=
  (k.lowerHost istore (conds := conds)).printBody { d := .hostC, prec := p, w := w }

/-- **The groups `hk_lo, …, hk_hi - 1` of the kernel as a block of GNU C** (`Kernel.lowerHostRange`): the body of a
range of a parallel launch, as `Kernel.toHostC` is the body of the whole launch. It reads the arguments of
`Kernel.launchSig k istore` by their names and the `size_t` variables `hk_lo`, `hk_hi`. `conds`: as for
`Kernel.lowerHostRange`. -/
def Kernel.toHostCRange (k : Kernel) (p : Prec) (w : IntW) (istore : List (Nat × Bool) := [])
    (conds : Thunk k.GuardedConds := .mk fun _ => k.guardedConds) : String :=
  (k.lowerHostRange istore conds).printBody { d := .hostC, prec := p, w := w }

end NumLean.KernelLang
