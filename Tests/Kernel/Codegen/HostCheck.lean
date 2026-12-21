/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Lean
public import NumLean
public meta import NumLean
public import NumLean.Kernel.Codegen.Print
public meta import NumLean.Kernel.Codegen.Print
public import Tests.Kernel.Codegen.Kernels
public meta import Tests.Kernel.Codegen.Kernels
public import Tests.Kernel.Lib.Examples.Blas
public meta import Tests.Kernel.Lib.Examples.Blas
public import Tests.Kernel.Lib.Examples.Update
public meta import Tests.Kernel.Lib.Examples.Update
public import Tests.Kernel.Lib.Examples.Gemm
public meta import Tests.Kernel.Lib.Examples.Gemm

/-!
# The compiled check of the host dialect

For every launch of the list `launches`, at `Float64` and `Float32` and with 64-bit and 32-bit integers:

1. the kernel is printed as a block of GNU C (`Kernel.toHostC`) and put, as a statement expression
   `({ … })`, into a function declared from `LaunchSig.proto`: the way a driver splices it into an inline
   `extern`;
2. a C program is written around it: the inputs of the launch as arrays (reals by their bit patterns), the call
   of `kmain` **built from `Kernel.launchSig`** (every argument by its role), and a loop that prints the bits of
   the output; once with the flag `all_in = 0` (the code with the bounds tests) and, for a launch whose loads and
   stores are all inside, once with `all_in = 1` (the code without them) and, when the output is not the storage of an
   input, once with `all_in = 2` (`Codegen.flagOwn`: the components of an element stored as they are computed);
3. the program is compiled with `cc -O2 -ffp-contract=off -mfma` and run (and, when the compiler has them, again
   with the address and undefined-behaviour sanitizers, which catch a read outside a buffer, and, with `clang`,
   with the flags whose transformations the pragmas of the text undo, `-fno-honor-nans`, `-fassociative-math`,
   `-fno-signed-zeros`, `-freciprocal-math`, and with `-fveclib=libmvec -fno-math-errno`, under which clang calls a
   vector library for the elementary functions that it finds in a loop);
4. the printed bits are compared with the interpreter, `Kernel.evalTensor`, **bit for bit** (two NaNs count as
   equal whatever their payloads: the order of the operands of a commutative operation, which decides the payload
   on x86, is the C compiler's).

5. **the flags that change the meaning of the text and that the pragmas do not cover are refused**
   (`Dialect.hostGuards`, finding `config/*` of NumLeanNativeFalse; `refusals`): with `clang` and with GCC,
   `-ffast-math` and `-ffinite-math-only` stop the compilation with NumLean's message, and `-ffp-contract=fast`
   (GCC's default), `-fno-signed-zeros` (GCC), `-funsafe-math-optimizations` and `-ffast-math -fno-finite-math-only` stop the program at the
   first call, before the kernel runs;

6. **the parallel variants** of the launches whose groups are independent (`par := true`; among them the tiles of
   the matrix product of the library, `gemmTileC`, `gemmTileCP` on grids of two and three axes, and `gemmPackB`): the
   body of a range of groups (`Host.bodyText`) as a C function and a launch on the pool (`poolText`),
   compiled with the pool (`c/numlean_par.c`) by every compiler above and by `clang` with ThreadSanitizer (no report
   allowed), run with the team words `parTeams`: every run gives the interpreter's bits;

7. when `clang` is there, the OpenCL text of the same kernel (`Kernel.toOpenCL`) is given to its OpenCL C front
   end (`clang -x cl -fsyntax-only`): the text is well-formed and well-typed OpenCL C. It is **not run**: no
   device is assumed here.

Everything of the C program is derived from the values the interpreter is given (`Ins`, `Env`, the initial
contents), so the two sides cannot be handed different launches.

**This file needs a C compiler, so it is not imported by `Tests.lean` and must not be.** Run it with

```
Tests/Kernel/Codegen/host-check.sh
```

(from anywhere in the repository), which elaborates this file: the check runs in `#eval main` below and fails the
build of this module on any difference. `NUMLEAN_HOSTCHECK_ONLY=a,b Tests/Kernel/Codegen/host-check.sh` checks only the
launches whose names contain `a` or `b` (the whole check takes longer than ten minutes on a loaded machine).

`checkTwins` does the same for the C of the elementary functions of compiled Lean code
(`NumLean/Scalar/Internal/ElementaryCalls.lean`): its text is taken from the environment, for four neighbouring calls and for a
loop, and compared with the function that core's `extern` names, called through a `volatile` pointer.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Codegen.HostCheck

open NumLean.KernelLang NumLean NumLean.Tensor
open NumLean.Tests.KernelLang.Examples

/-- A precision of the check: its C type, and the bits and the exact C constant of a scalar. -/
structure PrecOps (R : Type) where
  prec : Prec
  cty : String
  bitsTy : String
  lit : R → String
  bits : R → UInt64
  ofFloat : Float → R
  /-- The bits are a NaN. -/
  isNaN : UInt64 → Bool

/-- `Float64`: C's `double`. -/
def p64 : PrecOps Float64 where
  prec := .f64
  cty := "double"
  bitsTy := "uint64_t"
  lit := NumLean.Float64.toCHexLiteral
  bits x := x.toBits
  ofFloat x := x
  isNaN u := (u &&& 0x7ff0000000000000) == 0x7ff0000000000000 && (u &&& 0x000fffffffffffff) != 0

/-- `Float32`: C's `float`. -/
def p32 : PrecOps Float32 where
  prec := .f32
  cty := "float"
  bitsTy := "uint32_t"
  lit := NumLean.Float32.toCHexLiteral
  bits x := x.toBits.toUInt64
  ofFloat x := x.toFloat32
  isNaN u := (u &&& 0x7f800000) == 0x7f800000 && (u &&& 0x007fffff) != 0

/-- An array of the C program: its element type, its values as C constants (bit patterns of the type `bitsTy`
when that is given), its number of elements and the extents of its axes. -/
structure CArr where
  cty : String
  vals : List String
  bitsTy : Option String := none
  elems : Nat
  dims : List Nat
  deriving Inhabited

/-- The number as a hexadecimal C constant. -/
def hex (n : Nat) : String := "0x" ++ String.ofList (Nat.toDigits 16 n) ++ "ull"

/-- The C statements that declare the array `name` with its values. -/
def CArr.decl (a : CArr) (name : String) : String :=
  let n := max a.vals.length 1
  let init := if a.vals.isEmpty then "0" else ", ".intercalate a.vals
  match a.bitsTy with
  | some bt =>
    s!"    static const {bt} {name}_bits[{n}] = \{ {init} };\n    {a.cty} {name}[{n}];\n" ++
      s!"    memcpy({name}, {name}_bits, sizeof({name}));\n"
  | none => s!"    {a.cty} {name}[{n}] = \{ {init} };\n"

section

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- The C type of the storage of a buffer of integers. -/
def storeCTy : Nat × Bool → String
  | (4, true) => "int32_t"
  | (4, false) => "uint32_t"
  | (_, true) => "int64_t"
  | (_, false) => "uint64_t"

/-- An input of a launch as an array of the C program: the elements the kernel reads. -/
def cArrOf (X : PrecOps R) : {τ : Ty} → AnyBuf R τ → CArr
  | .real, b =>
    { cty := X.cty, bitsTy := some X.bitsTy, elems := b.size, dims := b.dims
      vals := (List.range b.size).map fun j => hex (X.bits (b.view.get j)).toNat }
  | .arr s, b =>
    { cty := X.cty, bitsTy := some X.bitsTy, elems := b.size, dims := b.dims
      vals := (List.range b.size).flatMap fun j =>
        (List.finRange s.numel).map fun c => hex (X.bits (SmallTensor.getFlat (b.view.get j) c)).toNat }
  | .int, b =>
    { cty := storeCTy ((b.store?.map IntStore.kind).getD (4, true)), elems := b.size, dims := b.dims
      vals := (List.range b.size).map fun j => s!"({(b.view.get j : Int)})" }
  | .uint false, b =>
    { cty := "uint32_t", elems := b.size, dims := b.dims
      vals := (List.range b.size).map fun j => s!"{(b.view.get j : UInt32).toNat}u" }
  | .uint true, b =>
    { cty := "uint64_t", elems := b.size, dims := b.dims
      vals := (List.range b.size).map fun j => s!"{(b.view.get j : UInt64).toNat}ull" }
  | _, b => { cty := "int", vals := [], elems := b.size, dims := b.dims }

/-- The inputs of a launch as arrays of the C program. -/
def insArrs (X : PrecOps R) : (Γ : List Ty) → Ins R Γ → List CArr
  | [], _ => []
  | _ :: Γ, ins => cArrOf X ins.1 :: insArrs X Γ ins.2

/-- The machine values of the parameters of a launch as C constants, parameter by parameter. -/
def paramVals (X : PrecOps R) : (ts : List Ty) → Env R ts → List (List String)
  | [], _ => []
  | .real :: ts, ρ => [X.lit ρ.1] :: paramVals X ts ρ.2
  | .int :: ts, ρ => [s!"({(ρ.1 : Int)})"] :: paramVals X ts ρ.2
  | .bool :: ts, ρ => [if (ρ.1 : Bool) then "1" else "0"] :: paramVals X ts ρ.2
  | .uint false :: ts, ρ => [s!"{(ρ.1 : UInt32).toNat}u"] :: paramVals X ts ρ.2
  | .uint true :: ts, ρ => [s!"{(ρ.1 : UInt64).toNat}ull"] :: paramVals X ts ρ.2
  | .arr s :: ts, ρ =>
    ((List.finRange s.numel).map fun c => X.lit (SmallTensor.getFlat (ρ.1 : SmallTensor R s) c)) :: paramVals X ts ρ.2
  | .iarr s :: ts, ρ =>
    ((List.finRange s.numel).map fun c => s!"({SmallTensor.getFlat (ρ.1 : SmallTensor Int s) c})") ::
      paramVals X ts ρ.2

/-- **The C program of one launch**: the function, the arrays, the call built from the signature of the launch
(`sig`: every argument by its role), and the bits of the output, for every flag of `flags`. `inPlace`: the output
is the storage of that input (an update in place). -/
def program (X : PrecOps R) (fn : String) (sig : LaunchSig) (ins : List CArr) (out : CArr) (gdims : List Nat)
    (params : List (List String)) (inPlace : Option Nat) (flags : List Nat) (teams : List Nat := []) : String :=
  let arg (a : LaunchArg) : String :=
    match a.role with
    | .input i => s!"in{i}"
    | .output j => if j == 0 then (match inPlace with | some i => s!"in{i}" | none => "out0") else "0"
    | .inputSize i => toString (ins.getD i default).elems
    | .outputSize j => if j == 0 then toString out.elems else "0"
    | .inputDim i ax => toString ((ins.getD i default).dims.getD ax 1)
    | .groups => toString (axesSize gdims)
    | .gridDim ax => toString (gdims.getD ax 1)
    | .param i c => (params.getD i []).getD c "0"
    | .inBounds => "flag"
  let outName := match inPlace with
    | some i => s!"in{i}"
    | none => "out0"
  let par := !teams.isEmpty
  "#include <stdio.h>\n#include <stdint.h>\n#include <string.h>\n#include <math.h>\n#include <stdlib.h>\n" ++
  (if par then "#include \"numlean_par.h\"\n" else "") ++
  -- what the probe of the text (`Dialect.hostGuards`) calls when the arithmetic is not IEEE: Lean's, in a program
  "static void lean_internal_panic(const char* m) { fputs(m, stderr); fputc('\\n', stderr); exit(3); }\n" ++ fn ++
  (if par then "static void run(int flag, size_t team) {\n" else "static void run(int flag) {\n") ++
  String.join (ins.zipIdx.map fun (a, i) => a.decl s!"in{i}") ++
  (if inPlace.isNone then out.decl "out0" else "") ++
  s!"    {sig.name}({", ".intercalate (sig.args.map arg ++ (if par then ["team"] else []))});\n" ++
  s!"    for (int i = 0; i < {out.elems}; i++) \{ {X.bitsTy} u = 0; memcpy(&u, &{outName}[i], sizeof(u)); " ++
    "printf(\"%llx\\n\", (unsigned long long)u); }\n" ++
  "}\n" ++
  (if par then
    s!"int main(void) \{ {String.join (flags.flatMap fun f => teams.map fun t => s!"run({f}, {t}); ")}return 0; }\n"
  else s!"int main(void) \{ {String.join (flags.map fun f => s!"run({f}); ")}return 0; }\n")

/-- Where and how the programs are compiled. -/
structure CC where
  dir : System.FilePath
  /-- The compilers: a name for the messages, the command and its flags. -/
  ccs : List (String × String × Array String)
  /-- The number of programs run so far. -/
  count : IO.Ref Nat
  /-- The compilations that must be refused: a name, the command, its flags, and whether the compiler refuses
  (`true`) or the program at its first call (`false`). -/
  refused : List (String × String × Array String × Bool)
  /-- `clang` has an OpenCL C front end: the OpenCL text of every launch is checked with it. -/
  openCL : Bool
  /-- The number of OpenCL sources checked so far. -/
  countCL : IO.Ref Nat
  /-- The number of refused compilations checked so far. -/
  countRefused : IO.Ref Nat
  /-- The compilers of the parallel variants (the compilers of `ccs`, and `clang` with ThreadSanitizer when it
  works): they compile the pool (`c/numlean_par.c`) with the program. -/
  parCcs : List (String × String × Array String) := []
  /-- The number of parallel programs run so far. -/
  countPar : IO.Ref Nat

/-- Compile and run a program; its output, line by line. -/
def runC (cc : CC) (name src : String) (cmd : String) (flags : Array String) (extra : Array String := #[]) :
    IO (List String) := do
  let c := cc.dir / s!"{name}.c"
  let exe := cc.dir / s!"{name}.exe"
  IO.FS.writeFile c src
  let r ← IO.Process.output { cmd := cmd, args := flags ++ #["-o", exe.toString, c.toString] ++ extra ++ #["-lm"] }
  if r.exitCode != 0 then
    throw (IO.userError s!"host check: {name}: the C compiler failed\n{r.stderr}\n(source kept in {c})")
  let o ← IO.Process.output { cmd := exe.toString }
  if o.exitCode != 0 then
    throw (IO.userError s!"host check: {name}: the program failed ({o.exitCode})\n{o.stderr}\n(source kept in {c})")
  if (o.stderr.splitOn "ThreadSanitizer").length > 1 then
    throw (IO.userError s!"host check: {name}: ThreadSanitizer reports\n{o.stderr}\n(source kept in {c})")
  cc.count.modify (· + 1)
  pure ((o.stdout.splitOn "\n").filter (· ≠ ""))

/-- The team words of the parallel variants: the calling thread, 2, 3 and 7 threads, the performance cores, every
CPU (`c/numlean_par.h`). -/
def parTeams : List Nat := [1, 2, 3, 7, 0x10000, 0x10002]

/-- A launch of the kernel `k` on the pool (`c/numlean_par.h`), after the C variables of the arguments of the launch
(`Kernel.launchSig k`): their values copied into an array on the stack, one `uint64_t` each, then the groups by calls of the
function `body` (the text `Host.bodyText`) on ranges of them, by `team` threads. -/
def poolText (k : Kernel) (body team : String) : String :=
  let sig := k.launchArgs
  s!"uint64_t hk_ctx[{sig.length}];\n" ++
  String.join (sig.zipIdx.map fun (a, i) => s!"__builtin_memcpy(&hk_ctx[{i}], &{a.name}, sizeof {a.name});\n") ++
  "extern void numlean_par_for(size_t, uint8_t (*)(size_t, size_t, size_t), size_t, size_t);\n" ++
  s!"size_t hk_team = (size_t){team};\n" ++
  s!"if (hk_team <= 1) {body}((size_t)hk_ctx, 0, (size_t){Codegen.groupsName});\n" ++
  s!"else numlean_par_for((size_t){Codegen.groupsName}, &{body}, (size_t)hk_ctx, hk_team);\n"

/-- **One launch, checked**: the host text of `k` at the precision of `X` with the integers `w`, compiled and
run, against `Kernel.evalTensor`. `inside`: every load and store of the launch is inside its buffer, so the code
without bounds tests is run too. `inPlace`: the output is the buffer of that input in the C program (the launch
stores into a buffer it reads); `init` must then be the contents of that input. -/
def check (cc : CC) (X : PrecOps R) (w : IntW) (name : String) (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m)) (inside : Bool)
    (inPlace : Option Nat := none) (par : Bool := false) : IO Unit := do
  -- `NUMLEAN_HOSTCHECK_ONLY=a,b`: only the launches whose names contain `a` or `b`
  if let some only ← IO.getEnv "NUMLEAN_HOSTCHECK_ONLY" then
    unless (only.splitOn ",").any (fun p => (name.splitOn p).length > 1) do return
  let issues := k.codegenIssues
  unless issues.isEmpty do throw (IO.userError s!"host check: {name}: {issues}")
  let istore := Ins.istore k.sig.bufs ins
  let sig := k.launchSig istore
  if let some r := sig.hostGrid then
    unless gdims.length ≤ r do throw (IO.userError s!"host check: {name}: the launch has more than {r} axes")
  let ref := k.evalTensor params ins gdims init
  let canon (u : UInt64) : UInt64 := if X.isNaN u then 0 else u
  let expected : List UInt64 := (List.finRange m).map fun i => canon (X.bits ref[i])
  -- `Codegen.flagOwn` too for a launch whose output is its own (the phase `1` of the entry sets it so)
  let flags := if inside then (if inPlace.isNone then [0, 1, Codegen.flagOwn] else [0, 1]) else [0]
  let out : CArr :=
    { cty := X.cty, bitsTy := some X.bitsTy, elems := m, dims := [m]
      vals := (List.finRange m).map fun i => hex (X.bits init[i]).toNat }
  let tag := s!"{name}_{match X.prec with | .f32 => "f32" | .f64 => "f64"}_{match w with | .i32 => "i32" | .i64 => "i64"}"
  -- the block of `Kernel.toHostC` in a statement expression, in a function declared from the signature
  let fn := s!"static void {sig.name}({", ".intercalate (sig.proto .hostC X.prec w)}) \{\n(\{\n" ++
    k.toHostC X.prec w istore ++ "});\n}\n"
  let src := program X fn sig (insArrs X k.sig.bufs ins) out gdims
    (paramVals X k.sig.params params) inPlace flags
  -- the OpenCL text of the same kernel: accepted by the OpenCL C front end of `clang` (syntax and types)
  if cc.openCL then
    let cl := cc.dir / s!"{tag}.cl"
    IO.FS.writeFile cl (k.toOpenCL X.prec w istore)
    let r ← IO.Process.output
      { cmd := "clang", args := #["-x", "cl", "-cl-std=CL1.2", "-fsyntax-only", "-Werror=implicit-function-declaration", cl.toString] }
    unless r.exitCode == 0 do
      throw (IO.userError s!"host check: {tag}: clang rejects the OpenCL text\n{r.stderr}\n(source kept in {cl})")
    cc.countCL.modify (· + 1)
  for (ccName, cmd, cflags) in cc.ccs do
    let lines ← runC cc s!"{tag}_{ccName}" src cmd cflags
    let digit (ch : Char) : Nat := if ch.isDigit then ch.toNat - '0'.toNat else ch.toNat - 'a'.toNat + 10
    let got : List UInt64 := lines.map fun l => canon (UInt64.ofNat (l.foldl (fun acc ch => acc * 16 + digit ch) 0))
    let want := flags.flatMap fun _ => expected
    unless got == want do
      let bad := (got.zip want).zipIdx.filter fun ((g, e), _) => g != e
      throw (IO.userError
        (s!"host check: {tag} ({ccName}): {bad.length} of {want.length} scalars differ (got {got.length}); first: " ++
          s!"{bad.head?.map fun ((g, e), i) => s!"position {i}: C {g}, interpreter {e}"}\n(source kept in {cc.dir})"))
  -- the parallel variant: the body of a range (`Host.bodyText`) as a function, the launch on the pool (`poolText`) in a function declared from the signature and the team
  -- word, run with every team of `parTeams`; the pool is compiled with the program
  if par then
    let body := (Host.bodyText k X.prec w istore).replace "#1" "hk_a1" |>.replace "#2" "hk_a2" |>.replace "#3" "hk_a3"
    let fnPar := s!"static uint8_t hk_body(size_t hk_a1, size_t hk_a2, size_t hk_a3) \{\n  return {body};\n}\n" ++
      s!"static void {sig.name}({", ".intercalate (sig.proto .hostC X.prec w ++ ["size_t hk_team_arg"])}) \{\n" ++
      poolText k "hk_body" "hk_team_arg" ++ "}\n"
    let srcPar := program X fnPar sig (insArrs X k.sig.bufs ins) out gdims
      (paramVals X k.sig.params params) inPlace flags parTeams
    for (ccName, cmd, cflags) in cc.parCcs do
      let lines ← runC cc s!"{tag}_par_{ccName}" srcPar cmd (cflags ++ #["-Ic", "-DNUMLEAN_PAR_STANDALONE"])
        #["c/numlean_par.c", "-pthread"]
      let digit (ch : Char) : Nat := if ch.isDigit then ch.toNat - '0'.toNat else ch.toNat - 'a'.toNat + 10
      let got : List UInt64 := lines.map fun l => canon (UInt64.ofNat (l.foldl (fun acc ch => acc * 16 + digit ch) 0))
      let want := flags.flatMap fun _ => parTeams.flatMap fun _ => expected
      unless got == want do
        let bad := (got.zip want).zipIdx.filter fun ((g, e), _) => g != e
        throw (IO.userError
          (s!"host check: {tag} parallel ({ccName}): {bad.length} of {want.length} scalars differ (got {got.length}); " ++
            s!"first: {bad.head?.map fun ((g, e), i) => s!"position {i}: C {g}, interpreter {e}"}\n(source kept in {cc.dir})"))
      cc.countPar.modify (· + 1)

/-- The message of `Dialect.hostGuards` when the compiler refuses the text. -/
def compileMessage : String := "NumLean: the C of a kernel is compiled with -ffast-math or -ffinite-math-only"

/-- The message of `Dialect.hostGuards` when the program stops at the first call. -/
def runMessage : String := "NumLean: the C of a kernel does not compute IEEE 754 arithmetic as it is written"

/-- **The refused compilations** of the C of one launch (`CC.refused`): the compiler stops with the message of
`Dialect.hostGuards`, or the program it built stops with the other message before it prints anything. -/
def refusals (cc : CC) (X : PrecOps R) (w : IntW) (name : String) (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m)) : IO Unit := do
  let istore := Ins.istore k.sig.bufs ins
  let sig := k.launchSig istore
  let out : CArr :=
    { cty := X.cty, bitsTy := some X.bitsTy, elems := m, dims := [m]
      vals := (List.finRange m).map fun i => hex (X.bits init[i]).toNat }
  let tag := s!"{name}_{match X.prec with | .f32 => "f32" | .f64 => "f64"}_{match w with | .i32 => "i32" | .i64 => "i64"}"
  let fn := s!"static void {sig.name}({", ".intercalate (sig.proto .hostC X.prec w)}) \{\n(\{\n" ++
    k.toHostC X.prec w istore ++ "});\n}\n"
  let src := program X fn sig (insArrs X k.sig.bufs ins) out gdims (paramVals X k.sig.params params) none [0]
  for (ccName, cmd, cflags, atCompile) in cc.refused do
    let c := cc.dir / s!"{tag}_{ccName}.c"
    let exe := cc.dir / s!"{tag}_{ccName}.exe"
    IO.FS.writeFile c src
    let r ← IO.Process.output { cmd := cmd, args := cflags ++ #["-o", exe.toString, c.toString, "-lm"] }
    if atCompile then
      unless r.exitCode != 0 && (r.stderr.splitOn compileMessage).length > 1 do
        throw (IO.userError s!"host check: {tag} ({ccName}): the compiler does not refuse the text with NumLean's message\n{r.stderr}\n(source kept in {c})")
    else
      if r.exitCode != 0 then
        throw (IO.userError s!"host check: {tag} ({ccName}): the C compiler failed\n{r.stderr}\n(source kept in {c})")
      let o ← IO.Process.output { cmd := exe.toString }
      unless o.exitCode != 0 && o.stdout.isEmpty && (o.stderr.splitOn runMessage).length > 1 do
        throw (IO.userError s!"host check: {tag} ({ccName}): the program does not stop at its first call (exit {o.exitCode})\n{o.stderr}\n(source kept in {c})")
    cc.countRefused.modify (· + 1)

/-! ### The launches -/

/-- Deterministic data in `[-2, 2]`. -/
def g (X : PrecOps R) (seed i : Nat) : R := X.ofFloat ((Float.ofNat (((i + seed) * 7919 + 13) % 4001) - 2000.0) * 0.001)

/-- A tensor of reals from a function of the position. -/
def vec (n : Nat) (f : Nat → R) : Tensor R (Fin n) := Tensor.ofFn fun i => f i.val

/-- A tensor of small arrays from a function of the position and the component. -/
def vecs (n : Nat) {r : Rank} (s : Shape r) (f : Nat → Nat → R) : Tensor (SmallTensor R s) (Fin n) :=
  Tensor.ofFn fun i => SmallTensor.ofFlat fun c => f i.val c.val

/-- The launches of the elementary functions, whose values are those of the C library under every compiler: in a loop, of a
constant, and of neighbouring components, which a vectoriser of straight-line code joins. -/
def elementaryLaunches (cc : CC) (X : PrecOps R) (w : IntW) : IO Unit := do
  let z (n : Nat) : Tensor R (Fin n) := vec n fun _ => X.ofFloat 0
  let x (i : Nat) : R := X.ofFloat (i.toFloat / 7.3 - 17.0)
  let xe := vec 256 x
  check cc X w "expK" expK.toKernel () (↑xe, ()) [256] (z 256) true
  check cc X w "sinK" sinK.toKernel () (↑xe, ()) [256] (z 256) true
  check cc X w "powK" powK.toKernel () (↑xe, ()) [256] (z 256) true
  check cc X w "cosLitK" cosLitK.toKernel () (↑xe, ()) [256] (z 256) true
  let xv := vecs 64 h(4) fun i c => x (4 * i + c)
  for (name, op) in [("exp", RUn.exp), ("sin", .sin), ("cos", .cos), ("pow", .npow 7)] do
    check cc X w s!"elemVecK_{name}" (elemVecK op).toKernel () (AnyBuf.ofTensorArr xv, ()) [64] (z 256) true
  -- the logarithm, at positive numbers
  let xl := vecs 64 h(4) fun i c => X.ofFloat ((4 * i + c).toFloat / 7.3 + 0.1)
  check cc X w "elemVecK_log" (elemVecK .log).toKernel () (AnyBuf.ofTensorArr xl, ()) [64] (z 256) true

/-- **The launches of the check**, at one precision and one integer width. -/
def launches (cc : CC) (X : PrecOps R) (w : IntW) : IO Unit := do
  let z (n : Nat) : Tensor R (Fin n) := vec n fun _ => X.ofFloat 0
  let a : R := X.ofFloat 0.7
  -- `axpyK`: a per-element kernel; inside, and with work items and loads beyond the buffers
  check cc X w "axpyK" axpyK.toKernel (a, ()) (↑(vec 9 (g X 1)), ↑(vec 9 (g X 2)), ()) [9] (z 9) true (par := true)
  check cc X w "axpyK_out" axpyK.toKernel (a, ()) (↑(vec 9 (g X 1)), ↑(vec 7 (g X 2)), ()) [12] (vec 10 (g X 3)) false
    (par := true)
  -- `axpyS`: a store kernel, into a separate buffer and in place; with destinations outside
  let y := vec 13 (g X 4)
  let sp : Env R axpyS.toKernel.sig.params := (a, ((1 : Int), ((2 : Int), ((0 : Int), ((3 : Int), ())))))
  check cc X w "axpyS" axpyS.toKernel sp (↑y, ↑(vec 12 (g X 5)), ()) [4] y true
  check cc X w "axpyS_inplace" axpyS.toKernel sp (↑y, ↑(vec 12 (g X 5)), ()) [4] y true (inPlace := some 0)
  check cc X w "axpyS_out" axpyS.toKernel sp (↑y, ↑(vec 12 (g X 5)), ()) [7] y false
  -- `swapPairs`, `normPairs`, `rotateTriples`: every component of an element is loaded before one is stored, also for an element that is
  -- partly outside (the last launch)
  let p := vec 12 (g X 7)
  check cc X w "swapPairs_inplace" swapPairs.toKernel () (↑p, ()) [6] p true (inPlace := some 0) (par := true)
  check cc X w "normPairs_inplace" normPairs.toKernel () (↑p, ()) [6] p true (inPlace := some 0)
  check cc X w "rotateTriples_inplace" rotateTriples.toKernel () (↑p, ()) [4] p true (inPlace := some 0)
  check cc X w "swapPairs_inplace_out" swapPairs.toKernel () (↑y, ()) [8] y false (inPlace := some 0)
  -- `sumLanes`: a reduction with a halving tree in shared memory
  check cc X w "sumLanes" (sumLanes 2) ((37 : Int), ((12 : Int), ())) (↑(vec 37 (g X 6)), ()) [3] (z 3) true
  check cc X w "sumLanes0" (sumLanes 0) ((10 : Int), ((2 : Int), ())) (↑(vec 10 (g X 6)), ()) [2] (z 2) true
  -- `gemmReg`: vector loads (`K` even) and scalar loads (`K` odd), a partial last slice, groups of two items
  let gemm (name : String) (k : Kernel) (hp : k.sig.params = [.int, .int, .int]) (hb : k.sig.bufs = [.real, .real])
      (bm bn I J K : Nat) : IO Unit :=
    check cc X w name k (hp ▸ ((I : Int), ((J : Int), ((K : Int), ()))))
      (hb ▸ (↑(vec (I * K) (g X 7)), ↑(vec (K * J) (g X 8)), ())) [(I + bm - 1) / bm, (J + bn - 1) / bn]
      (z (I * J)) true (par := true)
  gemm "gemmReg_a" (gemmReg 1 2 1 1 2 2) rfl rfl 2 4 5 6 7
  gemm "gemmReg_b" (gemmReg 1 2 1 1 2 2) rfl rfl 2 4 4 8 8
  gemm "gemmReg_c" (gemmReg 2 2 1 2 1 1) rfl rfl 2 4 3 5 4
  gemm "gemmTiled" (gemmTiled 2) rfl rfl 2 2 3 5 4
  -- the tiles of the library (`parallel := true` there): a tile larger than the matrix in one direction, edge tiles
  -- (clamped), the grid of three axes (a batch of one and of three); the panels of `B` and the tiles on them, the grid of three axes
  for (I, J, K) in ([(10, 13, 7), (17, 9, 5), (4, 8, 3)] : List (Nat × Nat × Nat)) do
    check cc X w s!"gemmTileC_{I}_{J}_{K}" (gemmTileC 4 8)
      ((I : Int), ((J : Int), ((K : Int), (a, ((0 : Int), (((I * K : Nat) : Int), ((K : Int), ((1 : Int), ((0 : Int),
        (((K * J : Nat) : Int), ((0 : Int), ((J : Int), ((1 : Int), ())))))))))))))
      (↑(vec (I * K) (g X 24)), ↑(vec (K * J) (g X 25)), ()) [1, (J + 7) / 8, (I + 3) / 4] (z (I * J)) true
      (par := true)
    -- a batch of three, `A` transposed and `B` through longer rows: the grid of three axes, strided loads
    check cc X w s!"gemmTileC_batch_{I}_{J}_{K}" (gemmTileC 4 8)
      ((I : Int), ((J : Int), ((K : Int), (a, ((0 : Int), (((I * K : Nat) : Int), ((1 : Int), ((I : Int), ((1 : Int),
        (((K * (J + 2) : Nat) : Int), ((0 : Int), (((J + 2 : Nat) : Int), ((1 : Int), ())))))))))))))
      (↑(vec (3 * (I * K)) (g X 24)), ↑(vec (1 + 3 * (K * (J + 2))) (g X 25)), ()) [3, (J + 7) / 8, (I + 3) / 4]
      (z (3 * (I * J))) true (par := true)
    check cc X w s!"gemmPackB_{J}_{K}" (gemmPackB 8)
      ((J : Int), ((K : Int), ((0 : Int), (((K * J : Nat) : Int), ((J : Int), ((1 : Int), ()))))))
      (↑(vec (K * J) (g X 25)), ()) [1, K, (J + 7) / 8] (z ((J + 7) / 8 * K * 8)) true (par := true)
    -- the panels of a batch of two, each matrix `B` column-major after an offset of 3: strided loads
    check cc X w s!"gemmPackB_batch_{J}_{K}" (gemmPackB 8)
      ((J : Int), ((K : Int), ((3 : Int), (((K * J : Nat) : Int), ((1 : Int), ((K : Int), ()))))))
      (↑(vec (3 + 2 * (K * J)) (g X 27)), ()) [2, K, (J + 7) / 8] (z (2 * ((J + 7) / 8 * K * 8))) true (par := true)
    let panels := vec ((J + 7) / 8 * K * 8) (g X 26)
    for mb in [1, 2, 3] do
      let (yb, mbs) := Gemm.rowBlocks ((I + 3) / 4) mb
      check cc X w s!"gemmTileCP_{I}_{J}_{K}_{mb}" (gemmTileCP 4 8) ((I : Int), ((J : Int), ((K : Int), (a, ()))))
        (↑(vec (I * K) (g X 24)), ↑panels, ()) [yb, (J + 7) / 8, mbs] (z (I * J)) true (par := true)
  -- the real operations, with loads outside, a NaN and a negative zero
  let xr := vec 8 fun i => if i == 3 then X.ofFloat (0.0 / 0.0) else if i == 5 then X.ofFloat (-0.0) else g X 9 i
  check cc X w "zooReal" zooReal.toKernel (a, ((2 : Int), ())) (↑xr, ↑(vec 8 (g X 10)), ()) [8] (z 8) false
  elementaryLaunches cc X w
  -- the integer operations: divisors 2, -3, 0, -1
  for (mm, d) in [((5 : Int), (2 : Int)), (-4, -3), (3, 0), (7, -1)] do
    check cc X w s!"zooInt_{mm.natAbs}" zooInt.toKernel (mm, (d, ())) (↑(vec 6 (g X 11)), ()) [9] (z 9) false
  -- small arrays: a component set at a parameter that is inside, outside, negative
  let s3 : SmallTensor R h(3) := SmallTensor.ofFlat fun c => g X 12 c.val
  let pv := vecs 5 h(3) fun i c => g X 13 (3 * i + c)
  for j in [(1 : Int), 5, -1] do
    check cc X w s!"zooVec_{j.natAbs}" zooVec.toKernel (s3, (j, ())) (AnyBuf.ofTensorArr pv, ()) [5] (z 15) true
  check cc X w "zooVec_out" zooVec.toKernel (s3, ((0 : Int), ())) (AnyBuf.ofTensorArr pv, ()) [6] (z 16) false
  -- buffers of integers, stored in 32 and in 64 bits
  let rowptr : Array Nat := #[0, 2, 3, 3, 6, 7]
  let col : Array Nat := #[0, 3, 1, 0, 2, 4, 4]
  let rp32 : Tensor Int32 (Fin 6) := Tensor.ofFn fun i => Int32.ofNat rowptr[i.val]!
  let cl32 : Tensor Int32 (Fin 7) := Tensor.ofFn fun i => Int32.ofNat col[i.val]!
  let rp64 : Tensor Int64 (Fin 6) := Tensor.ofFn fun i => Int64.ofNat rowptr[i.val]!
  let cl64 : Tensor Int64 (Fin 7) := Tensor.ofFn fun i => Int64.ofNat col[i.val]!
  check cc X w "spmv32" spmv.toKernel () (AnyBuf.ofInt32 rp32, AnyBuf.ofInt32 cl32, ↑(vec 7 (g X 14)), ↑(vec 5 (g X 15)), ())
    [5] (z 5) true
  check cc X w "spmv64" spmv.toKernel () (AnyBuf.ofInt64 rp64, AnyBuf.ofInt32 cl32, ↑(vec 7 (g X 14)), ↑(vec 5 (g X 15)), ())
    [5] (z 5) true
  check cc X w "spmv64b" spmv.toKernel () (AnyBuf.ofInt32 rp32, AnyBuf.ofInt64 cl64, ↑(vec 7 (g X 14)), ↑(vec 5 (g X 15)), ())
    [5] (z 5) true
  -- a buffer of `u32` and the unsigned primitives
  let tu : Tensor UInt32 (Fin 11) := Tensor.ofFn fun i => UInt32.ofNat (i.val * i.val * 7919 + 12345)
  check cc X w "hashed" hashed.toKernel () (AnyBuf.ofUInt32 tu, ()) [11] (z 11) true
  -- small arrays of integers; unsigned integers and a `bool` as parameters and locals
  check cc X w "ivecOps" ivecOps.toKernel () () [12] (z 12) true
  check cc X w "wangHash" wangHash.toKernel ((2463534242 : UInt32), ()) () [10] (z 10) true
  check cc X w "xorshift" xorshift.toKernel () () [10] (z 10) true
  check cc X w "edges" edges.toKernel () () [10] (z 10) true
  check cc X w "scramble" scramble.toKernel () (↑(vec 9 (g X 21)), ()) [14] (z 14) true
  for flip in [true, false] do
    check cc X w s!"mix_{flip}" mix.toKernel (X.ofFloat (-0.5), (X.ofFloat 0.8, (flip, ()))) (↑(vec 12 (g X 22)), ())
      [12] (z 12) true
  -- a buffer and an output of small arrays, a buffer of integers with two axes, `inv`, `det`, `matmul`
  let nodes := vecs 4 h(2) fun i c => X.ofFloat (if c == 0 then Float.ofNat (i % 2) else Float.ofNat (i / 2)) + X.ofFloat 0.1 * g X 16 (2 * i + c)
  let tri : Tensor Int32 (Fin 2 × Fin 3) := Tensor.ofFn fun ta => Int32.ofNat (#[0, 1, 3, 0, 3, 2][3 * ta.1.val + ta.2.val]!)
  check cc X w "meshK" meshK.toKernel () (AnyBuf.ofTensorArr nodes, AnyBuf.ofInt32 tri, ()) [2] (z 18) true
  -- the position on the axes of the launch: nested loops, a missing axis, and by divisions
  check cc X w "outerK" outerK.toKernel () (↑(vec 3 (g X 17)), ↑(vec 4 (g X 18)), ()) [3, 4] (z 12) true
    (par := true)
  check cc X w "outerK_1" outerK.toKernel () (↑(vec 5 (g X 17)), ↑(vec 1 (g X 18)), ()) [5] (z 5) true (par := true)
  -- `rows3`: a grid of two axes with an inner axis of 3; the teams split it inside rows, so a range has a clamped head, full rows
  -- and a clamped tail, or lies in one row
  check cc X w "rows3" rows3.toKernel () (↑(vec 33 (g X 20)), ()) [11, 3] (z 33) true (par := true)
  check cc X w "rows3_wide" rows3.toKernel () (↑(vec 26 (g X 21)), ()) [2, 13] (z 26) true (par := true)
  -- `prevRow`: a residue by a parameter that the conditions make positive, the plain `%` without tests; `d` is `0`, `-1`
  -- or `3`: its quotient keeps its guards
  for d in [(0 : Int), -1, 3] do
    check cc X w s!"prevRow_{d}" prevRow.toKernel ((11 : Int), (d, ())) (↑(vec 33 (g X 20)), ()) [11, 3] (z 33) true
      (par := true)
  check cc X w "prevRow_1" prevRow.toKernel ((1 : Int), ((2 : Int), ())) (↑(vec 13 (g X 20)), ()) [1, 13] (z 13) true
    (par := true)
  check cc X w "mixedAxes" mixedAxes.toKernel () (↑(vec 31 (g X 19)), ()) [2, 3, 4] (z 24) true (par := true)
  -- a shared array of vectors, with a store and a load outside it
  check cc X w "sharedVecs" sharedVecs () (↑(vec 6 (g X 23)), ()) [2] (z 6) false
  -- steps that update the own entry of a shared array
  check cc X w "swapShared" swapShared () (↑(vec 12 (g X 24)), ()) [3] (z 12) true (par := true)
  check cc X w "ownShared" ownShared () (↑(vec 18 (g X 25)), ()) [3] (z 18) true (par := true)
  -- a work-group program with a loop of the group
  -- the floating-point semantics that `-ffast-math` changes: a NaN, a negative zero, a large and a small operand
  let xf := vec 21 fun i => match i % 7 with
    | 0 => X.ofFloat 0.1 | 1 => X.ofFloat 1.0000000000000004 | 2 => X.ofFloat (0.0 / 0.0) | 3 => X.ofFloat (-0.0)
    | 4 => (if i < 7 then X.ofFloat (0.0 / 0.0) else g X 21 i) | 5 => X.ofFloat 1.0e10
    | _ => g X 21 i
  let yf := vec 21 fun i => match i % 7 with
    | 0 => X.ofFloat 3.0 | 1 => X.ofFloat 1.0e16 | 4 => (if i < 14 then X.ofFloat 0.5 else X.ofFloat (0.0 / 0.0))
    | 6 => X.ofFloat 1.0e10 | _ => g X 22 i
  check cc X w "fastMath" fastMath.toKernel ((5 : Int), ()) (↑xf, ↑yf, ()) [21] (z 21) true
  refusals cc X w "fastMath" fastMath.toKernel ((5 : Int), ()) (↑xf, ↑yf, ()) [21] (z 21)
  for rounds in [(3 : Int), 0] do
    check cc X w s!"twoSteps_{rounds}" twoSteps (rounds, ((2 : Int), ())) (↑(vec 24 (g X 20)), ()) [2, 2] (z 24) true

end

/-- The command exists. -/
def hasCmd (cmd : String) : IO Bool := do
  try
    let r ← IO.Process.output { cmd := cmd, args := #["--version"] }
    pure (r.exitCode == 0)
  catch _ => pure false

/-- The command is GCC (not clang under the name `gcc`). -/
def isGcc (cmd : String) : IO Bool := do
  try
    let r ← IO.Process.output { cmd := cmd, args := #["--version"] }
    pure (r.exitCode == 0 && (r.stdout.splitOn "Free Software Foundation").length > 1 &&
      (r.stdout.splitOn "clang").length == 1)
  catch _ => pure false

/-- The compiler accepts the flags (on a trivial program that it also runs). -/
def flagsWork (dir : System.FilePath) (cmd : String) (flags : Array String) : IO Bool := do
  try
    let c := dir / "probe.c"
    let exe := dir / "probe.exe"
    IO.FS.writeFile c "int main(void) { return 0; }\n"
    let r ← IO.Process.output { cmd := cmd, args := flags ++ #["-o", exe.toString, c.toString] }
    if r.exitCode != 0 then return false
    let o ← IO.Process.output { cmd := exe.toString }
    pure (o.exitCode == 0)
  catch _ => pure false

/-- The whole check. -/
def main : IO Unit := do
  let dir ← IO.FS.createTempDir
  let base : Array String := #["-O2", "-ffp-contract=off", "-mfma"]
  let san : Array String := base ++ #["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
  let mut ccs : List (String × String × Array String) := []
  for cmd in ["cc", "clang"] do
    if ← hasCmd cmd then
      ccs := ccs ++ [(cmd, cmd, base)]
      if ← flagsWork dir cmd san then ccs := ccs ++ [(cmd ++ "_san", cmd, san)]
  -- the flags a package that wants speed might set (NumLeanNativeFalse `config/*`): those whose transformations the
  -- pragmas of the text undo (`Dialect.bodyPragmas`, clang's) keep the bits; the others are refused
  -- (`Dialect.hostGuards`), by the compiler or by the program at its first call
  let mut refused : List (String × String × Array String × Bool) := []
  if ← hasCmd "clang" then
    for (nm, fl) in [("clang_nonans", #["-fno-honor-nans"]),
        ("clang_assoc", #["-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math", "-freciprocal-math"])] do
      let fl := base ++ fl
      if ← flagsWork dir "clang" fl then ccs := ccs ++ [(nm, "clang", fl)]
    -- a vector library for the elementary functions: the text hides their operands and their results from the vectorisers
    -- of loops and of straight-line code (`Dialect.hostElementary`), so the calls stay those of the C library (`libmvec` is
    -- linked all the same)
    let vec := #["-O3", "-mfma", "-ffp-contract=off", "-fveclib=libmvec", "-fno-math-errno", "-Wl,--no-as-needed", "-lmvec"]
    if ← flagsWork dir "clang" vec then ccs := ccs ++ [("clang_veclib", "clang", vec)]
    for (nm, fl, atCompile) in [
        ("clang_fastmath", #["-O3", "-mfma", "-ffast-math", "-ffp-contract=fast"], true),
        ("clang_finite", #["-O2", "-mfma", "-ffp-contract=off", "-ffinite-math-only"], true),
        ("clang_contract_fast", #["-O2", "-mfma", "-ffp-contract=fast"], false),
        ("clang_unsafe", #["-O2", "-mfma", "-funsafe-math-optimizations"], false),
        ("clang_fastmath_finite", #["-O3", "-mfma", "-ffast-math", "-fno-finite-math-only"], false)] do
      if ← flagsWork dir "clang" fl then refused := refused ++ [(nm, "clang", fl, atCompile)]
  -- GCC ignores the pragmas of clang, and contracts by default (`-ffp-contract=fast` for GNU C)
  if ← isGcc "gcc" then
    for (nm, fl, atCompile) in [
        ("gcc_fastmath", #["-O3", "-mfma", "-ffast-math"], true),
        ("gcc_finite", #["-O2", "-mfma", "-ffp-contract=off", "-ffinite-math-only"], true),
        ("gcc_default", #["-O2", "-mfma"], false),
        ("gcc_contract_fast", #["-O3", "-mfma", "-ffp-contract=fast"], false),
        ("gcc_nosignedzeros", #["-O3", "-mfma", "-ffp-contract=off", "-fno-signed-zeros"], false),
        ("gcc_unsafe", #["-O3", "-mfma", "-ffp-contract=off", "-funsafe-math-optimizations"], false),
        ("gcc_fastmath_finite", #["-O3", "-mfma", "-ffast-math", "-fno-finite-math-only"], false)] do
      if ← flagsWork dir "gcc" fl then refused := refused ++ [(nm, "gcc", fl, atCompile)]
  if ccs.isEmpty then throw (IO.userError "host check: no C compiler (`cc` or `clang`) found")
  -- the OpenCL C front end of `clang`, when it is there
  let openCL ← (do
    try
      let f := dir / "probe.cl"
      IO.FS.writeFile f "__kernel void k(__global float* x) { x[get_global_id(0)] = 0.0f; }\n"
      let r ← IO.Process.output { cmd := "clang", args := #["-x", "cl", "-cl-std=CL1.2", "-fsyntax-only", f.toString] }
      pure (r.exitCode == 0)
    catch _ => pure false : IO Bool)
  -- the parallel variants: every compiler of the agreement, and ThreadSanitizer with clang
  let tsan : Array String := base ++ #["-g", "-fsanitize=thread"]
  let parCcs := ccs ++ (if (← hasCmd "clang") && (← flagsWork dir "clang" tsan) then [("clang_tsan", "clang", tsan)] else [])
  let cc : CC := { dir := dir, ccs := ccs, refused := refused, count := (← IO.mkRef 0), openCL := openCL,
                   countCL := (← IO.mkRef 0), countRefused := (← IO.mkRef 0), parCcs := parCcs,
                   countPar := (← IO.mkRef 0) }
  launches cc p64 .i64
  launches cc p32 .i32
  launches cc p64 .i32
  launches cc p32 .i64
  IO.println s!"host check: {← cc.count.get} programs ({", ".intercalate (ccs.map (·.1))}) agree with the interpreter bit for bit"
  IO.println s!"host check: of them {← cc.countPar.get} parallel variants ({", ".intercalate (parCcs.map (·.1))}; the pool with the team words {parTeams}) agree bit for bit"
  IO.println s!"host check: {← cc.countRefused.get} compilations ({", ".intercalate (refused.map (·.1))}) are refused with NumLean's message"
  if openCL then
    IO.println s!"host check: {← cc.countCL.get} OpenCL sources are accepted by `clang -x cl` (syntax and types; not run)"
  else IO.println "host check: `clang -x cl` is not available; the OpenCL text was not checked"
  IO.FS.removeDirAll dir

#eval main

/-! ### The elementary functions of compiled Lean code -/

/-- The twins of `NumLean.ElementaryCalls`: the name, the C type, the C function that the `extern` of core names, and the C
text of the twin, with `#1` (and `#2`) for the arguments. -/
def twins : Lean.CoreM (List (String × String × String × String)) := do
  let env ← Lean.getEnv
  let mut out : List (String × String × String × String) := []
  for (n, ty) in [("sin", 1), ("cos", 1), ("tan", 1), ("asin", 1), ("acos", 1), ("atan", 1), ("sinh", 1), ("cosh", 1),
      ("tanh", 1), ("asinh", 1), ("acosh", 1), ("atanh", 1), ("exp", 1), ("exp2", 1), ("log", 1), ("log2", 1),
      ("log10", 1), ("cbrt", 1), ("atan2", 2), ("pow", 2)] do
    for (core, bits, cty) in [(`Float, "64", "double"), (`Float32, "32", "float")] do
      let sep := if (n.toList.getLast?.map Char.isDigit).getD false then "_" else ""
      let twin := (`NumLean.ElementaryCalls).str (n ++ sep ++ bits)
      let entry (c : Lean.Name) : Lean.CoreM Lean.ExternEntry := do
        let some e := (Lean.getExternAttrData? env c).bind (Lean.getExternEntryFor · `c)
          | throwError "host check: {c} has no C"
        pure e
      let .standard _ cfn ← entry (core.str n) | throwError "host check: {core}.{n} is no function of C"
      let .inline _ text ← entry twin | throwError "host check: {twin} has no inline C"
      unless (text.splitOn "#").length == ty + 1 do throwError "host check: {twin}: {text}"
      out := (twin.getString!, cty, cfn, text) :: out
  return out.reverse

/-- The C program that compares the twins `ts`, as the compiler makes them, with the functions of the C library; it prints
the number of values that differ, by twin, and its exit code is `1` when there is one. -/
def twinsProgram (ts : List (String × String × String × String)) : String :=
  let call (text arg : String) : String := Lean.expandExternPattern text [arg, "0.7"]
  "#include <math.h>\n#include <stdio.h>\n#include <string.h>\n" ++
  String.join (ts.map fun (n, ty, _, text) =>
    s!"__attribute__((noinline)) static void {n}_near({ty}* restrict o, const {ty}* restrict x) \{ " ++
      String.join ((List.range 4).map fun i => s!"o[{i}] = {call text s!"x[{i}]"}; ") ++ "}\n" ++
    s!"__attribute__((noinline)) static void {n}_loop({ty}* restrict o, const {ty}* restrict x) \{ " ++
      s!"for (int i = 0; i < 1024; i++) o[i] = {call text "x[i]"}; }\n") ++
  "int main(void) {\n  int bad = 0;\n" ++
  String.join (ts.map fun (n, ty, cfn, text) =>
    let two := (text.splitOn "#2").length > 1
    s!"  \{ static {ty} x[1024], a[1024], b[1024]; {ty} (*volatile f)({if two then s!"{ty}, {ty}" else ty}) = {cfn}; int d = 0;\n" ++
    s!"    for (int i = 0; i < 1024; i++) x[i] = ({ty})(i * 0.00473 + 0.01);\n" ++
    s!"    for (int i = 0; i < 1024; i += 4) {n}_near(a + i, x + i);\n    {n}_loop(b, x);\n" ++
    s!"    for (int i = 0; i < 1024; i++) \{ {ty} w = f(x[i]{if two then ", 0.7" else ""}); if (w != w) continue;\n" ++
    s!"      d += memcmp(a + i, &w, sizeof w) != 0; d += memcmp(b + i, &w, sizeof w) != 0; }\n" ++
    s!"    if (d) printf(\"{n}: %d of 2048 differ\\n\", d); bad += d; }\n") ++
  "  return bad != 0;\n}\n"

/-- **The C of the twins** gives the values of the C library, under the flags of a vector library too. -/
def checkTwins : Lean.CoreM Unit := do
  let ts ← twins
  let dir ← IO.FS.createTempDir
  let c := dir / "twins.c"
  IO.FS.writeFile c (twinsProgram ts)
  let mut ran : List String := []
  for (cmd, flags) in [("cc", #["-O3", "-mfma", "-ffp-contract=off"]), ("clang", #["-O3", "-mfma", "-ffp-contract=off"]),
      ("clang", #["-O3", "-mfma", "-ffp-contract=off", "-fveclib=libmvec", "-fno-math-errno", "-Wl,--no-as-needed", "-lmvec"])] do
    unless (← hasCmd cmd) && (← flagsWork dir cmd flags) do continue
    let exe := dir / "twins.exe"
    let r ← IO.Process.output { cmd := cmd, args := flags ++ #["-o", exe.toString, c.toString, "-lm"] }
    unless r.exitCode == 0 do throwError "host check: the twins: {cmd} failed\n{r.stderr}\n(source kept in {c})"
    let o ← IO.Process.output { cmd := exe.toString }
    unless o.exitCode == 0 do throwError "host check: the twins with {cmd} {flags}:\n{o.stdout}{o.stderr}\n(source kept in {c})"
    ran := ran ++ [s!"{cmd}{if flags.contains "-fveclib=libmvec" then " with libmvec" else ""}"]
  IO.FS.removeDirAll dir
  IO.println s!"host check: {ts.length} elementary functions of compiled Lean code, in neighbouring calls and in a loop, are those of the C library ({", ".intercalate ran})"

#eval checkTwins

end NumLean.Tests.KernelLang.Codegen.HostCheck
