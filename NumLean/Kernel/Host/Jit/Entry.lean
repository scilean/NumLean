/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.Body
public import NumLean.Kernel.Host.TestLemmas
public import NumLean.Kernel.Machine.OpCount
public import Std.Data.HashMap

/-!
# The entry of a kernel: C that reads the arguments of a launch from Lean's objects

`Host.Jit.entryPiece k p b` is the text of **the entry** of the kernel `k` at the precision `p`: a C statement
expression with the holes `#1`, `#2`, `#3` (as an inline `extern`), which reads the parameters, the buffers and the
grid of a launch from the tuples `Env`, `Ins` and the list of extents, with the positions known from the signature of
the kernel, runs the test of the launch, and writes the arguments of the body `b` (`Host.bodyText`) into the context of
the launch. So the launch in Lean (`Host/Jit/Launch.lean`) passes pointers and builds nothing. The JIT compiles it
with the body (`Host.Jit.text`); a module compiles the same piece (`Host/Jit/Register.lean`). A piece uses no header
and defines nothing at the level of the file.

**The calls.** `#1` is the address of an array of words, `#2` the phase (`#3` is not used).

* Phase `0` (`numlean_jit_prepare`, `c/numlean_jit.c`), the words `ctx, params, ins, gdims, outs, small, big`: writes
  the number of groups to `ctx[0]`, the work of the launch (`Kernel.work`) to `ctx[3]` and the arguments of the launch from `ctx[ctxHead]` on (`Kernel.launchSig k`), and
  returns the verdict: `0` this launch is not run by compiled code, `1` with bounds tests, `2` without. It reads the
  objects and changes none. `outs` is the tuple of the storages of the outputs, of which it reads the sizes; `small`
  the words of the parameters that are small arrays (`smallSlots`: how they are stored is the choice of the scalar's
  `SmallTensor`, so Lean reads them); `big` the function of the process that reads an integer that is not a small one
  (`numlean_jit_big`).
* Phase `1` (`numlean_jit_finish`), the words `ctx, outs, alias`: writes the addresses of the outputs, and of the
  inputs whose storage they are (`alias`: per output, `0` or the number of the input plus one), and returns the address
  of the function of the body. The outputs are exclusive now, so their addresses are not those of the phase `0`. When
  no output is the storage of an input, it raises the flag of a launch in bounds from `1` to `Codegen.flagOwn`.
* Phase `2` (`numlean_jit_launch_on`), a launch on operands (`KernelOps.launchOperands`, `Run/Operands.lean`): what the phase `0`
  reads from the tuples is given as words, `ctx, big, y, axes, groups, c, i0, …, i7, n0, x0, n1, x1, n2, x2`: the storage `y` of the
  output, exclusive already; the number of the axes of the grid, `0` or `1`, and of its groups; the bits of the real; the integers,
  objects of Lean; the number of scalars and the storage of every buffer. It writes the arguments and runs the test of the phase
  `0`, keeps its verdict in `ctx[1]` as the phase `0` does, and returns the address of the body, `0` when this launch is not run by compiled code (and for a kernel whose signature is
  not of that kind, `Entry.operandsOK`).

**The layout of the objects** is that of the runtime of Lean on a 64-bit machine (`lean.h`): a constructor object has
its tag at the byte `7`, its fields from the byte `8` on and its scalars after them; an array of scalars has its size
at the byte `8` and its data at the byte `24`; a small number is `2 x + 1` (a `Nat` below `2 ^ 63`, an `Int` of 32
bits). `Tests/Kernel/Host/JitLayout.lean` pins every object that is read: the tuples, `List Nat`, the constructors of
`AnyBuf`, `IntStore`, `HostInts`, `Range.Itv`, and the boxed scalars.

**The test** is `Host.verdict` of the launch, or a verdict that is safer: the bound and the conditions of
`Host.Plan.of k` in 64-bit integers with one flag `hk_ov` of an overflow, set once for the rest of the test. A bound
computed without an overflow is exact; the conditions are believed only without one.

What a verdict says of the launch is in `Host/TestLemmas.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Jit

open NumLean.KernelLang.Bound

/-! ### Reading the objects -/

namespace Entry

/-- The words of the context before the arguments of the launch: the number of groups, the verdict, the entry, the work. -/
def ctxHead : Nat := 4

/-- The field `i` of the constructor object `o`. -/
def field (o : String) (i : Nat) : String := s!"(*(const char* const*)({o} + {8 + 8 * i}))"

/-- `o` is a small number (or a constructor without fields). -/
def isSmall (o : String) : String := s!"((size_t){o} & 1)"

/-- The value of the small natural number `o`. -/
def smallNat (o : String) : String := s!"((uint64_t)(size_t){o} >> 1)"

/-- The C type of the scalars of a precision, and their bytes. -/
def cReal : Prec → String × Nat
  | .f32 => ("float", 4)
  | .f64 => ("double", 8)

/-- The number of components of a parameter that is a small array; `0` for the others. -/
def smallWidth : Ty → Nat
  | .arr s => s.numel
  | .iarr s => s.numel
  | _ => 0

/-- **The text of a straight-line computation**, made statement by statement: the statements so far, the last first,
and the name of every value that has one, so that it is computed once. -/
structure Code where
  /-- The statements, the last first. -/
  lines : List String := []
  /-- The names by value. -/
  names : Std.HashMap String String := {}

/-- The programs that write a text. -/
abbrev M : Type → Type := StateM Code

/-- Add a statement. -/
def say (s : String) : M Unit := modify fun c => { c with lines := s :: c.lines }

/-- The name of the value `key`, made by `make` from a new name when there is none. -/
def named (key : String) (make : String → M Unit) : M String := do
  match (← get).names.get? key with
  | some n => return n
  | none =>
    let n := s!"hk_t{(← get).names.size}"
    modify fun c => { c with names := c.names.insert key n }
    make n
    return n

/-- The name of the 64-bit word `e`. -/
def word (e : String) : M String := named e fun n => say s!"uint64_t {n} = {e};\n"

/-- The cell number `a` of the list `l` of natural numbers (`box(0)` beyond the last). -/
def cell (l : String) : Nat → M String
  | 0 => return l
  | a + 1 => do
    let c ← cell l a
    named s!"{l}:{a + 1}" fun n => say s!"const char* {n} = {isSmall c} ? {c} : {field c 1};\n"

/-- The element `a` of the list `l`, `1` beyond the last. An element that is not small fails the test. -/
def elem (l : String) (a : Nat) : M String := do
  if let some n := (← get).names.get? s!"{l}[{a}]" then return n
  let c ← cell l a
  named s!"{l}[{a}]" fun n =>
    say s!"uint64_t {n} = 1; if (!{isSmall c}) \{ const char* hk_e = {field c 0}; hk_ok &= {isSmall "hk_e"}; {n} = {smallNat "hk_e"}; }\n"

/-- The bits `v` and the magnitude `m` of the integer `o`; a magnitude beyond 64 bits is `2 ^ 64 - 1`. -/
def int (o v m : String) : M Unit :=
  say <| s!"uint64_t {v}, {m}; if ({isSmall o}) \{ int64_t hk_i = (int32_t)(uint32_t)((size_t){o} >> 1); " ++
    s!"{v} = (uint64_t)hk_i; {m} = (uint64_t)(hk_i < 0 ? -hk_i : hk_i); } else {v} = hk_big({o}, &{m}); (void){v}; (void){m};\n"

/-- The components of the tuple `root` of `n` components, as `pre0, pre1, …`. -/
def walk (root pre : String) (n : Nat) : M Unit :=
  (List.range n).forM fun i =>
    let t := if i = 0 then root else s!"{pre}t{i}"
    say s!"const char* {pre}{i} = {field t 0}; const char* {pre}t{i + 1} = {field t 1}; (void){pre}t{i + 1};\n"

/-- The parameter `i`: the bits `hk_v<i>` of its slot, and the magnitude `hk_m<i>` of an integer. -/
def param (p : Prec) (i : Nat) : Ty → M Unit
  | .real => say s!"uint64_t hk_v{i} = 0; __builtin_memcpy(&hk_v{i}, hk_q{i} + 8, {(cReal p).2});\n"
  | .int => int s!"hk_q{i}" s!"hk_v{i}" s!"hk_m{i}"
  | .uint true => say s!"uint64_t hk_v{i}; __builtin_memcpy(&hk_v{i}, hk_q{i} + 8, 8);\n"
  | .arr _ | .iarr _ => say s!"const uint64_t hk_v{i} = 0, hk_m{i} = 0; (void)hk_v{i}; (void)hk_m{i};\n"
  | _ => say s!"uint64_t hk_v{i} = (uint32_t){smallNat s!"hk_q{i}"};\n"

/-- The buffer `i`: its storage `hk_x<i>`, its number of elements `hk_z<i>`, the list `hk_d<i>` of its extents, and for
a buffer of integers the bits and the magnitudes of the ends of its range (`hk_l<i>`, `hk_lm<i>`, `hk_h<i>`,
`hk_hm<i>`). -/
def buf (i : Nat) (ty : Ty) : M Unit := do
  let b := s!"hk_b{i}"
  let reals (size dims data : Nat) : M Unit :=
    say <| s!"const char* hk_x{i} = {field b data}; const char* hk_d{i} = {field b dims}; (void)hk_d{i}; " ++
      s!"hk_ok &= {isSmall (field b size)}; uint64_t hk_z{i} = {smallNat (field b size)};\n"
  -- the constructor `IntStore.host` (tag 0) of the constructor of `HostInts` with the number `tag`
  let ints (tag bytes : Nat) : M Unit :=
    say <| s!"const char* hk_s{i} = {field b 0}; const char* hk_d{i} = {field b 1}; (void)hk_d{i}; " ++
      s!"const char* hk_x{i} = 0; uint64_t hk_z{i} = 0;\n" ++
      s!"if (hk_s{i}[7] != 0) hk_ok = 0; else \{ const char* hk_e = {field s!"hk_s{i}" 0}; if (hk_e[7] != {tag}) hk_ok = 0; " ++
      s!"else \{ hk_x{i} = {field "hk_e" 0}; hk_z{i} = *(const size_t*)(hk_x{i} + 8) / {bytes}; } }\n"
  match ty with
  | .arr _ => reals 0 3 4
  | .int | .iarr _ =>
    ints 0 4
    say s!"const char* hk_r{i} = {field b 2};\n"
    int (field s!"hk_r{i}" 0) s!"hk_l{i}" s!"hk_lm{i}"
    int (field s!"hk_r{i}" 1) s!"hk_h{i}" s!"hk_hm{i}"
  | .uint false => ints 2 4
  | .uint true => ints 3 8
  | _ => reals 0 1 2

/-! ### The arithmetic of the test -/

/-- Add the condition `c` to the flag of an overflow, at once: without the empty `__asm__` the compiler keeps the conditions of the
test apart, each a byte on the stack (some ten stores per launch, which wait behind those of the launch before), until it
branches on them one by one. -/
def overflow (c : String) : String := s!"hk_ov |= {c}; __asm__(\"\" : \"+r\"(hk_ov));"

/-- The product. -/
def mul (a b : String) : M String :=
  if a == "0" || b == "0" then return "0"
  else if a == "1" then return b
  else if b == "1" then return a
  else named s!"{a}*{b}" fun n => say s!"uint64_t {n}; {overflow s!"__builtin_mul_overflow({a}, {b}, &{n})"}\n"

/-- The sum. -/
def add (a b : String) : M String :=
  if a == "0" then return b
  else if b == "0" then return a
  else named s!"{a}+{b}" fun n => say s!"uint64_t {n}; {overflow s!"__builtin_add_overflow({a}, {b}, &{n})"}\n"

/-- The quotient rounded up, `(a - 1) / c + 1` with the operations of the natural numbers. -/
def cdiv (a c : String) : M String :=
  named s!"{a}/{c}" fun n => say s!"uint64_t {n} = {a} <= 1 || {c} == 0 ? 1 : ({a} - 1) / {c} + 1;\n"

/-- A coefficient. -/
def literal (c : Nat) : M String :=
  if c = 0 then return "0" else if c = 1 then return "1"
  else if c < 2 ^ 64 then return s!"{c}ull"
  else do say "hk_ov = 1;\n"; return "0"

/-- A magnitude that the launch read; `2 ^ 64 - 1` is an unknown one. -/
def magnitude (m : String) : M String :=
  named s!"|{m}|" fun n => say s!"uint64_t {n} = {m}; {overflow s!"{m} == ~(uint64_t)0"}\n"

/-- The value of an atom (`Kernel.atoms`); `elems` the elements of an output. -/
def atom (elems : Nat → M String) : Atom → M String
  | .groups => return "hk_ng"
  | .gdim j => elem "hk_g" j
  | .gaxis0 r => do
    let mut s := "1"
    for j in List.range' 1 (r - 1) do s ← mul s (← elem "hk_g" j)
    cdiv "hk_ng" s
  | .size b => return s!"hk_z{b}"
  | .dim b a => elem s!"hk_d{b}" a
  | .osize j => elems j
  | .param j => magnitude s!"hk_m{j}"
  | .erange b => do
    let l ← magnitude s!"hk_lm{b}"
    let h ← magnitude s!"hk_hm{b}"
    word s!"{l} > {h} ? {l} : {h}"
  | .loc _ | .gix _ _ => return "0"
  | .mul a b => do mul (← atom elems a) (← atom elems b)
  | .cdiv a c => do cdiv (← atom elems a) (← atom elems c)

/-- The value of a polynomial (`Bound.Poly.eval`). -/
def poly (elems : Nat → M String) (ts : List (Mono × Nat)) : M String := do
  let mut s := "0"
  for (m, c) in ts do
    let mut t ← literal c
    for a in m do t ← mul t (← atom elems a)
    s ← add s t
  return s

/-- A condition (`InBounds.Cond.holds`). -/
def cond (elems : Nat → M String) : InBounds.Cond → M String
  | .any alts => do
    let xs ← alts.mapM fun s => do return s!"{← poly elems s.neg.terms} <= {← poly elems s.pos.terms}"
    return if xs.isEmpty then "0" else "(" ++ " || ".intercalate xs ++ ")"
  | .param j => return s!"((int64_t)hk_v{j} >= 0 && hk_m{j} >> 63 == 0)"
  | .elems b => return s!"((int64_t)hk_l{b} >= 0 && hk_lm{b} >> 63 == 0)"

/-- The elements of the output `j`, of which `widths[j]` scalars make one, rounded `up` or down; none of an output that
the kernel does not have. -/
def elems (widths : List Nat) (up : Bool) (j : Nat) : M String :=
  match widths[j]? with
  | none => return "0"
  | some 0 => return "0"
  | some 1 => return s!"hk_o{j}"
  | some w => word (if up then s!"(hk_o{j} + {w - 1}) / {w}" else s!"hk_o{j} / {w}")

/-- The statements of `x` for the inside of a block of C: the names they make are not used after it. -/
def inBlock (x : M Unit) : M Unit := do
  let names := (← get).names
  x
  modify fun c => { c with names := names }

/-- **The test** (see the module documentation): `hk_res` is the verdict. The lists of conditions are tried one after the
other until one holds (`Kernel.condsHold`); what only a later list reads is computed when the ones before it failed. -/
def test (pl : Plan) : M Unit := do
  match pl.bound with
  | none => say "hk_res = 0;\n"
  | some q =>
    let b ← poly (elems pl.owidths true) q.terms
    if let some r := pl.grid then say s!"hk_ok &= hk_gn <= {r};\n"
    say s!"hk_ok &= !hk_ov && (uint64_t){b} >> 63 == 0;\n"
    match pl.conds with
    | none => say "hk_res = hk_ok;\n"
    | some [] => say "hk_res = hk_ok;\n"
    | some (cs :: alts) =>
      -- a number read for a later list may itself fail the test (`hk_ok`)
      let holds (cs : List InBounds.Cond) : M Unit := do
        let xs ← cs.mapM (cond (elems pl.owidths false))
        say s!"hk_res = !hk_ok ? 0 : ({" && ".intercalate ("!hk_ov" :: xs)}) ? 2 : 1;\n"
      holds cs
      for cs in alts do
        say "if (hk_res == 1) {\n"
        inBlock (holds cs)
        say "}\n"

/-- About how many operations the launch is (`Kernel.work`), as an expression of C of type `double`. The numbers of the launch are
those that the test read. -/
def work (elems : Nat → M String) : Work → M String
  | .lit n => return s!"{n}."
  | .atom a => return s!"(double){← atom elems a}"
  | .add a b => return s!"({← work elems a} + {← work elems b})"
  | .mul a b => return s!"({← work elems a} * {← work elems b})"
  | .div a c => return s!"({← work elems a} / {c}.)"

/-- Write the work of the launch into the context: the groups times the operations of one, at most `2 ^ 63`. A guess for the team
only. After the test, whose flag of an overflow the atoms share. -/
def writeWork (k : Kernel) (pl : Plan) : M Unit := do
  say s!"double hk_w = (double)hk_ng * {← work (elems pl.owidths false) k.work}; hk_c[3] = hk_w < 9e18 ? (uint64_t)hk_w : 1ull << 63;\n"

/-! ### The entry -/

/-- The position of the first word of the small array `i` among `small`. -/
def smallPos (k : Kernel) (i : Nat) : Nat := ((k.sig.params.take i).map smallWidth).sum

/-- The word of an argument of the launch that does not depend on the storages of the outputs. -/
def slot (k : Kernel) (a : LaunchArg) : M String :=
  match a.role with
  | .output _ | .inBounds => return "0"
  | .outputSize j => return s!"hk_o{j}"
  | .input i => return s!"(uint64_t)(size_t)(hk_x{i} + 24)"
  | .inputSize i => return s!"hk_z{i}"
  | .inputDim i a => elem s!"hk_d{i}" a
  | .groups => return "hk_ng"
  | .gridDim a => elem "hk_g" a
  | .param i c =>
    if smallWidth (k.sig.params.getD i .real) = 0 then return s!"hk_v{i}"
    else return s!"((const uint64_t*)hk_a[5])[{smallPos k i + c}]"

/-- The phase `0`; `args` the arguments of a launch (`Kernel.launchSig`). -/
def prepare (k : Kernel) (args : List LaunchArg) (pl : Plan) (p : Prec) : M Unit := do
  say <| "uint64_t (*hk_big)(const char*, uint64_t*) = (uint64_t (*)(const char*, uint64_t*))(size_t)hk_a[6]; (void)hk_big;\n" ++
    "const char* hk_pt = (const char*)hk_a[1]; const char* hk_bt = (const char*)hk_a[2]; (void)hk_pt; (void)hk_bt;\n" ++
    "const char* hk_g = (const char*)hk_a[3]; const char* hk_y0 = (const char*)hk_a[4];\n" ++
    "size_t hk_ok = 1, hk_ov = 0;\n"
  walk "hk_pt" "hk_q" k.sig.params.length
  (k.sig.params.zipIdx).forM fun (ty, i) => param p i ty
  walk "hk_bt" "hk_b" k.sig.bufs.length
  (k.sig.bufs.zipIdx).forM fun (ty, i) => buf i ty
  -- the sizes of the outputs, in scalars
  (List.range k.sig.outs.length).forM fun j =>
    say <| s!"uint64_t hk_o{j} = 0; const char* hk_y{j + 1} = hk_y{j}; if (!{isSmall s!"hk_y{j}"}) \{ " ++
      s!"hk_o{j} = *(const size_t*)({field s!"hk_y{j}" 0} + 8) / {(cReal p).2}; hk_y{j + 1} = {field s!"hk_y{j}" 1}; } (void)hk_y{j + 1};\n"
  -- the number of the axes of the grid, and the product of its extents
  say <| s!"uint64_t hk_gn = 0, hk_ng = 1; for (const char* hk_i = hk_g; !{isSmall "hk_i"}; hk_i = {field "hk_i" 1}) \{ " ++
    s!"const char* hk_e = {field "hk_i" 0}; hk_gn++; " ++
    s!"if (!{isSmall "hk_e"} || __builtin_mul_overflow(hk_ng, {smallNat "hk_e"}, &hk_ng)) \{ hk_ok = 0; hk_ng = 0; break; } } (void)hk_gn;\n"
  say "hk_c[0] = hk_ng;\n"
  (args.zipIdx).forM fun (a, i) => do say s!"hk_c[{i + ctxHead}] = {← slot k a};\n"
  test pl
  writeWork k pl
  (args.zipIdx).forM fun (a, i) => do if a.role matches .inBounds then say s!"hk_c[{i + ctxHead}] = hk_res == 2;\n"

/-- The phase `1`. The inputs are the first arguments of a launch (`Kernel.launchSig`). `hk_sh` counts the outputs that are
the storage of an input; when there is none, the flag of a launch in bounds becomes `Codegen.flagOwn`: the storages of the
outputs are exclusive (`numlean_jit_finish`, `numlean_jit_launch_one`, `numlean_jit_launch_one_in` make them so before this
phase), so no input points into them, and the code may store the components of an element as it computes them. -/
def finish (k : Kernel) (args : List LaunchArg) : M Unit := do
  say "const char* hk_y0 = (const char*)hk_a[1]; const char* hk_i0 = (const char*)hk_a[2]; uint64_t hk_sh = 0;\n"
  (List.range k.sig.outs.length).forM fun j => do
    say <| s!"uint64_t hk_o{j} = 0; const char* hk_y{j + 1} = hk_y{j}; const char* hk_i{j + 1} = hk_i{j}; (void)hk_i{j + 1};\n" ++
      s!"if (!{isSmall s!"hk_y{j}"}) \{ hk_o{j} = (uint64_t)(size_t)({field s!"hk_y{j}" 0} + 24); hk_y{j + 1} = {field s!"hk_y{j}" 1};\n" ++
      s!"  if (!{isSmall s!"hk_i{j}"}) \{ uint64_t hk_e = {smallNat (field s!"hk_i{j}" 0)}; hk_i{j + 1} = {field s!"hk_i{j}" 1}; " ++
      s!"if (hk_e != 0) hk_sh++; " ++
      s!"if (hk_e - 1 < {k.sig.bufs.length}u) hk_c[hk_e + {ctxHead - 1}] = hk_o{j}; } } (void)hk_y{j + 1};\n"
    (args.zipIdx).forM fun (a, i) => do if a.role == .output j then say s!"hk_c[{i + ctxHead}] = hk_o{j};\n"
  (args.zipIdx).forM fun (a, i) => do
    if a.role matches .inBounds then
      say s!"if (hk_sh == 0 && hk_c[{i + ctxHead}] == 1) hk_c[{i + ctxHead}] = {Codegen.flagOwn};\n"

/-- The number of integers that a launch on operands can pass (`NumLean.KernelLang.Operands.ints`). -/
def maxInts : Nat := 8

/-- The number of buffers that a launch on operands can pass (`NumLean.KernelLang.Operands.ins`). -/
def maxBufs : Nat := 3

/-- **The kernel can be launched on operands** (`KernelOps.launchOperands`, `Run/Operands.lean`): its parameters are a real or none,
then integers, its buffers are of reals, and it has one output of reals. -/
def operandsOK (k : Kernel) : Bool :=
  let ints := match k.sig.params with
    | .real :: ps => ps
    | ps => ps
  ints.length ≤ maxInts && ints.all (fun | .int => true | _ => false) &&
    k.sig.bufs.length ≤ maxBufs && k.sig.bufs.all (fun | .real => true | _ => false) &&
    (match k.sig.outs with | [] | [.real] => true | _ => false)

/-- The phase `2`: the launch on the operands `hk_a`, for a kernel with `operandsOK`; `args` and `pl` as in `prepare`, `b` the name
of the body. What `prepare` reads from the tuples is a word here, under the same names. The result is the address of the body,
`0` when this launch is not run by compiled code. -/
def operands (k : Kernel) (args : List LaunchArg) (pl : Plan) (p : Prec) (b : String) : M Unit := do
  -- `volatile`: each word is read by itself. Two words read as one vector, just written one by one, cannot be taken from the store
  -- buffer of the CPU: the load waits until the stores of the launch before have left it (10 ns and more)
  say <| "const volatile uint64_t* hk_w2 = hk_a;\n" ++
    "uint64_t (*hk_big)(const char*, uint64_t*) = (uint64_t (*)(const char*, uint64_t*))(size_t)hk_w2[1]; (void)hk_big;\n" ++
    "const char* hk_y = (const char*)hk_w2[2]; size_t hk_ok = 1, hk_ov = 0;\n"
  -- the lists of extents have one element, whose value is a word
  let one (l e : String) : M Unit := do
    say s!"const char* {l} = (const char*)(size_t)1; (void){l};\n"
    modify fun c => { c with names := c.names.insert s!"{l}[0]" e }
  let reals := match k.sig.params with | .real :: _ => 1 | _ => 0
  (k.sig.params.zipIdx).forM fun (ty, i) => match ty with
    | .real => say s!"uint64_t hk_v{i} = hk_w2[5];\n"
    | _ => do
      say s!"const char* hk_q{i} = (const char*)hk_w2[{6 + (i - reals)}];\n"
      int s!"hk_q{i}" s!"hk_v{i}" s!"hk_m{i}"
  (List.range k.sig.bufs.length).forM fun i => do
    say s!"uint64_t hk_z{i} = hk_w2[{6 + maxInts + 2 * i}]; const char* hk_x{i} = (const char*)hk_w2[{7 + maxInts + 2 * i}];\n"
    one s!"hk_d{i}" s!"hk_z{i}"
  say <| s!"uint64_t hk_o0 = *(const size_t*)(hk_y + 8) / {(cReal p).2}; " ++
    "uint64_t hk_gn = hk_w2[3], hk_ng = hk_w2[4]; (void)hk_gn; hk_c[0] = hk_ng;\n"
  one "hk_g" "hk_ng"
  (args.zipIdx).forM fun (a, i) => do
    let v ← if a.role matches .output _ then pure "(uint64_t)(size_t)(hk_y + 24)" else slot k a
    say s!"hk_c[{i + ctxHead}] = {v};\n"
  test pl
  writeWork k pl
  (args.zipIdx).forM fun (a, i) => do if a.role matches .inBounds then say s!"hk_c[{i + ctxHead}] = hk_res == 2;\n"
  -- the verdict, as the phase `0` keeps it (`numlean_jit_launch_on` counts the launches with bounds tests)
  say "hk_c[1] = hk_res;\n"
  say s!"extern uint8_t {b}(size_t, size_t, size_t); hk_res = hk_res ? (size_t)&{b} : 0;\n"

/-- The statements of a program. -/
def write (x : M Unit) : String := String.join (x.run {}).2.lines.reverse

end Entry

open Entry

/-- **The entry of the kernel `k` at the precision `p`** (see the module documentation), `pl` the plan of `k`
(`Host.Plan.of k`), `b` the C name of the function of the body. -/
def entryPiece (k : Kernel) (pl : Plan) (p : Prec) (b : String) : String :=
  let args := k.launchArgs
  "({\nconst uint64_t* hk_a = (const uint64_t*)#1; uint64_t* hk_c = (uint64_t*)(size_t)hk_a[0]; size_t hk_res = 0; (void)#3;\n" ++
  "if (#2 == 2) {\n" ++ (if operandsOK k then write (operands k args pl p b) else "") ++
  "} else if (#2 == 0) {\n" ++ write (prepare k args pl p) ++
  "} else {\n" ++ write (finish k args) ++
  s!"extern uint8_t {b}(size_t, size_t, size_t); hk_res = (size_t)&{b};\n}\nhk_res;\n})"

/-- The number of words of the context of a launch of `k`. -/
def ctxWords (k : Kernel) : Nat := k.launchArgs.length + ctxHead

/-- **The components of the parameters that are small arrays**, in the order in which the entry reads them from `small`:
whether it is a real, the number of the parameter, the component. -/
def smallSlots (k : Kernel) : List (Bool × Nat × Nat) :=
  k.sig.params.zipIdx.flatMap fun (ty, i) => (List.range (smallWidth ty)).map fun c =>
    (match ty with | .arr _ => true | _ => false, i, c)

end NumLean.KernelLang.Host.Jit
