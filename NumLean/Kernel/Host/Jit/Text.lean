/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.Body
public import NumLean.Kernel.Host.Jit.Entry
public import NumLean.Kernel.Host.Jit.Digest

/-!
# The text of a JIT kernel, and its key

`Host.Jit.text k p t` is **the stand-alone C text of the kernel `k` at the precision `p`**, for the CPU target `t`
(the default when empty): one translation unit,
without `#include` (the C compiler of the Lean toolchain finds no header of the C library), that defines

* `uint8_t numlean_jit_body(size_t ctx, size_t lo, size_t hi)`: the groups `lo, …, hi - 1` of a launch, the text
  `Host.bodyText k p .i64` (`Host/Jit/Body.lean`) with its three placeholders bound to the
  three arguments: the arguments of the launch are read from the context array `ctx`, one `uint64_t` per argument
  of `Kernel.launchSig k`;
* `size_t numlean_jit_entry(size_t args, size_t phase, size_t)`: **the entry** (`Host.Jit.entryPiece`,
  `Host/Jit/Entry.lean`), which reads the arguments of a launch from Lean's objects, tests the launch and writes the
  context array. It is what the library exports, and what the table of the process holds;
* `void numlean_jit_init(void* const* fns, size_t n)`: the functions of the process it calls (`Host.Jit.fnNames`).

**Nothing outside the text.** The C of a kernel calls the panic of the Lean runtime (`lean_internal_panic`, in the
check of the floating-point environment, `Dialect.hostGuards`) and, through the built-ins of the dialect, the
elementary functions of the C library (`exp`, `log`, `sin`, `cos`, `tanh`, `pow` and their `float` versions;
`Dialect.hostBuiltins`). Here every one of them is a pointer that `numlean_jit_init` sets from a table of the
process (`g_fns`, `c/numlean_jit.c`), and `__builtin_exp` … are macros that call through it, so the shared library
has no undefined symbol (a DLL of Windows may have none) and calls the very functions of the C library that the
precompiled kernels of the process call: the same bits. (`fabs`, `sqrt`, `fma` are instructions with `-mfma`.)
The only other difference with the precompiled text is the integers: the JIT compiles the text with 64-bit
integers only.

**The key** (`hashText`, `textKey`) is the SHA-256 digest (`Host/Jit/Digest.lean`) of the text for the default target; the target
is the other part of the key of the table of the process (`Host.Jit.tableKey`), since the texts of a kernel for two targets differ by the pragmas of
the target only. The table maps keys to entries, the cache on disk is keyed by the digest of the key, the target, the flags and
the compiler (`Host.Jit.diskKey`, `Host/Jit/System.lean`). Who finds an entry by it:

* **an entry of the JIT** has its text beside it: a lookup in the table compares the text (`Host.Jit.find`), and a library
  holds its own text (`textSymbol`), which the load compares on the open library (`Host.Jit.loadChecked`). A text with the
  key of another finds no entry in the table (the first entry stays), finds on disk the library of the other text
  (refused), and is compiled into a library of its own, opened at its own path (`Tests/Kernel/Host/JitCore.lean`,
  `caseCollision`, two texts forced onto one key);
* **an entry that a module registered** has the key alone (`Host.Jit.registerDigest`): the text would be in every program, more than
  the code itself (SciLeanAMR's 139 kernels: 117 MB of texts beside 11 MB of code). Here the digest is believed to identify the
  text: no two different texts of kernels have one SHA-256 digest.

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Jit

/-- **The functions of the process that a JIT kernel calls**, in the order of the table `g_fns` of
`c/numlean_jit.c`: the name in the text, the name of the pointer, its C type. -/
def fnNames : List (String × String × String) :=
  [("lean_internal_panic", "hk_fn_panic", "void (*)(const char*)"),
   ("__builtin_exp", "hk_fn_exp", "double (*)(double)"), ("__builtin_expf", "hk_fn_expf", "float (*)(float)"),
   ("__builtin_log", "hk_fn_log", "double (*)(double)"), ("__builtin_logf", "hk_fn_logf", "float (*)(float)"),
   ("__builtin_sin", "hk_fn_sin", "double (*)(double)"), ("__builtin_sinf", "hk_fn_sinf", "float (*)(float)"),
   ("__builtin_cos", "hk_fn_cos", "double (*)(double)"), ("__builtin_cosf", "hk_fn_cosf", "float (*)(float)"),
   ("__builtin_tanh", "hk_fn_tanh", "double (*)(double)"), ("__builtin_tanhf", "hk_fn_tanhf", "float (*)(float)"),
   ("__builtin_pow", "hk_fn_pow", "double (*)(double, double)"),
   ("__builtin_powf", "hk_fn_powf", "float (*)(float, float)")]

/-- The declaration of a pointer of type `ty` (a type of pointer to function, `r (*)(a)`) named `v`. -/
def ptrDecl (ty v : String) : String :=
  match ty.splitOn "(*)" with
  | [r, a] => s!"{r}(*{v}){a}"
  | _ => s!"{ty} {v}"

/-- **The prelude of the text**: the fixed-width types, the pointers of the functions of the process, the panic
and the elementary functions through them, and `numlean_jit_init`. -/
def prelude : String :=
  let decls := fnNames.map fun (_, v, ty) => s!"static {ptrDecl ty v};\n"
  let sets := fnNames.zipIdx.map fun ((_, v, ty), i) => s!"  {v} = ({ty})hk_fns[{i}];\n"
  let macros := (fnNames.drop 1).map fun (b, v, _) => s!"#define {b}(...) {v}(__VA_ARGS__)\n"
  "/* NumLean: a kernel compiled at run time (NumLean/Kernel/Host/Jit/Text.lean) */\n" ++
  "typedef __UINT8_TYPE__ uint8_t;\ntypedef __UINT32_TYPE__ uint32_t;\ntypedef __UINT64_TYPE__ uint64_t;\n" ++
  "typedef __INT32_TYPE__ int32_t;\ntypedef __INT64_TYPE__ int64_t;\ntypedef __SIZE_TYPE__ size_t;\n" ++
  "typedef __PTRDIFF_TYPE__ ptrdiff_t;\n" ++
  String.join decls ++
  "__attribute__((noreturn)) static void lean_internal_panic(const char* m) { hk_fn_panic(m); __builtin_trap(); }\n" ++
  String.join macros ++
  s!"__attribute__((visibility(\"default\"))) void numlean_jit_init(void* const* hk_fns, size_t hk_n) \{\n" ++
  s!"  if (hk_n < {fnNames.length}) __builtin_trap();\n" ++
  String.join sets ++ "}\n"

/-- The target `t` with only the characters of a list of features (`avx512f`, `avx2,fma`): what the text of a
build for wider vectors may contain. -/
def targetChars (t : String) : String :=
  String.ofList (t.toList.filter fun c => c.isAlphanum || c == ',' || c == '.' || c == '_')

/-- The bytes of `s` from `start` on after `out`, with the holes `#1`, `#2`, `#3` replaced by `hk_a1`, `hk_a2`, `hk_a3`; the
bytes from `start` to `i` have no hole. The bytes between two holes are copied at once. -/
def bindFrom (s : ByteArray) (start i : Nat) (out : ByteArray) : ByteArray :=
  if h : i < s.size then
    if s[i] == 35 then
      let d := if h' : i + 1 < s.size then s[i + 1] else 0
      if 49 ≤ d && d ≤ 51 then
        let out := s.copySlice start out out.size (i - start) false
        bindFrom s (i + 2) (i + 2) (((((out.push 104).push 107).push 95).push 97).push d)
      else bindFrom s start (i + 1) out
    else bindFrom s start (i + 1) out
  else s.copySlice start out out.size (s.size - start) false
termination_by s.size - i

/-- A piece with its holes bound to the arguments `hk_a1`, `hk_a2`, `hk_a3` of a C function, in one pass
(`String.replace` takes about 100 ns a byte, most of the time of a first launch of a registered kernel). -/
def bindHoles (s : String) : String :=
  (String.fromUTF8? (bindFrom s.toUTF8 0 0 (ByteArray.emptyWithCapacity (s.utf8ByteSize + s.utf8ByteSize / 8)))).getD ""

/-- The name of the function of the body in the text of the JIT. -/
def bodyName : String := "numlean_jit_body"

/-- The text of a kernel for the target `t` from its pieces with their holes bound (`bindHoles`): the body, and the entry
for the body `bodyName`. -/
def textOfBound (body entry t : String) : String :=
  let t := targetChars t
  prelude ++
  (if t.isEmpty then "" else
    s!"#pragma clang attribute push(__attribute__((target(\"{t}\"))), apply_to=function)\n") ++
  s!"static uint8_t {bodyName}(size_t hk_a1, size_t hk_a2, size_t hk_a3) \{\n  return {body};\n}\n" ++
  (if t.isEmpty then "" else "#pragma clang attribute pop\n") ++
  "__attribute__((visibility(\"default\"))) size_t numlean_jit_entry(size_t hk_a1, size_t hk_a2, size_t hk_a3) {\n" ++
  s!"  return {entry};\n}\n"

/-- The text of a kernel for the target `t` from its pieces: the body, and the entry for the body `bodyName`. -/
def textOf (body entry t : String) : String := textOfBound (bindHoles body) (bindHoles entry) t

/-- **The stand-alone C text of the kernel `k` at the precision `p`**, compiled for the target `t` of the C compiler
(empty: the default target of the package's build; otherwise a list of features, `avx512f` or `avx2,fma`, the
attribute `target` of GNU C by `#pragma clang attribute push`, as `Host/Jit/Register.lean` compiles one
build, `Host.pushTarget`). The body is the text of a group, so a target changes the instructions, not the
arithmetic or its order: every target has the bits of the default one (nothing is contracted,
`Dialect.hostGuards`). The entry is compiled for the default target. See the module documentation. -/
def text (k : Kernel) (p : Prec) (t : String := "") : String :=
  let c := k.guardedConds
  textOf (bodyText k p .i64 [] (.pure c)) (entryPiece k (Plan.of k c) p bodyName) t

/-- A byte of a text as it is written in a C string literal: printable ASCII as itself, except `"`, `\\` and `?`
(which could begin a trigraph); every other byte as three octal digits. -/
def cByte (b : UInt8) : String :=
  if b ≥ 0x20 && b < 0x7f && b != 0x22 && b != 0x5c && b != 0x3f then String.singleton (Char.ofNat b.toNat)
  else
    let n := b.toNat
    "\\" ++ String.ofList [Char.ofNat (48 + n / 64), Char.ofNat (48 + n / 8 % 8), Char.ofNat (48 + n % 8)]

/-- **The text of the library itself** (`numlean_jit_text`, `numlean_jit_text_len`): the bytes of `txt` and their
number, as two exported constants appended to the source that is compiled. `Host.Jit.loadChecked` compares them
with the text of the kernel: the library that is open is the library of that text (not the file next to it, which
another process may replace, and not the library that a `dlopen` of the same path gives back, which the process
may have loaded for another text). -/
def textSymbol (txt : String) : String :=
  let b := txt.toUTF8
  let body := String.join ((List.range b.size).map fun i => cByte (b.get! i))
  s!"__attribute__((visibility(\"default\"))) const char numlean_jit_text[] = \"{body}\";\n" ++
  s!"__attribute__((visibility(\"default\"))) const size_t numlean_jit_text_len = {b.size};\n"

/-- **The digest of a text**: SHA-256 of its bytes, 64 hexadecimal digits. -/
def hashText (s : String) : String := sha256 s.toUTF8

/-- **The key of a kernel** from the pieces of its text with their holes bound: the digest of its text for the default target. One
key serves every target: the target is named beside it (`Host.Jit.tableKey`), and it changes only the pragmas of the text. -/
def textKey (body entry : String) : String := hashText (textOfBound body entry "")

/-- The slot of a cell that holds the entry of a precision (`Host.Jit.Cell`); the body is two slots further. -/
def precSlot : Prec → USize
  | .f32 => 0
  | .f64 => 1

end NumLean.KernelLang.Host.Jit
