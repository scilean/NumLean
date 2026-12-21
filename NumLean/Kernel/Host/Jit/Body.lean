/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Codegen.Print

/-!
# The text of the body of a kernel

`Host.bodyText k p w`: the C of the groups `lo, …, hi - 1` of a launch (`Kernel.toHostCRange`), as the text of a function of three
words, `#1` the address of an array with one word per argument of the launch (`Kernel.launchSig`: the bits of a pointer, an integer
or a scalar), `#2` and `#3` the range. It is a GNU C statement expression in which `#1`, `#2`, `#3` are the placeholders of an inline
`extern` of Lean: a module that compiles the kernel declares it so (`Host/Jit/Register.lean`), and the JIT puts the names of the
arguments there (`Host/Jit/Text.lean`). The launch hands the function to the pool of threads (`Host/Par.lean`), or calls it for all
groups.

The text contains no `#` but the placeholders (`Host.textIssues`): the one preprocessor test of the generated code (that it is not
compiled with `-ffast-math` or `-ffinite-math-only`, `Dialect.hostGuards`) is spelled with the digraph `%:`.

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

/-- **The text of the body of a kernel** at the precision `p` with the integers `w`: the groups `#2, …, #3 - 1` of a launch whose
arguments are in the array at the address `#1`. It declares one C variable per argument of the launch and copies its value from the
array; its value is `0` (an `UInt8`). `istore`: the storage of the buffers of integers (`Ins.istore`; the default of the library's
texts). `conds`: the conditions of the kernel (`Kernel.lowerHostRange`), for a caller that has them. -/
def bodyText (k : Kernel) (p : Prec) (w : IntW) (istore : List (Nat × Bool) := [])
    (conds : Thunk k.GuardedConds := .mk fun _ => k.guardedConds) : String :=
  let x : PrintCfg := { d := .hostC, prec := p, w := w }
  let sig := k.launchArgs istore
  "({\n" ++
  s!"const uint64_t* hk_ctx = (const uint64_t*)#1; size_t {Codegen.rangeLoName} = #2; " ++
  s!"size_t {Codegen.rangeHiName} = #3;\n" ++
  String.join (sig.zipIdx.map fun (a, i) =>
    s!"{C.Param.print x { ty := a.ty, name := a.name }}; __builtin_memcpy(&{a.name}, &hk_ctx[{i}], sizeof {a.name});\n") ++
  k.toHostCRange p w istore conds ++ "(uint8_t)0;\n})"

/-- The number of occurrences of `#` in a text. -/
def holes (s : String) : Nat := (s.toList.filter (· == '#')).length

/-- **Why the text of the kernel cannot be an inline `extern`** (empty: it can): the code generator does not
print the kernel (`Kernel.codegenIssues`), or its text contains the character `#`, which is the placeholder of
an inline `extern`. `conds`: as for `bodyText`. -/
def textIssues (k : Kernel) (conds : Thunk k.GuardedConds := .mk fun _ => k.guardedConds) : List String :=
  k.codegenIssues ++
    (if holes (k.toHostC .f64 .i64 [] conds) == 0 && holes (k.toHostC .f32 .i32 [] conds) == 0 then []
     else ["a text with the character `#` (the placeholder of an inline `extern`)"])

end NumLean.KernelLang.Host
