/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Init.System.IO
public import Std.Data.HashMap

/-!
# The reference semantics at run time: a stop, or an opt-in

A launch of a kernel that has no compiled code for its numbers (the integers of the launch may not fit 64 bits, a
buffer of integers is not stored as the compiled code reads it, the grid has more axes than the code serves, the
member of a family is not compiled, the kernel calls a primitive that no backend prints, …) can still compute its
value: the reference semantics of the kernel language (`Kernel.evalTensor`, the interpreter). That value is the
logical value of the launch, so running it is sound, but it is slower than compiled code by orders of magnitude,
and a program that falls back to it silently looks hung. So **a fall-back stops the program**, with a message that
names the launch, the reason and the opt-in, unless the opt-in is given:

* `runSemantics what why f`: logically `f ()`, the semantics. At run time (`runSemanticsImpl`): with the
  environment variable `NUMLEAN_ALLOW_SEMANTICS=1`, prints a line on standard error and computes `f ()`;
  without it, prints `semanticsStop what why` on standard error and **exits the process with code 1**.
* `runSemanticsLarge work what why f`: the same for the backend that is the interpreter itself (the default
  `KernelOps` instance, `instKernelOpsDefault`, `Kernel/Run/Launch.lean`) and for the host's refusals: a launch of at
  most `semanticsSmall` work items runs the semantics (tests, `#eval` of small examples, a kernel run on the host
  without a backend), `runSemanticsSmall`; a larger one is a fall-back as above.
* `runSemanticsSmall what why f`: logically `f ()`. It is not silent (`docs/design/kernels.md`, "No silent
  fall-backs"): every launch is counted under `what ()` (`interpretedLaunches`, in `BaseIO`); under `NUMLEAN_JIT=warn`
  the first one of each `what` prints `smallRunMessage` on standard error; and with `NUMLEAN_STRICT_COMPILED=1` it is a
  fall-back as `runSemantics` (a stop, unless `NUMLEAN_ALLOW_SEMANTICS=1`).

What is not gated: the size dispatch of the host (`Host.Choice`, `Host/Dispatch.lean`), which runs NumLean's own
generic loops below a tuned size (fast compiled Lean code, not the interpreter), and the compiled kernels' own
choices between texts.

**Soundness.** The logical value of `runSemantics what why f` is `f ()`, and the code either returns `f ()` or
returns nothing (the process ends before it returns). An evaluation that does not return proves nothing: a proof
by `native_decide` or a `#guard` whose evaluation stops makes the process that elaborates it exit, and the module
does not build. The environment variable is not a value of the logic (no definition's value depends on it): it
only decides whether `f ()` is computed. So no two modules can see two values of anything through it, unlike a
constant read from the environment when a program starts (`Kernel/TuningFiles.lean`).

**Interpreter contexts.** The elaborator of Lean (`#eval`, `#guard`, `native_decide`) runs the same code: a
fall-back there ends the process of `lean` with the message (the module fails to build; in an editor the file's
worker stops and shows the message). Give the opt-in to `lake build` (`NUMLEAN_ALLOW_SEMANTICS=1 lake build`, or to
the editor's environment) to evaluate such terms anyway.

The count is a state of the process, read in `BaseIO` (`interpretedLaunches`): no value of the logic depends on it,
as on the variables. The trusted parts are `runSemanticsImpl` and `runSemanticsSmallImpl` (`implemented_by`,
`scripts/trusted_sites.txt`).
-/

@[expose] public section

namespace NumLean.KernelLang

/-- **The environment variable of the opt-in**: `NUMLEAN_ALLOW_SEMANTICS=1` runs the semantics where a launch has
no compiled code, instead of stopping the program. -/
def allowSemanticsVar : String := "NUMLEAN_ALLOW_SEMANTICS"

/-- **Whether the opt-in is given**: `NUMLEAN_ALLOW_SEMANTICS` is `1`. Read at every fall-back (a fall-back is
slow anyway), so that nothing about it is a constant of the program. -/
def semanticsAllowed : BaseIO Bool := do
  return (← IO.getEnv allowSemanticsVar) == some "1"

/-- **The message of a stop**: what launch, why it has no compiled code, and the opt-in. -/
def semanticsStop (what why : String) : String :=
  s!"NumLean: {what} has no compiled code for this launch: {why}.\n" ++
  "NumLean: running the reference semantics of the kernel language instead (its interpreter) would compute the " ++
  "same value, many times slower; the program stops. To run it anyway (sound, slow), set " ++
  s!"{allowSemanticsVar}=1 (docs/design/overview.md, \"Fall-backs to the semantics\")."

/-- The line printed when the opt-in runs the semantics. -/
def semanticsRunMessage (what why : String) : String :=
  s!"NumLean: {what} has no compiled code for this launch ({why}): running the reference semantics, which is " ++
  s!"slow ({allowSemanticsVar}=1)"

/-- Prints the stop and ends the process with exit code 1 (`IO.Process.exit` does not return). What the program
printed before is flushed first: an exit does not flush the buffered standard output. -/
def stopProgram {α : Type} (msg : String) : IO α := do
  try (← IO.getStdout).flush catch _ => pure ()
  try IO.eprintln msg catch _ => pure ()
  IO.Process.exit 1

/-- **The implementation of `runSemantics`** (trusted). Logical definition: `runSemantics what why f = f ()`.
With the opt-in it prints `semanticsRunMessage` and returns `f ()`; without it, it prints `semanticsStop` and ends
the process (`IO.Process.exit 1`), returning nothing; should that return, it computes `f ()`. **Sound because** it
returns `f ()` or nothing: no evaluation observes another value. -/
unsafe def runSemanticsImpl {α : Type} (what : Unit → String) (why : Unit → String) (f : Unit → α) : α :=
  if unsafeBaseIO semanticsAllowed then
    dbgTrace (semanticsRunMessage (what ()) (why ())) f
  else
    -- the value of the stop is used, so that the compiler keeps the call
    match unsafeIO (stopProgram (α := α) (semanticsStop (what ()) (why ()))) with
    | .ok a => a
    | .error _ => f ()

/-- **A launch that runs the reference semantics `f ()`** because it has no compiled code: `what` names the launch
(the kernel, the operation), `why` the reason. Logically `f ()`; at run time a stop of the program unless the opt-in
`NUMLEAN_ALLOW_SEMANTICS=1` is given (see the module documentation). Not inlined: the code of a launch that runs
compiled code does not contain the interpreter. -/
@[noinline, implemented_by runSemanticsImpl]
def runSemantics {α : Type} (what : Unit → String) (why : Unit → String) (f : Unit → α) : α := f ()

/-- **The size up to which the interpreter runs without a stop** as a backend of its own (`runSemanticsLarge`):
`2 ^ 16` work items, a fraction of a second of the interpreter for the kernels of the library. -/
def semanticsSmall : Nat := 2 ^ 16

/-- **The environment variable of the strict mode**: `NUMLEAN_STRICT_COMPILED=1` makes a small launch by the
interpreter (`runSemanticsSmall`) a fall-back as a large one: a stop, unless `NUMLEAN_ALLOW_SEMANTICS=1`. -/
def strictCompiledVar : String := "NUMLEAN_STRICT_COMPILED"

/-- **Whether the strict mode is on**: `NUMLEAN_STRICT_COMPILED` is `1`. Asked by every small launch of the interpreter;
the compiler may make the read a closed term and do it once per process, which is the same for a variable that a program
does not change. -/
def strictCompiled : BaseIO Bool := do
  return (← IO.getEnv strictCompiledVar) == some "1"

/-- **The interpreted launches of the process**: per description of a launch (`what` of `runSemanticsSmall`), the
number of launches of at most `semanticsSmall` work items that ran the interpreter, and the reason of the first. -/
initialize interpretedRef : IO.Ref (Std.HashMap String (Nat × String)) ← IO.mkRef {}

/-- **The launches that ran the interpreter** since the start of the process, each description with the number of
its launches, the most frequent first (ties by the description): a test or a benchmark asserts it empty after a
run of compiled code. Launches of more than `semanticsSmall` work items are not here: they stop the program, or run
with a line of their own under `NUMLEAN_ALLOW_SEMANTICS=1`. -/
def interpretedLaunches : BaseIO (List (String × Nat)) := do
  let m ← interpretedRef.get
  let l := m.toList.map fun (w, (n, _)) => (w, n)
  return (l.toArray.qsort fun a b => a.2 > b.2 || (a.2 == b.2 && a.1 < b.1)).toList

/-- The reason of the first interpreted launch of each description, as `interpretedLaunches` orders them. -/
def interpretedReasons : BaseIO (List (String × String)) := do
  let m ← interpretedRef.get
  return ((m.toList.map fun (w, (_, r)) => (w, r)).toArray.qsort fun a b => a.1 < b.1).toList

/-- Forget the interpreted launches counted so far (for a test that counts the launches of one phase). -/
def resetInterpretedLaunches : BaseIO Unit := interpretedRef.set {}

/-- The line printed at the first interpreted launch of a description under `NUMLEAN_JIT=warn`. -/
def smallRunMessage (what why : String) : String :=
  s!"NumLean: {what} runs the reference semantics (the interpreter, many times slower than compiled code): {why}; " ++
  s!"counted in `interpretedLaunches`, a stop with {strictCompiledVar}=1"

/-- Count a launch under `what` (computed here, at every launch: a description must be cheap to give again, as
`Host.Jit.describe`, which keeps the text of a kernel per kernel object); the result: it is the first of its description. -/
def countInterpreted (what why : Unit → String) : BaseIO Bool := do
  let w := what ()
  interpretedRef.modifyGet fun m => match m.get? w with
    | some (n, r) => (false, m.insert w (n + 1, r))
    | none => (true, m.insert w (1, why ()))

/-- **The implementation of `runSemanticsSmall`** (trusted). Logical definition: `runSemanticsSmall what why f = f ()`.
In the strict mode it is `runSemanticsImpl`; otherwise it counts the launch (`countInterpreted`), prints
`smallRunMessage` at the first launch of a description under `NUMLEAN_JIT=warn`, and returns `f ()`. **Sound because**
it returns `f ()` or nothing, as `runSemanticsImpl`. -/
unsafe def runSemanticsSmallImpl {α : Type} (what : Unit → String) (why : Unit → String) (f : Unit → α) : α :=
  if unsafeBaseIO strictCompiled then
    runSemanticsImpl what (fun _ => s!"{why ()} ({strictCompiledVar}=1: a launch of any size stops)") f
  else
    let first := unsafeBaseIO (countInterpreted what why)
    if first && unsafeBaseIO (return (← IO.getEnv "NUMLEAN_JIT") == some "warn") then
      dbgTrace (smallRunMessage (what ()) (why ())) f
    else f ()

/-- **A small launch that runs the reference semantics `f ()`**, of at most `semanticsSmall` work items: `what` names
the launch, `why` the reason. Logically `f ()`; at run time counted, reported under `NUMLEAN_JIT=warn`, and a stop
under `NUMLEAN_STRICT_COMPILED=1` (see the module documentation). Not inlined, as `runSemantics`. -/
@[noinline, implemented_by runSemanticsSmallImpl]
def runSemanticsSmall {α : Type} (what : Unit → String) (why : Unit → String) (f : Unit → α) : α := f ()

/-- The reason of a stop of a large launch: `why` and the size. -/
def largeWhy (work : Nat) (why : Unit → String) : Unit → String := fun _ =>
  s!"{why ()}; and the launch has {work} work items, more than {semanticsSmall} (`semanticsSmall`), up to which the " ++
    "interpreter runs without a stop"

/-- **A launch by the interpreter as a backend** (the default `KernelOps` instance, the host's refusals): `f ()` by
`runSemanticsSmall` when the launch has at most `semanticsSmall` work items (`work`), otherwise `runSemantics`.
Logically `f ()`. `why` is the reason without the size; the stop adds it. -/
@[inline] def runSemanticsLarge {α : Type} (work : Nat) (what : Unit → String) (why : Unit → String)
    (f : Unit → α) : α :=
  if work ≤ semanticsSmall then runSemanticsSmall what why f
  else runSemantics what (largeWhy work why) f

/-- **The implementation of `runSemanticsLargeBy`** (trusted): `runSemanticsLarge` with the description that the action
`what` gives, read only where the description is used (the count, a line, a stop). Logical definition: `f ()`. Sound as `runSemanticsLarge`: the action decides only what is printed
and counted. -/
unsafe def runSemanticsLargeByImpl {α : Type} (work : Nat) (what : BaseIO String) (why : Unit → String)
    (f : Unit → α) : α :=
  runSemanticsLarge work (fun _ => unsafeBaseIO what) why f

/-- **`runSemanticsLarge` with a description that is an action**: for a backend whose description of a kernel is a state of
the process (the default `KernelOps`, which names a kernel as the host's JIT does once it is loaded,
`KernelLang.defaultWhat`). Logically `f ()`. -/
@[noinline, implemented_by runSemanticsLargeByImpl]
def runSemanticsLargeBy {α : Type} (work : Nat) (what : BaseIO String) (why : Unit → String) (f : Unit → α) : α := f ()

end NumLean.KernelLang
