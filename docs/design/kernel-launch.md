# One kernel launch: design and measurements

The design of the kernel launch that the stages `launch-table`, `jit-precompile`, `thin-ofFnK`, `thin-map` and
`ops-once` build, decided on a prototype (2026-12-14). The stage `launch-table` is built: "As built", next. The sections
after it are the prototype and its measurements; its code is in the history (`Benchmarks/Kernel/Host/LaunchProto*` at
90001f0e, with the collector `launch_precompile` that `jit-precompile` starts from).

## As built (`launch-table`)

* **The launch**: `Host.Jit.launchWith`, `launchNewWith` (`Host/Jit/Launch.lean`), logically the interpreter, behind the
  `KernelOps` of the host. They find the prepared kernel by the kernel object (a memo) and call its entry.
* **The entry** (`Host/Jit/Entry.lean`): C in the text of the kernel. It reads the Lean objects of the launch
  (`Tests/Kernel/Host/JitLayout.lean` pins their layout), decides the launch (`Host.verdict`, proved to imply the
  conditions: `Lemmas.verdict_sound`) and fills the arguments of the body. Integers of the generated code have 64 bits.
* **A range of work groups** runs as nested loops (`Codegen/Range.lean`), so a thread of a team runs the loops that a
  whole launch runs. The team is chosen in the launch (`Host/Team.lean`) from a count of the operations of the kernel.
* **Registration**: `kernel_precompile k₁, k₂ at Float64` (`Host/Jit/Register.lean`) compiles the texts with the module, whose
  initializer registers the entries. They are found before the disk and the compiler are asked, also with
  `NUMLEAN_JIT=off`. The kernels are named by hand.
* **The attribute** `@[jit_precompile Float32, Float64 (d := 2, 3)]` on a declaration (`Host/Jit/Precompile.lean`) finds the
  kernels that it launches (`Host/Jit/Collect.lean`) and registers them in the same way. It looks through the constants tagged
  `@[jit_unfold]` (`Run/JitUnfold.lean`), which the launches of `Run/`, `Tensor.ofFnK` and the operations of `Ops/` and
  `Complex/` are. Which declarations launch is recorded per module, for the warnings (decision 4).
* **`Kernel.memo fam a`** (`Run/Memo.lean`): the kernel `fam a`, made once per value of `a`, for a kernel with static arguments.
  It is reducible to `fam a`. The memo compares the whole of `fam` and `a`, so a family that captures a large object (a kernel)
  pays a walk over it at every launch; give what the kernel depends on as `a`. Keys that share a bucket of the memo all
  stay; a table holds 16384 entries, then the oldest goes. Only compiled code has the memo: under the interpreter of Lean
  `Kernel.memo fam a` is `fam a`, built at each launch.
* **A launch that stops** says why and which kernel: the family and its argument for `Kernel.memo`, the end of its C otherwise.

Measured with `hostKernelLaunchBench` on one performance core of an i7-1280P at load 1–2.5 of 20, the bits equal in every
row. The prototype (its binary at e457cf4e) ran in turns with it, four runs of each; a cell is the range of the runs.

| | extern | prototype | host launch | ratio to the extern | budget |
|---|---|---|---|---|---|
| `bz`, 1 | 440–469 ns | 215–243 ns | 308–330 ns | 0.66–0.75 | ≤ 1.3: met |
| `upd`, 1 | 633–680 ns | 549–628 ns | 571–623 ns | 0.84–0.98 | met |
| `value`, 1 | 891–954 ns | 133–147 ns | 177–192 ns | 0.19–0.22 | met |
| `value` by `Kernel.memo`, 1 | | | 277–304 ns | 0.29–0.34 | met |
| `bz`, 1000 | 1.54–1.65 µs | 1.28–1.53 µs | 1.43–1.52 µs | 0.87–0.99 | |
| `upd`, 1000 | 154–162 ns | 348–377 ns | 412–501 ns | 2.5–3.3 | fixed cost, see below |
| `value`, 1000 | 15.4–16.3 µs | 12.3–13.4 µs | 13.0–13.9 µs | 0.80–0.90 | |
| `bz`, 10⁶ | 1.19–1.24 ms | 1.14–1.23 ms (covered) | 1.20–1.30 ms | 0.97–1.09 | |
| `upd`, 10⁶ | 416–443 µs | 401–437 µs | 412–442 µs | 0.93–1.06 | |
| `value`, 10⁶ | 14.4–15.2 ms | 13.1–14.2 ms | 13.5–14.3 ms | 0.89–0.99 | |

**What the launch costs over the prototype** at `n = 1`: 44 ns for `value`, 80–90 ns for `bz`, about 20 ns for `upd`. The first
version of this stage cost 130, 170 and 100 ns more than the prototype: it took the kernel, its facts and the list of its
small arrays out of the prepared kernel at each launch, and the memo keeps that object for all threads, so each reference
is counted by two atomic operations; it made a closure for the memo; and the C of the JIT had the assertions of `lean.h`.
Now the facts are words of the cell, and the launch borrows. What is left, by a sampling profile (self time,
host launch − prototype, in ns, the sum scaled to the quickest run; `bz` is the covered launch with its axes given in both):

| part | `value` | `bz` | why it is there |
|---|---|---|---|
| the launch in Lean, its own code | +15 | +24 | choices that the prototype did not make: the sizes of the outputs, covered or not, small arrays, the verdict, the team |
| the reference to the prepared kernel | +13 | 0 | one atomic pair: the memo of the process may drop the kernel while the launch runs. In `bz` it is in the time of the other releases |
| objects of the launch: the list of the sizes of the outputs, the tuple of the outputs | +17 | +3 | one launch for any number of outputs; the prototype had one output |
| `finish`: each output made exclusive, the choice of one thread or a team; it frees the operands | +5 | +55 | outputs in place, teams. In `bz` about 47 of it is the release of the operands, see below |
| words of the cell and of the context | +6 | +5 | entry, flags, least size of a team: loads behind a call |
| the memo | +7 | 0 | the same lookup |
| reading and testing the operands, the body | −18 | −8 | |

The release of the operands of `bz` is work that the prototype does too (22 calls of `free` against 21, 22 allocations against 21),
and it takes 35–50 ns longer here. Releasing them in Lean in place of C does not change the time, and with the operands built
beforehand the launch of `bz` is only 25–35 ns over the prototype. Why the same calls are slower is not known.

**`upd` at `n = 1000`** is 250–340 ns over the extern launch. The prototype, which has the same layouts of
`Ops.update` to build and to test, is 190–220 ns over it: so most is the layouts and what any launch costs, and 60–120 ns is
this launch against the prototype. The row at `n = 1` says little about a launch: `tensorAxpy`, the extern there,
goes a direct way at `n = 1000` (35 ns over the launch on bare operands) and a slow one at `n = 1` (600 ns over it).

A team (threads 1, 4, and the default, 6; measured on the first version, the load higher): `bz` at 10⁶ 1.73, 0.48, 0.33 ms; `value` at
10⁶ 18.4, 5.2, 4.2 ms; `value` at 10⁴ 193, 68, 63 µs; `bz` at 10⁴ stays on one thread (15 µs).

**First launch of a registered kernel** (budget 2 ms, five processes): `upd` 0.29–0.34 ms, `bz` 0.85–0.88 ms and `value`
1.84–1.88 ms at load 1–2, for the first version. **The budget is missed now**: at load 5 `upd` takes 1.8–2.8 ms, `bz` 3.7–4.4 and
`value` 13.6–16.9 (`docs/performance/host.md`, the last section). The host copy without tests and its conditions make the
C longer and slower to print; the digest is 0.35–0.75 ms of it at load 20. The time is the bounds of the launch (`Kernel.boundsWhen`) and the printing of the C
(§ First launch). A structural key in place of the text would save the printing; it waits for a decision
whether the budget still holds.

**Limit**: an integer that the kernel reads from a small-array parameter has no bound in the test of a launch, so such a
launch is refused: it runs the interpreter up to `semanticsSmall` work items and stops the program above.

## The design in short

* `KernelOps.launch*` is the only way to run a kernel.
* The C text of a kernel has two functions: the **body** (a range of work groups) and the **entry**, which reads the
  Lean objects of a launch (parameters, buffers, grid), runs the test of the launch and fills the arguments of the
  body. The launch in Lean passes pointers and builds nothing.
* The host finds the entry in the table of the JIT, by the digest of the text. The table is filled by the C compiler at run
  time, or by the initializer of a module that was compiled with the same text.
* `@[jit_precompile …]` collects the kernels that a declaration launches and compiles them into its module. The
  declaration is not changed.

## Answers

| question | answer | budget |
|---|---|---|
| (a) several texts in one module, registered at its initialization | works; `NUMLEAN_JIT=off` finds them | |
| (a) elaboration per kernel and scalar | 9–52 ms, and about 90 ms once per module | ≤ 50 ms: met, except 52 ms for the largest kernel |
| (b) launch at `n = 1` with the marshalling in the text | `bz` 371–445 ns; the compiled code launched on tuples at a concrete scalar (*extern* below) 673 ns | ≤ 1.3×: met by all three kernels (`value` 0.15×, `bz` 0.55–0.66×, `upd` 0.91×) |
| (b) the same against "about 200 ns" | a typed `ofFnK` site takes 186 ns | missed (2.0–2.4×), see "Typed sites" |
| first launch of a registered kernel | 1.1, 2.5, 5.1 ms | ≤ 2 ms: missed for large kernels, see "First launch" |
| (c) 32-bit integer bodies | no gain | |
| (d) collecting by unfolding | works on the three measured declarations, 1–13 ms each, and on one whose launches feed a launch; a launch inside an untagged helper is missed without a message | |

The machine is an i7-1280P (20 hardware threads, no AVX-512), each run pinned to one performance core. The launch
table ran at load 4; elaboration and C compile times at load 7–20, so those are indicative.

### The three launches

* `bz`: a generic `Tensor.ofFnK` over a grid of two axes, 3 buffers and 4 parameters (a kernel of Lanyon's form).
* `upd`: `Ops.update`, in place, through a layout; its kernel `updN op r` depends on a rank computed at run time.
* `value`: a per-element kernel `pointValue d B` with static arguments, 10 buffers and a precondition (the form of
  SciLeanAMR's `valueLaunch`).

### (b) Cost of a launch

One run, `hostLaunchProtoBench launch 10`; every row returned the bits of the first row of its kernel. *Operands* is
`X.launch64` (a constant that the attribute `@[kernel_extern]` made, removed since), *typed site* is `Tensor.ofFnK` at `Float64`, *JIT* is
`ElemKernel.run` (for `upd`, `Ops.update`) on `main`.

**The baseline of the budget is *extern*, which no user writes for `bz` and `value`:** the `@[kernel_extern]` code of
the kernel, passed by hand to its launch on tuples (`ElemKernel.runHost` for `bz`, `runPre` for `value`); for `upd` it
is the `tensorAxpy` of the library. `ElemKernel.run` takes a `KernelOps`, so at `Float64` too it is the *JIT* column,
and what a user gains is that column against *entry*: 2.2–14 times at `n = 1`.

| | operands | typed site | typed, generic | extern | JIT | entry | entry, covered |
|---|---|---|---|---|---|---|---|
| `bz`, 1 | 68 ns | 186 ns | 216 ns | 673 ns | 2.01 µs | 445 ns | 371 ns |
| `bz`, 1000 | 1.77 µs | 1.85 µs | 1.92 µs | 2.24 µs | 5.82 µs | 2.24 µs | 1.95 µs |
| `bz`, 10⁶ | 1.89 ms | 2.16 ms | 2.22 ms | 1.74 ms | 4.46 ms | 2.17 ms | 1.76 ms |
| `upd`, 1 | 46 ns | | | 1.00 µs | 2.00 µs | 912 ns | |
| `upd`, 1000 | 205 ns | | | 232 ns | 1.96 µs | 550 ns | |
| `upd`, 10⁶ | 734 µs | | | 768 µs | 645 µs | 630 µs | |
| `value`, 1 | | | | 1.36 µs | 2.82 µs | 198 ns | |
| `value`, 1000 | | | | 22.3 µs | 21.4 µs | 18.4 µs | |
| `value`, 10⁶ | | | | 23.8 ms | 21.6 ms | 22.9 ms | |

* With tuples that exist already, the launch of `bz` takes 235 ns, close to the typed site. Building the tuples at the
  call site takes the rest (about 250 ns measured alone).
* The ratios of *entry* to *extern* at `n = 1` change between runs. Over all runs, at load 4–20, `bz` was 0.44–0.88
  (covered 0.43–0.76), `upd` 0.61–1.09 and `value` 0.13–0.20, always inside the budget.
* `value` is cheap because its tuples are given by the caller.
* Most of `upd` at `n = 1` is the normalization of the layouts in `Ops.update`, not the launch.
* *Covered* passes the proof `ElemKernel.Lemmas.covers_toKernel`, so the output is not filled with zeros first. On
  `main`, `ElemKernel.runFlatNew` calls `Kernel.runNew`, which says `covered := false`.

### (a) Precompiled texts in a module

Elaboration (µs rounded to ms; the text, then the declarations) and clang (the object of a module with the kernel
minus the object without it, best of 3):

| kernel | text | elaboration per scalar | clang |
|---|---|---|---|
| `updN .axpy 1` | 16 KB | 16 ms | 0.31 s |
| `bz` | 20 KB | 39 ms | 0.16 s |
| `pointValue 2` | 48 KB | 29 ms | 0.56 s |
| `pointValue 3` | 82 KB | 49–52 ms | 0.55 s |

For comparison, `@[kernel_extern]` on the same three kernels took 1.2–1.5 s of elaboration and 2.0–3.7 s of clang for
two scalars. The first kernel of a module took about 90 ms more (127 ms for `bz`).

Printing the text is most of the elaboration. `String.replace` costs about 100 ns per byte; binding the names in one
pass made the printing of a text 4–6 times faster.

### (c) 32-bit integers in the body

A gather, a scatter and a scatter-add through a buffer of `Int32`, at `Float32` and `Float64`, with neighbouring and
with spread indices, with and without bounds tests, at the default target and at `avx2,fma`, `n = 1000` and `10⁶`: 96
rows. The time with 64-bit integers over the time with 32-bit integers is 0.87–1.24, with no pattern by kernel, size
or target. At `avx2,fma` clang uses no gather instruction for the `Float32` gather at either width. AVX-512 was not
measured.

### (d) Collecting the launches of a declaration

| declaration | listed | collection |
|---|---|---|
| `bz` | nothing | 13 ms for two scalars, the first of the module |
| `valueLaunch` | `(d := 1, 2, 3)` | 16 ms for six kernels |
| `updLaunch` | `(_ := 1, 2, 3)` | 2 ms for three kernels |
| `updN` (a family of kernels) | `(op := .mul, .set) (r := 1, 2) (rowMajor := false)` | 2 ms for four kernels |

`hostLaunchProtoBench check` under `NUMLEAN_JIT=off` launches the three declarations at 200000 work items with the
collected entries only, and `composed`, a declaration of three launches, two of which make the inputs of the third
(one through a `let`). No text is compiled or loaded, and the bits are those of the compiled kernels or of a loop. The
program exits with `1` otherwise, as it does when the registration of `composed` is removed.

**What is missed.** A launch inside a helper that is not tagged is not seen, and nothing says so when the declaration
has another launch. Launches in a loop (`Nat.fold`, `do`), in the branches of a `match` or an `if` and in a pair are
found. A recursive declaration is refused, and so is the tag on a recursive helper, whose launches would be skipped
without a message: Lean keeps such a definition as a recursor, which the collector does not read. The message asks
for the attribute on one step, as a definition of its own.

## Decisions

### 1. Fields of `KernelOps`

```lean
  /-- The certificate of a host scalar, if this backend is the host. -/
  hostScalar : Option (HostScalar R Rs) := none
  /-- Below this many work items a per-element launch may run the Lean function; `0`: never. -/
  loopBelow : Nat := 0
```

Neither has a law: the logic of a launch does not read them, and the loop and the launch are both proved equal to
`Kernel.evalAll`. The four launches and their laws stay as they are. Two things change in the host instance:

* it overrides `launchPre` and `launchNewPre`. On `main` it does not and passes `proved := false`, so a kernel with a
  precondition (`floorIn`) always runs the interpreter in a generic launch;
* `ElemKernel.runFlatNew` uses `Kernel.runNewCovered`.

**Where the certificate comes from.** On `main` the host instance is `[TensorKernelOps Rs R] : KernelOps R` and reads
`TensorKernelOps.hostScalar`, and `thin-map` deletes that class. `KernelOps.hostScalar` cannot be the source: it is
what the host instance has to fill. So `launch-table` adds a class of its own,

```lean
/-- The certificate that `R`, stored in `Rs`, is a host scalar; `none` at every other scalar. -/
class HasHostScalar (R : Type) (Rs : outParam Type) [ROps R] [ArrayType Rs R] [HasDefaultFlatRepr R Rs] where
  hostScalar : Option (HostScalar R Rs) := none
```

a parent of `RealModelOps` as `HasPlatform` is, with instances at `Float32` and `Float64` that hold `hostScalar32` and
`hostScalar64`. The host instance becomes `[HasHostScalar R Rs] : KernelOps R`, and the field of `TensorKernelOps`
goes at once, so there is never a second source (`thin-map` has deleted the class). Generic code keeps its one binder `[RealModelOps R Rs]`; every other
model (`ℝ`, the symbolic ones) takes the default. A field of `RealModelOps` itself would do for generic code, but then
`KernelOps Float64` would need the whole model. The class and its instances
elaborate on their own; they are not part of the prototype.

### 2. The text

* **Two functions, body and entry**, as C statement expressions with holes for their arguments. The same pieces make
  the stand-alone text of the JIT and the inline `extern`s of a module; only the prelude differs.
* **Nested loops.** The text of the JIT runs a range of groups in one loop that carries the indices of the axes, and
  clang does not vectorize it on a grid of several axes: `bz` at 10⁶ is 2.3 times slower than the precompiled C. The
  entry prototype uses the nested loops of `Kernel.toHostC` for a whole launch. **A range must be lowered to nested
  loops before precompiled texts replace typed sites**, else Lanyon's kernels get slower. It is also the form that a
  team needs, and the prototype runs a team of one only.
* **The test** uses 64-bit integers that saturate. It never accepts a launch that the 128-bit test refuses, and it
  needs no division helper of the C compiler, which a module would not link.
* **Integers that are not small** (a `Nat` or `Int` that Lean boxes) give the verdict "not run by this code", and the
  launch takes the slow path of today. `launch-table` adds a function to the table of process functions that reads
  them.
* **What the entry does not run.** Besides those integers: a launch with **more than one output**, a grid of **more
  than 8 axes**, and a parameter that is a small array. They take the slow path too, which is the launch of `main`:
  for more than one output that is the interpreter, so a large launch stops the program. `KernelOps.launch` as the
  only way to run a kernel therefore needs the entry to take a list of outputs; `launch-table` does this before
  another launcher is deleted. The 8 axes are a constant of the text.
* **64-bit integers only**, by (c). The rows of NumLeanPerf decide again before `Host/Ops` is deleted, since its
  kernels have strided bodies that (c) did not measure (done: the last section). The printer takes the width as an argument, so adding a 32-bit
  body is a local change.

### 3. The registration and its trusted statement

Per kernel, scalar and target the precompiler declares the body and the entry as exported functions with names made
from the module's declaration, the address of the entry, and a constant `registered : UInt8` whose evaluation puts the
entry into the table of the JIT under the digest of the text. All four are `unsafe`.

> **Trusted:** the address registered with the digest of a text is that of the function which the C compiler of the build made from
> that text. This is the assumption of a run-time compilation (`Host.Jit.resolve`) with the compiler of the build in
> the place of the JIT's.

The registration has the SHA-256 digest of the text and not the text, which would be in every program (SciLeanAMR: 117 MB of texts,
11 MB of code). So a registered entry is found by the digest alone, and the trusted statement has one clause more: no two
texts of kernels have one digest. For code loaded at run time the table compares the whole text at every lookup. **Safe code cannot fill it:** `Host.Jit.add`, the function of the
precompiler that calls it, and the generated registration are all `unsafe`, so only the precompiler writes such a call.
There must be no safe wrapper (an `opaque` with `implemented_by`) around them: a module could then put any address
under the text of a kernel, and neither `unsafe` nor `#print axioms` would show it. `launch-table` pins this with a test
that a safe definition calling the registration is refused.

On the side of the launch, only `launchP` and `launchNewP` are safe. They ask for every proof that their compiled code
relies on (independence, coverage, the preconditions); the steps below them (`launchOr`, `fresh`) are `unsafe`.

The entry adds one assumption to the JIT's: it reads Lean's objects by their layout in `lean.h` (constructors, scalar
arrays, small numbers), so `launch-table` pins that layout with a test for every constructor it reads (`AnyBuf`, the
tuples, `List Nat`).

* **The interpreter must not run a registration.** It has no address of a C function, and calling an `extern` without
  native code ends the process. An `[init]` declaration is therefore the wrong form: the interpreter runs those of an
  imported module without native code, and a guard in front, being an `extern` of NumLean, ends the process itself
  when NumLean is not loaded natively, as under `lake env lean`. The registration is a constant without arguments and
  without `[init]`: the initializer of a compiled module evaluates it, also when it is `unsafe`; the interpreter
  evaluates it only when it is used, and nothing uses it.
* **Checked:** registered in a program and in a precompiled library under `#eval`; skipped, without an error, by an
  import without native code (plain `import` and `public meta import`), under `lake lean` and under `lake env lean`,
  also with `Elab.inServer`. That the initializer evaluates such constants is how Lean's C generator works
  (`emitDeclInit`), not a documented promise. If it changed, kernels would be compiled at run time again, with the
  same results; `hostLaunchProtoBench check` would fail. `jit-precompile` needs that check as a test.
* **Names.** Two modules that register in one namespace under one declaration name clash; `jit-precompile` puts the
  name of the module into the generated names.
* **Equal texts.** An environment extension holds the texts that a module registered; a kernel whose text an import
  registered is not compiled again. Two unrelated modules may both compile it: their names differ, and the first one
  registered serves the launches.
* **Targets.** A launch looks for the text of every target that the CPU runs, the widest first (`Host.Jit.targets`:
  `avx512f`, `avx2,fma`, the default one), then asks the JIT. `kernel_precompile` refuses a target outside that list.
  `@[jit_precompile]` builds for `avx2,fma` and the default one unless it names the targets: see *Two builds* in decision 4.

### 4. The attribute

```lean
@[jit_precompile Float32, Float64 (d := 2, 3) (p := 1, 2)]        -- every combination
@[jit_precompile Float64 ((d, p) := (2, 1), (3, 2))]              -- tuples: these combinations
@[jit_precompile Float64 (_ := 0, 1, 2, 3)]                       -- a number computed at run time
@[jit_precompile Float64 (B := _)]                                -- accepted: compiled at run time
@[jit_precompile Float64 (target "default")]                      -- these builds only
attribute [jit_precompile Float32, Float64 (op := .axpy) (r := 1, 2) (rowMajor := false)] updN   -- a family
@[jit_unfold]                                                     -- a helper: looked through
```

All forms are built (`Tests/Kernel/Host/JitPrecompile.lean`). A list in the rows of the second form is syntax of the attribute,
not a tuple of Lean: the macros of an attribute are expanded before it is read.

* The scalar and the listed values are put into the declaration, its instances are found, and the constants tagged
  `@[jit_unfold]` are unfolded down to `KernelOps.launch*`. A method of a class (`KernelElem.run`) is unfolded at its
  instance. The arguments of a launch are read as well, since an input may be the result of another launch.
* **The linter is a requirement, not an extra.** The collector cannot tell an untagged helper that launches from any
  other function, so it warns when a declaration calls one. `JitUnfold.coverage` is the record: the definitions
  that reach a field of `KernelOps`, each with the scalars at which all its launches are compiled, computed when a module is
  written. The attribute warns at a called declaration that launches and is neither tagged nor covered at the scalar (the argument at the
  scalar parameter of the called declaration, reduced): one
  precompiled at another scalar, one with a value `_`, and one without the attribute that calls such a declaration. **Values are
  not compared**: a call at a value that the attribute of the called declaration does not list goes unseen.
  `linter.numlean.jitSites` warns at the definition that launches itself.
* **Two builds.** Every kernel is compiled for `avx2,fma` and for the default target. The flags of the package bring `-mfma`, so
  floats in 256 bits, but not integers in 256 bits: a kernel whose integer work the compiler makes vectors of was up to twice as
  slow from the default build as from the JIT, and an annotation would have slowed every launch of an equal kernel in the
  program, since texts are shared. Time over that of the JIT (`avx2,fma`), one thread, median of 12 rounds, load 3 (2026-12-14):

  | kernel | build | F64 10⁵ | F64 10⁶ | F32 10⁵ | F32 10⁶ |
  |---|---|---|---|---|---|
  | `s * x[i] + real(3 i + 1)` | default only | 1.51 | 1.52 | 0.99 | 1.14 |
  | | both (the attribute) | 0.98 | 0.99 | 0.85 | 1.00 |
  | `select((i + 5) * 7 < c, …)` | default only | 1.12 | 1.01 | 2.00 | 1.96 |
  | | both (the attribute) | 1.01 | 0.99 | 1.00 | 1.00 |

  `(target "default")` gives one build and half the time of the C compiler. `kernel_precompile` builds for the default target unless
  it names one. On a CPU with AVX-512 the JIT alone would build for it, and a registered kernel is used before the JIT is asked:
  `(target "avx512f", "avx2,fma", "default")` adds that build (its speed was not measured).
* **Bodies that a module does not expose** are read: the attribute runs in the module of the declaration. `attribute
  [jit_precompile …] f` on an unexposed `f` of another module is refused, with the advice to expose it or to put the attribute there.
* **Not seen**: a launch behind the method of a class that is not tagged (`x + y` through
  `TensorRingOps`), since which instance runs is not known in generic code. The maps are launches, and are seen.
* **A number computed at run time needs its own form.** The kernel of `updLaunch` depends on
  `(Layout.grid2 xmap ymap).dims.length`, which is no parameter, so listing parameters is not enough. `(_ := …)`
  gives its values. It is accepted only when a kernel depends on one such number; otherwise the attribute goes on the
  family. The number may be written with the parameters (the rank of `contiguous1D 0 …` on `n` entries is written with
  `n`); a parameter itself is listed by its name.
* **`@[csimp]` and `@[implemented_by]` are not followed.** The compiled code that they put in place of a definition
  launches an equal kernel, whose text is the same, so the table finds it. A replacement that launches a *different*
  kernel with the same result is missed; the linter and a run with `NUMLEAN_JIT=off` show it. That run must be a
  program: under `#eval` a large launch without compiled code ends Lean with exit code 1 and no message.
* **Recursive declarations are refused**, with a message that says to mark the step. Lean keeps a recursive definition as a
  recursor, and reading its equations would find the kernels of the step only, which the attribute on the step does too.
* **Messages**:
  * "`valueLaunch` launches the kernel … which depends on [d]: list the values to compile, (d := …)";
  * "… which depends on the run-time number …: list the values to compile, (_ := …), or give the attribute to the
    family of the kernel";
  * "`updN` is a family of kernels with the open parameters [rowMajor]: list the values to compile, (rowMajor := …)";
  * "`f` launches no kernel: no call of a field of `KernelOps` is reached through the constants that are looked through (`@[jit_unfold]`), and no declaration that launches is called";
  * "`f` is recursive, and its launches are not collected: make one step a definition of its own, and give it the
    attribute";
  * "`valueLaunch` has no parameter `e`"; "the host scalars are `Float32` and `Float64`, not `Float16`".

**Cost** (2026-12-14, load 3, `Tests/Kernel/Host/JitPrecompile/Kernels.lean`: 16 kernels at two scalars, medians of 7 runs; of the C
compiler 3): per kernel and scalar 31 ms of elaboration for both builds (18 ms for one; budget 50 ms) and 0.30 s of the C
compiler (0.13 s for one). The record of the declarations that launch takes 0.1 ms in the median module of NumLean, 70 ms in the largest
(2100 definitions; budget 100 ms), measured as a search over the finished library. The typed site of a generic `Tensor.ofFnK` whose kernel is compiled with the module took
179 ns (`bz`, `n = 1`), 1.70 µs (1000) and 2.12 ms (10⁶) in one run, at another load than the tables above.

### 5. Typed sites

**Not for `ofFnK` and the maps; yes for the operations of `Ops/` on operands.** `Tensor.ofFnK` is the plain launch at every
scalar, concrete or generic (`ElemKernel.run`); `compile_ofFn` makes the kernel and its proof, and no code. The next section has
what that costs.

* `ofFnK`: the covered entry costs 185 ns more than the typed site at `n = 1`, 5 % more at 1000 points, and is 19 %
  faster at 10⁶. That does not pay for a second trusted swap. `bz` has 3 buffers and 4
  parameters; a kernel with fewer, whose tuples cost less, was not measured.
* `Ops/`: `upd` at `n = 1000` takes 550 ns against 205 ns on operands. NumLeanPerf's budget (no row slower by more
  than 5 %) would be missed for short vectors.

`ops-once` therefore keeps one typed route: the precompiler adds to the text a second entry that takes the operands as
arguments (numbers, the storages of the buffers, their sizes), with the same test and body, and declares it as
`decl.launch_i`. The operation calls it through `implemented_by`, chosen by `KernelOps.hostScalar`. Its cost should be that of *operands* (46–68 ns), as it passes the same arguments; it was
not built. It is asked for by name (`(typed := true)`), so the trusted swaps stay few and listed.

A cheaper step that helps every launch comes first: 250 of the 445 ns are the tuples of the call site, mostly boxed
numbers and one object per buffer.

#### Measured on the steps of Lanyon (`thin-offnk`): the plain launch in place of the typed sites of `ofFnK`

`hostStepBench` (`Benchmarks/Kernel/Host/StepBench/`) runs copies of Lanyon's kernels as time steps (Burgers: 2 launches,
Maxwell: 6, Vlasov: 2, Euler: 4, one of small tensors), and single launches at 1, 16, 100, 1000 and 10⁶ points; it prints a
hash of the bits of every row. The budget, stated before the run: a step at most 5 % slower on the smallest grids that
Lanyon's tests use (100 cells; 32 x 32) and its benchmarks use (10⁴ cells; 100 x 100; 64 x 64).

**The launch of one fresh output that the launch stores entirely** (`Host.Jit.launchOne`, `numlean_jit_launch_one`), which
every per-element kernel is: one call of C with the context and the tuple of the output on the stack, no list of sizes, and
the prepared kernel of a kernel that is a constant of the program found with a few loads, without a lock (`keep`). The entry, its
verdict and its phases are those of `prepare` and `finish`; the general way takes a kernel with a small array among its
parameters, a precondition without a proof, a context of more than 64 words, a launch worth a team, and a launch that the entry
refuses (`Tests/Kernel/Host/JitOne.lean` has each case). Also `HTuple.toList` and `axesSize` are compiled without a call for one
to three axes. `axpb` (2 parameters, 1 buffer) at `n = 1` through the plain launch: 156 → 90 ns (the minima of two comparisons).
In a profile of 78 ns the launch itself was about 15 ns; the rest is mostly the tuples of the call site, about 8 ns per cell (an
allocation and a free).

**The launch on operands** (`KernelOps.launchOperands`, `Run/Operands.lean`; on the host `Host.Jit.launchOn`,
`numlean_jit_launch_on`). The tuples of a launch are about 20 objects of Lean, 300 ns, which an operation on a vector of 16 entries
cannot pay. An operation whose kernel has a real or none, at most 8 integers, at most 3 buffers of reals and one output hands
these over as arguments. Logically it is the launch on the tuples (`Kernel.operandsVia`, the default, which every other backend
runs). On the host it is one call of one C function, the same for every kernel: the phase `2` of the entry (`Entry.operands`)
takes the words in the place of the tuples and runs the test of the phase `0`. The real is passed as its bits (`HostScalar.bits`),
so a caller specialised at its scalar boxes nothing. `Ops.update`, `scal`, `axpySelf`, `sumByChunks` and `dotByChunks` use it for a
shape of one axis, in the bodies that replace them in compiled code (`Ops/Internal/`, `@[csimp]`). There is no typed entry per
kernel. `hostLaunchBench`, `Float64`, one thread, ns, the operations of `Ops/` (`spec`) against the precompiled launches on
operands of `Host/Ops/Direct.lean` (`ops64`), best of 5 alternating runs, load 9–17 (indicative):

| n | `axpy` ops64 / spec | `scal` | `dot` |
|---|---|---|---|
| 1 | 832 / 59 | 577 / 38 | 818 / 82 |
| 16 | 89 / 89 | 53 / 50 | 105 / 114 |
| 100 | 108 / 107 | 65 / 63 | 132 / 139 |
| 1000 | 399 / 403 | 266 / 265 | 403 / 410 |

At `n = 1` the old form normalised the axis of extent `1` away, with lists and big integers; the new one reads the offsets.

**As built, without the typed sites, against those of `370bfa7e`** (bits equal in every row; medians of paired ratios).
`hostStepBench`, two quiet runs (load 2.2; 6 rounds of all rows, then 14 rounds of Burgers):

| row | as built / typed |
|---|---|
| `axpb`, n = 1 / 16 / 100 / 1000 / 10⁶ | 1.35 / 1.15 / 0.85 / 0.60 / 0.63 |
| `bz`, n = 1 / 16 / 100 / 1000 / 10⁶ | 1.37 / 1.22 / 0.97 / 0.91 / 0.85 |
| Burgers, 100 / 400 / 10⁴ / 10⁶ cells | 1.078 / 1.036 / 1.075 / 1.016, then 1.036 / 1.022 / 1.008 / 0.973 |
| Maxwell, 32² / 64² / 100² / 400² | 0.97 / 0.96 / 0.90 / 0.80 |
| Vlasov, 32² / 64² / 256² | 1.00 / 1.03 / 0.92 |
| Euler, 100 / 400 / 10⁴ / 10⁵ cells | 0.92 / 0.95 / 0.91 / 0.90 |

Every step is below 10 %; Burgers is above the budget of 5 % in the run of 6 rounds and below it in the run of 14; the
median of the 8 quiet runs at 100 cells is 1.035. A launch at `n = 1` costs 22 ns (`axpb`) and 72 ns (`bz`) more (minima). The other
runs, among them those under load and those of `hostJitBench`, are in `docs/performance/host.md` (2026-12-14).

This is the cost that is accepted with the plain launch: one definition of `Tensor.ofFnK`, no second trusted swap, for at most about
115 ns per launch. The first kernel of Burgers captures 7 parameters (4 of them `n - c` as `Int`), 10 cells per launch, about 80 ns.
What would remove most of it: parameters that are functions of other parameters (`n - 1` of `n`) computed in the kernel, not
captured; then that kernel has 3 parameters. Not built.

### 6. First launch

The first launch of a registered kernel prints its text to find it: 1.1 ms (`upd`), 2.5 ms (`bz`), 5.1 ms (`value`,
`d = 2`). For `value` the largest part is `Host.Plan.of`, the bounds analysis that the test of the launch is
printed from: about 3.2 of the 5.6 ms of the text, measured alone. The next
design, if the first step of SciLeanAMR needs it, is a second key: the structural hash that the memo of the JIT
computes already, with the kernel object of the module compared in place of the text. It was not built.

## Corrections to the stages

* **`launch-table`**: also the class `HasHostScalar`; launches with several outputs; the nested loops of a range; the
  overrides of `launchPre` and `launchNewPre`; the covered launch of per-element kernels; the function that reads
  large integers; the test of the object layouts; the test that safe code cannot register an address; a test that
  `HasHostScalar.hostScalar` is `some` at `Float32` and `Float64` when it is reached through `RealModelOps` (the field
  has a default, so a model declared without the float instance in scope would silently run the interpreter); a covered
  launch refuses an output whose number of bytes does not fit a machine word. Parameters that are small arrays depend
  on the representation `Rt`; until its certificate covers them they take the slow path.
* **`jit-precompile`**: the form `(_ := …)` and the attribute on families are needed for `Ops.update`; the linter
  for untagged helpers, and the check of the registration as a test. Budget the
  elaboration as 50 ms per kernel and scalar plus 100 ms per module.
* **`thin-ofFnK`**: needs the nested loops of `launch-table`, not typed sites. Its gate is `hostJitBench` and Lanyon
  at 1000 points and more. Smaller grids lose up to 200 ns per launch; Lanyon confirms that this does not matter
  before the typed sites go (done: decision 5). The constants `decl.jitOfFn_i` go, so the launch is visible in the declaration without a
  tag on them.
* **`thin-map`**: `loopBelow` must be set for the entry (about 400 ns), not for the typed launch (30 ns). Done: the next section.
* **`ops-once`**: the launch on operands in the place of typed entries; the normalization of layouts (about 0.5–1 µs in `Ops.update`)
  costs more than the launch at small `n` and needed its own fix. Done: "The operations of the library".

## The maps (`thin-map`)

`Tensor.map`, `zipWith`, `mapSum`, `mapMax` (`NumLean/Kernel/Map.lean`) have no class, no tree of their own and no code of their
own in a backend. Each is a Lean loop and a launch of equal value, and the choice between them is made in one place:

* **A kernel for every tensor.** The argument that `compile_map` fills is `c : ∀ x, MapKernel R (fun i => f x[i]) x`. Neither its type nor
  its term mentions the tensor that is mapped. If they did, the maps inside that tensor would be copied into them at every step of
  `((x.map f).map g).map h`, and elaboration would be exponential (`Tests/Kernel/OfFn/MapChain.lean`: eight in a row).
* **One translator.** `compile_map` gives `f` to the translation of `compile_ofFn`, at every element a kernel computes
  (`KernelElem`: a scalar, a complex scalar, a small tensor). A reduction is a kernel of one work item that runs the fold of its law.
* **In place.** `KernelElem.runOn` launches a per-element kernel into an input buffer of the size of the result, when the body
  loads that buffer at its own element only (`Body.ownLoads`, decided when the call is elaborated). The buffer is the flat storage, for a
  complex scalar and a small tensor too. A function that does not read the tensor is launched into a fresh one.
* **`KernelOps.loopOr R kind n k loop launch h`** takes the loop below `KernelOps.loopBelow kind` entries and where the backend has no
  compiled code for `k` (`KernelOps.compiled`), the launch otherwise; `h` is the proof that the two are equal. The test of the size
  comes first, and nothing of the launch is built in the branch of the loop: an operand of the launch would hold a second reference
  to the tensor and the loop would copy it. The value must reach the compiler as a branch and not as a call that becomes one: Lean
  copies a call on constants into the loops that use its value, so a sum of constant data was computed once per iteration while the
  choice went through `Trunc.lift`, which is not inlined (`Tests/IR/MapIR.lean`).
* **A floor for each kind of loop.** `loopBelow` takes a `LoopKind`: `entries`, `sum`, `max`. On the host 400, 400, 128: a kernel
  vectorizes a map and a maximum, and cannot speed up a sum in order; a sum is launched for the code that is not specialised, whose
  loop is 50 times slower (`docs/performance/host.md`, the last section). The floors are those of a specialised loop: the backend
  does not see which code calls it.
* **`KernelOps.compiled` is a `Trunc HasCode`.** The answer depends on the process (is there a compiler, is the JIT off), so a plain
  `HasCode` would be a constant with two values, from which `native_decide` proves `False`. A value of `Trunc HasCode` can only be used by a
  function that gives the same on both, which is what `h` proves.

The device has no Lean loop worth running, so a backend keeps the defaults of the two fields and always launches.

## The operations of the library (`ops-once`)

Until December 2026 the host had a second form of every operation of `Ops/`, with typed calls of kernels compiled by an attribute
(`@[kernel_extern]`). Those forms, the attribute, its certificate and its registry are deleted; `Host.tensorRingOps` and the complex structures launch `Ops/`.

* **What moved into `Ops/`**, each with the theorem that the tensor is that of the plain operation: the rows of a matrix-vector product by
  columns from 32 rows; a strided vector gathered first (`gemv`, `ger`); the regimes of the matrix product (`Ops.gemmNewByTiles t m`, for every
  tuning `t` and machine `m`); the bodies for one axis that launch on operands (`Ops/Internal/`, `@[csimp]`).
* **One registration**: `Kernel/Host/Precompiled/` names the operations and their values (ranks 0 to 6, the tile sizes) under `@[jit_precompile]`,
  per target. It is five modules, since one of 91 MB of C took the C compiler about 10 minutes.
* **No typed sites.** The launch on operands met the budget for vectors, so decision 5 of the note needed no typed entry. The real action on
  `Complex64` vectors misses it: +7 to +38 % (5 to 15 ns) at 16 to 100 elements, equal from 1000 on.
* **The operations of a launch decide its team.** The count took a loop whose length is a parameter once, so the tiles of a 200 × 200
  product ran on one thread. `Kernel.work` is evaluated by the entry from the parameters of the launch.
* **The choice of loop or kernel reads no thread count and no CPU**: the two differ in bits. Cost: with `NUMLEAN_THREADS=1`, updates of
  10⁵ entries that are not contiguous take 10 to 45 % longer, since the kernel runs where one thread had taken the loop.

The measurements are in `docs/performance/host.md` (2026-12-16).

## Reproduce

```
lake build hostKernelLaunchBench
taskset -c 6 .lake/build/bin/hostKernelLaunchBench launch 10       # launches on one core
NUMLEAN_THREADS=1 .lake/build/bin/hostKernelLaunchBench large 10   # and without NUMLEAN_THREADS: the team
taskset -c 6 .lake/build/bin/hostKernelLaunchBench generic 10      # launches inside a generic definition and in definitions of their own
.lake/build/bin/hostKernelLaunchBench halo 10                     # halo fills: many lists of conditions
NUMLEAN_JIT=off taskset -c 6 .lake/build/bin/hostKernelLaunchBench first 30   # first launches, part by part
NUMLEAN_JIT=off .lake/build/bin/hostKernelLaunchBench check        # the registered entries serve the launches
```
