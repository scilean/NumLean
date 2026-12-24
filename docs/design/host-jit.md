# The host JIT: generic code reaches compiled kernels

"Way 2" of `docs/design/kernels.md` ("Finding compiled code"), the only way to compiled code on the host: a table of compiled
code keyed by the C text of a kernel, with a compilation at run time on a miss. Code written once,
`{R Rs : Type} [RealModelOps R Rs]` and no other binder, launches `Tensor.map`, `Tensor.zipWith`, `Tensor.mapSum`,
`Tensor.mapMax`, `Tensor.ofFnK` and `ElemKernel.run`; at `Float32` and `Float64` its launches run compiled code. The
same statements, proved once from `[LawfulRealModelOps R]`, apply at `ℝ`.

## What runs

* **The key of a kernel** is the SHA-256 digest of its C text (`Kernel/Host/Jit/Text.lean`: the body of a range of groups, with a prelude, no header, no undefined symbol), of the target
  (`avx512f`, `avx2,fma` or the default, chosen by the CPU, same bits) and of the compiler. The trusted assumption
  is that of `Host.Jit.launchWith`, read by the text: "the C compiled from the text of `k` computes `k`", so code
  compiled from a text serves every kernel with that text.
* **A launch resolves its text** (`Jit/System.lean`, `c/numlean_jit.c`): the cell prints the text of its own kernel
  (`Prepared.cell_eq`: the cell is the kernel's), then the table of the process (keyed by the digest; the entry of
  a library loaded at run time holds its text, compared at every lookup, that of a module has the digest alone; a lock per key), then the cache on disk (`$XDG_CACHE_HOME/numlean/jit`,
  else `~/.cache/numlean/jit`, made `0700`, with the missing directories above it, and used, by the name that `realpath` gives, only when it and the
  directories above it are private to the user, `dirPrivate`; else each text is compiled in a temporary directory of the process, removed after the load, and, under
  `NUMLEAN_JIT=warn`, one line per process names the directory that is not private and says that compiled kernels are not
  kept between processes (not with `NUMLEAN_JIT=off`, nor when the cache is used; no other directory is tried); a file
  lock per key between processes; a library holds its own text, `numlean_jit_text`, compared on the open library at
  its load, and a library just compiled is opened at a path of its own before it is renamed into the cache, so two
  texts of one key never share a body; it is on the disk, `fsync`, before it has its name there, and a library that was cut all
  the same is found by its ELF headers and compiled again, where `dlopen` would end the process with SIGBUS), then the compiler (`NUMLEAN_CC`, else the `clang` of the Lean toolchain, else
  `cc`; `-O3 -DNDEBUG -mfma -ffp-contract=off`, the run-time helpers of the compiler linked in; run with the variables `PATH`, `LD_LIBRARY_PATH`, `HOME`, `TMPDIR` only,
  `compilerOutput`: the key knows nothing of `CPATH`, `GCC_EXEC_PREFIX`, `CCC_OVERRIDE_OPTIONS` and the others that a compiler
  reads, so a library made under them would be loaded by every later process; `PATH` and `LD_LIBRARY_PATH` are in the key, since
  they choose the compiler that a script in `NUMLEAN_CC` calls: another value compiles again). A kernel object is
  prepared once (`Host.Jit.ofKernelMemo`: by address, then by structure), its cell (the loaded body) a function of the
  kernel.
* **Messages: none by default.** Every message of the JIT (a kernel compiled or loaded, a compilation that failed, a
  library of the cache compiled again, a cache refused, a resolution that failed, a kernel without code) goes through
  `Host.Jit.note`, which prints on standard error under `NUMLEAN_JIT=warn` only: in the default mode `on` the JIT
  prints nothing, ever. A build-time `#eval` turns standard error into a message of the module, so a line printed
  by default breaks a downstream `#guard_msgs` (it did: six NumLeanAD example modules, on stale cache entries).
  Checked by `JitCore` (the case `quiet`: `lean`, with the shared libraries of the build loaded as Lake loads them, on a file whose `#guard_msgs` over a JIT launch passes with a
  refused cache, a foreign library in the cache and a failing compiler, and fails under `warn`).
* **The format of the cache** (`Host.Jit.cacheFormat`, part of `diskKey`): **bump it whenever the layout of the
  library or the symbols the load checks change** (`textSymbol`, `loadChecked`, the entry points of
  `c/numlean_jit.c`). An entry of an older format is then never found: nothing is refused, reported or rewritten.
  `2` since review 2 (the library holds its text), `3` since it exports the entry, `4` since the compiler has an
  environment of its own.
* **`-mfma` at every target**, the default one included: the code needs a CPU with FMA (x86-64 since Haswell);
  without it a JIT kernel stops with SIGILL rather than falling back. This is the policy of the package itself (its
  `moreLeancArgs` have `-mfma`, so NumLean's own compiled code needs FMA too); a fallback would need a target
  without `-mfma` and a check of the CPU (`cpuSupports "fma"`) before it, and `fma` then the C library's.
* **The launch** (`Host.Jit.launchWith`, `launchNewWith`) passes the Lean objects of the launch to the **entry** of the
  kernel (`Host/Jit/Entry.lean`), C printed with the body: it reads them, decides the launch (the same decision as
  `Host.verdict`, which `JitCore` checks on 1816 launches) and fills the arguments of the body, which a team runs
  (`Host.Jit.launchTeam`). One fresh output that the launch stores entirely, of a kernel that is a constant of the program, is
  one call of C (`Host.Jit.launchOne`: the context on the stack, the prepared kernel found without a lock). So is a launch whose
  numbers and tensors are arguments (`KernelOps.launchOperands`, `Host.Jit.launchOn`), for which no tuple is built: the operations
  on vectors. See `kernel-launch.md`.
* **An entry compiled with a module** (`kernel_precompile k at Float64`, `Host/Jit/Register.lean`) is found by the digest of the text
  before the cache on disk and the compiler are asked, also with `NUMLEAN_JIT=off`. Its body calls the elementary functions
  of the C library that the program is linked with, the ones whose addresses a library of the JIT is handed. That the C compiler
  does not compute `__builtin_cosf(0.85f)` itself, with other bits than `cosf`, is the text's doing (`Dialect.hostElementary`).
  A launch the test refuses, `NUMLEAN_JIT=off`, no compiler, a failed compilation, a kernel that calls a primitive
  of a user: the launch without the body, which is the reference semantics for a launch through `KernelOps`; the maps ask first
  whether the kernel has a body (`KernelOps.compiled`) and run the Lean loop when it has none (§ Without the JIT). A map whose body exists but whose launch the
  C test refuses still falls to the interpreter: the test refuses a launch whose kernel calls primitives with
  preconditions or whose integers it cannot bound below 2^63 (`Plan.whySemantics`), which a map of tensors in memory
  does not reach (never seen in a run).

Where generic code meets it:

| launch | at a generic scalar | at `Float32`/`Float64` |
|---|---|---|
| `Tensor.ofFnK` | `KernelOps R`, as `ElemKernel.run` (its kernel is the constant `decl.ofFnK_<i>`) | precompiled with `@[jit_precompile …]`, else compiled at the first launch |
| `ElemKernel.run`, `Kernel.run` | `KernelOps R`: `Host.Jit.instKernelOpsHost` (priority 100), logically the interpreter | the JIT when `HasHostScalar.hostScalar` is `some` |
| `Tensor.map`, `zipWith`, `mapSum`, `mapMax` | `KernelOps.loopOr`: the Lean loop below `KernelOps.loopBelow`, the launch from there on | the loop below `Host.Jit.loopFloor` entries (maps and `mapSum` 400, `mapMax` 128); from there on the launch, precompiled with `@[jit_precompile …]`, else compiled at the first one |

`@[jit_precompile Float32, Float64]` on a declaration compiles the kernels that it launches with the module
(`Host/Jit/Precompile.lean`): whatever launches them, a `Tensor.ofFnK` (also of small tensors), an `ElemKernel.run`, an operation
of `Kernel/Ops/`. The declaration is not changed. Values of parameters on which a kernel depends are listed, `(d := 2, 3)`. See
`kernel-launch.md`, decision 4. A natural number that `compile_ofFn` makes a parameter of the launch needs no list: one kernel
serves every value (`foldD` in `Tests/Kernel/Host/JitGeneric.lean`).
Each kernel is compiled twice, for `avx2,fma` and for the default target, and a launch takes the widest that the CPU runs;
`(target "default")` gives one build (`kernel-launch.md`, *Two builds*).
The linter `linter.numlean.jitSites` (`Kernel/Run/JitUnfold.lean`) warns at a definition that launches kernels and has neither this attribute nor
`@[jit_unfold]`: on inside NumLean (`weak.` option of the library in `lakefile.lean`), off for users.

## Without the JIT

| launch | with the JIT unavailable (this branch) | on `main` |
|---|---|---|
| `Tensor.map`, `zipWith`, `mapSum`, `mapMax`, also in NumLean's functions such as `Tensor.softmax` | the Lean loop of `f` at every size, unless the kernel was compiled with a module (`KernelOps.loopOr` asks `KernelOps.compiled`) | the loop |
| a launch of a declaration with `@[jit_precompile …]`, at a listed scalar and a listed value | its precompiled body | (no generic sites) |
| `Tensor.ofFnK`, generic or at a concrete float, not annotated (or the other precision) | the interpreter up to `semanticsSmall` (65536) work items (counted, `interpretedLaunches`; a line under `NUMLEAN_JIT=warn`), a stop above unless `NUMLEAN_ALLOW_SEMANTICS=1` (as the default `KernelOps`) | generic: the same; at a concrete float: its precompiled member |
| `ElemKernel.run`, `Kernel.run`, `Ops.*` through `KernelOps R` at a host float | the interpreter (`instKernelOpsHost` falls back to `instKernelOpsDefault`) | the interpreter (`instKernelOpsDefault`) |
| the tensor algebra (`TensorRingOps`: the dispatch), copies, scatter-add | unchanged: the JIT is not involved | the same |

"Unavailable": `NUMLEAN_JIT=off`, no C compiler (`NUMLEAN_CC` missing, no `clang` in the toolchain, no `cc`), a
compilation that fails, and at every setting a kernel with `Kernel.codegenIssues` (a primitive of a user, a step that loads from a
shared array it stores to, unless every work item touches its own entry `[lid]` only and loads it before it stores it), also when a module registered code of the same text. A kernel whose resolution found no body is not resolved again in the process (the cell keeps
`noCode`), so a failing compiler runs once per kernel, not at every launch; `NUMLEAN_JIT=warn` prints one line per
kernel without code (the default mode prints nothing). Checked by the group `KernelLang.Host.JitOff` (the three ways; map, zip at both floats on
`10^6` and `50000` entries, `Tensor.softmax` on `Float32^[10^6]`, an annotated concrete `ofFnK`: bits of the loop, after a call
not timed the least of three timings below half the interpreter's, measured in the same process, nothing
compiled; an unannotated generic `ofFnK` at both floats on `1000` entries: the bits of the loop, and on `70000`
entries a stop that names `semanticsSmall`, as on `main`).

**A deployed program on a machine without a compiler**: a launch through `KernelOps` whose kernel was not compiled with a
module (a `Tensor.ofFnK` or an `ElemKernel.run`, at a concrete scalar too, in a declaration without
`@[jit_precompile Float32, Float64]`) runs the interpreter up to 65536 work items (counted, reported under `NUMLEAN_JIT=warn`, a stop under `NUMLEAN_STRICT_COMPILED=1`), and stops the program above.
Such a program puts the attribute on the declarations that launch (the linter `linter.numlean.jitSites` finds them). The
rest, the tensor algebra and its loops, runs kernels that the library registers (`Kernel/Host/Precompiled/`).

## The certificate, and the logical definitions

The compiled code must know that the scalar is a C `float`/`double` and its storage the array the C reads. That
fact is the one field `hostScalar : Option (HostScalar K Ks) := none` of the class `HasHostScalar K Ks`, from which the host's `KernelOps`
(`instKernelOpsHost`) is built. Generic code launches on the backend of its model (`RealModelOps.toKernelOps`), which holds the certificate it
was built from; `HasHostScalar` is also a parent of the model, which no launch reads. `HostScalar R Rs` is a precision, the function `bits : R → UInt64` by which a launch passes a real, and a
`HostScalar.Seal R Rs p bits ops arr flat`, an opaque type with no constructor, indexed by the scalar, its storage, the precision, `bits` **and the instances `ROps R`, `ArrayType Rs R`,
`HasDefaultFlatRepr R Rs` of the context**; NumLean makes two values, `hostCert64` and `hostCert32` (trusted,
`implemented_by` the unit), in `Scalar/Float64/Storage.lean` and `Scalar/Float32/Storage.lean`, at its own
instances. A certificate from `Classical.choice` is noncomputable, so no running instance holds one, and a model whose
instances are not definitionally NumLean's (an `ROps Float` whose `mul` adds: the probe of
`review-jit-platform.md`) cannot hold NumLean's: every reader (`HasHostScalar.hostScalar`,
`launchWith`, `kernelCompiled`) takes the instances of its context
(`Tests/Kernel/Host/JitAttacks.lean`).

**One logical definition.** `instKernelOpsHost` is logically the interpreter (`Lemmas.launchWith_eq`), `ofFnK` is a launch of `KernelOps`, a map a
choice of `KernelOps.loopOr` between a loop and a launch that are proved equal. The choice of
machine code is in `implemented_by`/`@[csimp]` only; no logical definition mentions the certificate
(`Tests/Kernel/Host/JitGeneric.lean`, a `#guard` over the constants that the values reach).

## Tomáš's question

> "host or device implementations might require different kernels as they might have different performance
> characteristics. So we actually need different implementations based on the platform. The question is how can we
> make sure that when we state the theorem in reals we have to prove it for all platforms."

Two things answer two parts of it, and they are not the same thing.

* **The certificate** says what the compiled code of the host may assume of a scalar: that it is a host float and
  its storage the C array. It decides whether *this* code (the C that the host compiles) can run, not which kernel a
  platform should use. `Float32` and `Float64` give both a certificate and (through the platform node, in parallel)
  a platform; a device scalar (`CL Float32` of NumLeanOpenCL) gives a platform and **no host certificate**: its
  launches go through its own `KernelOps (CL K)`, the backend of its model (`RealModelOps.toKernelOps`), never through the host
  JIT, and `hostScalar` stays `none`.
* **Different kernels per platform, one theorem.** A statement about generic code is about the logical value of the
  model's operations, whose laws (carried by `LawfulRealModelOps`) every model proves. A platform that wants another kernel puts it in its instance; the theorem
  stated at `[LawfulRealModelOps R]` must then be proved from the laws, which that instance must satisfy, so a
  theorem at `ℝ` that goes through the generic statement holds at every platform that has a lawful model. What it
  does not give: a theorem stated directly at `ℝ` about `ℝ`'s instance says nothing of the floats. The theorem has to
  be stated generically (as `mapG_getElem` in `JitGeneric` is) to cover the platforms; the generic statement is what
  makes "all platforms" a proof obligation of each instance, through the laws, not through a shared definition.
* The rounding side is the same shape: floats promise the rounding laws (`Rounding/`), not the exact ones, so a
  generic exact statement applies at `ℝ` and a generic rounding statement at the floats.

## Costs (`lake exe hostJitBench`, indicative: load 21 to 23 on 20 cores)

Budget stated before the run: generic within 10 ns of concrete at `n = 1`, within 1.1× at `n ≥ 1000`. Bits equal in
every row.

* Within it at `n = 1`: update in place, map, zipWith, mapSum, ofFnK (annotated or not), at most 2 ns above
  concrete. The maps of a generic scalar below the floor run the instance's loop, not the run-time kernel.
* **Outside it: `ElemKernel.run` from generic code**: 1.6 to 2 µs against 116 to 150 ns at `n = 1`, 2.7× at 1000,
  1.04 to 1.16× at 10^6 (round 2, load 9 to 10; 3.0 µs in round 1). The memo is not the cause (5 ns for a constant
  kernel object; the same time with the object given, `hostJitBench parts`); the round-1 cost of the interpreted
  `Plan.test` is gone (a body of the table without a C test is replaced by the JIT text with its test). What is left
  was the fixed cost of walking the tuples in Lean; the entry of the kernel does it in C since (`kernel-launch.md`, the
  measurements there).
* `mapSum`, `mapMax` at a generic scalar (`hostJitBench reduce`, two runs, load 9): mapSum 1.00 / 0.99 at 1000, 1.00 /
  1.07 at 10^6; mapMax 0.88 / 0.97 at 1000, 0.81 / 1.00 at 10^6: within 1.1×.
* At `n = 1000` and `10^6` some rows of one of the two runs exceed 1.1× (map 1.24, zipWith 1.51, ofFnK Float32 1.36)
  while the other run has them at 0.96 to 1.09: the load, not separable here.
* The first launch: compiled 290 to 560 ms, from the disk 6 to 28 ms (284 ms for the first kernel of a process, which
  also asks the toolchain for its compiler).

## What downstream had to change

**History, do not follow:** `TensorKernelOps` is gone since, and what downstream has to do now is in
`docs/migrations/2026-12-kernel-launch.md`. This is the list of the merge of `lane/host-jit`.

Every repository pins NumLean; on moving the pin to the merge of `lane/host-jit` (with `lane/platform-select`):

**NumLeanAD** (`~/Documents/NumLeanAD`, at `6f83f85`, "explicit TensorKernelOps binders (TEMPORARY)"):

* Delete the binders `[TensorKernelOps Rs R]` and `[LawfulTensorKernelOps Rs R]` next to `[RealModelOps R Rs]` /
  `[LawfulRealModelOps R]`: 64 occurrences in 22 files (`Benchmarks/NumLeanADGradBench/{Ba,Common,Det,Gmm,Hello,
  KMeans,Llsq,Lse,Lstm,Ode,Particle,Saddle}.lean`, `NumLeanADKernel/Fwd/CommandExample.lean`,
  `NumLeanAD/Meta/Notation/Deriv.lean`, `NumLeanAD/Rules/NumLean/LogSumExp.lean`,
  `Tests/NumLeanADNumLeanTests/{AutodiffTest,LogSumExpRuleTest,LogSumExpTest,TapeGmm,TapeKMeans,TapeLstm,
  VecFwdTest}.lean`). Kept, they make a second instance beside `RealModelOps.toTensorKernelOps` (still correct, but
  two routes). Revert the TEMPORARY parts of `6f83f85`: `@[autodiff]` (`Meta/Autodiff.lean`) and `assuming lawful`
  (`Meta/Notation/Deriv.lean`, `kernelStorage?`) find the kernels through `RealModelOps` again; `#guard_msgs` pins of
  binder lists change back.
* Binders made redundant by the model (not tested downstream): `{Rt} [SmallTensorOps R Rt]` (or `{Rs'} [SmallTensorOps
  R Rs']`) and `[KernelOps R]` next to `[RealModelOps R Rs]`. Not an ambiguity: a local instance wins over
  `RealModelOps.toSmallTensorOps` (low priority) and over `Host.Jit.instKernelOpsHost`. But it is a second route: the
  family `Rt` of the binder is not `RealModelOps.SmallRep R`, so a lemma stated with one does not apply to code
  elaborated with the other, and the caller must supply both. Deleting them makes the model's the only route; a
  caller at `Float32`/`Float64` then reaches the JIT through `instKernelOpsHost` with nothing to pass.
* `RealModelOps R Rs` is now a class in `Type 1` (the field `SmallRep`): an `abbrev … : Type` that bundles it is
  unaffected, a structure that stores an instance of it as a field moves to `Type 1`.
* Lakefile: nothing (the flags `-mfma -ffp-contract=off` are there already; `c/numlean_jit.c` comes with NumLean's
  `moreLinkObjs`).

**NumLeanOpenCL** (at `c288f58`, pins NumLean `de9a522b`):

* No binder to delete in the library; `NumLeanOpenCL/Spec/MaxFloat32.lean:286` takes `[TensorKernelOps Rs R]
  [LawfulTensorKernelOps Rs R]` with storage binders, not `RealModelOps`: it stays.
* It has no `RealModelOps (CL K)` instance. A future one must give, besides the fields it had: `toTensorKernelOps`
  (its `tensorKernelOps32`/`tensorKernelOps64`, `NumLeanOpenCL/HandWritten/Map.lean`), `SmallRep` and
  `toSmallTensorOps` (the small tensors of `CL K`, those `Tests/OpenCLTests/KernelRelations.lean` takes as
  `SmallTensorOps`), and its lawful one `LawfulTensorKernelOps (CLBuffer K) (CL K)`. `hostScalar` is left at its
  default `none` (a device scalar has no host certificate); the field is new in `TensorKernelOps` with that default,
  so `tensorKernelOps32/64` compile unchanged.
* `KernelOps (CL K)` has the default priority and wins over `Host.Jit.instKernelOpsHost` (priority 100): no change.
  The tests that `#synth KernelOps` at a host float (if any) now see `Host.Jit.instKernelOpsHost`.
* Lakefile: nothing (flags there already).

**NumLeanPerf** (at `9f91b8a`, requires NumLeanOpenCL): no use of the binders; nothing but the pin. A benchmark that
runs generic code at a host float now compiles at its first launch (hundreds of ms): warm up, or annotate with
`@[jit_precompile Float32, Float64]`.

**Every package**, the environment: `NUMLEAN_JIT=on|off|warn` (default `on`), `NUMLEAN_CC` (the compiler; a
script there is the way to give it flags or variables, of which it otherwise sees four),
`NUMLEAN_JIT_TARGET=default` (no wide build), `XDG_CACHE_HOME` (the cache: `numlean/jit` under it). Where to put
`@[jit_precompile Float32, Float64]`: on the declarations whose launches run in a program where a
compiler at run time is unwelcome (benchmarks, programs shipped without a toolchain); with it the module compiles
the kernels at both scalars. Turn the linter on in a package with
`leanOptions := #[⟨`weak.linter.numlean.jitSites, true⟩]` in a `lakefile.lean`. In a `lakefile.toml` it is

```toml
[leanOptions]
weak.linter.numlean.jitSites = true
```

without quotes: `"weak.linter.numlean.jitSites"` is a name of one component with dots in it, which is no option of Lean, and
`weak.` hides the error.

## Trusted

The list of today is in `docs/TRUSTED.md`, "The host JIT", and `scripts/trusted_sites.txt`. The declarations that the JIT
added when it was built (the uniform launch among them has been replaced by the entry since): as in the prototype
`lane/jit-proto`: `c/numlean_jit.c`, the externs of `Jit/System.lean` (`add`, `ccGet`, `ccSet`, `count`, `countAdd`,
`cpuSupports`, `find`, `testOf`) and of `Jit/Launch.lean` (`Cell.new`, `Cell.peek`, `Cell.set`, `callBody`, `push64`,
`runTestAt`; after the review `add`, `Cell.set`, `resolve`, `memoForImpl` are `unsafe`, and the site memo and
the literal keys of the typed sites are gone: a site held `Prepared.ofKernel` of its kernel), `Prepared.launch`/`launchImpl`/`launchCore`/`slowCore`, `inputs`, `addImplementedBy` and
`castTo` (these went with the typed sites of `ofFnK`, and `withBody` with them). Not in the prototype, each for a shortcut the brief removes or a fix:
`hostCert32`, `hostCert64` (the certificate, named by the brief), `withBody`, `kernelServed` (round 2 of the merge: whether
the JIT serves a map, without a closure on the caller's path), `Prepared.launchOr` (the typed sites
without a second elaborator), `Prepared.body`, `hostBits`, `ofKernelMemo` (the memo of a kernel object), `dirPrivate` (the cache directory is
private), `theTarget` (the
target asked once), `keyLock`/`keyUnlock` (a lock per key, not a global one), `fileLock`/`fileUnlock` (the lock
between processes), `loadChecked` (the library checked at load).

## Open

* **`hostJitBench` is over its budget of 1.1× at `n = 10^6` for `update`** (and was for `map` and `zipWith`, whose kernels went through
  a layout with strides known at run time only, which clang does not vectorise; they are dense launches now) in some runs
  (2026-12-14): 1.25 to 1.34, 1.42 to 1.55 and 1.32 to 1.70 in four runs at load 1; 1.00 to 1.05, 0.98 to 1.32 and 1.08 to 1.16 in four
  others at load 4 to 5. So the load alone, the reason given above for such rows, does not explain them. Not looked into.
* **`hostJitBench`, row `run` at `n = 1`**: 160 to 220 ns against 45 to 60 ns in every run, over the budget of 10 ns: the fixed cost of a
  launch on tuples (`kernel-launch.md`, decision 5).
* `ElemKernel.run` from generic code: a typed launch for a
  constant kernel at a generic scalar would need an elaboration hook at the call of `ElemKernel.run`.
* Complex scalars have no certificate of their own and need none: a complex tensor is launched as `real[2]` with the certificate
  of its real scalar.
