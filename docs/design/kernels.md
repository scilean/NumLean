# The kernel language: decisions and open items

What `NumLean/Kernel/` is, folder by folder, is the module docstring of `NumLean/Kernel.lean`; how a tensor operation
reaches compiled code (the dispatch, tuning, threads, fall-backs, devices) is `docs/design/overview.md`, "Kernels and
backends". This document holds what neither says: the decisions behind the design, with their reasons and the
alternatives that were rejected, and what is still open. It condenses the plans of the port (November 2026); their
history is in git.

Measurements: `docs/performance/host.md` (the host: generic loops, compiled kernels, the dispatch, OpenBLAS, threads)
and `docs/performance/device.md` (the generated kernels on a GPU against hand-written ones).

## Principles

* **A launch is logically the reference semantics.** Every launch of compiled code is equal, as a function, to
  `Kernel.evalTensor`; the one trusted statement of the host is `Host.Jit.launchWith` (`docs/TRUSTED.md`).
  A backend implements `KernelOps R`, whose laws say the same, so a backend is lawful by construction.
* **`LawfulTensorRingOps` is not wanted on the real floats.** A kernel-backed instance promises
  `LawfulRoundingTensorRingOps` only, so kernels may fuse (`fma`) and choose the order of additions. The complex
  dispatches of the host compute the specification exactly and are swapped in by `@[csimp]`.
* **Performance first, correctness by proof.** Where a fact is needed for fast code (a range, an in-bounds load),
  the caller proves it rather than the kernel checking it at run time (see "Primitives with preconditions").
* **No `-march=native`** in the lakefile: `-mfma -ffp-contract=off`. A kernel is compiled per
  target (`avx512f`, `avx2,fma`, the default), and the program takes the build for its CPU; the bits are the same.
* **One integer analysis** (`Machine/`). A kernel that it cannot bound is an error of `kernel_precompile`, and its launch runs the semantics;
  the interval analysis of NumLeanKernel was dropped.
* **A store takes effect after its value is computed.** The output may be the storage of an input, so the code loads every component
  of a stored small array before it stores the first (`Codegen.bindLoads`). A step that loads and stores one
  shared array is compiled when every work item touches its own entry `[lid]` of it only, loads first (`Prog.stepsOK`). The check is on the
  syntax and refuses more than it must; a kernel with such an issue (`Kernel.codegenIssues`) has no compiled code: the interpreter runs it.
  The notation does not write such steps (below, "The language of `kernel%`"): a step of `kernel%` that reads a shared array it
  stores to, at other entries than `[lid]`, reads a copy that the group makes before it.

## Tuning tables

* **A tuning table is like a compiler flag.** It is fixed when NumLean is built (a literal constant,
  `Kernel/Host/Tuning/Built.lean`): one build computes the same bits in every run; two builds may differ in the
  last bits, within the rounding bounds. Nothing is tuned inside a pure call: tuning is a separate program
  (`lake exe numleanTune`) that writes a file. A table read when the program starts was rejected: it allowed a proof
  of `False` by `native_decide` from two modules built under two settings (NumLeanNativeFalse).
* **Every backend tunes itself, per device.** A backend owns the type of its table (keys and variants); the files,
  the settings (`NUMLEAN_TUNING_<BACKEND>`, else `NUMLEAN_TUNING`: `default`, `native` or a path) and the command line
  are shared (`Kernel/TuningFiles.lean`). The `default` tables make no claim of bit-exactness across machines.
* **The key includes the shape of a call**: the method, the class of its layouts (`fast`, `strided`, `many`,
  `other`) and its work. A floor per method decides a small call by one comparison.
* **Schedules change no bit.** The threads of a launch are a schedule of the table; every group runs exactly once
  on one thread, so `NUMLEAN_THREADS` changes the speed only.
* `TensorRingOps` stays a fixed class (a user may give a higher-priority hand-tuned instance); it is not derived
  from the generic launch.

## Finding compiled code: by the text of the kernel

The obstacle is the identity of a kernel at run time: `Kernel` has no decidable equality (a primitive holds its
meaning as a function). Three ways were considered:

1. A static registry by instance search, filled by an attribute that compiled a kernel into its module and gave it a certificate.
   Removed (December 2026, `docs/migrations/2026-12-kernel-launch.md`): code generic in the scalar found nothing in it, since
   Lean's specialiser does not search instances again; every operation of the library had to be written a second time for it; and it was
   a second trusted statement next to that of the JIT.
2. **A table keyed by the C text** (chosen): the code compiled from a text serves every kernel with that text. It is filled by the
   modules that register a kernel (`@[jit_precompile]`, `kernel_precompile`) and by the JIT on a miss (`Kernel/Host/Jit/`,
   `docs/design/host-jit.md`). The text is computed once per kernel object, so a kernel of a library is a constant or comes from
   `Kernel.memo`.
3. Pointer equality on kernels: rejected, not a function of the logical value.

Consequences, accepted:

* **The operations exist once**, in `Kernel/Ops/`, for every backend. What the host needs beyond the plain launch (the launch on operands
  for short vectors, the regimes of the matrix product, the gathers of strided vectors) is in them, with the theorem that the tensor is
  the same; `Kernel/Host/Precompiled/` registers their kernels at both floats, so that no program compiles them.
* **A kernel that no module registers costs a compilation** at its first launch, some 0.1 to 0.6 s, kept on disk; without a compiler
  it runs the semantics. Nothing is compiled silently with a module: the linter `linter.numlean.jitSites` names the launches that nobody
  registers.
* **No class for the maps.** `Tensor.map`, `zipWith`, `mapSum`, `mapMax` are launches of a kernel that `compile_map` translates
  from the function, by the translation of `compile_ofFn` (`Kernel/Map.lean`, `docs/design/kernel-launch.md`, "The maps"); a
  backend gives `KernelOps` and nothing else.

**The digest and the text** (SciLeanAMR 127). A registration held the whole text, so that a lookup could compare it: 117 MB of texts for
SciLeanAMR's 139 kernels, whose code has 11 MB. It holds the SHA-256 digest now (`Host.Jit.registerDigest`), and the trusted
statement of a registered entry has the clause that no two texts of kernels have one digest. A digest of 64 bits would not do: a
collision can be built, and would prove a false statement by `native_decide`. The digest is a Lean function
(`Host/Jit/Digest.lean`), because modules are compiled where NumLean's C is not loaded, in a library of its own that is
precompiled. Code loaded at run time keeps the comparison of texts, which costs nothing there.

**One call per launch** (SciLeanAMR 126). `launchImpl`, `launchNewImpl` and their twins with preconditions are
`@[noinline, nospecialize]`. Inlined, each module that launched at a concrete scalar had its own copy of the launch and of the
interpreter. The launch on operands stays inlined (`Tests/Kernel/Host/LaunchCode.lean`, `CallerIR.lean`).

## `Tensor.ofFnK` and `compile_ofFn`

* **A meta-program, not an `apply_rulesets` search**: it has to be fast. The extension points are the step lemmas
  (one per construct, `Kernel/OfFn/Internal/Rules.lean`) and `@[kernel_rewrite]` equations, through which a library
  hands its own loops to the translator.
* `Tensor.ofFn` is unchanged; **`Tensor.ofFnK`** is the kernel version (`ofFnK f = ofFn f`), chosen explicitly by the
  caller. A launch has a fixed cost (break-even around 10–15 elements), so small `ofFn`s keep the plain loop.
* `compile_ofFn` makes the kernel, its operands and the proof, and no code: the launch is that of every kernel (`ElemKernel.run`
  through `KernelOps R`), so its code comes from `@[jit_precompile]` on the declaration or from the JIT.
* Encodings: a scalar is itself; a natural `n` is `(n : Int)`; an index `t` is `((toFin t).val : Int)`; a decidable
  `p` is `decide p`. A pair index is kept as its components until a load needs its position. Small tensors of a
  literal shape are scalarized (one node per component), `let`s of them are one local `real[s]`, and sums keep
  NumLean's order (`unrolledSum`), so results are bit-identical to `ofFn`.
* New scalar functions are added as primitives (`tanh` is `Lib.tanh`), never translated through others, which would
  change the bits.
* **A power `x ^ n` with a literal `n : Nat` is one node, `runa (.npow n)`**, not the products: at a generic `R`
  `MonoidOps.npow` is data, and `x ^ 2 = x * x` is a law (`LawfulRoundingROps.npow_two`) that the translation, which
  assumes only the operations, does not have, so the node keeps the meaning `x ^ n`. The emitters
  print it as the float scalars compute it (`Lower.npowC`, the same cases as `Float64.powNat` and `Float32.powNat`):
  `1`, `x`, `x * x`, `x * x * x` for `n ≤ 3`, `pow(x, n)` above (`pow` is a built-in of the host dialect, so the
  host prints `powf` at `Float32`), so a kernel at `Float64` or `Float32` agrees with `ofFn` bit for bit. Write `x ^ 2` in the body of `Tensor.ofFnK`, `map`, `zipWith` or a real part of
  a complex map, not `x * x`: it is one use of `x` for automatic differentiation. Not yet a power of a complex value
  (see "Open").
* **A `let` of a pair** of scalars or small tensors (or pairs of these) is two locals, one per component
  (`pairLet?`, the same term up to `zeta`, the eta law of `Prod` and its projections): each component is computed once,
  and a small tensor in a pair can be read (`Tests/Kernel/OfFn/PairLet.lean`). A `let` of another type is substituted.
* **A `let` at the head of the value of such a `let`** is moved out first (`headLet?`): `let F := (let s := w; t); b` is
  `let s := w; let F := t; b`, so `s` is computed once and not once per entry of `F` that is used. `SmallTensor.inv` begins with
  `let r := 1 / A.det`: the tangent `-(A⁻¹ H A⁻¹)` of a 3×3 inverse has 90 products (`Tests/Kernel/OfFn/LetInLet.lean`).
* **What the caller knows is decided where the kernel is translated**: a closed natural number that reduces to a literal is
  a literal (`n / 2` at a literal `n`), not a parameter; a branch whose condition is closed (in a number, a scalar or an
  index) is the branch it takes, which is how `Tensor.periodicIdx` has no remainder on an axis of offset `0`; a `Bool` of the
  caller is a parameter `0`/`1` compared with `1` (`Lemmas.boolOfNat`). `!`, `&&`, `||` and `decide` of a condition are
  translated as `¬ ∧ ∨` (`Tests/Kernel/OfFn/FrontEnd.lean`).
* **A component of a branch of pairs** (`(if c then (a, b) else (a', b')).1`) is the branch of the components (`apply_ite`,
  `apply_dite`, nested projections too): the form of a function with several outputs.
* **A kernel over a function argument**: `(c : ∀ u : R^[n], OfFnKernel R (body law u) := by compile_ofFn)` in a definition
  whose structure argument `law` is known at its call site: `compile_ofFn` introduces the binders of the goal, so the kernel
  is translated where the caller writes `rhs burgers` and is one kernel for every `u`. A kernel is not specialized at a
  `law` that only the caller's caller knows (Lanyon's `@[kernel_specialize]`, not done: the auto-parameter is the route).
* **Complex functions in maps**: `RCOps.cexp` is `exp re · cos im`, `exp re · sin im` (`ComplexPairExpArith.re_cexp`,
  `im_cexp`, `rfl` at the float scalars), the formula of the Lean code at `Complex64` and `Complex32`, so the kernel has its
  bits. The laws are a class of their own, not fields of `ComplexPairMapArith`: a complex scalar whose `exp` is computed
  otherwise (a device's) keeps the rest of `compile_map`, and `cexp` is refused, with a message, where the class has no
  instance. The other functions of `RCOps` are refused with a message: their formulas need `sinh`, `cosh`, `atan2` or the sign
  of a zero, which the IR has not (see "Open").

### The launch object of a site

**The problem.** A backend finds what it prepared of a kernel by the address of the kernel object, when that is a constant of the
program: one call of C. `compile_ofFn` declared the per-element kernel `d.ofFnK_<i>` as a constant, but a launch hands over
`d.ofFnK_<i>.toKernel`, which the call site computed. Where that is a closed term, the Lean compiler makes it a constant by
itself, also inside a lambda of a generic definition. It is not closed when a part of its type is a variable: a library function that takes
the kernels of its launches as arguments, with entries of `m` components (the stage operations of a time stepper).
Then every launch builds the object and the memo finds it by hashing and comparing the whole kernel, and nothing says so.

**The design.**

* `compile_ofFn` declares two constants: the kernel `d.ofFnK_<i>` and its object `d.ofFnK_<i>.object := d.ofFnK_<i>.toKernel`.
* `OfFnKernel` carries the object: the fields `object : Kernel` and `object_eq : object = kernel.toKernel`. They have no default,
  so that a hand-written `OfFnKernel` names its object. So the object goes wherever the kernel goes, also through a kernel that a
  library takes as an argument (`c : OfFnKernel R f := by compile_ofFn`), and no signature of a caller changes.
* Every launch of an `OfFnKernel` hands the object on: `KernelElem.run` and `runOn` take `K` and `hK`, as `ElemKernel.run` does,
  and `Tensor.ofFnK`, `updateK`, `map`, `zipWith`, `mapSum`, `mapMax` and what is made of them give them. `Kernel.built` launches `K`.
* A launch with several outputs has another object (`toKernelSplit`), so `ofFnK₂` and `ofFnK₃` take a `SplitKernel`: an
  `OfFnKernel` with that object, the constant `d.ofFnK_<i>.splitObject`.

Nothing is trusted: the object is equal to the specification by `rfl`, which the constructor asks for, and what a launch computes
is that of `kernel.toKernel`, so no bit of a result changes.

**When the fast path is not taken.** `compile_ofFn` outside a declaration has no name to declare, and a kernel launched by hand
(`k.run params ins J` with the default `K`) may be built at each launch as before. That is counted:
`Host.Jit.rebuiltLaunches` lists the kernels that were launched at least twice with an object that is neither a constant nor kept by
`Kernel.memo`, with the number of these launches, and `NUMLEAN_JIT=warn` prints a line at the second one, which says what to do
("No silent fall-backs"). The count is made where the kept kernel was not found, so a launch of a constant pays nothing.

* A kernel that the memo of the runtime does not recognise in another object (`Host.Jit.memoForgets`: its graph has more than 200000
  objects, or the memo is full and has dropped entries) is prepared again at every launch, the most expensive case. It is counted and
  reported at its first launch, by its description, since its launches have no cell in common.
* A question for the code (`Host.Jit.kernelCompiled`, in `KernelOps.loopOr` above the floor) finds the kernel as a launch does: the
  kept one by address, else by comparing, and then it is counted. The launch that follows it with the same object does not count
  again, so a map is one launch in the list.

**Rejected.** An attribute on the generic definition: the author would have to know of the problem. The object as a default argument beside
the launch (SciLeanAll's stand-in): three more pairs in public signatures, and it cannot reach the launch inside `mapMax`. A memo by the address of
the per-element kernel: a lock and a lookup at each launch, and trusted.

**Measured** on 2026-12-25 (`hostKernelLaunchBench generic` against the commit before, one core, the least of three alternating runs,
**indicative**: load 13 to 22 of 20 cores): two launches whose entries are `R^⟦2⟧`, in a library function that takes their kernels as arguments,
against the same launches in definitions of their own.

| entries | before | now | own definition, now |
|---|---|---|---|
| 1 | 9.1 and 12.1 µs | 0.35 and 0.48 µs | 0.30 and 0.42 µs |
| 128 | 11.4 and 12.3 µs | 0.53 and 0.77 µs | 0.49 and 0.72 µs |
| 10⁴ | 33.9 and 40.7 µs | 23.5 and 29.8 µs | 22.3 and 30.3 µs |

The launches whose object was a constant before (entries that are numbers) take the same time within the noise. The cost before grows with the kernel: SciLeanAll
measured 0.5 ms per launch for a stage of Burgers' equation and 90 ms for one of Euler's in two dimensions, on an earlier NumLean.

The second constant of a kernel adds 1 % to the generated C of a module of kernels (`KernelLaunchBench/Generic.lean`: 961 → 972 kB) and no compile time that was
resolved: the least user time of six runs is 6.9 → 6.7 s, 6.3 → 6.5 s and 4.6 → 6.3 s for three such modules, and in the profile of the last one
no phase takes longer.

## The forms of a launch: updates, several outputs, windows

* **`Tensor.updateK u f`** (`Kernel/Map.lean`) is `ofFn fun j => f j u[j]` launched by `compile_map`: the read of `u` at
  the work item is the own element, so the launch stores into the storage of `u` when nothing else holds it
  (`OfFnKernel.OwnBuf`), else into a fresh tensor; `f` may read `u` at other entries, then the launch is fresh. A read
  at the work item of a launch with several axes is translated `gid` (not `gaxis 0 · n + gaxis 1`), which
  `Body.ownLoads` takes as the own element. Measured: the update in place costs what a fresh `ofFnK` costs (a freed buffer
  of the same size is reused by the allocator); it saves the memory of a second field.
* **`Tensor.ofFnK₂ f`, `ofFnK₃ f`** (`Kernel/OfFnSplit.lean`): `f : J → R × R` (`× R`) is the kernel of
  `fun j => vec₂ (f j)`, a small tensor of 2 (3) scalars, launched once by `ElemKernel.runSplit`, which stores each
  component in a tensor of its own; laws `ofFnK₂_eq`, `ofFnK₃_eq` (the `ofFn`s of the components). Components that are
  small tensors or complex scalars are not offered.
* **`Tensor.ofWindowK r us f`** (`Kernel/Window.lean`): a periodic stencil of radius `r` over `Fin nx × Fin ny` of the
  tensors `us : Fin k → R^[nx, ny]`; `f i j w` reads `w c di dj`, the entry of `us c` at `(i + di - r, j + dj - r)`
  (`getElem_ofWindowK`, in the arithmetic of `Fin`). It is `ofFnK` of that body; a neighbour is `periodicIdx`, one
  remainder per shifted axis (none on an axis of offset `0`: its cases are decided where the kernel is translated). The
  edges are not peeled.
* Measured (one thread, `Float64`, 1000² and 2000², a scratch executable, load 6–9 of 20 cores): `updateK` 3.4–3.6 ns per entry
  as a fresh `ofFnK`; `ofFnK₂` 4.6–5.3 against 5.2–6.2 for two launches (12–16 % less); the 5-point `ofWindowK` 14.1–14.2
  against 13.6–14.2 for `ofFnK` with explicit neighbours (24–30 before the cases of `periodicIdx`).

## The loops of a host launch: blocks, stores, conditional bounds

* **The range of a launch on several axes** (`Codegen.rangeNest`, `Codegen/Range.lean`): a thread runs the flat indices
  `[lo, hi)`. The blocks `F … L - 1` of the outermost axis that lie inside the range (one block is a product of the
  inner extents) run in plain loops `0 … gd<a>`, with bounds that do not depend on the block; the parts before and after
  (each less than a block, or the whole range when no block lies in it) run in the clamped nest
  (`rangeNestClamped`), one copy for both ends, then the blocks (not the grid's order: the groups may run in any order; the
  measurements do not tell this order from head, blocks, tail). A whole range, as on one
  thread, computes `F` and `L` without a division. Before, every row recomputed its first and last index of the inner
  axes, which on an inner axis of 3 cost as much as the body. The C of the group appears twice in each copy without
  bounds tests; the copy with them, the slow path, keeps the clamped nest alone.
* **Direct stores** (`Cfg.fresh`, `Codegen/Lower.lean`): a store of several components computes all of them before the first is
  stored (`bindLoads`), because the output may be the storage of an input that a later component reads (a launch in
  place). When no output is the storage of an input this is not needed. The entry's phase 1 knows that: it has made every output exclusive
  (`numlean_jit_finish`) and counted the aliases. With none, it sets the flag of the launch `all_in` to `2`
  (`Codegen.flagOwn`), and the host code has a third copy of the group with the stores direct. The copy exists only when it
  differs (`Codegen.ownCopy`: the store binds temporaries); a kernel whose components share every load
  (`cross₃`) has none. The decision rests on what phase 1 found about the storages, not on a pattern of the kernel; no
  `ArgRole` was added, so the device driver is unchanged. Rejected: a role of its own (the device driver matches on the roles
  exhaustively), a comparison of pointers in the C (a view may start inside a storage).
* **Bounds of clamped and wrapping neighbours** (`Machine/InBounds.lean`; proofs in `Internal/InBoundsValues.lean`):
  * `upperOfBoth`: the positive parts of a bound of each side when neither bound is evidently the larger;
  * `lowerIf`: a literal lower bound of `min` and `select` under a condition of the launch;
  * `upperIf`: in a `select` or a `max`, a bound of one side, where the other side has a literal bound, or the far end of the axis
    for a wrapping neighbour; under the condition that it is at least *some* bound of the other side (alternatives of one
    condition).

  Lanyon's Euler stage index `select(per == 1, (gid - 2 + 2n) % n, min(max(gid - 2, 0), n - 1))` and Maxwell's flat
  neighbour `ez[i * ny + jn]`, `jn := select(j + 1 < ny, j + 1, 0)` (and `select(0 < j, j - 1, ny - 1 - (ny - 1) w)`)
  now have conditions, so they run without bounds tests. The conditions are pinned in
  `Tests/Kernel/Machine/InBounds.lean`, which also checks 5664 small launches against the brute-force semantics.
* **A condition of the launch is never the only way in** (`Kernel.boundsWhen`): when the analysis took a bound under a
  condition (`St.used`), it runs three more times: with those of selections only (not of `max`, `St.condMax`), with these and
  the sides of a selection exchanged (`St.flip`), and without any such bound (`St.cond`). The conditions of
  the kernel are kept as alternatives, a list for each run (`Option (List (List Cond))`): the launch is in bounds when all the
  conditions of one list hold (`Kernel.condsHold`). A list that evidently implies another one is dropped
  (`InBounds.weakest`; no launch is lost by it, `InBounds.Lemmas.weakest_holds_iff`). So a launch that fails the condition of
  one run keeps the verdict of another; what the bounds of `max` changed, and the few launches that they lose, is in "Tables,
  natural subtraction, residues, huge pages" below. With the two orders of a selection, the bound of a kernel's one such
  selection is the maximum of its sides (with several, `St.flip` exchanges all of them at once; the mixed combinations are not tried): `x[select(gid < p, gid,
  p - 4)]` with `p = 4` over ten work items of ten scalars runs without bounds tests (one bound would be `groups`, one
  too large). A kernel that takes no such bound is analysed once, with the conditions it had.
* **Alternatives, not one conjunction.** "All of one list hold" as one conjunction has a disjunction for each choice of
  one condition from every list: for the halo fill of any boundary (`fill` of
  `Tests/Kernel/Host/HaloFill/Kernel.lean`, whose runs find 21, 19, 18 and 16 conditions) tens of thousands, which `prune`
  compares pairwise, at the registration and again at the first launch of every process. The alternatives are the 74
  conditions of the runs. The test of a launch evaluates the lists one after the other until one holds, and the C of
  the entry computes what only a later list reads when the ones before it failed (`Host.Jit.Entry.test`): a launch
  that the first list accepts evaluates no more than for a kernel with one list. Measured on 2026-12-24 at load 4 of
  20 cores: `Kernel.boundsWhen` of `fill` 20 ms, and the module that registers `fill` at both floats and the plane
  `fill2` (36, 32, 30 and 29 conditions) at `Float64` compiles in 2.1 s
  (`Tests/Kernel/Host/HaloFill/Registered.lean`). `hostStepBench` against the parent, one thread, six rounds in
  alternating order, the least time of a step: `burgers 100` 3.52 against 3.55 µs, `euler 100` 3.31 against 3.30,
  `maxwell 1024` 7.66 against 7.62, `axpb 1` 145 against 134 ns (the runs of each side spread over 134–236 ns).
  A launch that no list accepts evaluates all of them and runs with bounds tests.
* **The halo fills on one, two and three axes (`fill`, `fill2`, `fill3`) and the plain clamps on two and three (`clamp2`, `clamp3`) run without bounds tests**: the last list of each, that of the run without bounds under a condition,
  holds for every launch. The index on each axis is `min(a, n - 1)`, with a selection `a` of the cases of the sides in the fills and `i - 2` in the plain clamp, and four things make the bound `n - 1` arrive at the load:
  `compile_ofFn` writes `min` and `max` on `ℕ` as `IBin.min` and `IBin.max`; the upper bounds of a `min` keep one of its second operand
  however many the first has (`InBounds.uppersOfMin`); the bounds of a sum of two clamped indices, `min(i, n - 1) * m + min(j, m - 1)`, keep
  the sum of the bounds of both clamps when there are more sums than `cap` keeps, from four on (`InBounds.upperSums`, in the run without bounds
  under a condition), so that it stays the last bound kept and a sum over three axes, of a sum and a clamped index, keeps the bounds of all three
  clamps; and the lower bounds of a `max` are kept without those that another
  one is evidently at least, so that `0` is not lost among `-n` and `-2 - n`. `Tests/Kernel/Host/HaloFill.lean` asserts it for these kernels.

  Measured on 2026-12-25 (`hostKernelLaunchBench halo` against the commit before, one core, the least of three alternating runs, **indicative**: load 13 to 22 of
  20 cores), a later launch at `Float64`: `fill` 2.04 → 1.74 µs over 1 cell, 4.47 → 3.11 µs over 100, 2.56 → 1.11 ms over 10⁵; `fill2`
  3.75 → 3.84 µs over 1 × 1, 45.0 → 24.8 µs over 32 × 32, 3.77 → 1.40 ms over 300 × 300 (the second numbers of `fill2` from a later
  measurement, three runs at load 12 to 14, one thread). The same bits.
* Measured (`Benchmarks/OfFnKBench.lean`, one thread, the base `142fc09b` against this, alternated three times on an idle
  P-core pair, load 5–8 of 20, minimum of three). The rows split by whether their C changed (`--text`); the rows whose C is the same are
  the control:
  * `stage3` (inner axis 3): **no gain is shown for the code as it is now**. An earlier form of it (no shortcut for a whole
    range, the blocks also in the copy with bounds tests) measured 0.82–0.84 from 1000 rows on. The present code in five later
    rounds: 0.82–0.88, but the control (`ofFn`, the same code on both sides) moved as much; divided by it within each
    run the ratio is 1.00 at 1000, 1e5 and 1e6 rows, and 0.96–1.03 for the order head, blocks, tail;
  * `gather X[obs.get i, j]` (inner axis 3): 0.80–0.85, of the same earlier form and not divided by the control;
  * `diff14`: 1.01–1.07, the direct stores gain nothing measurable at `R^⟦14⟧`;
  * the other changed rows from 64 elements on: 0.86–1.07;
  * the one-element launches: 1.08–1.22, against 0.84–1.14 for the control rows of one element.

  The rows after `stage3` are of the same earlier form and were not measured again on the present code.

  `Benchmarks/EulerStageBenchmark.lean`, 64² and 512², at load 8–22, so indicative: K5's Euler and Heun stages take 0.70–0.92 of their base time; the short forms
  take 0.51–0.61. The base launched four of them with bounds tests (the periodic neighbour); now none.

  The cost in code: the host C of `stage3K` grows from 4787 to 6289 bytes (1.31×; 1.59× while the copy with bounds
  tests also had the blocks), `diff14K` (one axis) 13369 to 16235 (the third copy). The JIT compiles each kernel once
  per machine (its disk cache): the four Euler 2-D stage kernels of `eulerStageBenchmark` take a median 623 ms each at
  their first launch against 452 ms on the base (six alternated rounds, fresh caches, load 4–6).
  Lanyon's Euler 1D rows (a scratch copy of Lanyon 527a169 on this NumLean, `lanyonbench row` against
  `euler1d_fast bench` in paired rounds; two runs, 3 rounds at load 3.4 and 4 at load 4.3–5.7, so indicative): at 1e4
  cells minmod 1.07–1.31× C and positive 1.88–2.04× C, at 1e6 1.29–1.46× and 2.49–2.60×; before the slow version
  (Lanyon's `docs/design/benchmarks.md`) 1.54× / 1.65× and 2.49× / 2.62×, with it 2.45× and 3.37–3.54×. The thinnest
  margin is the positive scheme at 1e6.

## Tables, natural subtraction, residues, huge pages

What Lanyon and SciLeanAMR met in table-driven and stencil kernels, and what the analyses and the host code do about it.

* **Natural subtraction under a guard** (`Machine/InBounds.lean`): `compile_ofFn` writes `i - 1` on `ℕ` as `max(i - 1, 0)`,
  and Burgers' neighbours as `select(1 ≤ i, max(i - 1, 0), max(i + n - 1, 0))`. The facts of a condition now bound `gid`
  and `gaxis` themselves (not only the locals), `max`/`min` take the side whose lower bound is evidently at least the
  other's upper bound (`SV.geq`: under `1 ≤ i`, `max(i - 1, 0)` is `i - 1`) with what the other says of it (`SV.maxOf`,
  `SV.minOf`), `max` takes a bound under a condition like `select` (`upperOfBothIn`), and a wrapping neighbour finds any
  pair of incomparable bounds (`upperIfWrap`). A conditional upper bound asks its condition at once, for the whole
  launch: that the bound of one side is at least *some* bound of the other (`upperIf`, alternatives of one condition).
  Such a condition may fail where a weaker bound without it is enough, so `Kernel.boundsWhen` runs four times: with the
  conditional bounds of selections and of `max`, with those of selections only (`St.condMax`), once in each of the two
  orders of their sides, and with none. That no launch is lost by a rule is not a theorem (a fact more may make a run
  choose another condition), and it is not quite true. Compared with the analysis before these rules, against the
  brute-force semantics, on kernels of `select`, `min` and `max` of `gid` and two parameters: on the 70 kernels (60
  random) that the four runs were chosen on, 67536 small launches, 12068 accepted before and 16568 now, 1 lost; on 66
  other random kernels, 66528 launches, 9444 before and 13136 now, 62 lost (in 3 kernels). None accepted is out of
  bounds. A lost launch runs the copy with bounds tests.
  Lanyon's `prev`, `prev2`, `next2` and `if h : 1 ≤ i then x[i - 1]` launch without bounds tests at every `n ≥ 1`
  (`Tests/Kernel/Machine/Neighbours.lean`, against the brute-force semantics on 11966 small launches). Clamped
  neighbours over an axis of one cell keep their tests, as before these rules: `x[i - 1]` without a guard,
  `x[min(i + 1, n - 1)]` with `x[max(i - 1, 0)]`, and in two axes a grid with an axis of one cell. The clean form would
  carry the condition of a bound to the load that uses it (a condition per load); not done.
* **Residues by a parameter** (`Kernel.positiveParams`, `Cfg.posParam`, `Codegen/Lower.lean`): `%` and `/` keep their
  guards for `0` and `-1` (`b == 0 ? a : (b == -1 ? 0 : a % b)`), and clang does not move a division out of a branch: in a
  scalar inner loop the `idiv` of `(i + (n - 1)) % n` ran once per entry. A parameter that the conditions of the bounds
  make at least `1`, in every one of their lists (a residue by `n` asks `n ≥ 1`, and `n ≥ 0` is asked of every parameter
  that bounds an index) is divided with C's operators in the host copy without tests, which runs only under those
  conditions (the entry tests them before it sets `all_in`; that they imply it is
  `Kernel.Lemmas.one_le_of_mem_positiveParams`; that the entry in C tests them is listed in the trusted part of
  `Codegen/Lower.lean`). The bounds analysis is slower than the
  lowering, so it runs once per kernel and precision: the first launch in a process (`Host.Jit.findEntry`, before the
  lookup of the code, so for registered and cached kernels too) and the registration pass its conditions
  (`Kernel.GuardedConds`) both to the entry (`Host.Plan.of`) and to the body. The body alone asks for them only when the
  kernel divides by a parameter. The text of an entry and its body takes 1.10 s for `gemvCol32`, of which the analysis is
  0.68, and 0.71 s for `gemmTileC8x48`, of which 0.42 (load 6–18 of 20 cores, so indicative). Then clang moves the
  residue of the outer counter out of the inner loop by itself. Lanyon's Maxwell `ezKernel` shape at 400² (scratch C,
  one core, load 30 of 20 cores, so indicative): 5.1–5.6 ns per entry against 10.4–12.7 with the guards; in vectorized
  loops clang already hoisted the guarded form (no difference). The copy with tests and the device keep the guards.
* **Small arrays of integers bounded by polynomials** (`Prim.picks`, `IR/Prim.lean`): a primitive may say of which
  arguments every integer of its result is one, or `0`; `iget`, `igetAt`, `iset`, `isetAt` do, and the integer analysis
  (`Bound.callBound`) joins the bounds of these arguments when the literal range rule knows nothing. So
  `b[0] := c[gid]; x[b[0]]` and the block base of SciLeanAMR's `g2pTile1` have `Kernel.bound` (SciLeanAMR 28). The bounds
  analysis (`InBounds`) still keeps nothing of an `int[d]`: an index read from one is tested.
* **Facts past an assignment** (`keepFacts`): a statement that assigns locals keeps the facts whose keys have none of them,
  with the bounds that do not mention their values; before, every fact was dropped at the first assignment. A store
  `y[idx[g]]` under `if g < ptr[0]` after a loop that sums into an accumulator has the conditions of the one whose index
  is loaded before the loop (SciLeanAMR 21 b). Still open of that gap: monotone CSR pointers (a), a negative sentinel (c),
  a residue by a table entry (e), relational facts (f).
* **Independence by groups** (`Kernel.Lemmas.independent_of_groups`, `Run/IndependentLemmas.lean`): a launch whose groups
  are each independent and whose destinations determine their group is independent; for groups that store where tables
  say, the second is a fact about the tables (disjoint ranges). The row loop of SciLeanAMR 23 is not in NumLean.
* **Outputs on huge pages** (`jit_alloc_bytes`, `c/numlean_jit.c`): mimalloc puts its arena on transparent huge pages,
  and a stencil whose input and fresh output start at the same offset modulo 2 MB loads about 3× slower (Lanyon's Burgers
  at 4e6 cells and more; `MIMALLOC_ALLOW_THP=0` removes it). From 1 MB on, the storage of an output of a launch starts at
  `2048 + 256 j` modulo 64 KB, so modulo 2 MB too, `j` cycling over 32 values (`mi_malloc_aligned_at`, freed by the
  runtime's `mi_free` like any large array; the assumption is in the docstring of `Host.Jit.newBytes`). mimalloc 3.4
  takes an offset only up to an alignment of 64 KB (above, `NULL`); Lanyon's harness shows 64 bytes of difference are
  enough. Measured with that harness (Lanyon's K1b first stage at 4e6 cells on `madvise(MADV_HUGEPAGE)` memory, one
  core, three rounds at load 5 of 20 cores, so indicative): 23–62 ns per cell at a distance `≡ 0 (mod 2 MB)`, 20.7–22.4
  at 2024 bytes (the smallest gap the stagger leaves to an array Lean places) and 21.1–27.0 at 9960 (the largest).
  End to end, a chained stencil on one thread, with the stagger and with the allocation before (ten alternating pairs of
  processes, the median of the fastest of 16 launches, load 13–26 of 20 cores, so indicative): 2.9 against 9.8 ns per
  cell at 2.09e6 cells (15.9 MiB); 3.3 against 3.1 at 1.25e5 cells (just below 1 MB, not moved) and 3.5 against 3.8 at
  1.4e5 (just above): there the two do not differ.
  Two outputs share their offset only when a multiple of 32 such allocations lies between them (a launch that a team
  runs may take two); an output and a large block that mimalloc places as it comes never do. No offset in the storage of
  `Tensor` was needed. Arrays that Lean allocates (`Tensor.ofFn` on the host) are not moved.
  `Tests/Kernel/Host/OutputOffsets.lean`.
* **Small tensors of a size known at run time** (Lanyon's Euler E1) stay loops and heap objects: Lean's compiler
  specializes on instances and functions, not on a literal `m`, so `R^⟦m⟧` code generic in `m` cannot be unrolled from
  NumLean. Lanyon's route stands: the launches at the literal `m = 3` (`Tensor.ofFnK`), where the kernel language unrolls.
* `Tensor.row`, `Tensor.sumRows` and `Tensor.Lemmas.sumRows_eq` (`SmallTensor/Convert.lean`): the rows of `R^[n, m]` as
  `R^⟦m⟧` and their sum, one `Tensor.sum` per column (Lanyon's `total`, `l1Error`), each over a copy of the column: `m`
  allocations and `m` strided passes. A reduction along an axis as one compiled kernel is open; `SmallTensor.Lemmas.ext_nat` and
  `FinHTuple.Lemmas.ix1_toFin1` are the extensionality by natural indices.

## Primitives with preconditions

Motivation: computing the cell of a point, `cell = ⌊ξ⌋` with `ξ ∈ [0, B)`, with **one bare conversion** in the
generated code, no clamp, no bisection; the integer range of `cell` (needed for machine integers and for unchecked
loads) comes from a proof the caller gives at the launch.

* **`Prim.pre?`**: a primitive may have a precondition. **The semantics stays total**: a call whose precondition fails
  still has the value `f.spec xs` in the reference and every proof; only compiled code is promised to agree, and only
  under the precondition. The range rule and the text of the library operation (`LibOp.Pre`) are sound under it.
* **`Lib.floorIn lo hi`**: one meaning, the exact floor `ROps.floorInt`, with two texts: a truncation `(int)x` when
  `0 ≤ lo`, a truncation and a correction when `lo < 0`. The bounds are Lean literals, so both analyses use them; a
  run-time `hi` only if a kernel needs it. `(int)` then a widening, not `(int64_t)`: the 32-bit conversion is packed
  below AVX-512DQ.
* **The launch obligation `Kernel.CallsPre` is eager**: every call of an evaluated expression counts, both sides of
  a `select`, because the bound analysis and the machine semantics evaluate both. A call that holds only on some
  inputs goes under a statement `if`.
* **Separate launches with a proof** (`KernelOps.launchPre`, `launchNewPre`); the
  launches without a proof run the semantics, with the reason, for a kernel with preconditions. An auto-param on the
  existing launches was rejected: every launch would reduce `hasPre` of its kernel during elaboration, and it fails
  for a family with a variable member.
* **The trusted launch `Host.Jit.launchWith` takes `CallsPre` in its type** (an erased argument), so that a future launch that
  forgets the check does not compile, instead of being undefined behaviour in C.
* `CallsPre` is its own definition, parallel to `Prog.GuardedLoadsInBounds`, not a generalisation of `Expr.GLoads`.
* A launch whose bounds the analysis cannot find runs with bounds tests; there is no launch that takes the caller's in-bounds
  proofs in their place ("Open").
* **From a proof about points to the obligation**, the author proves a short lemma from `ElemKernel.Lemmas.callsPre_toKernel` (the worked example is
  `g2pA_callsPre`, `Benchmarks/Kernel/Host/CellIndexBenchmark.lean`).
* Rejected: a clamped `floorIntClamp lo hi` (a `min`/`max` per axis for a proved fact, and it hides bugs: a point
  outside its block snaps to the boundary cell); a floor by bisection (`log2 B` selects per axis); a host pass that
  computes the cells into an `int` buffer (5–10 times the kernel); a run-time check of the precondition per launch
  (kept only as a `Decidable` helper for tests, `Machine/InBoundsDecidable.lean`).
* Trusted, as for `fma` and `tanh`: the texts of `truncI32` and `floorI32` compute `ROps.floorInt x` at `Float32` and
  `Float64` whenever `LibOp.Pre` holds. The conversion does not depend on the rounding mode or on flush-to-zero.

## Parallel host kernels

* NumLean's own pool (`c/numlean_par.c`): fork-join, launch slots with generations, a budget of threads, futex
  parking, `pthread_atfork`, topology from sysfs. Cache affinity: a fixed range per participant and the same worker
  per index (an update of 17–67 MB on 16 threads ran 3 times faster than with one shared counter).
* The team of a launch is chosen by its number of operations, which the entry computes from the extents and the parameters
  (`Kernel.work`): a loop whose length is a parameter counts with its length, and an entry
  counts at least as much as one of `y := a x + y` (a copy is bound by its memory as an update is). Every launch, the tiles of `gemm` too, gets a team that grows with its
  work, by the schedule `axpy fast` of the tuning table; of `gemm fast` the floor alone is read, for the regime below. The dispatch takes the compiled kernel when a call is large enough for several threads (`Host.parWorth`), whatever the
  threads of the process: loop and kernel round differently, and the bits must not depend on the process.
* The matrix product chooses by regime, from the floor of `gemm fast` on: packed panels of `B` while `B` fits in a share of the L3 cache of a domain,
  row blocks beyond.
* A worker spins about twice the average of its own idle times below 200 µs, else 2 µs: a fixed 50 µs had the same
  speed and burnt a seventh of the CPU after long gaps.
* Measured and rejected: the serial text inline in the driver of a parallel kernel (1 % at `n = 64` for twice the
  C); recruiting from the caller's L3 domain and pinning the workers (up to 1.57 times for teams of one domain on
  cached data, but 0.72 for team 8 at `n = 512`).

## The backend of a model

`RealModelOps R Rs` (`Kernel/Model.lean`) carries the backend of its scalar, the field `toKernelOps : KernelOps R`, so code generic in
the model launches where the scalar lives, with no binder `[KernelOps R]`.

* **Why a field of the model.** The host's instance applies to every scalar (`[HasHostScalar R Rs] : KernelOps R`, `none` at a scalar that
  is not the host's). While the model had no backend, generic code found that instance at `CL Float32`, and a map ran entry by entry:
  right values, no error, two launches per entry. So the field has **no default**: a model without a backend does not compile.
* **A field, not a parent**: the type of `KernelOps R` depends on the small tensors of `R`, which are fields of the model.
* **Priority 500**: above the host's instance (100), below a backend's own instance (the default, 1000). At a concrete scalar the two
  routes are one instance (`with_reducible_and_instances rfl`, `Tests/Scalar/ModelKernelOps.lean`).
* **Complex scalars**: there is no `KernelOps K`, since a tensor of `K` is launched as the storage of its parts. `ComplexModelOps R K Ks` takes the real
  model as an argument, and its backend is the one of `R`; a field of its own would be a second route to `KernelOps R`.
* **Where the classes are**: above `Kernel/Run/Launch.lean`, because of this field. Code below the kernel language binds the operation
  classes it uses, not a model.

## Device kernels

A device backend (NumLeanOpenCL) gives `KernelOps (CL K)`, also as the field `toKernelOps` of its scalar models (the section above), prints
`Kernel.toOpenCL` once per kernel, and takes
NumLean's structures `tensorRingOpsByLanes` and `Cx.tensorRingOpsLanes` over it, with their rounding theorems. The
rule for speeding them up: where a body changes, **a new operation stands next to the old one**, proved to be the same
tensor in every model (`X_eq`); the structures take the new one and re-prove their laws by rewriting, and the old
operations and their theorems stay (the host proves its compiled operations equal to them by name). Fresh outputs
that a launch provably covers (`Kernel.Covers`) are not filled. Details and numbers: `docs/performance/device.md`.

## Kernels that proofs read: the notation and the lemmas

What the proofs of a downstream project met (Lanyon, K5) and what the notation and the lemmas do (the changes for
downstream code: `docs/migrations/2026-12-kdsl-fix.md`):

* **`kernel_fn` binders**: the argument tuple and the destination are hygienic (`xs`, `d` of the expansion); an argument
  named `d` or `xs` is the argument (`Tests/Kernel/Notation/FnArgNames.lean`).
* **`vec(…)` and `[[…]]`** elaborate to `Expr.ofFn1`/`Expr.ofFn2`, whose types match the expected ones syntactically, so
  `rw`/`simp` with `Expr.Lemmas.eval_ofFn1`/`eval_ofFn2` work at instance transparency (`Notation/VecTerms.lean`).
* **Calls of kernel functions inside `vec%`, `sum%`, `mat%`** are lowered to statements before the staged expression
  (a `let mut` vector or matrix filled by staged loops; the same order of additions as a `sum%`); also in the steps of a
  work-group program (`Notation/StagedCalls.lean`). A `let x : τ := e` is elaborated at its declared type.
* **The literals `0` and `1` at a generic model**: `RealModelOps` has the laws `natCast_zero`, `natCast_one` (filled by
  `rfl`/`simp` at the instances), and `RealModelOps.Lemmas.litNatVal_eq_natCast` turns a kernel literal into
  `(n : R)`.
* **Launch lemmas on literal tuples**: a kernel that proofs launch is declared `@[reducible] def`, so that
  `getElem_run`/`getElem_runArr` rewrite `k.run (a, b, ()) …`; the side conditions are `@[simp]`
  (`AnyBuf.Lemmas.size_ofTensor`, `dims_ofTensor`, `Ty.Lemmas.scalar_arr`, `scalar_vec`,
  `Lemmas.axisIndex_toFin_pair_zero/one`; `Tests/Kernel/Run/LaunchLemmas.lean`).
* **In place on two axes**: `x[i, j]` at the indices `@[i < m, j < n]` of the work item is written on the axes of the
  launch (`gaxis 2 0 * dim(x, 1) + gaxis 2 1`); `Body.ownLoads j w true` accepts it, and
  `ElemKernel.Lemmas.inPlace(W)_of_ownLoadsAx` needs the extent of the second axis of the buffer to be the launch's
  (`rfl` for `AnyBuf.ofTensor` of `R^[m, n]`; `Tests/Kernel/Run/InPlaceAxes.lean`). Rank 2 only. The rewrite applies
  to every per-element kernel on two axes, in place or not, so their C reads `gaxis` at such loads (no measurable cost
  at 2048 × 2048).
* **`@[jit_precompile]` and kernel functions of a package**: before the kernel is evaluated, the definitions that the
  interpreter may not run (of modules imported without `meta import`, and those of the module that lead to one) are
  written out (`Host.Jit.inlineUncompiled`; `Tests/Kernel/Host/JitPrecompile/KFunCall.lean`).
* **`simp` and the extent of a small tensor**: `HTuple.Lemmas.numel_leaf`, `numel_unit`, `numel_prod` are rewrites, not
  `rfl` lemmas, so `simp` no longer rewrites `h(m).numel` or `h(m, p).numel` inside the implicit arguments of
  `Tensor.ofFn f : Tensor (R^⟦m⟧) I` or `Tensor (R^⟦m, p⟧) I` (which left a term type-correct only at default
  transparency, where no lemma about `Tensor.toTensors` matched in a generic model);
  `Tensor.Lemmas.getElem_toTensors_ofFn` (`Tests/SmallTensor/RowsGeneric.lean`).
* **The value of a work item by `vcgen`** (`docs/design/kernel-vcgen.md`): triples at a fixed model
  (`Body.At c Γ τ`, `Stmt.At c Γ`, the context `c : Ctx R S` in the program type), one rule per statement and per
  number of arguments of a call (a bug of Lean), the evaluation `simp only [kernel_eval]`, `@[kernel_body]` for the
  body of a kernel as an equation, and the IR printed in the kernel notation. K5's face-speed and Euler minmod stage
  kernels: `Tests/Kernel/IR/VcgenEuler.lean`, about 2 s and 7 s.

## The language of `kernel%`: staged choices, powers, copies of shared arrays

What SciLeanAMR's kernels needed (`NUMLEAN_GAPS.md` 29, 35, 37, 47, 63, 104) and what the notation does:

* **`if% c then … else …`**: a choice made when the kernel is built, on a Lean `Prop` `c` (a degree, a flag of the
  caller): the Lean `ite` of two IR terms, on which the proofs `cases`/`decide`. The IR of a statement `if%` has one branch
  only; that of an expression `if%` too, except for calls of kernel functions (below). An
  expression, a statement (the `else` optional), the last statement of a kernel or of a kernel function (the `else`
  needed), and around steps of a work-group program. There, as a loop of the group, an `if%` that holds a `syncgroup`
  ends the step before it and the step after it, whichever branch is taken: it is not its branch written in its place
  when the statements around it would share a step (`Tests/Kernel/Notation/StagedIf.lean`).
  **An expression `if%` keeps the calls of kernel functions of both branches**, with their arguments and the loads in them:
  they are lowered to statements before the choice. `return if% c then f(u[gid + 1]) else 0.0` at a false `c` still loads
  `u[gid + 1]` and calls `f`, and the bounds analysis sees the load. To leave out a load at a boundary that is an argument
  of a call, write the statement `if%`, whose branches keep their calls inside.
* **`x ^ k`** with `k` a numeral, the variable of a staged loop or `↑(n)`: `RUn.npow k`, the power of the model
  (products for `k ≤ 3`, C `pow` above, as `Float64.powNat`), on reals and by component on vectors. **`prodPow(x, k)`**:
  `k` products from `1` at every `k`, the IR `Expr.prodPow`, whose meaning is `KernelLang.prodPow` (`x ^ k` at `ℝ`:
  `Lemmas.prodPow_real`); for a moment of high degree that must not call `pow` (`Tests/Kernel/Notation/Powers.lean`).
* **A step that reads a shared array it stores to** (`tile[c] := min(tile[c], u)`, a Gauss–Seidel sweep in the group):
  a step reads the shared arrays as they were when it began; the code stores at once, so such a step is refused
  (`Prog.stepsOK`). The notation writes it as the meaning it has: the group copies the array into a shared array
  `_prev_tile` (`for% p in group`, `syncgroup`) and the step reads the copy (`Elab.copyShared`, a pass on the syntax
  before the steps are elaborated). Nothing trusted changes: the IR is the program, and its steps pass the check. A
  step whose every access is `[lid]` is left to `Prog.stepsOK`. Cost: a store per entry and a barrier per step, and
  the shared memory of every array copied twice over (the copy is one more entry of `Kernel.shared`, once per array): on
  a device this can exceed the local memory of a group where the program as written would fit. Nothing reports the
  added size yet (`Tests/Kernel/Host/StoreOrder.lean`: `rotateCopied` launched under its proof of independence and
  compared with the interpreter; `relaxCopied`, whose step stores to the neighbour's entry, only by its code and the
  interpreter, for want of a lemma for such a step).
* **A function of a position vector** (a tree of signed distances): no new construct. A Lean function lowers the tree
  to one IR expression of the position by structural recursion, `ir%` puts it in a kernel, and its evaluation lemma is
  proved by the same recursion (`Tests/Kernel/Notation/PosShapes.lean`).
* **`floorInt` at the floats** runs C `floor` and a conversion to `int64_t` for `|x| < 2⁶³`, the model beyond
  (`implemented_by`, trusted, `docs/TRUSTED.md`); the host key of a cell (`Int` of a point) costs 11 ns per point,
  1.04–1.08× `(Float.floor x).toInt64` (`Benchmarks/FloorBenchmark.lean`, 10⁶ points). In a kernel the floor is `Lib.floorIn` (above).

* **Groups of axes** (SciLeanAMR 31): `@[ib < nb, i[d] < e]` launches over `1 + d` axes for a Lean number `d`. `i[a]` and `e[a]` at a
  staged index (`for% a in [0:d]`, a numeral) are the axes of the launch, `gaxis (1 + d) (1 + a)` and `odim (1 + a)`, with the
  bounds that the analysis knows of them: the load `x[p]` of the Horner sum `p` over the group is in bounds for every `d`
  (`cellK` in `Tests/Kernel/Notation/AxisGroups.lean`). `i` alone is the vector `int[d]`, also at an index of run time. Two other
  forms were weighed: decoding `gid` by divisions hides the bounds and costs divisions, and a macro that writes `d` axes
  needs a numeral. The meaning: `Expr.Lemmas.eval_axisIn`, `getFlat_eval_axesIn`, and `Axes.Lemmas.axisIndex_cons_zero`,
  `axisIndex_cons_succ` for the position `i * es.prod + q`.

## Work-group programs that proofs read: values, independence, several outputs

Lanyon's K5 wrote the minmod stage of Euler 1D as a work-group program (each face once, in shared memory: 0.98–1.14×
C at 1 thread) and proved its independence, but not its value: the only route to an entry of `Kernel.runNew` was
`getElem_runNew_of_store` after evaluating every step of the group by hand. The decisions (the test that pins each is
`Tests/Kernel/Run/GroupStage.lean` unless said):

* **The value of a group by the shape *compute, share, use*** (`Prog.Lemmas.out_eval_share`): three steps, the first
  computes private variables and stores nothing, the second stores into shared arrays and assigns nothing, the third
  reads them and stores to the outputs. Its hypotheses are about one work item and one statement at a time (what a
  step computes from the private variables of the item, what it stores), so a proof states three short lemmas about
  `k.step0`, `k.step1`, `k.step2` (`derive_steps`) and never unfolds the group: the shared arrays are known only by
  `SharedHolds` (they hold what the second step stored), which comes from **the owner of a position**
  (`Prog.Lemmas.get_sh_step_of_owner`: in a safe step the value one work item stores is what the array holds). The
  safety of that step is the same `Stmt.StepSafe` that the independence proof needs. The pattern is that of the lane
  programs of `Lib/Reduce.lean` (`Lemmas.lanes_out`, `Lib/ReduceLemmas.lean`), made generic. A `WP` for `Prog` was the alternative:
  it is the general tool, but a `vcgen` over the vector of all work items is what made the hand proof slow; the shape
  lemma covers programs of the shape *compute, share, use*. One is proved with it, the reduced minmod stage of K5
  (`stageG`); whether the other stencils and tilings of the downstream projects have the shape was not tried. A
  longer program does not compose from it: the lemma gives the stores to the outputs, not the shared arrays and private
  variables after the three steps ("Open").
* **The independence of a tile program from its keys** (`Kernel.Lemmas.independent_of_tileKeys`): a group `g` that
  stores the `w` scalars of the cells `g (L - 1) + lid` for `lid < L - 1` is independent, given race-free steps. The
  keys come from the same group equation as the value, so the value proof gives the independence in a few lines.
* **Several outputs per element** are a per-element kernel whose element is a small array of `m` reals, split
  across `m` outputs (`ElemKernel.toKernelSplit`, `ElemKernel.runSplit`, `runSplitInPlace`): the work item `i` stores
  component `c` at position `i` of output `c`. Independence is free as for one output, in place is the check
  `Body.ownLoads` per output buffer, and the value is `evalAt` component by component. Rejected: a tuple type in the
  IR (a new type everywhere for one launch shape), and three launches as Lanyon's Maxwell has them, for the API: one
  launch has one specification, and one check that it may run in place. It is not chosen for its speed: at `10^6` cells
  and 1 thread, one launch with three outputs took 0.97× and 1.24× the time of three launches in two runs, 0.87× and
  1.09× in another, all on a loaded machine ("Open", K5 leftovers).
* **A kernel of a family, launched in O(1)**: `Kernel.memo fam a` (already there) keys the memo by the family and
  its argument, so `(Kernel.memo stageG L).runNew …` is the launch of `stageG L` that does not walk the kernel at
  every call (7.8 µs against 132 µs at 256 cells, 17×, at 1 thread and a load below half the cores,
  `Benchmarks/GroupStageBenchmark.lean`: within the budget of 50 µs a launch); it is reducible,
  so the proof of `stageG L` is the proof of the launch. No `Kernel.prepare`: the memo already is the prepared
  kernel, keyed by the family and its argument.

## No silent fall-backs

A launch that does not run what its author expects (the interpreter instead of compiled code, the C with bounds tests
instead of the C without, a kernel compiled at the first launch instead of with its module) gives the same value, so
no test of values sees it: only its time does, and a slow path found by timing has cost days downstream (Lanyon's
Maxwell and Euler 2D, SciLeanAMR's gap 22). So each such path is reported in one of three ways, chosen by what can
know of it and when:

| fall-back | where it is decided | reported |
| --- | --- | --- |
| a launch of more than `semanticsSmall` work items without compiled code | at run time (`runSemanticsLarge`) | a stop, unless `NUMLEAN_ALLOW_SEMANTICS=1` (above) |
| a launch of at most `semanticsSmall` work items without compiled code, or whose numbers the host's test refuses | at run time (`runSemanticsSmall`, `Run/Semantics.lean`) | counted per launch description (`interpretedLaunches`); a line on standard error at the first one of each under `NUMLEAN_JIT=warn`; **a stop** as above under `NUMLEAN_STRICT_COMPILED=1` |
| a launch of compiled code whose bounds conditions fail, so that the C with bounds tests runs | at run time, by the C test of the launch | counted per kernel (`Host.Jit.testedLaunches`); a line at the first one of each kernel under `NUMLEAN_JIT=warn`; the verdict of an `ofFnK` call site is a value (`Tensor.ofFnKVerdict`) |
| a launch whose kernel object is made for the launch, no constant, so that the compiled code is found by comparing the kernel | at run time, where no kept kernel is found (`Prepared.ofKernelKept`) | counted per kernel from the second one on (`Host.Jit.rebuiltLaunches`), from the first one on when the memo does not recognise the kernel (`memoForgets`); a line at that one under `NUMLEAN_JIT=warn`; so too a question for the code (`kernelCompiled`) |
| a definition whose kernels compile at their first launch (the JIT) | at elaboration (`linter.numlean.jitSites`) | a warning, unless the definition has `@[jit_precompile …]`, `@[jit_unfold]`, or says that the JIT is meant: `@[jit_at_launch]` |
| which kernels a library launches | at elaboration | `kernels_of% p`, the closed kernels that the declarations under `p` launch, for a test that asks each for compiled code |

**Why counts and lines, not stops, for the small ones.** A small interpreted launch is the intended backend at `ℝ`
and in `#eval` of small examples, and a launch with bounds tests is correct and only slower: a stop would break code
that is right. The count is what a test or a benchmark asserts (`interpretedLaunches = []`,
`testedLaunches = []` after a run); the line is what a person reads; the strict mode is for a program that must
never interpret (a host scalar whose dictionary is lost, SciLeanAMR's gap 22). The counts are a state of the process,
read in `BaseIO`: no value of the logic depends on them. The strict mode holds at every scalar, also for the default
`KernelOps` at `ℝ`: under `NUMLEAN_STRICT_COMPILED=1 lake build` every `#eval`, `#guard` or `native_decide` that launches
a kernel of a few work items at a scalar without compiled code ends the `lean` process, as a large one does without
`NUMLEAN_ALLOW_SEMANTICS=1`. Give the variable to the programs, not to the build.

**What is counted where.** `interpretedLaunches` is kept in Lean by the small branch of `runSemanticsLarge` (every
backend: the host's refusals and the default `KernelOps`), keyed by the description of the launch: `the kernel X (host)`
or `the kernel X (the default `KernelOps`)`, `X` its name when `Kernel.memo` gave it one, else the end of its C and a hash of the whole C. The description is
asked at every launch, so it must be cheap: the text of an unnamed kernel is printed once per kernel object and kept in
the memo of the runtime (`Host.Jit.describe`, tag `3`; printing the C costs about as much as a small interpreted launch,
review 2 of this node measured 85 µs; `Tests/Kernel/Host/Fallbacks.lean` asserts one text over five launches). The
default `KernelOps` is below the host, so it asks for the description in `BaseIO` (`defaultWhat`, `runSemanticsLargeBy`),
and the host's JIT puts its own (`setKernelLabel`) when it is initialised. `testedLaunches` has the same keys. `testedLaunches` is a word of the cell of each prepared kernel (`c/numlean_jit.c`), counted on
the fast paths of the C with one relaxed atomic add; the first tested launch of a cell takes the general way, where
Lean registers the kernel by its description and prints the line. Only launches with verdict `1` count: a refused
launch is an interpreted one.

**The verdict of a call site.** `Tensor.ofFnKVerdict f c` is `Host.verdict` at the parameters and buffers that
`compile_ofFn` built for `Tensor.ofFnK f c`, over the axes of the index type: what the logic says the launch runs (the
C test of a launch is `Host.verdict` or safer). A test of a call site restates `f`, not the tuples of its parameters.

**What `kernels_of%` reads.** Every constant under the prefix (a private one by the name it has in the source) that launches (`JitUnfold.coverage`), not one that is
looked through (`@[jit_unfold]`, the call sites of `compile_ofFn`): its definition is read as `@[jit_precompile]`
reads it (`Host.Jit.kernelsOf`), so it also sees a kernel launched by hand. A kernel that is not closed (it depends on
a parameter of the declaration) is an error that names the declaration; `without q` leaves out the prefix `q`.

Gaps closed here: Lanyon `lny-silent-interp`, `lny-bounds-verdict` (the verdict and the count; the tighter bound of a
selected index followed in "The loops of a host launch"), `lny-kernels-of`; SciLeanAMR 129 (the per-definition silencer; one attribute for a whole
namespace stays open), and `nf-cpu-supports`, closed before (`Host.Jit.cpuSupports : String → BaseIO Bool`, pinned
by `Tests/Kernel/Host/Fallbacks.lean`).

## Open

* **Groups of axes**: a load `x[ib, i]` at a group (write the Horner sum), a group in `items`/`groups` of a work-group program,
  and the check in place (`Body.ownLoads`), which knows the axes `@[i < m, j < n]` only.
* **Fall-backs**: one attribute for every map of a namespace (SciLeanAMR 129).
* **Reductions along an axis** (`Tensor.sumRows`): one pass of a compiled kernel in the place of a copy and a sum per
  column.
* **Quotients and remainders** (`Machine/InBounds.lean`): a load at a quotient written as such (`x[gid / 2]`, `x[t[i] / M]`) has an
  exact condition for scalars (`InBounds.quotAlts`). Not covered: a load of small tensors at a quotient (up to `n - 1` scalars more than needed are asked, so a buffer
  of the exact size keeps its tests), a quotient by a literal inside a sum (`(i / 2) * (m / 2) + j / 2`). The bound of a quotient by a number
  of the launch (`Bound.Atom.cdiv`) would do for both, with an atom for a literal; it changes the conditions of the kernels of
  `Lib/` with literal divisors, so all of them have to be looked at.
* **An entry of a table that may be negative** (`select(0 <= t[i], t[i], 0)`, `-1` for "no neighbour"): the condition that no element of the table is
  negative (`Cond.elems`) is asked where the entry is loaded, not where a bound uses it, so such a kernel keeps its tests. The same holds for an
  `int` parameter that is a negative code. It needs bounds that carry their conditions, a change of the whole analysis.
* **Indices read from an `int[d]`**: `Kernel.bound` follows them (`Prim.picks`), the bounds analysis does not, so a load at
  such an index is tested.
* **Neighbours by an equality**: `select(i + 1 == n, 0, i + 1)` and `select(i == 0, n - 1, i - 1)` keep their tests at every
  `n`, because the negation of `==` gives no fact (`InBounds.cmpFacts`); written with `<` or `≤` they launch without.
  Under `i < n`, `i + 1 ≠ n` would give `i + 1 < n`, and `i ≠ 0` gives `1 ≤ i`.
* **NumLeanOpenCL and preconditions**: its `launch`/`launchNew` must refuse a kernel with `hasPre` (semantics with a
  message) and override `launchPre`/`launchNewPre` with its compiled text, before SciLeanAMR runs a `floorIn` kernel
  on a device. Also open: a launch that takes the caller's
  proofs of the bounds (`Prog.GuardedLoadsInBounds`, `Prog.StoresInBounds`) in the place of the tests, for a CSR row loop (add with
  a caller); `sub_floorIn_exact` needs a law that small
  integers cast exactly.
* **Threads**: the cost per entry of a launch (a column-major update through two axes is bound by its walk, not by
  memory); a tuner for the schedules other than the matrix product's; the fork-join cost of the pool at 16 threads
  (5–9 µs against 2 µs for OpenMP); launches not on the pool (the complex gather, the untiling of the strips, the
  complex products below a strip, `gemmBatch`, the reductions). Sums and dot products by a fixed number of groups,
  so that their bits change once and then not with the threads. Recruiting by domain for launches that do not get
  the full team.
* **Parallel reductions of a map**: `mapSum` and `mapMax` are one work item, in the order of their law, on every backend. On a device
  that is slow for long inputs; a reduction by lanes of a user's function has no operation (`(x.map f).sum` is one, with a
  tensor between the two launches).
* **The device**: the fused complex matrix-vector product (`docs/performance/device.md`, "Open").
* **The front end of `ofFnK`**: `RCOps.csin`, `ccos`, `cpow`, `clog`, `csqrt`, `ctan`, `csinh`, `ccosh`, `ctanh` in maps (the
  primitives `sinh`, `cosh`, `atan2`, `copysign` first); several outputs that are small tensors or complex, and
  `updateK` of several fields (`runSplitInPlace` exists, no front end); peeling the edges of `ofWindowK` (an interior loop
  without remainders, which the compiler could vectorize); the cost of `Tensor.ofFn` per entry against the flat loop,
  at a generic scalar and over a product index, not judged (`Benchmarks/FinIndexBench.lean`, D, was run on a loaded
  machine); the conditions `b = false` (a closed `b`) and `==` on `Nat` and `Fin`, still refused (write `!b`, `=`).
* **`compile_ofFn`**: the rest of the fixed cost (the run-time test whose bounds are known by typing, the zero fill);
  the direct launch for kernels with buffers of integers; small tensors at non-literal indices, ranks above 2,
  small-tensor `let`s inside loop bodies, vector loads; other leaf index types (`Idx`, `FinHTuple`); reverse mode.
* **More variants per tuning key** (tile sizes of `gemm`, lanes of the reductions), and the host tuner inside the
  library (it uses the layouts of `Benchmarks/Kernel/Host/TableLayouts.lean`).
* **Bounds of private integers read from tables** (SciLeanAMR `NUMLEAN_GAPS.md` 37 (3)): an integer assigned from an
  entry of a buffer has no bound for the integer analysis, so an index made of it is checked at run time. Not done.
* **The copies of shared arrays** (`Elab.copyShared`, above): a launch of `relaxCopied` under a proof needs a general
  `Prog.Lemmas.stepSafe_groupFor_own` (any `L`, `n`; the test's `stepSafe_copy` covers `L = n = 4` only) and a lemma
  for a step that stores to a neighbour's entry; nothing reports the shared memory the copies add (`sharedSizes`), which
  a device backend should check against the local memory of a group.
* **`pairLet?`**: a `let` of a structure other than `Prod` is not split into its fields; it is substituted.
* **Expression `if%`**: the calls of kernel functions in both branches, with the loads in their arguments, are lowered before
  the choice, so both run and both are seen by the bounds analysis. The fix is to lower a branch's calls inside the
  branch. It is not local to `anfSyn`: the value of the branch needs a temporary, whose type is known only where the
  scopes are (`elabBody`, `elabPre`, `preScope`), so it is a statement of its own there, as `kcall%` is. Until then the
  statement `if%` does it.
* **NumLeanAD on a device**: its device test imports the former `NumLeanKernelOpenCL` and is not ported.
* **K5 leftovers**:
  * the kernel functions K5 could not write (buffer arguments, several results, the axis as an argument, function
    arguments, shared statements, IR built by Lean, specifications at `RealModelOps`) are in
    `docs/design/kernel-functions.md`, with K5's stage kernels written again in `Tests/Kernel/Notation/EulerStage.lean`;
  * a `kernel_def` command: the kernel reducible, so that the launch lemmas rewrite literal parameter tuples, and an
    equation lemma for its body (Lanyon's `kernel-unfold`) — one item, in the place of `@[reducible] def`;
    the equation lemma is `@[kernel_body]` (`k.body_eq`, `docs/design/kernel-vcgen.md`); the reducible kernel for the
    launch lemmas is still open;
  * launches over two axes, reindexed to a tensor of rank 3: `ElemKernel.Lemmas.getElem_runArr_uncurry`
    (`((k.runArr p ins (I × J)).toTensors.uncurry)[(i, j, c)] = …`) and the row-major bookkeeping
    `fromFin (Fin.cast _ (toFin (i, j, k))) = ((i, j), k)` (Lanyon `GAPS.md`, launch-lemmas refined for two axes);
  * the in-place check on axes for ranks above 2;
  * the read `(⊞ k => g k)[t]` of a builder over `Fin m` at a `t : FinHTuple h(m)` has no `simp` lemma.
  * work-group programs: group-uniform private variables are lowered as per-item arrays (SciLeanAMR 27, a change of
    the trusted lowering with a uniformity analysis); the reduced stage of `Tests/Kernel/Run/GroupStage.lean` runs with
    bounds tests (periodic indices `(j - 2 + 2n) % n` have no bound) and is **1.66× its per-element form at `10^6`
    cells** (28.6 ms against 17.2 ms at 1 thread, load below half the cores): it misses the budget of 1.2×, so on the
    host the reduced K5 shape is slower than computing each face twice; the value lemma covers the shape *compute, share, use*, not programs with loops of the group
    around steps (a `WP` for `Prog`); `ElemKernel.runSplit` splits elements of reals only (not of small arrays); the
    half step of `B` of `Tests/Kernel/Run/ElemSplit.lean` runs with bounds tests, its three-output launch and each of
    its one-output forms alike (the neighbours `select(j + 1 < ny, j + 1, 0)`, `i * ny + jn` with `i = gid / ny` have
    no bound), so `Benchmarks/ElemSplitBenchmark.lean` compares two launches with bounds tests; at `10^6` cells and
    1 thread the one launch was 0.97× and 1.24× the three (two runs, at loads 33 and 13 on 20 cores: not judged), so
    the saving of one launch with several outputs on the host is not shown.
  * the race-freedom of a step that computes and stores in one statement (Lanyon's group-step-split, over 3 minutes
    of `simp`): `Stmt.storeKeys` and `Stmt.Lemmas.sharedKeysAll_writes` give the keys from the index expressions, but
    evaluated in the environment the statement builds (`seq` threads `a.eval`, `letMut` threads `e.eval`), so `simp`
    still meets the computation; on the reductions of `Tests/Kernel/Run/GroupStage.lean` (`stageG1_step0_safe`) this
    route is no faster than `Stmt.writes`, and neither is slow, so the speed-up is **not shown**. A cheaper route needs
    keys that skip the `letMut`/`assign` values no index reads, or a `simp` set that keeps `Expr.eval` of them folded;
    first, measure what makes the Lanyon proof slow on its real stage.
* **`Ty.width` and `Ty.outWidth`** are two widths of an element type; one should go.
* **The 32-bit index text** computes an index with the wrap of the semantics and is not vectorised; the host runs the
  64-bit text (`docs/performance/host.md`, "The integers of the C").
* **`AddZeroExact`** is a hypothesis of the rounding theorems of `Ring/`; it could be a field of
  `LawfulRoundingROps`, which every instance can prove.
* `copyGather`, `copySliceSelf`, `swapSliceSelf` and the complex `TensorType` run NumLean's loops.
* **Powers** (`RUn.npow`): a power of a complex value `z ^ n` is not translated: the IR has no complex power, and the translation has no law
  `z ^ 2 = z * z` (`LawfulRoundingRCOps.npow_two`), so it needs a complex node (`Cx` lanes) printed as
  `Complex64.powNat` computes it. An integer
  exponent `x ^ (k : Int)` is not translated by `compile_ofFn`. On the host, `x ^ (k : Int)` with a
  negative literal `k` does not fold when Lean compiles it (`Int.neg` of a literal stays a closed constant): a
  branch at run time before `pow`, where `x ^ (-1)` could be `1 / x`.
