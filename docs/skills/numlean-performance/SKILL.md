---
name: numlean-performance
description: Use when writing or reviewing NumLean code that must run fast (numeric kernels, tensor loops, element-wise maps, small tensors), when a NumLean program is slow at run time, or when checking that a kernel compiles to the C it should (no boxing, closures or allocation; fma; the speed of hand-written C). Not for slow elaboration: that is `lean-performance`.
---

# Writing efficient NumLean code

This skill is about the speed of the code that **runs**: the compiled Lean and the C of the kernels. The speed of
elaboration (slow `simp`, instance search, proofs) is the skill `lean-performance`.

How a tensor operation reaches compiled code (the dispatch, tuning, threads, fall-backs) is described in
`docs/design/overview.md`, "Kernels and backends", and the decisions behind it in `docs/design/kernels.md`. This
skill is the practical side: what to write, and how to check it.

## What runs

- At `ℝ`, `ℂ` and `Array` storage the generic loops of NumLean run (`Interface/Host/`).
- At `Float32` and `Float64` on `Buffer` storage, `TensorRingOps` is a size-aware dispatch
  (`Kernel/Host/Auto.lean`): small calls run the generic loops, large calls run kernels compiled to C, and the
  threshold comes from the tuning table that was baked in at build time. The complex floats work the same way
  through `@[csimp]` swaps (`Kernel/Host/CsimpSwaps.lean`).
- A large matrix product, matrix-vector product, element-wise update, copy or scatter runs on several threads.
  The bits of the result do not depend on the number of threads; `NUMLEAN_THREADS` changes only the speed.

## Rules for fast code

- **Make kernels constants.** A launch at `Float32` or `Float64` finds its compiled code by the text of the kernel, also in code that is
  generic in the scalar. The text is computed once per kernel *object*: a kernel built at every call (a family at a run-time argument)
  comes from `Kernel.memo` or a table (`Kernel.built`).
- **Make the scalar concrete for loops.** A Lean loop that is generic in `R` is fast only where the compiler specialises it.
- **A method of an instance is a constant.** `@[specialize]` does nothing inside an instance-reducible definition (Lean 4.37.0-rc2), and
  every `instance` is one: a loop written in a field of an instance runs with boxed scalars and closures when code generic in the scalar calls
  it, 5 to 250 times slower. Write the loop in a plain definition at the concrete scalar, one per number of axes, and make the field that
  constant (`docs/design/instance-methods.md`). `CodegenCheck.unspecializedInstances` finds the instances of a package that do not.
- **Use the tensor operations, not entry-wise `ofFn`.** Prefer the class operations (`axpy`, the matrix product,
  …) and `Tensor.map`, `Tensor.zipWith`, `Tensor.mapSum`, `Tensor.mapMax` (`NumLean/Kernel/Map.lean`) over
  `Tensor.ofFn fun i => f x[i]`. `compile_map` translates `f` to a kernel, launched from `KernelOps.loopBelow` entries on (400 for
  a map and `mapSum`, 128 for `mapMax`); below it runs the Lean loop, which is fast only where it is specialised: in a definition
  generic in the scalar that is not (`@[inline]`, `@[specialize]` or a caller that specialises it), it costs 100 to 150 ns per
  entry. A reduction inside `f` is computed once per entry by the loop: bind it with `have` first. `@[jit_precompile Float32, Float64]` on the declaration compiles the kernel with the module, else the
  first launch compiles it. The caller must import `NumLean.Kernel.Map.Compile`, also as `public meta import` (or `NumLean`).
  `mapSum` and `mapMax` never build the mapped tensor.
- **`Tensor.ofFnK` for larger element-wise kernels.** `ofFnK f = ofFn f`, translated by `compile_ofFn`. Its code is
  made at the first launch, or with the module by `@[jit_precompile Float32, Float64]` on the declaration. A launch has a fixed cost (break-even around 10 to 15 elements), so small `ofFn`s should stay plain loops.
- **Small fixed shapes: `SmallTensor`** (`R^[[n₁, …]]`). It is optimised for small sizes and ranks: no launch, and
  entries are unrolled.
- **Update in place.** `map`, `zipWith` and the updates write into the storage of their first argument when it is
  not shared. Do not keep the old value alive (a second reference, a `let` used later) unless you need it. A tensor
  shared with another task is copied on its first update.
- **Do not call the interpreter.** A launch without compiled code for its numbers stops the program and names the
  reason (`docs/README.md`, "Fall-backs to the semantics"). Fix the cause: a C compiler or a registered
  kernel, integers below `2 ^ 63`. Do not paper over it with `NUMLEAN_ALLOW_SEMANTICS=1`.
- **Facts are proved, not checked.** Where fast code needs a range or an in-bounds load, the caller proves it and
  uses a launch with a proof (`KernelOps.launchPre`, `launchNewPre`, `floorIn`): `docs/design/kernels.md`, "Primitives with
  preconditions".
- **Hot Lean loops**: no boxing of floats, no closures (`app`/`pap`), no allocation and no `Nat` arithmetic per
  element. Kernels under test are `@[noinline]` with borrowed (`@&`) arguments. Check this with `assertHotPath`
  (below) instead of trusting the source.
- **Compiler flags.** Every package that compiles NumLean code (specialisations are compiled in the caller) sets
  `moreLeancArgs := #["-mfma", "-ffp-contract=off"]`. The reasons are in `docs/README.md`, "Using NumLean from
  another Lake project".

## Checking and measuring

- **That it compiles as intended**: `codegen-checks.md` in this folder. It covers the IR API
  (`NumLean.CodegenCheck`, `assertHotPath`), the C checker (`scripts/codegen_check.py`) and the C-baseline harness
  (`scripts/c_baseline.sh`).
- **Timings**: benchmarks live in `Benchmarks/` (the kernels of the host in `Benchmarks/Kernel/Host/`). Run them
  pinned (`taskset -c N`) on an idle machine, never during a build. Record measurements in `docs/performance/`, not
  in docstrings.
- **Tuning**: `taskset -c 3 lake exe numleanTune host`, then build with `NUMLEAN_TUNING_HOST=native`. Compare against
  a tuned build before concluding that the dispatch picks the wrong branch (`docs/README.md`, "Tuning").
- **Existing numbers** (crossovers, where the compiled kernel is slower than the loop, threads, OpenBLAS) are in
  `docs/performance/host.md` and `docs/performance/device.md`.
