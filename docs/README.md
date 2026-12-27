# NumLean: building and running

NumLean is a Lean 4 library of typed numerical arrays (`Tensor`, written `R^[n]`, `R^[m, n]`) over packed
storage, with linear algebra written once for every scalar: `Float64`, `Float32`, `Complex64`, `ℝ`, `ℂ`, and others.
At `ℝ` and `ℂ` every operation has an exact specification; at the float types it has an a-priori rounding bound.

The short introduction is the root `README.md`; this file has the details of building and running NumLean, and a list of the other documents.

## Example

```lean
import NumLean

open NumLean

/-- The squared 2-norm, written once for every scalar `R`. -/
def sumSq {R Rs : Type} [RealModelOps R Rs] {n : Nat} (x : R^[n]) : R :=
  x.mapSum fun v => v * v

-- Run at `Float64`: `#guard` prints nothing when it holds.
#guard sumSq (Tensor.ofFn fun i : Fin 3 => (i.val.toFloat + 1 : Float64)) == 14.0

-- At `ℝ` the same function is the usual sum of squares.
example {n : Nat} (x : ℝ^[n]) : sumSq x = ∑ i : Fin n, x[i] ^ 2 := by
  simp [sumSq, Tensor.Lemmas.mapSum_eq_foldl_fin, Fin.foldl_add_eq_sum, pow_two]
```

The example is `Tests/ReadmeExample.lean` (its header also has the `meta` imports that `#guard` needs);
`scripts/lint-layout.sh` reports when the two differ.

## Build

`lake build` builds the default target `NumLeanAll`; `lake build Tests` builds the tests.

## Using NumLean from another Lake project

Specialised code is compiled in the calling package, so add the flags to your package:

```lean
-- lakefile.lean
package «my_pkg» where
  moreLeancArgs := #["-mfma", "-ffp-contract=off"]
```

```toml
# lakefile.toml
moreLeancArgs = ["-mfma", "-ffp-contract=off"]
```

Without `-mfma`, `fma` calls libm; with it clang emits an inline `vfmadd`. `-ffp-contract=off` is mandatory with
`-mfma`: otherwise clang may fuse an `a * b + c` into an FMA and the rounding bounds no longer describe the code.
The C of a kernel checks it: compiled with `-ffast-math` or `-ffinite-math-only` it does not
compile, and compiled with `-ffp-contract=fast` (GCC's default), `-funsafe-math-optimizations`, `-fno-signed-zeros`, or linked into a
program with `-ffast-math` (subnormals flushed), the program stops at the first call of the kernel with a message
(`Dialect.hostGuards`, `NumLean/Kernel/Codegen/Dialect.lean`). A vector library (`-fveclib=…`) changes nothing: the elementary
functions of a kernel and of Lean code compiled with NumLean imported are calls of the C library, one by one.
Binaries need an x86-64 CPU with FMA3 (Haswell or newer); other architectures are out of scope. The flags can also
go on individual `lean_lib` and `lean_exe` targets.

NumLean has two C files of its own, the pool of threads of the compiled kernels (`c/numlean_par.c`, Linux) and the
JIT of the host (`c/numlean_jit.c`: the table of compiled kernels, `dlopen`, the locks of the cache on disk): Lake
compiles them with the system C compiler (`cc`, with the headers of the C library) and links them into the shared
library of NumLean and into every program that imports NumLean, also in a package that requires NumLean; nothing is
needed in that package's lakefile.

Code that launches kernels (`Tensor.ofFnK`, `ElemKernel.run`; in code generic in the scalar, `{R Rs : Type} [RealModelOps R Rs]`,
also `Tensor.map` above the floor of the tuning) runs, at `Float32` and `Float64`, kernels compiled at
run time: at the first launch with a C compiler (`NUMLEAN_CC`, else the `clang` of the Lean toolchain, else `cc`),
kept in `$XDG_CACHE_HOME/numlean/jit` (else `~/.cache/numlean/jit`). `@[jit_precompile Float32, Float64]` on such a
declaration compiles the kernels that it launches with the module instead (`(d := 2, 3)` lists values of a parameter on which they
depend). It builds each kernel for AVX2 and for the default target of the package; on a CPU with AVX-512 the JIT alone would make a
wider build, which a kernel compiled with the module does not get unless `(target "avx512f", "avx2,fma", "default")` asks for it.
`NUMLEAN_JIT=off` compiles nothing at run time: a launch without code that was compiled with a module
runs the reference semantics, and stops above 65536 work items; a generic map runs its loop. `NUMLEAN_JIT=warn` says so at every compilation. See `docs/design/host-jit.md`.

The library `NumLean` is built with `precompileLibrary := true`: Lake compiles it into a shared library and loads
it for every module that imports NumLean, so that `#eval` runs the same compiled kernels as a program. The first
build therefore also compiles the shared libraries of the dependencies (Mathlib, Batteries, Aesop, …) from their C
(for Mathlib about 40 minutes of CPU time and 0.5 GB), and the elaboration of an importing file starts about 2.5 s
later (the shared libraries are loaded and initialised).

## Tasks and threads

Compiled kernels may be called from many tasks at once: they keep no state of their own but a flag of their first
call (read and written atomically), and a tensor shared with another task is never written in place (Lean marks it
multi-threaded, so its first update copies it). The kernels assume that every thread that calls them has the FPU in
its IEEE default state (round to nearest, subnormals kept). The check at the first call of a kernel runs once per
process: it catches a program linked with `-ffast-math` (which flushes subnormals from startup), not a thread whose
rounding mode or flush-to-zero bits native code of the program changes afterwards (an `@[extern]` or FFI call of its
own); results computed on such a thread are that code's responsibility, not NumLean's. `Tests/Kernel/Host/Concurrent.lean`
runs kernels from eight tasks against a sequential run, bit for bit.

**Parallel kernels.** A large matrix product at `Float32` or `Float64` runs its tiles on several threads, a pool of
NumLean's own (`c/numlean_par.c`; `NumLean/Kernel/Host/Par.lean`). **The result is the same bits for every number
of threads**: every entry of the product is computed by the same code in the same order on whichever thread runs it;
the threads decide only who computes which tiles. Whether a call uses threads, and how many at most, is decided by
its size and the tuning table, relative to the machine (all performance cores, one L3 domain, …), and capped when
the program runs. The helper threads always run in the IEEE default state, whatever the calling thread does.

* `NUMLEAN_THREADS`: the most threads that work on one call. Unset: the performance cores this process may use (its
  affinity, `taskset`, and the CPU quota of its cgroup count; hyper-threads do not); `1`: no thread is ever
  created, every call runs on the calling thread; `N` (1 to 4096): at most `N`, and never more than the allowed CPUs;
  anything else stops the program with a message. **It changes the speed only, never a result.** Read once per
  process.
* Calls from many tasks share the threads (a call takes only the threads that are free and runs on its own thread
  otherwise), and a call made from inside a parallel call runs on its own thread: no oversubscription, no deadlock.

## Tuning

At `Float32` and `Float64` the tensor algebra chooses per call between NumLean's loops and compiled kernels, by
size, with a tuning table. **The table is fixed when NumLean is built**: it is a literal constant of the library
(`NumLean/Kernel/Host/Tuning/Built.lean`), the same for every module and every run, and changing it means
rebuilding. The default tables are the ones measured on the development machine; `lake exe numleanTune` (in this
repository) measures the tables of the CPU it runs on and writes them to the cache of the user, and a build with
the setting `native` bakes them in:

```sh
taskset -c 3 lake exe numleanTune host         # writes ~/.cache/numlean/host/<cpu>/tuning-v2.txt
NUMLEAN_TUNING_HOST=native lake build          # or NUMLEAN_TUNING_HOST=/path/to/tuning-v2.txt
```

A table also holds the schedules of the parallel kernels (from which size a call uses threads, and at most how many,
relative to the machine: `cores`, `l3`, …); they never change a bit. The file records the machine it was tuned on
(the line `machine …`: CPU, vector features, cores, SMT, L3 domains, caches; `lake exe numleanTune --describe` prints
that of this machine). A table of another machine is accepted (it is a constant of the build like any other);
`numleanTune` says when the table of the build was tuned elsewhere, and its thresholds and schedules are then only
as good for this machine as the two machines are alike. Files of the older format (`tuning-v1.txt`) are still read.

Lake reads the setting (`NUMLEAN_TUNING_HOST`, else `NUMLEAN_TUNING`; unset or `default`: the default tables) in
every `lake build`, also when NumLean is built as a dependency, and rebuilds the module of the table and everything
that imports it when the setting or the selected file changes; a build without the variable goes back to the
default tables. Nothing is read when a program runs. A table changes speed and, at the real floats, the last bits of
a result within its rounding bound; never more (`docs/design/overview.md`, "Kernels and backends").

## Fall-backs to the semantics

A kernel launch that has no compiled code for its numbers (integers wider than 64 bits, a grid with more axes than
the code serves, a family member that is not compiled, …) **stops the program** with a message that names the
launch and the reason, instead of silently running the reference interpreter, which computes the same value many
times slower. `NUMLEAN_ALLOW_SEMANTICS=1` (at run time; also for `lake build` when a `#eval` or `#guard` needs it)
runs the interpreter instead: sound and slow (`docs/design/overview.md`, "Fall-backs to the semantics").

## Documentation

- [`AGENTS.md`](../AGENTS.md): a brief description, the conventions, and where to read.
- [`docs/STRUCTURE.md`](STRUCTURE.md): the file map of `NumLean/`.
- [`docs/design/overview.md`](design/overview.md): the naming convention, the layout, how the class families fit
  together, kernels and backends.
- [`docs/design/kernels.md`](design/kernels.md): the kernel language (`NumLean/Kernel/`): its decisions and what is
  open.
- [`docs/design/host-jit.md`](design/host-jit.md): the JIT of the host (generic code at `Float32`/`Float64` reaching
  compiled kernels), and [`docs/design/platform.md`](design/platform.md): the platform of a scalar.
- [`docs/design/instance-methods.md`](design/instance-methods.md): why a method of an instance is a constant and never a body
  with a loop, and how the loops of the float scalars are made.
- [`docs/design/kernel-launch.md`](design/kernel-launch.md): the design of the one kernel launch and of kernels
  precompiled with a module: what is built, and the measurements of it and of its prototype.
- [`docs/design/finite-precision.md`](design/finite-precision.md): the finite-precision chapter of the manual.
- [`docs/design/algebra.md`](design/algebra.md): the algebra classes and the Mathlib bridges.
- [`docs/TRUSTED.md`](TRUSTED.md): the trusted run-time code.
