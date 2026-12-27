# Code-generation checks for a downstream package

Three tools check that a numeric kernel compiles to what the proofs assume. All three work from
another Lake package that depends on NumLean; nothing here needs Mathlib.

| Tool | Checks | Where |
| --- | --- | --- |
| IR API | the Lean IR of a declaration (no boxing, closures, allocation) | `NumLean/Meta/CodegenCheck.lean` |
| C checker | the generated `.c` and its object (forbidden calls, `fma`, fused instructions) | `scripts/codegen_check.py` |
| C-baseline harness | the speed of the Lean executable against hand-written C | `scripts/c_baseline.sh` |

## Paths from a downstream package

The two scripts and `Benchmarks/CBaseline/c_baseline.h` ship inside the `require`d package, so a
downstream package finds them under `.lake/packages/NumLean/` (the directory is the name of the
`require`: `lakefile.lean` declares `package «NumLean»`). Run both from the **downstream package's
root**:

```
python3 -I .lake/packages/NumLean/scripts/codegen_check.py --spec my.spec.json
.lake/packages/NumLean/scripts/c_baseline.sh --bench my_kernel ...
```

The commands in sections 2 and 3 are written for this repository's root, where the scripts are under
`scripts/`; downstream, replace `scripts/` by `.lake/packages/NumLean/scripts/`. Every path you pass
(`--spec`, `--c`, `--object`, `--budget`, `--c-src`, `--out`, and the spec's `c`) is relative to the
working directory, that is, to the downstream package: the generated C is the package's own
`.lake/build/ir/<Module path>.c`, and the harness appends its record to the package's own
`.lake/benchmarks/`.

## 0. Required flags

Every package that compiles NumLean's generic code (specialisations are compiled in the calling
package) must set, in its `lakefile.lean`:

```lean
package «my_pkg» where
  moreLeancArgs := #["-mfma", "-ffp-contract=off"]
```

* `-mfma`: `fma`/`fmaf` becomes an inline `vfmadd`; without it, it is a call to libm (correct, slow).
  It needs an x86-64 CPU with FMA3.
* `-ffp-contract=off`: without it clang may fuse an `a * b + c` of Lean code into an FMA, and the
  rounding bounds no longer describe the code. It is mandatory together with `-mfma`.

The reasoning is in the section "Using NumLean from another Lake project" of
[`docs/README.md`](../../README.md#using-numlean-from-another-lake-project);
it is not repeated here. The C checker (check (c) below) and the harness (which compiles the C baseline
with the same flags) rely on both.

## 1. IR API: `NumLean.CodegenCheck`

```lean
module

public import NumLean
public import NumLean.Meta.CodegenCheck
public meta import NumLean
public meta import NumLean.Meta.CodegenCheck

open NumLean NumLean.Tensor NumLean.FinHTuple NumLean.SmallTensor NumLean.CodegenCheck

@[noinline] def dot3 (x y : @& SmallTensor Float h(3)) : Float := dot x y

run_meta do
  assertHotPath ``dot3
```

`Tests/IR/CodegenCheck.lean` is the compiled version of this snippet (both imports are needed: the
helpers run at elaboration time).

* `assertIRHas decl needles (family := false) (boxed := true)`: throws unless the IR text of `decl`
  contains every needle.
* `assertIRLacks decl needles (family := false) (boxed := true)`: throws if it contains one.
* `countIn decl needle (family := true) (boxed := false) : CoreM Nat`: the number of occurrences, to
  pin operation counts (`countIn ``det33 "Float.mul"`).
* `assertHotPath decl (allow := []) (family := true) (boxed := false)`: the standard preset. It walks
  the structured IR and forbids
  * constructor objects: `ctor_` with fields, `reuse`, `reset`;
  * allocation: a call to an extern whose C name starts with `lean_alloc` or `lean_mk_`;
  * `box` of a float and `unbox` to a float;
  * `app` and `pap` (closures);
  * `Nat` arithmetic (calls in the `Nat` namespace).

  `allow` lists cold calls: an instruction is exempt if its printed form contains one of the strings
  (`allow := ["ctor_"]` for a kernel that builds one result, `["Nat.add"]` for one index addition).
  The message of a failure is `<ir decl>: <reason>: <instruction>`. `hotPathViolations` returns the
  messages instead of throwing.

`family := true` also checks the `_spec`, `_redArg` and `_lam_` copies the compiler emits for `decl`
in the **current module**. So:

* The check must run in the module that defines the kernel (the copies of an imported function
  are not there). Put the `run_meta` after the definition.
* Wrap the code under test in a `@[noinline]` definition with borrowed (`@&`) arguments, so that the
  call is not inlined into the test and the argument is not consumed.
* The family excludes `_closed_` constants (they run once, at initialization) and `_boxed` wrappers
  (unless `boxed := true`); those are outside the preset. Allocations that are invisible in the IR
  (inside an extern such as `lean_array_push`) belong to the C checker.

`unspecializedInstances pkg` looks at imported modules instead: it returns the instances of the package `pkg` (a prefix of module names)
at concrete types whose methods call a `@[specialize]` function that was not specialized, or a function with instance arguments that
reaches such a loop, each with that function. `Tests/IR/InstanceMethods.lean` is the test of
NumLean; a package that declares instances with loops can copy it. The reason is in `docs/design/instance-methods.md`.

To look at a new fast path by hand, compile a scratch file with `lake env lean -c out.c File.lean` and read the C:
the element loop must have no `lean_nat_*`, boxing, `lean_apply_*` or allocation per element.

## 2. C checker: `scripts/codegen_check.py`

```
python3 -I scripts/codegen_check.py --spec Benchmarks/CBaseline/small_tensor_p2p.spec.json [--c FILE.c] [--object FILE.o]
```

Run from the package root after building the module (downstream, with the script path of the section
above, `.lake/packages/NumLean/scripts/codegen_check.py`; `--spec`, `--c`, `--object` and the spec's `c`
are relative to the working directory): the `.c` is `.lake/build/ir/<Module path>.c` of the package being
checked, the object is `<c>.o.export` (else `.o.noexport`). Standard library only, plus `objdump` for the machine
checks. It compiles and runs nothing. The spec is JSON (the complete field list is the docstring of the
script):

```json
{ "c": ".lake/build/ir/Benchmarks/SmallTensor/P2P.c",
  "groups": [
    { "name": "small tensor p2p v4 loops",
      "functions": ["^lp_NumLean_Benchmarks_SmallTensor_P2P_V4_near$"],
      "exclude": ["_boxed$"],
      "scope": "function",
      "forbidden": ["lean_apply*", "lean_alloc_closure", "lean_unbox_float*"],
      "allowed_cold": [{"call": "lean_alloc_ctor", "max": 1, "reason": "reuse-failure branch"}] } ] }
```

Top level: `c`, `object`, `mfma` (default true), `machine` (default true; false skips `objdump`).
Per group: `name`, `functions` (regexes on C function names), `exclude`, `scope` (`function` or
`loop-body`: the loop of a tail-recursive function), `forbidden` (a trailing `*` is a prefix),
`alloc_free` (default true), `allowed_cold` (`call`, `max`, `reason`: per function, the first `max`
occurrences are exempt).

Checks:

* forbidden calls per selected function; with `alloc_free`, `lean_alloc*`, `lean_mk_*` and
  `lean_box_float*` are forbidden on top (the allocation-free fast path);
* a group that selects no function fails (a stale regex cannot pass);
* (a) with `mfma`: no call or tail jump to `fma`/`fmaf` in the object (libm is called, so `-mfma` did
  not reach the compiler);
* (b) with `mfma`: a function whose C calls `fma(` contains a fused instruction;
* (c) a function whose C reaches no `fma` call contains no fused instruction (so `-ffp-contract=off`
  was applied).

Exit code: 0 all pass, 1 a check failed, 2 bad usage, invalid spec, missing file or `objdump`.
Each failure goes to stderr as `<file>:<line>: <function> [<group>]: <what>: <source line>`:

```
Tests/CodegenFixtures/loops.c:48: lp_Fixture_bad_loop [allocating loop]: forbidden call `lean_alloc_ctor`: x_8 = lean_alloc_ctor(0, 0, 8);
```

and stdout has one summary line per function (`... ok | C fma 0 | fused 0`; `(inlined)` for a
function without a symbol). Worked examples: `Benchmarks/CBaseline/{fma,double_double,small_tensor_fem,small_tensor_p2p}.spec.json`;
the fixtures that must fail are in `Tests/CodegenFixtures/` (`bash Tests/CodegenFixtures/run.sh`).

## 3. C-baseline harness: `scripts/c_baseline.sh`

```
scripts/c_baseline.sh --bench small_tensor_p2p \
  --lean '.lake/build/bin/smallTensorP2PBenchmark --lines' \
  --c-src Benchmarks/CBaseline/small_tensor_p2p.c \
  --budget Benchmarks/CBaseline/small_tensor_p2p.budget [--rounds 8] [--cpu 11] [--out .lake/benchmarks/small_tensor_p2p.jsonl]
```

From a downstream package's root the same run is (the C source, the budget and the record are the
package's own files):

```
.lake/packages/NumLean/scripts/c_baseline.sh --bench my_kernel \
  --lean '.lake/build/bin/myBenchmark --lines' \
  --c-src c/my_kernel.c --budget my_kernel.budget
```

* The Lean executables link no shared library of NumLean (NumLean has no hand-written C since the C of the
  real action on `Complex64` was replaced by compiled kernels), so they run without `LD_LIBRARY_PATH`.
* `--lean 'CMD'` and `--c 'CMD'` (an executable already built) or `--c-src FILE.c` (compiled with
  `leanc -O3 -DNDEBUG -mfma -ffp-contract=off ... -lm` in a temporary directory). `leanc` has no libc
  headers, so the C source includes `c_baseline.h` (prototypes, `now_ns`, `print_line`; Linux only). `--c-src`
  finds it from the script's own location (`$here/../Benchmarks/CBaseline`), so a downstream C file only
  needs `#include "c_baseline.h"`, with no path to NumLean.
* **Line format.** Each side prints on stdout only lines `kernel n ns_per_op`; everything else goes to
  stderr (the benchmarks print a `guard <kernel> <bits>` checksum there, equal on both sides).
* **Budget file.** Lines `kernel max_ratio reason...` (the reason is required; `#` comments allowed).
  The ratio is the median over the rounds of lean/c, compared with `max_ratio`.
* **Rounds.** `--rounds` is even and at least 2 (default 8); the sides alternate which runs first;
  both are pinned with `taskset -c CPU`. Before each round a gate waits for an idle machine:
  `GATE_BUSY` (default 3, percent busy of both threads of the core), `GATE_LOAD` (default 6),
  `GATE_TRIES` (default 40, 10 s apart); `GATE_TRIES=0` skips the gate.
* **Record.** One JSON line is appended to `--out` (default `.lake/benchmarks/NAME.jsonl`): `time, bench,
  commit, dirty, gated, rounds, rounds_gated, cpu, load_max, c_flags, lean_cmd, c_cmd, ok,
  kernels: [{kernel, n, lean_ns, c_ns, ratio, max_ratio, ok}]`. `dirty` is true when the working tree
  differs from HEAD outside `.lake/` (the records appended by earlier runs do not count).
* **Exit code.** 0 within budget; 1 a budget failed (the line is still appended with `ok: false`);
  2 bad usage or bad output (nothing appended).

**Never run it from workflow checks, `lake build` or tests**: parallel builds skew the timings. Run it
on an idle machine. `gated` is true only if every round passed the gate. A line with `gated: false` is
an ungated measurement: it must be flagged as ungated wherever it is quoted (the plan note), and the
owner re-runs it on an idle machine when the numbers must be relied on (the budgets in
`Benchmarks/CBaseline/*.budget` are calibrations from ungated runs and should then be tightened).
