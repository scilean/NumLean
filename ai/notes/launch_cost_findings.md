# The cost of a launch at small sizes: findings

Measured on 2026-11-22 on the i7-1280P (P-core 4, `taskset -c 4`, AVX2, one thread) at commit `bfd6bf11`
(`host-tuning-data`), with `hostLaunchBench` (`Benchmarks/Kernel/Host/LaunchBench.lean`) and `perf record -e
cpu_core/cycles/u --call-graph lbr`. Nothing was changed in the code. The question: why every basic kernel is slow
from `n = 4` to about `64`, and whether the tree representation of `HTuple`, `Shape` and `Layout` is the cause.

## The floors

`hostLaunchBench 4` at `Float64`, nanoseconds per call (runs vary by about 1.5 times; two runs shown where they
differ):

| path | `scal` | `axpy` | `dot` | `gemv` |
|---|---:|---:|---:|---:|
| `loops`: NumLean's generic loops | 6 | 5 | 5 | 33 |
| `direct`: the launch on the operands (`scalS.launchIn64`, ...) | 15-24 | 21-33 | 47-96 | none |
| `ops64`: `Host.tensorRingOps64` written at the call | 34-44 | 53-65 | 61-106 | 1183-1374 |
| `value`: the same structure received as a value | 315-320 | 78-91 | 240-288 | 1985-2012 |
| `ivalue`: the instance received as a value | 520-639 | 689-751 | | 2199-2678 |

OpenBLAS (one thread) does a whole `sscal` at `n = 64` in about 10 ns. Against that there are three floors:

1. **The matrix operations have no direct launch.** `gemv` (and `gemm`, `ger` through `scatterOpt`) go through
   the generic path `Host.Compiled`: lists of extents, nested tuples of parameters (`Env`), the test of
   `Host.Plan`, a zero-filled output. That is 0.65-1.4 us per launch, the fixed cost of the matrix kernels in the
   tuning data (`Benchmarks/Tuning/machines/12th_Gen_Intel_R__Core_TM__i7-1280P/findings.md`, item 1). The vector
   operations avoid it through `Host.Direct` (offsets and strides as plain arguments); `gerRows` has one too.
2. **The direct launch itself costs 15-55 ns.** This floor decides n = 4..64 (below).
3. **Code that is not specialised costs 5-20 times more.** A user's polymorphic function, or `TensorRingOps`
   received as a value (`value`, `ivalue`): closures (`lean_apply_*`), boxed scalars, layouts walked as trees.

## What the direct launch is made of

Self time of the samples under each benchmark (LBR call graphs; 117-372 samples per `direct` row, so the
percentages are rough).

**About two thirds: the test of the launch, on arbitrary-precision `Nat`/`Int`.** `launchIn64` is inlined into
the caller; 64% (`scal`) and 72% (`axpy`) of the samples are that inlined code, the rest is the kernel call. The
hot instructions are boxing and tag tests spread evenly over about 3.5 KB of code: `testb $1` (scalar or object),
`leaq 1(,x,2)` (box), `shrq` (unbox). It is the test of `Host.Plan` written out for the kernel (about 15
`lean_nat_add`, `lean_nat_shiftr`, `lean_nat_dec_eq`, `lean_int_dec_le`: do the integers fit, are the loads in
bounds, the sign of the stride), each on the general fast path with its tag and overflow tests and a `lean_dec`,
in one dependent chain.

**About one third: the call chain and its conversions.** `launchIn64` → `callVIn64` (a switch on the verdict) →
`c64i64w`, converting every argument (`lean_usize_of_nat`, `lean_int64_of_int`), `lean_sarray_ensure_exclusive`
on the output, and a size check of the result after the call. The loop of the kernel is negligible at `n = 4`.

**The loop is never vectorised.** The generated C (`.lake/build/ir/NumLean/Kernel/Host/Lib/Update.c`,
`scalS_c64i64w`) indexes `w0[q1 + gid * q2]` with the stride `q2` known only at run time, and there is no version
for stride 1, so clang cannot vectorise the contiguous case. This is what limits `n = 16..64`.

**`dot` copies its output on every call.** The one-element output `(Tensor.replicate 0 : R^[1])` is a closed term:
the compiler hoists it to a shared constant, so `lean_sarray_ensure_exclusive` copies it on every launch
(`lean_copy_sarray`, `mi_malloc`, `mi_free`: about 15% of `dot`). The library does the same: `Host.Ops.scalRP`
passes `(Tensor.replicate 0 : R^[1])` as an unused buffer, `sumCP` and `dotCP` pass `zero1`. The 4-lane chunk
kernel (`dotChunkN4.m1`, 27%) is also heavy for 4 entries.

## Where the tree representation does cost

Above the direct launch (`ops64` against `direct`), the layouts and the parameter lists:

* `axpyOps`: 54% in `Host.Ops.axpyRP` taking the offset and stride out of the layout (`Layout.offZ`,
  `leafStride`), plus `lean_free_object`/`mi_free`;
* `dotOps`: `Env.ints` (building the parameters), `lean_apply_1` (closures), allocation and freeing: about 40%;
* `gemvOps`: `lean_alloc_small_object_core` alone 25%, plus `HTuple.toList`, `Layout.matAC`, `Reduce.paramsS`,
  `Env.append`: the conversion tree → list → tuple dominates the 1.2 us.

`Layout shape h(m)` is a `FinHTupleMap`: `offset : HTuple Nat q` (a `leaf` node) and `stride : HTuple (HTuple Nat
q) p` (per axis `leaf (leaf s)`: two objects, plus the `prod` nodes). A layout of rank 2 is about 8 heap objects,
rank 3 about 11; `Layout.rowMajor shape`, `numel` and `toList` walk and rebuild the shape tree on every call that
the compiler does not fold to a constant, and every launch flattens it again (`Layout.strsZ`, `Axes.normOf`).

## Proposed fixes, in order

1. **The test of a launch on machine integers.** Pass `USize`/`Int64` into `launchIn64` instead of `Nat`/`Int` and
   write the test of `Host.Plan` (`Host/TestText.lean`) on `UInt64`, under the hypothesis that sizes are below
   `USize.size / 2` (already trusted for `fitsWord`). Fifteen boxed operations become fifteen instructions.
2. **A fresh output, or no dummy buffer.** Stop passing hoisted constants (`Tensor.replicate 0 : R^[1]`, `zero1`)
   as outputs; drop the unused buffer of the kernels that do not read it.
3. **A stride-1 version of every vector loop** in the code generator (`if (q2 == 1)`), so that clang vectorises
   the contiguous case.
4. **Direct launches for `gemv`, `ger` and `gemm`** on rank-2 offsets and strides, like `Direct.scal1` and
   `gerRows`: `gemv` at `n = 4` from about 1.3 us to the direct floor.
5. **A flat `Layout` with a contiguous case**, for the cost above the direct launch and in code that is not
   specialised (`value`, `ivalue`):
   * `Layout shape m := { off : Nat, str : Vector Nat p.size, inBounds }` (one or two objects; a stride is `str[i]`,
     the integers of a launch are the array itself), with the tree as a view `Layout.toMap : FinHTupleMap shape
     h(m)` for the proofs (`@[simp]` lemmas `toMap_eval`, `toMap_rowMajor`); the general `FinHTupleMap` stays for
     the rare destinations other than `h(m)`;
   * a case `rowMajor0` whose fields are only proofs: no heap object at all, `Layout.rowMajor shape` free,
     `Layout.plain` a test of the constructor, and a launch that needs only `n`;
   * a flat `HTuple` (`{data : Array α, start : Nat}`, the tree as a view) only if shapes are still a bottleneck
     after that: `fst`/`snd` stop being free and every proof by induction on `HTuple` changes.

Expected: the direct floor at about 5 ns plus the loop after 1-3; the layer above it (12-40 ns on vectors, most of
the 1.2 us of `gemv`) after 4-5.

## Reproducing

```
lake build hostLaunchBench
sudo sysctl kernel.perf_event_paranoid=1
perf record -e cpu_core/cycles/u -F 9999 --call-graph lbr -o lbr.data -- taskset -c 4 .lake/build/bin/hostLaunchBench 4 8
perf script -i lbr.data -F ip,sym --no-demangle > lbr.script   # group the samples by the LaunchBench_* frame
perf annotate -i lbr.data --stdio -s lp_NumLean_NumLean_Benchmarks_Host_LaunchBench_scalDirect
```
`--call-graph dwarf` did not unwind the Lean frames here; LBR does (P-cores only, hence `cpu_core` and the pinning).
