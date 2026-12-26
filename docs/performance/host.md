# Performance of the host tensor algebra: generic loops, compiled kernels, the dispatch, OpenBLAS

The time of one call of every method of `TensorRingOps` (`NumLean/Interface/TensorAlgebra.lean`) for `Float32` on
`Buffer Float32` and `Float64` on `Buffer Float64`, on one thread, by

* **generic**: `instTensorRingOpsOfArrayType`, named (NumLean's Lean loops; until the dispatch became the instance
  of the float scalars this was what instance resolution found);
* **compiled**: `Host.tensorRingOps32`, `Host.tensorRingOps64` (`NumLean/Kernel/Host/Ring.lean`): every call
  launches a compiled C kernel;
* **auto**: **the instance that instance resolution finds** at `Float32` and `Float64`, which is
  `Host.tensorRingOpsAuto32`, `Host.tensorRingOpsAuto64` (`NumLean/Kernel/Host/Auto.lean`): a dispatch
  on the size and the layout of the call between the generic loop and the compiled kernel (`Host.choice32`,
  `Host.choice64`). This is what user code runs;
* **OpenBLAS**: the routine of the same operation, where BLAS has one.

The tables below are generated. They are the state **after** the work on the per-call cost of the compiled
kernels (the launches on the operands, the kernels of `axpySelf`, `ger` and `gemv`, the dispatch by layout); the first
run is in commit `cc62ebbc`. The thresholds measured here are the default tuning tables of the host
(`NumLean/Kernel/Host/Tuning.lean`); `lake exe numleanTune host` measures the tables of another machine.

## How to re-run

```
Benchmarks/Kernel/Host/table.sh --fresh          # everything, about 7 minutes; rewrites the generated section below
Benchmarks/Kernel/Host/table.sh op=axpy,dot      # a part: its lines replace the earlier ones, the tables are rewritten
Benchmarks/Kernel/Host/table.sh --no-run         # only the tables again, from the lines of the earlier runs
```

The filters are `op=`, `prec=` (`f32`, `f64`), `layout=` (`contig`, `strided`, `colmajor`), `impl=` (`generic`,
`compiled`, `auto`, `openblas`), `maxn=`, `minn=`; a number is `REPS`. `CORE=k` chooses the core. The files:

| file | what |
|---|---|
| `Benchmarks/Kernel/Host/TableBench.lean` | the Lean program: one line `op layout prec n impl ns` per measurement on stdout |
| `Benchmarks/Kernel/Host/TableLayouts.lean` | the strided and column-major layouts with their proofs |
| `Benchmarks/Kernel/Host/TableOpenBLAS.c` | the same sizes and layouts with OpenBLAS, the same lines with `impl = openblas` |
| `Benchmarks/Kernel/Host/table.py` | the lines to markdown: the summary tables and one table per layout, operation, precision |
| `Benchmarks/Kernel/Host/table.sh` | builds both programs, runs them pinned to one core, rewrites the generated section |

The lines of the runs are kept in `.lake/build/host-tests/table-raw.txt` (not committed).

## What is measured

**Sizes.** Vectors (`sum`, `dot`, `axpy`, `axpySelf`, `scal`, `mul`): `n` = 1, 4, 16, 64, 256, 1000, 10^4, 10^5,
10^6, 10^7 entries. Matrices `n x n` (`gemv`, `gemvNew`, `ger`, `gemm`, `gemmNew`): `n` = 4, 16, 64, 288, 1000,
2000, without a batch; a batch of 8 matrices `n x n` (`gemm`, `gemmNew`; layouts `batch`, `batchcol`): `n` = 4, 16,
32, 64, 128, 256, 512; a batch of 8 products narrower than a tile (`batchj1`, `batchj4`: `(n x n) (n x J)`;
`batchi4`: `(4 x n) (n x n)`): `n` = 16, 32, 64, 128, 256, 512. A generic `gemm` whose predicted time is above 20 s per call is skipped
(`-`); in the run below none was.

**Layouts.** Three per operation, and the batch layouts of the matrix products; every operand of a call has the
layout of the row (the exceptions are stated).

| layout | vectors | matrices | OpenBLAS |
|---|---|---|---|
| `contig` | `Layout.rowMajor h(n)`: the `n` entries of a tensor of `n` | `Layout.rowMajor h(n, n)`; the vectors contiguous | `inc = 1`, `lda = n`, `CblasRowMajor` |
| `strided` | every second entry of a tensor of `2n` (`i ↦ 2i`) | the first `n` columns of an `n x 2n` row-major matrix (`(i, j) ↦ 2n i + j`: the row stride is twice the width); the vectors every second entry | `inc = 2`, `lda = 2n`, `CblasRowMajor` |
| `colmajor` | the 2-axis shape `(n/4, 4)` (`(n, 1)` for `n < 4`) read column-major (`(i, j) ↦ i + (n/4) j`): `n` entries, a layout that does not normalise to one axis | `Layout.colMajor h(n, n)` (`(i, j) ↦ i + n j`: the storage of the transpose) for every matrix operand; the vectors contiguous | matrices: `CblasColMajor`, `lda = n`; vector operations: the contiguous call (to BLAS the `n` entries are a contiguous vector) |
| `batch` | | `8` row-major matrices `n x n` one after the other, for every operand of `gemm`, `gemmNew`; a row is one call for the whole batch | none |
| `batchcol` | | `8` matrices `n x n`, each stored column-major (a batch of transposes) | none |
| `batchj1`, `batchj4`, `batchi4` | | `8` row-major products `(n x n) (n x J)`, `J = 1, 4`, and `(4 x n) (n x n)`: matrices narrower than a tile | none |

* `axpySelf` adds a slice of a tensor to a disjoint slice of the same tensor: the first half to the second half of
  a tensor of `2n` (`contig`); every second entry of the first half to every second entry of the second half of a
  tensor of `4n` (`strided`); the column-major layout in the first half to the same in the second half of a tensor
  of `2n` (`colmajor`). OpenBLAS: `axpy(n, a, d, inc, d + half, inc)`.
* `gemvNew` and `gemmNew` return a fresh row-major tensor (the Lean side allocates it in the call); OpenBLAS
  writes a contiguous output that exists, with `beta = 0`. For `gemmNew` in `colmajor`, `A` and `B` are read
  column-major and the output is row-major: OpenBLAS is called `CblasRowMajor` with `Trans` for both operands.
* `gemv` and `gemm` have `beta = 0.5` (`some`), every operation `alpha = 0.001`.
* OpenBLAS has no routine for `sum` (`asum` adds absolute values) and none for `mul` (the entry-wise product):
  `-`. `scal` is called with the factors 2 and 0.5 in turn (OpenBLAS returns at once for the factor 1).

**Method.** A measurement is the time of a loop of calls divided by their number; the number is found by doubling
until a loop takes 2 ms, and then set so that a loop takes about 25 ms (one call when a call is longer). A row is
the best of `REPS` measurements (5). A call of more than 1 s is measured twice, of more than 5 s once. The updates
run in place on a tensor that only the loop holds, the state goes from one measurement to the next (there is no
copy inside a measurement), and the sizes are hidden from the compiler (`IO.rand 0 0` is added). The three Lean
implementations run the same code, specialised to a different instance of `TensorRingOps`; for one size they are
measured one after the other. The program is the executable `hostTableBench` (`lake exe hostTableBench`), which `table.sh`
builds.

**Caveats.**

* Other agents may have been building on the machine while the run below was made (see the load average in the
  generated section). The programs are pinned to one core, and the best of 5 is kept, which removes most of the
  noise of short measurements; the rows at `n = 10^6`, `10^7` and the large matrices depend on the memory
  bandwidth and the shared cache, and those can be off by tens of percent. Read ratios near 1 as "equal".
* The results of the implementations differ in bits (the kernels fuse and reorder), so nothing is compared; the
  checksums are on stderr (`.lake/build/host-tests/table-log.txt`).
* A time of 2 to 3 ns per call is the cost of the call itself; at such sizes the loop of the measurement is a
  visible part of it.

## The tables

<!-- BEGIN GENERATED TABLES (Benchmarks/Kernel/Host/table.sh) -->

Two runs. **2026-12-08, commit `0c393a97` with the changes of the fix round of host-fast-paths** (`hostTableBench` run as `table.sh` runs it): `op=gemm,gemmNew,ger layout=strided,colmajor` (load average 1, 5, 15 min at the start 7.21 11.45 15.15, at the end 5.50 7.87 12.81) and `op=gemm,gemmNew layout=batch,batchcol,batchj1,batchj4,batchi4` (start 4.95 7.68 12.69, end 2.56 6.06 11.55): the rows `gemm`, `gemmNew`, `ger` of the layouts `strided` and `colmajor` (except OpenBLAS) and every row of the batch layouts. **Every other row** is the run `table.sh --fresh` of 2026-11-21 22:57 UTC, commit `e0322929` (load 2.79 2.90 3.97 → 2.16 2.18 3.24), read back from its tables (three digits). A load well above 1 means that other work ran at the same time: compare within one run.

* CPU: 12th Gen Intel(R) Core(TM) i7-1280P, pinned to the core 3 (`taskset -c 3`), one thread; Linux 7.0.0-44-generic.
* Best of 5 measurements per row.
* Lean: Lean 4.36.0; the C that Lean generates is compiled by `leanc` with Lake's release flags (`-O3 -DNDEBUG`) and the `moreLeancArgs` of the lakefile: `"-mfma", "-ffp-contract=off"`. No `-march=native`, no `-ffast-math`.
* OpenBLAS: OpenBLAS 0.3.26 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY Cooperlake MAX_THREADS=64, 1 thread(s) (the run of 2026-11-21; it has no batch rows).
* The machine has 20 hardware threads.

### Crossover: from which size the compiled kernel is faster than the generic loop

Per operation and precision: the smallest measured `n` from which `compiled` is faster than `generic` at every measured size, for each layout (`never`: slower at the largest size). For the contiguous layout: the work at which the two are equal, interpolated (linearly in the logarithms) between the last size where `compiled` is slower and the first where it is faster, and **the recommended threshold: twice that work**, to two digits. The unit of work is that of `Host.Thresholds`: entries for the operations on vectors, `n^2` for `gemv`, `gemvNew`, `ger`, `n^3` for `gemm`, `gemmNew`.

| operation | precision | crossover `n`, contig | strided | colmajor | break-even work, contig | recommended threshold |
|---|---|---:|---:|---:|---:|---:|
| `sum` | f32 | 256 | 1 000 | never | 130 | 270 |
| `sum` | f64 | 256 | never | never | 140 | 280 |
| `dot` | f32 | 256 | never | never | 160 | 320 |
| `dot` | f64 | 256 | never | never | 170 | 340 |
| `axpy` | f32 | 64 | 256 | 10 000 | 61 | 120 |
| `axpy` | f64 | 64 | 256 | 10 000 | 62 | 120 |
| `axpySelf` | f32 | 64 | 256 | 10 000 | 57 | 110 |
| `axpySelf` | f64 | 64 | 256 | 10 000 | 58 | 120 |
| `scal` | f32 | 64 | 256 | 10 000 | 64 | 130 |
| `scal` | f64 | 256 | 256 | 10 000 | 66 | 130 |
| `mul` | f32 | 256 | 256 | 10 000 000 | 83 | 170 |
| `mul` | f64 | 256 | 1 000 | 1 000 000 | 100 | 200 |
| `gemv` | f32 | 288 | 288 | 288 | 4 100 | 8 200 |
| `gemv` | f64 | 288 | 288 | 1 000 | 4 800 | 9 600 |
| `gemvNew` | f32 | 64 | 288 | 288 | 1 800 | 3 600 |
| `gemvNew` | f64 | 64 | 288 | 2 000 | 2 400 | 4 800 |
| `ger` | f32 | 16 | 16 | 16 | 83 | 170 |
| `ger` | f64 | 16 | 16 | 16 | 93 | 190 |
| `gemm` | f32 | 16 | 64 | 64 | 2 600 | 5 200 |
| `gemm` | f64 | 16 | 64 | 64 | 2 700 | 5 400 |
| `gemmNew` | f32 | 16 | 16 | 16 | 270 | 540 |
| `gemmNew` | f64 | 16 | 16 | 16 | 260 | 530 |

### Where the compiled kernel is slower than the generic loop

Every measured `n` with `compiled` slower than `generic`, with the ratio `compiled / generic` in parentheses. A row is absent when `compiled` is faster at every size.

| operation | precision | layout | `n` (compiled / generic) |
|---|---|---|---|
| `sum` | f32 | contig | 1 (97.7), 4 (12.5), 16 (9.51), 64 (2.73) |
| `sum` | f32 | strided | 1 (93.9), 4 (12.4), 16 (10.6), 64 (4.14), 256 (1.26) |
| `sum` | f32 | colmajor | 1 (84.9), 4 (119), 16 (79.8), 64 (20.3), 256 (6.02), 1 000 (3.46), 10 000 (2.74), 100 000 (2.67), 1 000 000 (2.66), 10 000 000 (2.66) |
| `sum` | f64 | contig | 1 (95.9), 4 (12.5), 16 (9.75), 64 (2.94) |
| `sum` | f64 | strided | 1 (95.9), 4 (12.4), 16 (10.5), 64 (4.53), 256 (1.31), 10 000 000 (1.69) |
| `sum` | f64 | colmajor | 1 (88.5), 4 (116), 16 (77.7), 64 (20.5), 256 (5.87), 1 000 (3.46), 10 000 (2.73), 100 000 (2.68), 1 000 000 (2.67), 10 000 000 (2.66) |
| `dot` | f32 | contig | 1 (137), 4 (17.0), 16 (8.46), 64 (2.68) |
| `dot` | f32 | strided | 1 (129), 4 (17.1), 16 (9.95), 64 (4.68), 256 (2.19), 1 000 (1.48), 10 000 (1.29), 100 000 (1.27), 1 000 000 (1.26), 10 000 000 (1.48) |
| `dot` | f32 | colmajor | 1 (84.5), 4 (120), 16 (92.6), 64 (26.9), 256 (7.29), 1 000 (3.85), 10 000 (2.83), 100 000 (2.73), 1 000 000 (2.70), 10 000 000 (2.74) |
| `dot` | f64 | contig | 1 (143), 4 (17.2), 16 (8.63), 64 (2.71) |
| `dot` | f64 | strided | 1 (139), 4 (17.4), 16 (10.0), 64 (4.64), 256 (2.20), 1 000 (1.48), 10 000 (1.37), 100 000 (1.36), 1 000 000 (1.42), 10 000 000 (2.19) |
| `dot` | f64 | colmajor | 1 (89.2), 4 (121), 16 (92.2), 64 (26.6), 256 (7.27), 1 000 (3.88), 10 000 (2.84), 100 000 (2.73), 1 000 000 (2.71), 10 000 000 (2.78) |
| `axpy` | f32 | contig | 1 (130), 4 (8.60), 16 (3.60) |
| `axpy` | f32 | strided | 1 (125), 4 (8.74), 16 (3.62), 64 (1.47) |
| `axpy` | f32 | colmajor | 1 (91.1), 4 (85.6), 16 (47.7), 64 (13.2), 256 (4.36), 1 000 (1.83) |
| `axpy` | f64 | contig | 1 (127), 4 (8.07), 16 (2.92) |
| `axpy` | f64 | strided | 1 (125), 4 (8.78), 16 (3.51), 64 (1.45) |
| `axpy` | f64 | colmajor | 1 (94.1), 4 (91.2), 16 (49.1), 64 (13.2), 256 (4.47), 1 000 (1.83) |
| `axpySelf` | f32 | contig | 1 (114), 4 (7.45), 16 (3.27) |
| `axpySelf` | f32 | strided | 1 (115), 4 (7.22), 16 (3.25), 64 (1.33) |
| `axpySelf` | f32 | colmajor | 1 (67.7), 4 (74.4), 16 (40.2), 64 (11.1), 256 (3.73), 1 000 (1.57) |
| `axpySelf` | f64 | contig | 1 (117), 4 (7.30), 16 (2.80) |
| `axpySelf` | f64 | strided | 1 (115), 4 (7.24), 16 (3.21), 64 (1.34) |
| `axpySelf` | f64 | colmajor | 1 (66.8), 4 (70.5), 16 (42.4), 64 (11.5), 256 (3.82), 1 000 (1.60) |
| `scal` | f32 | contig | 1 (98.2), 4 (6.86), 16 (2.92) |
| `scal` | f32 | strided | 1 (94.0), 4 (7.07), 16 (3.06), 64 (1.40) |
| `scal` | f32 | colmajor | 1 (71.6), 4 (77.9), 16 (45.6), 64 (13.4), 256 (4.63), 1 000 (1.90) |
| `scal` | f64 | contig | 1 (97.7), 4 (6.85), 16 (2.77), 64 (1.02) |
| `scal` | f64 | strided | 1 (97.2), 4 (7.03), 16 (3.29), 64 (1.33) |
| `scal` | f64 | colmajor | 1 (73.1), 4 (73.8), 16 (43.6), 64 (16.1), 256 (4.82), 1 000 (1.96) |
| `mul` | f32 | contig | 1 (126), 4 (8.77), 16 (3.36), 64 (1.23) |
| `mul` | f32 | strided | 1 (126), 4 (9.74), 16 (4.02), 64 (1.84) |
| `mul` | f32 | colmajor | 1 (97.0), 4 (101), 16 (52.7), 64 (16.0), 256 (4.88), 1 000 (2.07), 10 000 (1.12), 1 000 000 (1.05) |
| `mul` | f64 | contig | 1 (127), 4 (9.57), 16 (3.85), 64 (1.37) |
| `mul` | f64 | strided | 1 (125), 4 (9.82), 16 (4.02), 64 (1.86), 256 (1.01) |
| `mul` | f64 | colmajor | 1 (99.6), 4 (100), 16 (60.6), 64 (15.2), 256 (5.35), 1 000 (2.16), 10 000 (1.06), 100 000 (1.02) |
| `gemv` | f32 | contig | 4 (60.1), 16 (9.01), 64 (1.00) |
| `gemv` | f32 | strided | 4 (49.2), 16 (9.15), 64 (1.82) |
| `gemv` | f32 | colmajor | 4 (57.8), 16 (9.62), 64 (1.80) |
| `gemv` | f64 | contig | 4 (58.1), 16 (9.05), 64 (1.08) |
| `gemv` | f64 | strided | 4 (48.8), 16 (9.50), 64 (1.92) |
| `gemv` | f64 | colmajor | 4 (58.6), 16 (9.84), 64 (1.96), 288 (1.03) |
| `gemvNew` | f32 | contig | 4 (12.1), 16 (3.48) |
| `gemvNew` | f32 | strided | 4 (11.3), 16 (4.21), 64 (1.39) |
| `gemvNew` | f32 | colmajor | 4 (12.4), 16 (4.40), 64 (1.39) |
| `gemvNew` | f64 | contig | 4 (13.2), 16 (3.98) |
| `gemvNew` | f64 | strided | 4 (10.9), 16 (4.24), 64 (1.54) |
| `gemvNew` | f64 | colmajor | 4 (12.9), 16 (4.49), 64 (1.58), 288 (1.04), 1 000 (1.00) |
| `ger` | f32 | contig | 4 (3.16) |
| `ger` | f32 | strided | 4 (2.84) |
| `ger` | f32 | colmajor | 4 (2.71) |
| `ger` | f64 | contig | 4 (2.98) |
| `ger` | f64 | strided | 4 (3.07) |
| `ger` | f64 | colmajor | 4 (3.12) |
| `gemm` | f32 | contig | 4 (17.1) |
| `gemm` | f32 | strided | 4 (46.3), 16 (1.47) |
| `gemm` | f32 | colmajor | 4 (38.8), 16 (1.57) |
| `gemm` | f32 | batch | 4 (4.44) |
| `gemm` | f32 | batchcol | 4 (11.9) |
| `gemm` | f32 | batchj1 | 4 (7.74), 16 (2.12), 32 (1.62), 64 (1.54), 128 (1.62), 256 (1.67), 512 (1.84) |
| `gemm` | f32 | batchj4 | 4 (4.77), 16 (1.59), 32 (1.42), 64 (1.36), 128 (1.62), 256 (1.67), 512 (1.80) |
| `gemm` | f32 | batchi4 | 4 (5.04), 16 (1.63), 32 (1.45), 64 (1.56), 128 (1.35), 256 (1.27), 512 (1.30) |
| `gemm` | f64 | contig | 4 (17.1) |
| `gemm` | f64 | strided | 4 (47.7), 16 (1.41) |
| `gemm` | f64 | colmajor | 4 (46.3), 16 (1.67) |
| `gemm` | f64 | batch | 4 (4.27) |
| `gemm` | f64 | batchcol | 4 (13.0) |
| `gemm` | f64 | batchj1 | 4 (8.12), 16 (2.20), 32 (1.56), 64 (1.58), 128 (1.60), 256 (1.66), 512 (1.65) |
| `gemm` | f64 | batchj4 | 4 (5.16), 16 (1.72), 32 (1.50), 64 (1.52), 128 (1.66), 256 (1.66), 512 (1.80) |
| `gemm` | f64 | batchi4 | 4 (4.88), 16 (1.70), 32 (1.43), 64 (1.71), 128 (1.34), 256 (1.31) |
| `gemmNew` | f32 | contig | 4 (1.98) |
| `gemmNew` | f32 | strided | 4 (10.0) |
| `gemmNew` | f32 | colmajor | 4 (9.58) |
| `gemmNew` | f32 | batch | 4 (1.71) |
| `gemmNew` | f32 | batchcol | 4 (6.85) |
| `gemmNew` | f32 | batchj1 | 4 (1.61), 16 (1.05), 32 (1.19), 64 (1.32), 128 (1.56), 256 (1.57), 512 (1.89) |
| `gemmNew` | f32 | batchj4 | 4 (1.78), 16 (1.23), 32 (1.40), 64 (1.37), 128 (1.55), 256 (1.55), 512 (1.78) |
| `gemmNew` | f32 | batchi4 | 4 (1.79), 16 (1.30), 32 (1.46), 64 (1.54), 128 (1.31), 256 (1.29), 512 (1.26) |
| `gemmNew` | f64 | contig | 4 (1.86) |
| `gemmNew` | f64 | strided | 4 (9.93) |
| `gemmNew` | f64 | colmajor | 4 (9.25) |
| `gemmNew` | f64 | batch | 4 (1.69) |
| `gemmNew` | f64 | batchcol | 4 (7.12) |
| `gemmNew` | f64 | batchj1 | 4 (1.47), 16 (1.08), 32 (1.20), 64 (1.38), 128 (1.47), 256 (1.62), 512 (1.68) |
| `gemmNew` | f64 | batchj4 | 4 (1.88), 16 (1.12), 32 (1.48), 64 (1.52), 128 (1.70), 256 (1.61), 512 (1.77) |
| `gemmNew` | f64 | batchi4 | 4 (1.77), 16 (1.33), 32 (1.37), 64 (1.64), 128 (1.25), 256 (1.32) |

### Where `auto` is not the faster of the two

Every measurement with `auto` more than 1.5 times the faster of `generic` and `compiled`: the threshold sends the call to the slower branch (or the measurement is noisy).

| operation | precision | layout | `n` (auto / best: the faster one) |
|---|---|---|---|
| `sum` | f32 | contig | 256 (2.37: compiled) |
| `sum` | f32 | strided | 100 000 (1.51: compiled), 1 000 000 (1.52: compiled) |
| `sum` | f64 | contig | 256 (2.25: compiled) |
| `dot` | f32 | contig | 256 (1.63: compiled) |
| `dot` | f64 | contig | 256 (1.52: compiled) |
| `scal` | f32 | strided | 256 (1.74: compiled) |
| `scal` | f64 | strided | 256 (1.71: compiled) |
| `gemvNew` | f32 | contig | 64 (1.69: compiled) |
| `gemm` | f32 | batch | 16 (3.79: compiled) |
| `gemm` | f32 | batchcol | 16 (2.39: compiled) |
| `gemm` | f64 | batch | 16 (2.78: compiled) |
| `gemm` | f64 | batchcol | 16 (2.03: compiled) |
| `gemmNew` | f32 | strided | 16 (2.01: compiled) |
| `gemmNew` | f32 | batchcol | 16 (4.62: compiled) |
| `gemmNew` | f64 | strided | 16 (1.68: compiled) |
| `gemmNew` | f64 | batchcol | 16 (3.57: compiled) |

### Layout `contig`: contiguous row-major

**`sum`, f32, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.17 ns | 212 ns | 2.19 ns | - | **97.7** |
| 4 | 2.18 ns | 27.2 ns | 2.19 ns | - | **12.5** |
| 16 | 2.85 ns | 27.1 ns | 3.00 ns | - | **9.51** |
| 64 | 10.0 ns | 27.3 ns | 10.0 ns | - | **2.73** |
| 256 | 69.1 ns | 29.2 ns | 69.1 ns | - | 0.42 |
| 1 000 | 336 ns | 43.6 ns | 47.0 ns | - | 0.13 |
| 10 000 | 3.56 us | 249 ns | 252 ns | - | 0.070 |
| 100 000 | 35.9 us | 2.33 us | 2.33 us | - | 0.065 |
| 1 000 000 | 360 us | 24.8 us | 24.8 us | - | 0.069 |
| 10 000 000 | 3.60 ms | 254 us | 250 us | - | 0.071 |

**`sum`, f64, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.17 ns | 208 ns | 2.18 ns | - | **95.9** |
| 4 | 2.18 ns | 27.2 ns | 2.20 ns | - | **12.5** |
| 16 | 2.79 ns | 27.2 ns | 3.02 ns | - | **9.75** |
| 64 | 9.31 ns | 27.4 ns | 9.16 ns | - | **2.94** |
| 256 | 68.8 ns | 30.6 ns | 68.8 ns | - | 0.44 |
| 1 000 | 336 ns | 47.4 ns | 49.5 ns | - | 0.14 |
| 10 000 | 3.57 us | 365 ns | 368 ns | - | 0.10 |
| 100 000 | 35.9 us | 2.52 us | 2.52 us | - | 0.070 |
| 1 000 000 | 361 us | 54.1 us | 54.4 us | - | 0.15 |
| 10 000 000 | 3.61 ms | 557 us | 542 us | - | 0.15 |

**`dot`, f32, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 299 ns | 2.19 ns | 2.31 ns | **137** |
| 4 | 2.19 ns | 37.3 ns | 2.20 ns | 2.75 ns | **17.0** |
| 16 | 4.41 ns | 37.3 ns | 5.71 ns | 4.41 ns | **8.46** |
| 64 | 14.1 ns | 37.8 ns | 14.2 ns | 4.22 ns | **2.68** |
| 256 | 71.8 ns | 44.1 ns | 71.8 ns | 9.00 ns | 0.61 |
| 1 000 | 340 ns | 77.2 ns | 79.2 ns | 20.9 ns | 0.23 |
| 10 000 | 3.58 us | 505 ns | 505 ns | 341 ns | 0.14 |
| 100 000 | 36.0 us | 4.59 us | 4.59 us | 3.49 us | 0.13 |
| 1 000 000 | 360 us | 50.6 us | 50.4 us | 49.5 us | 0.14 |
| 10 000 000 | 3.66 ms | 573 us | 527 us | 647 us | 0.16 |

**`dot`, f64, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.17 ns | 311 ns | 2.19 ns | 2.84 ns | **143** |
| 4 | 2.19 ns | 37.6 ns | 2.21 ns | 3.31 ns | **17.2** |
| 16 | 4.38 ns | 37.8 ns | 4.84 ns | 3.59 ns | **8.63** |
| 64 | 14.3 ns | 38.8 ns | 14.1 ns | 5.66 ns | **2.71** |
| 256 | 71.7 ns | 47.2 ns | 71.6 ns | 13.8 ns | 0.66 |
| 1 000 | 340 ns | 82.8 ns | 84.3 ns | 40.3 ns | 0.24 |
| 10 000 | 3.58 us | 589 ns | 588 ns | 649 ns | 0.16 |
| 100 000 | 36.0 us | 10.7 us | 10.7 us | 10.1 us | 0.30 |
| 1 000 000 | 366 us | 118 us | 119 us | 95.5 us | 0.32 |
| 10 000 000 | 4.08 ms | 1.65 ms | 1.62 ms | 2.17 ms | 0.40 |

**`axpy`, f32, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 284 ns | 2.19 ns | 3.62 ns | **130** |
| 4 | 2.58 ns | 22.2 ns | 2.72 ns | 3.91 ns | **8.60** |
| 16 | 6.98 ns | 25.1 ns | 6.50 ns | 7.32 ns | **3.60** |
| 64 | 23.9 ns | 22.7 ns | 23.5 ns | 5.05 ns | 0.95 |
| 256 | 96.3 ns | 27.4 ns | 29.0 ns | 10.9 ns | 0.28 |
| 1 000 | 367 ns | 46.0 ns | 47.5 ns | 23.3 ns | 0.13 |
| 10 000 | 3.65 us | 387 ns | 391 ns | 366 ns | 0.11 |
| 100 000 | 36.5 us | 3.53 us | 3.52 us | 3.99 us | 0.097 |
| 1 000 000 | 377 us | 53.2 us | 53.3 us | 52.3 us | 0.14 |
| 10 000 000 | 3.76 ms | 632 us | 561 us | 715 us | 0.17 |

**`axpy`, f64, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 276 ns | 2.19 ns | 3.62 ns | **127** |
| 4 | 2.74 ns | 22.1 ns | 2.76 ns | 3.98 ns | **8.07** |
| 16 | 7.46 ns | 21.8 ns | 6.98 ns | 4.01 ns | **2.92** |
| 64 | 24.7 ns | 24.0 ns | 23.6 ns | 6.66 ns | 0.97 |
| 256 | 97.9 ns | 33.7 ns | 35.2 ns | 14.1 ns | 0.34 |
| 1 000 | 369 ns | 70.6 ns | 72.5 ns | 41.5 ns | 0.19 |
| 10 000 | 3.67 us | 742 ns | 742 ns | 708 ns | 0.20 |
| 100 000 | 38.2 us | 10.9 us | 11.0 us | 10.3 us | 0.29 |
| 1 000 000 | 380 us | 123 us | 123 us | 100 us | 0.32 |
| 10 000 000 | 4.26 ms | 2.39 ms | 2.31 ms | 3.04 ms | 0.56 |

**`axpySelf`, f32, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.19 ns | 250 ns | 2.22 ns | 3.19 ns | **114** |
| 4 | 2.82 ns | 21.0 ns | 3.03 ns | 3.80 ns | **7.45** |
| 16 | 7.09 ns | 23.2 ns | 7.43 ns | 7.33 ns | **3.27** |
| 64 | 23.8 ns | 21.5 ns | 23.6 ns | 4.28 ns | 0.90 |
| 256 | 89.8 ns | 25.9 ns | 28.8 ns | 8.21 ns | 0.29 |
| 1 000 | 355 ns | 44.6 ns | 47.5 ns | 23.4 ns | 0.13 |
| 10 000 | 3.65 us | 390 ns | 391 ns | 340 ns | 0.11 |
| 100 000 | 36.3 us | 3.60 us | 3.60 us | 4.06 us | 0.099 |
| 1 000 000 | 362 us | 51.8 us | 51.6 us | 52.2 us | 0.14 |
| 10 000 000 | 3.57 ms | 568 us | 572 us | 700 us | 0.16 |

**`axpySelf`, f64, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.19 ns | 256 ns | 2.22 ns | 3.39 ns | **117** |
| 4 | 2.82 ns | 20.6 ns | 3.02 ns | 3.96 ns | **7.30** |
| 16 | 7.29 ns | 20.4 ns | 7.22 ns | 3.96 ns | **2.80** |
| 64 | 24.5 ns | 22.6 ns | 24.9 ns | 7.03 ns | 0.92 |
| 256 | 98.8 ns | 33.6 ns | 36.7 ns | 10.3 ns | 0.34 |
| 1 000 | 370 ns | 68.4 ns | 72.3 ns | 30.4 ns | 0.18 |
| 10 000 | 3.66 us | 740 ns | 744 ns | 710 ns | 0.20 |
| 100 000 | 36.6 us | 10.9 us | 10.7 us | 10.8 us | 0.30 |
| 1 000 000 | 372 us | 123 us | 123 us | 104 us | 0.33 |
| 10 000 000 | 4.27 ms | 2.64 ms | 2.54 ms | 3.04 ms | 0.62 |

**`scal`, f32, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.17 ns | 213 ns | 2.19 ns | 3.31 ns | **98.2** |
| 4 | 2.23 ns | 15.3 ns | 2.38 ns | 4.02 ns | **6.86** |
| 16 | 5.34 ns | 15.6 ns | 5.39 ns | 3.87 ns | **2.92** |
| 64 | 17.8 ns | 17.7 ns | 17.0 ns | 4.69 ns | 0.99 |
| 256 | 70.7 ns | 20.6 ns | 22.1 ns | 8.46 ns | 0.29 |
| 1 000 | 254 ns | 33.6 ns | 35.1 ns | 14.5 ns | 0.13 |
| 10 000 | 2.57 us | 241 ns | 244 ns | 133 ns | 0.094 |
| 100 000 | 25.9 us | 2.69 us | 2.69 us | 1.67 us | 0.10 |
| 1 000 000 | 259 us | 29.0 us | 29.0 us | 30.4 us | 0.11 |
| 10 000 000 | 2.54 ms | 284 us | 284 us | 356 us | 0.11 |

**`scal`, f64, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.17 ns | 212 ns | 2.19 ns | 3.42 ns | **97.7** |
| 4 | 2.22 ns | 15.2 ns | 2.47 ns | 3.92 ns | **6.85** |
| 16 | 5.64 ns | 15.6 ns | 6.09 ns | 3.93 ns | **2.77** |
| 64 | 17.5 ns | 17.9 ns | 16.9 ns | 5.69 ns | **1.02** |
| 256 | 70.5 ns | 24.6 ns | 26.5 ns | 10.9 ns | 0.35 |
| 1 000 | 260 ns | 53.5 ns | 55.5 ns | 31.8 ns | 0.21 |
| 10 000 | 2.60 us | 555 ns | 558 ns | 355 ns | 0.21 |
| 100 000 | 25.9 us | 5.35 us | 5.35 us | 4.11 us | 0.21 |
| 1 000 000 | 261 us | 61.2 us | 61.0 us | 63.3 us | 0.23 |
| 10 000 000 | 2.59 ms | 710 us | 709 us | 1.06 ms | 0.27 |

**`mul`, f32, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 275 ns | 2.19 ns | - | **126** |
| 4 | 2.43 ns | 21.3 ns | 2.76 ns | - | **8.77** |
| 16 | 6.51 ns | 21.9 ns | 6.79 ns | - | **3.36** |
| 64 | 19.2 ns | 23.6 ns | 18.6 ns | - | **1.23** |
| 256 | 71.6 ns | 29.8 ns | 32.0 ns | - | 0.42 |
| 1 000 | 232 ns | 54.1 ns | 56.4 ns | - | 0.23 |
| 10 000 | 2.60 us | 475 ns | 478 ns | - | 0.18 |
| 100 000 | 25.9 us | 4.52 us | 4.53 us | - | 0.17 |
| 1 000 000 | 260 us | 59.6 us | 59.8 us | - | 0.23 |
| 10 000 000 | 2.99 ms | 519 us | 544 us | - | 0.17 |

**`mul`, f64, `contig`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 277 ns | 2.19 ns | - | **127** |
| 4 | 2.31 ns | 22.1 ns | 2.63 ns | - | **9.57** |
| 16 | 6.41 ns | 24.7 ns | 6.37 ns | - | **3.85** |
| 64 | 18.7 ns | 25.7 ns | 18.9 ns | - | **1.37** |
| 256 | 72.9 ns | 38.0 ns | 39.8 ns | - | 0.52 |
| 1 000 | 243 ns | 89.1 ns | 91.3 ns | - | 0.37 |
| 10 000 | 2.62 us | 930 ns | 935 ns | - | 0.35 |
| 100 000 | 26.3 us | 10.9 us | 10.9 us | - | 0.41 |
| 1 000 000 | 267 us | 124 us | 123 us | - | 0.46 |
| 10 000 000 | 3.58 ms | 2.45 ms | 2.45 ms | - | 0.68 |

**`gemv`, f32, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 11.7 ns | 703 ns | 12.3 ns | 11.8 ns | **60.1** |
| 16 | 82.6 ns | 744 ns | 82.7 ns | 29.5 ns | **9.01** |
| 64 | 938 ns | 939 ns | 948 ns | 117 ns | **1.00** |
| 288 | 24.8 us | 3.66 us | 3.71 us | 2.25 us | 0.15 |
| 1 000 | 352 us | 41.9 us | 39.2 us | 31.4 us | 0.12 |
| 2 000 | 1.45 ms | 159 us | 156 us | 126 us | 0.11 |

**`gemv`, f64, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 11.7 ns | 680 ns | 12.2 ns | 17.3 ns | **58.1** |
| 16 | 81.2 ns | 735 ns | 81.7 ns | 30.5 ns | **9.05** |
| 64 | 950 ns | 1.03 us | 970 ns | 204 ns | **1.08** |
| 288 | 24.8 us | 5.83 us | 5.85 us | 4.62 us | 0.24 |
| 1 000 | 352 us | 67.6 us | 68.6 us | 69.3 us | 0.19 |
| 2 000 | 1.44 ms | 269 us | 268 us | 305 us | 0.19 |

**`gemvNew`, f32, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 27.0 ns | 328 ns | 27.6 ns | 16.2 ns | **12.1** |
| 16 | 109 ns | 379 ns | 108 ns | 30.0 ns | **3.48** |
| 64 | 957 ns | 566 ns | 954 ns | 119 ns | 0.59 |
| 288 | 24.0 us | 3.26 us | 3.29 us | 2.25 us | 0.14 |
| 1 000 | 340 us | 41.2 us | 41.4 us | 31.4 us | 0.12 |
| 2 000 | 1.40 ms | 157 us | 155 us | 132 us | 0.11 |

**`gemvNew`, f64, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 26.1 ns | 345 ns | 27.6 ns | 18.0 ns | **13.2** |
| 16 | 101 ns | 402 ns | 101 ns | 30.1 ns | **3.98** |
| 64 | 956 ns | 686 ns | 956 ns | 213 ns | 0.72 |
| 288 | 24.0 us | 5.46 us | 5.45 us | 4.59 us | 0.23 |
| 1 000 | 342 us | 67.1 us | 66.8 us | 69.1 us | 0.20 |
| 2 000 | 1.41 ms | 267 us | 268 us | 302 us | 0.19 |

**`ger`, f32, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 13.2 ns | 41.7 ns | 13.6 ns | 15.2 ns | **3.16** |
| 16 | 128 ns | 58.5 ns | 58.9 ns | 97.3 ns | 0.46 |
| 64 | 1.57 us | 239 ns | 243 ns | 234 ns | 0.15 |
| 288 | 30.5 us | 3.52 us | 3.53 us | 3.75 us | 0.12 |
| 1 000 | 365 us | 42.2 us | 41.8 us | 42.3 us | 0.12 |
| 2 000 | 1.44 ms | 161 us | 161 us | 170 us | 0.11 |

**`ger`, f64, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 13.2 ns | 39.3 ns | 13.6 ns | 15.7 ns | **2.98** |
| 16 | 127 ns | 67.7 ns | 68.7 ns | 54.6 ns | 0.53 |
| 64 | 1.57 us | 371 ns | 361 ns | 395 ns | 0.24 |
| 288 | 29.9 us | 6.56 us | 6.49 us | 6.90 us | 0.22 |
| 1 000 | 361 us | 80.3 us | 80.0 us | 80.7 us | 0.22 |
| 2 000 | 1.42 ms | 315 us | 314 us | 381 us | 0.22 |

**`gemm`, f32, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 42.7 ns | 732 ns | 42.9 ns | 20.8 ns | **17.1** |
| 16 | 1.29 us | 913 ns | 1.34 us | 58.8 ns | 0.71 |
| 64 | 61.0 us | 5.40 us | 4.59 us | 1.65 us | 0.089 |
| 288 | 7.01 ms | 172 us | 173 us | 162 us | 0.025 |
| 1 000 | 400 ms | 6.58 ms | 6.58 ms | 6.56 ms | 0.016 |
| 2 000 | 3.17 s | 51.5 ms | 51.6 ms | 52.9 ms | 0.016 |

**`gemm`, f64, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 42.5 ns | 727 ns | 43.0 ns | 20.8 ns | **17.1** |
| 16 | 1.29 us | 936 ns | 1.27 us | 68.7 ns | 0.73 |
| 64 | 60.4 us | 8.22 us | 6.10 us | 3.37 us | 0.14 |
| 288 | 9.75 ms | 344 us | 347 us | 393 us | 0.035 |
| 1 000 | 429 ms | 13.4 ms | 13.4 ms | 15.1 ms | 0.031 |
| 2 000 | 3.23 s | 106 ms | 106 ms | 120 ms | 0.033 |

**`gemmNew`, f32, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 118 ns | 234 ns | 122 ns | 13.7 ns | **1.98** |
| 16 | 1.40 us | 385 ns | 400 ns | 53.1 ns | 0.28 |
| 64 | 59.7 us | 3.87 us | 3.90 us | 1.64 us | 0.065 |
| 288 | 6.98 ms | 167 us | 167 us | 160 us | 0.024 |
| 1 000 | 402 ms | 6.53 ms | 6.53 ms | 6.55 ms | 0.016 |
| 2 000 | 3.17 s | 51.2 ms | 51.2 ms | 52.2 ms | 0.016 |

**`gemmNew`, f64, `contig`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 118 ns | 220 ns | 121 ns | 14.0 ns | **1.86** |
| 16 | 1.38 us | 412 ns | 445 ns | 65.0 ns | 0.30 |
| 64 | 59.8 us | 5.13 us | 5.21 us | 3.31 us | 0.086 |
| 288 | 9.79 ms | 335 us | 335 us | 392 us | 0.034 |
| 1 000 | 429 ms | 13.2 ms | 13.3 ms | 15.1 ms | 0.031 |
| 2 000 | 3.21 s | 105 ms | 105 ms | 121 ms | 0.033 |

### Layout `strided`: strided (every second entry of the vectors; an `n x n` sub-matrix of an `n x 2n` matrix)

**`sum`, f32, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.30 ns | 216 ns | 2.18 ns | - | **93.9** |
| 4 | 2.18 ns | 27.0 ns | 2.19 ns | - | **12.4** |
| 16 | 2.84 ns | 30.0 ns | 2.97 ns | - | **10.6** |
| 64 | 10.0 ns | 41.4 ns | 10.0 ns | - | **4.14** |
| 256 | 69.1 ns | 87.2 ns | 69.1 ns | - | **1.26** |
| 1 000 | 336 ns | 260 ns | 336 ns | - | 0.77 |
| 10 000 | 3.57 us | 2.41 us | 3.56 us | - | 0.68 |
| 100 000 | 35.9 us | 23.8 us | 35.9 us | - | 0.66 |
| 1 000 000 | 360 us | 236 us | 359 us | - | 0.66 |
| 10 000 000 | 3.60 ms | 2.53 ms | 3.60 ms | - | 0.70 |

**`sum`, f64, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 209 ns | 2.19 ns | - | **95.9** |
| 4 | 2.18 ns | 27.0 ns | 2.19 ns | - | **12.4** |
| 16 | 2.80 ns | 29.5 ns | 2.95 ns | - | **10.5** |
| 64 | 9.27 ns | 42.0 ns | 9.19 ns | - | **4.53** |
| 256 | 68.8 ns | 89.8 ns | 68.8 ns | - | **1.31** |
| 1 000 | 336 ns | 267 ns | 336 ns | - | 0.79 |
| 10 000 | 3.57 us | 2.64 us | 3.56 us | - | 0.74 |
| 100 000 | 35.9 us | 26.1 us | 36.0 us | - | 0.73 |
| 1 000 000 | 359 us | 262 us | 360 us | - | 0.73 |
| 10 000 000 | 4.03 ms | 6.82 ms | 4.02 ms | - | **1.69** |

**`dot`, f32, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.26 ns | 292 ns | 2.19 ns | 2.34 ns | **129** |
| 4 | 2.19 ns | 37.4 ns | 2.22 ns | 2.63 ns | **17.1** |
| 16 | 4.39 ns | 43.7 ns | 5.34 ns | 5.05 ns | **9.95** |
| 64 | 14.1 ns | 66.0 ns | 14.2 ns | 13.4 ns | **4.68** |
| 256 | 71.8 ns | 157 ns | 71.9 ns | 49.2 ns | **2.19** |
| 1 000 | 340 ns | 502 ns | 340 ns | 198 ns | **1.48** |
| 10 000 | 3.59 us | 4.62 us | 3.59 us | 2.08 us | **1.29** |
| 100 000 | 36.2 us | 46.1 us | 36.2 us | 22.2 us | **1.27** |
| 1 000 000 | 362 us | 457 us | 362 us | 223 us | **1.26** |
| 10 000 000 | 3.95 ms | 5.84 ms | 3.95 ms | 2.80 ms | **1.48** |

**`dot`, f64, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 302 ns | 2.19 ns | 2.97 ns | **139** |
| 4 | 2.19 ns | 38.0 ns | 2.23 ns | 3.60 ns | **17.4** |
| 16 | 4.41 ns | 44.3 ns | 5.01 ns | 6.34 ns | **10.0** |
| 64 | 14.3 ns | 66.3 ns | 14.2 ns | 14.5 ns | **4.64** |
| 256 | 71.7 ns | 158 ns | 71.7 ns | 49.4 ns | **2.20** |
| 1 000 | 340 ns | 502 ns | 340 ns | 194 ns | **1.48** |
| 10 000 | 3.59 us | 4.91 us | 3.59 us | 1.88 us | **1.37** |
| 100 000 | 36.1 us | 49.0 us | 36.1 us | 24.2 us | **1.36** |
| 1 000 000 | 370 us | 527 us | 373 us | 267 us | **1.42** |
| 10 000 000 | 5.11 ms | 11.2 ms | 5.04 ms | 5.57 ms | **2.19** |

**`axpy`, f32, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.22 ns | 277 ns | 2.19 ns | 3.90 ns | **125** |
| 4 | 2.53 ns | 22.1 ns | 2.79 ns | 3.86 ns | **8.74** |
| 16 | 6.87 ns | 24.9 ns | 7.04 ns | 6.46 ns | **3.62** |
| 64 | 23.4 ns | 34.3 ns | 23.4 ns | 15.6 ns | **1.47** |
| 256 | 97.6 ns | 72.9 ns | 102 ns | 53.2 ns | 0.75 |
| 1 000 | 368 ns | 233 ns | 238 ns | 201 ns | 0.63 |
| 10 000 | 3.66 us | 2.06 us | 2.05 us | 1.98 us | 0.56 |
| 100 000 | 39.0 us | 20.6 us | 20.6 us | 21.1 us | 0.53 |
| 1 000 000 | 375 us | 209 us | 209 us | 208 us | 0.56 |
| 10 000 000 | 3.99 ms | 2.86 ms | 2.86 ms | 3.38 ms | 0.72 |

**`axpy`, f64, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 273 ns | 2.19 ns | 3.59 ns | **125** |
| 4 | 2.54 ns | 22.3 ns | 2.87 ns | 4.19 ns | **8.78** |
| 16 | 7.10 ns | 24.9 ns | 6.94 ns | 6.70 ns | **3.51** |
| 64 | 23.7 ns | 34.3 ns | 24.1 ns | 15.8 ns | **1.45** |
| 256 | 97.6 ns | 72.5 ns | 102 ns | 52.8 ns | 0.74 |
| 1 000 | 368 ns | 232 ns | 235 ns | 204 ns | 0.63 |
| 10 000 | 3.70 us | 2.13 us | 2.13 us | 2.15 us | 0.58 |
| 100 000 | 38.6 us | 22.6 us | 22.5 us | 25.1 us | 0.59 |
| 1 000 000 | 392 us | 252 us | 250 us | 273 us | 0.64 |
| 10 000 000 | 7.08 ms | 6.96 ms | 6.95 ms | 7.91 ms | 0.98 |

**`axpySelf`, f32, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.20 ns | 252 ns | 2.22 ns | 3.44 ns | **115** |
| 4 | 2.81 ns | 20.3 ns | 3.02 ns | 3.84 ns | **7.22** |
| 16 | 7.10 ns | 23.1 ns | 7.45 ns | 6.33 ns | **3.25** |
| 64 | 23.9 ns | 31.7 ns | 23.5 ns | 15.8 ns | **1.33** |
| 256 | 90.8 ns | 67.2 ns | 94.0 ns | 53.2 ns | 0.74 |
| 1 000 | 351 ns | 218 ns | 220 ns | 202 ns | 0.62 |
| 10 000 | 3.61 us | 2.01 us | 2.01 us | 1.98 us | 0.56 |
| 100 000 | 36.4 us | 20.0 us | 20.1 us | 21.0 us | 0.55 |
| 1 000 000 | 366 us | 209 us | 209 us | 208 us | 0.57 |
| 10 000 000 | 4.12 ms | 3.12 ms | 3.17 ms | 3.39 ms | 0.76 |

**`axpySelf`, f64, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.20 ns | 254 ns | 2.22 ns | 3.39 ns | **115** |
| 4 | 2.83 ns | 20.5 ns | 3.05 ns | 4.24 ns | **7.24** |
| 16 | 7.23 ns | 23.2 ns | 7.44 ns | 6.50 ns | **3.21** |
| 64 | 24.7 ns | 33.0 ns | 25.3 ns | 15.8 ns | **1.34** |
| 256 | 98.8 ns | 72.0 ns | 98.4 ns | 52.3 ns | 0.73 |
| 1 000 | 370 ns | 233 ns | 230 ns | 200 ns | 0.63 |
| 10 000 | 3.68 us | 2.14 us | 2.14 us | 2.15 us | 0.58 |
| 100 000 | 44.4 us | 27.1 us | 27.2 us | 25.0 us | 0.61 |
| 1 000 000 | 390 us | 262 us | 261 us | 273 us | 0.67 |
| 10 000 000 | 7.97 ms | 7.93 ms | 7.89 ms | 7.96 ms | 0.99 |

**`scal`, f32, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.17 ns | 204 ns | 2.19 ns | 3.06 ns | **94.0** |
| 4 | 2.22 ns | 15.7 ns | 2.48 ns | 3.74 ns | **7.07** |
| 16 | 5.68 ns | 17.4 ns | 5.22 ns | 5.50 ns | **3.06** |
| 64 | 16.6 ns | 23.2 ns | 16.8 ns | 11.2 ns | **1.40** |
| 256 | 70.5 ns | 43.1 ns | 75.2 ns | 36.9 ns | 0.61 |
| 1 000 | 263 ns | 135 ns | 142 ns | 144 ns | 0.51 |
| 10 000 | 2.60 us | 1.10 us | 1.11 us | 1.30 us | 0.42 |
| 100 000 | 26.0 us | 10.8 us | 10.8 us | 12.7 us | 0.42 |
| 1 000 000 | 259 us | 109 us | 109 us | 129 us | 0.42 |
| 10 000 000 | 2.57 ms | 1.14 ms | 1.14 ms | 1.48 ms | 0.44 |

**`scal`, f64, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.17 ns | 211 ns | 2.19 ns | 3.40 ns | **97.2** |
| 4 | 2.22 ns | 15.6 ns | 2.49 ns | 3.95 ns | **7.03** |
| 16 | 5.26 ns | 17.3 ns | 5.55 ns | 6.22 ns | **3.29** |
| 64 | 17.1 ns | 22.8 ns | 16.2 ns | 12.0 ns | **1.33** |
| 256 | 71.2 ns | 42.2 ns | 72.0 ns | 38.3 ns | 0.59 |
| 1 000 | 255 ns | 139 ns | 128 ns | 144 ns | 0.55 |
| 10 000 | 2.62 us | 1.23 us | 1.22 us | 1.42 us | 0.47 |
| 100 000 | 26.3 us | 13.2 us | 13.3 us | 14.9 us | 0.50 |
| 1 000 000 | 264 us | 123 us | 123 us | 150 us | 0.47 |
| 10 000 000 | 4.63 ms | 4.59 ms | 4.58 ms | 4.76 ms | 0.99 |

**`mul`, f32, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 275 ns | 2.19 ns | - | **126** |
| 4 | 2.27 ns | 22.1 ns | 2.63 ns | - | **9.74** |
| 16 | 6.22 ns | 25.0 ns | 6.55 ns | - | **4.02** |
| 64 | 18.7 ns | 34.5 ns | 18.8 ns | - | **1.84** |
| 256 | 74.0 ns | 72.9 ns | 74.3 ns | - | 0.99 |
| 1 000 | 263 ns | 233 ns | 264 ns | - | 0.89 |
| 10 000 | 2.61 us | 2.05 us | 2.61 us | - | 0.79 |
| 100 000 | 26.2 us | 20.6 us | 26.3 us | - | 0.79 |
| 1 000 000 | 265 us | 209 us | 266 us | - | 0.79 |
| 10 000 000 | 3.23 ms | 2.85 ms | 3.23 ms | - | 0.88 |

**`mul`, f64, `strided`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.18 ns | 273 ns | 2.19 ns | - | **125** |
| 4 | 2.27 ns | 22.3 ns | 2.64 ns | - | **9.82** |
| 16 | 6.22 ns | 25.0 ns | 6.58 ns | - | **4.02** |
| 64 | 18.7 ns | 34.7 ns | 19.1 ns | - | **1.86** |
| 256 | 72.1 ns | 72.9 ns | 74.2 ns | - | **1.01** |
| 1 000 | 263 ns | 231 ns | 221 ns | - | 0.88 |
| 10 000 | 2.64 us | 2.12 us | 2.66 us | - | 0.80 |
| 100 000 | 26.9 us | 22.7 us | 27.1 us | - | 0.84 |
| 1 000 000 | 278 us | 250 us | 280 us | - | 0.90 |
| 10 000 000 | 7.13 ms | 7.06 ms | 7.16 ms | - | 0.99 |

**`gemv`, f32, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 14.6 ns | 718 ns | 14.3 ns | 21.9 ns | **49.2** |
| 16 | 86.7 ns | 793 ns | 85.8 ns | 36.0 ns | **9.15** |
| 64 | 941 ns | 1.71 us | 947 ns | 149 ns | **1.82** |
| 288 | 24.4 us | 18.4 us | 24.7 us | 2.67 us | 0.75 |
| 1 000 | 356 us | 215 us | 219 us | 35.6 us | 0.60 |
| 2 000 | 1.45 ms | 857 us | 875 us | 135 us | 0.59 |

**`gemv`, f64, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 14.5 ns | 707 ns | 14.7 ns | 20.4 ns | **48.8** |
| 16 | 86.0 ns | 817 ns | 85.1 ns | 36.4 ns | **9.50** |
| 64 | 1.00 us | 1.92 us | 1.01 us | 254 ns | **1.92** |
| 288 | 25.1 us | 21.5 us | 25.5 us | 4.48 us | 0.86 |
| 1 000 | 354 us | 247 us | 252 us | 67.9 us | 0.70 |
| 2 000 | 1.46 ms | 996 us | 1.01 ms | 313 us | 0.68 |

**`gemvNew`, f32, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 31.7 ns | 359 ns | 30.3 ns | 24.8 ns | **11.3** |
| 16 | 108 ns | 455 ns | 107 ns | 33.5 ns | **4.21** |
| 64 | 961 ns | 1.34 us | 966 ns | 128 ns | **1.39** |
| 288 | 24.1 us | 18.0 us | 24.1 us | 2.59 us | 0.75 |
| 1 000 | 347 us | 214 us | 214 us | 35.3 us | 0.62 |
| 2 000 | 1.41 ms | 856 us | 851 us | 135 us | 0.61 |

**`gemvNew`, f64, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 33.1 ns | 362 ns | 30.8 ns | 22.4 ns | **10.9** |
| 16 | 111 ns | 471 ns | 108 ns | 34.7 ns | **4.24** |
| 64 | 1.01 us | 1.56 us | 1.02 us | 239 ns | **1.54** |
| 288 | 24.5 us | 21.0 us | 24.6 us | 4.40 us | 0.86 |
| 1 000 | 346 us | 246 us | 246 us | 67.4 us | 0.71 |
| 2 000 | 1.42 ms | 995 us | 990 us | 313 us | 0.70 |

**`ger`, f32, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 81.0 ns | 230 ns | 85.7 ns | 18.4 ns | **2.84** |
| 16 | 534 ns | 495 ns | 575 ns | 106 ns | 0.93 |
| 64 | 6.70 us | 2.62 us | 2.51 us | 244 ns | 0.39 |
| 288 | 104 us | 18.7 us | 19.1 us | 3.41 us | 0.18 |
| 1 000 | 1.38 ms | 306 us | 311 us | 34.7 us | 0.22 |
| 2 000 | 5.34 ms | 1.44 ms | 1.22 ms | 149 us | 0.27 |

**`ger`, f64, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 75.0 ns | 230 ns | 78.6 ns | 18.6 ns | **3.07** |
| 16 | 515 ns | 496 ns | 566 ns | 57.9 ns | 0.96 |
| 64 | 6.58 us | 3.60 us | 3.48 us | 422 ns | 0.55 |
| 288 | 105 us | 37.8 us | 39.3 us | 5.04 us | 0.36 |
| 1 000 | 1.30 ms | 594 us | 623 us | 70.2 us | 0.46 |
| 2 000 | 5.01 ms | 3.16 ms | 3.50 ms | 405 us | 0.63 |

**`gemm`, f32, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 174 ns | 8.05 us | 189 ns | 20.7 ns | **46.3** |
| 16 | 5.07 us | 7.45 us | 4.94 us | 57.8 ns | **1.47** |
| 64 | 231 us | 30.7 us | 28.4 us | 1.70 us | 0.13 |
| 288 | 31.3 ms | 1.26 ms | 1.33 ms | 165 us | 0.040 |
| 1 000 | 1.37 s | 46.7 ms | 49.3 ms | 6.62 ms | 0.034 |
| 2 000 | 18.3 s | 354 ms | 317 ms | 52.6 ms | 0.019 |

**`gemm`, f64, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 169 ns | 8.08 us | 179 ns | 14.6 ns | **47.7** |
| 16 | 4.89 us | 6.87 us | 4.75 us | 80.2 ns | **1.41** |
| 64 | 288 us | 48.1 us | 45.3 us | 4.97 us | 0.17 |
| 288 | 32.1 ms | 2.44 ms | 2.57 ms | 392 us | 0.076 |
| 1 000 | 2.15 s | 81.1 ms | 103 ms | 15.5 ms | 0.038 |
| 2 000 | 25.1 s | 869 ms | 888 ms | 120 ms | 0.035 |

**`gemmNew`, f32, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 595 ns | 5.97 us | 614 ns | 13.5 ns | **10.0** |
| 16 | 5.73 us | 2.96 us | 5.94 us | 52.8 ns | 0.52 |
| 64 | 225 us | 17.0 us | 17.7 us | 1.65 us | 0.076 |
| 288 | 31.7 ms | 1.09 ms | 1.11 ms | 164 us | 0.034 |
| 1 000 | 1.29 s | 44.8 ms | 47.5 ms | 6.58 ms | 0.035 |
| 2 000 | 16.2 s | 322 ms | 317 ms | 53.1 ms | 0.020 |

**`gemmNew`, f64, `strided`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 629 ns | 6.24 us | 618 ns | 13.8 ns | **9.93** |
| 16 | 5.42 us | 3.28 us | 5.51 us | 70.5 ns | 0.60 |
| 64 | 279 us | 35.1 us | 35.0 us | 4.85 us | 0.13 |
| 288 | 35.5 ms | 2.25 ms | 2.38 ms | 391 us | 0.063 |
| 1 000 | 1.64 s | 91.3 ms | 96.9 ms | 15.2 ms | 0.056 |
| 2 000 | 28.6 s | 903 ms | 779 ms | 119 ms | 0.032 |

### Layout `colmajor`: column-major (vectors: the shape `(n/4, 4)` read column-major; matrices: the storage of the transpose)

**`sum`, f32, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.04 ns | 258 ns | 3.29 ns | - | **84.9** |
| 4 | 3.15 ns | 375 ns | 3.61 ns | - | **119** |
| 16 | 7.63 ns | 609 ns | 7.99 ns | - | **79.8** |
| 64 | 34.7 ns | 706 ns | 35.4 ns | - | **20.3** |
| 256 | 186 ns | 1.12 us | 187 ns | - | **6.02** |
| 1 000 | 788 ns | 2.73 us | 798 ns | - | **3.46** |
| 10 000 | 8.20 us | 22.5 us | 8.12 us | - | **2.74** |
| 100 000 | 80.9 us | 216 us | 80.9 us | - | **2.67** |
| 1 000 000 | 811 us | 2.16 ms | 810 us | - | **2.66** |
| 10 000 000 | 8.13 ms | 21.6 ms | 8.12 ms | - | **2.66** |

**`sum`, f64, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.86 ns | 253 ns | 3.25 ns | - | **88.5** |
| 4 | 3.20 ns | 370 ns | 3.58 ns | - | **116** |
| 16 | 7.57 ns | 588 ns | 7.92 ns | - | **77.7** |
| 64 | 34.4 ns | 704 ns | 34.6 ns | - | **20.5** |
| 256 | 189 ns | 1.11 us | 189 ns | - | **5.87** |
| 1 000 | 791 ns | 2.74 us | 810 ns | - | **3.46** |
| 10 000 | 8.10 us | 22.1 us | 8.08 us | - | **2.73** |
| 100 000 | 80.9 us | 217 us | 80.9 us | - | **2.68** |
| 1 000 000 | 812 us | 2.17 ms | 812 us | - | **2.67** |
| 10 000 000 | 8.17 ms | 21.7 ms | 8.14 ms | - | **2.66** |

**`dot`, f32, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.19 ns | 354 ns | 4.29 ns | 2.44 ns | **84.5** |
| 4 | 4.66 ns | 559 ns | 5.08 ns | 2.76 ns | **120** |
| 16 | 10.1 ns | 935 ns | 10.3 ns | 4.42 ns | **92.6** |
| 64 | 38.3 ns | 1.03 us | 40.4 ns | 4.20 ns | **26.9** |
| 256 | 199 ns | 1.45 us | 198 ns | 9.01 ns | **7.29** |
| 1 000 | 802 ns | 3.09 us | 811 ns | 20.3 ns | **3.85** |
| 10 000 | 8.23 us | 23.3 us | 8.15 us | 341 ns | **2.83** |
| 100 000 | 81.4 us | 222 us | 81.3 us | 3.12 us | **2.73** |
| 1 000 000 | 826 us | 2.23 ms | 833 us | 54.8 us | **2.70** |
| 10 000 000 | 8.15 ms | 22.3 ms | 8.15 ms | 660 us | **2.74** |

**`dot`, f64, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.06 ns | 362 ns | 4.15 ns | 2.84 ns | **89.2** |
| 4 | 4.65 ns | 561 ns | 4.95 ns | 3.32 ns | **121** |
| 16 | 9.88 ns | 911 ns | 9.80 ns | 3.59 ns | **92.2** |
| 64 | 38.7 ns | 1.03 us | 38.7 ns | 5.68 ns | **26.6** |
| 256 | 198 ns | 1.44 us | 197 ns | 13.8 ns | **7.27** |
| 1 000 | 804 ns | 3.12 us | 823 ns | 39.6 ns | **3.88** |
| 10 000 | 8.14 us | 23.1 us | 8.13 us | 656 ns | **2.84** |
| 100 000 | 82.4 us | 225 us | 82.8 us | 10.1 us | **2.73** |
| 1 000 000 | 846 us | 2.29 ms | 853 us | 95.4 us | **2.71** |
| 10 000 000 | 8.26 ms | 23.0 ms | 8.27 ms | 2.17 ms | **2.78** |

**`axpy`, f32, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.81 ns | 256 ns | 3.24 ns | 3.49 ns | **91.1** |
| 4 | 3.95 ns | 338 ns | 4.47 ns | 3.92 ns | **85.6** |
| 16 | 11.0 ns | 525 ns | 11.7 ns | 7.41 ns | **47.7** |
| 64 | 41.4 ns | 547 ns | 45.1 ns | 4.82 ns | **13.2** |
| 256 | 149 ns | 650 ns | 158 ns | 10.9 ns | **4.36** |
| 1 000 | 563 ns | 1.03 us | 586 ns | 24.4 ns | **1.83** |
| 10 000 | 5.69 us | 5.65 us | 5.85 us | 368 ns | 0.99 |
| 100 000 | 57.6 us | 52.3 us | 58.9 us | 3.44 us | 0.91 |
| 1 000 000 | 585 us | 550 us | 617 us | 54.3 us | 0.94 |
| 10 000 000 | 6.13 ms | 5.08 ms | 6.68 ms | 725 us | 0.83 |

**`axpy`, f64, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.86 ns | 269 ns | 3.34 ns | 3.64 ns | **94.1** |
| 4 | 4.00 ns | 365 ns | 4.48 ns | 3.98 ns | **91.2** |
| 16 | 10.8 ns | 530 ns | 11.7 ns | 4.25 ns | **49.1** |
| 64 | 42.0 ns | 555 ns | 44.2 ns | 8.20 ns | **13.2** |
| 256 | 146 ns | 653 ns | 160 ns | 16.1 ns | **4.47** |
| 1 000 | 568 ns | 1.04 us | 588 ns | 42.0 ns | **1.83** |
| 10 000 | 5.76 us | 5.70 us | 5.93 us | 712 ns | 0.99 |
| 100 000 | 59.6 us | 57.1 us | 62.1 us | 10.5 us | 0.96 |
| 1 000 000 | 623 us | 599 us | 651 us | 100 us | 0.96 |
| 10 000 000 | 7.07 ms | 5.81 ms | 7.12 ms | 3.03 ms | 0.82 |

**`axpySelf`, f32, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.47 ns | 235 ns | 3.77 ns | 3.02 ns | **67.7** |
| 4 | 4.50 ns | 335 ns | 4.85 ns | 3.81 ns | **74.4** |
| 16 | 12.0 ns | 482 ns | 12.2 ns | 7.44 ns | **40.2** |
| 64 | 45.9 ns | 509 ns | 47.7 ns | 4.59 ns | **11.1** |
| 256 | 164 ns | 611 ns | 170 ns | 6.66 ns | **3.73** |
| 1 000 | 622 ns | 978 ns | 623 ns | 24.5 ns | **1.57** |
| 10 000 | 6.25 us | 5.48 us | 6.28 us | 339 ns | 0.88 |
| 100 000 | 63.3 us | 51.1 us | 65.1 us | 3.16 us | 0.81 |
| 1 000 000 | 640 us | 535 us | 648 us | 49.4 us | 0.84 |
| 10 000 000 | 6.68 ms | 4.98 ms | 6.64 ms | 711 us | 0.75 |

**`axpySelf`, f64, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.40 ns | 227 ns | 3.77 ns | 3.40 ns | **66.8** |
| 4 | 4.55 ns | 321 ns | 4.81 ns | 3.97 ns | **70.5** |
| 16 | 12.0 ns | 509 ns | 12.3 ns | 4.01 ns | **42.4** |
| 64 | 46.7 ns | 536 ns | 48.0 ns | 7.05 ns | **11.5** |
| 256 | 164 ns | 627 ns | 172 ns | 11.7 ns | **3.82** |
| 1 000 | 617 ns | 985 ns | 641 ns | 32.9 ns | **1.60** |
| 10 000 | 6.38 us | 5.38 us | 6.52 us | 660 ns | 0.84 |
| 100 000 | 65.0 us | 53.8 us | 66.4 us | 10.0 us | 0.83 |
| 1 000 000 | 673 us | 567 us | 685 us | 97.8 us | 0.84 |
| 10 000 000 | 6.84 ms | 5.75 ms | 6.88 ms | 3.03 ms | 0.84 |

**`scal`, f32, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.68 ns | 192 ns | 3.18 ns | 3.32 ns | **71.6** |
| 4 | 3.44 ns | 268 ns | 4.00 ns | 4.02 ns | **77.9** |
| 16 | 8.04 ns | 367 ns | 8.29 ns | 3.75 ns | **45.6** |
| 64 | 29.0 ns | 388 ns | 29.7 ns | 4.70 ns | **13.4** |
| 256 | 97.1 ns | 450 ns | 103 ns | 8.51 ns | **4.63** |
| 1 000 | 364 ns | 692 ns | 360 ns | 16.5 ns | **1.90** |
| 10 000 | 3.80 us | 3.54 us | 3.59 us | 132 ns | 0.93 |
| 100 000 | 38.7 us | 31.7 us | 37.8 us | 1.67 us | 0.82 |
| 1 000 000 | 391 us | 327 us | 386 us | 30.4 us | 0.84 |
| 10 000 000 | 3.76 ms | 3.15 ms | 3.72 ms | 353 us | 0.84 |

**`scal`, f64, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.68 ns | 196 ns | 3.27 ns | 3.41 ns | **73.1** |
| 4 | 3.47 ns | 256 ns | 4.00 ns | 3.67 ns | **73.8** |
| 16 | 8.74 ns | 381 ns | 8.51 ns | 4.13 ns | **43.6** |
| 64 | 25.0 ns | 402 ns | 30.5 ns | 8.00 ns | **16.1** |
| 256 | 95.8 ns | 462 ns | 109 ns | 10.5 ns | **4.82** |
| 1 000 | 353 ns | 693 ns | 360 ns | 32.8 ns | **1.96** |
| 10 000 | 3.80 us | 3.56 us | 3.82 us | 356 ns | 0.94 |
| 100 000 | 41.3 us | 33.3 us | 39.2 us | 3.60 us | 0.81 |
| 1 000 000 | 414 us | 363 us | 405 us | 63.0 us | 0.88 |
| 10 000 000 | 3.94 ms | 3.20 ms | 3.82 ms | 1.06 ms | 0.81 |

**`mul`, f32, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.66 ns | 258 ns | 3.03 ns | - | **97.0** |
| 4 | 3.67 ns | 372 ns | 4.14 ns | - | **101** |
| 16 | 9.60 ns | 506 ns | 10.1 ns | - | **52.7** |
| 64 | 33.4 ns | 536 ns | 38.8 ns | - | **16.0** |
| 256 | 129 ns | 629 ns | 132 ns | - | **4.88** |
| 1 000 | 481 ns | 998 ns | 488 ns | - | **2.07** |
| 10 000 | 4.93 us | 5.51 us | 4.95 us | - | **1.12** |
| 100 000 | 58.8 us | 51.1 us | 49.3 us | - | 0.87 |
| 1 000 000 | 514 us | 540 us | 523 us | - | **1.05** |
| 10 000 000 | 6.17 ms | 4.96 ms | 5.45 ms | - | 0.80 |

**`mul`, f64, `colmajor`**

| n | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.64 ns | 263 ns | 3.10 ns | - | **99.6** |
| 4 | 3.62 ns | 363 ns | 3.97 ns | - | **100** |
| 16 | 8.80 ns | 533 ns | 9.99 ns | - | **60.6** |
| 64 | 36.2 ns | 552 ns | 37.4 ns | - | **15.2** |
| 256 | 120 ns | 642 ns | 130 ns | - | **5.35** |
| 1 000 | 456 ns | 987 ns | 474 ns | - | **2.16** |
| 10 000 | 4.88 us | 5.17 us | 4.93 us | - | **1.06** |
| 100 000 | 50.9 us | 52.1 us | 52.7 us | - | **1.02** |
| 1 000 000 | 547 us | 539 us | 552 us | - | 0.99 |
| 10 000 000 | 5.99 ms | 5.34 ms | 6.22 ms | - | 0.89 |

**`gemv`, f32, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 11.8 ns | 682 ns | 12.4 ns | 15.5 ns | **57.8** |
| 16 | 82.5 ns | 794 ns | 82.7 ns | 15.9 ns | **9.62** |
| 64 | 942 ns | 1.70 us | 944 ns | 89.4 ns | **1.80** |
| 288 | 24.7 us | 19.0 us | 24.9 us | 2.01 us | 0.77 |
| 1 000 | 410 us | 398 us | 404 us | 30.9 us | 0.97 |
| 2 000 | 1.64 ms | 1.56 ms | 1.58 ms | 115 us | 0.95 |

**`gemv`, f64, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 11.7 ns | 686 ns | 12.4 ns | 14.4 ns | **58.6** |
| 16 | 81.0 ns | 797 ns | 82.2 ns | 27.7 ns | **9.84** |
| 64 | 944 ns | 1.85 us | 958 ns | 171 ns | **1.96** |
| 288 | 34.4 us | 35.6 us | 35.1 us | 4.00 us | **1.03** |
| 1 000 | 437 us | 432 us | 436 us | 68.7 us | 0.99 |
| 2 000 | 1.66 ms | 1.59 ms | 1.60 ms | 258 us | 0.96 |

**`gemvNew`, f32, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 27.4 ns | 340 ns | 27.7 ns | 15.6 ns | **12.4** |
| 16 | 99.9 ns | 440 ns | 101 ns | 16.2 ns | **4.40** |
| 64 | 960 ns | 1.33 us | 959 ns | 87.8 ns | **1.39** |
| 288 | 24.3 us | 18.7 us | 24.3 us | 2.01 us | 0.77 |
| 1 000 | 404 us | 397 us | 396 us | 31.0 us | 0.98 |
| 2 000 | 1.61 ms | 1.56 ms | 1.56 ms | 115 us | 0.97 |

**`gemvNew`, f64, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 26.9 ns | 348 ns | 28.1 ns | 14.5 ns | **12.9** |
| 16 | 103 ns | 462 ns | 101 ns | 24.7 ns | **4.49** |
| 64 | 951 ns | 1.50 us | 953 ns | 237 ns | **1.58** |
| 288 | 33.8 us | 35.1 us | 33.3 us | 3.99 us | **1.04** |
| 1 000 | 431 us | 432 us | 432 us | 68.6 us | **1.00** |
| 2 000 | 1.63 ms | 1.57 ms | 1.57 ms | 272 us | 0.96 |

**`ger`, f32, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 62.5 ns | 169 ns | 62.1 ns | 15.3 ns | **2.71** |
| 16 | 413 ns | 287 ns | 331 ns | 96.8 ns | 0.69 |
| 64 | 5.96 us | 1.00 us | 1.04 us | 241 ns | 0.17 |
| 288 | 113 us | 16.5 us | 17.5 us | 3.10 us | 0.15 |
| 1 000 | 2.44 ms | 290 us | 309 us | 38.3 us | 0.12 |
| 2 000 | 11.2 ms | 1.34 ms | 1.15 ms | 135 us | 0.12 |

**`ger`, f64, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 49.7 ns | 155 ns | 54.5 ns | 15.5 ns | **3.12** |
| 16 | 406 ns | 315 ns | 347 ns | 51.9 ns | 0.78 |
| 64 | 5.77 us | 1.80 us | 1.81 us | 344 ns | 0.31 |
| 288 | 228 us | 34.0 us | 35.0 us | 5.69 us | 0.15 |
| 1 000 | 2.60 ms | 665 us | 756 us | 69.6 us | 0.26 |
| 2 000 | 19.6 ms | 2.26 ms | 2.17 ms | 308 us | 0.12 |

**`gemm`, f32, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 166 ns | 6.43 us | 149 ns | 20.8 ns | **38.8** |
| 16 | 3.96 us | 6.21 us | 3.97 us | 58.8 ns | **1.57** |
| 64 | 203 us | 28.4 us | 28.5 us | 1.65 us | 0.14 |
| 288 | 23.3 ms | 1.36 ms | 1.36 ms | 161 us | 0.059 |
| 1 000 | 1.17 s | 54.1 ms | 54.1 ms | 6.54 ms | 0.046 |
| 2 000 | 10.2 s | 390 ms | 393 ms | 51.9 ms | 0.038 |

**`gemm`, f64, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 131 ns | 6.05 us | 144 ns | 20.5 ns | **46.3** |
| 16 | 3.92 us | 6.56 us | 4.13 us | 69.2 ns | **1.67** |
| 64 | 225 us | 44.6 us | 44.8 us | 3.36 us | 0.20 |
| 288 | 28.9 ms | 2.81 ms | 3.08 ms | 389 us | 0.097 |
| 1 000 | 1.38 s | 113 ms | 119 ms | 15.1 ms | 0.082 |
| 2 000 | 12.7 s | 606 ms | 731 ms | 119 ms | 0.048 |

**`gemmNew`, f32, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 497 ns | 4.76 us | 467 ns | 29.7 ns | **9.58** |
| 16 | 4.42 us | 3.84 us | 4.55 us | 55.0 ns | 0.87 |
| 64 | 187 us | 18.9 us | 19.0 us | 1.68 us | 0.10 |
| 288 | 23.7 ms | 1.19 ms | 1.19 ms | 168 us | 0.050 |
| 1 000 | 1.16 s | 53.3 ms | 51.1 ms | 6.62 ms | 0.046 |
| 2 000 | 10.2 s | 379 ms | 381 ms | 52.3 ms | 0.037 |

**`gemmNew`, f64, `colmajor`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 484 ns | 4.47 us | 478 ns | 16.6 ns | **9.25** |
| 16 | 4.68 us | 4.30 us | 4.86 us | 71.9 ns | 0.92 |
| 64 | 217 us | 35.3 us | 33.9 us | 3.46 us | 0.16 |
| 288 | 30.4 ms | 2.47 ms | 2.77 ms | 396 us | 0.081 |
| 1 000 | 1.23 s | 116 ms | 116 ms | 15.2 ms | 0.095 |
| 2 000 | 11.8 s | 665 ms | 715 ms | 121 ms | 0.056 |

### Layout `batch`: a batch of 8 row-major matrices (the matrix products; a row is one call for the whole batch)

**`gemm`, f32, `batch`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 677 ns | 3.01 us | 731 ns | - | **4.44** |
| 16 | 21.8 us | 5.77 us | 21.9 us | - | 0.26 |
| 32 | 155 us | 13.0 us | 12.7 us | - | 0.084 |
| 64 | 1.40 ms | 88.9 us | 86.9 us | - | 0.064 |
| 128 | 16.5 ms | 678 us | 683 us | - | 0.041 |
| 256 | 141 ms | 4.77 ms | 4.79 ms | - | 0.034 |
| 512 | 1.22 s | 36.8 ms | 40.2 ms | - | 0.030 |

**`gemm`, f64, `batch`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 723 ns | 3.09 us | 697 ns | - | **4.27** |
| 16 | 21.9 us | 7.85 us | 21.9 us | - | 0.36 |
| 32 | 157 us | 25.7 us | 28.4 us | - | 0.16 |
| 64 | 1.39 ms | 175 us | 172 us | - | 0.13 |
| 128 | 18.9 ms | 1.38 ms | 1.38 ms | - | 0.073 |
| 256 | 143 ms | 10.3 ms | 10.8 ms | - | 0.072 |
| 512 | 4.35 s | 83.3 ms | 89.2 ms | - | 0.019 |

**`gemmNew`, f32, `batch`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 1.07 us | 1.82 us | 1.16 us | - | **1.71** |
| 16 | 22.7 us | 2.84 us | 2.82 us | - | 0.13 |
| 32 | 136 us | 10.6 us | 10.7 us | - | 0.078 |
| 64 | 1.34 ms | 79.5 us | 79.2 us | - | 0.059 |
| 128 | 16.5 ms | 623 us | 630 us | - | 0.038 |
| 256 | 138 ms | 4.58 ms | 4.63 ms | - | 0.033 |
| 512 | 1.25 s | 38.6 ms | 37.9 ms | - | 0.031 |

**`gemmNew`, f64, `batch`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 1.11 us | 1.88 us | 1.08 us | - | **1.69** |
| 16 | 23.1 us | 4.20 us | 4.50 us | - | 0.18 |
| 32 | 149 us | 23.1 us | 24.2 us | - | 0.16 |
| 64 | 1.34 ms | 157 us | 157 us | - | 0.12 |
| 128 | 18.9 ms | 1.28 ms | 1.27 ms | - | 0.068 |
| 256 | 145 ms | 9.88 ms | 10.2 ms | - | 0.068 |
| 512 | 4.24 s | 85.7 ms | 85.1 ms | - | 0.020 |

### Layout `batchcol`: a batch of 8 matrices, each stored column-major (the matrix products; a row is one call for the whole batch)

**`gemm`, f32, `batchcol`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 963 ns | 11.5 us | 897 ns | - | **11.9** |
| 16 | 25.7 us | 10.9 us | 26.0 us | - | 0.42 |
| 32 | 173 us | 32.6 us | 34.2 us | - | 0.19 |
| 64 | 1.16 ms | 125 us | 124 us | - | 0.11 |
| 128 | 12.9 ms | 892 us | 897 us | - | 0.069 |
| 256 | 115 ms | 5.77 ms | 5.98 ms | - | 0.050 |
| 512 | 1.26 s | 61.7 ms | 62.0 ms | - | 0.049 |

**`gemm`, f64, `batchcol`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 844 ns | 11.0 us | 832 ns | - | **13.0** |
| 16 | 25.8 us | 12.7 us | 25.8 us | - | 0.49 |
| 32 | 176 us | 45.5 us | 44.7 us | - | 0.26 |
| 64 | 1.14 ms | 199 us | 199 us | - | 0.17 |
| 128 | 15.0 ms | 1.56 ms | 1.69 ms | - | 0.10 |
| 256 | 126 ms | 11.2 ms | 12.0 ms | - | 0.088 |
| 512 | 3.78 s | 110 ms | 119 ms | - | 0.029 |

**`gemmNew`, f32, `batchcol`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 1.38 us | 9.45 us | 1.27 us | - | **6.85** |
| 16 | 26.8 us | 5.83 us | 27.0 us | - | 0.22 |
| 32 | 160 us | 18.8 us | 18.8 us | - | 0.12 |
| 64 | 1.07 ms | 78.2 us | 78.7 us | - | 0.073 |
| 128 | 12.1 ms | 574 us | 574 us | - | 0.047 |
| 256 | 112 ms | 4.22 ms | 4.19 ms | - | 0.038 |
| 512 | 1.25 s | 53.2 ms | 53.1 ms | - | 0.043 |

**`gemmNew`, f64, `batchcol`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 1.27 us | 9.01 us | 1.31 us | - | **7.12** |
| 16 | 27.3 us | 7.67 us | 27.4 us | - | 0.28 |
| 32 | 165 us | 30.4 us | 28.6 us | - | 0.18 |
| 64 | 1.04 ms | 149 us | 148 us | - | 0.14 |
| 128 | 14.2 ms | 1.11 ms | 1.21 ms | - | 0.078 |
| 256 | 122 ms | 9.55 ms | 9.67 ms | - | 0.079 |
| 512 | 3.69 s | 103 ms | 101 ms | - | 0.028 |

### Layout `batchj1`: a batch of 8 products `(n x n) (n x 1)`, row-major (narrower than a tile; a row is one call for the whole batch)

**`gemm`, f32, `batchj1`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 281 ns | 2.18 us | 258 ns | - | **7.74** |
| 16 | 1.67 us | 3.55 us | 1.63 us | - | **2.12** |
| 32 | 4.84 us | 7.86 us | 4.86 us | - | **1.62** |
| 64 | 17.2 us | 26.5 us | 16.0 us | - | **1.54** |
| 128 | 73.3 us | 119 us | 73.5 us | - | **1.62** |
| 256 | 324 us | 541 us | 313 us | - | **1.67** |
| 512 | 1.47 ms | 2.69 ms | 1.65 ms | - | **1.84** |

**`gemm`, f64, `batchj1`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 257 ns | 2.09 us | 271 ns | - | **8.12** |
| 16 | 1.57 us | 3.46 us | 1.63 us | - | **2.20** |
| 32 | 5.06 us | 7.91 us | 5.14 us | - | **1.56** |
| 64 | 16.9 us | 26.8 us | 16.9 us | - | **1.58** |
| 128 | 73.7 us | 118 us | 71.9 us | - | **1.60** |
| 256 | 341 us | 566 us | 325 us | - | **1.66** |
| 512 | 1.44 ms | 2.37 ms | 1.23 ms | - | **1.65** |

**`gemmNew`, f32, `batchj1`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 597 ns | 958 ns | 589 ns | - | **1.61** |
| 16 | 2.25 us | 2.36 us | 2.26 us | - | **1.05** |
| 32 | 5.62 us | 6.69 us | 5.42 us | - | **1.19** |
| 64 | 18.4 us | 24.4 us | 21.0 us | - | **1.32** |
| 128 | 74.8 us | 117 us | 77.3 us | - | **1.56** |
| 256 | 344 us | 541 us | 348 us | - | **1.57** |
| 512 | 1.47 ms | 2.79 ms | 1.52 ms | - | **1.89** |

**`gemmNew`, f64, `batchj1`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 613 ns | 899 ns | 601 ns | - | **1.47** |
| 16 | 2.19 us | 2.38 us | 2.27 us | - | **1.08** |
| 32 | 5.65 us | 6.76 us | 5.63 us | - | **1.20** |
| 64 | 18.5 us | 25.6 us | 20.8 us | - | **1.38** |
| 128 | 78.9 us | 116 us | 75.7 us | - | **1.47** |
| 256 | 348 us | 563 us | 347 us | - | **1.62** |
| 512 | 1.35 ms | 2.27 ms | 1.25 ms | - | **1.68** |

### Layout `batchj4`: a batch of 8 products `(n x n) (n x 4)`, row-major (narrower than a tile; a row is one call for the whole batch)

**`gemm`, f32, `batchj4`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 520 ns | 2.48 us | 535 ns | - | **4.77** |
| 16 | 4.56 us | 7.23 us | 5.16 us | - | **1.59** |
| 32 | 14.7 us | 20.8 us | 14.2 us | - | **1.42** |
| 64 | 65.2 us | 88.3 us | 54.6 us | - | **1.36** |
| 128 | 235 us | 380 us | 228 us | - | **1.62** |
| 256 | 1.04 ms | 1.73 ms | 980 us | - | **1.67** |
| 512 | 4.39 ms | 7.89 ms | 4.27 ms | - | **1.80** |

**`gemm`, f64, `batchj4`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 520 ns | 2.69 us | 634 ns | - | **5.16** |
| 16 | 4.14 us | 7.12 us | 5.17 us | - | **1.72** |
| 32 | 17.1 us | 25.6 us | 19.8 us | - | **1.50** |
| 64 | 53.2 us | 80.8 us | 52.0 us | - | **1.52** |
| 128 | 231 us | 385 us | 242 us | - | **1.66** |
| 256 | 1.04 ms | 1.72 ms | 979 us | - | **1.66** |
| 512 | 4.45 ms | 8.00 ms | 4.44 ms | - | **1.80** |

**`gemmNew`, f32, `batchj4`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 836 ns | 1.49 us | 835 ns | - | **1.78** |
| 16 | 5.00 us | 6.17 us | 4.87 us | - | **1.23** |
| 32 | 14.1 us | 19.8 us | 13.9 us | - | **1.40** |
| 64 | 61.0 us | 83.5 us | 52.2 us | - | **1.37** |
| 128 | 237 us | 367 us | 231 us | - | **1.55** |
| 256 | 1.08 ms | 1.68 ms | 1.05 ms | - | **1.55** |
| 512 | 4.39 ms | 7.82 ms | 4.34 ms | - | **1.78** |

**`gemmNew`, f64, `batchj4`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 867 ns | 1.63 us | 937 ns | - | **1.88** |
| 16 | 5.20 us | 5.84 us | 5.31 us | - | **1.12** |
| 32 | 16.9 us | 25.1 us | 18.7 us | - | **1.48** |
| 64 | 52.4 us | 79.4 us | 52.7 us | - | **1.52** |
| 128 | 230 us | 391 us | 237 us | - | **1.70** |
| 256 | 1.06 ms | 1.70 ms | 1.03 ms | - | **1.61** |
| 512 | 4.45 ms | 7.86 ms | 4.47 ms | - | **1.77** |

### Layout `batchi4`: a batch of 8 products `(4 x n) (n x n)`, row-major (fewer rows than a tile; a row is one call for the whole batch)

**`gemm`, f32, `batchi4`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 479 ns | 2.41 us | 523 ns | - | **5.04** |
| 16 | 4.31 us | 7.02 us | 4.20 us | - | **1.63** |
| 32 | 14.5 us | 21.0 us | 14.2 us | - | **1.45** |
| 64 | 51.6 us | 80.3 us | 50.1 us | - | **1.56** |
| 128 | 303 us | 409 us | 302 us | - | **1.35** |
| 256 | 1.52 ms | 1.93 ms | 1.42 ms | - | **1.27** |
| 512 | 6.95 ms | 9.06 ms | 6.94 ms | - | **1.30** |

**`gemm`, f64, `batchi4`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 520 ns | 2.54 us | 572 ns | - | **4.88** |
| 16 | 4.10 us | 6.96 us | 4.22 us | - | **1.70** |
| 32 | 14.9 us | 21.3 us | 14.5 us | - | **1.43** |
| 64 | 51.0 us | 87.4 us | 53.7 us | - | **1.71** |
| 128 | 361 us | 484 us | 372 us | - | **1.34** |
| 256 | 1.51 ms | 1.98 ms | 1.50 ms | - | **1.31** |
| 512 | 24.0 ms | 23.5 ms | 23.2 ms | - | 0.98 |

**`gemmNew`, f32, `batchi4`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 808 ns | 1.45 us | 832 ns | - | **1.79** |
| 16 | 4.62 us | 5.99 us | 4.54 us | - | **1.30** |
| 32 | 13.6 us | 19.9 us | 13.2 us | - | **1.46** |
| 64 | 49.9 us | 76.8 us | 48.4 us | - | **1.54** |
| 128 | 310 us | 407 us | 310 us | - | **1.31** |
| 256 | 1.49 ms | 1.92 ms | 1.44 ms | - | **1.29** |
| 512 | 7.16 ms | 9.04 ms | 6.97 ms | - | **1.26** |

**`gemmNew`, f64, `batchi4`**

| n (matrices n x n) | generic | compiled | auto | OpenBLAS | compiled / generic |
|---:|---:|---:|---:|---:|---:|
| 4 | 835 ns | 1.48 us | 864 ns | - | **1.77** |
| 16 | 4.53 us | 6.01 us | 4.68 us | - | **1.33** |
| 32 | 14.2 us | 19.5 us | 13.9 us | - | **1.37** |
| 64 | 50.8 us | 83.2 us | 50.9 us | - | **1.64** |
| 128 | 370 us | 463 us | 385 us | - | **1.25** |
| 256 | 1.51 ms | 2.00 ms | 1.52 ms | - | **1.32** |
| 512 | 23.8 ms | 23.1 ms | 23.9 ms | - | 0.97 |

<!-- END GENERATED TABLES -->

## The complex scalars: the dispatch against the generic loops

`lake exe hostComplexBench 3 all 100000 288`, commit `e0322929` (best of 3). The
native C of `dot`, `gemv`, `gemm` at `Complex64` is retired, so the baseline of both scalars is the generic loops
and the cutoffs of `Complex64` are those of `Complex32` (now the default tables `c32`, `c64`,
`Host.Tuning.complexCutoffs32`). `compiled`: every call launches a kernel; `loops`:
`instTensorRingOpsOfArrayType`, named; `instance`: what instance resolution finds (its code is the dispatch).

| method | scalar | `n` | compiled | loops | instance |
|---|---|---:|---:|---:|---:|
| `sum` | `Complex64` | 64 | 89.56 ns | 28.94 ns | 31.62 ns |
| `dot` | `Complex64` | 64 | 127.18 ns | 47.32 ns | 47.75 ns |
| `axpy` | `Complex64` | 64 | 215.56 ns | 41.93 ns | 42.74 ns |
| `axpySelf` | `Complex64` | 64 | 659.07 ns | 42.33 ns | 42.98 ns |
| `scal` | `Complex64` | 64 | 209.50 ns | 32.21 ns | 32.04 ns |
| `mul` | `Complex64` | 64 | 236.85 ns | 32.90 ns | 32.95 ns |
| `sum` | `Complex64` | 1000 | 417.23 ns | 368.21 ns | 364.88 ns |
| `dot` | `Complex64` | 1000 | 482.63 ns | 565.99 ns | 476.16 ns |
| `axpy` | `Complex64` | 1000 | 564.18 ns | 635.27 ns | 553.84 ns |
| `axpySelf` | `Complex64` | 1000 | 1.58 us | 641.00 ns | 642.19 ns |
| `scal` | `Complex64` | 1000 | 397.38 ns | 481.69 ns | 403.14 ns |
| `mul` | `Complex64` | 1000 | 577.69 ns | 474.92 ns | 573.80 ns |
| `sum` | `Complex64` | 100000 | 35.51 us | 35.77 us | 35.93 us |
| `dot` | `Complex64` | 100000 | 37.33 us | 56.06 us | 37.01 us |
| `axpy` | `Complex64` | 100000 | 36.60 us | 64.30 us | 36.33 us |
| `axpySelf` | `Complex64` | 100000 | 98.52 us | 64.33 us | 64.49 us |
| `scal` | `Complex64` | 100000 | 21.22 us | 48.52 us | 22.41 us |
| `mul` | `Complex64` | 100000 | 36.64 us | 48.41 us | 36.48 us |
| `gemv` | `Complex64` | 16 | 787.08 ns | 227.22 ns | 237.71 ns |
| `gemvNew` | `Complex64` | 16 | 398.00 ns | 272.19 ns | 402.01 ns |
| `ger` | `Complex64` | 16 | 1.26 us | 236.39 ns | 240.95 ns |
| `gemm` | `Complex64` | 16 | 2.55 us | 3.63 us | 2.51 us |
| `gemmNew` | `Complex64` | 16 | 1.67 us | 5.85 us | 1.65 us |
| `gemv` | `Complex64` | 64 | 1.69 us | 2.57 us | 1.73 us |
| `gemvNew` | `Complex64` | 64 | 1.29 us | 2.59 us | 1.29 us |
| `ger` | `Complex64` | 64 | 7.77 us | 2.91 us | 2.93 us |
| `gemm` | `Complex64` | 64 | 57.39 us | 183.31 us | 51.40 us |
| `gemmNew` | `Complex64` | 64 | 48.11 us | 315.77 us | 42.47 us |
| `gemv` | `Complex64` | 288 | 18.81 us | 50.18 us | 18.82 us |
| `gemvNew` | `Complex64` | 288 | 18.32 us | 49.39 us | 18.35 us |
| `ger` | `Complex64` | 288 | 143.01 us | 55.69 us | 56.20 us |
| `gemm` | `Complex64` | 288 | 4.34 ms | 16.85 ms | 3.87 ms |
| `gemmNew` | `Complex64` | 288 | 3.70 ms | 26.71 ms | 3.81 ms |

* From the cutoffs on the instance is the compiled kernel: `gemm` at `n = 64` 51 us against 183 us, at `n = 288`
  3.9 ms against 16.9 ms; `gemv` at `n = 288` 18.8 us against 50 us; `dot`, `axpy`, `scal` at `n = 10^5` 1.5 to 2.2
  times faster.
* **One row where the cutoff of `Complex32` is too low for `Complex64`**: `mul` at `n = 1000` (574 ns against
  475 ns by the loops; the cutoff is 512, and the compiled kernel wins from some size below `10^5`: 36.5 us
  against 48.4 us). The row `gemvNew` at `n = 16` (402 ns against 272 ns) is below the cutoff (256 entries
  against 2048), so both columns ran the same loop there: noise of the measurement.
* The native C that was retired, for comparison (an earlier run): `gemm` at `n = 64` 80 us (now 51 us by strips), `gemv` at `n = 288` 24.7 us (now 18.8 us),
  `dot` at `n = 1000` 0.79 us (now 0.48 us); below the cutoffs the native C was faster than the loops that run
  now (`gemm 16 x 16 x 16`: 1.7 us native, 2.5 us now; `gemv 64 x 64`: 1.3 us native, 1.7 us now).

## The real action on `Complex64` tensors: the C retired

The owner decided to drop the C entirely ("for n=4 you are supposed to use SmallTensor anyway"): the real action
now runs `Complex64.realScalCode`, `realAxpyCode` (NumLean's loop below 20, 16 complex elements, the compiled kernels
`scalFlatS`, `axpyFlatS` on the flat storage from there on; `@[csimp]` in `Kernel/Host/Code.lean`, the dispatch in `Kernel/Host/RealAction.lean`) and
`realInner` NumLean's four-lane loop; `c/`, `libNumLeanNative` and its lakefile blocks are deleted.
`Tests/Interface/Complex64RealActionBench.lean` (`lake exe hostRealActionBench`, `taskset -c 7`, best of 60, the
binaries before and after run alternately twice on a loaded machine; ranges over the runs), through
`Complex64.realScal`, `realAxpy`, `realInner` (the first column of the program):

| operation | `n` | before (C) | after | after / before |
|---|---:|---:|---:|---:|
| `scal` | 16 | 5.4–5.6 ns | 6.5 ns | 1.17–1.20 |
| `axpy` | 16 | 6.8–7.1 ns | 8.1 ns | 1.15–1.19 |
| `inner` | 16 | 4.0 ns | 4.2 ns | 1.04 |
| `scal` | 64 | 22.9 ns | 10.4 ns | 0.46 |
| `axpy` | 64 | 25.4 ns | 13.7 ns | 0.54 |
| `inner` | 64 | 15.1 ns | 15.1 ns | 1.00 |
| `scal` | 1024 | 387–389 ns | 77.6 ns | 0.20 |
| `axpy` | 1024 | 391–395 ns | 110 ns | 0.28 |
| `inner` | 1024 | 241–243 ns | 243 ns | 1.00 |
| `scal` | 65536 | 25.2–25.7 us | 7.4 us | 0.29 |
| `axpy` | 65536 | 27.5–27.6 us | 15.4–15.9 us | 0.56–0.58 |
| `inner` | 65536 | 15.5–15.6 us | 15.6–16.5 us | 1.00–1.06 |
| `scal` | 10^6 | 429 us | 156–164 us | 0.37 |
| `axpy` | 10^6 | 466–679 us | 260–262 us | 0.39–0.56 |
| `inner` | 10^6 | 233–255 us | 233 us | 0.91–1.00 |

The thresholds stay where the kernel overtakes the loop (after binary, columns kernel / loop): `scal` at 16
6.05 / 5.85 ns, at 20 6.5 / 7.0–7.5 ns; `axpy` at 12 7.6 / 6.4 ns, at 16 7.95 / 8.45 ns.

## The integers of the C: 64 bits

The time of a call with the C text that has 32-bit integers divided by the time with the text that has 64-bit
integers (launches on the operands, both precisions; the two texts are the same kernel):

| | `n = 64` | `n = 1000` | `n = 10^5` |
|---|---:|---:|---:|
| `sum`, contiguous | 1.7 | 6.2 to 6.5 | 10.8 to 11.1 |
| `dot`, contiguous | 1.5 | 3.8 to 4.0 | 2.7 to 5.6 |
| `axpy`, `axpySelf`, `scal`, `mul`, contiguous | 1.00 to 1.06 | 1.01 to 1.03 | 0.99 to 1.11 |
| `axpy`, `axpySelf`, `scal`, `mul`, strided | 1.05 to 1.13 | 1.05 to 1.21 | 0.99 to 1.21 |
| `sum`, `dot`, strided | 0.88 to 1.03 | 0.63 to 0.87 | 0.60 to 0.86 |
| `ger`, `gemvNew` | 0.93 to 1.16 | 0.92 to 1.13 | |

So **the text with 64-bit integers is the default of the host** (`Host.Compiled.runAt`, `runInPlace`:
`Verdict.to64`; the launches on the operands). The only rows where 32-bit integers win are the strided sums and
dot products, which the dispatch sends to the generic loop. The cause is in the lowering (`Kernel/Codegen/`, not
changed here): the 32-bit text computes an index with the wrap of the semantics,
`(int32_t)((uint32_t)a + (uint32_t)b)`, and the C compiler cannot see that `x[off + e]` for consecutive `e` are
consecutive memory. What the lowering should emit instead: when the launch runs without bounds tests (the copy
under the flag `all_in`, for which `Kernel.launchInBounds` has proved every index of a load or a store inside its
buffer, so no index expression of that copy wraps), the index arithmetic as plain signed arithmetic in `ptrdiff_t`
(`(ptrdiff_t)a + (ptrdiff_t)b`, no cast back to 32 bits between the operations), and the wrapping form only in
the copy with bounds tests.

## The dispatch

The default tables of the host (`Host.Tuning.Table.ofThresholds one strided many`, `NumLean/Kernel/Host/Tuning.lean`),
read by `Host.Choice.ofTable` (`Host/Dispatch.lean`). The size is compared first: below
the threshold `one` of the method the generic loop runs and the layout is not looked at (the cost of the decision
at `n = 4` is within the noise of the measurement: 0 to 0.4 ns). From it on the layout is classified by a walk
over its strides:

| method | `one` (f32 and f64) | measured break-even, contiguous | what runs the compiled kernel from `one` on | other layouts |
|---|---:|---:|---|---|
| `sum` | 320 | 140 | consecutive memory, one axis | several axes of consecutive memory: from 4 000; else generic |
| `dot` | 384 | 160 to 170 | consecutive memory, one axis | several axes of consecutive memory: from 7 000; else generic |
| `axpy` | 128 | 52 to 62 | consecutive memory, one axis | strided, one axis: from 512; several axes of consecutive memory: from 2 000; else generic |
| `axpySelf` | 128 | 55 to 61 | as `axpy` | as `axpy` |
| `scal` | 160 | 65 | as `axpy` | strided, one axis: from 384; else as `axpy` |
| `mul` | 256 | 86 to 100 | consecutive memory, one axis | several axes of consecutive memory: from 2 000; else generic |
| `gemv` | 10 000 (`rows * cols`) | 4 000 to 4 700 | a matrix and a vector of consecutive memory | other matrices: from 150 000; a matrix stored by columns with at least 32 rows: from 256 (`gemvByCols`), and rows of at least 384 consecutive entries (the floor of `dot`): always (section "A matrix of few long rows"); not a matrix: generic unless consecutive memory |
| `gemvNew` | 5 000 | 1 800 to 2 300 | as `gemv` | as `gemv` |
| `ger` | 256 | 82 to 94 | a matrix through any layout | not a matrix: generic |
| `gemm` | 6 000 (`i * j * k`, of one matrix of a batch) | 2 600 to 2 800 | operands row-major from position 0, with a batch or not | other layouts: from 16 000 (break-even 8 000 to 10 000, strided and column-major) |
| `gemmNew` | 1 000 | 280 to 310 | as `gemm` | other layouts: from 8 000 (break-even 2 000 to 4 000) |

The thresholds are about twice the break-even work (the margin: a measurement of other sizes, another CPU). In
the run of the generated section `auto` is never more than 1.16 times the generic loop (three measurements above
1.1, all memory-bound and inside the noise of the run: the two branches of two of them are the same code), and
it leaves a gain of the compiled kernel unused in the rows of the table "Where `auto` is not the faster of the
two" (strided `scal` between 256 and 384 entries; a strided `sum` at `Float32`, which the compiled kernel wins
by 1.5 from `10^5` on and loses below).

## Where the compiled kernel is still slower than the generic loop above the thresholds

The dispatch sends these to the generic loop; they are what a kernel is still missing for.

* **`sum` and `dot` through a strided layout of one axis**: 1.3 to 2.2 times slower (`Float64`); the general loop
  of the chunk kernels reads `x[off + e * stride]` and is not vectorised (with 32-bit integers it is 15 to 40 %
  faster than with 64-bit ones, still slower than the generic loop for `dot`).
* **`sum`, `dot` over a shape of several axes that is not consecutive memory** (column-major): 2.7 times slower;
  the chunk kernels compute the position of an entry from its row-major number by a division per axis.
* **`axpy`, `axpySelf`, `scal`, `mul` over such a shape**: slower below `10^4` entries (the launch normalises
  the axes: lists, about 0.3 to 0.5 us) and equal above.
* **`gemv` of a matrix that is not consecutive memory** at `Float64`: parity (0.98 to 1.02); the general loop of
  the matrix kernel is scalar.
* **`gemm` with a batch of matrices smaller than a tile** (`Host.GemmCodes.pick` has none): the entry-by-entry
  kernel `gemmBatch` is 1.4 to 1.9 times slower than the generic loop (layouts `batchj1`, `batchj4`, `batchi4`,
  `Float64`, `n` = 16 to 256), so the dispatch runs the generic loop for such a batch whatever its work
  (`Host.mulSmall`, 2026-12-08). A batch with room for a tile runs the tiles over the whole batch
  (`Host.gemmNewByTiles`).

Against OpenBLAS (one thread): level or ahead from `n = 10^5` for the vector operations and from `n = 1000` for
the matrix operations (`gemm` at `n = 1000`: 13.5 ms against 15.5 ms; `ger`: 81 us against 81 us); behind at
small and middle sizes, where a call of OpenBLAS costs 3 to 20 ns and a launch 15 to 40 ns (vectors) or 0.25 to
0.7 us (`gemv`, `gemm`, whose launches still read tuples: two to four launches per call).

## The ordered scatter-add, `copySlice` and the maps of trees (2026-11-22, branch `kp-iface`)

One thread, best of 3; NumLean's loop is the generic instance (`ArrayType.tensorScatterAdd`, `ArrayType.copySlice`,
`Buffer.mapInPlace`). Every result was compared bit for bit with NumLean's loop (all equal). The programs:
`lake exe hostScatterAddBench`, `hostCopyBench`, `hostMapBench` (`Benchmarks/Kernel/Host/`).

**`TensorScatterAddOps`** (`Host.scatterAddAuto` with the threshold `0`: the launch of `scatterRedN` wherever its
plan applies), `a x b` row-major source, times per call (f32; f64 within 10 %):

| pattern | `a x b` | launch | NumLean | NumLean / launch |
|---|---:|---:|---:|---:|
| `rowSums` `dst[i] += src[i, j]` | 10 x 10 | 646 ns | 479 ns | 0.74 |
| | 100 x 10 | 796 ns | 4.33 us | 5.4 |
| | 100 x 100 | 2.44 us | 24.5 us | 10.1 |
| | 1000 x 100 | 18.2 us | 243 us | 13.4 |
| | 1000 x 1000 | 341 us | 2.21 ms | 6.5 |
| | 3000 x 3000 | 3.18 ms | 19.6 ms | 6.2 |
| `colSums` `dst[j] += src[i, j]` | 100 x 10 | 823 ns | 3.60 us | 4.4 |
| | 100 x 100 | 2.43 us | 6.04 us | 2.5 |
| | 1000 x 100 | 35.6 us | 60.4 us | 1.7 |
| | 1000 x 1000 | 371 us | 433 us | 1.17 |
| | 3000 x 3000 | 4.11 ms | 3.58 ms | 0.87 |
| `colSums`, column-major source | 3000 x 3000 | 3.21 ms | 6.68 ms | 2.1 |
| `total` `dst[0] += src[i, j]` | 100 x 100 | 4.20 us | 24.5 us | 5.8 |
| | 3000 x 3000 | 3.29 ms | 19.8 ms | 6.0 |
| `inject` `dst[i, j] += src[i, j]` | 100 x 100 | 8.05 us | 6.39 us | 0.79 |
| | 1000 x 1000 | 741 us | 429 us | 0.58 |

So the dispatch (`Host.serves`) runs the launch when a destination receives at least two contributions, from 256
indices on, except for a source of `2^21` entries or more read across the cache (the axis of the contributions is
not the innermost of the source); an injective destination always runs NumLean's loop (its load-add-store per index
is faster than a launch whose loop runs once per work item). A launch costs about 0.6 us (the normalisation of the
axes, the tuples, the test).

**Complex scalars** (`Host.Cx.scatterAddAuto`: the real launch on the real, then on the imaginary parts; it reads the
source twice, so the dispatch takes it only when the contributions are the innermost axis of the source,
`Host.redInner`), `Complex64`, through `Host.Cx.tensorScatterAddOpsAuto64`:

| pattern | `a x b` | dispatch | NumLean | NumLean / dispatch |
|---|---:|---:|---:|---:|
| `rowSums` | 10 x 10 | 77.5 ns | 82.5 ns | 1.06 (NumLean's loop) |
| | 100 x 100 | 5.28 us | 17.6 us | 3.3 |
| | 1000 x 100 | 36.9 us | 176 us | 4.8 |
| | 1000 x 1000 | 667 us | 2.09 ms | 3.1 |
| `colSums` | 1000 x 1000 | 483 us | 484 us | 1.00 (NumLean's loop) |

**The cost of a call below the thresholds.** The dispatches are `@[inline]`, so that their branch to NumLean's loop is
compiled at the scalar (a `@[specialize]` dispatch was not specialised through the structure of the instance, and its
loop ran on the dictionary of `ArrayType`: 490 ns for 100 indices against 68 ns). Through the structures directly the
dispatch costs what NumLean's loop costs (67 ns for 100 indices). `Tensor.scatterAdd` (`Tensor/Indirect.lean`) is not
specialised: through it a call of 100 indices costs about 490 ns whichever instance, the generic one included.

**`TensorType.copySlice`** (`Host.Ops.copySliceC`: one launch of `updN .set`), `a x b`:

| pattern | entries | launch (f32) | NumLean (f32) | NumLean / launch f32 | f64 |
|---|---:|---:|---:|---:|---:|
| transpose (column-major into row-major) | 100 | 497 ns | 411 ns | 0.83 | 0.75 |
| | 900 | 637 ns | 1.21 us | 1.90 | 1.77 |
| | 10^4 | 1.80 us | 5.41 us | 3.0 | 2.9 |
| | 9·10^4 | 10.8 us | 34.6 us | 3.2 | 2.7 |
| | 10^6 | 395 us | 465 us | 1.18 | 1.15 |
| | 9·10^6 | 6.35 ms | 7.14 ms | 1.12 | 1.12 |
| block of a larger matrix | 10^4 | 955 ns | 5.37 us | 5.6 | 3.8 |
| | 9·10^4 | 4.68 us | 36.0 us | 7.7 | 3.8 |
| | 10^6 | 59.2 us | 255 us | 4.3 | 2.5 |
| strided vector into a contiguous one | 10^4 | 2.10 us | 1.87 us | 0.89 | 1.20 |
| | 10^6 | 186 us | 187 us | 1.00 | 1.04 |
| both contiguous (NumLean: one `memcpy`) | 10^4 | 729 ns | 330 ns | 0.45 | 0.58 |
| | 10^6 | 61.6 us | 58.1 us | 0.94 | 0.97 |

So `Host.copySliceAuto` runs the launch from 512 entries on when the normalised axes of the two layouts are two or
more (transposes, blocks), and NumLean's loop for one axis (a `memcpy`, or a strided walk that is as fast).

**Maps by the kernel of their tree** (`Host.mapK`, `Host.zipK` of a tree compiled by `@[kernel_extern]`) against
`TensorKernelOps.tensorMap` of the instance of `Buffer` (`Buffer.mapInPlace` of the Lean function), whole tensors:

| map | entries | kernel f32 | NumLean f32 | NumLean / kernel f32 | f64 |
|---|---:|---:|---:|---:|---:|
| `x ↦ 2.5 x + 1` | 16 | 148 ns | 6.4 ns | 0.04 | 0.04 |
| | 256 | 154 ns | 109 ns | 0.70 | 0.64 |
| | 1000 | 160 ns | 455 ns | 2.8 | 2.1 |
| | 10^4 | 378 ns | 4.51 us | 11.9 | 4.9 |
| | 10^5 | 2.78 us | 36.1 us | 13.0 | 6.3 |
| | 10^6 | 32.2 us | 379 us | 11.8 | 4.7 |
| | 10^7 | 1.68 ms | 3.81 ms | 2.3 | 0.78 |
| `x ↦ exp x` | 10^4 | 23.6 us | 25.3 us | 1.07 | 1.06 |
| | 10^7 | 22.9 ms | 21.8 ms | 0.95 | 0.90 |
| `(x, y) ↦ x y + x` | 10^4 | 970 ns | 2.30 us | 2.4 | 2.5 |
| | 10^6 | 64.7 us | 242 us | 3.7 | 2.0 |
| | 10^7 | 2.95 ms | 4.02 ms | 1.36 | 0.77 |

`TensorKernelOps`, `mapK` and the trees are gone since December 2026: the last section of this note has the maps that replaced them.

## Element-wise maps through `Tensor.map`, constant fills, fresh outputs (2026-11-22, branch `maps`)

AMD Ryzen 9 9950X3D, one core (`taskset -c 5`), load 5 to 10 (other agents running), best of 5.

**`Tensor.map` with the code of `map_code`** (`lake build hostMapBench`; the compiled member at every size with a
tuning file whose floors `map`, `zip` are `0`) against NumLean's loop (`MapCode₁.none`: `Buffer.mapInPlace` of the
Lean function). Every result bit for bit equal. `aff` = `v * 2.5 + 1`, `poly` = `((v/2 - 1) v + 2) v / (v² + 1)`,
`zip` = `u v + u`.

| map | n | compiled `f64` | loop `f64` | compiled `f32` | loop `f32` |
|---|---:|---:|---:|---:|---:|
| aff | 256 | 489 ns | 73 ns | 471 ns | 68 ns |
| aff | 4096 | 672 ns | 811 ns | 578 ns | 797 ns |
| aff | 10^5 | 6.8 us | 19.4 us | 3.2 us | 19.3 us |
| aff | 10^6 | 77 us | 196 us | 36 us | 194 us |
| poly | 4096 | 1.5 us | 3.0 us | 1.1 us | 2.3 us |
| poly | 10^6 | 193 us | 740 us | 77 us | 558 us |
| exp | 10^6 | 2.83 ms | 3.00 ms | 2.54 ms | 2.69 ms |
| zip | 4096 | 1.31 us | 0.95 us | 0.97 us | 0.93 us |
| zip | 10^5 | 14.9 us | 24.3 us | 7.7 us | 41.0 us |
| zip | 10^6 | 131 us | 269 us | 78 us | 240 us |
| aff | 10^7 | 3.87 ms | 2.66 ms | 0.72 ms | 1.94 ms |

The fixed cost of the compiled launch is about 450 ns (the general launch `Host.Compiled.runInPlace`: the test of
the plan, the tuple of the parameters); the crossover is about 4096 entries for a map and for a zip (the default
floors of the keys `map`, `zip`). Maps bound by `exp` gain little (the same libm). `f64` at `10^7` (80 MB, beyond the
cache) is slower compiled; not investigated (the earlier analysis on `kp-map` called it an artefact of the
benchmark). A launch on the operands (`X.launchIn64`, the straight-line test, about 50 ns) would move the crossover
down. (`map_code` and these floors are gone: see the last section.)

**The map-reductions** (`mapSum`, `mapMax`) against the same left fold compiled as one work item (`Tensor.ofFnK`):
`sum exp(v - m)` and `sum v²` equal (3.9 ms and 0.37 ms at `10^6`: the sequential sum is the bound), `max v²` 7.3
times faster compiled (2.01 ms against 0.28 ms at `10^6`, same bits): NumLean's loop of `ROps.max` is slow, not the
fold. Not done: a compiled `mapMax` of the host (it would be a kernel with a loop over the layout, as `ofFnK` makes).

**Constant fills** (`lake build hostFillBench`, `Float64`): `Tensor.replicate 0` is one `memset` from 256 entries
on (`Buffer.zeroEncoded`), another constant block copies (`Buffer.replicateBlocks`); before, a loop of one store
per entry.

| m | `replicate 0` | `replicate 1.5` | the loop (before) |
|---:|---:|---:|---:|
| 256 | 66 ns | 91 ns | 81 ns |
| 4096 | 151 ns | 376 ns | 780 ns |
| 65536 | 1.9 us | 4.4 us | 12.2 us |
| 10^6 | 107 us | 84 us | 184 us |

So the fresh output of `gemmNew` at `n = 64` (4096 entries, `Host.Compiled.zeroT`) costs about 0.15 us instead of
0.8 to 1.2 us. The per-element launches (`ElemKernel.runFlatHost`, the entries of the matrix product without room
for a tile, the gathers, `runHost`) run on memory that is not initialised (`Host.Code.runNew`).

## Complex maps and the folds of the maximum (branch `cmaps`, 2026-11-23)

Ryzen 9 9950X3D, one thread (`taskset -c 5`), best of 3. Every row bit for bit equal to NumLean's loop.

**`Tensor.cmap`, `czipWith` with the code compiled at the call site** (`Benchmarks/Kernel/Host/ComplexMapBench.lean`,
floor `0` for the measurement): time per call, compiled / NumLean's loop.

| map | 16 | 256 | 4096 | 10^5 | 10^6 |
|---|---|---|---|---|---|
| `a z + z` (c64) | 390 ns / 12 ns | 500 ns / 141 ns | 1.91 / 2.11 µs | 38 / 54 µs | 413 / 541 µs |
| `(z z - z̄) / (z + z z)` (c64) | 331 ns / 26 ns | 670 / 414 ns | 5.85 / 6.55 µs | 136 / 160 µs | 1.39 / 1.64 ms |
| `make (cabs z) (exp (im z))` (c64) | 350 / 118 ns | 1.11 / 1.61 µs | 13.2 / 26.1 µs | 323 / 687 µs | 3.65 / 10.24 ms |
| zip `u v + u` (c64) | 454 / 12 ns | 593 / 187 ns | 2.05 / 2.18 µs | 46 / 58 µs | 508 / 588 µs |
| `a z + z` (c32) | 398 / 16 ns | 499 / 202 ns | 1.95 / 3.08 µs | 38 / 75 µs | 398 / 774 µs |

A compiled call costs about `0.35` µs; the floors of the keys `map`, `zip` of the tables `c32`, `c64` are `4096`.

**`maxEntry`, `minEntry`** (`Benchmarks/Kernel/Host/MapBench.lean`): NumLean's loop of `ROps.max` against the
compiled fold of the library (`Kernel/Host/MapMax.lean`), `Float64`:

| n | 64 | 256 | 1000 | 10^5 | 10^6 |
|---|---|---|---|---|---|
| `maxEntry` loop / compiled | 110 / 438 ns | 492 / 483 ns | 1.98 / 0.70 µs | 199 / 23 µs | 2.01 ms / 230 µs |
| `minEntry` loop / compiled | 111 / 461 ns | 493 / 518 ns | 1.98 / 0.74 µs | 199 / 29 µs | 2.01 ms / 279 µs |

The floor of the key `mapMax` is `512`. `Float32` is the same. `mapSum` stays NumLean's loop: the compiled fold of
one work item is not faster (the sequential sum is the bound).

## The matrix product on several threads (stage 1, branch `par`, 2026-11-24)

`lake exe hostParBench 5` (`Benchmarks/Kernel/Host/ParBench.lean`): GFLOP/s of one product `n x n x n`, the best of
5 loops, a fresh output per call; `c` the tiles reading `B` (`Host.Ops.tiledC`), `p` the tiles on packed panels
(`tiledCP`, the panels with the same team), `auto` the dispatch of the instance (`tiledAuto`: the floor of the
schedule `gemm fast`, `2097152` multiply-adds, and `gemmPack` of the table). AMD Ryzen 9 9950X3D, `NUMLEAN_THREADS`
unset (16 threads), load average below 1 at the start; the team `32` with `NUMLEAN_THREADS=32`.

| prec | n | c, team 1 | c, 2 | c, 4 | c, 8 | c, 16 | c, 32 | p, 16 | auto, default table | auto, tuned table |
|---|---|---|---|---|---|---|---|---|---|---|
| f32 | 64 | 178 | 103 | 113 | 122 | 129 | | 35 | 177 | 179 |
| f32 | 100 | 206 | 232 | 221 | 244 | 273 | | 92 | 203 | 207 |
| f32 | 128 | 266 | 351 | 383 | 421 | 507 | | 166 | 448 | 464 |
| f32 | 160 | 266 | 418 | 588 | 621 | 729 | | 259 | 712 | 739 |
| f32 | 200 | 272 | 471 | 718 | 787 | 1008 | | 368 | 417 | 1031 |
| f32 | 288 | 328 | 605 | 836 | 1429 | 1703 | 1762 | 690 | 703 | 1725 |
| f32 | 512 | 305 | 594 | 1107 | 1738 | 2391 | 2701 | 1167 | 1132 | 2304 |
| f32 | 1000 | 332 | 636 | 1244 | 2090 | 3318 | 3254 | 2072 | 2021 | 3328 |
| f32 | 2000 | 330 | 647 | 1229 | 2328 | 3729 | 3627 | 3409 | 3436 | 3472 |
| f64 | 64 | 125 | 79 | 93 | 98 | 94 | | 25 | 125 | 123 |
| f64 | 128 | 140 | 215 | 300 | 281 | 347 | | 121 | 348 | 353 |
| f64 | 288 | 158 | 307 | 533 | 754 | 914 | 945 | 376 | 390 | 936 |
| f64 | 512 | 139 | 252 | 482 | 786 | 1157 | 882 | 622 | 640 | 617 |
| f64 | 1000 | 159 | 305 | 562 | 1048 | 1492 | 1574 | 1245 | 1223 | 1222 |
| f64 | 2000 | 130 | 259 | 525 | 994 | 1651 | 1584 | 1533 | 1581 | 1110–1298 |

* **Against the prototype** (`par/out/c1_gemm.txt` of the investigation, the same tiles extracted into C): f32 `c`
  n=1000 3052/3529 (16/32 threads, median), n=2000 3139/3574; f64 `p` n=1000 1230/1443, n=2000 1366/1478. The
  library reaches them (the tuned table of this machine reads `B` in place at `Float32`, packs at `Float64` from
  `512^3`, as the prototype's `a`).
* **The packed tiles do not scale like the others**: at 16 threads `p` is 1.5 to 2.5 times slower than `c` from
  `n = 200` to `1000` (at one thread they are equal). With the default table (`gemmPack` from `161^3`) the dispatch
  packs there, so between `n ≈ 200` and `1000` it gets half to two thirds of the unpacked speed (still 1.5 to 6
  times the single thread). The threshold of the packing per thread count is for the tuner (stage 3).
* **Below the floor** nothing changed: `hostTableBench` `gemmNew` auto at `n = 64` 3.03 against 3.12 µs (`Float32`)
  and 4.30 against 4.40 µs (`Float64`) before and after (+2 to 3 %: the body of a parallel kernel is a function of
  its own and reads its arguments from the context array), `n ≤ 16` within 1 %.
* **Teams**: 16 threads (the physical cores) beat or equal 32 at every size but f32 `c` 288 and 512; the default
  team is `cores`.
* **The build**: the C of `Kernel/Host/Lib/GemmTile.lean` (the only module with parallel kernels) 44.1 → 46.0 MB,
  its compilation 47.5 → 50.6 s, its object 9.76 → 10.32 MB; `libNumLean_NumLean.so` 76.5 → 78.1 MB. The texts of the
  other kernels are unchanged (`Tests/Kernel/Codegen/Text.lean`).
* **Tasks that each run products at once** (`hostParBench nest=1`: `k` dedicated tasks, 8 products `512^3` at
  `Float32` each, the team of the table against the calling thread alone; multiply-adds of all tasks per second):
  1 task 1646 against 231 GFLOP/s, 8 tasks 2299 against 1698, 32 tasks 3229 against 2859. The budget of the pool
  keeps concurrent launches from oversubscribing the cores: the parallel launches are never slower than the serial
  ones per task, and no launch waits on another (no deadlock, `Tests/Kernel/Host/Par.lean`).

## The matrix product on several threads (stage 3, branch `parallel-host`, 2026-11-26)

AMD Ryzen 9 9950X3D, `NUMLEAN_THREADS` unset (16 threads); `hostParBench 5`, unpinned, the load average of other
processes below 1.5 at the start of every campaign (a run of 16 threads raises the load average itself). Raw outputs
of the campaigns: the scratchpad of the stage (not kept); the data of the machine:
`Benchmarks/Tuning/machines/AMD_Ryzen_9_9950X3D_16-Core_Processor/` (`par-*.txt`, `findings.md`).

* **The regimes of the product** (`Host.TileCodes.parallel`; `gemmPackPar`, `gemmRowBlockPar`): the dispatch
  (`auto`, the default table) in GFLOP/s, stage 1 → the regimes → the regimes and the fresh outputs:

  | prec | n | stage 1 | regimes | + fresh outputs |
  |---|---|---|---|---|
  | f32 | 128 | 461 | 477 | 606 |
  | f32 | 200 | 424 | 1023 | 1192 |
  | f32 | 288 | 690 | 1740 | 2095 |
  | f32 | 512 | 1105 | 2285 | 3046 |
  | f32 | 1000 | 1956 | 3063 | 3347 |
  | f32 | 2000 | 2990 | 3492 | 3412 |
  | f64 | 128 | 341 | 357 | 406 |
  | f64 | 200 | 249 | 623 | 752 |
  | f64 | 288 | 379 | 883 | 1325 |
  | f64 | 512 | 613 | 906 | 1096 |
  | f64 | 1000 | 1232 | 1505 | 1592 |
  | f64 | 2000 | 1284 | 1413 | 1550 |

  Stage 1 packed from `161^3` in every regime, and packed panels scale worse than `B` read in place while `B` fits
  the cache; the parallel regime now packs from a footprint of `B` of one L3 domain (the smaller one, 32 MiB here:
  `f32` from `n ≈ 2900`, `f64` from `n ≈ 2050`).
* **Fresh outputs without a fill** (`Host.Code.runNew` for `tiledC`, `tiledCP`, `packB`): time with / without the
  fill, `hostParBench variant=c,p` (unpinned, best of two rounds): on one thread 0.88-0.95 below `n = 64` (the
  fill of a small product is a tenth of it; within the noise in a pinned repeat), 0.97-1.00 above; on 16 threads `c` 0.70-0.90 from `n = 100` to `1000` (`f32 512`: 129 → 91 µs),
  `p` 0.59-0.86 (the panels were filled too).
* **The serial path of a parallel kernel without the context** (the driver printing the serial text of the kernel
  for the team word `1`): **rejected**. Below the floor it gained 1.3 % at `n = 64` (`f32` 3.07 → 3.03 µs, `f64` 4.42 →
  4.36 µs, `hostParBench variant=c team=1`, pinned, three rounds) and nothing measurable elsewhere (`n = 16 ... 96`),
  for twice the C of `Kernel/Host/Lib/GemmTile.lean` (46.0 → 94.5 MB), its compilation 51.1 → 95.1 s (2.7 GB of
  memory for clang) and its object 10.3 → 15.7 MB. **Below the floor at the tip** (`hostTableBench` `gemmNew` auto,
  pinned to core 3, best of 3 runs of 9, before stage 1 / stage 1 / stage 3): `n = 64` `f32` 3.23 / 3.30 / 3.24 µs,
  `f64` 4.61 / 4.68 / 4.55 µs; `n = 4, 16` within 2 % (`f32 16` 420 / 413 / 370 ns): back to before stage 1 within
  the noise, the fresh outputs paying for the context.
* **Recruiting from the caller's L3 domain, pinning the workers: measured, rejected** (an experimental pool, never
  in the tree: `numlean_par.c` with the workers pinned to their cores and the helpers recruited from the domain of
  `sched_getcpu()` first). GFLOP/s of `c` against the stage-1 pool, the median of 3 rounds:

  | | team 4 | team 8 | team 16 |
  |---|---|---|---|
  | pinned + local, `n ≤ 288` | 1.00-1.11 | 1.08-1.39 | 0.89-1.02 |
  | pinned + local, `n = 512, 1000` | 0.91-1.03 | 0.93-1.01 | 0.91-1.06 |
  | local only, `n ≤ 288` | 1.00-1.33 | 1.18-1.57 | 0.92-1.03 |
  | local only, `n = 512, 1000` | 0.95-1.33 | **0.72-0.96** | 1.00-1.13 |

  Local recruiting gains much for teams of a domain or less on data that fits the cache (`f32 128`, team 8: 449 →
  706) and loses as much where one CCD's bandwidth is the limit (`f64 512`, team 8: 524 → 376); pinning costs the
  full team (the default, `cores`) up to 11 %. The products of the library run with the full team, where neither
  pays: the pool stays unpinned, recruiting in creation order.

## The spin time of the pool's workers (branch `parallel-host`, 2026-11-26)

An idle worker of the pool (`c/numlean_par.c`) spins before it parks on the futex; a launch that finds its helpers
parked pays the wake (a `FUTEX_WAKE` and the scheduler). Before: a fixed 50 µs. Now: **each worker spins about twice
the average of its own idle times** (from the end of its work to its next claim, parked or not, an average with
weight 1/4 for the newest, a local of the worker) **when that is below 200 µs, and 2 µs otherwise**. Speed only: it
decides when a worker claims a chunk, never which groups run or what they compute.

`Benchmarks/Par/spin.sh` (`spin.c` built per setting: fixed spins `NUMLEAN_PAR_SPIN_FIXED` 0 to 1 ms, the rule with
caps 50, 200, 1000 µs): 64 groups of busy work (1 or 10 µs each), teams 8 and 16 of `NUMLEAN_THREADS=16`, between
launches a fixed amount of serial computation of the caller (0 to 3 ms, or bursts of nine launches 10 µs apart then
3 ms). Per launch, medians of 7 rounds of about 30 ms: the time of a round above its serial work and the ideal of the
launch (`total`), and the CPU time of the process above the useful work (`waste`). The load average of other
processes 2-3 (a 3D application of another session kept two CPUs busy). The fixed 50 µs (three campaigns) against
the rule (cap 200 µs, one campaign; the two before measured the rejected rule below), µs:

| gap | team | total, fixed 50 | total, rule | waste, fixed 50 | waste, rule |
|---|---|---|---|---|---|
| 0 | 8 / 16 | 3.8-5.3 | 3.6-5.3 | 60-405 | 56-74 |
| 10 µs | 8 / 16 | 3.6-6.3 | 3.7-5.5 | 202-478 | 137-210 |
| 30 µs | 8 / 16 | 3.8-6.1 | 4.2-5.5 | 469-619 | 296-529 |
| 100 µs | 8 / 16 | 6.7-16.7 | 5.2-7.0 | 380-826 | 840-1590 |
| 300 µs | 8 / 16 | 4.4-16.9 | 8.7-11.3 | 378-833 | 53-114 |
| 1-3 ms | 8 / 16 | noise | noise | 330-820 | 49-123 |

* A spin that covers the gap saves 2-12 µs of a launch (the wake); it costs `(team - 1) × min(gap, spin)` of CPU,
  which the old fixed spin paid after every launch whatever came next: about 800 µs of CPU for a launch of team 16
  after a long gap, more than the work of a launch of 640 µs of busy work.
* The rule spins where the next launch comes soon (it pays at gaps up to about 100 µs, there more than before) and
  parks at once otherwise (a seventh of the waste from 300 µs on). Bursts: the waste of a fixed 0-5 µs spin.
* The totals at gaps of 1 ms and more are noise: the clock of the core that runs the serial work drifts by ±2 %
  (±50 µs in 3 ms) between campaigns, in either direction for the same setting; whether spinning workers slow the
  caller (SMT, the power budget) is not resolved by this benchmark.
* A first rule from the caller's gap between launches (the end of one to the start of the next, shared by all
  callers) was **rejected**: a worker that runs out of chunks waits for the imbalance of the launch plus the gap, so
  it parked before the next launch of a product (2-12 % slower than the fixed 50 µs at `f32 n ≥ 512`, `f64 512`).
* The matrix product (`hostParBench 9 variant=auto team=cores`, GFLOP/s, fixed 50 µs / rule, two interleaved
  rounds each): `f32` 128 600-613 / 616-624, 512 2826-2870 / 2973-3139, 1000 3539-3591 / 3526-3587, 2000 3694-3743
  / 3671-3858; `f64` 128 406-421 / 428, 256 1204-1224 / 1213-1261, 512 1183-1347 / 1324-1409, 1000 1695-1698 /
  1640-1722: equal or better, within the noise above `n = 512`.

## The other kernels on several threads (stage 2, branch `parallel-host`, 2026-11-26 night)

### Memory-bound work on this machine, and cache affinity in the pool

`y := a x + y` on `n` doubles (24 bytes per entry), C over the pool (`numlean_par_for`, groups of 512 entries,
`NUMLEAN_THREADS=16`), best of 5, GB/s by team 1 / 2 / 4 / 8 / 16; the load of other processes 1-7 (another
session's Houdini, clangd, Chrome):

| MB | shared counter (before) | ranges with affinity | OpenMP `static`, `spread` binding |
|---|---|---|---|
| 0.5 | 449 / 213 / 158 / 118 / 135 | 426 / 359 / 283 / 158 / 118 | — |
| 1 | 306 / 327 / 246 / 182 / 150 | 308 / 555 / 510 / 300 / 205 | 296 / 551 / 656 / 720 / 568 |
| 4 | 201 / 398 / 590 / 753 / 680 | 202 / 412 / 834 / 910 / 573 | 194 / 396 / 867 / 1852 / 1472 |
| 8 | 219 / 389 / 744 / 925 / 278 | 236 / 379 / 797 / 1000-1235 / 713-876 | 220 / 379 / 803 / 1828 / 2115 |
| 17 | 257 / 490 / 891 / 1143 / 315 | 235 / 392 / 761 / 897 / 950-1047 | 235 / 455 / 741 / 1519 / 2201 |
| 67 | 72 / 104 / 232 / 378 / 353 | 71 / 86-163 / 96-299 / 371-544 / 962-1103 | 208 / 249 / 402 / 657 / 1227 |
| 268+ (DRAM) | 43-49 / 51-56 / 50-53 / 51-64 / 51-65 | the same | 52 / 73 / 76 / 80 / 81 |

* Below 1 MB one thread is best: the launch costs more than the work. From 2 MB the threads pay up to 5 times
  while the data fits the caches of the team (1 MB of L2 per core, 32 + 96 MB of L3); in DRAM they gain at most
  1.3-1.6 (about 50-80 GB/s for the machine).
* The pool's shared counter gave a chunk to a different core in every launch, so a team never found its data in its
  own L2 (team 16 at 8-17 MB: 280-315 GB/s). The pool now gives each participant a fixed contiguous range and each
  worker the same participant index (stealing after its own range, so every group still runs once): team 16 at
  17-67 MB 950-1100 GB/s. OpenMP's static schedule is still 1.5-2 times faster at 4-17 MB: its fork-join costs 1-2.5
  µs against the pool's 1.1-9 µs (an empty body, teams 2-16: the recruiting and the entry of the helpers are
  compare-and-swap loops on one word each), which at these sizes (3-10 µs per launch) is most of the time.

### The kernels of stage 2 through the dispatch

`hostTableBench 5 impl=auto` (what user code at `Float32`/`Float64` runs), `NUMLEAN_THREADS=1` against `16`, the
load of other processes 3-4. Time per call in µs, one thread → 16 threads (the speedup):

| op | layout | prec | `10^5` | `10^6` | `10^7` |
|---|---|---|---|---|---|
| `axpy` | contig | f64 | 10.6 → 4.2 (2.5) | 103 → 23 (4.5) | 4280 → 1387 (3.1) |
| `axpy` | contig | f32 | 3.4 → 3.4 (1.0) | 56 → 15 (3.7) | 1869 → 137 (13.6) |
| `axpy` | strided | f64 | 22.9 → 9.3 (2.5) | 379 → 42 (9.0) | 9336 → 6820 (1.4) |
| `axpy` | colmajor | f64 | 59 → 28 (2.1) | 601 → 75 (8.0) | 7587 → 1774 (4.3) |
| `axpySelf` | contig | f64 | 10.3 → 4.0 (2.6) | 103 → 23 (4.5) | 4419 → 1476 (3.0) |
| `mul` | strided | f64 | 32.7 → 9.5 (3.4) | 440 → 47 (9.4) | 9355 → 6699 (1.4) |
| `scal` | contig | f64 | 5.2 → 3.3 (1.6) | 57 → 22 (2.6) | 2925 → 246 (11.9) |
| `scal` | strided | f32 | 10.4 → 5.5 (1.9) | 105 → 26 (4.1) | 3239 → 255 (12.7) |

| op | layout | prec | `n = 288` | `1000` | `2000` |
|---|---|---|---|---|---|
| `gemv` | contig | f64 | 5.1 → 5.0 (1.0) | 55 → 12 (4.7) | 365 → 30 (12.3) |
| `gemv` | colmajor | f64 | 31 → 33 (0.95) | 120 → 18 (6.7) | 1091 → 68 (16.2) |
| `gemvNew` | strided | f64 | 24 → 25 (1.0) | 75 → 14 (5.3) | 683 → 43 (16.0) |
| `ger` | contig | f64 | 6.5 → 4.8 (1.3) | 77 → 23 (3.4) | 555 → 70 (7.9) |
| `ger` | strided | f64 | 17.9 → 10.3 (1.7) | 212 → 26 (8.0) | 1966 → 92 (21.4) |
| `ger` | contig | f32 | 3.4 → 3.4 (1.0) | 39 → 14 (2.8) | 154 → 38 (4.1) |

* Every size at or below `10^4` entries (`n ≤ 64` for the matrices) is unchanged within 3 %: one thread.
* In DRAM (`10^7` `double`s, 160-240 MB per call) the gain falls to 1.4-3 times (the bandwidth of the machine);
  where the data stays in the 128 MB of L3 (`Float32`, or `scal`'s one vector) it is 10-14 times.
* The first defaults (32768 entries per thread at both precisions) made contiguous `Float32` `axpy`/`scal` of `10^5`
  entries 18-33 % slower than one thread and `ger` of `288 x 288` (column-major) 24 %: `Float32` now has 65536
  entries per thread (the same bytes as `Float64`), and they run on one thread again. The column-major updates
  through two axes spend about 0.6 ns per entry walking the layout (not bound by memory): 65536 entries per thread
  is too much for them (`Float32` `10^5`: 2.1 times with 32768, 1.0 with 65536). A share per thread in time rather than
  entries (the cost per entry of the kernel) is left for later.
* The strided `mul` (and every element-wise method) takes the compiled kernel when several threads run the call,
  whatever the table says for one thread (`Host.parWorth`; by the size only, so also in a process with one thread): the generic loop of strided `mul` at `10^6` `double`s
  is 480 µs, the compiled kernel on 16 threads 41-47.

## The matrix product through strides (2026-12-08)

`Host.gemmNewByTiles` reads an operand where it is when its layout reads each group of axes (the batch, the rows,
the columns) as one axis with a stride (`Layout.matStrides`): a transposed, strided, offset or shared operand
(batch stride `0`). The tiles (`gemmTileC`) read `A` and `B` through offset and strides; a `B` whose columns are not
consecutive is copied into panels by `gemmPackB`, which reads it through its strides, for every matrix of a batch
in one launch. Before, such an operand was gathered row-major (`gatherN`, one launch) first. The two choices were
decided by the code, not by a race: the pack of `B` copies anyway, so a strided `B` costs the pack's reads only.

Measured (probe of `tiledAuto`, f64, one thread on core 3, load 6.3, GFLOP/s):

| n | A row, B row | A column-major, B row | A row, B column-major | both column-major | `packB` row / column-major (ns per entry) |
|---|---|---|---|---|---|
| 256 | 17.9 | 17.7 | 17.6 | 18.4 | 1.4 / 1.9 |
| 512 | 20.5 | 12.8 | 19.1 | 13.2 | 2.3 / 5.7 |
| 1024 | 21.0 | 10.0 | 19.0 | 10.1 | 2.5 / 7.1 |

A column-major `A` read in place is slow from a column stride of 4 KiB (the tiles walk `A` down `K`, a new line of
one set of the L1 and a new page at every `k`; the cause is inferred, not profiled), so an `A` whose columns are
not consecutive is gathered row-major from a footprint of `2^20` bytes of one matrix (`GemmCodes.copyAFrom`; 256 x
256 at f64 is fine in place, 512 x 512 is not). A column-major `B` costs 5 to 10 % (its pack, 2.5 times slower per
entry than a row-major one).

The table rows before (`23a5f453`, the start of the branch) and after (with the copy rule and the thresholds below),
run back to back twice, f64, `auto`, one thread on core 3, load 7.7 at the start and 4.5 at the end (the machine
shared with builds; the contiguous rows themselves move by up to 20 % between the runs), GFLOP/s, the first run
(the second in the journal of the branch):

| n | `gemmNew` contig | strided before → after | colmajor before → after | batch of 8 before → after | batchcol before → after |
|---|---|---|---|---|---|
| 16 | 2.5 | 1.4 → 1.9 | 1.4 → 2.0 | 1.6 → 11.1 | 2.0 → 1.9 |
| 32 | 12.9 | 2.0 → 13.1 | 2.0 → 8.8 | 2.0 → 20.7 | 2.6 → 13.4 |
| 64 | 25.6 | 5.3 → 23.2 | 5.0 → 20.0 | 2.3 → 27.9 | 2.8 → 20.4 |
| 128 | 27.4 | 8.2 → 27.2 | 8.7 → 23.8 | 1.3 → 26.1 | 1.6 → 21.8 |
| 256 | 27.4 | 10.3 → 28.3 | 12.3 → 23.6 | 1.5 → 27.4 | 1.6 → 23.4 |
| 512 | 28.0 | 12.4 → 26.5 | 13.9 → 20.7 | 0.4 → 25.1 | 0.5 → 17.2 |
| 1024 | 26.4 | 13.9 → 27.0 | 14.7 → 22.4 | | |

Strided is at 0.9 to 1.04 of the contiguous product from `n = 64` on; column-major at 0.74 to 0.87 (`gemmNew`)
and 0.64 to 0.75 (`gemm`, whose column-major destination is a scatter after the product). What is left of the
column-major gap: the pack of a column-major `B` (5.7 to 7.1 ns per entry against 2.3 to 2.5 row-major: its loop
reads a row of `B` across the columns) and, from `2^20` bytes, the gather of `A` (2.5 to 3.5 ns per entry). A
pack that walks a column-major `B` down its columns would remove most of the first; not done.

The threshold of the other layouts was 60 000 (`i j k`), measured with the gathers; with the operands read
through their strides the compiled product wins from 2 000 to 4 000 (`gemmNew`) and 8 000 to 10 000 (`gemm`)
(f64, load 7.3), and the thresholds are 8 000 and 16 000 (`Host.Tuning.thresholdsMany`).

## The launch test, `ger` with strided vectors, `gemv` (2026-12-08)

**The launch test** (`Host.testText`) reads an `int` parameter by projection of the tuple (`params.2.2.1`), not
by `Env.intAt` over the signature. `gemmNew` contig f64, one thread, load 3: `n = 16` 2.9 → 3.6 GFLOP/s (about
0.5 us less per call), `32` +6 to 9 %, `64` +2 to 4 %. The test of `gemmTileC` (13 parameters) is now 443 ns. Of
the cost of `gemmNewByTiles` over `tiledAuto` (490 to 540 ns at `n = 16, 32`), `Host.Ops.matSource` is about 200
ns per operand (`Layout.plain` 43 of it); the rest is not attributed.

**`ger` with strided vectors**: the vector that the launch reads along the consecutive entries of `A` (`y` by
rows, `x` by columns) is gathered first when strided, from `4096` entries of `A` (`Host.Ops.gerGatherY`,
`gerGatherX`). f64, one thread on core 3, load 4.6, two back-to-back runs, GFLOP/s, before → after (contig after
in the same run):

| n | strided, run 1 | strided, run 2 | contig after |
|---|---|---|---|
| 16 | 1.25 → 1.15 | 1.06 → 1.21 | 1.95 / 1.95 |
| 32 | 2.48 → 2.34 | 2.11 → 2.35 | 5.1 / 4.9 |
| 64 | 3.05 → 3.23 | 2.62 → 3.38 | 7.7 / 7.7 |
| 256 | 3.11 → 5.27 | 2.52 → 4.29 | 7.6 / 7.5 |
| 1024 | 3.02 → 3.40 | 2.56 → 3.38 | 4.5 / 3.8 |
| 2048 | 2.40 → 3.48 | 2.24 → 3.50 | 3.7 / 3.8 |

Strided against contiguous: 0.42 to 0.44 at `n = 64` (the gather is a launch, about 0.5 us, against 0.9 us of
work), 0.57 to 0.70 at 256, 0.75 to 0.94 from 1024. Without the floor of `4096` entries a `16 x 16` update was 3.5
times slower.

**`gemv`** (findings, nothing changed): at `n ≤ 64` every layout runs the generic loop, because the threshold is
`10 000` entries (`rows * cols`; break-even 4 000 to 4 700 contiguous): the compiled launch costs a fixed 0.25 to
0.7 us, the work of `64 x 64` is about 1 us. A matrix stored by columns with at least `32` rows has the entry `gemvByCols` of the table:
the next section.

## A matrix of few long rows, stored by rows: `y + Vᵀ c`

`hostBlockUpdateBench`: `V` has `k` rows of length `n`; `y + Vᵀ c` is the product with a matrix stored by columns, which
`gemvColAdd 32` sums column after column, `32` entries of `y` per group, in one launch in place (`Ops.gemvAddCols`). The unit is one
`tensorAxpy` per row; `V w` is the row-major product, `dot` one `tensorDot` per row. Median over 7 to 31 rounds of the ratio within a round, one thread on
one performance core, **indicative** (2026-12-26, load 7 to 14 of 20 cores, from `1e5` on 27):

| n | k | `y + Vᵀ c`, f64 / f32 | `V w`, f64 / f32 | `dot`, f64 / f32 |
|---|---|---|---|---|
| 1e3 | 1 | 3.13 / 3.91 | 4.39 / 5.78 | 1.17 / 1.16 |
| 1e3 | 4 | 1.09 / 1.08 | 1.49 / 1.75 | 1.07 / 1.16 |
| 1e3 | 10 | 0.69 / 0.67 | 0.91 / 0.98 | 1.05 / 1.09 |
| 1e3 | 20 | 0.51 / 0.45 | 0.65 / 0.63 | 0.93 / 0.97 |
| 1e3 | 100 | 0.44 / 0.35 | 0.53 / 0.46 | 0.93 / 0.97 |
| 1e4 | 1 | 1.34 / 2.22 | 1.18 / 1.67 | 0.88 / 1.11 |
| 1e4 | 4 | 0.74 / 0.80 | 0.89 / 1.02 | 0.90 / 0.99 |
| 1e4 | 10 | 0.63 / 0.60 | 0.82 / 0.86 | 0.87 / 0.98 |
| 1e4 | 20 | 0.71 / 0.56 | 0.80 / 0.82 | 0.89 / 0.99 |
| 1e4 | 100 | 1.00 / 0.88 | 0.83 / 0.81 | 0.91 / 1.00 |
| 1e5 | 1 | 1.06 / 1.38 | 0.89 / 0.94 | 0.86 / 0.79 |
| 1e5 | 4 | 0.61 / 0.75 | 0.82 / 0.89 | 0.89 / 0.84 |
| 1e5 | 10 | 0.61 / 0.77 | 0.85 / 0.89 | 0.92 / 0.87 |
| 1e5 | 20 | 0.55 / 0.74 | 0.86 / 0.92 | 0.90 / 0.91 |
| 1e5 | 100 | 0.54 / 0.77 | 0.82 / 0.93 | 0.90 / 0.95 |
| 1e6 | 1 | 1.03 / 0.98 | 0.88 / 0.90 | 1.05 / 1.81 |
| 1e6 | 4 | 0.63 / 0.61 | 0.95 / 0.94 | 1.19 / 2.24 |
| 1e6 | 20 | 0.46 / 0.53 | 0.90 / 0.94 | 1.16 / 2.71 |

One row is slower than one `axpy`: the launch of a product has more numbers and layouts to make than that of an update of a vector (about
1 µs more at `n = 1e3`; in a sampling profile over all these sizes 40 % of the update is outside the kernel, most of it allocations). A caller with one row
runs `tensorAxpy`; at `n = 1e3` the two meet at four rows.

Two floors of the dispatch belong to these shapes, whose crossover is not that of a square matrix: `gemvByCols` (`256` entries; the generic loop and
the launch meet at `128 x 1` and at about `64 x 6`), and the floor of `dot` as the length of a row from which `V w` runs the compiled kernel
(at `1e3 x 4` the generic loop took 2.3 to 3.4 times one `axpy` per row).

## The integers of the tiles of the matrix product (moved from `Kernel/Host/Ops/Gemm.lean`, 2026-12-01)

A launch runs the C with 64-bit integers also when the integers of the launch fit 32 bits (`Host.Compiled.runAt`,
`Verdict.to64`). The C compiler loads the 48 consecutive entries of a row of `B` as three vectors from that text,
and one by one (`vgatherdps`) from the text with 32-bit integers, whose wrapping index arithmetic hides that they
are consecutive; measured 5 times faster (`gemmTile8x48` at `1000 x 1000`, `Float32`: 300 against 40 to 75 GFLOP/s).
On the kernels of the library at both precisions, the reductions over consecutive memory are 4 to 11 times slower
with the 32-bit text, and the updates are equal or up to 20 % slower.

## The plain launch of `Tensor.ofFnK` against its typed sites (2026-12-14, moved from `docs/design/kernel-launch.md`)

The runs behind decision 5 of that note, which keeps the one that counts (as built against `370bfa7e`).

**The plain launch with `launchOne` against the typed sites of `370bfa7e`**, for which the budget was stated. The binaries in turns
on one performance core, bits equal in every row. Every number is the median over the rounds of the ratio of two adjacent runs, so
that the clock of the machine, which moves by a factor of two, is in both. One number per run of the comparison; quiet runs only
(load 1.6 to 2.8, 6 to 14 rounds):

| row | plain / typed |
|---|---|
| `axpb`, n = 1 / 16 / 100 / 1000 / 10⁶ | 1.43 / 1.22 / 0.86 / 0.65 / 0.65 |
| `bz`, n = 1 / 16 / 100 / 1000 / 10⁶ | 1.36 / 1.24 / 1.00 / 0.96 / 0.84 |
| Burgers, 100 cells | 1.034, 1.031, 1.052, 1.056, 1.033, 1.029 (the last two by the reviewer): **median 1.03** |
| Burgers, 400 cells | 1.01, 1.00 |
| Burgers, 10⁴ / 10⁶ cells | 1.02, 0.99 / 0.98, 0.97 |
| Maxwell, 32² / 64² / 100² / 400² | 0.91 / 0.92 / 0.89 / 0.81 |
| Vlasov, 32² / 64² / 256² | 1.00 / 1.03 / 0.86 |
| Euler, 100 / 400 / 10⁴ / 10⁵ cells | 0.92, 0.91 / 0.98, 0.96 / 0.98, 0.96 / 0.95, 0.96 |

In time, the difference of the minima of a run at `n = 1` is 24 and 33 ns for `axpb`, 49 and 89 ns for `bz` (two runs each), at
`n = 16` 46 and 75 ns for `bz`. So the budget holds in every row: 200 ns for a launch, 5 % for a step.

Of two earlier quiet runs only the first two numbers of Burgers at 100 cells and the range of Vlasov at 64², 0.98 to 1.03, were
kept. Two more runs were made on a loaded machine and are not in the table, since the load moves them both ways: at load 11 to
12 (8 rounds) the plain launch was slower in most steps, Burgers 1.15 / 1.18 / 1.24 / 1.02 (100 / 400 / 10⁴ / 10⁶ cells), Maxwell 0.94 /
0.98 / 1.01 / 0.91, Vlasov 1.17 / 1.11 / 1.02, Euler 0.91 / 0.96 / 0.96 / 0.96, `bz` 1.48 / 1.35 / 0.97 / 0.94 / 0.92; at load 11 to 15 (20
rounds, Burgers alone) 1.02 / 0.99 / 0.99 / 0.93.

**Against the typed sites as `launchOne` left them.** The inlined extents (`toList`, `axesSize`) made the typed sites faster too, so
against them the plain launch loses more (quiet, the same runs): the minima at `n = 1` 76 → 190 ns for `bz` (+113 ns) and 47 → 90 ns
for `axpb` (+43 ns), both below the budget of 200 ns; Burgers at 100 cells 1.06 and 1.07, **above** 5 %. Those faster typed sites
themselves against the ones of `370bfa7e`, Burgers at 100 / 400 / 10⁴ / 10⁶ cells: 0.96 to 1.00 in the quiet runs (the reviewer's); in
loaded runs 0.98 / 0.99 / 0.99 / 1.01 (load 15), 1.03 / 1.09 / 1.10 / 1.00 (load 15 to 17) and 1.08 / 1.19 / 1.24 / 1.15 (load 11 to 12).

**As built, a third run** began at load
1.9 and ended at 4.5, and its times vary by a factor of three; it decides nothing: Burgers 1.02 / 0.98 / 0.92 / 1.14, Maxwell 0.85 / 1.05 / 0.83 / 0.72, Vlasov
0.96 / 0.91 / 0.91, Euler 0.99 / 1.00 / 1.04 / 1.04, `axpb` 1.10 / 0.92 / 0.73 / 0.51 / 0.64, `bz` 1.27 / 1.17 / 0.91 / 0.89 / 0.79.

`hostJitBench` ran under load only, 2 batches of 10 pairs (load 6 to 10, and 7 to 24). The rows that the change does not touch (`update`, `map`,
`zipWith`, `mapSum`) have medians of 0.91 to 1.20 over the 20 pairs, so only larger differences count:

| row | as built / typed, batch 1, batch 2 | holds under load |
|---|---|---|
| concrete `ofFnK`, n = 1 | 1.24, 1.34 (minima 85 → 109 ns) | yes, slower |
| concrete `ofFnK`, n = 16 | 1.30, 1.05 | no |
| concrete `ofFnK`, n = 1000 / 10⁶ | 0.56, 0.38 / 0.59, 0.65 | yes, faster |
| concrete `ofFnK` at `Float32`, n = 1000 | 0.59, 0.51 | yes, faster |
| generic `ofFnK`, n = 1 / 16 | 1.08, 1.23 / 1.14, 0.99 | no |
| generic `ofFnK`, n = 1000 / 10⁶ | 0.60, 0.62 / 0.64, 0.64 | yes, faster |

## Element-wise maps as launches (2026-12-15, branch `thin-map`)

`Tensor.map`, `zipWith`, `mapSum`, `mapMax` are a Lean loop below `KernelOps.loopBelow` entries (on the host 400 for the maps and
`mapSum`, 128 for `mapMax`) and one plain launch of a JIT kernel from there on (`docs/design/kernel-launch.md`, "The maps"). Before, `map_code` compiled them into the library.

`Float64`, one efficiency core of an i7-1280P (no sibling thread), the binary of before (9c58453c, `map_code`) and the new one (533634e7, whose floor was 400 for all) in turn, 8
rounds (10 for `softmax`), load 7 to 10 of 20 threads. Minima; they say which side is faster, not what a quiet machine gives.

| n | `map`, `v / 2 + 1/4` | `zipWith`, `a / 2 + b / 4` | `mapSum`, `v²` | `mapMax`, `v²` |
|---|---|---|---|---|
| 1 | 11 → 8 ns | 14 → 8 ns | 25 → 28 ns | |
| 16 | 33 → 32 ns | 42 → 31 ns | 35 → 37 ns | |
| 1000 | 1.38 → 0.66 µs | 1.39 → 0.86 µs | 1.99 → 2.14 µs | 8.07 → 1.76 µs |
| 10⁶ | 1.00 → 0.96 ms | 1.60 → 1.73 ms | 2.02 → 2.02 ms | 8.06 → 1.53 ms |

`softmax`: 117 → 99 ns at 4 entries, 477 → 354 ns at 16. `zipWith` at 10⁶ is bound by memory: 0.86 to 1.24 of the old time over the runs, without a
trend. `mapSum` at 1 entry was 1.13 to 1.35 of the old time (3 to 6 ns). A launch costs about 400 ns, which shows in `mapSum` at 1000; it
overtakes the Lean loop of the `map` between 256 and 500 entries, hence the floor of the maps.

**The floors of the reductions** (`hostMapBench`, the rows "the launch", one run on the efficiency core, load 5 to 11). Loop / launch, so above 1 the
launch is faster:

| n | 64 | 128 | 400 | 1000 | 4000 | 10⁴ | 10⁶ |
|---|---|---|---|---|---|---|---|
| `mapSum`, `v²` | 0.42 | 0.59 | 0.84 | 0.92 | 0.96 | 0.99 | 1.00 |
| `mapSum`, `exp (v - m)` | 0.87 | 0.85 | 0.87 | 0.93 | 1.00 | 0.92 | 0.96 |
| `mapMax`, `v²` | 1.47 | 2.15 | 3.56 | 4.46 | 5.06 | 5.20 | 4.58 |

A sum in order is one addition after the other, so the kernel gains nothing on a loop that is specialised to its function, at any size. It is launched
from 400 entries on all the same, for code generic in the scalar that is not specialised (the next table): that costs specialised code about 0.15 µs at 400
entries. `mapMax` at 128 to 399 entries takes 0.45 to 0.3 of the time it took with the floor of the maps.

**Generic code that is not specialised** (`hostMapBench 5 generic`, three runs on the efficiency core, load 10 to 18; minima). `x.map fun v => v * v` and
`x.mapSum fun v => v * v` in a `@[nospecialize]` definition over `[RealModelOps R Rs]`, run at `Float64`; "launch" is the launch of the generic code at every
size, "at `Float64`" the function in a definition at `Float64`. The loop runs below 400 entries:

| n | `map`, generic | its launch | at `Float64` | `mapSum`, generic | its launch | at `Float64` |
|---|---|---|---|---|---|---|
| 1 | 141 ns | 285 ns | 6 ns | 123 ns | 196 ns | 8 ns |
| 2 | 277 ns | 285 ns | 7 ns | 234 ns | 198 ns | 8 ns |
| 3 | 422 ns | 288 ns | 10 ns | 355 ns | 202 ns | 9 ns |
| 16 | 2.00 µs | 271 ns | 23 ns | 1.65 µs | 195 ns | 16 ns |
| 64 | 7.93 µs | 280 ns | 72 ns | 6.54 µs | 260 ns | 64 ns |
| 200 | 25.0 µs | 313 ns | 231 ns | 20.1 µs | 450 ns | 255 ns |
| 399 | 49.0 µs | 431 ns | 468 ns | 40.1 µs | 749 ns | 554 ns |
| 400 | 444 ns | 394 ns | 385 ns | 807 ns | 752 ns | 698 ns |
| 1000 | 877 ns | 827 ns | 816 ns | 1.71 µs | 1.65 µs | 1.60 µs |

The launch overtakes such a loop at 2 or 3 entries, and the loop specialised to its function at about 400, so one floor cannot suit both; the floors are those
of the specialised loop. Below 400 entries a generic `map` is also **slower than before this branch, 1.2 to 1.7 times** (the review's probe, old → new, three
rounds each): 2.6–2.9 → 3.4–3.7 µs at 16 entries, 8.8–10.1 → 11.1–13.6 µs at 64, 26–30 → 36–43 µs at 200. By the generated code, the dictionary of `TensorKernelOps`
carried a loop compiled for the storage, which made one indirect call per entry, that of `f`. The loop is now generic in the storage too: it reads, computes and writes
each entry through the dictionary and boxes the index twice. Such a loop in the dictionary again would be the class that this branch removed. The
remedy is to specialise the definition (`@[inline]` or `@[specialize]`), which takes the columns "at `Float64`".

Complex maps against their Lean loop (`hostComplexMapBench`, one run; the old complex maps were not timed beside them). At 16 entries both sides are the
loop (0.91 to 1.05). Loop / map:

| map | 1000 | 10⁶ |
|---|---|---|
| `a z + z`, `Complex64` | 1.36 | 1.29 |
| `make \|z\| (exp (im z))`, `Complex64` | 2.14 | 2.39 |
| `u v + u`, `Complex64` | 1.47 | 1.07 |
| `(z² - z̄) / (z + z²)`, `Complex64` | 0.97 | 1.03 |
| `a z + z`, `Complex32` | 2.11 | 2.92 |
| `(z² - z̄) / (z + z²)`, `Complex32` | 1.02 | 1.07 |

The components of a stored pair are loaded before the first is stored since 7fc1a765. Loop / map before → after it, one thread, load 3 of 20, medians of four
runs each way: `make |z| (exp (im z))` 1.91 → 1.67 at 1000 entries, 2.01 → 1.76 at 4096, 1.87 → 1.71 at 10⁵, 2.38 → 2.09 at 10⁶; `a z + z`, `Complex64`,
1.51 → 1.58 at 1000, 1.24 → 1.26 at 10⁶. Part of the change is the loop, which is timed in the same run and is not steady (a review's least times of the map
itself: 7.37 → 7.30 µs at 1000, 28.97 → 29.45 µs at 4096).

**What the form of `KernelOps.loopOr` is worth.** Three other forms were measured or run and dropped: the operands of the launch built before the test of
the size (the loop then copies the tensor: 90 ns more at any size), the choice as one call with the loop and the launch as closures (the kernel is built
again at each launch: 384 → 1750 ns at 1000), and a `Bool` as the answer (a program compiles a kernel when it starts). `Tests/IR/MapIR.lean` pins the form.

**Small tensors, maps in a row.** At 533634e7 a map of small tensors and the outer map of `(x.map f).map g` were launched into a fresh tensor; they are in
place since f1dd5e03. The table of the maps was run again there (load 7 to 13): `map` 0.83 / 0.92 / 0.51 / 1.26 of the old time at 1 / 16 / 1000 / 10⁶ entries (the
medians at 10⁶: 0.87), `zipWith` 0.68 / 0.69 / 0.67 / 0.97.

Reproduce: `hostJitBench`, modes `small` and `reduce`, `hostMapBench`, `hostMapBench 5 generic`, `hostComplexMapBench`.

## The operations of `Ops/` in the place of the host's own (2026-12-16)

`hostTableBench`, `hostLaunchBench`, `hostRealActionBench`, `hostComplexBench`, `hostScatterAddBench`, `hostCopyBench` of the branch `ops-once` against
their programs built at 6087fa79, where the host ran typed calls of kernels compiled by `@[kernel_extern]`. An i7-1280P, pinned to a performance
core, one thread where not said, the two programs alternating; the load was 2 to 17 of 20 and the clock moved by up to 2.5, so **the numbers are indicative**.
Budget: no row more than 5 % slower.

Vectors, `Float64`, ns, old / new (best of 5):

| n | 1 | 16 | 100 | 1000 |
|---|---|---|---|---|
| `axpy` | 832 / 59 | 89 / 89 | 108 / 107 | 399 / 403 |
| `scal` | 577 / 38 | 53 / 50 | 65 / 63 | 266 / 265 |
| `dot` | 818 / 82 | 105 / 114 | 132 / 139 | 403 / 410 |

`dot` at 16 and 100 is over by 7 ns; the instance runs NumLean's loop there.

| operation | new / old |
|---|---|
| updates, reductions at 10⁵ | median 1.02 |
| `ger`, 16 to 100 | 0.58 to 0.99 |
| `gemv`, strided, 16 to 100 | 0.71 to 1.0 |
| `gemv`, `ger`, 288 and 1000 | median 1.00; `gemv` column-major `Float64` 1.10 at 288, 1.13 at 100 (the same kernel into a fresh output: 0.90 to 0.95) |
| `gemm`, 100 | 0.33 to 0.5 (a team where the old one had none) |
| `gemm`, 128 to 576, on 2, 4, 6 threads | medians 1.01, 0.97, 0.97; the worst row 1.05 |
| complex updates and reductions, 4 to 1000 | median 1.00; `axpy`, `scal`, `mul` at 1000: see below |
| complex matrix products, 16 to 288 | median 0.97 |

**The finished branch, once more** (`hostTableBench`, contiguous operands, n = 16, 100, 1000, the vector operations, `gemv` and
`ger`, both precisions, one thread; 9 alternating rounds on each of two performance cores, load 2 to 3, the clock of the laptop low):
median of 108 rows 0.99, five over 1.05, the same five on both cores. Two are NumLean's loop, whose source did not change (`axpy` and
`dot` of 16 `double`s through the instance, 1.17 and 1.10). Three are `scal` at 1000, accepted: the launch of `Float32` 1.15 (99 to
114 ns), through the instance 1.07, the launch of `Float64` 1.07. The body of `scal` is the same machine code as before; the rest is
the launch. A launch of a thousand entries ends with more stores than the CPU has written, and the stores of the next launch wait
behind them, so a store that costs nothing at n = 100 (`scal` 1.01 there) costs here. Two kinds were removed after the review, with
`scal` at 1.24, `sum` at 1.09 and `dot` at 1.08 before: the operands that `numlean_jit_launch_on` put aside, and the flags of an
overflow that the entry kept on the stack. `gemm` was not repeated (median 1.00 to 1.03 at 1000 before).

**Complex `axpy`, `scal`, `mul` at 1000.** The second review measured them 7 to 11 % slower through the instance, a fixed 115 to 160 ns
per call: their scalar is a small array among the parameters, and a launch in place with such a parameter went the general way. The
short launch `numlean_jit_launch_one_in` takes the words of small arrays now. `hostComplexBench 1 vec 1000` through the instance, one
thread, 9 alternating rounds on each of two performance cores, load 6 to 7, new / old relative to the unchanged loop of the same run
(the clock moved by up to 1.5 within a run, so single rows are uncertain by some 5 to 10 %):

| n = 1000 | core 5 | core 9 |
|---|---|---|
| `axpy` `Complex32` | 0.98 | 1.00 |
| `scal` `Complex32` | 1.01 | 1.03 |
| `mul` `Complex32` | 1.00 | 0.97 |
| `axpy` `Complex64` | 1.09 | 1.01 |
| `scal` `Complex64` | 1.04 | 0.94 |
| `mul` `Complex64` | 1.06 | 0.98 |

The best times of 5 rounds in a run with a steadier clock gave 1.02 to 1.05 for the six. The sizes from 512 entries on, where the
instance starts to launch, were not measured.

**The updates at the default threads, n = 70000 to 300000.** Until the review of the branch the team of a launch came from its
operations alone, and `scal` (3 operations per entry), `mul` (4) and copies (2) got fewer threads than `axpy` (5): up to 2.5 times
slower than before. An entry now counts at least as much as one of `axpy` (`Work.entryOps`). `hostTableBench` through the instance,
`scal`, `mul`, `axpy`, both precisions, 11 alternating rounds against the old library, load 2 to 3: median of 72 rows 1.007, but
**16 of the 72 over 1.05**, by the medians of the ratios. `axpy` column-major `Float32` is over the budget: 1.12 and 1.11 at 200000 in
two separate runs, 1.07 at 300000 in both. The table has the best time of each program, in µs, before → now, for `Float64`. It is noisy:
it has rows at 1.20 to 1.25 (`scal` contiguous 300000, `mul` column-major 200000) that were level in the second run.

| row | f64 70000 | f64 100000 | f64 200000 | f64 300000 |
|---|---|---|---|---|
| `scal` contiguous | 6.7 → 6.8 | 7.1 → 7.3 | 7.6 → 7.9 | 10.4 → 13.0 |
| `scal` column-major | 39.9 → 39.9 | 38.4 → 38.3 | 39.0 → 44.4 | 57.7 → 62.9 |
| `mul` contiguous | 8.5 → 8.9 | 8.5 → 9.5 | 9.6 → 11.5 | 14.4 → 14.5 |
| `mul` column-major | 36.0 → 39.3 | 33.7 → 37.0 | 35.5 → 43.1 | 55.4 → 60.9 |
| `axpy` contiguous | 8.3 → 9.4 | 8.7 → 9.1 | 9.6 → 10.2 | 13.9 → 16.6 |

`copySlice` of 300 x 300 `double`s (`hostCopyBench 3`), the launch against NumLean's loop in the same run: contiguous 1.9 times
faster (a `memcpy` on one thread otherwise), strided 2.8, transposed 3.1 to 3.3, a block 4.2 to 4.5.

**Over the budget and accepted:**

* The real action on `Complex64` vectors, kernel form: `realScal` +16 / +23 / +3 % at 16 / 100 / 1000 elements (38 → 47 ns at 100),
  `realAxpy` +7 / +14 / +2 % (52 → 58 ns at 100). Through the operation, which runs NumLean's loop at 16: `realScal` +18 % and
  `realAxpy` +15 % at 100, +4 and +2 % at 1000. The inner loops are the same instructions. (`hostRealActionBench`, 15 alternating
  rounds on each of two performance cores, load 5 to 9; each ratio relative to the unchanged loop of the same run, the larger of the
  two cores.) At 10⁵ both were equal in the first run; not repeated.
* `axpy` column-major `Float32` at the default threads, 200000 and 300000 entries: 1.12 and 1.07, above.
* The compiled complex `axpySelf` at 1000: 1.02 to 1.11 relative to the loop. The instance runs NumLean's loop there.
* With `NUMLEAN_THREADS=1`, `axpy`, `scal`, `mul` of 10⁵ entries read column-major: +10 to +45 %. The choice between NumLean's loop and the kernel read the
  threads of the process, and the two have different bits; it reads the size only now.

**Bits** (`hostTableBench … bits=1`, a hash of every result): 1288 rows equal at the default threads; 1214 of 1216 at one thread, and the other two (`axpy`,
`axpySelf`, column-major, `Float64`, 10⁵) now equal those of many threads.

**The registered kernels** (`Kernel/Host/Precompiled/`, five modules): 93 MB of C, 43 MB of objects; the shared library of NumLean is 72 MB. In one module
it took Lean 3 minutes and the C compiler about 10.

## A launch as one call, and registrations without texts (2026-12-21, `Kernel/Host/Jit/KernelOps.lean`, `Register.lean`)

`launchNewImpl` and its three siblings are neither inlined nor specialised, so a launch reads the dictionaries of its scalar at run time. The
budget: 200 ns for a launch, as before, and nothing at large sizes. `hostKernelLaunchBench`, pinned to one core, **the machine
shared with other work (load 6 to 19 on 20 cores), so indicative, not judged**; both rows in one binary: `host` against
`host, launch inlined`, the same launch written into its caller. All bits equal.

| `bz` | launch inlined | one call |
|---|---|---|
| n = 1, load 6 (six rounds) | 459 to 476 ns in five, 627 ns in one | 463 to 561 ns, **+71 to 83 ns** in four; +2 and -66 ns in the first two |
| n = 1, load 18 (nine rounds, a slower clock) | 707 to 929 ns | 914 to 985 ns, +10 to 280 ns, median about +145 ns |
| n = 1000, load 5 | 1.98 µs | 2.07 µs |
| n = 1000, load 18 (four rounds) | 3.16 to 3.68 µs | 3.87 to 6.55 µs |
| n = 10⁶, load 5 to 19 (five rounds) | 1.41, 4.72, 5.77, 6.23, 5.32 ms | 1.61, 5.17, 5.45, 4.83, 4.97 ms: the noise is larger than any difference |

Measured again by the review of the change at load 7: n = 1: 372 → 462 ns; n = 1000: 1.48 → 1.55 µs; n = 10⁶: 2.27 → 2.28 ms. So
the differences at 1000 under load 18 were the load: the cost is that of the call, 70 to 90 ns.

At n = 1 about half of the time is the tuples of the launch (`the tuples alone`), which both build. The launch on operands (`upd`) is
unchanged code.

**The first launch of a registered kernel is over its budget of 2 ms** (`docs/design/kernel-launch.md`, § As built). Load 5
(`hostKernelLaunchBench first`, by the review, before the digest was made faster): `upd` 1.8 to 2.8 ms, `bz` 3.7 to 4.4, `value` 13.6 to 16.9;
load 20 (five processes): 2.1 to 2.6, 3.6 to 5.2 (and 13.8 and 60.7 in one process each) and 15.8 to 21.8 ms. For `upd` and
`value` it was so before this change: what a first launch computes (the conditions of the bounds, the C, the key), 25 times in a process, four alternating
processes of either version, one core, load 18 to 20, medians, the 64-bit hash of the text → its digest: `upd` 2.8 to 3.2 → 2.9 to
4.1 ms, `value` 16.8 to 17.6 → 15.8 to 18.9 ms. The largest part is the printing of the body (`value`: 4.3 ms at load 5), then the conditions of the bounds (1.6 ms).

**The digest** (`Host.Jit.sha256`, 9 ns per byte of a long text, about 20 at load 20): 0.40, 0.35 and 0.75 ms of the first launch of `upd`, `bz` and
`value` at load 20. Later launches do not compute it.

**Size**: the C of the registered kernels of NumLean 110 → 74 MB, the shared library of NumLean 86 → 47 MB.
