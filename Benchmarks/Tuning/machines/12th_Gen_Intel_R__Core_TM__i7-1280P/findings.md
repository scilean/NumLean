# Findings on the i7-1280P (P-core 4, AVX2, one thread)

Read from the data in this directory: the tables of the second pass, on an idle machine (see `info.md`), with the
first pass in `loaded-run/` and two more runs of the tuner in `reruns/`. Collected at commit `f73ba912`.

## Did the tuner find the best numbers?

Mostly yes. Where the measurements say it does not, the measurements are the problem.

* **The tuned table beats the default table.** Second pass: 30 of 540 rows wrong against 56 with the default
  table; geometric mean of `auto / best` 1.09 against 1.13 (contiguous `f32`: 1.07 against 1.11; strided: 1.07
  against 1.16). The tuner fixes the large losses of the default table: strided `sum` (the default runs the
  generic loop, 2.1-2.5 times slower from `n = 1000` on), strided `mul`, strided `dot`, contiguous `sum`/`dot` at
  `n = 256`, column-major `axpySelf`.
* **Most of the 30 rows still flagged are noise from one process to the next, not wrong breakpoints.** In
  `collect.sh` the tuned `auto` runs in its own process (`impl=auto`); `generic`, `compiled` and the default
  `auto` run in another. The same row varies by up to 1.6 times between processes. Strided `axpy` `f32`,
  `n = 1000`, where both tables run the compiled kernel (breakpoints 512 and 192): `auto` took 316, 327, 386, 396,
  407, 425, 481 and 513 ns in eight processes run one after the other on the idle machine. The summary rates those
  rows **wrong** for the tuned table (`axpy strided` `n = 1000, 10000`; `gemv`/`gemvNew strided` `n = 2000`; in the
  loaded pass also `axpySelf strided`). The tuner's own measurements (`tune-raw.txt`, both implementations
  interleaved in one process) show the compiled kernel 1.4-1.8 times faster there, and the table chose it.
* **The breakpoints reproduce to within a step or two of the grid** (three runs: `tuning-v1.txt`,
  `reruns/tuning-v1.run2.txt`, `run3`): for example `f32 axpy strided` 192/192/128, `f64 dot fast` 256/192/192.
  They jump only where the two implementations are within the noise over a wide range, which costs little
  either way: `f64 dot strided` 3072/512/512, `f64 scal other` 3072/12288/16384, `f64 axpy other`
  16384/24576/4096, `c32 sum fast` 65536/12288/32768, `f64 mul other` none/131072/none.
* **What is left is the cost of the dispatch, which no table fixes.** `auto` costs about 7-10% over the
  implementation it runs, and more on small strided calls: `scal strided` `n = 64` 61 ns against 28 (generic) and 39
  (compiled); `scal strided f32` `n = 16` 17.8 ns against 9.3. This is README item 5 (the class of the layouts is
  found on every call).

### For `collect.sh` and `compare.py`

1. Measure the tuned `auto` in the same process as `generic`, `compiled` and the default `auto`, interleaved row by
   row (the tuner already measures like this). For example, `hostTableBench` could take the two tables and
   switch between them, or run each pass several times and keep the minimum per row. As things stand the column
   *tuned: wrong* is not reliable to better than about 1.5 times.
2. Refuse to start, or warn, when the load average is above about 1, and record the clock of the pinned core
   during the run. The governor here was `powersave` (intel_pstate); the first pass started at a 5-minute load
   of 12.7, and its *wrong* counts (37 tuned, 55 default) differ from the second pass (30, 56) row by row.

## Kernel problems (what no table fixes)

Ratios against OpenBLAS 0.3.26 (Haswell kernels, one thread) from the second pass; `ours` is the faster of
`generic` and `compiled`.

1. **The fixed cost of a launch of the matrix kernels is 1.3-1.5 us.** Compiled `gemm` at `n = 4`: 1.48 us
   (`f32`), `gemv`: 1.36 us; the fresh variants about 0.65-0.75 us. A compiled vector kernel costs about 30-50 ns
   per call. So between `n = 8` and about `64` neither implementation is fast: `gemm` `n = 16` costs about 2 us for
   both, against 242 ns for OpenBLAS (8-9 times); the generic loop does about 0.5 ns per multiply-add there.
   GFLOP/s at `n = 16`: 4.3 (`gemm f32`) against 33.8.
2. **Contiguous `gemv` `f32`**: 11.0 us against 4.4 at `n = 288` (2.5 times), 105 us against 67 at `n = 1000`
   (1.6 times). At `n = 2000` it is level with OpenBLAS (memory bound).
3. **Large `gemm`**: 63 GFLOP/s (`gemm f32`, `n = 2000`) against 96, after 84 at `n = 288`. `gemm f64`: 30
   against 46. The fresh `gemmNew` holds up better (88 `f32`), so the drop is partly in the `beta` path. The drop
   at large sizes suggests a missing level of cache blocking.
4. **Strided and column-major matrices**: `gemv` 6-12 times slower than OpenBLAS (strided `f32` `n = 288`:
   51 us against 4.1), `ger` 2-5 times, `gemm` `n = 64` about 8 times, `n = 288` 2.6 times. This is the gather
   (README item 2).
5. **Column-major `sum` and `dot`: the compiled kernel is 3.2-4.0 times slower than the generic loop** at every
   size from `n = 10000` on (`dot f32` `n = 10^7`: 40.8 ms against 12.7). The generic loop itself is 4.5-10 times
   slower than OpenBLAS on the contiguous vector with the same entries. Column-major `mul`, `gemv` and `gemvNew`:
   compiled 1.1-1.3 times slower than generic.
6. **Contiguous `scal` `f32` in cache**: 570 ns against 289 at `n = 10000`, 60 against 32 at `n = 1000` (about 2
   times); at `n = 10^6` and more it is level.
7. **The compiled vector kernels at `n = 1`**: 460-600 ns (`sum`, `dot`, `scal`), against 28-52 ns at `n = 4`.
   The tables run the generic loop there, so nothing is lost, but it is not explained: `n = 1` is the first row of
   every series, so it may be a cost of the first launch rather than of the size.
