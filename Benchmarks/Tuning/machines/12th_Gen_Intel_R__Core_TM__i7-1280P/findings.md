# Findings on the i7-1280P (P-core 4, AVX2, one thread)

The tables in this directory: `collect.sh` at commit `bf0c0ba3`, on an idle machine (`info.md`; the 5-minute load
average at the start, 8.6, is the build that had just finished; nothing else ran). Compared with the pass at
`e2cdd306` (commit `d9e040fe` of this directory). `ab-gemmPack.txt` is the A/B of the packed matrix product at
`e2cdd306`; the cost of a launch at small sizes is in `ai/notes/launch_cost_findings.md` (branch
`notes/launch-cost`).

## What changed since `e2cdd306`

The kernels of `6005a9ee` (`gemv`: a strided `x` gathered first), `daaba0f0` (`gemvCol` for matrices stored by
columns) and `bf0c0ba3` (`sum`, `dot` of a matrix stored by columns over the contiguous range). The tuned `auto`
against OpenBLAS (one thread), old → new:

| | `f32` | `f64` |
|---|---|---|
| `gemv` column-major, `n = 288 / 1000 / 2000` | 13.7 / 11.7 / 10.5x → **3.8 / 2.6 / 1.8x** | 10.1 / 5.1 / 8.7x → **2.6 / 1.9 / 1.6x** |
| `gemv` strided, `n = 288 / 1000 / 2000` | 9.7 / 7.8 / 7.2x → **2.1 / 1.4 / 1.2x** | 6.9 / 3.9 / 2.4x → **2.7 / 1.4 / 1.2x** |
| `dot` column-major, `n = 10^4 / 10^5 / 10^6 / 10^7` | 13.5 / 14.0 / 6.8 / 3.5x → **2.3 / 1.2 / 0.83 / 0.83x** | 7.2 / 4.6 / 3.1 / 1.8x → **1.6 / 0.96 / 0.68 / 0.88x** |

* `sum` column-major: the compiled kernel 30-50 times faster than before (`f32` `n = 10^6`: 3.20 ms → 74 us) and
  now 8-15 times faster than the generic loop. It was the compiled kernel slower than the generic loop by 3.2-4x.
* `gemvNew` moves like `gemv`.
* The tuner follows: `gemv`/`gemvNew strided` from `9216` (`n` about 96) for both precisions (was `262144` /
  `36864`), so the strided `gemv` at `n = 288` now runs the new kernel (`f32` 52 → 11 us).
* Tables: 35 rows wrong with the tuned table against 66 with the default; choice loss 1.03 against 1.07. The
  default table loses more than before because the new kernels win from smaller sizes than its thresholds; the
  rows still flagged for the tuned table are mostly the noise between processes described below.

## Did the tuner find the best numbers?

Yes, within the noise.

* Its breakpoints are where its own interleaved measurements put them, and they reproduce to within a step or two
  of the grid between runs (three runs on `f73ba912`). They jump only where the two implementations are equal
  over a wide range, which costs little either way.
* `collect.sh` measures the tuned `auto` in a process of its own (`impl=auto`) and `generic`/`compiled` in
  another; the same row moves by up to 1.6 times between processes (strided `axpy` `f32` `n = 1000`: 316-513 ns
  over eight processes, both tables running the compiled kernel). So *tuned: wrong* is good to about 1.5x only.
* Smaller things the data shows: `sum` column-major at `n = 1000` runs the generic loop (0.9 us) where the compiled
  kernel takes 0.7 us (`f64 sum many 1024`); the packing cut-off moved from `384^3` to `512^3` (`f32`) and from
  `192^3` to `256^3` (`f64`) between tuner runs, which changes no benchmark size.

### For `collect.sh` and `compare.py`

1. Measure the tuned `auto` in the same process as `generic`, `compiled` and the default `auto`, interleaved row by
   row, as the tuner does (or run each pass several times and keep the minimum per row).
2. Refuse to start, or warn, when the load average is above about 1, and record the clock of the pinned core.

## Kernel problems left (what no table fixes)

Against OpenBLAS (one thread), from this pass; `ours` is the faster of `generic` and `compiled`.

1. **Updates of vectors through a column-major layout** (`axpy`, `axpySelf`, `scal` on the `(n/4, 4)` shape read by
   columns; OpenBLAS runs the contiguous vector with the same entries): 3-24 times slower (`scal f32` `n = 10^4`:
   7.2 us against 0.30). The same treatment as `sum`/`dot` (the contiguous range the layout covers) would apply.
   `mul` column-major: the compiled kernel is 1.1-1.3 times slower than the generic loop.
2. **The matrix product on strided and column-major operands**: 5-6.5 times at `n = 64`, about 2.2 at `288`,
   1.5-1.9 at `1000` and `2000` (`f32`); `f64` 3x at `64`, about 1.6x above. The gather (README item 2).
3. **`ger` on a strided matrix**: 4.5x at `n = 288`, 1.9x at `1000` and `2000` (`f32`); `f64` 2.7x and 1.65x.
4. **`gemv` on a column-major matrix** at the middle sizes: 2.2-3.3x at `n = 288`, 2.4x at `1000` (`f32`). Strided
   `gemv` at `n = 288`: 2-2.6x.
5. **The fixed cost of a launch of a matrix kernel, 0.65-1.4 us**, and of a vector kernel, 15-55 ns: everything is
   slow from `n = 4` to about `64` (`gemm f32` at `n = 16`: 3.5 GFLOP/s against 44). Analysed in
   `ai/notes/launch_cost_findings.md`.
6. **Contiguous `scal` `f32` in cache**: 0.73 us against 0.25 at `n = 10^4` (3x); `dot f32` 1.5x at `10^4`.
7. **Contiguous `f64` matrix product at large sizes**: 36-42 GFLOP/s against 47-48. `f32` is level with OpenBLAS
   (`gemmNew` 102 at `n = 2000`, `gemm` 95).
