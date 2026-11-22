# Findings on the i7-1280P (P-core 4, AVX2, one thread)

The data in this directory: `collect.sh` at commit `e2cdd306` (`B` packed into panels in the matrix product), on
an idle machine (load about 1.3 throughout), and `ab-gemmPack.txt`, an A/B of the packing. The data of the commit
before (`f73ba912`: a pass under load, an idle second pass, two more tuner runs) is in commit `76539106`.

## The packed matrix product (`e2cdd306`)

`ab-gemmPack.txt`: the tuned table with `gemmPack` set to never or to always, three rounds alternated in one
session; the best of the three per row. Same build, so the A/B isolates the packing. Comparing against the
tables of `76539106` instead does not work: rows move by up to 30% from one session to the next.

| n | contiguous `f32` | contiguous `f64` | strided / column-major |
|---:|---:|---:|---:|
| 64 | packing 1.4-1.6x **slower** | 1.4x slower | 1.1x slower |
| 288 | 1.2x slower | 1.05-1.10x faster | about equal |
| 1000 | 1.14-1.16x faster | 1.26-1.28x faster | 0.96-1.23x faster |
| 2000 | 1.36-1.38x faster | 1.44-1.48x faster | 1.25-1.47x faster |

* The tuner put the breakpoint where the A/B puts it: `f32 gemmPack fast 56623104` (`384^3`), `f64` `7077888`
  (`192^3`). So `f32` packs from `n = 1000` and `f64` from `n = 288`, which is exactly the range where packing wins.
* With packing, against OpenBLAS (one thread), GFLOP/s:
  * contiguous `f32` `n = 1000`/`2000`: 88/88 (`gemm`) and 89/93 (`gemmNew`), against 97-100;
  * contiguous `f64` `n = 2000`: 37, against 47. **`f64` is now the larger gap at the large sizes (about 0.8 of
    OpenBLAS).**
* The drop at `n = 2000` is gone: `f32` goes from 63 to 88 GFLOP/s (it was the old item 3).

## Did the tuner find the best numbers?

Yes. The breakpoints are where the measurements put them; what the summary still flags is mostly noise.

* Choice loss (`chosen / best`, geometric mean over 540 rows): 1.03 tuned against 1.04 default. The tuner keeps
  fixing the large losses of the default table: strided `sum` (2.1-2.5x), strided `mul` and `dot`, `sum`/`dot`
  at `n = 256`.
* The *wrong* and *total* columns compare `auto` measured in another process than `generic`/`compiled`
  (`collect.sh` runs the tuned `auto` alone). The same row moves by up to 1.6x between processes. On the commit
  before, strided `axpy` `f32` `n = 1000` took 316-513 ns over eight processes, with both tables running the
  compiled kernel. That is why *tuned: wrong* reads 30 in one pass and 47 in this one, with the same table logic.
* The breakpoints reproduce to within a step or two of the grid over three tuner runs (on `f73ba912`). They jump
  only where the two implementations are equal over a wide range, which costs little.
* What is left is the dispatch: `auto` costs about 7-10% over what it runs, and more on small strided calls
  (`scal strided` `n = 64`: about 60 ns against 28 generic). This is README item 5.

### For `collect.sh` and `compare.py`

1. Measure the tuned `auto` in the same process as `generic`, `compiled` and the default `auto`, interleaved row
   by row, as the tuner does (or run each pass several times and keep the minimum). Until then *tuned: wrong* is
   good to about 1.5x only.
2. Refuse to start, or warn, when the load average is above about 1. The first pass on `f73ba912` started at a
   5-minute load of 12.7.

## Kernel problems (what no table fixes)

These are unchanged by `e2cdd306` apart from the large matrix products. The numbers are from this pass.

1. **The fixed cost of a launch of a matrix kernel is 1.3-1.5 us**: compiled `gemm` at `n = 4`: 1.39 us; compiled
   vector kernels cost 30-50 ns. Between `n = 8` and about `64` neither implementation is fast: `gemm f32` at
   `n = 16` takes 2.4-2.6 us, against 193 ns for OpenBLAS (12x). At `n = 64` contiguous `f32`: 60-73 GFLOP/s
   against 84-87.
2. **Contiguous `gemv` `f32`**: 10.1 us against 5.4 at `n = 288` (1.9x), 96 us against 75 at `n = 1000`.
3. **Contiguous `f64` matrix product at large sizes**: 37-42 GFLOP/s against 47 (see above).
4. **Strided and column-major matrices at small and middle sizes** (the gather, README item 2): `gemm` at `n = 64`:
   10-12 GFLOP/s against 30-78; at `n = 288`: 26-43 against 42-90; `gemv` strided `f32` `n = 288`: 52 us against
   5.2 (10x). From `n = 1000` on, packing brings them to 0.7-1.0 of OpenBLAS.
5. **Column-major `sum` and `dot`: the compiled kernel is 3.2-4x slower than the generic loop** (`dot f32`
   `n = 10^7`: 47.9 ms against 13.1); the generic loop is 4x slower than OpenBLAS on the same entries.
6. **Contiguous `scal` `f32` in cache**: 774 ns against 255 at `n = 10000`, 93 against 41 at `n = 1000` (2-3x).
7. **Compiled vector kernels at `n = 1`**: about 590 ns (`dot`), against tens of ns at `n = 4`. The tables run
   the generic loop there. The cause is not known; it may be a cost of the first launch, since `n = 1` is the first
   row of every series.
