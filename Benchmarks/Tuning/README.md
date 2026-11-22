# Tuning data: the host tuner on many machines

The host backend chooses, per call, between NumLean's generic loops and a compiled kernel by a **tuning table**
(`NumLean/Kernel/Host/Tuning.lean`): for every scalar, method and class of layouts, the work from which the compiled
kernel runs. `lake exe numleanTune host` measures a machine and writes its table (`Tools/Tune/Host.lean`);
`NUMLEAN_TUNING=native` makes a program read it. This folder collects, per machine, the table, the measurements of
the tuner and the performance table of the host tensor algebra with the default table, with the tuned table and
against OpenBLAS, so that

1. the **tuner** can be judged and improved on data from many CPUs (does its table choose the faster
   implementation? is its rule robust to noise?), and
2. the **kernels** can be judged on many CPUs (where are they far from OpenBLAS, where do they lose to NumLean's
   own loops, what does a kernel need as a parameter so that a table can fit it to a machine).

## Contributing a machine

On an idle machine, on mains power, from the root of the repository:

```sh
sudo apt install libopenblas-dev        # or your distribution's OpenBLAS; else pass --no-blas
Benchmarks/Tuning/collect.sh            # about 30 minutes; CORE=5 to pin to another core
```

It writes `Benchmarks/Tuning/machines/<cpu>/` (the name is the CPU model as the tuner finds it). Commit that folder
and open a pull request. Nothing is written into your cache (`~/.cache/numlean`); to use the table yourself copy
`tuning-v1.txt` there (`~/.cache/numlean/host/<cpu>/tuning-v1.txt`) or point `NUMLEAN_TUNING_HOST` at it.

**Hybrid CPUs** (Intel from the 12th generation on, ARM big.LITTLE): pin to a performance core, and keep its sibling
thread idle. `cat /sys/devices/cpu_core/cpus` lists the performance cores (usually `0-11` on a 6+8 core part: two
threads each); `info.md` says which kind of core the run was pinned to. The table is per CPU model, and a program
that runs on an efficiency core runs slower kernels and loops alike, so the table of the performance cores is the
one to measure.

Close the browser and stop builds first: the run is pinned to one core but a busy machine still shares caches,
memory bandwidth and the turbo budget. `info.md` records the load average at the start and the end.

## The files of a machine

| file | what |
|---|---|
| `info.md` | CPU, vector flags, caches, which kernel builds ran (AVX-512 or not), OS, governor, Lean and compiler, flags, OpenBLAS, load, commit |
| `tuning-v1.txt` | the table the tuner wrote |
| `tune-raw.txt` | every measurement of the tuner: `prec op class work generic_ns compiled_ns` |
| `table-default.txt` | `hostTableBench`: `generic`, `compiled` and `auto` with the default table |
| `table-tuned.txt` | `hostTableBench`: `auto` with the tuned table |
| `table-openblas.txt` | `TableOpenBLAS.c`: OpenBLAS, one thread, the same sizes and layouts |
| `summary.md` | `compare.py summary`: the sections below |

The lines of the `table-*.txt` files are `op layout prec n impl ns` (`Benchmarks/Kernel/Host/TableBench.lean` says
what is measured).

## Reading `summary.md`

**The tables against the best of the two implementations.** For every row the best is the faster of `generic` and
`compiled`. A table's *choice* is the implementation its `auto` is closer to; a choice is *wrong* when it is more
than 10% slower than the other. *Choice loss* (`chosen / best`) is what a better table fixes; *dispatch*
(`auto / chosen`) is the cost of the dispatch itself, which no table removes; *total* is `auto / best`.

**Kernel problems (what no table fixes)**, found automatically:

* *Far from OpenBLAS*: the faster of our two implementations more than 1.5 times OpenBLAS at a large size.
* *Matrix products, GFLOP/s by size*: a throughput that falls from the middle sizes to the large ones is a kernel
  without blocking for the caches.
* *The compiled kernel slower than the generic loop at a large size*: the kernel (or its launch: a gather, a walk
  by strides) loses to NumLean's own loops.
* *Dispatch overhead at a large size*: `auto` much slower than what it runs, where the call is large.

`compare.py rules tune-raw.txt` applies the breakpoint rule of the tuner before and after 2026-11-22 to the
measurements of a machine; `compare.py machines` puts the tables of all machines side by side.

## What changed in the tuner (2026-11-22)

Found on the first machine (Intel Core i7-9750H, AVX2, no AVX-512, a laptop):

* **The breakpoint rule.** The tuner took the smallest work from which the compiled kernel wins *at every larger
  measured work*. Where both implementations are bound by memory they are within the noise of each other, and one
  large size at which the compiled kernel lost by a percent moved the breakpoint far up or removed it: `f32
  axpySelf strided` came out `24576` (the compiled kernel is 1.7 times faster from `1000` on), `f64 dot strided`
  `24576`, `f64 mul strided` `32768`. Now: the breakpoint of **least loss**, the sum over the measured sizes of
  `log(chosen / best)` (`breaks`, `breakLoss` in `Tools/Tune/Host.lean`).
* **Interleaved measurement.** The tuner measured every size with the generic loops and then every size with the
  compiled kernels, minutes apart; the clock of a laptop drifts with its temperature. Now both at each size, one
  after the other (`measureWith`).
* **Raw measurements.** `NUMLEAN_TUNE_RAW=<file>` writes them (`collect.sh` keeps them as `tune-raw.txt`), so a
  new rule can be tried on every machine's data without measuring again.

The effect on the i7-9750H (539 rows of the table benchmark; *wrong*: the table chose an implementation more than
10% slower than the other; *choice loss*: geometric mean of `chosen / best`):

| table | wrong | choice loss |
|---|---:|---:|
| default (measured on a Ryzen 9 9950X3D, AVX-512) | 71 | 1.07 |
| the tuner before (two runs) | 33, 27 | 1.02 |
| a hand-corrected table (the strided rows only, 104 rows) | 3 of 104 (17 before) | 1.01 |
| the tuner now | 14 | 1.01 |

The tuner now finds the hand corrections by itself (`f32 axpySelf strided` `128`, `f64 dot strided` `256`, `f64 mul
strided` `256`, `gemv strided` `16384`/`9216`). Most of the 14 left are rows of memory-bound sizes where the two
implementations are within the noise of the machine, and rows at `n = 64` where the cost of the dispatch blurs
which implementation `auto` ran. The total (`auto / best`, with the dispatch) moves by a few percent between two
runs of the same table on a laptop, so it is not used to compare tables.

## Kernel problems found so far

What the data of the machines says about the kernels, and what a kernel would need as a parameter so that the
tuner can fit it to a machine. Add to it when a machine shows something new.

1. **GEMM has no blocking for the caches.** The compiled matrix product is register tiles only (`8 x 48`/`8 x 24`
   with AVX-512, `6 x 16`/`6 x 8` without; `Host/GemmFast.lean`, `Host/Lib.lean`), no packing and no `KC`/`MC`/`NC`
   blocks. On the i7-9750H (L2 256 KiB per core, L3 12 MiB) it peaks at 73-76 GFLOP/s (`Float32`) at `n = 288` and
   falls to 35 at `n = 2000`, where OpenBLAS keeps 102: 2.9 times slower (`Float64`: 27 falling to 13, against
   50; 3.7 times). The i7-1280P shows the same (63 GFLOP/s at `2000` against 96).
   **Partly closed (2026-11-22): `B` packed into panels** (`gemmPackB`, `gemmTileCP`, `Gemm.tiledCP`, `Lib/Gemm/TileCP.lean`, `Lib/Gemm/Packed.lean`; the same bits,
   `Gemm.Lemmas.getElem_tiledCP`). The cause was not the caches but the reads of `B`: a tile read `tn` entries of a
   row `J` entries after the one before, a new page at every `k`. A C model of the kernel (the same 6 x 16 tile and
   fold) measured packing at 2.3 times at `2000` and blocking over `k` on top of it at nothing more. Through the
   library on the i7-9750H: `f32` `1000` 41.8 -> 26.3 ms, `2000` 459 -> 225 ms (71 GFLOP/s), `f64` `2000` 1203 -> 621
   ms; strided and column-major operands 1.2-1.9 times from `1000` on. The packing launch must be a grid of two axes
   (nested loops on the host): a flat index split by `K` cost two divisions per scalar, 0.44 ms of the product at
   `288`. *Tunable form:* the entry `gemmPack` (the work from which `B` is packed; the tuner compares the two, on the
   i7-9750H from `256^3` for `f32` and `128^3` for `f64`). Still open: 71 against 102 GFLOP/s, and the tile shape
   chosen by the flag `avx512f`, not by measurement.
   **Partly closed (2026-11-22): the rows of tiles in blocks** (`gemmTileCP` over the grid `[YB, GX, MB]`,
   `Gemm.rowBlocks`; the same bits for every size of block). With packed panels the tiles still ran a panel at a
   time over every row of tiles, so all of `A` came from memory once per panel (250 times at `f64` `2000`). Now a
   block of `MB` rows of tiles is multiplied by every panel before the next block. i7-9750H, `f64` `2000`: 608 ->
   476-488 ms (`MB` 16-64), `1000` 63 -> 59 ms; `f32` `2000` 216 -> 199-208 ms. Blocking over `k` as well (the
   partial sums kept in `C`) measured slower in a C model of the kernel: the tile that starts from `C` loses its
   registers to the loads of the 48 starts. *Tunable form:* the entry `gemmRowBlock` (its floor is the rows of
   tiles per block, default `32`; the tuner times `16..64` and one block at `1536^3`; on the i7-9750H it chose
   `64` for both precisions, 10% (`f32`) and 15% (`f64`) faster than one block). Still open: `f64` 33 GFLOP/s
   against 50 for OpenBLAS; what is left needs `A` packed into blocks that stay in L2.
2. **Strided and column-major matrices are gathered.** A matrix operand that is not row-major from position 0 is
   gathered into a fresh buffer first (`Host.Ops.rowMajorBuf`, one launch of `gatherK`). `gemm` on such operands:
   9 GFLOP/s at `n = 64` against 49 contiguous (OpenBLAS 52 on both); `gemv` from `n = 288` on: strided 3.7-6.3
   times slower than OpenBLAS (`Float32`; `Float64` 2.2-3.8), column-major 12-25 times (`Float64` 4-9). *Tunable form:* a kernel that reads the strides directly, with the gather as
   the other variant of a table entry (as for the generic/compiled choice).
3. **Vector operations through a column-major layout over contiguous memory.** The shape `(n/4, 4)` read
   column-major covers the `n` entries of contiguous memory in another order. The compiled `sum` and `dot` are 4-5
   times slower there than NumLean's generic loop, and every vector operation 3-15 times slower than OpenBLAS on
   the same entries. For the elementwise operations (`axpy`, `scal`, `mul`) the order is free: the layout could be
   normalised to the contiguous one.
   **Closed for `sum` and `dot` of a matrix stored by columns (2026-11-22, `Ops/ReduceDense.lean`):** the compiled
   kernel found every entry by a division and a remainder (4-5 times slower than the generic loop). Such a layout
   selects exactly a contiguous range, so `Ops.sumCM`, `Ops.dotCM` reduce the range (the bits of a matrix stored by
   columns are now those of its storage in order; the rounding laws are proved by reindexing the sums,
   `Ring/ReduceDenseLemmas.lean`), and the dispatch counts it as consecutive memory. On the i7-9750H, `Float32`, the
   `auto` instance: `10^4` 14.0 -> 2.9 us, `10^6` 1307 -> 76 us, `10^7` 13.8 -> 1.9 ms, the speed of the contiguous
   vector. The tuner measures the class `other` on a column-major layout of three axes from now on. Open: layouts of
   three or more axes, and the elementwise operations.
4. **The fixed cost of a launch of the matrix kernels** (found on the i7-1280P, `findings.md` there): 1.3-1.5 us for
   a compiled `gemm` or `gemv` at `n = 4`, against 30-50 ns for a vector kernel; `gemm` at `n = 16` is 8-9 times
   behind OpenBLAS on both machines. The packed product adds about 1 us more below its threshold.
5. **Small fresh products.** `gemmNew` at `n = 4` and `16`: 0.3 and 0.9 us against OpenBLAS 0.11 and 0.43
   (the allocation of the result and the launch).
6. **The dispatch on strided layouts.** `auto` costs about 10-15% more than the implementation it runs on the
   strided classes, also at sizes where the call takes microseconds (the class of the layouts is found per call).

## Known limitations

* **The table is keyed by the CPU model only.** A change of the build (the flags of `lakefile.lean`, a new wide
  build of a kernel) changes the speed of the kernels on the same CPU without a new file being needed, so an old
  file is read silently. A fingerprint of the build in the header of the file would catch it.
* **The tuner measures to `131072` entries and `512 x 512` (products: `128`)**; the table benchmark goes to `10^7`
  and `2000`. Above the measured sizes the table extends the last choice.
* **Noise.** On a laptop two runs of the same measurement differ by 10-20% at some sizes (turbo, temperature);
  `info.md` has the load average. A row whose two implementations are within that is not a finding.
