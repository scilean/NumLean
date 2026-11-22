# Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz

* Collected 2026-11-22 14:28 UTC by `Benchmarks/Tuning/collect.sh `, NumLean commit `c64d07fd`.
* CPU: Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz; 12 hardware threads; vector flags: avx avx2 fma sse4_2 
* Caches: L1d 192 KiB (6 instances), L2 1.5 MiB (6 instances), L3 12 MiB (1 instance).
* OS: Linux 5.19.0-40-generic; governor of core 3: powersave; power: mains.
* Pinned to core 3 (`taskset -c 3`), one thread; best of 5 measurements per row.
* Kernel builds: no `avx512f`: every kernel runs its baseline build (256-bit vectors at most).
* Lean: 4.36.0; leanc: clang version 23.1.1; `moreLeancArgs`: `"-mfma", "-ffp-contract=off"`.
* OpenBLAS: OpenBLAS 0.3.20 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=64, 1 thread(s).
* The tuner took 49 s.
* Load average (1, 5, 15 min) at the start: 2.11 2.19 2.52; at the end: 2.38 2.34 2.44.
* This run measured the default and the tuned tables in two whole passes (the script of `c64d07fd`), ten minutes
  apart, at a load average above 2: the dispatch column of `summary.md` (`auto / chosen`, 1.20 on the contiguous
  rows of the tuned table against 1.11 of the default) is mostly that difference, not the dispatch. The script now
  measures the two tables operation by operation.
