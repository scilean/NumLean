# 12th Gen Intel(R) Core(TM) i7-1280P

* Collected 2026-11-22 19:36 UTC by `Benchmarks/Tuning/collect.sh `, NumLean commit `bf0c0ba3`.
* CPU: 12th Gen Intel(R) Core(TM) i7-1280P; 20 hardware threads; vector flags: avx avx2 fma sse4_2 
* Caches: L1d 544 KiB (14 instances), L2 11.5 MiB (8 instances), L3 24 MiB (1 instance).
* OS: Linux 7.0.0-38-generic; governor of core 4: powersave; power: mains.
* Pinned to core 4 (`taskset -c 4`), one thread; best of 5 measurements per row; the default and the tuned tables measured one operation after the other.
* The pinned core: performance core (hybrid CPU: P-cores 0-11, E-cores 12-19); max clock 4.80 GHz; sibling threads 4-5.
* Kernel builds: no `avx512f`: every kernel runs its baseline build (256-bit vectors at most).
* Lean: 4.36.0; leanc: clang version 23.1.1; `moreLeancArgs`: `"-mfma", "-ffp-contract=off"`.
* OpenBLAS: OpenBLAS 0.3.26 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=64, 1 thread(s).
* The tuner took 50 s.
* Load average (1, 5, 15 min) at the start: 2.28 8.61 9.08; at the end: 1.14 2.01 5.08.
