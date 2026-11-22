# 12th Gen Intel(R) Core(TM) i7-1280P

* Collected 2026-11-22 14:47 UTC by `Benchmarks/Tuning/collect.sh `, NumLean commit `f73ba912`.
* CPU: 12th Gen Intel(R) Core(TM) i7-1280P; 20 hardware threads; vector flags: avx avx2 fma sse4_2 
* Caches: L1d 544 KiB (14 instances), L2 11.5 MiB (8 instances), L3 24 MiB (1 instance).
* OS: Linux 7.0.0-38-generic; governor of core 4: powersave; power: mains.
* Pinned to core 4 (`taskset -c 4`), one thread; best of 5 measurements per row; the default and the tuned tables measured one operation after the other.
* The pinned core: performance core (hybrid CPU: P-cores 0-11, E-cores 12-19); max clock 4.80 GHz; sibling threads 4-5.
* Kernel builds: no `avx512f`: every kernel runs its baseline build (256-bit vectors at most).
* Lean: 4.36.0; leanc: clang version 23.1.1; `moreLeancArgs`: `"-mfma", "-ffp-contract=off"`.
* OpenBLAS: OpenBLAS 0.3.26 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=64, 1 thread(s).
* The tuner took 49 s.
* Load average (1, 5, 15 min) at the start: 2.82 12.68 14.60; at the end: 2.65 3.77 8.51.
* **The tables in this directory are a second pass** (2026-11-22, 14:55–15:06 UTC), with the machine idle; load average at
  the start: 0.63 1.20 5.31; at the end: 2.25 2.29 3.90. It used the same `tuning-v1.txt` and the same
  commands as `collect.sh`. The pass of `collect.sh` itself started under load (5-minute load average 12.7); its
  `table-*.txt` and `summary.md` are in `loaded-run/`. `reruns/` holds two more runs of the tuner, made
  right before the second pass. `findings.md` covers how well the tuner did and what the kernels lack.
