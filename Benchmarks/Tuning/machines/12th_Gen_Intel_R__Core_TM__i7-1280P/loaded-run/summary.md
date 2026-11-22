## The tables against the best of the two implementations

For every row, `best` is the faster of `generic` and `compiled`. A table's **choice** is the implementation
whose time its `auto` is closer to; the choice is **wrong** when it is more than 10% slower than the other one
(what a better table fixes). **Choice loss** is `chosen / best`, **dispatch** is `auto / chosen` (the cost
of the dispatch itself, which no table removes), **total** is `auto / best`. Geometric means.

| precision | layout | rows | default: wrong | default: choice loss | default: dispatch | default: total | tuned: wrong | tuned: choice loss | tuned: dispatch | tuned: total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | colmajor | 90 | 7 | 1.01 | 1.08 | 1.10 | 6 | 1.02 | 1.13 | 1.15 |
| f32 | contig | 90 | 5 | 1.03 | 1.09 | 1.11 | 3 | 1.01 | 1.08 | 1.10 |
| f32 | strided | 90 | 18 | 1.08 | 1.06 | 1.15 | 12 | 1.05 | 1.03 | 1.09 |
| f64 | colmajor | 90 | 5 | 1.01 | 1.10 | 1.12 | 4 | 1.02 | 1.14 | 1.16 |
| f64 | contig | 90 | 4 | 1.02 | 1.11 | 1.13 | 4 | 1.02 | 1.09 | 1.11 |
| f64 | strided | 90 | 16 | 1.09 | 1.08 | 1.18 | 8 | 1.03 | 1.07 | 1.10 |
| all | all | 540 | 55 | 1.04 | 1.09 | 1.13 | 37 | 1.02 | 1.09 | 1.12 |

### Wrong choices (the chosen implementation more than 10% slower than the other)

`work` is the unit of the tuning tables: `n` for vectors, `n^2` for `gemv`, `gemvNew`, `ger`, `n^3` for
`gemm`, `gemmNew`.

| op | layout | prec | n | work | generic | compiled | default | tuned | default chose | tuned chose |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| sum | contig | f32 | 256 | 256 | 93.5 ns | 46.3 ns | 97.1 ns | 68.1 ns | **generic** (2.02x) | **generic** (2.02x) |
| dot | contig | f32 | 256 | 256 | 127 ns | 79.2 ns | 144 ns | 70.6 ns | **generic** (1.60x) | compiled |
| axpy | contig | f32 | 64 | 64 | 46.6 ns | 39.4 ns | 39.2 ns | 50.4 ns | compiled | **generic** (1.18x) |
| axpySelf | contig | f32 | 64 | 64 | 47.6 ns | 36.7 ns | 50.1 ns | 61.9 ns | **generic** (1.30x) | **generic** (1.30x) |
| scal | contig | f32 | 64 | 64 | 51.9 ns | 29.9 ns | 39.8 ns | 33.3 ns | **generic** (1.74x) | compiled |
| gemvNew | contig | f32 | 64 | 4096 | 1.57 us | 1.35 us | 1.58 us | 1.35 us | **generic** (1.16x) | compiled |
| sum | strided | f32 | 1000 | 1000 | 504 ns | 274 ns | 511 ns | 288 ns | **generic** (1.84x) | compiled |
| sum | strided | f32 | 10000 | 10000 | 5.12 us | 2.34 us | 5.18 us | 2.45 us | **generic** (2.19x) | compiled |
| sum | strided | f32 | 100000 | 100000 | 52.4 us | 22.7 us | 51.7 us | 24.5 us | **generic** (2.31x) | compiled |
| sum | strided | f32 | 1000000 | 1000000 | 544 us | 238 us | 544 us | 252 us | **generic** (2.28x) | compiled |
| sum | strided | f32 | 10000000 | 10000000 | 6.92 ms | 4.04 ms | 7.40 ms | 3.55 ms | **generic** (1.71x) | compiled |
| dot | strided | f32 | 256 | 256 | 119 ns | 174 ns | 118 ns | 158 ns | generic | **compiled** (1.46x) |
| dot | strided | f32 | 10000 | 10000 | 5.42 us | 4.80 us | 5.51 us | 6.11 us | **generic** (1.13x) | **generic** (1.13x) |
| dot | strided | f32 | 100000 | 100000 | 67.1 us | 60.9 us | 71.9 us | 55.3 us | **generic** (1.10x) | compiled |
| dot | strided | f32 | 1000000 | 1000000 | 750 us | 653 us | 748 us | 539 us | **generic** (1.15x) | compiled |
| dot | strided | f32 | 10000000 | 10000000 | 7.94 ms | 6.56 ms | 7.46 ms | 6.47 ms | **generic** (1.21x) | compiled |
| axpy | strided | f32 | 256 | 256 | 162 ns | 130 ns | 168 ns | 159 ns | **generic** (1.24x) | **generic** (1.24x) |
| axpy | strided | f32 | 1000 | 1000 | 577 ns | 362 ns | 382 ns | 460 ns | compiled | **generic** (1.59x) |
| axpy | strided | f32 | 10000 | 10000 | 5.80 us | 4.10 us | 4.31 us | 5.33 us | compiled | **generic** (1.42x) |
| axpy | strided | f32 | 100000 | 100000 | 66.9 us | 50.0 us | 49.9 us | 61.2 us | compiled | **generic** (1.34x) |
| axpySelf | strided | f32 | 1000000 | 1000000 | 680 us | 473 us | 474 us | 574 us | compiled | **generic** (1.44x) |
| scal | strided | f32 | 16 | 16 | 8.61 ns | 26.4 ns | 13.4 ns | 17.5 ns | generic | **compiled** (3.06x) |
| scal | strided | f32 | 64 | 64 | 27.7 ns | 40.5 ns | 42.2 ns | 60.8 ns | **compiled** (1.46x) | **compiled** (1.46x) |
| scal | strided | f32 | 256 | 256 | 118 ns | 79.6 ns | 125 ns | 117 ns | **generic** (1.48x) | **generic** (1.48x) |
| mul | strided | f32 | 256 | 256 | 196 ns | 169 ns | 198 ns | 142 ns | **generic** (1.16x) | compiled |
| mul | strided | f32 | 1000 | 1000 | 580 ns | 370 ns | 592 ns | 368 ns | **generic** (1.57x) | compiled |
| mul | strided | f32 | 10000 | 10000 | 5.60 us | 3.60 us | 5.60 us | 3.72 us | **generic** (1.55x) | compiled |
| mul | strided | f32 | 100000 | 100000 | 60.2 us | 45.6 us | 60.9 us | 45.8 us | **generic** (1.32x) | compiled |
| mul | strided | f32 | 1000000 | 1000000 | 608 us | 455 us | 624 us | 441 us | **generic** (1.33x) | compiled |
| mul | strided | f32 | 10000000 | 10000000 | 9.65 ms | 8.45 ms | 9.68 ms | 7.21 ms | **generic** (1.14x) | compiled |
| gemv | strided | f32 | 1000 | 1000000 | 716 us | 631 us | 633 us | 674 us | compiled | **generic** (1.14x) |
| gemv | strided | f32 | 2000 | 4000000 | 2.59 ms | 2.23 ms | 2.16 ms | 2.75 ms | compiled | **generic** (1.16x) |
| axpySelf | colmajor | f32 | 100000 | 100000 | 110 us | 98.8 us | 108 us | 96.8 us | **generic** (1.12x) | compiled |
| axpySelf | colmajor | f32 | 1000000 | 1000000 | 1.16 ms | 1.02 ms | 1.16 ms | 1.00 ms | **generic** (1.13x) | compiled |
| axpySelf | colmajor | f32 | 10000000 | 10000000 | 11.3 ms | 10.1 ms | 11.8 ms | 9.71 ms | **generic** (1.12x) | compiled |
| scal | colmajor | f32 | 1000000 | 1000000 | 932 us | 806 us | 946 us | 734 us | **generic** (1.16x) | compiled |
| scal | colmajor | f32 | 10000000 | 10000000 | 8.06 ms | 6.61 ms | 7.77 ms | 7.78 ms | **generic** (1.22x) | **generic** (1.22x) |
| gemv | colmajor | f32 | 64 | 4096 | 1.52 us | 3.36 us | 1.52 us | 2.96 us | generic | **compiled** (2.22x) |
| gemv | colmajor | f32 | 288 | 82944 | 48.9 us | 55.2 us | 50.6 us | 52.9 us | generic | **compiled** (1.13x) |
| gemv | colmajor | f32 | 1000 | 1000000 | 766 us | 940 us | 951 us | 1.06 ms | **compiled** (1.23x) | **compiled** (1.23x) |
| gemv | colmajor | f32 | 2000 | 4000000 | 2.92 ms | 2.58 ms | 2.44 ms | 2.98 ms | compiled | **generic** (1.13x) |
| gemvNew | colmajor | f32 | 1000 | 1000000 | 769 us | 922 us | 898 us | 891 us | **compiled** (1.20x) | **compiled** (1.20x) |
| sum | contig | f64 | 256 | 256 | 90.3 ns | 51.5 ns | 95.2 ns | 76.4 ns | **generic** (1.75x) | **generic** (1.75x) |
| dot | contig | f64 | 256 | 256 | 140 ns | 99.4 ns | 155 ns | 81.3 ns | **generic** (1.41x) | compiled |
| scal | contig | f64 | 64 | 64 | 34.5 ns | 28.9 ns | 34.3 ns | 35.4 ns | **generic** (1.19x) | **generic** (1.19x) |
| mul | contig | f64 | 64 | 64 | 37.6 ns | 44.0 ns | 47.6 ns | 64.9 ns | **compiled** (1.17x) | **compiled** (1.17x) |
| gemmNew | contig | f64 | 16 | 4096 | 2.19 us | 1.02 us | 872 ns | 1.79 us | compiled | **generic** (2.14x) |
| sum | strided | f64 | 64 | 64 | 18.5 ns | 69.9 ns | 53.4 ns | 15.5 ns | **compiled** (3.78x) | generic |
| sum | strided | f64 | 1000 | 1000 | 483 ns | 234 ns | 496 ns | 254 ns | **generic** (2.06x) | compiled |
| sum | strided | f64 | 10000 | 10000 | 5.18 us | 2.04 us | 5.26 us | 2.15 us | **generic** (2.54x) | compiled |
| sum | strided | f64 | 100000 | 100000 | 52.1 us | 21.2 us | 54.6 us | 23.0 us | **generic** (2.45x) | compiled |
| sum | strided | f64 | 1000000 | 1000000 | 543 us | 243 us | 630 us | 259 us | **generic** (2.24x) | compiled |
| sum | strided | f64 | 10000000 | 10000000 | 8.15 ms | 7.09 ms | 8.36 ms | 6.12 ms | **generic** (1.15x) | compiled |
| dot | strided | f64 | 256 | 256 | 115 ns | 148 ns | 123 ns | 163 ns | generic | **compiled** (1.29x) |
| dot | strided | f64 | 1000 | 1000 | 523 ns | 426 ns | 549 ns | 681 ns | **generic** (1.23x) | **generic** (1.23x) |
| dot | strided | f64 | 10000 | 10000 | 5.51 us | 4.64 us | 6.70 us | 4.91 us | **generic** (1.19x) | compiled |
| dot | strided | f64 | 100000 | 100000 | 74.0 us | 66.2 us | 78.7 us | 56.4 us | **generic** (1.12x) | compiled |
| axpy | strided | f64 | 256 | 256 | 156 ns | 134 ns | 166 ns | 172 ns | **generic** (1.17x) | **generic** (1.17x) |
| axpy | strided | f64 | 100000 | 100000 | 88.2 us | 101 us | 105 us | 109 us | **compiled** (1.15x) | **compiled** (1.15x) |
| scal | strided | f64 | 64 | 64 | 29.4 ns | 40.7 ns | 33.4 ns | 46.2 ns | generic | **compiled** (1.39x) |
| scal | strided | f64 | 256 | 256 | 127 ns | 91.5 ns | 153 ns | 113 ns | **generic** (1.39x) | **generic** (1.39x) |
| mul | strided | f64 | 256 | 256 | 173 ns | 137 ns | 167 ns | 140 ns | **generic** (1.26x) | compiled |
| mul | strided | f64 | 1000 | 1000 | 567 ns | 346 ns | 575 ns | 379 ns | **generic** (1.64x) | compiled |
| mul | strided | f64 | 10000 | 10000 | 6.01 us | 4.15 us | 6.00 us | 4.02 us | **generic** (1.45x) | compiled |
| gemv | strided | f64 | 1000 | 1000000 | 744 us | 517 us | 491 us | 807 us | compiled | **generic** (1.44x) |
| gemv | strided | f64 | 2000 | 4000000 | 2.71 ms | 2.11 ms | 2.12 ms | 3.03 ms | compiled | **generic** (1.28x) |
| gemvNew | strided | f64 | 288 | 82944 | 58.0 us | 50.9 us | 65.3 us | 35.0 us | **generic** (1.14x) | compiled |
| axpySelf | colmajor | f64 | 10000 | 10000 | 11.5 us | 10.2 us | 11.1 us | 9.67 us | **generic** (1.12x) | compiled |
| axpySelf | colmajor | f64 | 100000 | 100000 | 114 us | 97.0 us | 117 us | 93.0 us | **generic** (1.17x) | compiled |
| axpySelf | colmajor | f64 | 1000000 | 1000000 | 1.15 ms | 966 us | 1.15 ms | 936 us | **generic** (1.19x) | compiled |
| axpySelf | colmajor | f64 | 10000000 | 10000000 | 13.3 ms | 11.2 ms | 15.1 ms | 9.10 ms | **generic** (1.18x) | compiled |
| scal | colmajor | f64 | 100000 | 100000 | 89.7 us | 79.3 us | 93.8 us | 68.4 us | **generic** (1.13x) | compiled |
| gemv | colmajor | f64 | 64 | 4096 | 1.52 us | 3.16 us | 1.67 us | 2.38 us | generic | **compiled** (2.09x) |
| gemv | colmajor | f64 | 288 | 82944 | 68.4 us | 79.4 us | 68.3 us | 78.7 us | generic | **compiled** (1.16x) |
| gemv | colmajor | f64 | 2000 | 4000000 | 6.32 ms | 5.25 ms | 5.17 ms | 6.20 ms | compiled | **generic** (1.20x) |
| gemvNew | colmajor | f64 | 288 | 82944 | 61.6 us | 74.3 us | 66.8 us | 76.7 us | generic | **compiled** (1.21x) |

## Against OpenBLAS (one thread)

`ours` is the tuned `auto` (the default `auto` where there is no tuned row); `ours / blas` above 1 means
OpenBLAS is faster. The largest two sizes of every operation, and `gemm` at every size.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| dot | contig | f32 | 1000000 | 132 us | 147 us | 0.90 |
| dot | contig | f32 | 10000000 | 2.70 ms | 2.74 ms | 0.99 |
| axpy | contig | f32 | 1000000 | 206 us | 226 us | 0.91 |
| axpy | contig | f32 | 10000000 | 2.95 ms | 3.18 ms | 0.93 |
| axpySelf | contig | f32 | 1000000 | 213 us | 219 us | 0.97 |
| axpySelf | contig | f32 | 10000000 | 3.00 ms | 3.22 ms | 0.93 |
| scal | contig | f32 | 1000000 | 163 us | 161 us | 1.01 |
| scal | contig | f32 | 10000000 | 1.86 ms | 1.77 ms | 1.05 |
| gemv | contig | f32 | 1000 | 92.5 us | 67.0 us | 1.38 |
| gemv | contig | f32 | 2000 | 367 us | 383 us | 0.96 |
| gemvNew | contig | f32 | 1000 | 94.3 us | 68.8 us | 1.37 |
| gemvNew | contig | f32 | 2000 | 366 us | 384 us | 0.95 |
| ger | contig | f32 | 1000 | 168 us | 178 us | 0.94 |
| ger | contig | f32 | 2000 | 688 us | 850 us | 0.81 |
| gemm | contig | f32 | 4 | 90.6 ns | 98.0 ns | 0.92 |
| gemm | contig | f32 | 16 | 2.14 us | 242 ns | 8.85 |
| gemm | contig | f32 | 64 | 8.86 us | 6.78 us | 1.31 |
| gemm | contig | f32 | 288 | 512 us | 492 us | 1.04 |
| gemm | contig | f32 | 1000 | 21.0 ms | 19.4 ms | 1.08 |
| gemm | contig | f32 | 2000 | 220 ms | 167 ms | 1.32 |
| gemmNew | contig | f32 | 4 | 332 ns | 62.2 ns | 5.34 |
| gemmNew | contig | f32 | 16 | 1.25 us | 223 ns | 5.62 |
| gemmNew | contig | f32 | 64 | 9.08 us | 6.40 us | 1.42 |
| gemmNew | contig | f32 | 288 | 607 us | 483 us | 1.26 |
| gemmNew | contig | f32 | 1000 | 26.6 ms | 19.9 ms | 1.34 |
| gemmNew | contig | f32 | 2000 | 177 ms | 164 ms | 1.08 |
| dot | strided | f32 | 1000000 | 539 us | 535 us | 1.01 |
| dot | strided | f32 | 10000000 | 6.47 ms | 7.67 ms | 0.84 |
| axpy | strided | f32 | 1000000 | 625 us | 584 us | 1.07 |
| axpy | strided | f32 | 10000000 | 8.57 ms | 7.92 ms | 1.08 |
| axpySelf | strided | f32 | 1000000 | 574 us | 587 us | 0.98 |
| axpySelf | strided | f32 | 10000000 | 8.38 ms | 7.82 ms | 1.07 |
| scal | strided | f32 | 1000000 | 334 us | 397 us | 0.84 |
| scal | strided | f32 | 10000000 | 4.93 ms | 5.39 ms | 0.91 |
| gemv | strided | f32 | 1000 | 674 us | 93.0 us | 7.24 |
| gemv | strided | f32 | 2000 | 2.75 ms | 379 us | 7.25 |
| gemvNew | strided | f32 | 1000 | 519 us | 95.7 us | 5.42 |
| gemvNew | strided | f32 | 2000 | 2.46 ms | 366 us | 6.72 |
| ger | strided | f32 | 1000 | 363 us | 241 us | 1.50 |
| ger | strided | f32 | 2000 | 1.52 ms | 877 us | 1.73 |
| gemm | strided | f32 | 4 | 96.3 ns | 83.8 ns | 1.15 |
| gemm | strided | f32 | 16 | 2.27 us | 233 ns | 9.74 |
| gemm | strided | f32 | 64 | 49.0 us | 6.25 us | 7.85 |
| gemm | strided | f32 | 288 | 1.31 ms | 503 us | 2.60 |
| gemm | strided | f32 | 1000 | 35.8 ms | 24.5 ms | 1.46 |
| gemm | strided | f32 | 2000 | 213 ms | 163 ms | 1.31 |
| gemmNew | strided | f32 | 4 | 373 ns | 70.3 ns | 5.31 |
| gemmNew | strided | f32 | 16 | 3.00 us | 203 ns | 14.79 |
| gemmNew | strided | f32 | 64 | 48.2 us | 6.12 us | 7.87 |
| gemmNew | strided | f32 | 288 | 1.32 ms | 512 us | 2.58 |
| gemmNew | strided | f32 | 1000 | 36.1 ms | 25.3 ms | 1.43 |
| gemmNew | strided | f32 | 2000 | 205 ms | 161 ms | 1.28 |
| dot | colmajor | f32 | 1000000 | 1.22 ms | 132 us | 9.21 |
| dot | colmajor | f32 | 10000000 | 12.7 ms | 2.81 ms | 4.52 |
| axpy | colmajor | f32 | 1000000 | 1.06 ms | 219 us | 4.84 |
| axpy | colmajor | f32 | 10000000 | 10.8 ms | 3.20 ms | 3.37 |
| axpySelf | colmajor | f32 | 1000000 | 1.00 ms | 214 us | 4.66 |
| axpySelf | colmajor | f32 | 10000000 | 9.71 ms | 3.21 ms | 3.03 |
| scal | colmajor | f32 | 1000000 | 734 us | 164 us | 4.46 |
| scal | colmajor | f32 | 10000000 | 7.78 ms | 1.79 ms | 4.36 |
| gemv | colmajor | f32 | 1000 | 1.06 ms | 84.4 us | 12.60 |
| gemv | colmajor | f32 | 2000 | 2.98 ms | 310 us | 9.59 |
| gemvNew | colmajor | f32 | 1000 | 891 us | 84.9 us | 10.49 |
| gemvNew | colmajor | f32 | 2000 | 2.66 ms | 321 us | 8.28 |
| ger | colmajor | f32 | 1000 | 188 us | 207 us | 0.91 |
| ger | colmajor | f32 | 2000 | 852 us | 754 us | 1.13 |
| gemm | colmajor | f32 | 4 | 121 ns | 91.3 ns | 1.33 |
| gemm | colmajor | f32 | 16 | 2.79 us | 218 ns | 12.80 |
| gemm | colmajor | f32 | 64 | 51.1 us | 6.13 us | 8.34 |
| gemm | colmajor | f32 | 288 | 1.25 ms | 490 us | 2.55 |
| gemm | colmajor | f32 | 1000 | 32.1 ms | 24.4 ms | 1.32 |
| gemm | colmajor | f32 | 2000 | 216 ms | 163 ms | 1.32 |
| gemmNew | colmajor | f32 | 4 | 334 ns | 77.5 ns | 4.31 |
| gemmNew | colmajor | f32 | 16 | 2.51 us | 238 ns | 10.58 |
| gemmNew | colmajor | f32 | 64 | 39.8 us | 6.61 us | 6.03 |
| gemmNew | colmajor | f32 | 288 | 1.06 ms | 485 us | 2.19 |
| gemmNew | colmajor | f32 | 1000 | 28.2 ms | 24.4 ms | 1.15 |
| gemmNew | colmajor | f32 | 2000 | 212 ms | 158 ms | 1.34 |
| dot | contig | f64 | 1000000 | 241 us | 272 us | 0.89 |
| dot | contig | f64 | 10000000 | 5.63 ms | 5.78 ms | 0.97 |
| axpy | contig | f64 | 1000000 | 423 us | 460 us | 0.92 |
| axpy | contig | f64 | 10000000 | 6.68 ms | 6.66 ms | 1.00 |
| axpySelf | contig | f64 | 1000000 | 454 us | 459 us | 0.99 |
| axpySelf | contig | f64 | 10000000 | 6.32 ms | 6.67 ms | 0.95 |
| scal | contig | f64 | 1000000 | 325 us | 328 us | 0.99 |
| scal | contig | f64 | 10000000 | 4.43 ms | 4.27 ms | 1.04 |
| gemv | contig | f64 | 1000 | 166 us | 139 us | 1.20 |
| gemv | contig | f64 | 2000 | 1.08 ms | 929 us | 1.16 |
| gemvNew | contig | f64 | 1000 | 169 us | 154 us | 1.10 |
| gemvNew | contig | f64 | 2000 | 1.02 ms | 959 us | 1.06 |
| ger | contig | f64 | 1000 | 339 us | 421 us | 0.81 |
| ger | contig | f64 | 2000 | 1.41 ms | 1.35 ms | 1.04 |
| gemm | contig | f64 | 4 | 77.4 ns | 104 ns | 0.74 |
| gemm | contig | f64 | 16 | 2.67 us | 389 ns | 6.87 |
| gemm | contig | f64 | 64 | 14.7 us | 13.8 us | 1.07 |
| gemm | contig | f64 | 288 | 1.14 ms | 1.01 ms | 1.14 |
| gemm | contig | f64 | 1000 | 48.6 ms | 50.1 ms | 0.97 |
| gemm | contig | f64 | 2000 | 485 ms | 349 ms | 1.39 |
| gemmNew | contig | f64 | 4 | 316 ns | 71.2 ns | 4.44 |
| gemmNew | contig | f64 | 16 | 1.79 us | 369 ns | 4.85 |
| gemmNew | contig | f64 | 64 | 16.3 us | 13.4 us | 1.22 |
| gemmNew | contig | f64 | 288 | 1.35 ms | 1.00 ms | 1.34 |
| gemmNew | contig | f64 | 1000 | 60.8 ms | 52.2 ms | 1.17 |
| gemmNew | contig | f64 | 2000 | 478 ms | 344 ms | 1.39 |
| dot | strided | f64 | 1000000 | 923 us | 1.10 ms | 0.84 |
| dot | strided | f64 | 10000000 | 12.3 ms | 12.4 ms | 0.99 |
| axpy | strided | f64 | 1000000 | 1.29 ms | 1.24 ms | 1.04 |
| axpy | strided | f64 | 10000000 | 14.2 ms | 14.2 ms | 1.00 |
| axpySelf | strided | f64 | 1000000 | 1.32 ms | 1.45 ms | 0.91 |
| axpySelf | strided | f64 | 10000000 | 15.3 ms | 13.8 ms | 1.11 |
| scal | strided | f64 | 1000000 | 679 us | 899 us | 0.76 |
| scal | strided | f64 | 10000000 | 8.95 ms | 9.32 ms | 0.96 |
| gemv | strided | f64 | 1000 | 807 us | 182 us | 4.44 |
| gemv | strided | f64 | 2000 | 3.03 ms | 975 us | 3.11 |
| gemvNew | strided | f64 | 1000 | 466 us | 182 us | 2.56 |
| gemvNew | strided | f64 | 2000 | 2.43 ms | 995 us | 2.44 |
| ger | strided | f64 | 1000 | 446 us | 445 us | 1.00 |
| ger | strided | f64 | 2000 | 2.37 ms | 1.48 ms | 1.61 |
| gemm | strided | f64 | 4 | 81.0 ns | 88.3 ns | 0.92 |
| gemm | strided | f64 | 16 | 2.34 us | 305 ns | 7.67 |
| gemm | strided | f64 | 64 | 56.0 us | 13.4 us | 4.18 |
| gemm | strided | f64 | 288 | 2.08 ms | 1.10 ms | 1.89 |
| gemm | strided | f64 | 1000 | 69.9 ms | 52.2 ms | 1.34 |
| gemm | strided | f64 | 2000 | 518 ms | 377 ms | 1.37 |
| gemmNew | strided | f64 | 4 | 346 ns | 73.6 ns | 4.70 |
| gemmNew | strided | f64 | 16 | 2.93 us | 288 ns | 10.18 |
| gemmNew | strided | f64 | 64 | 55.2 us | 13.2 us | 4.19 |
| gemmNew | strided | f64 | 288 | 2.04 ms | 1.07 ms | 1.91 |
| gemmNew | strided | f64 | 1000 | 60.5 ms | 51.5 ms | 1.18 |
| gemmNew | strided | f64 | 2000 | 513 ms | 333 ms | 1.54 |
| dot | colmajor | f64 | 1000000 | 1.24 ms | 281 us | 4.43 |
| dot | colmajor | f64 | 10000000 | 13.4 ms | 5.81 ms | 2.31 |
| axpy | colmajor | f64 | 1000000 | 990 us | 461 us | 2.15 |
| axpy | colmajor | f64 | 10000000 | 11.0 ms | 6.89 ms | 1.60 |
| axpySelf | colmajor | f64 | 1000000 | 936 us | 451 us | 2.08 |
| axpySelf | colmajor | f64 | 10000000 | 9.10 ms | 6.74 ms | 1.35 |
| scal | colmajor | f64 | 1000000 | 792 us | 341 us | 2.32 |
| scal | colmajor | f64 | 10000000 | 8.43 ms | 4.55 ms | 1.85 |
| gemv | colmajor | f64 | 1000 | 1.02 ms | 174 us | 5.86 |
| gemv | colmajor | f64 | 2000 | 6.20 ms | 984 us | 6.31 |
| gemvNew | colmajor | f64 | 1000 | 776 us | 176 us | 4.40 |
| gemvNew | colmajor | f64 | 2000 | 5.38 ms | 1.01 ms | 5.30 |
| ger | colmajor | f64 | 1000 | 353 us | 423 us | 0.83 |
| ger | colmajor | f64 | 2000 | 1.85 ms | 1.36 ms | 1.36 |
| gemm | colmajor | f64 | 4 | 98.4 ns | 91.8 ns | 1.07 |
| gemm | colmajor | f64 | 16 | 2.78 us | 313 ns | 8.89 |
| gemm | colmajor | f64 | 64 | 53.4 us | 13.4 us | 3.98 |
| gemm | colmajor | f64 | 288 | 2.03 ms | 1.18 ms | 1.73 |
| gemm | colmajor | f64 | 1000 | 59.0 ms | 52.2 ms | 1.13 |
| gemm | colmajor | f64 | 2000 | 540 ms | 371 ms | 1.46 |
| gemmNew | colmajor | f64 | 4 | 297 ns | 74.1 ns | 4.00 |
| gemmNew | colmajor | f64 | 16 | 2.43 us | 308 ns | 7.89 |
| gemmNew | colmajor | f64 | 64 | 44.5 us | 13.5 us | 3.30 |
| gemmNew | colmajor | f64 | 288 | 1.70 ms | 1.19 ms | 1.42 |
| gemmNew | colmajor | f64 | 1000 | 55.6 ms | 45.7 ms | 1.22 |
| gemmNew | colmajor | f64 | 2000 | 524 ms | 344 ms | 1.52 |

## Kernel problems (what no table fixes)

Found automatically; `Benchmarks/Tuning/README.md` says what each kind means for the kernels. `ours` is the
faster of `generic` and `compiled`.

### Far from OpenBLAS (ours more than 1.5 times its time)

For the vector operations of `colmajor` OpenBLAS runs the contiguous vector (to BLAS the shape `(n/4, 4)`
read column-major is the same entries in another order): the gap is what reading the layout costs.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| scal | contig | f32 | 10000 | 587 ns | 289 ns | 2.03 |
| gemv | contig | f32 | 288 | 11.0 us | 4.39 us | 2.51 |
| gemv | contig | f32 | 1000 | 125 us | 67.0 us | 1.87 |
| gemvNew | contig | f32 | 288 | 11.0 us | 4.26 us | 2.58 |
| gemvNew | contig | f32 | 1000 | 126 us | 68.8 us | 1.83 |
| gemv | strided | f32 | 288 | 49.0 us | 4.15 us | 11.83 |
| gemv | strided | f32 | 1000 | 631 us | 93.0 us | 6.78 |
| gemv | strided | f32 | 2000 | 2.23 ms | 379 us | 5.87 |
| gemvNew | strided | f32 | 288 | 48.0 us | 4.01 us | 11.98 |
| gemvNew | strided | f32 | 1000 | 695 us | 95.7 us | 7.26 |
| gemvNew | strided | f32 | 2000 | 2.65 ms | 366 us | 7.25 |
| ger | strided | f32 | 288 | 30.4 us | 5.89 us | 5.16 |
| ger | strided | f32 | 1000 | 431 us | 241 us | 1.79 |
| ger | strided | f32 | 2000 | 1.90 ms | 877 us | 2.16 |
| gemm | strided | f32 | 64 | 49.0 us | 6.25 us | 7.84 |
| gemm | strided | f32 | 288 | 1.41 ms | 503 us | 2.80 |
| gemmNew | strided | f32 | 64 | 48.0 us | 6.12 us | 7.85 |
| gemmNew | strided | f32 | 288 | 1.37 ms | 512 us | 2.68 |
| dot | colmajor (BLAS: contiguous) | f32 | 10000 | 9.53 us | 970 ns | 9.82 |
| dot | colmajor (BLAS: contiguous) | f32 | 100000 | 97.8 us | 9.39 us | 10.42 |
| dot | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.14 ms | 132 us | 8.62 |
| dot | colmajor (BLAS: contiguous) | f32 | 10000000 | 12.7 ms | 2.81 ms | 4.51 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000 | 9.71 us | 1.22 us | 7.96 |
| axpy | colmajor (BLAS: contiguous) | f32 | 100000 | 97.5 us | 12.1 us | 8.07 |
| axpy | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.02 ms | 219 us | 4.67 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000000 | 12.4 ms | 3.20 ms | 3.89 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000 | 11.1 us | 1.01 us | 10.98 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 100000 | 98.8 us | 10.1 us | 9.80 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.02 ms | 214 us | 4.78 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000000 | 10.1 ms | 3.21 ms | 3.14 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000 | 6.65 us | 308 ns | 21.59 |
| scal | colmajor (BLAS: contiguous) | f32 | 100000 | 75.3 us | 7.41 us | 10.16 |
| scal | colmajor (BLAS: contiguous) | f32 | 1000000 | 806 us | 164 us | 4.90 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000000 | 6.61 ms | 1.79 ms | 3.70 |
| gemv | colmajor | f32 | 288 | 48.9 us | 2.84 us | 17.23 |
| gemv | colmajor | f32 | 1000 | 766 us | 84.4 us | 9.07 |
| gemv | colmajor | f32 | 2000 | 2.58 ms | 310 us | 8.32 |
| gemvNew | colmajor | f32 | 288 | 41.1 us | 2.83 us | 14.49 |
| gemvNew | colmajor | f32 | 1000 | 769 us | 84.9 us | 9.06 |
| gemvNew | colmajor | f32 | 2000 | 3.23 ms | 321 us | 10.08 |
| gemm | colmajor | f32 | 64 | 39.8 us | 6.13 us | 6.49 |
| gemm | colmajor | f32 | 288 | 1.38 ms | 490 us | 2.81 |
| gemmNew | colmajor | f32 | 64 | 40.9 us | 6.61 us | 6.19 |
| gemmNew | colmajor | f32 | 288 | 1.06 ms | 485 us | 2.19 |
| gemv | contig | f64 | 288 | 17.0 us | 8.48 us | 2.01 |
| gemv | contig | f64 | 1000 | 243 us | 139 us | 1.76 |
| gemvNew | contig | f64 | 288 | 19.9 us | 8.73 us | 2.28 |
| gemvNew | contig | f64 | 1000 | 245 us | 154 us | 1.60 |
| gemv | strided | f64 | 288 | 47.5 us | 6.71 us | 7.07 |
| gemv | strided | f64 | 1000 | 517 us | 182 us | 2.84 |
| gemv | strided | f64 | 2000 | 2.11 ms | 975 us | 2.17 |
| gemvNew | strided | f64 | 288 | 50.9 us | 6.69 us | 7.61 |
| gemvNew | strided | f64 | 1000 | 556 us | 182 us | 3.06 |
| gemvNew | strided | f64 | 2000 | 2.22 ms | 995 us | 2.23 |
| ger | strided | f64 | 288 | 33.5 us | 13.5 us | 2.48 |
| ger | strided | f64 | 2000 | 2.79 ms | 1.48 ms | 1.89 |
| gemm | strided | f64 | 64 | 59.0 us | 13.4 us | 4.39 |
| gemm | strided | f64 | 288 | 2.32 ms | 1.10 ms | 2.11 |
| gemm | strided | f64 | 2000 | 567 ms | 377 ms | 1.50 |
| gemmNew | strided | f64 | 64 | 56.8 us | 13.2 us | 4.30 |
| gemmNew | strided | f64 | 288 | 1.81 ms | 1.07 ms | 1.69 |
| dot | colmajor (BLAS: contiguous) | f64 | 10000 | 9.70 us | 1.93 us | 5.03 |
| dot | colmajor (BLAS: contiguous) | f64 | 100000 | 96.3 us | 23.3 us | 4.13 |
| dot | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.22 ms | 281 us | 4.33 |
| dot | colmajor (BLAS: contiguous) | f64 | 10000000 | 12.5 ms | 5.81 ms | 2.16 |
| axpy | colmajor (BLAS: contiguous) | f64 | 10000 | 10.4 us | 2.47 us | 4.22 |
| axpy | colmajor (BLAS: contiguous) | f64 | 100000 | 98.9 us | 39.8 us | 2.49 |
| axpy | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.02 ms | 461 us | 2.22 |
| axpy | colmajor (BLAS: contiguous) | f64 | 10000000 | 13.2 ms | 6.89 ms | 1.91 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000 | 10.2 us | 2.10 us | 4.87 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 100000 | 97.0 us | 37.8 us | 2.57 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 1000000 | 966 us | 451 us | 2.14 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000000 | 11.2 ms | 6.74 ms | 1.67 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000 | 6.84 us | 1.78 us | 3.84 |
| scal | colmajor (BLAS: contiguous) | f64 | 100000 | 79.3 us | 16.3 us | 4.86 |
| scal | colmajor (BLAS: contiguous) | f64 | 1000000 | 815 us | 341 us | 2.39 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000000 | 7.08 ms | 4.55 ms | 1.56 |
| gemv | colmajor | f64 | 288 | 68.4 us | 6.20 us | 11.03 |
| gemv | colmajor | f64 | 1000 | 884 us | 174 us | 5.07 |
| gemv | colmajor | f64 | 2000 | 5.25 ms | 984 us | 5.33 |
| gemvNew | colmajor | f64 | 288 | 61.6 us | 6.49 us | 9.48 |
| gemvNew | colmajor | f64 | 1000 | 842 us | 176 us | 4.77 |
| gemvNew | colmajor | f64 | 2000 | 5.30 ms | 1.01 ms | 5.22 |
| gemm | colmajor | f64 | 64 | 55.3 us | 13.4 us | 4.12 |
| gemm | colmajor | f64 | 288 | 2.31 ms | 1.18 ms | 1.97 |
| gemmNew | colmajor | f64 | 64 | 44.3 us | 13.5 us | 3.29 |

### Matrix products: GFLOP/s by size (a drop at the large sizes: no blocking for the caches)

`2 n^3 / time`; `gemm` with `beta`, `gemmNew` fresh. ours = the faster of the two implementations.

| op | layout | prec | n=4 | n=16 | n=64 | n=288 | n=1000 | n=2000 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gemm | contig | f32 | 1.3 | 4.4 | 62.7 | 96.3 | 69.6 | 74.3 |
| gemm (openblas) | contig | f32 | 1.3 | 33.8 | 77.3 | 97.1 | 103.1 | 95.7 |
| gemm | contig | f64 | 1.7 | 4.2 | 37.1 | 38.3 | 44.3 | 33.8 |
| gemm (openblas) | contig | f64 | 1.2 | 21.1 | 38.1 | 47.5 | 39.9 | 45.8 |
| gemm | strided | f32 | 1.5 | 4.0 | 10.7 | 34.0 | 57.5 | 71.0 |
| gemm (openblas) | strided | f32 | 1.5 | 35.1 | 83.9 | 94.9 | 81.7 | 98.4 |
| gemm | strided | f64 | 1.7 | 4.0 | 8.9 | 20.6 | 39.1 | 28.2 |
| gemm (openblas) | strided | f64 | 1.4 | 26.9 | 39.1 | 43.5 | 38.3 | 42.4 |
| gemm | colmajor | f32 | 1.5 | 4.1 | 13.2 | 34.6 | 59.9 | 72.3 |
| gemm (openblas) | colmajor | f32 | 1.4 | 37.6 | 85.6 | 97.4 | 82.0 | 97.9 |
| gemm | colmajor | f64 | 1.7 | 4.2 | 9.5 | 20.7 | 35.0 | 30.8 |
| gemm (openblas) | colmajor | f64 | 1.4 | 26.2 | 39.0 | 40.6 | 38.3 | 43.1 |
| gemmNew | contig | f32 | 0.4 | 10.0 | 74.7 | 84.2 | 101.8 | 77.2 |
| gemmNew (openblas) | contig | f32 | 2.1 | 36.7 | 82.0 | 98.8 | 100.5 | 97.6 |
| gemmNew | contig | f64 | 0.5 | 8.0 | 38.0 | 37.1 | 45.2 | 34.4 |
| gemmNew (openblas) | contig | f64 | 1.8 | 22.2 | 39.0 | 47.6 | 38.3 | 46.5 |
| gemmNew | strided | f32 | 0.4 | 3.6 | 10.9 | 34.9 | 54.4 | 68.0 |
| gemmNew (openblas) | strided | f32 | 1.8 | 40.4 | 85.7 | 93.4 | 79.1 | 99.6 |
| gemmNew | strided | f64 | 0.5 | 3.1 | 9.2 | 26.4 | 37.2 | 32.8 |
| gemmNew (openblas) | strided | f64 | 1.7 | 28.5 | 39.7 | 44.6 | 38.8 | 48.0 |
| gemmNew | colmajor | f32 | 0.4 | 2.8 | 12.8 | 45.0 | 67.5 | 76.3 |
| gemmNew (openblas) | colmajor | f32 | 1.7 | 34.5 | 79.4 | 98.4 | 81.9 | 101.0 |
| gemmNew | colmajor | f64 | 0.4 | 2.9 | 11.8 | 27.6 | 30.9 | 31.3 |
| gemmNew (openblas) | colmajor | f64 | 1.7 | 26.6 | 38.9 | 40.1 | 43.7 | 46.5 |

### The compiled kernel slower than the generic loop at a large size

A kernel that loses to NumLean's own loops where the work is large: a problem of the kernel or of its
launch (a gather, a walk by strides), not of a threshold.

| op | layout | prec | n | generic | compiled | compiled / generic |
|---|---|---|---:|---:|---:|---:|
| sum | colmajor | f32 | 10000 | 11.7 us | 41.7 us | 3.56 |
| sum | colmajor | f32 | 100000 | 95.6 us | 327 us | 3.42 |
| sum | colmajor | f32 | 1000000 | 904 us | 3.14 ms | 3.47 |
| sum | colmajor | f32 | 10000000 | 9.52 ms | 34.2 ms | 3.60 |
| dot | colmajor | f32 | 10000 | 9.53 us | 36.9 us | 3.87 |
| dot | colmajor | f32 | 100000 | 97.8 us | 362 us | 3.70 |
| dot | colmajor | f32 | 1000000 | 1.14 ms | 4.39 ms | 3.86 |
| dot | colmajor | f32 | 10000000 | 12.7 ms | 48.0 ms | 3.79 |
| axpy | colmajor | f32 | 10000 | 9.71 us | 10.8 us | 1.11 |
| mul | colmajor | f32 | 10000 | 9.20 us | 11.7 us | 1.27 |
| mul | colmajor | f32 | 100000 | 80.7 us | 99.8 us | 1.24 |
| mul | colmajor | f32 | 1000000 | 846 us | 1.03 ms | 1.22 |
| mul | colmajor | f32 | 10000000 | 8.59 ms | 10.4 ms | 1.21 |
| gemv | colmajor | f32 | 288 | 48.9 us | 55.2 us | 1.13 |
| gemv | colmajor | f32 | 1000 | 766 us | 940 us | 1.23 |
| gemvNew | colmajor | f32 | 1000 | 769 us | 922 us | 1.20 |
| axpy | strided | f64 | 100000 | 88.2 us | 101 us | 1.15 |
| sum | colmajor | f64 | 10000 | 11.8 us | 38.7 us | 3.27 |
| sum | colmajor | f64 | 100000 | 90.5 us | 310 us | 3.43 |
| sum | colmajor | f64 | 1000000 | 937 us | 3.20 ms | 3.42 |
| sum | colmajor | f64 | 10000000 | 9.84 ms | 33.8 ms | 3.44 |
| dot | colmajor | f64 | 10000 | 9.70 us | 38.0 us | 3.92 |
| dot | colmajor | f64 | 100000 | 96.3 us | 366 us | 3.80 |
| dot | colmajor | f64 | 1000000 | 1.22 ms | 4.61 ms | 3.79 |
| dot | colmajor | f64 | 10000000 | 12.5 ms | 41.5 ms | 3.31 |
| mul | colmajor | f64 | 10000 | 8.45 us | 10.6 us | 1.26 |
| mul | colmajor | f64 | 100000 | 90.2 us | 100 us | 1.11 |
| gemv | colmajor | f64 | 288 | 68.4 us | 79.4 us | 1.16 |
| gemvNew | colmajor | f64 | 288 | 61.6 us | 74.3 us | 1.21 |

### Dispatch overhead at a large size

`auto` more than 25% slower than the implementation it chose where the call is large: the cost of the
dispatch (the class of the layouts, the look-up) should vanish there. `auto` is measured in another pass
than `generic` and `compiled`, so differences up to the run-to-run noise of the machine (10-20% on a laptop)
are not findings. Tuned table where measured.

| op | layout | prec | n | chosen | auto | auto / chosen |
|---|---|---|---:|---|---:|---:|
| sum | contig | f32 | 1000000 | compiled | 87.2 us | 1.34 |
| gemmNew | contig | f32 | 64 | compiled | 9.08 us | 1.29 |
| gemmNew | contig | f32 | 1000 | compiled | 26.6 ms | 1.35 |
| sum | colmajor | f32 | 100000 | generic | 121 us | 1.27 |
| gemvNew | colmajor | f32 | 288 | compiled | 53.2 us | 1.29 |
| ger | colmajor | f32 | 288 | compiled | 10.8 us | 1.25 |
| gemm | colmajor | f32 | 64 | compiled | 51.1 us | 1.28 |
| sum | contig | f64 | 1000000 | compiled | 178 us | 1.34 |
| gemmNew | contig | f64 | 1000 | compiled | 60.8 ms | 1.37 |
| gemm | strided | f64 | 1000 | compiled | 69.9 ms | 1.37 |
| dot | colmajor | f64 | 100000 | generic | 122 us | 1.27 |

## Every row

| op | layout | prec | n | generic | compiled | auto (default) | auto (tuned) | openblas |
|---|---|---|---:|---:|---:|---:|---:|---:|
| sum | contig | f32 | 1 | 2.99 ns | 587 ns | 4.67 ns | 3.59 ns | - |
| sum | contig | f32 | 4 | 3.00 ns | 48.0 ns | 4.47 ns | 4.04 ns | - |
| sum | contig | f32 | 16 | 4.30 ns | 44.0 ns | 5.72 ns | 5.62 ns | - |
| sum | contig | f32 | 64 | 14.9 ns | 43.0 ns | 16.1 ns | 18.0 ns | - |
| sum | contig | f32 | 256 | 93.5 ns | 46.3 ns | 97.1 ns | 68.1 ns | - |
| sum | contig | f32 | 1000 | 487 ns | 68.7 ns | 78.2 ns | 102 ns | - |
| sum | contig | f32 | 10000 | 6.44 us | 464 ns | 477 ns | 509 ns | - |
| sum | contig | f32 | 100000 | 69.3 us | 5.44 us | 5.55 us | 5.64 us | - |
| sum | contig | f32 | 1000000 | 547 us | 65.0 us | 68.7 us | 87.2 us | - |
| sum | contig | f32 | 10000000 | 5.65 ms | 1.34 ms | 1.30 ms | 1.47 ms | - |
| dot | contig | f32 | 1 | 2.29 ns | 613 ns | 3.44 ns | 3.65 ns | 4.87 ns |
| dot | contig | f32 | 4 | 3.08 ns | 52.6 ns | 4.62 ns | 4.62 ns | 6.33 ns |
| dot | contig | f32 | 16 | 6.46 ns | 50.7 ns | 8.36 ns | 8.36 ns | 16.3 ns |
| dot | contig | f32 | 64 | 23.7 ns | 53.6 ns | 24.7 ns | 24.7 ns | 9.01 ns |
| dot | contig | f32 | 256 | 127 ns | 79.2 ns | 144 ns | 70.6 ns | 13.4 ns |
| dot | contig | f32 | 1000 | 668 ns | 155 ns | 169 ns | 123 ns | 43.7 ns |
| dot | contig | f32 | 10000 | 6.91 us | 1.09 us | 1.03 us | 945 ns | 776 ns |
| dot | contig | f32 | 100000 | 55.8 us | 8.48 us | 8.76 us | 8.86 us | 11.2 us |
| dot | contig | f32 | 1000000 | 574 us | 129 us | 133 us | 132 us | 147 us |
| dot | contig | f32 | 10000000 | 6.23 ms | 2.67 ms | 2.71 ms | 2.70 ms | 2.74 ms |
| axpy | contig | f32 | 1 | 2.98 ns | 807 ns | 4.97 ns | 5.29 ns | 10.8 ns |
| axpy | contig | f32 | 4 | 4.20 ns | 39.3 ns | 5.76 ns | 7.27 ns | 6.45 ns |
| axpy | contig | f32 | 16 | 12.6 ns | 37.7 ns | 12.4 ns | 14.9 ns | 14.0 ns |
| axpy | contig | f32 | 64 | 46.6 ns | 39.4 ns | 39.2 ns | 50.4 ns | 9.50 ns |
| axpy | contig | f32 | 256 | 153 ns | 56.3 ns | 63.1 ns | 66.5 ns | 14.9 ns |
| axpy | contig | f32 | 1000 | 636 ns | 121 ns | 137 ns | 113 ns | 65.8 ns |
| axpy | contig | f32 | 10000 | 7.20 us | 1.45 us | 1.46 us | 1.13 us | 1.00 us |
| axpy | contig | f32 | 100000 | 71.8 us | 13.4 us | 12.6 us | 10.8 us | 12.9 us |
| axpy | contig | f32 | 1000000 | 625 us | 218 us | 218 us | 206 us | 226 us |
| axpy | contig | f32 | 10000000 | 6.41 ms | 3.20 ms | 3.04 ms | 2.95 ms | 3.18 ms |
| axpySelf | contig | f32 | 1 | 3.59 ns | 698 ns | 5.82 ns | 6.04 ns | 5.73 ns |
| axpySelf | contig | f32 | 4 | 5.98 ns | 45.1 ns | 7.91 ns | 7.92 ns | 6.63 ns |
| axpySelf | contig | f32 | 16 | 16.1 ns | 42.5 ns | 16.9 ns | 18.5 ns | 14.0 ns |
| axpySelf | contig | f32 | 64 | 47.6 ns | 36.7 ns | 50.1 ns | 61.9 ns | 9.18 ns |
| axpySelf | contig | f32 | 256 | 154 ns | 52.3 ns | 62.9 ns | 78.9 ns | 15.0 ns |
| axpySelf | contig | f32 | 1000 | 563 ns | 111 ns | 107 ns | 121 ns | 41.5 ns |
| axpySelf | contig | f32 | 10000 | 5.66 us | 1.11 us | 1.22 us | 1.19 us | 926 ns |
| axpySelf | contig | f32 | 100000 | 72.0 us | 13.8 us | 13.8 us | 11.4 us | 13.0 us |
| axpySelf | contig | f32 | 1000000 | 798 us | 281 us | 264 us | 213 us | 219 us |
| axpySelf | contig | f32 | 10000000 | 6.53 ms | 3.17 ms | 3.19 ms | 3.00 ms | 3.22 ms |
| scal | contig | f32 | 1 | 2.75 ns | 472 ns | 3.35 ns | 3.59 ns | 6.72 ns |
| scal | contig | f32 | 4 | 3.29 ns | 26.0 ns | 5.18 ns | 4.56 ns | 9.58 ns |
| scal | contig | f32 | 16 | 10.8 ns | 30.1 ns | 12.6 ns | 10.3 ns | 11.1 ns |
| scal | contig | f32 | 64 | 51.9 ns | 29.9 ns | 39.8 ns | 33.3 ns | 9.85 ns |
| scal | contig | f32 | 256 | 132 ns | 33.0 ns | 40.6 ns | 40.7 ns | 11.7 ns |
| scal | contig | f32 | 1000 | 448 ns | 58.6 ns | 64.9 ns | 79.9 ns | 32.5 ns |
| scal | contig | f32 | 10000 | 4.24 us | 587 ns | 581 ns | 609 ns | 289 ns |
| scal | contig | f32 | 100000 | 44.7 us | 7.69 us | 7.69 us | 7.92 us | 8.86 us |
| scal | contig | f32 | 1000000 | 565 us | 199 us | 197 us | 163 us | 161 us |
| scal | contig | f32 | 10000000 | 6.04 ms | 1.95 ms | 1.90 ms | 1.86 ms | 1.77 ms |
| mul | contig | f32 | 1 | 3.45 ns | 767 ns | 4.12 ns | 3.63 ns | - |
| mul | contig | f32 | 4 | 4.12 ns | 47.6 ns | 6.15 ns | 5.98 ns | - |
| mul | contig | f32 | 16 | 10.4 ns | 37.2 ns | 14.8 ns | 18.0 ns | - |
| mul | contig | f32 | 64 | 37.6 ns | 36.7 ns | 47.9 ns | 61.0 ns | - |
| mul | contig | f32 | 256 | 153 ns | 51.4 ns | 56.6 ns | 72.6 ns | - |
| mul | contig | f32 | 1000 | 568 ns | 81.6 ns | 92.2 ns | 117 ns | - |
| mul | contig | f32 | 10000 | 11.8 us | 1.35 us | 1.39 us | 1.36 us | - |
| mul | contig | f32 | 100000 | 115 us | 11.6 us | 13.3 us | 11.7 us | - |
| mul | contig | f32 | 1000000 | 676 us | 251 us | 252 us | 227 us | - |
| mul | contig | f32 | 10000000 | 6.53 ms | 3.07 ms | 3.17 ms | 3.02 ms | - |
| gemv | contig | f32 | 4 | 20.5 ns | 1.36 us | 21.6 ns | 21.2 ns | 31.9 ns |
| gemv | contig | f32 | 16 | 128 ns | 1.37 us | 126 ns | 129 ns | 56.9 ns |
| gemv | contig | f32 | 64 | 1.51 us | 1.85 us | 1.52 us | 1.51 us | 251 ns |
| gemv | contig | f32 | 288 | 48.5 us | 11.0 us | 11.2 us | 8.91 us | 4.39 us |
| gemv | contig | f32 | 1000 | 692 us | 125 us | 148 us | 92.5 us | 67.0 us |
| gemv | contig | f32 | 2000 | 3.18 ms | 518 us | 517 us | 367 us | 383 us |
| gemvNew | contig | f32 | 4 | 54.7 ns | 831 ns | 59.4 ns | 60.2 ns | 30.5 ns |
| gemvNew | contig | f32 | 16 | 172 ns | 863 ns | 175 ns | 182 ns | 56.8 ns |
| gemvNew | contig | f32 | 64 | 1.57 us | 1.35 us | 1.58 us | 1.35 us | 234 ns |
| gemvNew | contig | f32 | 288 | 53.2 us | 11.0 us | 11.6 us | 8.60 us | 4.26 us |
| gemvNew | contig | f32 | 1000 | 673 us | 126 us | 137 us | 94.3 us | 68.8 us |
| gemvNew | contig | f32 | 2000 | 2.88 ms | 489 us | 484 us | 366 us | 384 us |
| ger | contig | f32 | 4 | 29.6 ns | 72.8 ns | 30.1 ns | 38.9 ns | 26.4 ns |
| ger | contig | f32 | 16 | 216 ns | 120 ns | 125 ns | 140 ns | 197 ns |
| ger | contig | f32 | 64 | 2.95 us | 385 ns | 397 ns | 416 ns | 429 ns |
| ger | contig | f32 | 288 | 49.7 us | 7.94 us | 7.95 us | 8.24 us | 7.45 us |
| ger | contig | f32 | 1000 | 719 us | 185 us | 200 us | 168 us | 178 us |
| ger | contig | f32 | 2000 | 3.07 ms | 799 us | 826 us | 688 us | 850 us |
| gemm | contig | f32 | 4 | 94.8 ns | 1.54 us | 93.3 ns | 90.6 ns | 98.0 ns |
| gemm | contig | f32 | 16 | 1.98 us | 1.85 us | 1.97 us | 2.14 us | 242 ns |
| gemm | contig | f32 | 64 | 99.1 us | 8.36 us | 8.67 us | 8.86 us | 6.78 us |
| gemm | contig | f32 | 288 | 11.7 ms | 496 us | 497 us | 512 us | 492 us |
| gemm | contig | f32 | 1000 | 754 ms | 28.7 ms | 27.0 ms | 21.0 ms | 19.4 ms |
| gemm | contig | f32 | 2000 | 5.65 s | 215 ms | 180 ms | 220 ms | 167 ms |
| gemmNew | contig | f32 | 4 | 303 ns | 555 ns | 271 ns | 332 ns | 62.2 ns |
| gemmNew | contig | f32 | 16 | 2.26 us | 819 ns | 745 ns | 1.25 us | 223 ns |
| gemmNew | contig | f32 | 64 | 93.2 us | 7.02 us | 7.08 us | 9.08 us | 6.40 us |
| gemmNew | contig | f32 | 288 | 14.0 ms | 567 us | 583 us | 607 us | 483 us |
| gemmNew | contig | f32 | 1000 | 607 ms | 19.7 ms | 23.0 ms | 26.6 ms | 19.9 ms |
| gemmNew | contig | f32 | 2000 | 5.62 s | 207 ms | 176 ms | 177 ms | 164 ms |
| sum | strided | f32 | 1 | 2.43 ns | 471 ns | 3.59 ns | 3.99 ns | - |
| sum | strided | f32 | 4 | 2.50 ns | 43.8 ns | 3.92 ns | 4.16 ns | - |
| sum | strided | f32 | 16 | 4.30 ns | 44.7 ns | 5.63 ns | 5.67 ns | - |
| sum | strided | f32 | 64 | 18.5 ns | 67.0 ns | 20.6 ns | 15.9 ns | - |
| sum | strided | f32 | 256 | 118 ns | 124 ns | 128 ns | 108 ns | - |
| sum | strided | f32 | 1000 | 504 ns | 274 ns | 511 ns | 288 ns | - |
| sum | strided | f32 | 10000 | 5.12 us | 2.34 us | 5.18 us | 2.45 us | - |
| sum | strided | f32 | 100000 | 52.4 us | 22.7 us | 51.7 us | 24.5 us | - |
| sum | strided | f32 | 1000000 | 544 us | 238 us | 544 us | 252 us | - |
| sum | strided | f32 | 10000000 | 6.92 ms | 4.04 ms | 7.40 ms | 3.55 ms | - |
| dot | strided | f32 | 1 | 2.98 ns | 801 ns | 4.47 ns | 4.03 ns | 6.81 ns |
| dot | strided | f32 | 4 | 3.90 ns | 66.3 ns | 5.78 ns | 5.58 ns | 7.00 ns |
| dot | strided | f32 | 16 | 8.29 ns | 74.4 ns | 10.9 ns | 11.2 ns | 13.2 ns |
| dot | strided | f32 | 64 | 25.1 ns | 81.1 ns | 25.9 ns | 31.0 ns | 31.3 ns |
| dot | strided | f32 | 256 | 119 ns | 174 ns | 118 ns | 158 ns | 93.7 ns |
| dot | strided | f32 | 1000 | 538 ns | 520 ns | 534 ns | 683 ns | 372 ns |
| dot | strided | f32 | 10000 | 5.42 us | 4.80 us | 5.51 us | 6.11 us | 3.71 us |
| dot | strided | f32 | 100000 | 67.1 us | 60.9 us | 71.9 us | 55.3 us | 48.0 us |
| dot | strided | f32 | 1000000 | 750 us | 653 us | 748 us | 539 us | 535 us |
| dot | strided | f32 | 10000000 | 7.94 ms | 6.56 ms | 7.46 ms | 6.47 ms | 7.67 ms |
| axpy | strided | f32 | 1 | 2.59 ns | 675 ns | 4.21 ns | 4.21 ns | 6.86 ns |
| axpy | strided | f32 | 4 | 4.52 ns | 43.2 ns | 6.41 ns | 5.94 ns | 7.62 ns |
| axpy | strided | f32 | 16 | 14.8 ns | 54.3 ns | 15.4 ns | 12.3 ns | 13.8 ns |
| axpy | strided | f32 | 64 | 62.7 ns | 83.8 ns | 48.6 ns | 46.3 ns | 29.0 ns |
| axpy | strided | f32 | 256 | 162 ns | 130 ns | 168 ns | 159 ns | 84.4 ns |
| axpy | strided | f32 | 1000 | 577 ns | 362 ns | 382 ns | 460 ns | 320 ns |
| axpy | strided | f32 | 10000 | 5.80 us | 4.10 us | 4.31 us | 5.33 us | 4.56 us |
| axpy | strided | f32 | 100000 | 66.9 us | 50.0 us | 49.9 us | 61.2 us | 58.6 us |
| axpy | strided | f32 | 1000000 | 838 us | 608 us | 631 us | 625 us | 584 us |
| axpy | strided | f32 | 10000000 | 10.4 ms | 8.99 ms | 8.20 ms | 8.57 ms | 7.92 ms |
| axpySelf | strided | f32 | 1 | 3.35 ns | 604 ns | 4.98 ns | 5.24 ns | 6.88 ns |
| axpySelf | strided | f32 | 4 | 4.61 ns | 35.5 ns | 6.32 ns | 6.58 ns | 7.62 ns |
| axpySelf | strided | f32 | 16 | 12.7 ns | 42.0 ns | 15.3 ns | 15.2 ns | 13.8 ns |
| axpySelf | strided | f32 | 64 | 60.3 ns | 78.2 ns | 63.7 ns | 57.9 ns | 28.0 ns |
| axpySelf | strided | f32 | 256 | 200 ns | 190 ns | 220 ns | 158 ns | 85.9 ns |
| axpySelf | strided | f32 | 1000 | 621 ns | 491 ns | 488 ns | 492 ns | 312 ns |
| axpySelf | strided | f32 | 10000 | 5.71 us | 4.36 us | 4.37 us | 4.50 us | 4.86 us |
| axpySelf | strided | f32 | 100000 | 63.3 us | 47.1 us | 47.2 us | 52.7 us | 58.5 us |
| axpySelf | strided | f32 | 1000000 | 680 us | 473 us | 474 us | 574 us | 587 us |
| axpySelf | strided | f32 | 10000000 | 9.37 ms | 8.69 ms | 8.58 ms | 8.38 ms | 7.82 ms |
| scal | strided | f32 | 1 | 3.23 ns | 520 ns | 3.57 ns | 4.25 ns | 6.91 ns |
| scal | strided | f32 | 4 | 2.96 ns | 24.4 ns | 4.36 ns | 5.84 ns | 10.6 ns |
| scal | strided | f32 | 16 | 8.61 ns | 26.4 ns | 13.4 ns | 17.5 ns | 13.7 ns |
| scal | strided | f32 | 64 | 27.7 ns | 40.5 ns | 42.2 ns | 60.8 ns | 19.9 ns |
| scal | strided | f32 | 256 | 118 ns | 79.6 ns | 125 ns | 117 ns | 61.8 ns |
| scal | strided | f32 | 1000 | 514 ns | 306 ns | 319 ns | 325 ns | 248 ns |
| scal | strided | f32 | 10000 | 5.52 us | 3.06 us | 3.16 us | 2.84 us | 3.09 us |
| scal | strided | f32 | 100000 | 45.9 us | 24.1 us | 24.1 us | 25.9 us | 32.4 us |
| scal | strided | f32 | 1000000 | 467 us | 319 us | 319 us | 334 us | 397 us |
| scal | strided | f32 | 10000000 | 5.95 ms | 4.94 ms | 5.02 ms | 4.93 ms | 5.39 ms |
| mul | strided | f32 | 1 | 2.93 ns | 632 ns | 3.37 ns | 3.57 ns | - |
| mul | strided | f32 | 4 | 3.08 ns | 37.0 ns | 4.88 ns | 5.27 ns | - |
| mul | strided | f32 | 16 | 9.60 ns | 40.8 ns | 11.8 ns | 12.2 ns | - |
| mul | strided | f32 | 64 | 46.5 ns | 74.0 ns | 49.5 ns | 40.2 ns | - |
| mul | strided | f32 | 256 | 196 ns | 169 ns | 198 ns | 142 ns | - |
| mul | strided | f32 | 1000 | 580 ns | 370 ns | 592 ns | 368 ns | - |
| mul | strided | f32 | 10000 | 5.60 us | 3.60 us | 5.60 us | 3.72 us | - |
| mul | strided | f32 | 100000 | 60.2 us | 45.6 us | 60.9 us | 45.8 us | - |
| mul | strided | f32 | 1000000 | 608 us | 455 us | 624 us | 441 us | - |
| mul | strided | f32 | 10000000 | 9.65 ms | 8.45 ms | 9.68 ms | 7.21 ms | - |
| gemv | strided | f32 | 4 | 37.2 ns | 1.68 us | 29.8 ns | 27.9 ns | 40.4 ns |
| gemv | strided | f32 | 16 | 140 ns | 1.50 us | 144 ns | 135 ns | 77.7 ns |
| gemv | strided | f32 | 64 | 1.75 us | 3.72 us | 1.62 us | 1.54 us | 237 ns |
| gemv | strided | f32 | 288 | 49.0 us | 52.8 us | 49.0 us | 50.2 us | 4.15 us |
| gemv | strided | f32 | 1000 | 716 us | 631 us | 633 us | 674 us | 93.0 us |
| gemv | strided | f32 | 2000 | 2.59 ms | 2.23 ms | 2.16 ms | 2.75 ms | 379 us |
| gemvNew | strided | f32 | 4 | 84.4 ns | 981 ns | 73.8 ns | 66.1 ns | 46.1 ns |
| gemvNew | strided | f32 | 16 | 192 ns | 998 ns | 189 ns | 182 ns | 78.6 ns |
| gemvNew | strided | f32 | 64 | 1.67 us | 3.15 us | 1.72 us | 1.64 us | 206 ns |
| gemvNew | strided | f32 | 288 | 48.0 us | 50.5 us | 53.3 us | 41.4 us | 4.01 us |
| gemvNew | strided | f32 | 1000 | 802 us | 695 us | 678 us | 519 us | 95.7 us |
| gemvNew | strided | f32 | 2000 | 3.04 ms | 2.65 ms | 2.53 ms | 2.46 ms | 366 us |
| ger | strided | f32 | 4 | 41.8 ns | 93.0 ns | 36.9 ns | 35.9 ns | 35.5 ns |
| ger | strided | f32 | 16 | 230 ns | 199 ns | 201 ns | 207 ns | 207 ns |
| ger | strided | f32 | 64 | 2.95 us | 1.67 us | 1.71 us | 1.71 us | 390 ns |
| ger | strided | f32 | 288 | 52.2 us | 30.4 us | 30.0 us | 30.0 us | 5.89 us |
| ger | strided | f32 | 1000 | 684 us | 431 us | 445 us | 363 us | 241 us |
| ger | strided | f32 | 2000 | 3.10 ms | 1.90 ms | 1.89 ms | 1.52 ms | 877 us |
| gemm | strided | f32 | 4 | 84.9 ns | 3.94 us | 90.6 ns | 96.3 ns | 83.8 ns |
| gemm | strided | f32 | 16 | 2.04 us | 5.78 us | 2.08 us | 2.27 us | 233 ns |
| gemm | strided | f32 | 64 | 114 us | 49.0 us | 49.3 us | 49.0 us | 6.25 us |
| gemm | strided | f32 | 288 | 19.2 ms | 1.41 ms | 1.41 ms | 1.31 ms | 503 us |
| gemm | strided | f32 | 1000 | 611 ms | 34.8 ms | 36.1 ms | 35.8 ms | 24.5 ms |
| gemm | strided | f32 | 2000 | 6.81 s | 225 ms | 206 ms | 213 ms | 163 ms |
| gemmNew | strided | f32 | 4 | 314 ns | 2.90 us | 281 ns | 373 ns | 70.3 ns |
| gemmNew | strided | f32 | 16 | 2.26 us | 4.92 us | 2.61 us | 3.00 us | 203 ns |
| gemmNew | strided | f32 | 64 | 118 us | 48.0 us | 46.6 us | 48.2 us | 6.12 us |
| gemmNew | strided | f32 | 288 | 19.3 ms | 1.37 ms | 1.25 ms | 1.32 ms | 512 us |
| gemmNew | strided | f32 | 1000 | 615 ms | 36.8 ms | 37.5 ms | 36.1 ms | 25.3 ms |
| gemmNew | strided | f32 | 2000 | 6.51 s | 235 ms | 218 ms | 205 ms | 161 ms |
| sum | colmajor | f32 | 1 | 5.62 ns | 731 ns | 7.63 ns | 6.55 ns | - |
| sum | colmajor | f32 | 4 | 4.91 ns | 750 ns | 6.50 ns | 6.66 ns | - |
| sum | colmajor | f32 | 16 | 13.2 ns | 1.15 us | 16.1 ns | 17.4 ns | - |
| sum | colmajor | f32 | 64 | 49.1 ns | 1.29 us | 50.0 ns | 59.7 ns | - |
| sum | colmajor | f32 | 256 | 223 ns | 1.91 us | 230 ns | 303 ns | - |
| sum | colmajor | f32 | 1000 | 1.11 us | 5.19 us | 1.13 us | 1.16 us | - |
| sum | colmajor | f32 | 10000 | 11.7 us | 41.7 us | 11.7 us | 11.7 us | - |
| sum | colmajor | f32 | 100000 | 95.6 us | 327 us | 92.6 us | 121 us | - |
| sum | colmajor | f32 | 1000000 | 904 us | 3.14 ms | 909 us | 1.05 ms | - |
| sum | colmajor | f32 | 10000000 | 9.52 ms | 34.2 ms | 9.78 ms | 9.78 ms | - |
| dot | colmajor | f32 | 1 | 5.86 ns | 770 ns | 7.62 ns | 8.28 ns | 4.95 ns |
| dot | colmajor | f32 | 4 | 6.64 ns | 1.15 us | 8.48 ns | 8.99 ns | 7.92 ns |
| dot | colmajor | f32 | 16 | 21.5 ns | 2.14 us | 23.2 ns | 18.7 ns | 16.3 ns |
| dot | colmajor | f32 | 64 | 78.2 ns | 2.37 us | 82.2 ns | 63.3 ns | 7.68 ns |
| dot | colmajor | f32 | 256 | 268 ns | 2.71 us | 259 ns | 265 ns | 13.0 ns |
| dot | colmajor | f32 | 1000 | 968 ns | 5.13 us | 955 ns | 983 ns | 42.3 ns |
| dot | colmajor | f32 | 10000 | 9.53 us | 36.9 us | 9.53 us | 11.4 us | 970 ns |
| dot | colmajor | f32 | 100000 | 97.8 us | 362 us | 95.1 us | 118 us | 9.39 us |
| dot | colmajor | f32 | 1000000 | 1.14 ms | 4.39 ms | 1.17 ms | 1.22 ms | 132 us |
| dot | colmajor | f32 | 10000000 | 12.7 ms | 48.0 ms | 12.7 ms | 12.7 ms | 2.81 ms |
| axpy | colmajor | f32 | 1 | 4.72 ns | 593 ns | 6.51 ns | 7.15 ns | 5.80 ns |
| axpy | colmajor | f32 | 4 | 6.05 ns | 727 ns | 10.3 ns | 10.9 ns | 8.37 ns |
| axpy | colmajor | f32 | 16 | 24.3 ns | 1.02 us | 26.4 ns | 25.8 ns | 13.9 ns |
| axpy | colmajor | f32 | 64 | 95.1 ns | 1.31 us | 100 ns | 90.3 ns | 8.41 ns |
| axpy | colmajor | f32 | 256 | 346 ns | 1.62 us | 353 ns | 272 ns | 14.5 ns |
| axpy | colmajor | f32 | 1000 | 1.10 us | 2.07 us | 1.00 us | 1.02 us | 65.6 ns |
| axpy | colmajor | f32 | 10000 | 9.71 us | 10.8 us | 10.0 us | 9.68 us | 1.22 us |
| axpy | colmajor | f32 | 100000 | 102 us | 97.5 us | 95.3 us | 95.5 us | 12.1 us |
| axpy | colmajor | f32 | 1000000 | 1.05 ms | 1.02 ms | 1.06 ms | 1.06 ms | 219 us |
| axpy | colmajor | f32 | 10000000 | 12.6 ms | 12.4 ms | 12.9 ms | 10.8 ms | 3.20 ms |
| axpySelf | colmajor | f32 | 1 | 6.19 ns | 535 ns | 9.15 ns | 10.9 ns | 5.62 ns |
| axpySelf | colmajor | f32 | 4 | 7.05 ns | 665 ns | 11.7 ns | 16.6 ns | 8.33 ns |
| axpySelf | colmajor | f32 | 16 | 22.2 ns | 935 ns | 25.6 ns | 24.9 ns | 13.1 ns |
| axpySelf | colmajor | f32 | 64 | 80.2 ns | 1.01 us | 87.8 ns | 101 ns | 8.36 ns |
| axpySelf | colmajor | f32 | 256 | 355 ns | 1.47 us | 381 ns | 310 ns | 14.6 ns |
| axpySelf | colmajor | f32 | 1000 | 1.34 us | 2.36 us | 1.43 us | 1.10 us | 41.4 ns |
| axpySelf | colmajor | f32 | 10000 | 11.7 us | 11.1 us | 11.5 us | 10.5 us | 1.01 us |
| axpySelf | colmajor | f32 | 100000 | 110 us | 98.8 us | 108 us | 96.8 us | 10.1 us |
| axpySelf | colmajor | f32 | 1000000 | 1.16 ms | 1.02 ms | 1.16 ms | 1.00 ms | 214 us |
| axpySelf | colmajor | f32 | 10000000 | 11.3 ms | 10.1 ms | 11.8 ms | 9.71 ms | 3.21 ms |
| scal | colmajor | f32 | 1 | 4.42 ns | 440 ns | 6.60 ns | 6.42 ns | 6.95 ns |
| scal | colmajor | f32 | 4 | 6.59 ns | 645 ns | 14.6 ns | 10.5 ns | 12.4 ns |
| scal | colmajor | f32 | 16 | 25.8 ns | 872 ns | 29.9 ns | 21.9 ns | 9.18 ns |
| scal | colmajor | f32 | 64 | 60.8 ns | 717 ns | 62.6 ns | 75.3 ns | 8.97 ns |
| scal | colmajor | f32 | 256 | 175 ns | 839 ns | 190 ns | 205 ns | 11.5 ns |
| scal | colmajor | f32 | 1000 | 629 ns | 1.26 us | 664 ns | 760 ns | 33.6 ns |
| scal | colmajor | f32 | 10000 | 7.38 us | 6.65 us | 6.96 us | 6.62 us | 308 ns |
| scal | colmajor | f32 | 100000 | 82.3 us | 75.3 us | 85.8 us | 61.7 us | 7.41 us |
| scal | colmajor | f32 | 1000000 | 932 us | 806 us | 946 us | 734 us | 164 us |
| scal | colmajor | f32 | 10000000 | 8.06 ms | 6.61 ms | 7.77 ms | 7.78 ms | 1.79 ms |
| mul | colmajor | f32 | 1 | 5.04 ns | 640 ns | 6.43 ns | 7.83 ns | - |
| mul | colmajor | f32 | 4 | 5.58 ns | 739 ns | 10.3 ns | 15.0 ns | - |
| mul | colmajor | f32 | 16 | 18.6 ns | 957 ns | 24.5 ns | 31.4 ns | - |
| mul | colmajor | f32 | 64 | 60.7 ns | 1.00 us | 66.4 ns | 86.5 ns | - |
| mul | colmajor | f32 | 256 | 218 ns | 1.38 us | 259 ns | 363 ns | - |
| mul | colmajor | f32 | 1000 | 964 ns | 2.39 us | 965 ns | 963 ns | - |
| mul | colmajor | f32 | 10000 | 9.20 us | 11.7 us | 8.98 us | 8.52 us | - |
| mul | colmajor | f32 | 100000 | 80.7 us | 99.8 us | 83.1 us | 83.3 us | - |
| mul | colmajor | f32 | 1000000 | 846 us | 1.03 ms | 923 us | 898 us | - |
| mul | colmajor | f32 | 10000000 | 8.59 ms | 10.4 ms | 8.96 ms | 8.96 ms | - |
| gemv | colmajor | f32 | 4 | 20.4 ns | 1.38 us | 21.6 ns | 31.2 ns | 34.3 ns |
| gemv | colmajor | f32 | 16 | 128 ns | 1.46 us | 127 ns | 186 ns | 42.5 ns |
| gemv | colmajor | f32 | 64 | 1.52 us | 3.36 us | 1.52 us | 2.96 us | 146 ns |
| gemv | colmajor | f32 | 288 | 48.9 us | 55.2 us | 50.6 us | 52.9 us | 2.84 us |
| gemv | colmajor | f32 | 1000 | 766 us | 940 us | 951 us | 1.06 ms | 84.4 us |
| gemv | colmajor | f32 | 2000 | 2.92 ms | 2.58 ms | 2.44 ms | 2.98 ms | 310 us |
| gemvNew | colmajor | f32 | 4 | 54.6 ns | 804 ns | 56.7 ns | 71.0 ns | 33.5 ns |
| gemvNew | colmajor | f32 | 16 | 165 ns | 889 ns | 165 ns | 218 ns | 43.6 ns |
| gemvNew | colmajor | f32 | 64 | 1.49 us | 2.78 us | 1.49 us | 1.95 us | 141 ns |
| gemvNew | colmajor | f32 | 288 | 41.1 us | 41.3 us | 45.3 us | 53.2 us | 2.83 us |
| gemvNew | colmajor | f32 | 1000 | 769 us | 922 us | 898 us | 891 us | 84.9 us |
| gemvNew | colmajor | f32 | 2000 | 3.64 ms | 3.23 ms | 2.97 ms | 2.66 ms | 321 us |
| ger | colmajor | f32 | 4 | 34.0 ns | 76.3 ns | 31.6 ns | 31.8 ns | 32.2 ns |
| ger | colmajor | f32 | 16 | 217 ns | 120 ns | 131 ns | 155 ns | 199 ns |
| ger | colmajor | f32 | 64 | 2.96 us | 439 ns | 445 ns | 561 ns | 376 ns |
| ger | colmajor | f32 | 288 | 54.7 us | 8.62 us | 8.63 us | 10.8 us | 5.83 us |
| ger | colmajor | f32 | 1000 | 1.45 ms | 193 us | 195 us | 188 us | 207 us |
| ger | colmajor | f32 | 2000 | 6.49 ms | 731 us | 884 us | 852 us | 754 us |
| gemm | colmajor | f32 | 4 | 87.2 ns | 4.05 us | 91.7 ns | 121 ns | 91.3 ns |
| gemm | colmajor | f32 | 16 | 2.01 us | 5.60 us | 1.99 us | 2.79 us | 218 ns |
| gemm | colmajor | f32 | 64 | 96.9 us | 39.8 us | 41.0 us | 51.1 us | 6.13 us |
| gemm | colmajor | f32 | 288 | 14.6 ms | 1.38 ms | 1.38 ms | 1.25 ms | 490 us |
| gemm | colmajor | f32 | 1000 | 579 ms | 33.4 ms | 37.9 ms | 32.1 ms | 24.4 ms |
| gemm | colmajor | f32 | 2000 | 5.75 s | 221 ms | 215 ms | 216 ms | 163 ms |
| gemmNew | colmajor | f32 | 4 | 347 ns | 3.40 us | 338 ns | 334 ns | 77.5 ns |
| gemmNew | colmajor | f32 | 16 | 2.93 us | 5.80 us | 2.88 us | 2.51 us | 238 ns |
| gemmNew | colmajor | f32 | 64 | 105 us | 40.9 us | 39.6 us | 39.8 us | 6.61 us |
| gemmNew | colmajor | f32 | 288 | 11.4 ms | 1.06 ms | 1.06 ms | 1.06 ms | 485 us |
| gemmNew | colmajor | f32 | 1000 | 598 ms | 29.6 ms | 30.0 ms | 28.2 ms | 24.4 ms |
| gemmNew | colmajor | f32 | 2000 | 5.22 s | 210 ms | 210 ms | 212 ms | 158 ms |
| sum | contig | f64 | 1 | 2.99 ns | 583 ns | 4.28 ns | 3.60 ns | - |
| sum | contig | f64 | 4 | 2.67 ns | 44.9 ns | 4.19 ns | 4.08 ns | - |
| sum | contig | f64 | 16 | 4.20 ns | 42.7 ns | 5.81 ns | 5.84 ns | - |
| sum | contig | f64 | 64 | 14.0 ns | 43.0 ns | 16.1 ns | 18.0 ns | - |
| sum | contig | f64 | 256 | 90.3 ns | 51.5 ns | 95.2 ns | 76.4 ns | - |
| sum | contig | f64 | 1000 | 528 ns | 92.3 ns | 112 ns | 124 ns | - |
| sum | contig | f64 | 10000 | 6.66 us | 1.11 us | 1.16 us | 1.20 us | - |
| sum | contig | f64 | 100000 | 63.3 us | 9.52 us | 8.98 us | 11.2 us | - |
| sum | contig | f64 | 1000000 | 558 us | 133 us | 137 us | 178 us | - |
| sum | contig | f64 | 10000000 | 6.01 ms | 3.16 ms | 3.13 ms | 3.15 ms | - |
| dot | contig | f64 | 1 | 2.23 ns | 594 ns | 3.24 ns | 3.52 ns | 6.36 ns |
| dot | contig | f64 | 4 | 2.94 ns | 52.0 ns | 4.44 ns | 4.50 ns | 7.65 ns |
| dot | contig | f64 | 16 | 6.45 ns | 51.4 ns | 8.14 ns | 8.13 ns | 9.91 ns |
| dot | contig | f64 | 64 | 22.8 ns | 61.0 ns | 24.8 ns | 23.4 ns | 10.7 ns |
| dot | contig | f64 | 256 | 140 ns | 99.4 ns | 155 ns | 81.3 ns | 23.2 ns |
| dot | contig | f64 | 1000 | 691 ns | 206 ns | 223 ns | 152 ns | 82.1 ns |
| dot | contig | f64 | 10000 | 5.90 us | 1.70 us | 1.71 us | 1.67 us | 1.86 us |
| dot | contig | f64 | 100000 | 57.5 us | 21.5 us | 22.2 us | 21.7 us | 27.8 us |
| dot | contig | f64 | 1000000 | 582 us | 237 us | 239 us | 241 us | 272 us |
| dot | contig | f64 | 10000000 | 7.49 ms | 5.53 ms | 6.01 ms | 5.63 ms | 5.78 ms |
| axpy | contig | f64 | 1 | 2.77 ns | 707 ns | 4.38 ns | 5.03 ns | 5.18 ns |
| axpy | contig | f64 | 4 | 3.88 ns | 37.0 ns | 5.68 ns | 7.35 ns | 7.63 ns |
| axpy | contig | f64 | 16 | 12.6 ns | 37.3 ns | 14.6 ns | 16.6 ns | 9.01 ns |
| axpy | contig | f64 | 64 | 44.1 ns | 43.1 ns | 47.4 ns | 51.4 ns | 10.8 ns |
| axpy | contig | f64 | 256 | 157 ns | 71.6 ns | 78.8 ns | 80.4 ns | 32.3 ns |
| axpy | contig | f64 | 1000 | 705 ns | 213 ns | 224 ns | 173 ns | 127 ns |
| axpy | contig | f64 | 10000 | 7.26 us | 2.83 us | 2.95 us | 2.21 us | 2.38 us |
| axpy | contig | f64 | 100000 | 69.6 us | 45.2 us | 43.6 us | 41.4 us | 48.1 us |
| axpy | contig | f64 | 1000000 | 678 us | 443 us | 436 us | 423 us | 460 us |
| axpy | contig | f64 | 10000000 | 8.91 ms | 6.64 ms | 6.64 ms | 6.68 ms | 6.66 ms |
| axpySelf | contig | f64 | 1 | 3.59 ns | 706 ns | 6.07 ns | 6.10 ns | 5.32 ns |
| axpySelf | contig | f64 | 4 | 5.77 ns | 43.5 ns | 7.93 ns | 7.91 ns | 8.06 ns |
| axpySelf | contig | f64 | 16 | 12.7 ns | 38.2 ns | 14.2 ns | 17.3 ns | 9.10 ns |
| axpySelf | contig | f64 | 64 | 44.2 ns | 40.6 ns | 48.7 ns | 68.5 ns | 10.7 ns |
| axpySelf | contig | f64 | 256 | 153 ns | 70.3 ns | 84.5 ns | 102 ns | 23.5 ns |
| axpySelf | contig | f64 | 1000 | 569 ns | 166 ns | 178 ns | 194 ns | 73.4 ns |
| axpySelf | contig | f64 | 10000 | 6.54 us | 2.62 us | 2.73 us | 2.33 us | 2.49 us |
| axpySelf | contig | f64 | 100000 | 73.9 us | 48.3 us | 51.7 us | 39.2 us | 45.5 us |
| axpySelf | contig | f64 | 1000000 | 754 us | 470 us | 468 us | 454 us | 459 us |
| axpySelf | contig | f64 | 10000000 | 8.55 ms | 6.62 ms | 6.72 ms | 6.32 ms | 6.67 ms |
| scal | contig | f64 | 1 | 2.74 ns | 462 ns | 3.69 ns | 3.45 ns | 5.84 ns |
| scal | contig | f64 | 4 | 3.11 ns | 28.6 ns | 5.27 ns | 4.48 ns | 9.17 ns |
| scal | contig | f64 | 16 | 10.9 ns | 28.7 ns | 12.5 ns | 9.72 ns | 11.0 ns |
| scal | contig | f64 | 64 | 34.5 ns | 28.9 ns | 34.3 ns | 35.4 ns | 10.8 ns |
| scal | contig | f64 | 256 | 123 ns | 38.3 ns | 47.3 ns | 57.5 ns | 17.9 ns |
| scal | contig | f64 | 1000 | 437 ns | 114 ns | 134 ns | 142 ns | 54.9 ns |
| scal | contig | f64 | 10000 | 4.20 us | 1.50 us | 1.55 us | 1.61 us | 1.73 us |
| scal | contig | f64 | 100000 | 43.5 us | 15.7 us | 16.4 us | 15.9 us | 21.5 us |
| scal | contig | f64 | 1000000 | 571 us | 400 us | 433 us | 325 us | 328 us |
| scal | contig | f64 | 10000000 | 7.55 ms | 4.58 ms | 4.43 ms | 4.43 ms | 4.27 ms |
| mul | contig | f64 | 1 | 3.31 ns | 777 ns | 4.12 ns | 3.72 ns | - |
| mul | contig | f64 | 4 | 3.69 ns | 40.2 ns | 5.25 ns | 5.97 ns | - |
| mul | contig | f64 | 16 | 10.0 ns | 36.8 ns | 14.9 ns | 18.5 ns | - |
| mul | contig | f64 | 64 | 37.6 ns | 44.0 ns | 47.6 ns | 64.9 ns | - |
| mul | contig | f64 | 256 | 153 ns | 63.2 ns | 70.0 ns | 90.2 ns | - |
| mul | contig | f64 | 1000 | 584 ns | 176 ns | 187 ns | 178 ns | - |
| mul | contig | f64 | 10000 | 12.0 us | 2.34 us | 2.44 us | 2.66 us | - |
| mul | contig | f64 | 100000 | 121 us | 44.4 us | 51.3 us | 46.1 us | - |
| mul | contig | f64 | 1000000 | 754 us | 501 us | 473 us | 441 us | - |
| mul | contig | f64 | 10000000 | 9.01 ms | 6.61 ms | 6.77 ms | 6.52 ms | - |
| gemv | contig | f64 | 4 | 19.6 ns | 1.35 us | 23.1 ns | 22.6 ns | 36.1 ns |
| gemv | contig | f64 | 16 | 128 ns | 1.43 us | 129 ns | 127 ns | 79.3 ns |
| gemv | contig | f64 | 64 | 1.66 us | 2.49 us | 1.85 us | 1.49 us | 343 ns |
| gemv | contig | f64 | 288 | 51.4 us | 17.0 us | 18.0 us | 13.4 us | 8.48 us |
| gemv | contig | f64 | 1000 | 847 us | 243 us | 240 us | 166 us | 139 us |
| gemv | contig | f64 | 2000 | 3.40 ms | 1.33 ms | 1.40 ms | 1.08 ms | 929 us |
| gemvNew | contig | f64 | 4 | 53.4 ns | 808 ns | 58.3 ns | 62.3 ns | 37.7 ns |
| gemvNew | contig | f64 | 16 | 174 ns | 870 ns | 176 ns | 177 ns | 79.3 ns |
| gemvNew | contig | f64 | 64 | 1.59 us | 1.69 us | 1.63 us | 1.65 us | 341 ns |
| gemvNew | contig | f64 | 288 | 58.4 us | 19.9 us | 20.5 us | 13.4 us | 8.73 us |
| gemvNew | contig | f64 | 1000 | 692 us | 245 us | 248 us | 169 us | 154 us |
| gemvNew | contig | f64 | 2000 | 3.34 ms | 1.20 ms | 1.38 ms | 1.02 ms | 959 us |
| ger | contig | f64 | 4 | 27.7 ns | 67.0 ns | 29.8 ns | 35.5 ns | 28.1 ns |
| ger | contig | f64 | 16 | 212 ns | 111 ns | 112 ns | 123 ns | 99.7 ns |
| ger | contig | f64 | 64 | 3.06 us | 705 ns | 708 ns | 748 ns | 720 ns |
| ger | contig | f64 | 288 | 50.5 us | 17.1 us | 18.6 us | 16.0 us | 13.8 us |
| ger | contig | f64 | 1000 | 770 us | 427 us | 405 us | 339 us | 421 us |
| ger | contig | f64 | 2000 | 3.43 ms | 1.62 ms | 1.57 ms | 1.41 ms | 1.35 ms |
| gemm | contig | f64 | 4 | 74.0 ns | 1.30 us | 72.7 ns | 77.4 ns | 104 ns |
| gemm | contig | f64 | 16 | 1.93 us | 1.99 us | 2.03 us | 2.67 us | 389 ns |
| gemm | contig | f64 | 64 | 99.3 us | 14.1 us | 14.7 us | 14.7 us | 13.8 us |
| gemm | contig | f64 | 288 | 18.1 ms | 1.25 ms | 1.26 ms | 1.14 ms | 1.01 ms |
| gemm | contig | f64 | 1000 | 693 ms | 45.2 ms | 50.1 ms | 48.6 ms | 50.1 ms |
| gemm | contig | f64 | 2000 | 14.2 s | 474 ms | 487 ms | 485 ms | 349 ms |
| gemmNew | contig | f64 | 4 | 249 ns | 501 ns | 242 ns | 316 ns | 71.2 ns |
| gemmNew | contig | f64 | 16 | 2.19 us | 1.02 us | 872 ns | 1.79 us | 369 ns |
| gemmNew | contig | f64 | 64 | 95.2 us | 13.8 us | 14.9 us | 16.3 us | 13.4 us |
| gemmNew | contig | f64 | 288 | 19.2 ms | 1.29 ms | 1.35 ms | 1.35 ms | 1.00 ms |
| gemmNew | contig | f64 | 1000 | 677 ms | 44.3 ms | 52.1 ms | 60.8 ms | 52.2 ms |
| gemmNew | contig | f64 | 2000 | 14.2 s | 465 ms | 486 ms | 478 ms | 344 ms |
| sum | strided | f64 | 1 | 2.23 ns | 437 ns | 3.35 ns | 3.63 ns | - |
| sum | strided | f64 | 4 | 2.44 ns | 42.0 ns | 3.93 ns | 4.04 ns | - |
| sum | strided | f64 | 16 | 4.67 ns | 52.9 ns | 6.98 ns | 5.54 ns | - |
| sum | strided | f64 | 64 | 18.5 ns | 69.9 ns | 53.4 ns | 15.5 ns | - |
| sum | strided | f64 | 256 | 110 ns | 99.6 ns | 102 ns | 96.8 ns | - |
| sum | strided | f64 | 1000 | 483 ns | 234 ns | 496 ns | 254 ns | - |
| sum | strided | f64 | 10000 | 5.18 us | 2.04 us | 5.26 us | 2.15 us | - |
| sum | strided | f64 | 100000 | 52.1 us | 21.2 us | 54.6 us | 23.0 us | - |
| sum | strided | f64 | 1000000 | 543 us | 243 us | 630 us | 259 us | - |
| sum | strided | f64 | 10000000 | 8.15 ms | 7.09 ms | 8.36 ms | 6.12 ms | - |
| dot | strided | f64 | 1 | 2.87 ns | 780 ns | 4.39 ns | 4.08 ns | 7.59 ns |
| dot | strided | f64 | 4 | 3.80 ns | 68.7 ns | 5.67 ns | 5.50 ns | 8.76 ns |
| dot | strided | f64 | 16 | 7.43 ns | 64.0 ns | 9.24 ns | 10.7 ns | 13.4 ns |
| dot | strided | f64 | 64 | 23.5 ns | 80.1 ns | 24.8 ns | 30.1 ns | 25.7 ns |
| dot | strided | f64 | 256 | 115 ns | 148 ns | 123 ns | 163 ns | 81.6 ns |
| dot | strided | f64 | 1000 | 523 ns | 426 ns | 549 ns | 681 ns | 321 ns |
| dot | strided | f64 | 10000 | 5.51 us | 4.64 us | 6.70 us | 4.91 us | 5.31 us |
| dot | strided | f64 | 100000 | 74.0 us | 66.2 us | 78.7 us | 56.4 us | 78.4 us |
| dot | strided | f64 | 1000000 | 1.16 ms | 1.07 ms | 1.08 ms | 923 us | 1.10 ms |
| dot | strided | f64 | 10000000 | 11.9 ms | 11.9 ms | 12.0 ms | 12.3 ms | 12.4 ms |
| axpy | strided | f64 | 1 | 2.44 ns | 634 ns | 3.90 ns | 4.15 ns | 6.35 ns |
| axpy | strided | f64 | 4 | 5.24 ns | 48.6 ns | 6.96 ns | 5.79 ns | 9.02 ns |
| axpy | strided | f64 | 16 | 15.9 ns | 54.9 ns | 16.0 ns | 12.3 ns | 14.2 ns |
| axpy | strided | f64 | 64 | 51.4 ns | 66.1 ns | 42.6 ns | 40.4 ns | 26.6 ns |
| axpy | strided | f64 | 256 | 156 ns | 134 ns | 166 ns | 172 ns | 90.5 ns |
| axpy | strided | f64 | 1000 | 584 ns | 370 ns | 379 ns | 463 ns | 320 ns |
| axpy | strided | f64 | 10000 | 6.77 us | 4.26 us | 4.27 us | 5.18 us | 5.96 us |
| axpy | strided | f64 | 100000 | 88.2 us | 101 us | 105 us | 109 us | 121 us |
| axpy | strided | f64 | 1000000 | 1.45 ms | 1.33 ms | 1.33 ms | 1.29 ms | 1.24 ms |
| axpy | strided | f64 | 10000000 | 15.2 ms | 13.9 ms | 13.8 ms | 14.2 ms | 14.2 ms |
| axpySelf | strided | f64 | 1 | 3.04 ns | 572 ns | 4.70 ns | 5.05 ns | 6.38 ns |
| axpySelf | strided | f64 | 4 | 4.61 ns | 34.7 ns | 6.16 ns | 6.52 ns | 9.34 ns |
| axpySelf | strided | f64 | 16 | 13.1 ns | 49.7 ns | 16.6 ns | 13.8 ns | 14.6 ns |
| axpySelf | strided | f64 | 64 | 54.7 ns | 78.6 ns | 62.5 ns | 48.6 ns | 26.7 ns |
| axpySelf | strided | f64 | 256 | 190 ns | 177 ns | 184 ns | 157 ns | 87.7 ns |
| axpySelf | strided | f64 | 1000 | 584 ns | 476 ns | 473 ns | 494 ns | 320 ns |
| axpySelf | strided | f64 | 10000 | 7.14 us | 4.55 us | 4.65 us | 4.96 us | 6.17 us |
| axpySelf | strided | f64 | 100000 | 83.0 us | 88.0 us | 85.9 us | 102 us | 123 us |
| axpySelf | strided | f64 | 1000000 | 1.29 ms | 1.24 ms | 1.30 ms | 1.32 ms | 1.45 ms |
| axpySelf | strided | f64 | 10000000 | 17.5 ms | 15.0 ms | 14.2 ms | 15.3 ms | 13.8 ms |
| scal | strided | f64 | 1 | 2.84 ns | 473 ns | 3.25 ns | 4.09 ns | 5.83 ns |
| scal | strided | f64 | 4 | 2.61 ns | 23.7 ns | 4.38 ns | 5.93 ns | 8.92 ns |
| scal | strided | f64 | 16 | 8.76 ns | 25.8 ns | 10.0 ns | 13.1 ns | 11.2 ns |
| scal | strided | f64 | 64 | 29.4 ns | 40.7 ns | 33.4 ns | 46.2 ns | 17.5 ns |
| scal | strided | f64 | 256 | 127 ns | 91.5 ns | 153 ns | 113 ns | 51.2 ns |
| scal | strided | f64 | 1000 | 538 ns | 306 ns | 333 ns | 306 ns | 185 ns |
| scal | strided | f64 | 10000 | 5.59 us | 3.22 us | 3.14 us | 3.34 us | 3.75 us |
| scal | strided | f64 | 100000 | 64.2 us | 67.9 us | 66.4 us | 67.6 us | 81.0 us |
| scal | strided | f64 | 1000000 | 664 us | 701 us | 685 us | 679 us | 899 us |
| scal | strided | f64 | 10000000 | 11.0 ms | 9.09 ms | 9.27 ms | 8.95 ms | 9.32 ms |
| mul | strided | f64 | 1 | 2.66 ns | 597 ns | 3.23 ns | 3.49 ns | - |
| mul | strided | f64 | 4 | 3.88 ns | 36.8 ns | 4.72 ns | 5.25 ns | - |
| mul | strided | f64 | 16 | 11.0 ns | 49.4 ns | 14.2 ns | 12.1 ns | - |
| mul | strided | f64 | 64 | 46.4 ns | 74.0 ns | 49.4 ns | 50.6 ns | - |
| mul | strided | f64 | 256 | 173 ns | 137 ns | 167 ns | 140 ns | - |
| mul | strided | f64 | 1000 | 567 ns | 346 ns | 575 ns | 379 ns | - |
| mul | strided | f64 | 10000 | 6.01 us | 4.15 us | 6.00 us | 4.02 us | - |
| mul | strided | f64 | 100000 | 83.1 us | 89.0 us | 85.5 us | 86.5 us | - |
| mul | strided | f64 | 1000000 | 1.29 ms | 1.24 ms | 1.44 ms | 1.09 ms | - |
| mul | strided | f64 | 10000000 | 16.7 ms | 15.9 ms | 16.7 ms | 14.8 ms | - |
| gemv | strided | f64 | 4 | 28.6 ns | 1.31 us | 26.4 ns | 27.0 ns | 43.0 ns |
| gemv | strided | f64 | 16 | 151 ns | 1.70 us | 162 ns | 134 ns | 65.8 ns |
| gemv | strided | f64 | 64 | 1.67 us | 3.52 us | 1.83 us | 1.57 us | 405 ns |
| gemv | strided | f64 | 288 | 51.6 us | 47.5 us | 54.6 us | 46.6 us | 6.71 us |
| gemv | strided | f64 | 1000 | 744 us | 517 us | 491 us | 807 us | 182 us |
| gemv | strided | f64 | 2000 | 2.71 ms | 2.11 ms | 2.12 ms | 3.03 ms | 975 us |
| gemvNew | strided | f64 | 4 | 72.2 ns | 860 ns | 69.9 ns | 64.0 ns | 49.6 ns |
| gemvNew | strided | f64 | 16 | 189 ns | 991 ns | 190 ns | 189 ns | 64.3 ns |
| gemvNew | strided | f64 | 64 | 1.80 us | 2.91 us | 1.82 us | 1.70 us | 375 ns |
| gemvNew | strided | f64 | 288 | 58.0 us | 50.9 us | 65.3 us | 35.0 us | 6.69 us |
| gemvNew | strided | f64 | 1000 | 764 us | 556 us | 555 us | 466 us | 182 us |
| gemvNew | strided | f64 | 2000 | 2.95 ms | 2.22 ms | 2.22 ms | 2.43 ms | 995 us |
| ger | strided | f64 | 4 | 38.0 ns | 80.6 ns | 33.7 ns | 34.7 ns | 37.5 ns |
| ger | strided | f64 | 16 | 222 ns | 184 ns | 200 ns | 201 ns | 89.8 ns |
| ger | strided | f64 | 64 | 2.83 us | 1.74 us | 1.80 us | 1.74 us | 588 ns |
| ger | strided | f64 | 288 | 51.2 us | 33.5 us | 35.1 us | 34.7 us | 13.5 us |
| ger | strided | f64 | 1000 | 768 us | 535 us | 545 us | 446 us | 445 us |
| ger | strided | f64 | 2000 | 3.55 ms | 2.79 ms | 2.65 ms | 2.37 ms | 1.48 ms |
| gemm | strided | f64 | 4 | 73.8 ns | 3.62 us | 74.7 ns | 81.0 ns | 88.3 ns |
| gemm | strided | f64 | 16 | 2.07 us | 5.80 us | 2.15 us | 2.34 us | 305 ns |
| gemm | strided | f64 | 64 | 149 us | 59.0 us | 60.1 us | 56.0 us | 13.4 us |
| gemm | strided | f64 | 288 | 19.0 ms | 2.32 ms | 2.33 ms | 2.08 ms | 1.10 ms |
| gemm | strided | f64 | 1000 | 859 ms | 51.1 ms | 56.6 ms | 69.9 ms | 52.2 ms |
| gemm | strided | f64 | 2000 | 15.1 s | 567 ms | 678 ms | 518 ms | 377 ms |
| gemmNew | strided | f64 | 4 | 259 ns | 2.60 us | 258 ns | 346 ns | 73.6 ns |
| gemmNew | strided | f64 | 16 | 2.66 us | 5.84 us | 2.79 us | 2.93 us | 288 ns |
| gemmNew | strided | f64 | 64 | 143 us | 56.8 us | 56.9 us | 55.2 us | 13.2 us |
| gemmNew | strided | f64 | 288 | 17.5 ms | 1.81 ms | 1.77 ms | 2.04 ms | 1.07 ms |
| gemmNew | strided | f64 | 1000 | 840 ms | 53.7 ms | 56.0 ms | 60.5 ms | 51.5 ms |
| gemmNew | strided | f64 | 2000 | 15.7 s | 487 ms | 506 ms | 513 ms | 333 ms |
| sum | colmajor | f64 | 1 | 4.86 ns | 570 ns | 6.32 ns | 6.32 ns | - |
| sum | colmajor | f64 | 4 | 4.74 ns | 744 ns | 7.16 ns | 8.43 ns | - |
| sum | colmajor | f64 | 16 | 12.9 ns | 1.17 us | 15.7 ns | 19.6 ns | - |
| sum | colmajor | f64 | 64 | 49.3 ns | 1.29 us | 52.1 ns | 66.8 ns | - |
| sum | colmajor | f64 | 256 | 220 ns | 1.99 us | 254 ns | 303 ns | - |
| sum | colmajor | f64 | 1000 | 1.11 us | 5.37 us | 1.17 us | 1.17 us | - |
| sum | colmajor | f64 | 10000 | 11.8 us | 38.7 us | 10.2 us | 11.7 us | - |
| sum | colmajor | f64 | 100000 | 90.5 us | 310 us | 90.7 us | 112 us | - |
| sum | colmajor | f64 | 1000000 | 937 us | 3.20 ms | 926 us | 1.01 ms | - |
| sum | colmajor | f64 | 10000000 | 9.84 ms | 33.8 ms | 10.1 ms | 9.79 ms | - |
| dot | colmajor | f64 | 1 | 5.64 ns | 746 ns | 7.52 ns | 8.28 ns | 5.78 ns |
| dot | colmajor | f64 | 4 | 7.51 ns | 1.35 us | 11.1 ns | 9.37 ns | 8.82 ns |
| dot | colmajor | f64 | 16 | 21.0 ns | 2.17 us | 23.8 ns | 18.7 ns | 8.13 ns |
| dot | colmajor | f64 | 64 | 78.5 ns | 2.28 us | 74.3 ns | 66.1 ns | 9.90 ns |
| dot | colmajor | f64 | 256 | 252 ns | 2.61 us | 249 ns | 256 ns | 22.6 ns |
| dot | colmajor | f64 | 1000 | 941 ns | 5.14 us | 955 ns | 1.07 us | 91.0 ns |
| dot | colmajor | f64 | 10000 | 9.70 us | 38.0 us | 9.82 us | 11.7 us | 1.93 us |
| dot | colmajor | f64 | 100000 | 96.3 us | 366 us | 106 us | 122 us | 23.3 us |
| dot | colmajor | f64 | 1000000 | 1.22 ms | 4.61 ms | 1.26 ms | 1.24 ms | 281 us |
| dot | colmajor | f64 | 10000000 | 12.5 ms | 41.5 ms | 11.3 ms | 13.4 ms | 5.81 ms |
| axpy | colmajor | f64 | 1 | 4.31 ns | 568 ns | 6.32 ns | 6.70 ns | 5.76 ns |
| axpy | colmajor | f64 | 4 | 6.04 ns | 745 ns | 10.2 ns | 9.79 ns | 8.20 ns |
| axpy | colmajor | f64 | 16 | 24.7 ns | 1.18 us | 28.4 ns | 24.1 ns | 7.37 ns |
| axpy | colmajor | f64 | 64 | 91.3 ns | 1.31 us | 97.7 ns | 76.5 ns | 16.1 ns |
| axpy | colmajor | f64 | 256 | 320 ns | 1.43 us | 314 ns | 274 ns | 41.0 ns |
| axpy | colmajor | f64 | 1000 | 992 ns | 1.93 us | 1.01 us | 947 ns | 149 ns |
| axpy | colmajor | f64 | 10000 | 10.4 us | 10.7 us | 10.3 us | 9.94 us | 2.47 us |
| axpy | colmajor | f64 | 100000 | 105 us | 98.9 us | 110 us | 96.8 us | 39.8 us |
| axpy | colmajor | f64 | 1000000 | 1.07 ms | 1.02 ms | 1.27 ms | 990 us | 461 us |
| axpy | colmajor | f64 | 10000000 | 14.2 ms | 13.2 ms | 14.8 ms | 11.0 ms | 6.89 ms |
| axpySelf | colmajor | f64 | 1 | 5.64 ns | 510 ns | 9.16 ns | 13.1 ns | 6.22 ns |
| axpySelf | colmajor | f64 | 4 | 7.43 ns | 674 ns | 13.5 ns | 16.6 ns | 8.40 ns |
| axpySelf | colmajor | f64 | 16 | 26.4 ns | 946 ns | 30.4 ns | 34.3 ns | 7.23 ns |
| axpySelf | colmajor | f64 | 64 | 90.7 ns | 1.21 us | 112 ns | 105 ns | 10.1 ns |
| axpySelf | colmajor | f64 | 256 | 358 ns | 1.47 us | 384 ns | 308 ns | 22.7 ns |
| axpySelf | colmajor | f64 | 1000 | 1.35 us | 2.14 us | 1.22 us | 1.08 us | 86.1 ns |
| axpySelf | colmajor | f64 | 10000 | 11.5 us | 10.2 us | 11.1 us | 9.67 us | 2.10 us |
| axpySelf | colmajor | f64 | 100000 | 114 us | 97.0 us | 117 us | 93.0 us | 37.8 us |
| axpySelf | colmajor | f64 | 1000000 | 1.15 ms | 966 us | 1.15 ms | 936 us | 451 us |
| axpySelf | colmajor | f64 | 10000000 | 13.3 ms | 11.2 ms | 15.1 ms | 9.10 ms | 6.74 ms |
| scal | colmajor | f64 | 1 | 4.54 ns | 481 ns | 7.28 ns | 6.23 ns | 7.14 ns |
| scal | colmajor | f64 | 4 | 6.61 ns | 648 ns | 13.3 ns | 10.5 ns | 9.15 ns |
| scal | colmajor | f64 | 16 | 27.8 ns | 742 ns | 31.5 ns | 30.4 ns | 8.41 ns |
| scal | colmajor | f64 | 64 | 60.0 ns | 699 ns | 60.3 ns | 81.6 ns | 16.0 ns |
| scal | colmajor | f64 | 256 | 205 ns | 840 ns | 225 ns | 200 ns | 17.4 ns |
| scal | colmajor | f64 | 1000 | 654 ns | 1.32 us | 728 ns | 711 ns | 67.0 ns |
| scal | colmajor | f64 | 10000 | 6.84 us | 7.16 us | 8.08 us | 6.74 us | 1.78 us |
| scal | colmajor | f64 | 100000 | 89.7 us | 79.3 us | 93.8 us | 68.4 us | 16.3 us |
| scal | colmajor | f64 | 1000000 | 920 us | 815 us | 815 us | 792 us | 341 us |
| scal | colmajor | f64 | 10000000 | 7.63 ms | 7.08 ms | 7.91 ms | 8.43 ms | 4.55 ms |
| mul | colmajor | f64 | 1 | 4.15 ns | 572 ns | 6.03 ns | 7.55 ns | - |
| mul | colmajor | f64 | 4 | 5.64 ns | 729 ns | 12.5 ns | 15.0 ns | - |
| mul | colmajor | f64 | 16 | 18.3 ns | 968 ns | 26.1 ns | 33.6 ns | - |
| mul | colmajor | f64 | 64 | 59.6 ns | 1.00 us | 70.3 ns | 102 ns | - |
| mul | colmajor | f64 | 256 | 250 ns | 1.49 us | 306 ns | 365 ns | - |
| mul | colmajor | f64 | 1000 | 1.17 us | 2.48 us | 968 ns | 1.09 us | - |
| mul | colmajor | f64 | 10000 | 8.45 us | 10.6 us | 8.34 us | 8.39 us | - |
| mul | colmajor | f64 | 100000 | 90.2 us | 100 us | 94.0 us | 92.3 us | - |
| mul | colmajor | f64 | 1000000 | 895 us | 981 us | 919 us | 915 us | - |
| mul | colmajor | f64 | 10000000 | 10.1 ms | 11.1 ms | 10.7 ms | 10.1 ms | - |
| gemv | colmajor | f64 | 4 | 19.6 ns | 1.20 us | 22.1 ns | 46.1 ns | 31.1 ns |
| gemv | colmajor | f64 | 16 | 123 ns | 1.37 us | 127 ns | 265 ns | 52.1 ns |
| gemv | colmajor | f64 | 64 | 1.52 us | 3.16 us | 1.67 us | 2.38 us | 265 ns |
| gemv | colmajor | f64 | 288 | 68.4 us | 79.4 us | 68.3 us | 78.7 us | 6.20 us |
| gemv | colmajor | f64 | 1000 | 884 us | 898 us | 828 us | 1.02 ms | 174 us |
| gemv | colmajor | f64 | 2000 | 6.32 ms | 5.25 ms | 5.17 ms | 6.20 ms | 984 us |
| gemvNew | colmajor | f64 | 4 | 51.6 ns | 742 ns | 55.1 ns | 71.2 ns | 31.5 ns |
| gemvNew | colmajor | f64 | 16 | 164 ns | 856 ns | 170 ns | 214 ns | 48.0 ns |
| gemvNew | colmajor | f64 | 64 | 1.48 us | 2.61 us | 1.52 us | 1.96 us | 316 ns |
| gemvNew | colmajor | f64 | 288 | 61.6 us | 74.3 us | 66.8 us | 76.7 us | 6.49 us |
| gemvNew | colmajor | f64 | 1000 | 888 us | 842 us | 854 us | 776 us | 176 us |
| gemvNew | colmajor | f64 | 2000 | 7.00 ms | 5.30 ms | 5.41 ms | 5.38 ms | 1.01 ms |
| ger | colmajor | f64 | 4 | 28.6 ns | 69.1 ns | 29.9 ns | 33.4 ns | 31.8 ns |
| ger | colmajor | f64 | 16 | 212 ns | 114 ns | 120 ns | 143 ns | 82.0 ns |
| ger | colmajor | f64 | 64 | 2.93 us | 780 ns | 804 ns | 987 ns | 527 ns |
| ger | colmajor | f64 | 288 | 127 us | 20.5 us | 19.1 us | 21.5 us | 14.1 us |
| ger | colmajor | f64 | 1000 | 1.64 ms | 399 us | 421 us | 353 us | 423 us |
| ger | colmajor | f64 | 2000 | 10.4 ms | 1.83 ms | 1.91 ms | 1.85 ms | 1.36 ms |
| gemm | colmajor | f64 | 4 | 73.9 ns | 3.57 us | 72.7 ns | 98.4 ns | 91.8 ns |
| gemm | colmajor | f64 | 16 | 1.95 us | 5.62 us | 1.96 us | 2.78 us | 313 ns |
| gemm | colmajor | f64 | 64 | 108 us | 55.3 us | 56.8 us | 53.4 us | 13.4 us |
| gemm | colmajor | f64 | 288 | 19.6 ms | 2.31 ms | 2.41 ms | 2.03 ms | 1.18 ms |
| gemm | colmajor | f64 | 1000 | 614 ms | 57.1 ms | 61.0 ms | 59.0 ms | 52.2 ms |
| gemm | colmajor | f64 | 2000 | 8.00 s | 519 ms | 529 ms | 540 ms | 371 ms |
| gemmNew | colmajor | f64 | 4 | 317 ns | 3.34 us | 324 ns | 297 ns | 74.1 ns |
| gemmNew | colmajor | f64 | 16 | 2.81 us | 6.02 us | 2.68 us | 2.43 us | 308 ns |
| gemmNew | colmajor | f64 | 64 | 94.4 us | 44.3 us | 44.4 us | 44.5 us | 13.5 us |
| gemmNew | colmajor | f64 | 288 | 15.5 ms | 1.73 ms | 1.80 ms | 1.70 ms | 1.19 ms |
| gemmNew | colmajor | f64 | 1000 | 595 ms | 64.6 ms | 61.0 ms | 55.6 ms | 45.7 ms |
| gemmNew | colmajor | f64 | 2000 | 7.98 s | 512 ms | 516 ms | 524 ms | 344 ms |
