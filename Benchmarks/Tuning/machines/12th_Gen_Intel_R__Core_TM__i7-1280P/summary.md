## The tables against the best of the two implementations

For every row, `best` is the faster of `generic` and `compiled`. A table's **choice** is the implementation
whose time its `auto` is closer to; the choice is **wrong** when it is more than 10% slower than the other one
(what a better table fixes). **Choice loss** is `chosen / best`, **dispatch** is `auto / chosen` (the cost
of the dispatch itself, which no table removes), **total** is `auto / best`. Geometric means.

| precision | layout | rows | default: wrong | default: choice loss | default: dispatch | default: total | tuned: wrong | tuned: choice loss | tuned: dispatch | tuned: total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | colmajor | 90 | 9 | 1.06 | 1.09 | 1.16 | 5 | 1.02 | 1.12 | 1.14 |
| f32 | contig | 90 | 7 | 1.05 | 1.11 | 1.16 | 3 | 1.02 | 1.13 | 1.15 |
| f32 | strided | 90 | 16 | 1.11 | 1.04 | 1.16 | 8 | 1.04 | 1.04 | 1.08 |
| f64 | colmajor | 90 | 11 | 1.05 | 1.10 | 1.15 | 7 | 1.02 | 1.10 | 1.12 |
| f64 | contig | 90 | 4 | 1.03 | 1.08 | 1.11 | 2 | 1.02 | 1.11 | 1.13 |
| f64 | strided | 90 | 19 | 1.10 | 1.08 | 1.20 | 10 | 1.06 | 1.04 | 1.10 |
| all | all | 540 | 66 | 1.07 | 1.08 | 1.16 | 35 | 1.03 | 1.09 | 1.12 |

### Wrong choices (the chosen implementation more than 10% slower than the other)

`work` is the unit of the tuning tables: `n` for vectors, `n^2` for `gemv`, `gemvNew`, `ger`, `n^3` for
`gemm`, `gemmNew`.

| op | layout | prec | n | work | generic | compiled | default | tuned | default chose | tuned chose |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| sum | contig | f32 | 256 | 256 | 93.4 ns | 45.7 ns | 97.0 ns | 53.4 ns | **generic** (2.04x) | compiled |
| dot | contig | f32 | 256 | 256 | 113 ns | 62.1 ns | 116 ns | 81.2 ns | **generic** (1.82x) | compiled |
| axpy | contig | f32 | 64 | 64 | 58.1 ns | 48.3 ns | 64.8 ns | 45.9 ns | **generic** (1.20x) | compiled |
| axpySelf | contig | f32 | 64 | 64 | 42.8 ns | 35.6 ns | 51.2 ns | 49.8 ns | **generic** (1.20x) | **generic** (1.20x) |
| scal | contig | f32 | 4 | 4 | 5.08 ns | 31.7 ns | 13.2 ns | 5.31 ns | **compiled** (6.23x) | generic |
| scal | contig | f32 | 16 | 16 | 9.36 ns | 23.5 ns | 14.5 ns | 18.0 ns | generic | **compiled** (2.51x) |
| scal | contig | f32 | 64 | 64 | 39.9 ns | 22.8 ns | 42.8 ns | 44.3 ns | **generic** (1.75x) | **generic** (1.75x) |
| gemvNew | contig | f32 | 64 | 4096 | 1.90 us | 1.51 us | 1.72 us | 1.67 us | **generic** (1.26x) | compiled |
| sum | strided | f32 | 1000 | 1000 | 617 ns | 336 ns | 633 ns | 305 ns | **generic** (1.84x) | compiled |
| sum | strided | f32 | 10000 | 10000 | 5.53 us | 2.42 us | 5.26 us | 2.50 us | **generic** (2.28x) | compiled |
| sum | strided | f32 | 100000 | 100000 | 51.7 us | 22.9 us | 51.7 us | 24.5 us | **generic** (2.26x) | compiled |
| sum | strided | f32 | 1000000 | 1000000 | 553 us | 244 us | 544 us | 259 us | **generic** (2.27x) | compiled |
| sum | strided | f32 | 10000000 | 10000000 | 5.87 ms | 3.43 ms | 6.00 ms | 3.50 ms | **generic** (1.71x) | compiled |
| dot | strided | f32 | 100000 | 100000 | 54.7 us | 49.1 us | 54.4 us | 57.4 us | **generic** (1.11x) | **generic** (1.11x) |
| axpy | strided | f32 | 16 | 16 | 11.8 ns | 41.5 ns | 12.0 ns | 25.1 ns | generic | **compiled** (3.50x) |
| axpy | strided | f32 | 64 | 64 | 45.7 ns | 58.0 ns | 39.2 ns | 52.4 ns | generic | **compiled** (1.27x) |
| axpySelf | strided | f32 | 64 | 64 | 49.1 ns | 78.5 ns | 65.1 ns | 71.9 ns | **compiled** (1.60x) | **compiled** (1.60x) |
| axpySelf | strided | f32 | 1000 | 1000 | 602 ns | 476 ns | 476 ns | 593 ns | compiled | **generic** (1.26x) |
| scal | strided | f32 | 256 | 256 | 141 ns | 84.1 ns | 132 ns | 89.1 ns | **generic** (1.68x) | compiled |
| mul | strided | f32 | 256 | 256 | 153 ns | 119 ns | 157 ns | 160 ns | **generic** (1.29x) | **generic** (1.29x) |
| mul | strided | f32 | 1000 | 1000 | 552 ns | 351 ns | 561 ns | 465 ns | **generic** (1.57x) | **generic** (1.57x) |
| mul | strided | f32 | 10000 | 10000 | 6.27 us | 5.06 us | 6.96 us | 5.39 us | **generic** (1.24x) | compiled |
| mul | strided | f32 | 100000 | 100000 | 76.8 us | 60.9 us | 77.2 us | 61.0 us | **generic** (1.26x) | compiled |
| mul | strided | f32 | 1000000 | 1000000 | 744 us | 542 us | 670 us | 607 us | **generic** (1.37x) | compiled |
| mul | strided | f32 | 10000000 | 10000000 | 8.45 ms | 7.61 ms | 8.75 ms | 8.03 ms | **generic** (1.11x) | **generic** (1.11x) |
| gemv | strided | f32 | 288 | 82944 | 53.5 us | 13.2 us | 46.4 us | 11.3 us | **generic** (4.06x) | compiled |
| gemvNew | strided | f32 | 288 | 82944 | 50.2 us | 9.88 us | 44.5 us | 9.97 us | **generic** (5.08x) | compiled |
| sum | colmajor | f32 | 1000 | 1000 | 904 ns | 690 ns | 940 ns | 941 ns | **generic** (1.31x) | **generic** (1.31x) |
| scal | colmajor | f32 | 1000 | 1000 | 1.10 us | 1.51 us | 1.47 us | 991 ns | **compiled** (1.37x) | generic |
| scal | colmajor | f32 | 100000 | 100000 | 74.7 us | 61.0 us | 71.0 us | 74.2 us | **generic** (1.22x) | **generic** (1.22x) |
| scal | colmajor | f32 | 1000000 | 1000000 | 700 us | 633 us | 718 us | 739 us | **generic** (1.11x) | **generic** (1.11x) |
| scal | colmajor | f32 | 10000000 | 10000000 | 6.95 ms | 6.23 ms | 7.11 ms | 7.30 ms | **generic** (1.12x) | **generic** (1.12x) |
| mul | colmajor | f32 | 1000000 | 1000000 | 859 us | 1.06 ms | 1.04 ms | 871 us | **compiled** (1.24x) | generic |
| gemv | colmajor | f32 | 288 | 82944 | 40.4 us | 9.88 us | 40.6 us | 11.3 us | **generic** (4.09x) | compiled |
| gemvNew | colmajor | f32 | 64 | 4096 | 1.93 us | 1.08 us | 1.58 us | 1.55 us | **generic** (1.79x) | **generic** (1.79x) |
| gemvNew | colmajor | f32 | 288 | 82944 | 42.5 us | 8.28 us | 41.4 us | 11.4 us | **generic** (5.14x) | compiled |
| sum | contig | f64 | 256 | 256 | 92.7 ns | 52.0 ns | 98.2 ns | 60.4 ns | **generic** (1.78x) | compiled |
| dot | contig | f64 | 256 | 256 | 113 ns | 70.0 ns | 116 ns | 87.7 ns | **generic** (1.61x) | compiled |
| scal | contig | f64 | 16 | 16 | 8.71 ns | 21.7 ns | 14.0 ns | 18.9 ns | **compiled** (2.49x) | **compiled** (2.49x) |
| scal | contig | f64 | 64 | 64 | 40.2 ns | 24.1 ns | 42.4 ns | 41.7 ns | **generic** (1.66x) | **generic** (1.66x) |
| sum | strided | f64 | 1000 | 1000 | 616 ns | 286 ns | 558 ns | 267 ns | **generic** (2.15x) | compiled |
| sum | strided | f64 | 10000 | 10000 | 5.12 us | 1.99 us | 5.26 us | 2.17 us | **generic** (2.57x) | compiled |
| sum | strided | f64 | 100000 | 100000 | 52.2 us | 21.3 us | 56.2 us | 22.7 us | **generic** (2.45x) | compiled |
| sum | strided | f64 | 1000000 | 1000000 | 536 us | 244 us | 558 us | 276 us | **generic** (2.19x) | compiled |
| sum | strided | f64 | 10000000 | 10000000 | 6.96 ms | 6.33 ms | 7.78 ms | 6.09 ms | **generic** (1.10x) | compiled |
| dot | strided | f64 | 1000 | 1000 | 508 ns | 420 ns | 527 ns | 443 ns | **generic** (1.21x) | compiled |
| dot | strided | f64 | 10000 | 10000 | 5.28 us | 4.13 us | 5.59 us | 4.69 us | **generic** (1.28x) | **generic** (1.28x) |
| dot | strided | f64 | 100000 | 100000 | 57.0 us | 51.6 us | 60.4 us | 60.0 us | **generic** (1.10x) | **generic** (1.10x) |
| axpy | strided | f64 | 4 | 4 | 3.69 ns | 36.6 ns | 5.43 ns | 14.3 ns | generic | **compiled** (9.91x) |
| axpy | strided | f64 | 64 | 64 | 37.2 ns | 57.5 ns | 49.2 ns | 51.3 ns | **compiled** (1.55x) | **compiled** (1.55x) |
| axpy | strided | f64 | 256 | 256 | 182 ns | 137 ns | 201 ns | 123 ns | **generic** (1.33x) | compiled |
| axpySelf | strided | f64 | 256 | 256 | 206 ns | 179 ns | 184 ns | 194 ns | compiled | **generic** (1.15x) |
| axpySelf | strided | f64 | 1000 | 1000 | 569 ns | 456 ns | 517 ns | 612 ns | **generic** (1.25x) | **generic** (1.25x) |
| scal | strided | f64 | 256 | 256 | 126 ns | 79.4 ns | 126 ns | 91.2 ns | **generic** (1.58x) | compiled |
| mul | strided | f64 | 64 | 64 | 36.0 ns | 59.5 ns | 39.1 ns | 51.1 ns | generic | **compiled** (1.65x) |
| mul | strided | f64 | 256 | 256 | 148 ns | 129 ns | 156 ns | 170 ns | **generic** (1.14x) | **generic** (1.14x) |
| mul | strided | f64 | 1000 | 1000 | 551 ns | 351 ns | 568 ns | 463 ns | **generic** (1.57x) | **generic** (1.57x) |
| mul | strided | f64 | 10000 | 10000 | 7.32 us | 5.14 us | 7.84 us | 5.24 us | **generic** (1.42x) | compiled |
| mul | strided | f64 | 1000000 | 1000000 | 1.26 ms | 1.14 ms | 1.28 ms | 1.30 ms | **generic** (1.11x) | **generic** (1.11x) |
| gemv | strided | f64 | 288 | 82944 | 46.9 us | 17.1 us | 42.2 us | 18.0 us | **generic** (2.74x) | compiled |
| gemvNew | strided | f64 | 288 | 82944 | 41.7 us | 15.2 us | 41.2 us | 15.9 us | **generic** (2.74x) | compiled |
| ger | strided | f64 | 2000 | 4000000 | 2.91 ms | 2.41 ms | 3.33 ms | 2.39 ms | **generic** (1.21x) | compiled |
| sum | colmajor | f64 | 1000 | 1000 | 905 ns | 721 ns | 939 ns | 941 ns | **generic** (1.26x) | **generic** (1.26x) |
| axpy | colmajor | f64 | 1000 | 1000 | 935 ns | 1.83 us | 1.08 us | 1.41 us | generic | **compiled** (1.95x) |
| axpy | colmajor | f64 | 100000 | 100000 | 134 us | 119 us | 123 us | 130 us | compiled | **generic** (1.13x) |
| axpy | colmajor | f64 | 1000000 | 1000000 | 1.09 ms | 968 us | 1.07 ms | 1.13 ms | **generic** (1.13x) | **generic** (1.13x) |
| axpy | colmajor | f64 | 10000000 | 10000000 | 11.1 ms | 9.66 ms | 11.8 ms | 11.3 ms | **generic** (1.15x) | **generic** (1.15x) |
| axpySelf | colmajor | f64 | 1000000 | 1000000 | 1.40 ms | 1.24 ms | 1.41 ms | 1.20 ms | **generic** (1.13x) | compiled |
| axpySelf | colmajor | f64 | 10000000 | 10000000 | 12.9 ms | 10.8 ms | 12.5 ms | 11.0 ms | **generic** (1.19x) | compiled |
| scal | colmajor | f64 | 100000 | 100000 | 66.6 us | 59.9 us | 68.5 us | 65.2 us | **generic** (1.11x) | **generic** (1.11x) |
| scal | colmajor | f64 | 10000000 | 10000000 | 7.88 ms | 7.03 ms | 8.26 ms | 6.92 ms | **generic** (1.12x) | compiled |
| mul | colmajor | f64 | 1000000 | 1000000 | 1.08 ms | 1.19 ms | 1.17 ms | 894 us | **compiled** (1.10x) | generic |
| gemv | colmajor | f64 | 288 | 82944 | 53.1 us | 14.3 us | 53.0 us | 16.7 us | **generic** (3.71x) | compiled |
| gemvNew | colmajor | f64 | 64 | 4096 | 1.58 us | 1.18 us | 1.54 us | 1.57 us | **generic** (1.35x) | **generic** (1.35x) |
| gemvNew | colmajor | f64 | 288 | 82944 | 53.4 us | 14.2 us | 54.7 us | 15.8 us | **generic** (3.76x) | compiled |

## Against OpenBLAS (one thread)

`ours` is the tuned `auto` (the default `auto` where there is no tuned row); `ours / blas` above 1 means
OpenBLAS is faster. The largest two sizes of every operation, and `gemm` at every size.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| dot | contig | f32 | 1000000 | 130 us | 130 us | 1.00 |
| dot | contig | f32 | 10000000 | 2.53 ms | 3.20 ms | 0.79 |
| axpy | contig | f32 | 1000000 | 263 us | 221 us | 1.19 |
| axpy | contig | f32 | 10000000 | 3.80 ms | 3.73 ms | 1.02 |
| axpySelf | contig | f32 | 1000000 | 212 us | 244 us | 0.87 |
| axpySelf | contig | f32 | 10000000 | 2.93 ms | 3.75 ms | 0.78 |
| scal | contig | f32 | 1000000 | 172 us | 194 us | 0.89 |
| scal | contig | f32 | 10000000 | 1.67 ms | 2.08 ms | 0.80 |
| gemv | contig | f32 | 1000 | 117 us | 70.3 us | 1.66 |
| gemv | contig | f32 | 2000 | 454 us | 291 us | 1.56 |
| gemvNew | contig | f32 | 1000 | 119 us | 68.1 us | 1.75 |
| gemvNew | contig | f32 | 2000 | 471 us | 292 us | 1.62 |
| ger | contig | f32 | 1000 | 202 us | 181 us | 1.12 |
| ger | contig | f32 | 2000 | 807 us | 742 us | 1.09 |
| gemm | contig | f32 | 4 | 82.1 ns | 86.4 ns | 0.95 |
| gemm | contig | f32 | 16 | 1.80 us | 187 ns | 9.65 |
| gemm | contig | f32 | 64 | 8.86 us | 7.06 us | 1.25 |
| gemm | contig | f32 | 288 | 513 us | 601 us | 0.85 |
| gemm | contig | f32 | 1000 | 24.7 ms | 20.0 ms | 1.24 |
| gemm | contig | f32 | 2000 | 208 ms | 160 ms | 1.30 |
| gemmNew | contig | f32 | 4 | 291 ns | 61.2 ns | 4.76 |
| gemmNew | contig | f32 | 16 | 1.21 us | 177 ns | 6.82 |
| gemmNew | contig | f32 | 64 | 8.60 us | 7.08 us | 1.22 |
| gemmNew | contig | f32 | 288 | 588 us | 578 us | 1.02 |
| gemmNew | contig | f32 | 1000 | 22.2 ms | 19.3 ms | 1.15 |
| gemmNew | contig | f32 | 2000 | 181 ms | 204 ms | 0.89 |
| dot | strided | f32 | 1000000 | 632 us | 574 us | 1.10 |
| dot | strided | f32 | 10000000 | 7.34 ms | 8.60 ms | 0.85 |
| axpy | strided | f32 | 1000000 | 446 us | 659 us | 0.68 |
| axpy | strided | f32 | 10000000 | 7.10 ms | 8.52 ms | 0.83 |
| axpySelf | strided | f32 | 1000000 | 463 us | 700 us | 0.66 |
| axpySelf | strided | f32 | 10000000 | 7.44 ms | 8.57 ms | 0.87 |
| scal | strided | f32 | 1000000 | 345 us | 485 us | 0.71 |
| scal | strided | f32 | 10000000 | 4.86 ms | 6.03 ms | 0.81 |
| gemv | strided | f32 | 1000 | 115 us | 81.1 us | 1.42 |
| gemv | strided | f32 | 2000 | 418 us | 345 us | 1.21 |
| gemvNew | strided | f32 | 1000 | 107 us | 80.0 us | 1.34 |
| gemvNew | strided | f32 | 2000 | 416 us | 342 us | 1.22 |
| ger | strided | f32 | 1000 | 385 us | 209 us | 1.84 |
| ger | strided | f32 | 2000 | 1.56 ms | 819 us | 1.90 |
| gemm | strided | f32 | 4 | 84.9 ns | 71.3 ns | 1.19 |
| gemm | strided | f32 | 16 | 2.17 us | 187 ns | 11.56 |
| gemm | strided | f32 | 64 | 49.1 us | 8.04 us | 6.11 |
| gemm | strided | f32 | 288 | 1.31 ms | 556 us | 2.36 |
| gemm | strided | f32 | 1000 | 33.6 ms | 20.0 ms | 1.68 |
| gemm | strided | f32 | 2000 | 201 ms | 177 ms | 1.13 |
| gemmNew | strided | f32 | 4 | 293 ns | 59.5 ns | 4.92 |
| gemmNew | strided | f32 | 16 | 2.49 us | 173 ns | 14.41 |
| gemmNew | strided | f32 | 64 | 40.5 us | 7.82 us | 5.18 |
| gemmNew | strided | f32 | 288 | 1.15 ms | 511 us | 2.25 |
| gemmNew | strided | f32 | 1000 | 28.5 ms | 19.9 ms | 1.43 |
| gemmNew | strided | f32 | 2000 | 256 ms | 170 ms | 1.51 |
| dot | colmajor | f32 | 1000000 | 130 us | 157 us | 0.83 |
| dot | colmajor | f32 | 10000000 | 2.60 ms | 3.12 ms | 0.83 |
| axpy | colmajor | f32 | 1000000 | 1.21 ms | 261 us | 4.62 |
| axpy | colmajor | f32 | 10000000 | 10.5 ms | 3.43 ms | 3.08 |
| axpySelf | colmajor | f32 | 1000000 | 1.52 ms | 264 us | 5.78 |
| axpySelf | colmajor | f32 | 10000000 | 23.5 ms | 3.35 ms | 7.00 |
| scal | colmajor | f32 | 1000000 | 739 us | 196 us | 3.78 |
| scal | colmajor | f32 | 10000000 | 7.30 ms | 1.80 ms | 4.05 |
| gemv | colmajor | f32 | 1000 | 173 us | 66.2 us | 2.61 |
| gemv | colmajor | f32 | 2000 | 543 us | 298 us | 1.82 |
| gemvNew | colmajor | f32 | 1000 | 168 us | 66.5 us | 2.52 |
| gemvNew | colmajor | f32 | 2000 | 509 us | 299 us | 1.71 |
| ger | colmajor | f32 | 1000 | 171 us | 167 us | 1.03 |
| ger | colmajor | f32 | 2000 | 704 us | 784 us | 0.90 |
| gemm | colmajor | f32 | 4 | 103 ns | 72.7 ns | 1.41 |
| gemm | colmajor | f32 | 16 | 2.66 us | 192 ns | 13.89 |
| gemm | colmajor | f32 | 64 | 52.7 us | 7.75 us | 6.80 |
| gemm | colmajor | f32 | 288 | 1.43 ms | 506 us | 2.82 |
| gemm | colmajor | f32 | 1000 | 38.1 ms | 19.9 ms | 1.92 |
| gemm | colmajor | f32 | 2000 | 205 ms | 199 ms | 1.03 |
| gemmNew | colmajor | f32 | 4 | 311 ns | 61.0 ns | 5.09 |
| gemmNew | colmajor | f32 | 16 | 2.86 us | 216 ns | 13.23 |
| gemmNew | colmajor | f32 | 64 | 49.0 us | 8.34 us | 5.88 |
| gemmNew | colmajor | f32 | 288 | 1.43 ms | 531 us | 2.69 |
| gemmNew | colmajor | f32 | 1000 | 37.4 ms | 19.9 ms | 1.88 |
| gemmNew | colmajor | f32 | 2000 | 218 ms | 164 ms | 1.33 |
| dot | contig | f64 | 1000000 | 233 us | 332 us | 0.70 |
| dot | contig | f64 | 10000000 | 5.22 ms | 6.76 ms | 0.77 |
| axpy | contig | f64 | 1000000 | 540 us | 551 us | 0.98 |
| axpy | contig | f64 | 10000000 | 7.91 ms | 7.26 ms | 1.09 |
| axpySelf | contig | f64 | 1000000 | 425 us | 569 us | 0.75 |
| axpySelf | contig | f64 | 10000000 | 6.64 ms | 7.07 ms | 0.94 |
| scal | contig | f64 | 1000000 | 347 us | 394 us | 0.88 |
| scal | contig | f64 | 10000000 | 3.93 ms | 4.33 ms | 0.91 |
| gemv | contig | f64 | 1000 | 210 us | 136 us | 1.55 |
| gemv | contig | f64 | 2000 | 1.25 ms | 1.14 ms | 1.10 |
| gemvNew | contig | f64 | 1000 | 209 us | 136 us | 1.53 |
| gemvNew | contig | f64 | 2000 | 1.27 ms | 1.17 ms | 1.09 |
| ger | contig | f64 | 1000 | 379 us | 369 us | 1.03 |
| ger | contig | f64 | 2000 | 1.65 ms | 1.56 ms | 1.05 |
| gemm | contig | f64 | 4 | 80.0 ns | 87.8 ns | 0.91 |
| gemm | contig | f64 | 16 | 2.18 us | 309 ns | 7.06 |
| gemm | contig | f64 | 64 | 14.8 us | 16.7 us | 0.89 |
| gemm | contig | f64 | 288 | 1.19 ms | 1.07 ms | 1.11 |
| gemm | contig | f64 | 1000 | 53.2 ms | 41.4 ms | 1.28 |
| gemm | contig | f64 | 2000 | 426 ms | 334 ms | 1.27 |
| gemmNew | contig | f64 | 4 | 279 ns | 57.9 ns | 4.82 |
| gemmNew | contig | f64 | 16 | 1.27 us | 292 ns | 4.35 |
| gemmNew | contig | f64 | 64 | 15.9 us | 15.9 us | 1.00 |
| gemmNew | contig | f64 | 288 | 1.21 ms | 1.04 ms | 1.17 |
| gemmNew | contig | f64 | 1000 | 50.3 ms | 40.9 ms | 1.23 |
| gemmNew | contig | f64 | 2000 | 476 ms | 341 ms | 1.40 |
| dot | strided | f64 | 1000000 | 1.12 ms | 1.43 ms | 0.78 |
| dot | strided | f64 | 10000000 | 13.4 ms | 13.7 ms | 0.97 |
| axpy | strided | f64 | 1000000 | 1.07 ms | 1.65 ms | 0.65 |
| axpy | strided | f64 | 10000000 | 13.1 ms | 15.0 ms | 0.88 |
| axpySelf | strided | f64 | 1000000 | 1.11 ms | 1.70 ms | 0.66 |
| axpySelf | strided | f64 | 10000000 | 13.2 ms | 14.3 ms | 0.92 |
| scal | strided | f64 | 1000000 | 687 us | 1.03 ms | 0.67 |
| scal | strided | f64 | 10000000 | 9.07 ms | 9.35 ms | 0.97 |
| gemv | strided | f64 | 1000 | 198 us | 141 us | 1.41 |
| gemv | strided | f64 | 2000 | 1.17 ms | 990 us | 1.18 |
| gemvNew | strided | f64 | 1000 | 191 us | 143 us | 1.34 |
| gemvNew | strided | f64 | 2000 | 1.13 ms | 991 us | 1.14 |
| ger | strided | f64 | 1000 | 440 us | 382 us | 1.15 |
| ger | strided | f64 | 2000 | 2.39 ms | 1.46 ms | 1.64 |
| gemm | strided | f64 | 4 | 82.5 ns | 69.2 ns | 1.19 |
| gemm | strided | f64 | 16 | 2.32 us | 297 ns | 7.81 |
| gemm | strided | f64 | 64 | 55.9 us | 17.0 us | 3.28 |
| gemm | strided | f64 | 288 | 1.96 ms | 1.06 ms | 1.84 |
| gemm | strided | f64 | 1000 | 61.5 ms | 42.3 ms | 1.45 |
| gemm | strided | f64 | 2000 | 445 ms | 333 ms | 1.34 |
| gemmNew | strided | f64 | 4 | 272 ns | 57.3 ns | 4.75 |
| gemmNew | strided | f64 | 16 | 2.37 us | 316 ns | 7.52 |
| gemmNew | strided | f64 | 64 | 46.6 us | 16.7 us | 2.78 |
| gemmNew | strided | f64 | 288 | 1.74 ms | 1.01 ms | 1.72 |
| gemmNew | strided | f64 | 1000 | 58.2 ms | 41.9 ms | 1.39 |
| gemmNew | strided | f64 | 2000 | 503 ms | 369 ms | 1.36 |
| dot | colmajor | f64 | 1000000 | 240 us | 352 us | 0.68 |
| dot | colmajor | f64 | 10000000 | 5.24 ms | 5.93 ms | 0.88 |
| axpy | colmajor | f64 | 1000000 | 1.13 ms | 562 us | 2.02 |
| axpy | colmajor | f64 | 10000000 | 11.3 ms | 6.70 ms | 1.68 |
| axpySelf | colmajor | f64 | 1000000 | 1.20 ms | 560 us | 2.14 |
| axpySelf | colmajor | f64 | 10000000 | 11.0 ms | 6.70 ms | 1.64 |
| scal | colmajor | f64 | 1000000 | 674 us | 441 us | 1.53 |
| scal | colmajor | f64 | 10000000 | 6.92 ms | 4.15 ms | 1.67 |
| gemv | colmajor | f64 | 1000 | 252 us | 136 us | 1.86 |
| gemv | colmajor | f64 | 2000 | 1.56 ms | 998 us | 1.56 |
| gemvNew | colmajor | f64 | 1000 | 228 us | 140 us | 1.63 |
| gemvNew | colmajor | f64 | 2000 | 2.42 ms | 1.02 ms | 2.37 |
| ger | colmajor | f64 | 1000 | 347 us | 334 us | 1.04 |
| ger | colmajor | f64 | 2000 | 1.46 ms | 1.34 ms | 1.09 |
| gemm | colmajor | f64 | 4 | 102 ns | 71.6 ns | 1.42 |
| gemm | colmajor | f64 | 16 | 2.68 us | 357 ns | 7.50 |
| gemm | colmajor | f64 | 64 | 59.9 us | 15.8 us | 3.80 |
| gemm | colmajor | f64 | 288 | 2.16 ms | 1.06 ms | 2.03 |
| gemm | colmajor | f64 | 1000 | 59.6 ms | 41.1 ms | 1.45 |
| gemm | colmajor | f64 | 2000 | 474 ms | 336 ms | 1.41 |
| gemmNew | colmajor | f64 | 4 | 301 ns | 59.1 ns | 5.09 |
| gemmNew | colmajor | f64 | 16 | 2.85 us | 364 ns | 7.83 |
| gemmNew | colmajor | f64 | 64 | 57.5 us | 14.8 us | 3.89 |
| gemmNew | colmajor | f64 | 288 | 2.15 ms | 1.01 ms | 2.14 |
| gemmNew | colmajor | f64 | 1000 | 71.3 ms | 40.6 ms | 1.76 |
| gemmNew | colmajor | f64 | 2000 | 513 ms | 347 ms | 1.48 |

## Kernel problems (what no table fixes)

Found automatically; `Benchmarks/Tuning/README.md` says what each kind means for the kernels. `ours` is the
faster of `generic` and `compiled`.

### Far from OpenBLAS (ours more than 1.5 times its time)

For the vector operations of `colmajor` OpenBLAS runs the contiguous vector (to BLAS the shape `(n/4, 4)`
read column-major is the same entries in another order): the gap is what reading the layout costs.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| dot | contig | f32 | 10000 | 1.17 us | 775 ns | 1.50 |
| scal | contig | f32 | 10000 | 729 ns | 246 ns | 2.96 |
| gemv | strided | f32 | 288 | 13.2 us | 5.42 us | 2.43 |
| gemvNew | strided | f32 | 288 | 9.88 us | 5.05 us | 1.96 |
| ger | strided | f32 | 288 | 30.5 us | 6.83 us | 4.46 |
| ger | strided | f32 | 1000 | 387 us | 209 us | 1.85 |
| ger | strided | f32 | 2000 | 1.56 ms | 819 us | 1.90 |
| gemm | strided | f32 | 64 | 52.7 us | 8.04 us | 6.55 |
| gemm | strided | f32 | 288 | 1.24 ms | 556 us | 2.23 |
| gemm | strided | f32 | 1000 | 37.9 ms | 20.0 ms | 1.89 |
| gemm | strided | f32 | 2000 | 282 ms | 177 ms | 1.59 |
| gemmNew | strided | f32 | 64 | 38.7 us | 7.82 us | 4.94 |
| gemmNew | strided | f32 | 288 | 1.08 ms | 511 us | 2.11 |
| dot | colmajor (BLAS: contiguous) | f32 | 10000 | 2.01 us | 911 ns | 2.20 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000 | 11.6 us | 1.22 us | 9.53 |
| axpy | colmajor (BLAS: contiguous) | f32 | 100000 | 127 us | 11.7 us | 10.86 |
| axpy | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.06 ms | 261 us | 4.05 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000000 | 9.99 ms | 3.43 ms | 2.91 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000 | 10.4 us | 1.06 us | 9.82 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 100000 | 98.2 us | 10.2 us | 9.63 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.27 ms | 264 us | 4.83 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000000 | 13.0 ms | 3.35 ms | 3.89 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000 | 7.18 us | 302 ns | 23.78 |
| scal | colmajor (BLAS: contiguous) | f32 | 100000 | 61.0 us | 7.03 us | 8.68 |
| scal | colmajor (BLAS: contiguous) | f32 | 1000000 | 633 us | 196 us | 3.24 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000000 | 6.23 ms | 1.80 ms | 3.46 |
| gemv | colmajor | f32 | 288 | 9.88 us | 2.97 us | 3.33 |
| gemv | colmajor | f32 | 1000 | 161 us | 66.2 us | 2.43 |
| gemv | colmajor | f32 | 2000 | 462 us | 298 us | 1.55 |
| gemvNew | colmajor | f32 | 288 | 8.28 us | 2.96 us | 2.80 |
| gemvNew | colmajor | f32 | 1000 | 157 us | 66.5 us | 2.35 |
| gemvNew | colmajor | f32 | 2000 | 459 us | 299 us | 1.54 |
| gemm | colmajor | f32 | 64 | 49.1 us | 7.75 us | 6.34 |
| gemm | colmajor | f32 | 288 | 1.12 ms | 506 us | 2.22 |
| gemm | colmajor | f32 | 1000 | 34.2 ms | 19.9 ms | 1.72 |
| gemmNew | colmajor | f32 | 64 | 43.4 us | 8.34 us | 5.21 |
| gemmNew | colmajor | f32 | 288 | 1.07 ms | 531 us | 2.02 |
| gemmNew | colmajor | f32 | 1000 | 30.5 ms | 19.9 ms | 1.53 |
| gemv | strided | f64 | 288 | 17.1 us | 6.66 us | 2.57 |
| gemvNew | strided | f64 | 288 | 15.2 us | 6.37 us | 2.39 |
| ger | strided | f64 | 288 | 35.5 us | 13.1 us | 2.70 |
| ger | strided | f64 | 2000 | 2.41 ms | 1.46 ms | 1.65 |
| gemm | strided | f64 | 64 | 55.9 us | 17.0 us | 3.29 |
| gemm | strided | f64 | 288 | 1.67 ms | 1.06 ms | 1.57 |
| gemmNew | strided | f64 | 64 | 43.0 us | 16.7 us | 2.57 |
| gemmNew | strided | f64 | 288 | 1.57 ms | 1.01 ms | 1.55 |
| dot | colmajor (BLAS: contiguous) | f64 | 10000 | 2.70 us | 1.76 us | 1.54 |
| axpy | colmajor (BLAS: contiguous) | f64 | 10000 | 11.7 us | 2.15 us | 5.45 |
| axpy | colmajor (BLAS: contiguous) | f64 | 100000 | 119 us | 43.0 us | 2.76 |
| axpy | colmajor (BLAS: contiguous) | f64 | 1000000 | 968 us | 562 us | 1.72 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000 | 10.0 us | 1.72 us | 5.83 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 100000 | 112 us | 41.5 us | 2.71 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.24 ms | 560 us | 2.22 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000000 | 10.8 ms | 6.70 ms | 1.62 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000 | 7.12 us | 1.50 us | 4.75 |
| scal | colmajor (BLAS: contiguous) | f64 | 100000 | 59.9 us | 19.6 us | 3.06 |
| scal | colmajor (BLAS: contiguous) | f64 | 1000000 | 672 us | 441 us | 1.52 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000000 | 7.03 ms | 4.15 ms | 1.69 |
| gemv | colmajor | f64 | 288 | 14.3 us | 6.43 us | 2.22 |
| gemv | colmajor | f64 | 2000 | 1.54 ms | 998 us | 1.54 |
| gemvNew | colmajor | f64 | 288 | 14.2 us | 6.52 us | 2.18 |
| gemm | colmajor | f64 | 64 | 48.2 us | 15.8 us | 3.05 |
| gemm | colmajor | f64 | 288 | 1.70 ms | 1.06 ms | 1.60 |
| gemm | colmajor | f64 | 1000 | 68.7 ms | 41.1 ms | 1.67 |
| gemmNew | colmajor | f64 | 64 | 44.0 us | 14.8 us | 2.98 |
| gemmNew | colmajor | f64 | 288 | 1.53 ms | 1.01 ms | 1.52 |
| gemmNew | colmajor | f64 | 1000 | 62.0 ms | 40.6 ms | 1.52 |

### Matrix products: GFLOP/s by size (a drop at the large sizes: no blocking for the caches)

`2 n^3 / time`; `gemm` with `beta`, `gemmNew` fresh. ours = the faster of the two implementations.

| op | layout | prec | n=4 | n=16 | n=64 | n=288 | n=1000 | n=2000 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gemm | contig | f32 | 1.8 | 3.5 | 50.5 | 89.8 | 80.2 | 94.9 |
| gemm (openblas) | contig | f32 | 1.5 | 43.9 | 74.3 | 79.4 | 100.2 | 100.1 |
| gemm | contig | f64 | 1.4 | 3.3 | 33.6 | 46.8 | 38.6 | 36.4 |
| gemm (openblas) | contig | f64 | 1.5 | 26.5 | 31.4 | 44.6 | 48.3 | 47.9 |
| gemm | strided | f32 | 1.4 | 3.0 | 10.0 | 38.5 | 52.8 | 56.8 |
| gemm (openblas) | strided | f32 | 1.8 | 43.8 | 65.2 | 85.9 | 100.0 | 90.3 |
| gemm | strided | f64 | 1.3 | 2.9 | 9.4 | 28.7 | 41.1 | 35.8 |
| gemm (openblas) | strided | f64 | 1.8 | 27.6 | 30.8 | 44.9 | 47.2 | 48.0 |
| gemm | colmajor | f32 | 1.5 | 3.4 | 10.7 | 42.5 | 58.5 | 76.8 |
| gemm (openblas) | colmajor | f32 | 1.8 | 42.7 | 67.7 | 94.3 | 100.6 | 80.6 |
| gemm | colmajor | f64 | 1.3 | 3.3 | 10.9 | 28.2 | 29.1 | 34.5 |
| gemm (openblas) | colmajor | f64 | 1.8 | 23.0 | 33.2 | 45.0 | 48.7 | 47.7 |
| gemmNew | contig | f32 | 0.4 | 8.2 | 66.2 | 86.3 | 96.2 | 101.8 |
| gemmNew (openblas) | contig | f32 | 2.1 | 46.2 | 74.1 | 82.7 | 103.6 | 78.5 |
| gemmNew | contig | f64 | 0.5 | 6.7 | 35.5 | 41.8 | 41.9 | 36.6 |
| gemmNew (openblas) | contig | f64 | 2.2 | 28.1 | 32.9 | 46.1 | 48.8 | 46.9 |
| gemmNew | strided | f32 | 0.4 | 2.9 | 13.6 | 44.3 | 75.5 | 78.7 |
| gemmNew (openblas) | strided | f32 | 2.2 | 47.4 | 67.0 | 93.5 | 100.6 | 94.1 |
| gemmNew | strided | f64 | 0.4 | 3.1 | 12.2 | 30.5 | 42.3 | 35.5 |
| gemmNew (openblas) | strided | f64 | 2.2 | 26.0 | 31.3 | 47.2 | 47.8 | 43.3 |
| gemmNew | colmajor | f32 | 0.4 | 2.9 | 12.1 | 44.5 | 65.7 | 81.9 |
| gemmNew (openblas) | colmajor | f32 | 2.1 | 38.0 | 62.8 | 89.9 | 100.7 | 97.7 |
| gemmNew | colmajor | f64 | 0.4 | 2.9 | 11.9 | 31.2 | 32.3 | 34.4 |
| gemmNew (openblas) | colmajor | f64 | 2.2 | 22.5 | 35.5 | 47.4 | 49.2 | 46.1 |

### The compiled kernel slower than the generic loop at a large size

A kernel that loses to NumLean's own loops where the work is large: a problem of the kernel or of its
launch (a gather, a walk by strides), not of a threshold.

| op | layout | prec | n | generic | compiled | compiled / generic |
|---|---|---|---:|---:|---:|---:|
| mul | colmajor | f32 | 10000 | 7.89 us | 10.1 us | 1.28 |
| mul | colmajor | f32 | 100000 | 78.0 us | 96.0 us | 1.23 |
| mul | colmajor | f32 | 1000000 | 859 us | 1.06 ms | 1.24 |
| mul | colmajor | f32 | 10000000 | 10.8 ms | 12.7 ms | 1.18 |
| mul | colmajor | f64 | 10000 | 8.07 us | 9.66 us | 1.20 |
| mul | colmajor | f64 | 1000000 | 1.08 ms | 1.19 ms | 1.10 |

### Dispatch overhead at a large size

`auto` more than 25% slower than the implementation it chose where the call is large: the cost of the
dispatch (the class of the layouts, the look-up) should vanish there. `auto` is measured in another pass
than `generic` and `compiled`, so differences up to the run-to-run noise of the machine (10-20% on a laptop)
are not findings. Tuned table where measured.

| op | layout | prec | n | chosen | auto | auto / chosen |
|---|---|---|---:|---|---:|---:|
| axpy | contig | f32 | 10000 | compiled | 1.34 us | 1.32 |
| axpy | contig | f32 | 100000 | compiled | 13.8 us | 1.38 |
| gemv | contig | f32 | 288 | compiled | 10.7 us | 1.36 |
| gemv | contig | f32 | 1000 | compiled | 117 us | 1.32 |
| gemv | contig | f32 | 2000 | compiled | 454 us | 1.33 |
| gemvNew | contig | f32 | 288 | compiled | 10.4 us | 1.37 |
| gemvNew | contig | f32 | 1000 | compiled | 119 us | 1.37 |
| gemvNew | contig | f32 | 2000 | compiled | 471 us | 1.38 |
| ger | contig | f32 | 288 | compiled | 9.98 us | 1.26 |
| gemmNew | strided | f32 | 2000 | compiled | 256 ms | 1.26 |
| axpySelf | colmajor | f32 | 10000000 | generic | 23.5 ms | 1.71 |
| gemvNew | colmajor | f32 | 288 | compiled | 11.4 us | 1.38 |
| gemm | colmajor | f32 | 288 | compiled | 1.43 ms | 1.27 |
| gemmNew | colmajor | f32 | 288 | compiled | 1.43 ms | 1.33 |
| axpy | contig | f64 | 10000 | compiled | 2.72 us | 1.33 |
| gemv | contig | f64 | 288 | compiled | 17.1 us | 1.32 |
| gemv | contig | f64 | 1000 | compiled | 210 us | 1.37 |
| gemvNew | contig | f64 | 288 | compiled | 16.3 us | 1.32 |
| gemvNew | contig | f64 | 1000 | compiled | 209 us | 1.35 |
| ger | contig | f64 | 288 | compiled | 20.0 us | 1.25 |
| gemm | strided | f64 | 1000 | compiled | 61.5 ms | 1.26 |
| sum | colmajor | f64 | 1000000 | compiled | 176 us | 1.27 |
| axpySelf | colmajor | f64 | 100000 | compiled | 144 us | 1.27 |
| gemvNew | colmajor | f64 | 2000 | compiled | 2.42 ms | 1.59 |
| gemm | colmajor | f64 | 288 | compiled | 2.16 ms | 1.27 |
| gemmNew | colmajor | f64 | 64 | compiled | 57.5 us | 1.31 |
| gemmNew | colmajor | f64 | 288 | compiled | 2.15 ms | 1.41 |

## Every row

| op | layout | prec | n | generic | compiled | auto (default) | auto (tuned) | openblas |
|---|---|---|---:|---:|---:|---:|---:|---:|
| sum | contig | f32 | 1 | 2.77 ns | 533 ns | 4.34 ns | 3.63 ns | - |
| sum | contig | f32 | 4 | 3.06 ns | 52.2 ns | 5.25 ns | 4.35 ns | - |
| sum | contig | f32 | 16 | 5.28 ns | 54.4 ns | 7.52 ns | 5.75 ns | - |
| sum | contig | f32 | 64 | 15.3 ns | 43.8 ns | 16.5 ns | 15.6 ns | - |
| sum | contig | f32 | 256 | 93.4 ns | 45.7 ns | 97.0 ns | 53.4 ns | - |
| sum | contig | f32 | 1000 | 498 ns | 68.2 ns | 76.8 ns | 78.7 ns | - |
| sum | contig | f32 | 10000 | 5.40 us | 372 ns | 384 ns | 393 ns | - |
| sum | contig | f32 | 100000 | 62.8 us | 4.97 us | 5.24 us | 4.26 us | - |
| sum | contig | f32 | 1000000 | 670 us | 82.5 us | 87.1 us | 73.1 us | - |
| sum | contig | f32 | 10000000 | 6.15 ms | 1.35 ms | 1.38 ms | 1.55 ms | - |
| dot | contig | f32 | 1 | 3.09 ns | 779 ns | 4.48 ns | 4.64 ns | 5.96 ns |
| dot | contig | f32 | 4 | 3.55 ns | 57.8 ns | 4.85 ns | 5.99 ns | 6.51 ns |
| dot | contig | f32 | 16 | 6.44 ns | 50.5 ns | 8.79 ns | 11.5 ns | 12.7 ns |
| dot | contig | f32 | 64 | 23.1 ns | 52.1 ns | 24.1 ns | 31.3 ns | 7.46 ns |
| dot | contig | f32 | 256 | 113 ns | 62.1 ns | 116 ns | 81.2 ns | 16.5 ns |
| dot | contig | f32 | 1000 | 509 ns | 109 ns | 120 ns | 134 ns | 49.8 ns |
| dot | contig | f32 | 10000 | 6.69 us | 1.17 us | 1.18 us | 976 ns | 775 ns |
| dot | contig | f32 | 100000 | 69.3 us | 10.8 us | 11.2 us | 8.71 us | 8.96 us |
| dot | contig | f32 | 1000000 | 576 us | 129 us | 129 us | 130 us | 130 us |
| dot | contig | f32 | 10000000 | 5.91 ms | 2.54 ms | 2.59 ms | 2.53 ms | 3.20 ms |
| axpy | contig | f32 | 1 | 2.36 ns | 602 ns | 3.82 ns | 4.06 ns | 7.36 ns |
| axpy | contig | f32 | 4 | 3.76 ns | 37.1 ns | 5.78 ns | 5.77 ns | 6.79 ns |
| axpy | contig | f32 | 16 | 15.3 ns | 45.8 ns | 18.4 ns | 14.7 ns | 10.9 ns |
| axpy | contig | f32 | 64 | 58.1 ns | 48.3 ns | 64.8 ns | 45.9 ns | 8.29 ns |
| axpy | contig | f32 | 256 | 157 ns | 52.2 ns | 56.8 ns | 56.4 ns | 18.3 ns |
| axpy | contig | f32 | 1000 | 583 ns | 82.6 ns | 90.1 ns | 130 ns | 71.5 ns |
| axpy | contig | f32 | 10000 | 5.60 us | 1.02 us | 1.05 us | 1.34 us | 970 ns |
| axpy | contig | f32 | 100000 | 59.3 us | 10.0 us | 10.0 us | 13.8 us | 9.54 us |
| axpy | contig | f32 | 1000000 | 667 us | 250 us | 250 us | 263 us | 221 us |
| axpy | contig | f32 | 10000000 | 7.77 ms | 3.67 ms | 3.83 ms | 3.80 ms | 3.73 ms |
| axpySelf | contig | f32 | 1 | 3.04 ns | 560 ns | 4.66 ns | 4.96 ns | 6.84 ns |
| axpySelf | contig | f32 | 4 | 4.36 ns | 32.9 ns | 5.98 ns | 6.34 ns | 6.64 ns |
| axpySelf | contig | f32 | 16 | 11.2 ns | 34.4 ns | 15.3 ns | 14.7 ns | 10.9 ns |
| axpySelf | contig | f32 | 64 | 42.8 ns | 35.6 ns | 51.2 ns | 49.8 ns | 8.19 ns |
| axpySelf | contig | f32 | 256 | 190 ns | 59.1 ns | 71.8 ns | 59.4 ns | 18.3 ns |
| axpySelf | contig | f32 | 1000 | 716 ns | 117 ns | 115 ns | 91.6 ns | 44.0 ns |
| axpySelf | contig | f32 | 10000 | 6.11 us | 1.06 us | 1.07 us | 1.04 us | 808 ns |
| axpySelf | contig | f32 | 100000 | 57.4 us | 9.86 us | 9.87 us | 9.87 us | 9.85 us |
| axpySelf | contig | f32 | 1000000 | 598 us | 212 us | 212 us | 212 us | 244 us |
| axpySelf | contig | f32 | 10000000 | 6.24 ms | 3.00 ms | 3.00 ms | 2.93 ms | 3.75 ms |
| scal | contig | f32 | 1 | 3.39 ns | 583 ns | 5.82 ns | 3.77 ns | 7.58 ns |
| scal | contig | f32 | 4 | 5.08 ns | 31.7 ns | 13.2 ns | 5.31 ns | 9.47 ns |
| scal | contig | f32 | 16 | 9.36 ns | 23.5 ns | 14.5 ns | 18.0 ns | 8.07 ns |
| scal | contig | f32 | 64 | 39.9 ns | 22.8 ns | 42.8 ns | 44.3 ns | 10.1 ns |
| scal | contig | f32 | 256 | 122 ns | 30.6 ns | 40.0 ns | 50.4 ns | 14.7 ns |
| scal | contig | f32 | 1000 | 451 ns | 58.7 ns | 72.4 ns | 99.0 ns | 32.5 ns |
| scal | contig | f32 | 10000 | 5.48 us | 729 ns | 713 ns | 781 ns | 246 ns |
| scal | contig | f32 | 100000 | 56.9 us | 9.28 us | 8.68 us | 9.00 us | 6.70 us |
| scal | contig | f32 | 1000000 | 524 us | 166 us | 167 us | 172 us | 194 us |
| scal | contig | f32 | 10000000 | 4.99 ms | 1.70 ms | 1.86 ms | 1.67 ms | 2.08 ms |
| mul | contig | f32 | 1 | 2.74 ns | 604 ns | 3.26 ns | 4.20 ns | - |
| mul | contig | f32 | 4 | 3.13 ns | 36.8 ns | 4.95 ns | 5.63 ns | - |
| mul | contig | f32 | 16 | 10.0 ns | 36.6 ns | 14.3 ns | 14.9 ns | - |
| mul | contig | f32 | 64 | 36.7 ns | 37.0 ns | 70.9 ns | 46.6 ns | - |
| mul | contig | f32 | 256 | 232 ns | 72.7 ns | 85.4 ns | 61.6 ns | - |
| mul | contig | f32 | 1000 | 806 ns | 126 ns | 154 ns | 109 ns | - |
| mul | contig | f32 | 10000 | 6.29 us | 1.23 us | 1.20 us | 1.11 us | - |
| mul | contig | f32 | 100000 | 55.9 us | 11.2 us | 10.9 us | 10.8 us | - |
| mul | contig | f32 | 1000000 | 582 us | 216 us | 216 us | 205 us | - |
| mul | contig | f32 | 10000000 | 6.31 ms | 3.10 ms | 3.41 ms | 2.89 ms | - |
| gemv | contig | f32 | 4 | 19.8 ns | 1.39 us | 23.0 ns | 22.2 ns | 33.2 ns |
| gemv | contig | f32 | 16 | 157 ns | 1.68 us | 153 ns | 136 ns | 45.4 ns |
| gemv | contig | f32 | 64 | 1.84 us | 2.21 us | 1.78 us | 1.77 us | 206 ns |
| gemv | contig | f32 | 288 | 39.0 us | 7.91 us | 8.14 us | 10.7 us | 5.33 us |
| gemv | contig | f32 | 1000 | 538 us | 88.4 us | 91.2 us | 117 us | 70.3 us |
| gemv | contig | f32 | 2000 | 2.26 ms | 342 us | 352 us | 454 us | 291 us |
| gemvNew | contig | f32 | 4 | 52.6 ns | 825 ns | 58.9 ns | 63.8 ns | 32.2 ns |
| gemvNew | contig | f32 | 16 | 200 ns | 1.01 us | 202 ns | 205 ns | 45.4 ns |
| gemvNew | contig | f32 | 64 | 1.90 us | 1.51 us | 1.72 us | 1.67 us | 201 ns |
| gemvNew | contig | f32 | 288 | 41.9 us | 7.57 us | 7.70 us | 10.4 us | 5.36 us |
| gemvNew | contig | f32 | 1000 | 539 us | 87.3 us | 90.0 us | 119 us | 68.1 us |
| gemvNew | contig | f32 | 2000 | 2.26 ms | 341 us | 342 us | 471 us | 292 us |
| ger | contig | f32 | 4 | 38.5 ns | 134 ns | 47.9 ns | 33.9 ns | 26.3 ns |
| ger | contig | f32 | 16 | 336 ns | 187 ns | 241 ns | 160 ns | 158 ns |
| ger | contig | f32 | 64 | 3.46 us | 470 ns | 453 ns | 492 ns | 408 ns |
| ger | contig | f32 | 288 | 50.5 us | 7.96 us | 7.96 us | 9.98 us | 8.90 us |
| ger | contig | f32 | 1000 | 595 us | 165 us | 168 us | 202 us | 181 us |
| ger | contig | f32 | 2000 | 2.43 ms | 675 us | 675 us | 807 us | 742 us |
| gemm | contig | f32 | 4 | 71.6 ns | 1.45 us | 86.0 ns | 82.1 ns | 86.4 ns |
| gemm | contig | f32 | 16 | 2.37 us | 2.31 us | 2.41 us | 1.80 us | 187 ns |
| gemm | contig | f32 | 64 | 123 us | 10.4 us | 10.2 us | 8.86 us | 7.06 us |
| gemm | contig | f32 | 288 | 11.6 ms | 532 us | 531 us | 513 us | 601 us |
| gemm | contig | f32 | 1000 | 598 ms | 24.9 ms | 23.4 ms | 24.7 ms | 20.0 ms |
| gemm | contig | f32 | 2000 | 5.46 s | 169 ms | 169 ms | 208 ms | 160 ms |
| gemmNew | contig | f32 | 4 | 335 ns | 704 ns | 313 ns | 291 ns | 61.2 ns |
| gemmNew | contig | f32 | 16 | 2.40 us | 1.00 us | 822 ns | 1.21 us | 177 ns |
| gemmNew | contig | f32 | 64 | 95.9 us | 7.92 us | 7.98 us | 8.60 us | 7.08 us |
| gemmNew | contig | f32 | 288 | 12.1 ms | 553 us | 556 us | 588 us | 578 us |
| gemmNew | contig | f32 | 1000 | 592 ms | 20.8 ms | 21.5 ms | 22.2 ms | 19.3 ms |
| gemmNew | contig | f32 | 2000 | 5.37 s | 157 ms | 204 ms | 181 ms | 204 ms |
| sum | strided | f32 | 1 | 2.42 ns | 443 ns | 3.73 ns | 4.80 ns | - |
| sum | strided | f32 | 4 | 2.47 ns | 43.0 ns | 4.03 ns | 5.05 ns | - |
| sum | strided | f32 | 16 | 4.08 ns | 43.7 ns | 5.60 ns | 7.20 ns | - |
| sum | strided | f32 | 64 | 14.9 ns | 52.3 ns | 16.1 ns | 19.9 ns | - |
| sum | strided | f32 | 256 | 111 ns | 115 ns | 118 ns | 132 ns | - |
| sum | strided | f32 | 1000 | 617 ns | 336 ns | 633 ns | 305 ns | - |
| sum | strided | f32 | 10000 | 5.53 us | 2.42 us | 5.26 us | 2.50 us | - |
| sum | strided | f32 | 100000 | 51.7 us | 22.9 us | 51.7 us | 24.5 us | - |
| sum | strided | f32 | 1000000 | 553 us | 244 us | 544 us | 259 us | - |
| sum | strided | f32 | 10000000 | 5.87 ms | 3.43 ms | 6.00 ms | 3.50 ms | - |
| dot | strided | f32 | 1 | 2.43 ns | 621 ns | 3.45 ns | 3.56 ns | 8.11 ns |
| dot | strided | f32 | 4 | 2.93 ns | 51.5 ns | 4.49 ns | 4.64 ns | 7.22 ns |
| dot | strided | f32 | 16 | 7.07 ns | 63.5 ns | 9.58 ns | 8.62 ns | 10.1 ns |
| dot | strided | f32 | 64 | 28.6 ns | 98.4 ns | 30.9 ns | 24.7 ns | 25.5 ns |
| dot | strided | f32 | 256 | 135 ns | 186 ns | 126 ns | 136 ns | 112 ns |
| dot | strided | f32 | 1000 | 525 ns | 515 ns | 527 ns | 524 ns | 463 ns |
| dot | strided | f32 | 10000 | 5.28 us | 4.80 us | 5.33 us | 5.16 us | 3.59 us |
| dot | strided | f32 | 100000 | 54.7 us | 49.1 us | 54.4 us | 57.4 us | 51.3 us |
| dot | strided | f32 | 1000000 | 592 us | 547 us | 627 us | 632 us | 574 us |
| dot | strided | f32 | 10000000 | 8.48 ms | 8.20 ms | 8.23 ms | 7.34 ms | 8.60 ms |
| axpy | strided | f32 | 1 | 2.69 ns | 641 ns | 4.12 ns | 6.08 ns | 8.19 ns |
| axpy | strided | f32 | 4 | 3.76 ns | 37.7 ns | 5.45 ns | 8.35 ns | 7.61 ns |
| axpy | strided | f32 | 16 | 11.8 ns | 41.5 ns | 12.0 ns | 25.1 ns | 10.7 ns |
| axpy | strided | f32 | 64 | 45.7 ns | 58.0 ns | 39.2 ns | 52.4 ns | 24.8 ns |
| axpy | strided | f32 | 256 | 155 ns | 141 ns | 187 ns | 153 ns | 103 ns |
| axpy | strided | f32 | 1000 | 708 ns | 445 ns | 457 ns | 375 ns | 367 ns |
| axpy | strided | f32 | 10000 | 7.20 us | 4.20 us | 4.02 us | 3.62 us | 4.13 us |
| axpy | strided | f32 | 100000 | 62.0 us | 47.5 us | 47.6 us | 46.0 us | 66.4 us |
| axpy | strided | f32 | 1000000 | 652 us | 473 us | 472 us | 446 us | 659 us |
| axpy | strided | f32 | 10000000 | 8.35 ms | 7.53 ms | 7.47 ms | 7.10 ms | 8.52 ms |
| axpySelf | strided | f32 | 1 | 3.87 ns | 701 ns | 5.85 ns | 5.48 ns | 8.63 ns |
| axpySelf | strided | f32 | 4 | 5.58 ns | 44.5 ns | 7.67 ns | 7.68 ns | 7.39 ns |
| axpySelf | strided | f32 | 16 | 12.2 ns | 42.2 ns | 15.5 ns | 18.8 ns | 10.7 ns |
| axpySelf | strided | f32 | 64 | 49.1 ns | 78.5 ns | 65.1 ns | 71.9 ns | 24.9 ns |
| axpySelf | strided | f32 | 256 | 205 ns | 197 ns | 218 ns | 197 ns | 104 ns |
| axpySelf | strided | f32 | 1000 | 602 ns | 476 ns | 476 ns | 593 ns | 345 ns |
| axpySelf | strided | f32 | 10000 | 6.93 us | 5.88 us | 5.90 us | 5.29 us | 4.00 us |
| axpySelf | strided | f32 | 100000 | 75.8 us | 56.5 us | 56.6 us | 48.4 us | 66.4 us |
| axpySelf | strided | f32 | 1000000 | 799 us | 544 us | 508 us | 463 us | 700 us |
| axpySelf | strided | f32 | 10000000 | 8.13 ms | 7.52 ms | 7.57 ms | 7.44 ms | 8.57 ms |
| scal | strided | f32 | 1 | 2.93 ns | 456 ns | 3.25 ns | 3.46 ns | 8.55 ns |
| scal | strided | f32 | 4 | 2.87 ns | 25.3 ns | 4.30 ns | 4.66 ns | 9.23 ns |
| scal | strided | f32 | 16 | 9.83 ns | 32.5 ns | 11.9 ns | 10.4 ns | 10.6 ns |
| scal | strided | f32 | 64 | 50.2 ns | 47.6 ns | 37.5 ns | 36.6 ns | 18.2 ns |
| scal | strided | f32 | 256 | 141 ns | 84.1 ns | 132 ns | 89.1 ns | 77.1 ns |
| scal | strided | f32 | 1000 | 435 ns | 241 ns | 252 ns | 267 ns | 257 ns |
| scal | strided | f32 | 10000 | 4.35 us | 2.39 us | 2.40 us | 2.66 us | 2.45 us |
| scal | strided | f32 | 100000 | 46.3 us | 23.6 us | 23.5 us | 27.1 us | 38.4 us |
| scal | strided | f32 | 1000000 | 473 us | 311 us | 348 us | 345 us | 485 us |
| scal | strided | f32 | 10000000 | 7.00 ms | 5.53 ms | 5.73 ms | 4.86 ms | 6.03 ms |
| mul | strided | f32 | 1 | 3.62 ns | 800 ns | 4.11 ns | 3.45 ns | - |
| mul | strided | f32 | 4 | 4.19 ns | 49.7 ns | 6.21 ns | 5.09 ns | - |
| mul | strided | f32 | 16 | 13.5 ns | 43.5 ns | 11.8 ns | 11.8 ns | - |
| mul | strided | f32 | 64 | 42.9 ns | 58.2 ns | 38.2 ns | 44.8 ns | - |
| mul | strided | f32 | 256 | 153 ns | 119 ns | 157 ns | 160 ns | - |
| mul | strided | f32 | 1000 | 552 ns | 351 ns | 561 ns | 465 ns | - |
| mul | strided | f32 | 10000 | 6.27 us | 5.06 us | 6.96 us | 5.39 us | - |
| mul | strided | f32 | 100000 | 76.8 us | 60.9 us | 77.2 us | 61.0 us | - |
| mul | strided | f32 | 1000000 | 744 us | 542 us | 670 us | 607 us | - |
| mul | strided | f32 | 10000000 | 8.45 ms | 7.61 ms | 8.75 ms | 8.03 ms | - |
| gemv | strided | f32 | 4 | 26.5 ns | 1.95 us | 25.5 ns | 33.4 ns | 40.2 ns |
| gemv | strided | f32 | 16 | 248 ns | 3.36 us | 247 ns | 169 ns | 59.6 ns |
| gemv | strided | f32 | 64 | 2.15 us | 4.25 us | 1.72 us | 1.72 us | 282 ns |
| gemv | strided | f32 | 288 | 53.5 us | 13.2 us | 46.4 us | 11.3 us | 5.42 us |
| gemv | strided | f32 | 1000 | 555 us | 105 us | 108 us | 115 us | 81.1 us |
| gemv | strided | f32 | 2000 | 2.26 ms | 388 us | 394 us | 418 us | 345 us |
| gemvNew | strided | f32 | 4 | 68.8 ns | 1.46 us | 63.4 ns | 77.7 ns | 44.1 ns |
| gemvNew | strided | f32 | 16 | 331 ns | 2.45 us | 270 ns | 200 ns | 59.1 ns |
| gemvNew | strided | f32 | 64 | 2.81 us | 2.79 us | 2.29 us | 1.66 us | 264 ns |
| gemvNew | strided | f32 | 288 | 50.2 us | 9.88 us | 44.5 us | 9.97 us | 5.05 us |
| gemvNew | strided | f32 | 1000 | 556 us | 104 us | 107 us | 107 us | 80.0 us |
| gemvNew | strided | f32 | 2000 | 2.32 ms | 393 us | 402 us | 416 us | 342 us |
| ger | strided | f32 | 4 | 46.0 ns | 104 ns | 41.3 ns | 43.3 ns | 30.7 ns |
| ger | strided | f32 | 16 | 279 ns | 250 ns | 257 ns | 236 ns | 161 ns |
| ger | strided | f32 | 64 | 3.28 us | 1.60 us | 1.62 us | 1.57 us | 501 ns |
| ger | strided | f32 | 288 | 51.9 us | 30.5 us | 30.5 us | 30.5 us | 6.83 us |
| ger | strided | f32 | 1000 | 625 us | 387 us | 399 us | 385 us | 209 us |
| ger | strided | f32 | 2000 | 2.61 ms | 1.56 ms | 1.56 ms | 1.56 ms | 819 us |
| gemm | strided | f32 | 4 | 94.6 ns | 4.26 us | 91.6 ns | 84.9 ns | 71.3 ns |
| gemm | strided | f32 | 16 | 2.70 us | 8.15 us | 2.87 us | 2.17 us | 187 ns |
| gemm | strided | f32 | 64 | 128 us | 52.7 us | 52.7 us | 49.1 us | 8.04 us |
| gemm | strided | f32 | 288 | 16.4 ms | 1.24 ms | 1.20 ms | 1.31 ms | 556 us |
| gemm | strided | f32 | 1000 | 612 ms | 37.9 ms | 32.8 ms | 33.6 ms | 20.0 ms |
| gemm | strided | f32 | 2000 | 6.51 s | 282 ms | 198 ms | 201 ms | 177 ms |
| gemmNew | strided | f32 | 4 | 353 ns | 3.42 us | 326 ns | 293 ns | 59.5 ns |
| gemmNew | strided | f32 | 16 | 2.85 us | 5.75 us | 2.94 us | 2.49 us | 173 ns |
| gemmNew | strided | f32 | 64 | 95.1 us | 38.7 us | 37.7 us | 40.5 us | 7.82 us |
| gemmNew | strided | f32 | 288 | 14.7 ms | 1.08 ms | 1.08 ms | 1.15 ms | 511 us |
| gemmNew | strided | f32 | 1000 | 606 ms | 26.5 ms | 27.1 ms | 28.5 ms | 19.9 ms |
| gemmNew | strided | f32 | 2000 | 6.70 s | 203 ms | 193 ms | 256 ms | 170 ms |
| sum | colmajor | f32 | 1 | 5.38 ns | 632 ns | 7.89 ns | 6.79 ns | - |
| sum | colmajor | f32 | 4 | 5.98 ns | 918 ns | 9.51 ns | 6.91 ns | - |
| sum | colmajor | f32 | 16 | 13.2 ns | 777 ns | 16.2 ns | 16.4 ns | - |
| sum | colmajor | f32 | 64 | 49.8 ns | 731 ns | 52.7 ns | 49.8 ns | - |
| sum | colmajor | f32 | 256 | 229 ns | 714 ns | 226 ns | 267 ns | - |
| sum | colmajor | f32 | 1000 | 904 ns | 690 ns | 940 ns | 941 ns | - |
| sum | colmajor | f32 | 10000 | 9.24 us | 1.13 us | 1.31 us | 1.07 us | - |
| sum | colmajor | f32 | 100000 | 117 us | 6.07 us | 6.37 us | 5.82 us | - |
| sum | colmajor | f32 | 1000000 | 1.14 ms | 74.4 us | 74.5 us | 85.5 us | - |
| sum | colmajor | f32 | 10000000 | 10.1 ms | 1.32 ms | 1.38 ms | 1.56 ms | - |
| dot | colmajor | f32 | 1 | 6.02 ns | 746 ns | 8.08 ns | 10.5 ns | 5.02 ns |
| dot | colmajor | f32 | 4 | 6.63 ns | 1.17 us | 8.68 ns | 10.6 ns | 6.32 ns |
| dot | colmajor | f32 | 16 | 16.1 ns | 1.16 us | 18.1 ns | 19.9 ns | 13.0 ns |
| dot | colmajor | f32 | 64 | 65.4 ns | 1.32 us | 72.5 ns | 65.5 ns | 8.77 ns |
| dot | colmajor | f32 | 256 | 299 ns | 1.41 us | 304 ns | 278 ns | 16.2 ns |
| dot | colmajor | f32 | 1000 | 1.13 us | 1.33 us | 1.05 us | 995 ns | 43.0 ns |
| dot | colmajor | f32 | 10000 | 9.53 us | 2.01 us | 2.09 us | 2.08 us | 911 ns |
| dot | colmajor | f32 | 100000 | 95.2 us | 9.78 us | 9.97 us | 9.95 us | 8.39 us |
| dot | colmajor | f32 | 1000000 | 1.01 ms | 132 us | 136 us | 130 us | 157 us |
| dot | colmajor | f32 | 10000000 | 10.5 ms | 2.80 ms | 2.94 ms | 2.60 ms | 3.12 ms |
| axpy | colmajor | f32 | 1 | 5.62 ns | 707 ns | 7.94 ns | 6.51 ns | 5.80 ns |
| axpy | colmajor | f32 | 4 | 7.49 ns | 893 ns | 14.0 ns | 10.8 ns | 6.60 ns |
| axpy | colmajor | f32 | 16 | 20.6 ns | 988 ns | 25.3 ns | 29.3 ns | 11.2 ns |
| axpy | colmajor | f32 | 64 | 73.2 ns | 1.01 us | 77.0 ns | 114 ns | 9.83 ns |
| axpy | colmajor | f32 | 256 | 249 ns | 1.19 us | 272 ns | 365 ns | 17.6 ns |
| axpy | colmajor | f32 | 1000 | 1.11 us | 1.93 us | 995 ns | 1.31 us | 65.5 ns |
| axpy | colmajor | f32 | 10000 | 11.6 us | 12.3 us | 12.0 us | 12.7 us | 1.22 us |
| axpy | colmajor | f32 | 100000 | 129 us | 127 us | 124 us | 124 us | 11.7 us |
| axpy | colmajor | f32 | 1000000 | 1.13 ms | 1.06 ms | 1.06 ms | 1.21 ms | 261 us |
| axpy | colmajor | f32 | 10000000 | 10.5 ms | 9.99 ms | 10.4 ms | 10.5 ms | 3.43 ms |
| axpySelf | colmajor | f32 | 1 | 5.64 ns | 496 ns | 9.96 ns | 10.6 ns | 5.65 ns |
| axpySelf | colmajor | f32 | 4 | 7.45 ns | 678 ns | 15.8 ns | 14.0 ns | 6.64 ns |
| axpySelf | colmajor | f32 | 16 | 31.2 ns | 1.28 us | 38.4 ns | 29.9 ns | 11.2 ns |
| axpySelf | colmajor | f32 | 64 | 101 ns | 1.31 us | 101 ns | 95.8 ns | 10.1 ns |
| axpySelf | colmajor | f32 | 256 | 296 ns | 1.26 us | 294 ns | 314 ns | 16.5 ns |
| axpySelf | colmajor | f32 | 1000 | 1.03 us | 1.91 us | 1.04 us | 1.05 us | 41.4 ns |
| axpySelf | colmajor | f32 | 10000 | 10.8 us | 10.4 us | 10.6 us | 10.7 us | 1.06 us |
| axpySelf | colmajor | f32 | 100000 | 103 us | 98.2 us | 106 us | 106 us | 10.2 us |
| axpySelf | colmajor | f32 | 1000000 | 1.36 ms | 1.27 ms | 1.36 ms | 1.52 ms | 264 us |
| axpySelf | colmajor | f32 | 10000000 | 13.7 ms | 13.0 ms | 13.6 ms | 23.5 ms | 3.35 ms |
| scal | colmajor | f32 | 1 | 4.71 ns | 419 ns | 6.42 ns | 7.27 ns | 6.79 ns |
| scal | colmajor | f32 | 4 | 5.18 ns | 457 ns | 9.37 ns | 12.8 ns | 9.22 ns |
| scal | colmajor | f32 | 16 | 22.0 ns | 629 ns | 25.0 ns | 34.4 ns | 8.21 ns |
| scal | colmajor | f32 | 64 | 60.8 ns | 668 ns | 67.5 ns | 97.6 ns | 11.5 ns |
| scal | colmajor | f32 | 256 | 244 ns | 1.24 us | 246 ns | 256 ns | 12.7 ns |
| scal | colmajor | f32 | 1000 | 1.10 us | 1.51 us | 1.47 us | 991 ns | 31.0 ns |
| scal | colmajor | f32 | 10000 | 7.18 us | 7.77 us | 7.68 us | 7.39 us | 302 ns |
| scal | colmajor | f32 | 100000 | 74.7 us | 61.0 us | 71.0 us | 74.2 us | 7.03 us |
| scal | colmajor | f32 | 1000000 | 700 us | 633 us | 718 us | 739 us | 196 us |
| scal | colmajor | f32 | 10000000 | 6.95 ms | 6.23 ms | 7.11 ms | 7.30 ms | 1.80 ms |
| mul | colmajor | f32 | 1 | 4.40 ns | 588 ns | 6.05 ns | 6.59 ns | - |
| mul | colmajor | f32 | 4 | 5.52 ns | 695 ns | 9.98 ns | 10.9 ns | - |
| mul | colmajor | f32 | 16 | 20.9 ns | 1.14 us | 26.9 ns | 22.6 ns | - |
| mul | colmajor | f32 | 64 | 75.7 ns | 1.30 us | 80.5 ns | 65.3 ns | - |
| mul | colmajor | f32 | 256 | 222 ns | 1.26 us | 219 ns | 268 ns | - |
| mul | colmajor | f32 | 1000 | 732 ns | 1.83 us | 744 ns | 743 ns | - |
| mul | colmajor | f32 | 10000 | 7.89 us | 10.1 us | 8.21 us | 7.73 us | - |
| mul | colmajor | f32 | 100000 | 78.0 us | 96.0 us | 80.4 us | 80.1 us | - |
| mul | colmajor | f32 | 1000000 | 859 us | 1.06 ms | 1.04 ms | 871 us | - |
| mul | colmajor | f32 | 10000000 | 10.8 ms | 12.7 ms | 11.0 ms | 8.54 ms | - |
| gemv | colmajor | f32 | 4 | 19.6 ns | 1.26 us | 20.5 ns | 22.2 ns | 29.5 ns |
| gemv | colmajor | f32 | 16 | 152 ns | 1.70 us | 154 ns | 132 ns | 33.8 ns |
| gemv | colmajor | f32 | 64 | 1.89 us | 2.18 us | 1.74 us | 1.52 us | 179 ns |
| gemv | colmajor | f32 | 288 | 40.4 us | 9.88 us | 40.6 us | 11.3 us | 2.97 us |
| gemv | colmajor | f32 | 1000 | 588 us | 161 us | 165 us | 173 us | 66.2 us |
| gemv | colmajor | f32 | 2000 | 2.58 ms | 462 us | 458 us | 543 us | 298 us |
| gemvNew | colmajor | f32 | 4 | 53.8 ns | 863 ns | 60.9 ns | 56.1 ns | 27.9 ns |
| gemvNew | colmajor | f32 | 16 | 206 ns | 1.08 us | 202 ns | 172 ns | 33.9 ns |
| gemvNew | colmajor | f32 | 64 | 1.93 us | 1.08 us | 1.58 us | 1.55 us | 177 ns |
| gemvNew | colmajor | f32 | 288 | 42.5 us | 8.28 us | 41.4 us | 11.4 us | 2.96 us |
| gemvNew | colmajor | f32 | 1000 | 591 us | 157 us | 165 us | 168 us | 66.5 us |
| gemvNew | colmajor | f32 | 2000 | 2.59 ms | 459 us | 478 us | 509 us | 299 us |
| ger | colmajor | f32 | 4 | 36.5 ns | 148 ns | 48.1 ns | 30.5 ns | 27.2 ns |
| ger | colmajor | f32 | 16 | 320 ns | 160 ns | 220 ns | 136 ns | 162 ns |
| ger | colmajor | f32 | 64 | 3.28 us | 496 ns | 524 ns | 448 ns | 473 ns |
| ger | colmajor | f32 | 288 | 57.9 us | 8.87 us | 8.89 us | 8.43 us | 6.06 us |
| ger | colmajor | f32 | 1000 | 1.60 ms | 172 us | 174 us | 171 us | 167 us |
| ger | colmajor | f32 | 2000 | 5.12 ms | 693 us | 709 us | 704 us | 784 us |
| gemm | colmajor | f32 | 4 | 84.7 ns | 4.13 us | 91.1 ns | 103 ns | 72.7 ns |
| gemm | colmajor | f32 | 16 | 2.39 us | 6.96 us | 2.45 us | 2.66 us | 192 ns |
| gemm | colmajor | f32 | 64 | 124 us | 49.1 us | 45.8 us | 52.7 us | 7.75 us |
| gemm | colmajor | f32 | 288 | 11.1 ms | 1.12 ms | 1.13 ms | 1.43 ms | 506 us |
| gemm | colmajor | f32 | 1000 | 576 ms | 34.2 ms | 33.1 ms | 38.1 ms | 19.9 ms |
| gemm | colmajor | f32 | 2000 | 5.41 s | 208 ms | 204 ms | 205 ms | 199 ms |
| gemmNew | colmajor | f32 | 4 | 312 ns | 3.16 us | 301 ns | 311 ns | 61.0 ns |
| gemmNew | colmajor | f32 | 16 | 2.82 us | 5.75 us | 2.78 us | 2.86 us | 216 ns |
| gemmNew | colmajor | f32 | 64 | 116 us | 43.4 us | 41.0 us | 49.0 us | 8.34 us |
| gemmNew | colmajor | f32 | 288 | 11.4 ms | 1.07 ms | 1.06 ms | 1.43 ms | 531 us |
| gemmNew | colmajor | f32 | 1000 | 567 ms | 30.5 ms | 29.6 ms | 37.4 ms | 19.9 ms |
| gemmNew | colmajor | f32 | 2000 | 5.01 s | 195 ms | 200 ms | 218 ms | 164 ms |
| sum | contig | f64 | 1 | 2.77 ns | 540 ns | 4.26 ns | 3.52 ns | - |
| sum | contig | f64 | 4 | 3.12 ns | 52.3 ns | 5.38 ns | 4.18 ns | - |
| sum | contig | f64 | 16 | 5.02 ns | 46.8 ns | 6.31 ns | 5.64 ns | - |
| sum | contig | f64 | 64 | 14.3 ns | 42.8 ns | 15.5 ns | 15.1 ns | - |
| sum | contig | f64 | 256 | 92.7 ns | 52.0 ns | 98.2 ns | 60.4 ns | - |
| sum | contig | f64 | 1000 | 486 ns | 80.9 ns | 92.4 ns | 96.2 ns | - |
| sum | contig | f64 | 10000 | 5.27 us | 878 ns | 975 ns | 927 ns | - |
| sum | contig | f64 | 100000 | 67.0 us | 10.5 us | 10.8 us | 8.57 us | - |
| sum | contig | f64 | 1000000 | 718 us | 178 us | 162 us | 161 us | - |
| sum | contig | f64 | 10000000 | 6.17 ms | 3.03 ms | 3.04 ms | 3.52 ms | - |
| dot | contig | f64 | 1 | 2.87 ns | 738 ns | 4.21 ns | 4.33 ns | 6.73 ns |
| dot | contig | f64 | 4 | 3.16 ns | 53.2 ns | 4.41 ns | 5.88 ns | 6.78 ns |
| dot | contig | f64 | 16 | 6.42 ns | 53.0 ns | 8.18 ns | 10.5 ns | 7.63 ns |
| dot | contig | f64 | 64 | 22.2 ns | 55.8 ns | 23.8 ns | 28.7 ns | 11.4 ns |
| dot | contig | f64 | 256 | 113 ns | 70.0 ns | 116 ns | 87.7 ns | 29.3 ns |
| dot | contig | f64 | 1000 | 562 ns | 152 ns | 171 ns | 156 ns | 86.4 ns |
| dot | contig | f64 | 10000 | 6.73 us | 2.04 us | 2.07 us | 1.71 us | 1.49 us |
| dot | contig | f64 | 100000 | 64.9 us | 23.6 us | 22.9 us | 21.2 us | 20.4 us |
| dot | contig | f64 | 1000000 | 594 us | 234 us | 241 us | 233 us | 332 us |
| dot | contig | f64 | 10000000 | 7.12 ms | 5.35 ms | 5.35 ms | 5.22 ms | 6.76 ms |
| axpy | contig | f64 | 1 | 2.30 ns | 588 ns | 3.82 ns | 4.04 ns | 5.66 ns |
| axpy | contig | f64 | 4 | 3.98 ns | 40.5 ns | 6.74 ns | 5.76 ns | 6.31 ns |
| axpy | contig | f64 | 16 | 13.0 ns | 46.5 ns | 18.7 ns | 14.5 ns | 6.94 ns |
| axpy | contig | f64 | 64 | 44.7 ns | 48.5 ns | 52.5 ns | 48.4 ns | 12.1 ns |
| axpy | contig | f64 | 256 | 153 ns | 62.2 ns | 69.0 ns | 79.4 ns | 39.4 ns |
| axpy | contig | f64 | 1000 | 567 ns | 127 ns | 138 ns | 202 ns | 127 ns |
| axpy | contig | f64 | 10000 | 5.76 us | 2.05 us | 2.11 us | 2.72 us | 1.90 us |
| axpy | contig | f64 | 100000 | 60.8 us | 41.3 us | 45.3 us | 49.7 us | 33.5 us |
| axpy | contig | f64 | 1000000 | 745 us | 539 us | 538 us | 540 us | 551 us |
| axpy | contig | f64 | 10000000 | 9.21 ms | 6.81 ms | 6.64 ms | 7.91 ms | 7.26 ms |
| axpySelf | contig | f64 | 1 | 2.79 ns | 530 ns | 4.56 ns | 4.83 ns | 5.64 ns |
| axpySelf | contig | f64 | 4 | 4.36 ns | 33.4 ns | 6.08 ns | 6.15 ns | 6.49 ns |
| axpySelf | contig | f64 | 16 | 12.7 ns | 35.9 ns | 13.7 ns | 13.2 ns | 7.00 ns |
| axpySelf | contig | f64 | 64 | 46.9 ns | 43.2 ns | 57.6 ns | 50.1 ns | 12.6 ns |
| axpySelf | contig | f64 | 256 | 191 ns | 77.2 ns | 97.9 ns | 80.8 ns | 29.8 ns |
| axpySelf | contig | f64 | 1000 | 746 ns | 161 ns | 162 ns | 147 ns | 73.3 ns |
| axpySelf | contig | f64 | 10000 | 5.89 us | 2.01 us | 2.02 us | 2.04 us | 1.98 us |
| axpySelf | contig | f64 | 100000 | 58.4 us | 38.8 us | 38.8 us | 38.1 us | 35.0 us |
| axpySelf | contig | f64 | 1000000 | 624 us | 438 us | 425 us | 425 us | 569 us |
| axpySelf | contig | f64 | 10000000 | 8.14 ms | 6.88 ms | 7.25 ms | 6.64 ms | 7.07 ms |
| scal | contig | f64 | 1 | 3.15 ns | 665 ns | 5.38 ns | 3.69 ns | 6.18 ns |
| scal | contig | f64 | 4 | 5.15 ns | 25.4 ns | 4.77 ns | 5.18 ns | 7.15 ns |
| scal | contig | f64 | 16 | 8.71 ns | 21.7 ns | 14.0 ns | 18.9 ns | 8.14 ns |
| scal | contig | f64 | 64 | 40.2 ns | 24.1 ns | 42.4 ns | 41.7 ns | 12.4 ns |
| scal | contig | f64 | 256 | 126 ns | 37.3 ns | 46.2 ns | 67.7 ns | 21.4 ns |
| scal | contig | f64 | 1000 | 538 ns | 141 ns | 153 ns | 178 ns | 54.8 ns |
| scal | contig | f64 | 10000 | 5.43 us | 1.86 us | 1.87 us | 1.97 us | 1.37 us |
| scal | contig | f64 | 100000 | 47.6 us | 15.8 us | 15.8 us | 17.2 us | 16.7 us |
| scal | contig | f64 | 1000000 | 478 us | 365 us | 355 us | 347 us | 394 us |
| scal | contig | f64 | 10000000 | 6.51 ms | 3.99 ms | 3.99 ms | 3.93 ms | 4.33 ms |
| mul | contig | f64 | 1 | 2.59 ns | 588 ns | 3.14 ns | 3.95 ns | - |
| mul | contig | f64 | 4 | 3.16 ns | 36.6 ns | 4.95 ns | 5.42 ns | - |
| mul | contig | f64 | 16 | 10.0 ns | 36.9 ns | 14.2 ns | 14.8 ns | - |
| mul | contig | f64 | 64 | 73.1 ns | 73.8 ns | 65.7 ns | 49.6 ns | - |
| mul | contig | f64 | 256 | 226 ns | 117 ns | 94.9 ns | 79.6 ns | - |
| mul | contig | f64 | 1000 | 1.14 us | 195 ns | 195 ns | 171 ns | - |
| mul | contig | f64 | 10000 | 5.75 us | 2.28 us | 2.22 us | 2.21 us | - |
| mul | contig | f64 | 100000 | 59.3 us | 41.4 us | 41.4 us | 40.3 us | - |
| mul | contig | f64 | 1000000 | 610 us | 443 us | 446 us | 430 us | - |
| mul | contig | f64 | 10000000 | 9.31 ms | 7.57 ms | 7.65 ms | 6.27 ms | - |
| gemv | contig | f64 | 4 | 22.4 ns | 1.54 us | 25.3 ns | 21.6 ns | 36.1 ns |
| gemv | contig | f64 | 16 | 146 ns | 1.75 us | 155 ns | 140 ns | 61.2 ns |
| gemv | contig | f64 | 64 | 1.66 us | 2.11 us | 1.57 us | 1.80 us | 383 ns |
| gemv | contig | f64 | 288 | 41.8 us | 12.9 us | 13.2 us | 17.1 us | 9.62 us |
| gemv | contig | f64 | 1000 | 539 us | 153 us | 158 us | 210 us | 136 us |
| gemv | contig | f64 | 2000 | 2.49 ms | 1.01 ms | 1.02 ms | 1.25 ms | 1.14 ms |
| gemvNew | contig | f64 | 4 | 63.3 ns | 884 ns | 68.3 ns | 68.1 ns | 35.5 ns |
| gemvNew | contig | f64 | 16 | 203 ns | 1.04 us | 207 ns | 211 ns | 61.1 ns |
| gemvNew | contig | f64 | 64 | 1.68 us | 1.60 us | 1.58 us | 2.04 us | 401 ns |
| gemvNew | contig | f64 | 288 | 40.1 us | 12.3 us | 12.4 us | 16.3 us | 9.11 us |
| gemvNew | contig | f64 | 1000 | 542 us | 155 us | 160 us | 209 us | 136 us |
| gemvNew | contig | f64 | 2000 | 2.50 ms | 1.06 ms | 1.03 ms | 1.27 ms | 1.17 ms |
| ger | contig | f64 | 4 | 43.1 ns | 94.0 ns | 41.8 ns | 36.1 ns | 24.5 ns |
| ger | contig | f64 | 16 | 287 ns | 116 ns | 128 ns | 144 ns | 78.0 ns |
| ger | contig | f64 | 64 | 3.25 us | 750 ns | 721 ns | 880 ns | 822 ns |
| ger | contig | f64 | 288 | 50.4 us | 15.9 us | 16.0 us | 20.0 us | 14.7 us |
| ger | contig | f64 | 1000 | 612 us | 337 us | 338 us | 379 us | 369 us |
| ger | contig | f64 | 2000 | 2.71 ms | 1.46 ms | 1.58 ms | 1.65 ms | 1.56 ms |
| gemm | contig | f64 | 4 | 93.6 ns | 1.55 us | 90.4 ns | 80.0 ns | 87.8 ns |
| gemm | contig | f64 | 16 | 2.53 us | 2.50 us | 2.52 us | 2.18 us | 309 ns |
| gemm | contig | f64 | 64 | 112 us | 15.6 us | 15.4 us | 14.8 us | 16.7 us |
| gemm | contig | f64 | 288 | 15.4 ms | 1.02 ms | 1.02 ms | 1.19 ms | 1.07 ms |
| gemm | contig | f64 | 1000 | 673 ms | 51.8 ms | 53.6 ms | 53.2 ms | 41.4 ms |
| gemm | contig | f64 | 2000 | 14.2 s | 439 ms | 465 ms | 426 ms | 334 ms |
| gemmNew | contig | f64 | 4 | 284 ns | 568 ns | 262 ns | 279 ns | 57.9 ns |
| gemmNew | contig | f64 | 16 | 2.23 us | 1.23 us | 914 ns | 1.27 us | 292 ns |
| gemmNew | contig | f64 | 64 | 96.6 us | 14.8 us | 14.9 us | 15.9 us | 15.9 us |
| gemmNew | contig | f64 | 288 | 15.6 ms | 1.14 ms | 1.14 ms | 1.21 ms | 1.04 ms |
| gemmNew | contig | f64 | 1000 | 673 ms | 47.7 ms | 50.4 ms | 50.3 ms | 40.9 ms |
| gemmNew | contig | f64 | 2000 | 13.6 s | 438 ms | 423 ms | 476 ms | 341 ms |
| sum | strided | f64 | 1 | 2.27 ns | 439 ns | 3.36 ns | 4.33 ns | - |
| sum | strided | f64 | 4 | 2.51 ns | 42.4 ns | 3.93 ns | 5.00 ns | - |
| sum | strided | f64 | 16 | 4.19 ns | 43.8 ns | 5.63 ns | 7.00 ns | - |
| sum | strided | f64 | 64 | 14.4 ns | 52.6 ns | 16.8 ns | 20.0 ns | - |
| sum | strided | f64 | 256 | 113 ns | 107 ns | 117 ns | 112 ns | - |
| sum | strided | f64 | 1000 | 616 ns | 286 ns | 558 ns | 267 ns | - |
| sum | strided | f64 | 10000 | 5.12 us | 1.99 us | 5.26 us | 2.17 us | - |
| sum | strided | f64 | 100000 | 52.2 us | 21.3 us | 56.2 us | 22.7 us | - |
| sum | strided | f64 | 1000000 | 536 us | 244 us | 558 us | 276 us | - |
| sum | strided | f64 | 10000000 | 6.96 ms | 6.33 ms | 7.78 ms | 6.09 ms | - |
| dot | strided | f64 | 1 | 2.29 ns | 588 ns | 3.17 ns | 3.25 ns | 9.49 ns |
| dot | strided | f64 | 4 | 3.00 ns | 51.6 ns | 4.66 ns | 4.56 ns | 7.32 ns |
| dot | strided | f64 | 16 | 7.61 ns | 70.5 ns | 11.2 ns | 9.26 ns | 10.3 ns |
| dot | strided | f64 | 64 | 28.5 ns | 97.0 ns | 29.1 ns | 24.1 ns | 25.1 ns |
| dot | strided | f64 | 256 | 122 ns | 154 ns | 123 ns | 125 ns | 99.2 ns |
| dot | strided | f64 | 1000 | 508 ns | 420 ns | 527 ns | 443 ns | 321 ns |
| dot | strided | f64 | 10000 | 5.28 us | 4.13 us | 5.59 us | 4.69 us | 4.32 us |
| dot | strided | f64 | 100000 | 57.0 us | 51.6 us | 60.4 us | 60.0 us | 89.7 us |
| dot | strided | f64 | 1000000 | 1.22 ms | 1.29 ms | 1.33 ms | 1.12 ms | 1.43 ms |
| dot | strided | f64 | 10000000 | 12.2 ms | 13.2 ms | 12.1 ms | 13.4 ms | 13.7 ms |
| axpy | strided | f64 | 1 | 2.38 ns | 606 ns | 3.96 ns | 6.11 ns | 7.73 ns |
| axpy | strided | f64 | 4 | 3.69 ns | 36.6 ns | 5.43 ns | 14.3 ns | 7.46 ns |
| axpy | strided | f64 | 16 | 10.4 ns | 41.5 ns | 14.6 ns | 16.3 ns | 10.9 ns |
| axpy | strided | f64 | 64 | 37.2 ns | 57.5 ns | 49.2 ns | 51.3 ns | 28.4 ns |
| axpy | strided | f64 | 256 | 182 ns | 137 ns | 201 ns | 123 ns | 111 ns |
| axpy | strided | f64 | 1000 | 732 ns | 427 ns | 450 ns | 343 ns | 321 ns |
| axpy | strided | f64 | 10000 | 6.39 us | 4.16 us | 4.17 us | 4.03 us | 4.89 us |
| axpy | strided | f64 | 100000 | 86.4 us | 88.9 us | 89.0 us | 85.9 us | 129 us |
| axpy | strided | f64 | 1000000 | 1.25 ms | 1.17 ms | 1.19 ms | 1.07 ms | 1.65 ms |
| axpy | strided | f64 | 10000000 | 14.7 ms | 14.5 ms | 15.0 ms | 13.1 ms | 15.0 ms |
| axpySelf | strided | f64 | 1 | 3.59 ns | 680 ns | 5.86 ns | 5.68 ns | 7.40 ns |
| axpySelf | strided | f64 | 4 | 5.76 ns | 43.3 ns | 7.16 ns | 7.66 ns | 7.26 ns |
| axpySelf | strided | f64 | 16 | 12.6 ns | 41.6 ns | 14.1 ns | 16.7 ns | 10.9 ns |
| axpySelf | strided | f64 | 64 | 62.0 ns | 82.2 ns | 65.0 ns | 61.4 ns | 30.8 ns |
| axpySelf | strided | f64 | 256 | 206 ns | 179 ns | 184 ns | 194 ns | 107 ns |
| axpySelf | strided | f64 | 1000 | 569 ns | 456 ns | 517 ns | 612 ns | 312 ns |
| axpySelf | strided | f64 | 10000 | 8.04 us | 5.66 us | 5.67 us | 4.95 us | 5.41 us |
| axpySelf | strided | f64 | 100000 | 105 us | 110 us | 109 us | 88.8 us | 123 us |
| axpySelf | strided | f64 | 1000000 | 1.31 ms | 1.25 ms | 1.18 ms | 1.11 ms | 1.70 ms |
| axpySelf | strided | f64 | 10000000 | 14.7 ms | 13.2 ms | 13.0 ms | 13.2 ms | 14.3 ms |
| scal | strided | f64 | 1 | 2.70 ns | 433 ns | 3.16 ns | 3.35 ns | 6.48 ns |
| scal | strided | f64 | 4 | 3.45 ns | 24.3 ns | 4.26 ns | 4.41 ns | 6.86 ns |
| scal | strided | f64 | 16 | 10.8 ns | 32.6 ns | 18.4 ns | 15.0 ns | 8.62 ns |
| scal | strided | f64 | 64 | 51.0 ns | 49.5 ns | 50.1 ns | 49.1 ns | 20.0 ns |
| scal | strided | f64 | 256 | 126 ns | 79.4 ns | 126 ns | 91.2 ns | 61.0 ns |
| scal | strided | f64 | 1000 | 437 ns | 243 ns | 256 ns | 266 ns | 179 ns |
| scal | strided | f64 | 10000 | 4.73 us | 2.84 us | 2.86 us | 3.23 us | 3.61 us |
| scal | strided | f64 | 100000 | 62.0 us | 61.0 us | 67.3 us | 69.6 us | 74.8 us |
| scal | strided | f64 | 1000000 | 762 us | 807 us | 777 us | 687 us | 1.03 ms |
| scal | strided | f64 | 10000000 | 12.4 ms | 10.3 ms | 9.70 ms | 9.07 ms | 9.35 ms |
| mul | strided | f64 | 1 | 3.36 ns | 750 ns | 4.05 ns | 3.35 ns | - |
| mul | strided | f64 | 4 | 4.07 ns | 49.4 ns | 5.44 ns | 5.00 ns | - |
| mul | strided | f64 | 16 | 10.0 ns | 41.9 ns | 11.8 ns | 11.8 ns | - |
| mul | strided | f64 | 64 | 36.0 ns | 59.5 ns | 39.1 ns | 51.1 ns | - |
| mul | strided | f64 | 256 | 148 ns | 129 ns | 156 ns | 170 ns | - |
| mul | strided | f64 | 1000 | 551 ns | 351 ns | 568 ns | 463 ns | - |
| mul | strided | f64 | 10000 | 7.32 us | 5.14 us | 7.84 us | 5.24 us | - |
| mul | strided | f64 | 100000 | 105 us | 112 us | 107 us | 109 us | - |
| mul | strided | f64 | 1000000 | 1.26 ms | 1.14 ms | 1.28 ms | 1.30 ms | - |
| mul | strided | f64 | 10000000 | 14.5 ms | 13.7 ms | 14.7 ms | 13.8 ms | - |
| gemv | strided | f64 | 4 | 34.5 ns | 2.28 us | 49.9 ns | 33.7 ns | 34.2 ns |
| gemv | strided | f64 | 16 | 159 ns | 2.94 us | 178 ns | 157 ns | 58.9 ns |
| gemv | strided | f64 | 64 | 1.97 us | 3.67 us | 2.38 us | 1.77 us | 496 ns |
| gemv | strided | f64 | 288 | 46.9 us | 17.1 us | 42.2 us | 18.0 us | 6.66 us |
| gemv | strided | f64 | 1000 | 557 us | 179 us | 185 us | 198 us | 141 us |
| gemv | strided | f64 | 2000 | 2.65 ms | 1.11 ms | 1.14 ms | 1.17 ms | 990 us |
| gemvNew | strided | f64 | 4 | 98.6 ns | 1.79 us | 113 ns | 72.9 ns | 39.5 ns |
| gemvNew | strided | f64 | 16 | 282 ns | 2.37 us | 288 ns | 194 ns | 60.4 ns |
| gemvNew | strided | f64 | 64 | 2.57 us | 3.84 us | 1.79 us | 1.74 us | 466 ns |
| gemvNew | strided | f64 | 288 | 41.7 us | 15.2 us | 41.2 us | 15.9 us | 6.37 us |
| gemvNew | strided | f64 | 1000 | 572 us | 183 us | 189 us | 191 us | 143 us |
| gemvNew | strided | f64 | 2000 | 2.65 ms | 1.12 ms | 1.16 ms | 1.13 ms | 991 us |
| ger | strided | f64 | 4 | 41.2 ns | 99.8 ns | 41.3 ns | 39.9 ns | 29.8 ns |
| ger | strided | f64 | 16 | 279 ns | 250 ns | 231 ns | 212 ns | 84.4 ns |
| ger | strided | f64 | 64 | 2.87 us | 1.79 us | 1.79 us | 1.84 us | 704 ns |
| ger | strided | f64 | 288 | 52.7 us | 35.5 us | 35.5 us | 34.5 us | 13.1 us |
| ger | strided | f64 | 1000 | 638 us | 465 us | 468 us | 440 us | 382 us |
| ger | strided | f64 | 2000 | 2.91 ms | 2.41 ms | 3.33 ms | 2.39 ms | 1.46 ms |
| gemm | strided | f64 | 4 | 101 ns | 4.68 us | 102 ns | 82.5 ns | 69.2 ns |
| gemm | strided | f64 | 16 | 2.83 us | 7.66 us | 2.73 us | 2.32 us | 297 ns |
| gemm | strided | f64 | 64 | 159 us | 55.9 us | 52.4 us | 55.9 us | 17.0 us |
| gemm | strided | f64 | 288 | 15.1 ms | 1.67 ms | 1.67 ms | 1.96 ms | 1.06 ms |
| gemm | strided | f64 | 1000 | 843 ms | 48.7 ms | 51.3 ms | 61.5 ms | 42.3 ms |
| gemm | strided | f64 | 2000 | 15.2 s | 447 ms | 465 ms | 445 ms | 333 ms |
| gemmNew | strided | f64 | 4 | 308 ns | 3.18 us | 304 ns | 272 ns | 57.3 ns |
| gemmNew | strided | f64 | 16 | 2.64 us | 5.16 us | 2.38 us | 2.37 us | 316 ns |
| gemmNew | strided | f64 | 64 | 111 us | 43.0 us | 43.1 us | 46.6 us | 16.7 us |
| gemmNew | strided | f64 | 288 | 14.9 ms | 1.57 ms | 1.58 ms | 1.74 ms | 1.01 ms |
| gemmNew | strided | f64 | 1000 | 823 ms | 47.3 ms | 50.9 ms | 58.2 ms | 41.9 ms |
| gemmNew | strided | f64 | 2000 | 15.5 s | 450 ms | 451 ms | 503 ms | 369 ms |
| sum | colmajor | f64 | 1 | 5.30 ns | 622 ns | 7.86 ns | 6.48 ns | - |
| sum | colmajor | f64 | 4 | 6.10 ns | 938 ns | 9.81 ns | 8.04 ns | - |
| sum | colmajor | f64 | 16 | 12.9 ns | 754 ns | 16.8 ns | 17.0 ns | - |
| sum | colmajor | f64 | 64 | 50.0 ns | 750 ns | 53.8 ns | 52.0 ns | - |
| sum | colmajor | f64 | 256 | 220 ns | 711 ns | 227 ns | 258 ns | - |
| sum | colmajor | f64 | 1000 | 905 ns | 721 ns | 939 ns | 941 ns | - |
| sum | colmajor | f64 | 10000 | 11.5 us | 1.94 us | 2.08 us | 1.75 us | - |
| sum | colmajor | f64 | 100000 | 120 us | 12.4 us | 12.5 us | 11.4 us | - |
| sum | colmajor | f64 | 1000000 | 1.01 ms | 139 us | 143 us | 176 us | - |
| sum | colmajor | f64 | 10000000 | 10.1 ms | 3.08 ms | 3.10 ms | 3.56 ms | - |
| dot | colmajor | f64 | 1 | 5.65 ns | 731 ns | 7.95 ns | 10.0 ns | 5.65 ns |
| dot | colmajor | f64 | 4 | 6.62 ns | 1.14 us | 8.75 ns | 10.7 ns | 6.62 ns |
| dot | colmajor | f64 | 16 | 16.5 ns | 1.17 us | 18.7 ns | 20.2 ns | 7.64 ns |
| dot | colmajor | f64 | 64 | 69.9 ns | 1.42 us | 75.2 ns | 64.5 ns | 12.2 ns |
| dot | colmajor | f64 | 256 | 300 ns | 1.50 us | 315 ns | 276 ns | 23.7 ns |
| dot | colmajor | f64 | 1000 | 1.01 us | 1.27 us | 995 ns | 969 ns | 83.6 ns |
| dot | colmajor | f64 | 10000 | 9.55 us | 2.70 us | 2.84 us | 2.85 us | 1.76 us |
| dot | colmajor | f64 | 100000 | 97.8 us | 21.6 us | 22.2 us | 22.8 us | 23.8 us |
| dot | colmajor | f64 | 1000000 | 1.01 ms | 237 us | 244 us | 240 us | 352 us |
| dot | colmajor | f64 | 10000000 | 13.4 ms | 6.35 ms | 6.52 ms | 5.24 ms | 5.93 ms |
| axpy | colmajor | f64 | 1 | 5.30 ns | 683 ns | 7.94 ns | 6.32 ns | 5.18 ns |
| axpy | colmajor | f64 | 4 | 6.71 ns | 737 ns | 10.1 ns | 9.81 ns | 6.32 ns |
| axpy | colmajor | f64 | 16 | 24.4 ns | 940 ns | 24.0 ns | 28.7 ns | 6.96 ns |
| axpy | colmajor | f64 | 64 | 73.3 ns | 984 ns | 76.4 ns | 96.8 ns | 20.7 ns |
| axpy | colmajor | f64 | 256 | 249 ns | 1.15 us | 266 ns | 341 ns | 42.6 ns |
| axpy | colmajor | f64 | 1000 | 935 ns | 1.83 us | 1.08 us | 1.41 us | 123 ns |
| axpy | colmajor | f64 | 10000 | 11.8 us | 11.7 us | 12.5 us | 12.2 us | 2.15 us |
| axpy | colmajor | f64 | 100000 | 134 us | 119 us | 123 us | 130 us | 43.0 us |
| axpy | colmajor | f64 | 1000000 | 1.09 ms | 968 us | 1.07 ms | 1.13 ms | 562 us |
| axpy | colmajor | f64 | 10000000 | 11.1 ms | 9.66 ms | 11.8 ms | 11.3 ms | 6.70 ms |
| axpySelf | colmajor | f64 | 1 | 5.35 ns | 488 ns | 8.91 ns | 8.89 ns | 5.32 ns |
| axpySelf | colmajor | f64 | 4 | 8.50 ns | 766 ns | 15.6 ns | 12.3 ns | 6.52 ns |
| axpySelf | colmajor | f64 | 16 | 29.6 ns | 1.19 us | 34.3 ns | 28.0 ns | 7.62 ns |
| axpySelf | colmajor | f64 | 64 | 83.6 ns | 1.03 us | 87.4 ns | 82.2 ns | 13.0 ns |
| axpySelf | colmajor | f64 | 256 | 274 ns | 1.15 us | 286 ns | 287 ns | 23.5 ns |
| axpySelf | colmajor | f64 | 1000 | 1.14 us | 1.85 us | 1.18 us | 1.07 us | 73.4 ns |
| axpySelf | colmajor | f64 | 10000 | 10.2 us | 10.0 us | 10.6 us | 10.7 us | 1.72 us |
| axpySelf | colmajor | f64 | 100000 | 112 us | 113 us | 132 us | 144 us | 41.5 us |
| axpySelf | colmajor | f64 | 1000000 | 1.40 ms | 1.24 ms | 1.41 ms | 1.20 ms | 560 us |
| axpySelf | colmajor | f64 | 10000000 | 12.9 ms | 10.8 ms | 12.5 ms | 11.0 ms | 6.70 ms |
| scal | colmajor | f64 | 1 | 4.15 ns | 381 ns | 5.90 ns | 7.27 ns | 5.87 ns |
| scal | colmajor | f64 | 4 | 5.18 ns | 455 ns | 10.6 ns | 14.6 ns | 7.54 ns |
| scal | colmajor | f64 | 16 | 18.7 ns | 648 ns | 22.2 ns | 31.5 ns | 9.81 ns |
| scal | colmajor | f64 | 64 | 55.9 ns | 669 ns | 59.1 ns | 107 ns | 20.0 ns |
| scal | colmajor | f64 | 256 | 336 ns | 1.44 us | 250 ns | 251 ns | 17.6 ns |
| scal | colmajor | f64 | 1000 | 963 ns | 1.77 us | 1.05 us | 933 ns | 58.5 ns |
| scal | colmajor | f64 | 10000 | 7.84 us | 7.12 us | 7.00 us | 7.08 us | 1.50 us |
| scal | colmajor | f64 | 100000 | 66.6 us | 59.9 us | 68.5 us | 65.2 us | 19.6 us |
| scal | colmajor | f64 | 1000000 | 706 us | 672 us | 723 us | 674 us | 441 us |
| scal | colmajor | f64 | 10000000 | 7.88 ms | 7.03 ms | 8.26 ms | 6.92 ms | 4.15 ms |
| mul | colmajor | f64 | 1 | 4.04 ns | 560 ns | 5.98 ns | 6.36 ns | - |
| mul | colmajor | f64 | 4 | 5.44 ns | 691 ns | 12.5 ns | 11.0 ns | - |
| mul | colmajor | f64 | 16 | 33.7 ns | 1.18 us | 35.0 ns | 26.7 ns | - |
| mul | colmajor | f64 | 64 | 80.8 ns | 1.26 us | 81.1 ns | 78.3 ns | - |
| mul | colmajor | f64 | 256 | 203 ns | 1.16 us | 218 ns | 279 ns | - |
| mul | colmajor | f64 | 1000 | 744 ns | 1.79 us | 1.03 us | 760 ns | - |
| mul | colmajor | f64 | 10000 | 8.07 us | 9.66 us | 8.20 us | 8.38 us | - |
| mul | colmajor | f64 | 100000 | 86.9 us | 94.6 us | 88.1 us | 87.6 us | - |
| mul | colmajor | f64 | 1000000 | 1.08 ms | 1.19 ms | 1.17 ms | 894 us | - |
| mul | colmajor | f64 | 10000000 | 12.3 ms | 13.0 ms | 14.2 ms | 10.1 ms | - |
| gemv | colmajor | f64 | 4 | 18.6 ns | 1.40 us | 23.0 ns | 21.6 ns | 24.7 ns |
| gemv | colmajor | f64 | 16 | 152 ns | 1.84 us | 157 ns | 132 ns | 44.4 ns |
| gemv | colmajor | f64 | 64 | 1.63 us | 1.81 us | 1.57 us | 1.52 us | 338 ns |
| gemv | colmajor | f64 | 288 | 53.1 us | 14.3 us | 53.0 us | 16.7 us | 6.43 us |
| gemv | colmajor | f64 | 1000 | 690 us | 203 us | 207 us | 252 us | 136 us |
| gemv | colmajor | f64 | 2000 | 6.28 ms | 1.54 ms | 1.56 ms | 1.56 ms | 998 us |
| gemvNew | colmajor | f64 | 4 | 64.4 ns | 910 ns | 68.9 ns | 59.0 ns | 24.9 ns |
| gemvNew | colmajor | f64 | 16 | 204 ns | 1.13 us | 208 ns | 169 ns | 49.8 ns |
| gemvNew | colmajor | f64 | 64 | 1.58 us | 1.18 us | 1.54 us | 1.57 us | 398 ns |
| gemvNew | colmajor | f64 | 288 | 53.4 us | 14.2 us | 54.7 us | 15.8 us | 6.52 us |
| gemvNew | colmajor | f64 | 1000 | 697 us | 203 us | 210 us | 228 us | 140 us |
| gemvNew | colmajor | f64 | 2000 | 6.21 ms | 1.52 ms | 1.56 ms | 2.42 ms | 1.02 ms |
| ger | colmajor | f64 | 4 | 43.1 ns | 103 ns | 38.7 ns | 30.4 ns | 25.3 ns |
| ger | colmajor | f64 | 16 | 383 ns | 170 ns | 177 ns | 119 ns | 93.3 ns |
| ger | colmajor | f64 | 64 | 3.75 us | 884 ns | 868 ns | 765 ns | 773 ns |
| ger | colmajor | f64 | 288 | 126 us | 17.0 us | 17.0 us | 16.7 us | 12.4 us |
| ger | colmajor | f64 | 1000 | 1.39 ms | 342 us | 357 us | 347 us | 334 us |
| ger | colmajor | f64 | 2000 | 8.03 ms | 1.45 ms | 1.49 ms | 1.46 ms | 1.34 ms |
| gemm | colmajor | f64 | 4 | 99.0 ns | 4.19 us | 93.7 ns | 102 ns | 71.6 ns |
| gemm | colmajor | f64 | 16 | 2.47 us | 7.08 us | 2.48 us | 2.68 us | 357 ns |
| gemm | colmajor | f64 | 64 | 106 us | 48.2 us | 46.7 us | 59.9 us | 15.8 us |
| gemm | colmajor | f64 | 288 | 15.2 ms | 1.70 ms | 1.74 ms | 2.16 ms | 1.06 ms |
| gemm | colmajor | f64 | 1000 | 626 ms | 68.7 ms | 61.1 ms | 59.6 ms | 41.1 ms |
| gemm | colmajor | f64 | 2000 | 7.97 s | 464 ms | 471 ms | 474 ms | 336 ms |
| gemmNew | colmajor | f64 | 4 | 295 ns | 3.10 us | 301 ns | 301 ns | 59.1 ns |
| gemmNew | colmajor | f64 | 16 | 2.80 us | 5.67 us | 2.77 us | 2.85 us | 364 ns |
| gemmNew | colmajor | f64 | 64 | 96.6 us | 44.0 us | 42.9 us | 57.5 us | 14.8 us |
| gemmNew | colmajor | f64 | 288 | 15.2 ms | 1.53 ms | 1.58 ms | 2.15 ms | 1.01 ms |
| gemmNew | colmajor | f64 | 1000 | 585 ms | 62.0 ms | 65.7 ms | 71.3 ms | 40.6 ms |
| gemmNew | colmajor | f64 | 2000 | 7.79 s | 465 ms | 477 ms | 513 ms | 347 ms |
