## The tables against the best of the two implementations

For every row, `best` is the faster of `generic` and `compiled`. A table's **choice** is the implementation
whose time its `auto` is closer to; the choice is **wrong** when it is more than 10% slower than the other one
(what a better table fixes). **Choice loss** is `chosen / best`, **dispatch** is `auto / chosen` (the cost
of the dispatch itself, which no table removes), **total** is `auto / best`. Geometric means.

| precision | layout | rows | default: wrong | default: choice loss | default: dispatch | default: total | tuned: wrong | tuned: choice loss | tuned: dispatch | tuned: total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | colmajor | 90 | 8 | 1.01 | 1.08 | 1.10 | 4 | 1.01 | 1.10 | 1.11 |
| f32 | contig | 90 | 4 | 1.02 | 1.09 | 1.11 | 2 | 1.01 | 1.07 | 1.07 |
| f32 | strided | 90 | 16 | 1.07 | 1.08 | 1.16 | 7 | 1.03 | 1.03 | 1.07 |
| f64 | colmajor | 90 | 7 | 1.01 | 1.10 | 1.12 | 3 | 1.01 | 1.11 | 1.12 |
| f64 | contig | 90 | 4 | 1.01 | 1.09 | 1.11 | 2 | 1.00 | 1.07 | 1.08 |
| f64 | strided | 90 | 17 | 1.08 | 1.09 | 1.17 | 12 | 1.04 | 1.04 | 1.08 |
| all | all | 540 | 56 | 1.04 | 1.09 | 1.13 | 30 | 1.02 | 1.07 | 1.09 |

### Wrong choices (the chosen implementation more than 10% slower than the other)

`work` is the unit of the tuning tables: `n` for vectors, `n^2` for `gemv`, `gemvNew`, `ger`, `n^3` for
`gemm`, `gemmNew`.

| op | layout | prec | n | work | generic | compiled | default | tuned | default chose | tuned chose |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| sum | contig | f32 | 256 | 256 | 105 ns | 51.4 ns | 110 ns | 69.3 ns | **generic** (2.05x) | compiled |
| dot | contig | f32 | 256 | 256 | 144 ns | 84.2 ns | 148 ns | 70.6 ns | **generic** (1.71x) | compiled |
| axpy | contig | f32 | 64 | 64 | 46.7 ns | 39.4 ns | 40.5 ns | 48.0 ns | compiled | **generic** (1.19x) |
| axpySelf | contig | f32 | 64 | 64 | 47.1 ns | 36.4 ns | 51.0 ns | 51.2 ns | **generic** (1.29x) | **generic** (1.29x) |
| gemvNew | contig | f32 | 64 | 4096 | 1.47 us | 1.17 us | 1.53 us | 1.26 us | **generic** (1.26x) | compiled |
| sum | strided | f32 | 1000 | 1000 | 503 ns | 276 ns | 510 ns | 290 ns | **generic** (1.82x) | compiled |
| sum | strided | f32 | 10000 | 10000 | 5.17 us | 2.36 us | 5.26 us | 2.50 us | **generic** (2.19x) | compiled |
| sum | strided | f32 | 100000 | 100000 | 52.5 us | 23.0 us | 52.9 us | 24.5 us | **generic** (2.28x) | compiled |
| sum | strided | f32 | 1000000 | 1000000 | 543 us | 246 us | 629 us | 255 us | **generic** (2.21x) | compiled |
| sum | strided | f32 | 10000000 | 10000000 | 7.41 ms | 4.16 ms | 7.64 ms | 3.51 ms | **generic** (1.78x) | compiled |
| dot | strided | f32 | 256 | 256 | 119 ns | 175 ns | 122 ns | 162 ns | generic | **compiled** (1.47x) |
| dot | strided | f32 | 100000 | 100000 | 71.9 us | 63.2 us | 72.0 us | 50.5 us | **generic** (1.14x) | compiled |
| dot | strided | f32 | 10000000 | 10000000 | 7.50 ms | 6.50 ms | 7.41 ms | 6.24 ms | **generic** (1.15x) | compiled |
| axpy | strided | f32 | 256 | 256 | 172 ns | 135 ns | 177 ns | 182 ns | **generic** (1.28x) | **generic** (1.28x) |
| axpy | strided | f32 | 1000 | 1000 | 602 ns | 383 ns | 392 ns | 500 ns | compiled | **generic** (1.57x) |
| scal | strided | f32 | 16 | 16 | 9.30 ns | 27.0 ns | 14.2 ns | 17.8 ns | generic | **compiled** (2.90x) |
| scal | strided | f32 | 64 | 64 | 27.7 ns | 39.4 ns | 40.8 ns | 61.3 ns | **compiled** (1.42x) | **compiled** (1.42x) |
| scal | strided | f32 | 256 | 256 | 137 ns | 101 ns | 157 ns | 96.1 ns | **generic** (1.35x) | compiled |
| mul | strided | f32 | 256 | 256 | 173 ns | 141 ns | 170 ns | 147 ns | **generic** (1.23x) | compiled |
| mul | strided | f32 | 1000 | 1000 | 584 ns | 368 ns | 576 ns | 381 ns | **generic** (1.59x) | compiled |
| mul | strided | f32 | 10000 | 10000 | 5.65 us | 4.12 us | 5.76 us | 4.15 us | **generic** (1.37x) | compiled |
| mul | strided | f32 | 100000 | 100000 | 61.2 us | 47.9 us | 61.6 us | 47.2 us | **generic** (1.28x) | compiled |
| mul | strided | f32 | 1000000 | 1000000 | 649 us | 562 us | 771 us | 531 us | **generic** (1.15x) | compiled |
| mul | strided | f32 | 10000000 | 10000000 | 9.94 ms | 8.73 ms | 9.91 ms | 8.31 ms | **generic** (1.14x) | compiled |
| gemv | strided | f32 | 2000 | 4000000 | 2.45 ms | 2.10 ms | 2.09 ms | 2.65 ms | compiled | **generic** (1.16x) |
| gemvNew | strided | f32 | 2000 | 4000000 | 2.68 ms | 2.17 ms | 2.10 ms | 2.47 ms | compiled | **generic** (1.24x) |
| axpySelf | colmajor | f32 | 100000 | 100000 | 110 us | 98.6 us | 110 us | 99.7 us | **generic** (1.11x) | compiled |
| axpySelf | colmajor | f32 | 1000000 | 1000000 | 1.17 ms | 1.03 ms | 1.16 ms | 1.02 ms | **generic** (1.14x) | compiled |
| scal | colmajor | f32 | 10000 | 10000 | 6.97 us | 7.75 us | 7.76 us | 8.14 us | **compiled** (1.11x) | **compiled** (1.11x) |
| scal | colmajor | f32 | 100000 | 100000 | 87.0 us | 78.2 us | 88.2 us | 75.6 us | **generic** (1.11x) | compiled |
| scal | colmajor | f32 | 1000000 | 1000000 | 869 us | 711 us | 796 us | 788 us | **generic** (1.22x) | **generic** (1.22x) |
| scal | colmajor | f32 | 10000000 | 10000000 | 7.31 ms | 6.43 ms | 7.57 ms | 8.09 ms | **generic** (1.14x) | **generic** (1.14x) |
| gemv | colmajor | f32 | 1000 | 1000000 | 825 us | 1.02 ms | 951 us | 701 us | **compiled** (1.24x) | generic |
| gemvNew | colmajor | f32 | 1000 | 1000000 | 777 us | 927 us | 931 us | 858 us | **compiled** (1.19x) | **compiled** (1.19x) |
| sum | contig | f64 | 256 | 256 | 105 ns | 59.2 ns | 117 ns | 78.9 ns | **generic** (1.78x) | compiled |
| dot | contig | f64 | 256 | 256 | 145 ns | 99.5 ns | 162 ns | 81.8 ns | **generic** (1.46x) | compiled |
| scal | contig | f64 | 64 | 64 | 28.6 ns | 25.1 ns | 31.5 ns | 37.0 ns | **generic** (1.14x) | **generic** (1.14x) |
| mul | contig | f64 | 64 | 64 | 36.6 ns | 42.5 ns | 46.4 ns | 65.2 ns | **compiled** (1.16x) | **compiled** (1.16x) |
| sum | strided | f64 | 1000 | 1000 | 487 ns | 235 ns | 499 ns | 253 ns | **generic** (2.08x) | compiled |
| sum | strided | f64 | 10000 | 10000 | 5.22 us | 2.05 us | 5.41 us | 2.17 us | **generic** (2.54x) | compiled |
| sum | strided | f64 | 100000 | 100000 | 52.2 us | 21.6 us | 56.2 us | 23.4 us | **generic** (2.42x) | compiled |
| sum | strided | f64 | 1000000 | 1000000 | 678 us | 316 us | 721 us | 281 us | **generic** (2.14x) | compiled |
| sum | strided | f64 | 10000000 | 10000000 | 8.39 ms | 7.20 ms | 8.13 ms | 6.49 ms | **generic** (1.17x) | compiled |
| dot | strided | f64 | 256 | 256 | 121 ns | 153 ns | 122 ns | 151 ns | generic | **compiled** (1.27x) |
| dot | strided | f64 | 1000 | 1000 | 538 ns | 442 ns | 561 ns | 566 ns | **generic** (1.22x) | **generic** (1.22x) |
| dot | strided | f64 | 10000 | 10000 | 6.92 us | 5.40 us | 7.18 us | 4.31 us | **generic** (1.28x) | compiled |
| dot | strided | f64 | 100000 | 100000 | 76.2 us | 67.2 us | 80.0 us | 50.6 us | **generic** (1.13x) | compiled |
| axpy | strided | f64 | 256 | 256 | 164 ns | 137 ns | 171 ns | 195 ns | **generic** (1.20x) | **generic** (1.20x) |
| axpy | strided | f64 | 1000 | 1000 | 584 ns | 369 ns | 382 ns | 512 ns | compiled | **generic** (1.58x) |
| axpy | strided | f64 | 10000 | 10000 | 6.95 us | 4.41 us | 4.47 us | 5.56 us | compiled | **generic** (1.58x) |
| axpySelf | strided | f64 | 100000 | 100000 | 87.5 us | 99.5 us | 104 us | 106 us | **compiled** (1.14x) | **compiled** (1.14x) |
| scal | strided | f64 | 64 | 64 | 27.2 ns | 39.3 ns | 37.6 ns | 50.4 ns | **compiled** (1.44x) | **compiled** (1.44x) |
| scal | strided | f64 | 256 | 256 | 147 ns | 99.9 ns | 158 ns | 92.5 ns | **generic** (1.47x) | compiled |
| mul | strided | f64 | 256 | 256 | 157 ns | 131 ns | 166 ns | 144 ns | **generic** (1.20x) | **generic** (1.20x) |
| mul | strided | f64 | 1000 | 1000 | 568 ns | 357 ns | 576 ns | 370 ns | **generic** (1.59x) | compiled |
| mul | strided | f64 | 10000 | 10000 | 6.15 us | 4.14 us | 6.23 us | 4.09 us | **generic** (1.49x) | compiled |
| gemv | strided | f64 | 288 | 82944 | 51.7 us | 45.8 us | 56.7 us | 44.8 us | **generic** (1.13x) | compiled |
| gemv | strided | f64 | 1000 | 1000000 | 607 us | 439 us | 454 us | 521 us | compiled | **generic** (1.38x) |
| gemv | strided | f64 | 2000 | 4000000 | 2.64 ms | 2.09 ms | 2.11 ms | 2.55 ms | compiled | **generic** (1.26x) |
| gemvNew | strided | f64 | 288 | 82944 | 52.6 us | 43.1 us | 54.0 us | 34.9 us | **generic** (1.22x) | compiled |
| gemvNew | strided | f64 | 2000 | 4000000 | 2.65 ms | 2.06 ms | 2.11 ms | 2.43 ms | compiled | **generic** (1.29x) |
| ger | strided | f64 | 16 | 256 | 225 ns | 190 ns | 202 ns | 214 ns | compiled | **generic** (1.19x) |
| axpySelf | colmajor | f64 | 10000 | 10000 | 11.6 us | 9.90 us | 10.8 us | 10.1 us | **generic** (1.17x) | compiled |
| axpySelf | colmajor | f64 | 100000 | 100000 | 113 us | 95.4 us | 112 us | 93.6 us | **generic** (1.19x) | compiled |
| axpySelf | colmajor | f64 | 1000000 | 1000000 | 1.14 ms | 982 us | 1.17 ms | 937 us | **generic** (1.16x) | compiled |
| axpySelf | colmajor | f64 | 10000000 | 10000000 | 14.8 ms | 12.1 ms | 15.4 ms | 9.23 ms | **generic** (1.23x) | compiled |
| scal | colmajor | f64 | 1000 | 1000 | 645 ns | 1.31 us | 752 ns | 1.00 us | generic | **compiled** (2.03x) |
| scal | colmajor | f64 | 100000 | 100000 | 92.5 us | 79.7 us | 96.2 us | 80.9 us | **generic** (1.16x) | compiled |
| scal | colmajor | f64 | 1000000 | 1000000 | 787 us | 692 us | 789 us | 840 us | **generic** (1.14x) | **generic** (1.14x) |
| mul | colmajor | f64 | 10000000 | 10000000 | 10.9 ms | 12.7 ms | 13.1 ms | 10.1 ms | **compiled** (1.17x) | generic |
| gemvNew | colmajor | f64 | 288 | 82944 | 62.8 us | 76.6 us | 68.3 us | 76.8 us | generic | **compiled** (1.22x) |

## Against OpenBLAS (one thread)

`ours` is the tuned `auto` (the default `auto` where there is no tuned row); `ours / blas` above 1 means
OpenBLAS is faster. The largest two sizes of every operation, and `gemm` at every size.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| dot | contig | f32 | 1000000 | 133 us | 147 us | 0.90 |
| dot | contig | f32 | 10000000 | 3.02 ms | 2.74 ms | 1.10 |
| axpy | contig | f32 | 1000000 | 218 us | 226 us | 0.96 |
| axpy | contig | f32 | 10000000 | 2.94 ms | 3.18 ms | 0.92 |
| axpySelf | contig | f32 | 1000000 | 207 us | 219 us | 0.95 |
| axpySelf | contig | f32 | 10000000 | 2.92 ms | 3.22 ms | 0.91 |
| scal | contig | f32 | 1000000 | 205 us | 161 us | 1.28 |
| scal | contig | f32 | 10000000 | 1.87 ms | 1.77 ms | 1.06 |
| gemv | contig | f32 | 1000 | 91.6 us | 67.0 us | 1.37 |
| gemv | contig | f32 | 2000 | 355 us | 383 us | 0.93 |
| gemvNew | contig | f32 | 1000 | 92.9 us | 68.8 us | 1.35 |
| gemvNew | contig | f32 | 2000 | 353 us | 384 us | 0.92 |
| ger | contig | f32 | 1000 | 170 us | 178 us | 0.95 |
| ger | contig | f32 | 2000 | 665 us | 850 us | 0.78 |
| gemm | contig | f32 | 4 | 116 ns | 98.0 ns | 1.18 |
| gemm | contig | f32 | 16 | 2.33 us | 242 ns | 9.60 |
| gemm | contig | f32 | 64 | 10.9 us | 6.78 us | 1.60 |
| gemm | contig | f32 | 288 | 546 us | 492 us | 1.11 |
| gemm | contig | f32 | 1000 | 21.7 ms | 19.4 ms | 1.12 |
| gemm | contig | f32 | 2000 | 176 ms | 167 ms | 1.05 |
| gemmNew | contig | f32 | 4 | 308 ns | 62.2 ns | 4.95 |
| gemmNew | contig | f32 | 16 | 1.20 us | 223 ns | 5.37 |
| gemmNew | contig | f32 | 64 | 7.70 us | 6.40 us | 1.20 |
| gemmNew | contig | f32 | 288 | 495 us | 483 us | 1.02 |
| gemmNew | contig | f32 | 1000 | 21.3 ms | 19.9 ms | 1.07 |
| gemmNew | contig | f32 | 2000 | 208 ms | 164 ms | 1.27 |
| dot | strided | f32 | 1000000 | 519 us | 535 us | 0.97 |
| dot | strided | f32 | 10000000 | 6.24 ms | 7.67 ms | 0.81 |
| axpy | strided | f32 | 1000000 | 508 us | 584 us | 0.87 |
| axpy | strided | f32 | 10000000 | 7.47 ms | 7.92 ms | 0.94 |
| axpySelf | strided | f32 | 1000000 | 583 us | 587 us | 0.99 |
| axpySelf | strided | f32 | 10000000 | 8.97 ms | 7.82 ms | 1.15 |
| scal | strided | f32 | 1000000 | 319 us | 397 us | 0.80 |
| scal | strided | f32 | 10000000 | 4.85 ms | 5.39 ms | 0.90 |
| gemv | strided | f32 | 1000 | 633 us | 93.0 us | 6.81 |
| gemv | strided | f32 | 2000 | 2.65 ms | 379 us | 6.99 |
| gemvNew | strided | f32 | 1000 | 526 us | 95.7 us | 5.49 |
| gemvNew | strided | f32 | 2000 | 2.47 ms | 366 us | 6.75 |
| ger | strided | f32 | 1000 | 350 us | 241 us | 1.45 |
| ger | strided | f32 | 2000 | 1.41 ms | 877 us | 1.61 |
| gemm | strided | f32 | 4 | 106 ns | 83.8 ns | 1.26 |
| gemm | strided | f32 | 16 | 2.31 us | 233 ns | 9.90 |
| gemm | strided | f32 | 64 | 42.1 us | 6.25 us | 6.75 |
| gemm | strided | f32 | 288 | 1.09 ms | 503 us | 2.17 |
| gemm | strided | f32 | 1000 | 27.8 ms | 24.5 ms | 1.14 |
| gemm | strided | f32 | 2000 | 207 ms | 163 ms | 1.27 |
| gemmNew | strided | f32 | 4 | 319 ns | 70.3 ns | 4.54 |
| gemmNew | strided | f32 | 16 | 2.53 us | 203 ns | 12.49 |
| gemmNew | strided | f32 | 64 | 39.8 us | 6.12 us | 6.51 |
| gemmNew | strided | f32 | 288 | 1.23 ms | 512 us | 2.41 |
| gemmNew | strided | f32 | 1000 | 34.4 ms | 25.3 ms | 1.36 |
| gemmNew | strided | f32 | 2000 | 209 ms | 161 ms | 1.30 |
| dot | colmajor | f32 | 1000000 | 1.26 ms | 132 us | 9.55 |
| dot | colmajor | f32 | 10000000 | 13.2 ms | 2.81 ms | 4.69 |
| axpy | colmajor | f32 | 1000000 | 1.17 ms | 219 us | 5.36 |
| axpy | colmajor | f32 | 10000000 | 12.8 ms | 3.20 ms | 4.02 |
| axpySelf | colmajor | f32 | 1000000 | 1.02 ms | 214 us | 4.76 |
| axpySelf | colmajor | f32 | 10000000 | 9.70 ms | 3.21 ms | 3.02 |
| scal | colmajor | f32 | 1000000 | 788 us | 164 us | 4.79 |
| scal | colmajor | f32 | 10000000 | 8.09 ms | 1.79 ms | 4.53 |
| gemv | colmajor | f32 | 1000 | 701 us | 84.4 us | 8.31 |
| gemv | colmajor | f32 | 2000 | 2.33 ms | 310 us | 7.52 |
| gemvNew | colmajor | f32 | 1000 | 858 us | 84.9 us | 10.10 |
| gemvNew | colmajor | f32 | 2000 | 2.56 ms | 321 us | 7.98 |
| ger | colmajor | f32 | 1000 | 216 us | 207 us | 1.04 |
| ger | colmajor | f32 | 2000 | 874 us | 754 us | 1.16 |
| gemm | colmajor | f32 | 4 | 95.6 ns | 91.3 ns | 1.05 |
| gemm | colmajor | f32 | 16 | 2.20 us | 218 ns | 10.09 |
| gemm | colmajor | f32 | 64 | 41.0 us | 6.13 us | 6.69 |
| gemm | colmajor | f32 | 288 | 1.18 ms | 490 us | 2.40 |
| gemm | colmajor | f32 | 1000 | 36.8 ms | 24.4 ms | 1.51 |
| gemm | colmajor | f32 | 2000 | 223 ms | 163 ms | 1.36 |
| gemmNew | colmajor | f32 | 4 | 370 ns | 77.5 ns | 4.77 |
| gemmNew | colmajor | f32 | 16 | 3.09 us | 238 ns | 13.03 |
| gemmNew | colmajor | f32 | 64 | 51.7 us | 6.61 us | 7.83 |
| gemmNew | colmajor | f32 | 288 | 1.42 ms | 485 us | 2.93 |
| gemmNew | colmajor | f32 | 1000 | 32.5 ms | 24.4 ms | 1.33 |
| gemmNew | colmajor | f32 | 2000 | 213 ms | 158 ms | 1.35 |
| dot | contig | f64 | 1000000 | 269 us | 272 us | 0.99 |
| dot | contig | f64 | 10000000 | 6.36 ms | 5.78 ms | 1.10 |
| axpy | contig | f64 | 1000000 | 449 us | 460 us | 0.98 |
| axpy | contig | f64 | 10000000 | 6.52 ms | 6.66 ms | 0.98 |
| axpySelf | contig | f64 | 1000000 | 425 us | 459 us | 0.93 |
| axpySelf | contig | f64 | 10000000 | 6.19 ms | 6.67 ms | 0.93 |
| scal | contig | f64 | 1000000 | 412 us | 328 us | 1.26 |
| scal | contig | f64 | 10000000 | 4.35 ms | 4.27 ms | 1.02 |
| gemv | contig | f64 | 1000 | 164 us | 139 us | 1.18 |
| gemv | contig | f64 | 2000 | 1.05 ms | 929 us | 1.13 |
| gemvNew | contig | f64 | 1000 | 162 us | 154 us | 1.06 |
| gemvNew | contig | f64 | 2000 | 1.05 ms | 959 us | 1.09 |
| ger | contig | f64 | 1000 | 334 us | 421 us | 0.79 |
| ger | contig | f64 | 2000 | 1.29 ms | 1.35 ms | 0.96 |
| gemm | contig | f64 | 4 | 98.9 ns | 104 ns | 0.95 |
| gemm | contig | f64 | 16 | 2.98 us | 389 ns | 7.66 |
| gemm | contig | f64 | 64 | 17.1 us | 13.8 us | 1.25 |
| gemm | contig | f64 | 288 | 1.22 ms | 1.01 ms | 1.21 |
| gemm | contig | f64 | 1000 | 49.4 ms | 50.1 ms | 0.99 |
| gemm | contig | f64 | 2000 | 483 ms | 349 ms | 1.38 |
| gemmNew | contig | f64 | 4 | 279 ns | 71.2 ns | 3.93 |
| gemmNew | contig | f64 | 16 | 1.48 us | 369 ns | 4.00 |
| gemmNew | contig | f64 | 64 | 13.7 us | 13.4 us | 1.02 |
| gemmNew | contig | f64 | 288 | 1.10 ms | 1.00 ms | 1.10 |
| gemmNew | contig | f64 | 1000 | 48.5 ms | 52.2 ms | 0.93 |
| gemmNew | contig | f64 | 2000 | 479 ms | 344 ms | 1.39 |
| dot | strided | f64 | 1000000 | 909 us | 1.10 ms | 0.83 |
| dot | strided | f64 | 10000000 | 12.3 ms | 12.4 ms | 0.99 |
| axpy | strided | f64 | 1000000 | 1.17 ms | 1.24 ms | 0.94 |
| axpy | strided | f64 | 10000000 | 14.1 ms | 14.2 ms | 1.00 |
| axpySelf | strided | f64 | 1000000 | 1.37 ms | 1.45 ms | 0.95 |
| axpySelf | strided | f64 | 10000000 | 14.2 ms | 13.8 ms | 1.03 |
| scal | strided | f64 | 1000000 | 682 us | 899 us | 0.76 |
| scal | strided | f64 | 10000000 | 8.64 ms | 9.32 ms | 0.93 |
| gemv | strided | f64 | 1000 | 521 us | 182 us | 2.86 |
| gemv | strided | f64 | 2000 | 2.55 ms | 975 us | 2.62 |
| gemvNew | strided | f64 | 1000 | 468 us | 182 us | 2.58 |
| gemvNew | strided | f64 | 2000 | 2.43 ms | 995 us | 2.44 |
| ger | strided | f64 | 1000 | 395 us | 445 us | 0.89 |
| ger | strided | f64 | 2000 | 2.30 ms | 1.48 ms | 1.56 |
| gemm | strided | f64 | 4 | 85.3 ns | 88.3 ns | 0.97 |
| gemm | strided | f64 | 16 | 2.19 us | 305 ns | 7.18 |
| gemm | strided | f64 | 64 | 47.0 us | 13.4 us | 3.50 |
| gemm | strided | f64 | 288 | 1.67 ms | 1.10 ms | 1.52 |
| gemm | strided | f64 | 1000 | 55.9 ms | 52.2 ms | 1.07 |
| gemm | strided | f64 | 2000 | 521 ms | 377 ms | 1.38 |
| gemmNew | strided | f64 | 4 | 290 ns | 73.6 ns | 3.94 |
| gemmNew | strided | f64 | 16 | 2.38 us | 288 ns | 8.27 |
| gemmNew | strided | f64 | 64 | 46.9 us | 13.2 us | 3.55 |
| gemmNew | strided | f64 | 288 | 1.95 ms | 1.07 ms | 1.82 |
| gemmNew | strided | f64 | 1000 | 68.2 ms | 51.5 ms | 1.32 |
| gemmNew | strided | f64 | 2000 | 511 ms | 333 ms | 1.53 |
| dot | colmajor | f64 | 1000000 | 1.26 ms | 281 us | 4.48 |
| dot | colmajor | f64 | 10000000 | 12.9 ms | 5.81 ms | 2.22 |
| axpy | colmajor | f64 | 1000000 | 1.23 ms | 461 us | 2.67 |
| axpy | colmajor | f64 | 10000000 | 13.2 ms | 6.89 ms | 1.92 |
| axpySelf | colmajor | f64 | 1000000 | 937 us | 451 us | 2.08 |
| axpySelf | colmajor | f64 | 10000000 | 9.23 ms | 6.74 ms | 1.37 |
| scal | colmajor | f64 | 1000000 | 840 us | 341 us | 2.47 |
| scal | colmajor | f64 | 10000000 | 8.60 ms | 4.55 ms | 1.89 |
| gemv | colmajor | f64 | 1000 | 663 us | 174 us | 3.80 |
| gemv | colmajor | f64 | 2000 | 5.13 ms | 984 us | 5.21 |
| gemvNew | colmajor | f64 | 1000 | 753 us | 176 us | 4.27 |
| gemvNew | colmajor | f64 | 2000 | 5.32 ms | 1.01 ms | 5.24 |
| ger | colmajor | f64 | 1000 | 415 us | 423 us | 0.98 |
| ger | colmajor | f64 | 2000 | 1.55 ms | 1.36 ms | 1.14 |
| gemm | colmajor | f64 | 4 | 79.7 ns | 91.8 ns | 0.87 |
| gemm | colmajor | f64 | 16 | 2.07 us | 313 ns | 6.62 |
| gemm | colmajor | f64 | 64 | 45.6 us | 13.4 us | 3.39 |
| gemm | colmajor | f64 | 288 | 2.05 ms | 1.18 ms | 1.74 |
| gemm | colmajor | f64 | 1000 | 71.9 ms | 52.2 ms | 1.38 |
| gemm | colmajor | f64 | 2000 | 524 ms | 371 ms | 1.41 |
| gemmNew | colmajor | f64 | 4 | 341 ns | 74.1 ns | 4.59 |
| gemmNew | colmajor | f64 | 16 | 2.98 us | 308 ns | 9.66 |
| gemmNew | colmajor | f64 | 64 | 59.2 us | 13.5 us | 4.40 |
| gemmNew | colmajor | f64 | 288 | 2.20 ms | 1.19 ms | 1.84 |
| gemmNew | colmajor | f64 | 1000 | 59.3 ms | 45.7 ms | 1.30 |
| gemmNew | colmajor | f64 | 2000 | 517 ms | 344 ms | 1.50 |

## Kernel problems (what no table fixes)

Found automatically; `Benchmarks/Tuning/README.md` says what each kind means for the kernels. `ours` is the
faster of `generic` and `compiled`.

### Far from OpenBLAS (ours more than 1.5 times its time)

For the vector operations of `colmajor` OpenBLAS runs the contiguous vector (to BLAS the shape `(n/4, 4)`
read column-major is the same entries in another order): the gap is what reading the layout costs.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| scal | contig | f32 | 10000 | 570 ns | 289 ns | 1.97 |
| gemv | contig | f32 | 288 | 11.0 us | 4.39 us | 2.52 |
| gemv | contig | f32 | 1000 | 105 us | 67.0 us | 1.57 |
| gemvNew | contig | f32 | 288 | 8.88 us | 4.26 us | 2.09 |
| gemvNew | contig | f32 | 1000 | 114 us | 68.8 us | 1.66 |
| gemm | contig | f32 | 2000 | 254 ms | 167 ms | 1.52 |
| gemv | strided | f32 | 288 | 50.7 us | 4.15 us | 12.23 |
| gemv | strided | f32 | 1000 | 585 us | 93.0 us | 6.29 |
| gemv | strided | f32 | 2000 | 2.10 ms | 379 us | 5.55 |
| gemvNew | strided | f32 | 288 | 45.8 us | 4.01 us | 11.43 |
| gemvNew | strided | f32 | 1000 | 650 us | 95.7 us | 6.79 |
| gemvNew | strided | f32 | 2000 | 2.17 ms | 366 us | 5.93 |
| ger | strided | f32 | 288 | 29.8 us | 5.89 us | 5.06 |
| ger | strided | f32 | 1000 | 433 us | 241 us | 1.79 |
| ger | strided | f32 | 2000 | 1.87 ms | 877 us | 2.13 |
| gemm | strided | f32 | 64 | 51.6 us | 6.25 us | 8.25 |
| gemm | strided | f32 | 288 | 1.32 ms | 503 us | 2.63 |
| gemm | strided | f32 | 1000 | 42.8 ms | 24.5 ms | 1.75 |
| gemm | strided | f32 | 2000 | 275 ms | 163 ms | 1.69 |
| gemmNew | strided | f32 | 64 | 37.6 us | 6.12 us | 6.15 |
| gemmNew | strided | f32 | 288 | 1.06 ms | 512 us | 2.08 |
| dot | colmajor (BLAS: contiguous) | f32 | 10000 | 9.52 us | 970 ns | 9.81 |
| dot | colmajor (BLAS: contiguous) | f32 | 100000 | 95.1 us | 9.39 us | 10.14 |
| dot | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.26 ms | 132 us | 9.54 |
| dot | colmajor (BLAS: contiguous) | f32 | 10000000 | 12.7 ms | 2.81 ms | 4.52 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000 | 10.3 us | 1.22 us | 8.46 |
| axpy | colmajor (BLAS: contiguous) | f32 | 100000 | 103 us | 12.1 us | 8.55 |
| axpy | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.30 ms | 219 us | 5.94 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000000 | 12.9 ms | 3.20 ms | 4.03 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000 | 11.8 us | 1.01 us | 11.70 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 100000 | 98.6 us | 10.1 us | 9.78 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.03 ms | 214 us | 4.78 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000000 | 13.0 ms | 3.21 ms | 4.05 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000 | 6.97 us | 308 ns | 22.61 |
| scal | colmajor (BLAS: contiguous) | f32 | 100000 | 78.2 us | 7.41 us | 10.55 |
| scal | colmajor (BLAS: contiguous) | f32 | 1000000 | 711 us | 164 us | 4.32 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000000 | 6.43 ms | 1.79 ms | 3.60 |
| gemv | colmajor | f32 | 288 | 52.6 us | 2.84 us | 18.53 |
| gemv | colmajor | f32 | 1000 | 825 us | 84.4 us | 9.78 |
| gemv | colmajor | f32 | 2000 | 2.47 ms | 310 us | 7.94 |
| gemvNew | colmajor | f32 | 288 | 42.3 us | 2.83 us | 14.92 |
| gemvNew | colmajor | f32 | 1000 | 777 us | 84.9 us | 9.15 |
| gemvNew | colmajor | f32 | 2000 | 2.88 ms | 321 us | 8.98 |
| gemm | colmajor | f32 | 64 | 53.5 us | 6.13 us | 8.74 |
| gemm | colmajor | f32 | 288 | 1.23 ms | 490 us | 2.51 |
| gemm | colmajor | f32 | 1000 | 44.1 ms | 24.4 ms | 1.81 |
| gemm | colmajor | f32 | 2000 | 259 ms | 163 ms | 1.59 |
| gemmNew | colmajor | f32 | 64 | 48.0 us | 6.61 us | 7.27 |
| gemmNew | colmajor | f32 | 288 | 1.24 ms | 485 us | 2.55 |
| gemv | contig | f64 | 288 | 17.8 us | 8.48 us | 2.10 |
| gemvNew | contig | f64 | 288 | 15.5 us | 8.73 us | 1.78 |
| gemm | contig | f64 | 2000 | 527 ms | 349 ms | 1.51 |
| gemv | strided | f64 | 288 | 45.8 us | 6.71 us | 6.83 |
| gemv | strided | f64 | 1000 | 439 us | 182 us | 2.41 |
| gemv | strided | f64 | 2000 | 2.09 ms | 975 us | 2.14 |
| gemvNew | strided | f64 | 288 | 43.1 us | 6.69 us | 6.43 |
| gemvNew | strided | f64 | 1000 | 521 us | 182 us | 2.87 |
| gemvNew | strided | f64 | 2000 | 2.06 ms | 995 us | 2.07 |
| ger | strided | f64 | 288 | 34.9 us | 13.5 us | 2.59 |
| ger | strided | f64 | 2000 | 2.77 ms | 1.48 ms | 1.87 |
| gemm | strided | f64 | 64 | 62.9 us | 13.4 us | 4.69 |
| gemm | strided | f64 | 288 | 1.99 ms | 1.10 ms | 1.81 |
| gemm | strided | f64 | 2000 | 694 ms | 377 ms | 1.84 |
| gemmNew | strided | f64 | 64 | 43.2 us | 13.2 us | 3.27 |
| gemmNew | strided | f64 | 288 | 1.79 ms | 1.07 ms | 1.68 |
| dot | colmajor (BLAS: contiguous) | f64 | 10000 | 9.55 us | 1.93 us | 4.95 |
| dot | colmajor (BLAS: contiguous) | f64 | 100000 | 114 us | 23.3 us | 4.89 |
| dot | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.26 ms | 281 us | 4.49 |
| dot | colmajor (BLAS: contiguous) | f64 | 10000000 | 10.9 ms | 5.81 ms | 1.87 |
| axpy | colmajor (BLAS: contiguous) | f64 | 10000 | 10.6 us | 2.47 us | 4.28 |
| axpy | colmajor (BLAS: contiguous) | f64 | 100000 | 110 us | 39.8 us | 2.76 |
| axpy | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.29 ms | 461 us | 2.80 |
| axpy | colmajor (BLAS: contiguous) | f64 | 10000000 | 12.7 ms | 6.89 ms | 1.85 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000 | 9.90 us | 2.10 us | 4.72 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 100000 | 95.4 us | 37.8 us | 2.52 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 1000000 | 982 us | 451 us | 2.18 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000000 | 12.1 ms | 6.74 ms | 1.79 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000 | 8.83 us | 1.78 us | 4.96 |
| scal | colmajor (BLAS: contiguous) | f64 | 100000 | 79.7 us | 16.3 us | 4.89 |
| scal | colmajor (BLAS: contiguous) | f64 | 1000000 | 692 us | 341 us | 2.03 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000000 | 7.09 ms | 4.55 ms | 1.56 |
| gemv | colmajor | f64 | 288 | 69.6 us | 6.20 us | 11.23 |
| gemv | colmajor | f64 | 1000 | 779 us | 174 us | 4.47 |
| gemv | colmajor | f64 | 2000 | 5.09 ms | 984 us | 5.17 |
| gemvNew | colmajor | f64 | 288 | 62.8 us | 6.49 us | 9.67 |
| gemvNew | colmajor | f64 | 1000 | 842 us | 176 us | 4.78 |
| gemvNew | colmajor | f64 | 2000 | 5.19 ms | 1.01 ms | 5.11 |
| gemm | colmajor | f64 | 64 | 54.6 us | 13.4 us | 4.07 |
| gemm | colmajor | f64 | 288 | 2.07 ms | 1.18 ms | 1.76 |
| gemm | colmajor | f64 | 1000 | 84.9 ms | 52.2 ms | 1.63 |
| gemmNew | colmajor | f64 | 64 | 54.9 us | 13.5 us | 4.07 |

### Matrix products: GFLOP/s by size (a drop at the large sizes: no blocking for the caches)

`2 n^3 / time`; `gemm` with `beta`, `gemmNew` fresh. ours = the faster of the two implementations.

| op | layout | prec | n=4 | n=16 | n=64 | n=288 | n=1000 | n=2000 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gemm | contig | f32 | 1.4 | 4.3 | 58.7 | 83.8 | 70.3 | 63.0 |
| gemm (openblas) | contig | f32 | 1.3 | 33.8 | 77.3 | 97.1 | 103.1 | 95.7 |
| gemm | contig | f64 | 1.6 | 4.1 | 31.8 | 32.8 | 36.0 | 30.3 |
| gemm (openblas) | contig | f64 | 1.2 | 21.1 | 38.1 | 47.5 | 39.9 | 45.8 |
| gemm | strided | f32 | 1.5 | 3.7 | 10.2 | 36.1 | 46.7 | 58.1 |
| gemm (openblas) | strided | f32 | 1.5 | 35.1 | 83.9 | 94.9 | 81.7 | 98.4 |
| gemm | strided | f64 | 1.7 | 3.4 | 8.3 | 24.1 | 31.9 | 23.1 |
| gemm (openblas) | strided | f64 | 1.4 | 26.9 | 39.1 | 43.5 | 38.3 | 42.4 |
| gemm | colmajor | f32 | 1.6 | 3.3 | 9.8 | 38.8 | 45.3 | 61.7 |
| gemm (openblas) | colmajor | f32 | 1.4 | 37.6 | 85.6 | 97.4 | 82.0 | 97.9 |
| gemm | colmajor | f64 | 1.5 | 3.3 | 9.6 | 23.1 | 23.6 | 29.8 |
| gemm (openblas) | colmajor | f64 | 1.4 | 26.2 | 39.0 | 40.6 | 38.3 | 43.1 |
| gemmNew | contig | f32 | 0.4 | 6.6 | 72.5 | 99.3 | 100.4 | 88.1 |
| gemmNew (openblas) | contig | f32 | 2.1 | 36.7 | 82.0 | 98.8 | 100.5 | 97.6 |
| gemmNew | contig | f64 | 0.4 | 5.6 | 40.8 | 43.9 | 43.3 | 33.1 |
| gemmNew (openblas) | contig | f64 | 1.8 | 22.2 | 39.0 | 47.6 | 38.3 | 46.5 |
| gemmNew | strided | f32 | 0.4 | 3.6 | 14.0 | 45.0 | 70.4 | 79.6 |
| gemmNew (openblas) | strided | f32 | 1.8 | 40.4 | 85.7 | 93.4 | 79.1 | 99.6 |
| gemmNew | strided | f64 | 0.5 | 3.8 | 12.1 | 26.6 | 35.2 | 32.2 |
| gemmNew (openblas) | strided | f64 | 1.7 | 28.5 | 39.7 | 44.6 | 38.8 | 48.0 |
| gemmNew | colmajor | f32 | 0.4 | 3.5 | 10.9 | 38.7 | 54.9 | 71.1 |
| gemmNew (openblas) | colmajor | f32 | 1.7 | 34.5 | 79.4 | 98.4 | 81.9 | 101.0 |
| gemmNew | colmajor | f64 | 0.5 | 3.1 | 9.5 | 26.8 | 30.1 | 31.1 |
| gemmNew (openblas) | colmajor | f64 | 1.7 | 26.6 | 38.9 | 40.1 | 43.7 | 46.5 |

### The compiled kernel slower than the generic loop at a large size

A kernel that loses to NumLean's own loops where the work is large: a problem of the kernel or of its
launch (a gather, a walk by strides), not of a threshold.

| op | layout | prec | n | generic | compiled | compiled / generic |
|---|---|---|---:|---:|---:|---:|
| sum | colmajor | f32 | 10000 | 11.7 us | 37.8 us | 3.24 |
| sum | colmajor | f32 | 100000 | 97.7 us | 327 us | 3.35 |
| sum | colmajor | f32 | 1000000 | 926 us | 3.20 ms | 3.46 |
| sum | colmajor | f32 | 10000000 | 9.53 ms | 33.4 ms | 3.50 |
| dot | colmajor | f32 | 10000 | 9.52 us | 36.9 us | 3.87 |
| dot | colmajor | f32 | 100000 | 95.1 us | 379 us | 3.99 |
| dot | colmajor | f32 | 1000000 | 1.26 ms | 4.55 ms | 3.62 |
| dot | colmajor | f32 | 10000000 | 12.7 ms | 40.8 ms | 3.21 |
| scal | colmajor | f32 | 10000 | 6.97 us | 7.75 us | 1.11 |
| mul | colmajor | f32 | 10000 | 8.70 us | 11.3 us | 1.30 |
| mul | colmajor | f32 | 100000 | 78.0 us | 96.1 us | 1.23 |
| mul | colmajor | f32 | 1000000 | 894 us | 1.01 ms | 1.13 |
| mul | colmajor | f32 | 10000000 | 8.87 ms | 10.3 ms | 1.17 |
| gemv | colmajor | f32 | 1000 | 825 us | 1.02 ms | 1.24 |
| gemvNew | colmajor | f32 | 1000 | 777 us | 927 us | 1.19 |
| axpySelf | strided | f64 | 100000 | 87.5 us | 99.5 us | 1.14 |
| sum | colmajor | f64 | 10000 | 9.77 us | 33.7 us | 3.45 |
| sum | colmajor | f64 | 100000 | 93.0 us | 319 us | 3.43 |
| sum | colmajor | f64 | 1000000 | 928 us | 3.22 ms | 3.47 |
| sum | colmajor | f64 | 10000000 | 9.86 ms | 33.0 ms | 3.35 |
| dot | colmajor | f64 | 10000 | 9.55 us | 37.0 us | 3.87 |
| dot | colmajor | f64 | 100000 | 114 us | 454 us | 3.99 |
| dot | colmajor | f64 | 1000000 | 1.26 ms | 4.71 ms | 3.74 |
| dot | colmajor | f64 | 10000000 | 10.9 ms | 39.0 ms | 3.60 |
| mul | colmajor | f64 | 10000 | 8.71 us | 10.7 us | 1.23 |
| mul | colmajor | f64 | 100000 | 89.9 us | 99.3 us | 1.10 |
| mul | colmajor | f64 | 1000000 | 909 us | 1.01 ms | 1.11 |
| mul | colmajor | f64 | 10000000 | 10.9 ms | 12.7 ms | 1.17 |
| gemv | colmajor | f64 | 288 | 69.6 us | 83.3 us | 1.20 |
| gemvNew | colmajor | f64 | 288 | 62.8 us | 76.6 us | 1.22 |

### Dispatch overhead at a large size

`auto` more than 25% slower than the implementation it chose where the call is large: the cost of the
dispatch (the class of the layouts, the look-up) should vanish there. `auto` is measured in another pass
than `generic` and `compiled`, so differences up to the run-to-run noise of the machine (10-20% on a laptop)
are not findings. Tuned table where measured.

| op | layout | prec | n | chosen | auto | auto / chosen |
|---|---|---|---:|---|---:|---:|
| dot | colmajor | f32 | 10000 | generic | 11.9 us | 1.25 |
| dot | colmajor | f32 | 100000 | generic | 123 us | 1.30 |
| dot | colmajor | f64 | 10000 | generic | 12.2 us | 1.28 |

## Every row

| op | layout | prec | n | generic | compiled | auto (default) | auto (tuned) | openblas |
|---|---|---|---:|---:|---:|---:|---:|---:|
| sum | contig | f32 | 1 | 2.87 ns | 520 ns | 4.07 ns | 3.64 ns | - |
| sum | contig | f32 | 4 | 2.64 ns | 44.5 ns | 4.14 ns | 4.65 ns | - |
| sum | contig | f32 | 16 | 4.29 ns | 43.8 ns | 5.81 ns | 6.78 ns | - |
| sum | contig | f32 | 64 | 14.9 ns | 42.8 ns | 16.0 ns | 19.8 ns | - |
| sum | contig | f32 | 256 | 105 ns | 51.4 ns | 110 ns | 69.3 ns | - |
| sum | contig | f32 | 1000 | 686 ns | 105 ns | 127 ns | 102 ns | - |
| sum | contig | f32 | 10000 | 7.63 us | 516 ns | 510 ns | 515 ns | - |
| sum | contig | f32 | 100000 | 71.7 us | 5.21 us | 4.93 us | 5.26 us | - |
| sum | contig | f32 | 1000000 | 543 us | 66.8 us | 68.7 us | 75.5 us | - |
| sum | contig | f32 | 10000000 | 5.66 ms | 1.37 ms | 1.36 ms | 1.40 ms | - |
| dot | contig | f32 | 1 | 2.17 ns | 595 ns | 3.35 ns | 3.57 ns | 4.87 ns |
| dot | contig | f32 | 4 | 3.17 ns | 52.5 ns | 4.62 ns | 4.65 ns | 6.33 ns |
| dot | contig | f32 | 16 | 6.40 ns | 50.8 ns | 8.35 ns | 8.41 ns | 16.3 ns |
| dot | contig | f32 | 64 | 23.1 ns | 53.0 ns | 24.0 ns | 24.1 ns | 9.01 ns |
| dot | contig | f32 | 256 | 144 ns | 84.2 ns | 148 ns | 70.6 ns | 13.4 ns |
| dot | contig | f32 | 1000 | 684 ns | 157 ns | 170 ns | 126 ns | 43.7 ns |
| dot | contig | f32 | 10000 | 5.89 us | 965 ns | 973 ns | 946 ns | 776 ns |
| dot | contig | f32 | 100000 | 55.8 us | 8.70 us | 8.70 us | 8.96 us | 11.2 us |
| dot | contig | f32 | 1000000 | 574 us | 128 us | 136 us | 133 us | 147 us |
| dot | contig | f32 | 10000000 | 6.26 ms | 2.82 ms | 2.78 ms | 3.02 ms | 2.74 ms |
| axpy | contig | f32 | 1 | 2.68 ns | 659 ns | 4.11 ns | 4.65 ns | 10.8 ns |
| axpy | contig | f32 | 4 | 3.85 ns | 37.1 ns | 5.64 ns | 6.19 ns | 6.45 ns |
| axpy | contig | f32 | 16 | 13.7 ns | 37.6 ns | 12.3 ns | 12.9 ns | 14.0 ns |
| axpy | contig | f32 | 64 | 46.7 ns | 39.4 ns | 40.5 ns | 48.0 ns | 9.50 ns |
| axpy | contig | f32 | 256 | 157 ns | 58.0 ns | 66.8 ns | 58.9 ns | 14.9 ns |
| axpy | contig | f32 | 1000 | 723 ns | 133 ns | 142 ns | 95.2 ns | 65.8 ns |
| axpy | contig | f32 | 10000 | 7.43 us | 1.45 us | 1.47 us | 1.08 us | 1.00 us |
| axpy | contig | f32 | 100000 | 63.1 us | 12.2 us | 11.9 us | 10.6 us | 12.9 us |
| axpy | contig | f32 | 1000000 | 642 us | 218 us | 223 us | 218 us | 226 us |
| axpy | contig | f32 | 10000000 | 6.60 ms | 3.12 ms | 3.15 ms | 2.94 ms | 3.18 ms |
| axpySelf | contig | f32 | 1 | 3.87 ns | 729 ns | 6.04 ns | 6.25 ns | 5.73 ns |
| axpySelf | contig | f32 | 4 | 5.79 ns | 44.1 ns | 7.38 ns | 8.10 ns | 6.63 ns |
| axpySelf | contig | f32 | 16 | 13.0 ns | 37.1 ns | 15.5 ns | 17.4 ns | 14.0 ns |
| axpySelf | contig | f32 | 64 | 47.1 ns | 36.4 ns | 51.0 ns | 51.2 ns | 9.18 ns |
| axpySelf | contig | f32 | 256 | 160 ns | 49.9 ns | 61.1 ns | 63.1 ns | 15.0 ns |
| axpySelf | contig | f32 | 1000 | 603 ns | 100 ns | 94.3 ns | 92.1 ns | 41.5 ns |
| axpySelf | contig | f32 | 10000 | 7.21 us | 1.32 us | 1.35 us | 1.04 us | 926 ns |
| axpySelf | contig | f32 | 100000 | 74.6 us | 13.0 us | 13.3 us | 9.87 us | 13.0 us |
| axpySelf | contig | f32 | 1000000 | 686 us | 233 us | 233 us | 207 us | 219 us |
| axpySelf | contig | f32 | 10000000 | 6.47 ms | 3.20 ms | 3.18 ms | 2.92 ms | 3.22 ms |
| scal | contig | f32 | 1 | 2.72 ns | 477 ns | 3.57 ns | 3.59 ns | 6.72 ns |
| scal | contig | f32 | 4 | 3.43 ns | 28.7 ns | 5.26 ns | 4.52 ns | 9.58 ns |
| scal | contig | f32 | 16 | 10.9 ns | 29.2 ns | 12.4 ns | 10.1 ns | 11.1 ns |
| scal | contig | f32 | 64 | 44.1 ns | 24.6 ns | 31.8 ns | 32.6 ns | 9.85 ns |
| scal | contig | f32 | 256 | 126 ns | 31.3 ns | 40.0 ns | 40.4 ns | 11.7 ns |
| scal | contig | f32 | 1000 | 460 ns | 60.3 ns | 65.0 ns | 67.0 ns | 32.5 ns |
| scal | contig | f32 | 10000 | 4.22 us | 570 ns | 581 ns | 592 ns | 289 ns |
| scal | contig | f32 | 100000 | 46.1 us | 8.44 us | 9.15 us | 8.66 us | 8.86 us |
| scal | contig | f32 | 1000000 | 632 us | 201 us | 197 us | 205 us | 161 us |
| scal | contig | f32 | 10000000 | 5.67 ms | 1.83 ms | 1.77 ms | 1.87 ms | 1.77 ms |
| mul | contig | f32 | 1 | 3.48 ns | 805 ns | 4.14 ns | 4.26 ns | - |
| mul | contig | f32 | 4 | 3.45 ns | 37.8 ns | 5.10 ns | 6.43 ns | - |
| mul | contig | f32 | 16 | 10.3 ns | 38.4 ns | 14.9 ns | 18.9 ns | - |
| mul | contig | f32 | 64 | 37.6 ns | 37.7 ns | 47.9 ns | 62.9 ns | - |
| mul | contig | f32 | 256 | 153 ns | 55.0 ns | 61.7 ns | 82.1 ns | - |
| mul | contig | f32 | 1000 | 584 ns | 114 ns | 130 ns | 135 ns | - |
| mul | contig | f32 | 10000 | 7.19 us | 1.45 us | 1.46 us | 1.28 us | - |
| mul | contig | f32 | 100000 | 73.5 us | 13.1 us | 12.3 us | 11.6 us | - |
| mul | contig | f32 | 1000000 | 597 us | 223 us | 217 us | 216 us | - |
| mul | contig | f32 | 10000000 | 6.42 ms | 3.13 ms | 3.14 ms | 3.00 ms | - |
| gemv | contig | f32 | 4 | 20.6 ns | 1.36 us | 21.6 ns | 21.1 ns | 31.9 ns |
| gemv | contig | f32 | 16 | 129 ns | 1.40 us | 127 ns | 124 ns | 56.9 ns |
| gemv | contig | f32 | 64 | 1.82 us | 2.21 us | 1.89 us | 1.52 us | 251 ns |
| gemv | contig | f32 | 288 | 50.1 us | 11.0 us | 11.1 us | 8.00 us | 4.39 us |
| gemv | contig | f32 | 1000 | 647 us | 105 us | 105 us | 91.6 us | 67.0 us |
| gemv | contig | f32 | 2000 | 2.40 ms | 357 us | 369 us | 355 us | 383 us |
| gemvNew | contig | f32 | 4 | 48.6 ns | 759 ns | 53.0 ns | 55.1 ns | 30.5 ns |
| gemvNew | contig | f32 | 16 | 160 ns | 811 ns | 163 ns | 173 ns | 56.8 ns |
| gemvNew | contig | f32 | 64 | 1.47 us | 1.17 us | 1.53 us | 1.26 us | 234 ns |
| gemvNew | contig | f32 | 288 | 49.3 us | 8.88 us | 9.26 us | 7.62 us | 4.26 us |
| gemvNew | contig | f32 | 1000 | 718 us | 114 us | 118 us | 92.9 us | 68.8 us |
| gemvNew | contig | f32 | 2000 | 2.40 ms | 352 us | 353 us | 353 us | 384 us |
| ger | contig | f32 | 4 | 29.7 ns | 72.2 ns | 30.6 ns | 33.0 ns | 26.4 ns |
| ger | contig | f32 | 16 | 216 ns | 121 ns | 125 ns | 142 ns | 197 ns |
| ger | contig | f32 | 64 | 2.96 us | 383 ns | 392 ns | 349 ns | 429 ns |
| ger | contig | f32 | 288 | 50.5 us | 7.95 us | 8.18 us | 6.81 us | 7.45 us |
| ger | contig | f32 | 1000 | 734 us | 202 us | 212 us | 170 us | 178 us |
| ger | contig | f32 | 2000 | 3.15 ms | 843 us | 850 us | 665 us | 850 us |
| gemm | contig | f32 | 4 | 91.0 ns | 1.48 us | 95.3 ns | 116 ns | 98.0 ns |
| gemm | contig | f32 | 16 | 2.03 us | 1.88 us | 2.02 us | 2.33 us | 242 ns |
| gemm | contig | f32 | 64 | 95.8 us | 8.94 us | 9.19 us | 10.9 us | 6.78 us |
| gemm | contig | f32 | 288 | 11.6 ms | 570 us | 570 us | 546 us | 492 us |
| gemm | contig | f32 | 1000 | 608 ms | 28.5 ms | 28.9 ms | 21.7 ms | 19.4 ms |
| gemm | contig | f32 | 2000 | 5.64 s | 254 ms | 229 ms | 176 ms | 167 ms |
| gemmNew | contig | f32 | 4 | 363 ns | 662 ns | 344 ns | 308 ns | 62.2 ns |
| gemmNew | contig | f32 | 16 | 2.94 us | 1.24 us | 939 ns | 1.20 us | 223 ns |
| gemmNew | contig | f32 | 64 | 99.4 us | 7.23 us | 7.30 us | 7.70 us | 6.40 us |
| gemmNew | contig | f32 | 288 | 12.0 ms | 481 us | 494 us | 495 us | 483 us |
| gemmNew | contig | f32 | 1000 | 604 ms | 19.9 ms | 20.2 ms | 21.3 ms | 19.9 ms |
| gemmNew | contig | f32 | 2000 | 5.70 s | 182 ms | 225 ms | 208 ms | 164 ms |
| sum | strided | f32 | 1 | 2.43 ns | 469 ns | 3.70 ns | 3.83 ns | - |
| sum | strided | f32 | 4 | 2.50 ns | 44.4 ns | 4.04 ns | 4.16 ns | - |
| sum | strided | f32 | 16 | 4.87 ns | 54.3 ns | 7.11 ns | 5.91 ns | - |
| sum | strided | f32 | 64 | 18.5 ns | 67.5 ns | 20.6 ns | 16.5 ns | - |
| sum | strided | f32 | 256 | 113 ns | 112 ns | 105 ns | 109 ns | - |
| sum | strided | f32 | 1000 | 503 ns | 276 ns | 510 ns | 290 ns | - |
| sum | strided | f32 | 10000 | 5.17 us | 2.36 us | 5.26 us | 2.50 us | - |
| sum | strided | f32 | 100000 | 52.5 us | 23.0 us | 52.9 us | 24.5 us | - |
| sum | strided | f32 | 1000000 | 543 us | 246 us | 629 us | 255 us | - |
| sum | strided | f32 | 10000000 | 7.41 ms | 4.16 ms | 7.64 ms | 3.51 ms | - |
| dot | strided | f32 | 1 | 3.09 ns | 836 ns | 4.47 ns | 4.53 ns | 6.81 ns |
| dot | strided | f32 | 4 | 3.90 ns | 66.2 ns | 5.78 ns | 6.00 ns | 7.00 ns |
| dot | strided | f32 | 16 | 7.55 ns | 62.4 ns | 9.63 ns | 11.8 ns | 13.2 ns |
| dot | strided | f32 | 64 | 24.4 ns | 81.1 ns | 25.5 ns | 32.1 ns | 31.3 ns |
| dot | strided | f32 | 256 | 119 ns | 175 ns | 122 ns | 162 ns | 93.7 ns |
| dot | strided | f32 | 1000 | 554 ns | 544 ns | 566 ns | 601 ns | 372 ns |
| dot | strided | f32 | 10000 | 5.90 us | 5.56 us | 6.70 us | 5.09 us | 3.71 us |
| dot | strided | f32 | 100000 | 71.9 us | 63.2 us | 72.0 us | 50.5 us | 48.0 us |
| dot | strided | f32 | 1000000 | 745 us | 607 us | 650 us | 519 us | 535 us |
| dot | strided | f32 | 10000000 | 7.50 ms | 6.50 ms | 7.41 ms | 6.24 ms | 7.67 ms |
| axpy | strided | f32 | 1 | 2.68 ns | 701 ns | 4.36 ns | 4.32 ns | 6.86 ns |
| axpy | strided | f32 | 4 | 4.51 ns | 50.7 ns | 7.22 ns | 6.81 ns | 7.62 ns |
| axpy | strided | f32 | 16 | 15.4 ns | 57.4 ns | 16.6 ns | 16.0 ns | 13.8 ns |
| axpy | strided | f32 | 64 | 59.9 ns | 77.0 ns | 45.5 ns | 60.2 ns | 29.0 ns |
| axpy | strided | f32 | 256 | 172 ns | 135 ns | 177 ns | 182 ns | 84.4 ns |
| axpy | strided | f32 | 1000 | 602 ns | 383 ns | 392 ns | 500 ns | 320 ns |
| axpy | strided | f32 | 10000 | 5.96 us | 4.39 us | 4.50 us | 5.04 us | 4.56 us |
| axpy | strided | f32 | 100000 | 67.5 us | 55.0 us | 58.2 us | 60.7 us | 58.6 us |
| axpy | strided | f32 | 1000000 | 900 us | 662 us | 661 us | 508 us | 584 us |
| axpy | strided | f32 | 10000000 | 10.4 ms | 8.33 ms | 7.86 ms | 7.47 ms | 7.92 ms |
| axpySelf | strided | f32 | 1 | 3.33 ns | 603 ns | 5.08 ns | 4.95 ns | 6.88 ns |
| axpySelf | strided | f32 | 4 | 4.75 ns | 36.1 ns | 6.51 ns | 6.38 ns | 7.62 ns |
| axpySelf | strided | f32 | 16 | 15.8 ns | 53.0 ns | 19.0 ns | 14.7 ns | 13.8 ns |
| axpySelf | strided | f32 | 64 | 59.3 ns | 78.3 ns | 63.6 ns | 58.2 ns | 28.0 ns |
| axpySelf | strided | f32 | 256 | 179 ns | 171 ns | 183 ns | 168 ns | 85.9 ns |
| axpySelf | strided | f32 | 1000 | 733 ns | 618 ns | 655 ns | 589 ns | 312 ns |
| axpySelf | strided | f32 | 10000 | 7.72 us | 5.89 us | 6.24 us | 5.48 us | 4.86 us |
| axpySelf | strided | f32 | 100000 | 68.3 us | 49.3 us | 50.4 us | 56.5 us | 58.5 us |
| axpySelf | strided | f32 | 1000000 | 860 us | 705 us | 736 us | 583 us | 587 us |
| axpySelf | strided | f32 | 10000000 | 11.4 ms | 9.46 ms | 8.78 ms | 8.97 ms | 7.82 ms |
| scal | strided | f32 | 1 | 3.01 ns | 515 ns | 3.57 ns | 4.43 ns | 6.91 ns |
| scal | strided | f32 | 4 | 3.14 ns | 25.1 ns | 4.68 ns | 5.93 ns | 10.6 ns |
| scal | strided | f32 | 16 | 9.30 ns | 27.0 ns | 14.2 ns | 17.8 ns | 13.7 ns |
| scal | strided | f32 | 64 | 27.7 ns | 39.4 ns | 40.8 ns | 61.3 ns | 19.9 ns |
| scal | strided | f32 | 256 | 137 ns | 101 ns | 157 ns | 96.1 ns | 61.8 ns |
| scal | strided | f32 | 1000 | 532 ns | 314 ns | 329 ns | 266 ns | 248 ns |
| scal | strided | f32 | 10000 | 4.91 us | 2.58 us | 2.51 us | 2.37 us | 3.09 us |
| scal | strided | f32 | 100000 | 44.5 us | 23.4 us | 23.4 us | 23.4 us | 32.4 us |
| scal | strided | f32 | 1000000 | 455 us | 330 us | 329 us | 319 us | 397 us |
| scal | strided | f32 | 10000000 | 6.37 ms | 5.07 ms | 5.08 ms | 4.85 ms | 5.39 ms |
| mul | strided | f32 | 1 | 3.02 ns | 659 ns | 3.35 ns | 3.56 ns | - |
| mul | strided | f32 | 4 | 3.25 ns | 38.1 ns | 4.95 ns | 5.26 ns | - |
| mul | strided | f32 | 16 | 11.7 ns | 50.6 ns | 14.3 ns | 11.9 ns | - |
| mul | strided | f32 | 64 | 47.0 ns | 76.8 ns | 49.3 ns | 41.1 ns | - |
| mul | strided | f32 | 256 | 173 ns | 141 ns | 170 ns | 147 ns | - |
| mul | strided | f32 | 1000 | 584 ns | 368 ns | 576 ns | 381 ns | - |
| mul | strided | f32 | 10000 | 5.65 us | 4.12 us | 5.76 us | 4.15 us | - |
| mul | strided | f32 | 100000 | 61.2 us | 47.9 us | 61.6 us | 47.2 us | - |
| mul | strided | f32 | 1000000 | 649 us | 562 us | 771 us | 531 us | - |
| mul | strided | f32 | 10000000 | 9.94 ms | 8.73 ms | 9.91 ms | 8.31 ms | - |
| gemv | strided | f32 | 4 | 27.0 ns | 1.40 us | 26.5 ns | 26.3 ns | 40.4 ns |
| gemv | strided | f32 | 16 | 141 ns | 1.50 us | 132 ns | 135 ns | 77.7 ns |
| gemv | strided | f32 | 64 | 1.63 us | 3.78 us | 1.79 us | 1.81 us | 237 ns |
| gemv | strided | f32 | 288 | 50.7 us | 54.9 us | 50.7 us | 50.0 us | 4.15 us |
| gemv | strided | f32 | 1000 | 696 us | 585 us | 552 us | 633 us | 93.0 us |
| gemv | strided | f32 | 2000 | 2.45 ms | 2.10 ms | 2.09 ms | 2.65 ms | 379 us |
| gemvNew | strided | f32 | 4 | 63.7 ns | 781 ns | 61.4 ns | 63.4 ns | 46.1 ns |
| gemvNew | strided | f32 | 16 | 170 ns | 889 ns | 171 ns | 175 ns | 78.6 ns |
| gemvNew | strided | f32 | 64 | 1.54 us | 2.80 us | 1.50 us | 1.55 us | 206 ns |
| gemvNew | strided | f32 | 288 | 45.8 us | 49.0 us | 48.9 us | 41.4 us | 4.01 us |
| gemvNew | strided | f32 | 1000 | 692 us | 650 us | 657 us | 526 us | 95.7 us |
| gemvNew | strided | f32 | 2000 | 2.68 ms | 2.17 ms | 2.10 ms | 2.47 ms | 366 us |
| ger | strided | f32 | 4 | 42.5 ns | 96.3 ns | 37.5 ns | 31.2 ns | 35.5 ns |
| ger | strided | f32 | 16 | 239 ns | 208 ns | 208 ns | 217 ns | 207 ns |
| ger | strided | f32 | 64 | 2.89 us | 1.58 us | 1.84 us | 1.68 us | 390 ns |
| ger | strided | f32 | 288 | 52.1 us | 29.8 us | 29.8 us | 28.7 us | 5.89 us |
| ger | strided | f32 | 1000 | 703 us | 433 us | 458 us | 350 us | 241 us |
| ger | strided | f32 | 2000 | 3.21 ms | 1.87 ms | 1.89 ms | 1.41 ms | 877 us |
| gemm | strided | f32 | 4 | 85.1 ns | 3.80 us | 89.9 ns | 106 ns | 83.8 ns |
| gemm | strided | f32 | 16 | 2.19 us | 6.52 us | 2.36 us | 2.31 us | 233 ns |
| gemm | strided | f32 | 64 | 123 us | 51.6 us | 51.6 us | 42.1 us | 6.25 us |
| gemm | strided | f32 | 288 | 17.9 ms | 1.32 ms | 1.28 ms | 1.09 ms | 503 us |
| gemm | strided | f32 | 1000 | 623 ms | 42.8 ms | 38.1 ms | 27.8 ms | 24.5 ms |
| gemm | strided | f32 | 2000 | 6.80 s | 275 ms | 251 ms | 207 ms | 163 ms |
| gemmNew | strided | f32 | 4 | 339 ns | 3.03 us | 290 ns | 319 ns | 70.3 ns |
| gemmNew | strided | f32 | 16 | 2.26 us | 4.50 us | 2.24 us | 2.53 us | 203 ns |
| gemmNew | strided | f32 | 64 | 92.7 us | 37.6 us | 36.6 us | 39.8 us | 6.12 us |
| gemmNew | strided | f32 | 288 | 15.0 ms | 1.06 ms | 1.06 ms | 1.23 ms | 512 us |
| gemmNew | strided | f32 | 1000 | 615 ms | 28.4 ms | 28.6 ms | 34.4 ms | 25.3 ms |
| gemmNew | strided | f32 | 2000 | 6.52 s | 201 ms | 237 ms | 209 ms | 161 ms |
| sum | colmajor | f32 | 1 | 5.15 ns | 595 ns | 6.75 ns | 7.42 ns | - |
| sum | colmajor | f32 | 4 | 4.90 ns | 762 ns | 6.99 ns | 8.13 ns | - |
| sum | colmajor | f32 | 16 | 13.6 ns | 1.13 us | 15.7 ns | 19.7 ns | - |
| sum | colmajor | f32 | 64 | 49.8 ns | 1.28 us | 49.2 ns | 64.8 ns | - |
| sum | colmajor | f32 | 256 | 235 ns | 2.14 us | 273 ns | 314 ns | - |
| sum | colmajor | f32 | 1000 | 1.15 us | 5.36 us | 1.17 us | 1.21 us | - |
| sum | colmajor | f32 | 10000 | 11.7 us | 37.8 us | 10.0 us | 11.1 us | - |
| sum | colmajor | f32 | 100000 | 97.7 us | 327 us | 92.9 us | 101 us | - |
| sum | colmajor | f32 | 1000000 | 926 us | 3.20 ms | 926 us | 951 us | - |
| sum | colmajor | f32 | 10000000 | 9.53 ms | 33.4 ms | 9.79 ms | 9.27 ms | - |
| dot | colmajor | f32 | 1 | 6.05 ns | 800 ns | 8.02 ns | 8.30 ns | 4.95 ns |
| dot | colmajor | f32 | 4 | 8.00 ns | 1.41 us | 10.6 ns | 8.99 ns | 7.92 ns |
| dot | colmajor | f32 | 16 | 20.5 ns | 2.13 us | 23.2 ns | 18.5 ns | 16.3 ns |
| dot | colmajor | f32 | 64 | 70.7 ns | 2.06 us | 65.4 ns | 63.6 ns | 7.68 ns |
| dot | colmajor | f32 | 256 | 249 ns | 2.56 us | 245 ns | 282 ns | 13.0 ns |
| dot | colmajor | f32 | 1000 | 996 ns | 5.21 us | 983 ns | 1.18 us | 42.3 ns |
| dot | colmajor | f32 | 10000 | 9.52 us | 36.9 us | 9.53 us | 11.9 us | 970 ns |
| dot | colmajor | f32 | 100000 | 95.1 us | 379 us | 110 us | 123 us | 9.39 us |
| dot | colmajor | f32 | 1000000 | 1.26 ms | 4.55 ms | 1.23 ms | 1.26 ms | 132 us |
| dot | colmajor | f32 | 10000000 | 12.7 ms | 40.8 ms | 10.6 ms | 13.2 ms | 2.81 ms |
| axpy | colmajor | f32 | 1 | 4.87 ns | 633 ns | 6.92 ns | 6.91 ns | 5.80 ns |
| axpy | colmajor | f32 | 4 | 6.32 ns | 756 ns | 11.7 ns | 10.8 ns | 8.37 ns |
| axpy | colmajor | f32 | 16 | 30.1 ns | 1.32 us | 34.2 ns | 26.9 ns | 13.9 ns |
| axpy | colmajor | f32 | 64 | 103 ns | 1.36 us | 105 ns | 93.9 ns | 8.41 ns |
| axpy | colmajor | f32 | 256 | 290 ns | 1.32 us | 287 ns | 268 ns | 14.5 ns |
| axpy | colmajor | f32 | 1000 | 1.06 us | 2.07 us | 1.05 us | 1.02 us | 65.6 ns |
| axpy | colmajor | f32 | 10000 | 10.3 us | 10.8 us | 10.2 us | 9.90 us | 1.22 us |
| axpy | colmajor | f32 | 100000 | 103 us | 103 us | 102 us | 103 us | 12.1 us |
| axpy | colmajor | f32 | 1000000 | 1.32 ms | 1.30 ms | 1.31 ms | 1.17 ms | 219 us |
| axpy | colmajor | f32 | 10000000 | 13.3 ms | 12.9 ms | 13.1 ms | 12.8 ms | 3.20 ms |
| axpySelf | colmajor | f32 | 1 | 5.81 ns | 545 ns | 8.83 ns | 10.1 ns | 5.62 ns |
| axpySelf | colmajor | f32 | 4 | 7.19 ns | 651 ns | 12.0 ns | 12.4 ns | 8.33 ns |
| axpySelf | colmajor | f32 | 16 | 22.4 ns | 938 ns | 25.6 ns | 26.1 ns | 13.1 ns |
| axpySelf | colmajor | f32 | 64 | 108 ns | 1.37 us | 136 ns | 98.0 ns | 8.36 ns |
| axpySelf | colmajor | f32 | 256 | 363 ns | 1.53 us | 401 ns | 301 ns | 14.6 ns |
| axpySelf | colmajor | f32 | 1000 | 1.32 us | 2.21 us | 1.25 us | 1.09 us | 41.4 ns |
| axpySelf | colmajor | f32 | 10000 | 12.8 us | 11.8 us | 11.8 us | 11.0 us | 1.01 us |
| axpySelf | colmajor | f32 | 100000 | 110 us | 98.6 us | 110 us | 99.7 us | 10.1 us |
| axpySelf | colmajor | f32 | 1000000 | 1.17 ms | 1.03 ms | 1.16 ms | 1.02 ms | 214 us |
| axpySelf | colmajor | f32 | 10000000 | 13.1 ms | 13.0 ms | 15.0 ms | 9.70 ms | 3.21 ms |
| scal | colmajor | f32 | 1 | 5.21 ns | 524 ns | 7.54 ns | 6.39 ns | 6.95 ns |
| scal | colmajor | f32 | 4 | 6.83 ns | 644 ns | 14.8 ns | 11.4 ns | 12.4 ns |
| scal | colmajor | f32 | 16 | 23.0 ns | 740 ns | 24.7 ns | 24.6 ns | 9.18 ns |
| scal | colmajor | f32 | 64 | 59.0 ns | 720 ns | 61.5 ns | 87.9 ns | 8.97 ns |
| scal | colmajor | f32 | 256 | 180 ns | 849 ns | 195 ns | 202 ns | 11.5 ns |
| scal | colmajor | f32 | 1000 | 648 ns | 1.29 us | 663 ns | 836 ns | 33.6 ns |
| scal | colmajor | f32 | 10000 | 6.97 us | 7.75 us | 7.76 us | 8.14 us | 308 ns |
| scal | colmajor | f32 | 100000 | 87.0 us | 78.2 us | 88.2 us | 75.6 us | 7.41 us |
| scal | colmajor | f32 | 1000000 | 869 us | 711 us | 796 us | 788 us | 164 us |
| scal | colmajor | f32 | 10000000 | 7.31 ms | 6.43 ms | 7.57 ms | 8.09 ms | 1.79 ms |
| mul | colmajor | f32 | 1 | 4.71 ns | 641 ns | 6.40 ns | 8.28 ns | - |
| mul | colmajor | f32 | 4 | 5.49 ns | 722 ns | 10.4 ns | 14.1 ns | - |
| mul | colmajor | f32 | 16 | 19.2 ns | 986 ns | 25.3 ns | 32.7 ns | - |
| mul | colmajor | f32 | 64 | 62.4 ns | 1.01 us | 75.9 ns | 88.1 ns | - |
| mul | colmajor | f32 | 256 | 252 ns | 1.53 us | 281 ns | 372 ns | - |
| mul | colmajor | f32 | 1000 | 964 ns | 2.51 us | 953 ns | 775 ns | - |
| mul | colmajor | f32 | 10000 | 8.70 us | 11.3 us | 8.87 us | 7.78 us | - |
| mul | colmajor | f32 | 100000 | 78.0 us | 96.1 us | 81.1 us | 81.2 us | - |
| mul | colmajor | f32 | 1000000 | 894 us | 1.01 ms | 904 us | 894 us | - |
| mul | colmajor | f32 | 10000000 | 8.87 ms | 10.3 ms | 9.25 ms | 8.55 ms | - |
| gemv | colmajor | f32 | 4 | 20.4 ns | 1.34 us | 21.6 ns | 27.6 ns | 34.3 ns |
| gemv | colmajor | f32 | 16 | 129 ns | 1.46 us | 129 ns | 167 ns | 42.5 ns |
| gemv | colmajor | f32 | 64 | 1.57 us | 3.58 us | 1.71 us | 1.72 us | 146 ns |
| gemv | colmajor | f32 | 288 | 52.6 us | 55.2 us | 50.6 us | 41.0 us | 2.84 us |
| gemv | colmajor | f32 | 1000 | 825 us | 1.02 ms | 951 us | 701 us | 84.4 us |
| gemv | colmajor | f32 | 2000 | 2.76 ms | 2.47 ms | 2.46 ms | 2.33 ms | 310 us |
| gemvNew | colmajor | f32 | 4 | 51.5 ns | 766 ns | 53.0 ns | 71.4 ns | 33.5 ns |
| gemvNew | colmajor | f32 | 16 | 159 ns | 869 ns | 160 ns | 219 ns | 43.6 ns |
| gemvNew | colmajor | f32 | 64 | 1.49 us | 2.70 us | 1.49 us | 1.98 us | 141 ns |
| gemvNew | colmajor | f32 | 288 | 42.3 us | 46.4 us | 50.3 us | 54.4 us | 2.83 us |
| gemvNew | colmajor | f32 | 1000 | 777 us | 927 us | 931 us | 858 us | 84.9 us |
| gemvNew | colmajor | f32 | 2000 | 3.41 ms | 2.88 ms | 2.67 ms | 2.56 ms | 321 us |
| ger | colmajor | f32 | 4 | 33.3 ns | 79.0 ns | 32.2 ns | 27.6 ns | 32.2 ns |
| ger | colmajor | f32 | 16 | 215 ns | 121 ns | 133 ns | 158 ns | 199 ns |
| ger | colmajor | f32 | 64 | 2.97 us | 439 ns | 445 ns | 433 ns | 376 ns |
| ger | colmajor | f32 | 288 | 54.6 us | 8.60 us | 8.61 us | 8.15 us | 5.83 us |
| ger | colmajor | f32 | 1000 | 1.55 ms | 189 us | 211 us | 216 us | 207 us |
| ger | colmajor | f32 | 2000 | 6.51 ms | 842 us | 820 us | 874 us | 754 us |
| gemm | colmajor | f32 | 4 | 81.4 ns | 3.82 us | 96.5 ns | 95.6 ns | 91.3 ns |
| gemm | colmajor | f32 | 16 | 2.45 us | 7.04 us | 2.53 us | 2.20 us | 218 ns |
| gemm | colmajor | f32 | 64 | 124 us | 53.5 us | 53.6 us | 41.0 us | 6.13 us |
| gemm | colmajor | f32 | 288 | 12.1 ms | 1.23 ms | 1.23 ms | 1.18 ms | 490 us |
| gemm | colmajor | f32 | 1000 | 589 ms | 44.1 ms | 42.0 ms | 36.8 ms | 24.4 ms |
| gemm | colmajor | f32 | 2000 | 5.68 s | 259 ms | 275 ms | 223 ms | 163 ms |
| gemmNew | colmajor | f32 | 4 | 303 ns | 2.84 us | 273 ns | 370 ns | 77.5 ns |
| gemmNew | colmajor | f32 | 16 | 2.31 us | 5.06 us | 2.60 us | 3.09 us | 238 ns |
| gemmNew | colmajor | f32 | 64 | 120 us | 48.0 us | 48.0 us | 51.7 us | 6.61 us |
| gemmNew | colmajor | f32 | 288 | 14.6 ms | 1.24 ms | 1.16 ms | 1.42 ms | 485 us |
| gemmNew | colmajor | f32 | 1000 | 592 ms | 36.5 ms | 39.1 ms | 32.5 ms | 24.4 ms |
| gemmNew | colmajor | f32 | 2000 | 5.21 s | 225 ms | 213 ms | 213 ms | 158 ms |
| sum | contig | f64 | 1 | 2.51 ns | 463 ns | 3.75 ns | 3.74 ns | - |
| sum | contig | f64 | 4 | 2.58 ns | 44.1 ns | 4.16 ns | 4.77 ns | - |
| sum | contig | f64 | 16 | 4.31 ns | 43.9 ns | 5.78 ns | 6.99 ns | - |
| sum | contig | f64 | 64 | 14.3 ns | 43.5 ns | 15.9 ns | 19.3 ns | - |
| sum | contig | f64 | 256 | 105 ns | 59.2 ns | 117 ns | 78.9 ns | - |
| sum | contig | f64 | 1000 | 804 ns | 128 ns | 137 ns | 122 ns | - |
| sum | contig | f64 | 10000 | 7.13 us | 1.19 us | 1.20 us | 1.25 us | - |
| sum | contig | f64 | 100000 | 57.8 us | 8.95 us | 8.96 us | 10.0 us | - |
| sum | contig | f64 | 1000000 | 558 us | 133 us | 138 us | 151 us | - |
| sum | contig | f64 | 10000000 | 6.03 ms | 3.08 ms | 3.14 ms | 3.09 ms | - |
| dot | contig | f64 | 1 | 2.23 ns | 592 ns | 3.30 ns | 3.43 ns | 6.36 ns |
| dot | contig | f64 | 4 | 3.03 ns | 51.4 ns | 4.40 ns | 4.49 ns | 7.65 ns |
| dot | contig | f64 | 16 | 6.38 ns | 52.5 ns | 8.14 ns | 8.19 ns | 9.91 ns |
| dot | contig | f64 | 64 | 24.0 ns | 68.9 ns | 29.1 ns | 23.4 ns | 10.7 ns |
| dot | contig | f64 | 256 | 145 ns | 99.5 ns | 162 ns | 81.8 ns | 23.2 ns |
| dot | contig | f64 | 1000 | 636 ns | 187 ns | 188 ns | 151 ns | 82.1 ns |
| dot | contig | f64 | 10000 | 5.57 us | 1.66 us | 1.66 us | 1.70 us | 1.86 us |
| dot | contig | f64 | 100000 | 55.9 us | 21.4 us | 22.2 us | 22.2 us | 27.8 us |
| dot | contig | f64 | 1000000 | 609 us | 247 us | 254 us | 269 us | 272 us |
| dot | contig | f64 | 10000000 | 7.97 ms | 6.26 ms | 6.56 ms | 6.36 ms | 5.78 ms |
| axpy | contig | f64 | 1 | 2.43 ns | 642 ns | 4.03 ns | 4.42 ns | 5.18 ns |
| axpy | contig | f64 | 4 | 3.80 ns | 37.1 ns | 5.70 ns | 6.06 ns | 7.63 ns |
| axpy | contig | f64 | 16 | 13.0 ns | 37.2 ns | 15.1 ns | 15.1 ns | 9.01 ns |
| axpy | contig | f64 | 64 | 45.9 ns | 44.5 ns | 48.4 ns | 47.8 ns | 10.8 ns |
| axpy | contig | f64 | 256 | 161 ns | 80.9 ns | 93.5 ns | 75.0 ns | 32.3 ns |
| axpy | contig | f64 | 1000 | 730 ns | 216 ns | 224 ns | 146 ns | 127 ns |
| axpy | contig | f64 | 10000 | 7.61 us | 2.73 us | 2.60 us | 2.11 us | 2.38 us |
| axpy | contig | f64 | 100000 | 67.3 us | 44.4 us | 44.4 us | 43.5 us | 48.1 us |
| axpy | contig | f64 | 1000000 | 676 us | 450 us | 451 us | 449 us | 460 us |
| axpy | contig | f64 | 10000000 | 9.29 ms | 6.85 ms | 6.87 ms | 6.52 ms | 6.66 ms |
| axpySelf | contig | f64 | 1 | 3.73 ns | 735 ns | 5.98 ns | 6.06 ns | 5.32 ns |
| axpySelf | contig | f64 | 4 | 5.22 ns | 37.4 ns | 6.71 ns | 8.08 ns | 8.06 ns |
| axpySelf | contig | f64 | 16 | 12.2 ns | 37.0 ns | 14.2 ns | 15.1 ns | 9.10 ns |
| axpySelf | contig | f64 | 64 | 43.4 ns | 41.3 ns | 51.4 ns | 57.5 ns | 10.7 ns |
| axpySelf | contig | f64 | 256 | 163 ns | 65.9 ns | 83.2 ns | 83.2 ns | 23.5 ns |
| axpySelf | contig | f64 | 1000 | 656 ns | 158 ns | 180 ns | 150 ns | 73.4 ns |
| axpySelf | contig | f64 | 10000 | 7.48 us | 2.61 us | 2.62 us | 2.02 us | 2.49 us |
| axpySelf | contig | f64 | 100000 | 80.6 us | 49.3 us | 46.0 us | 37.8 us | 45.5 us |
| axpySelf | contig | f64 | 1000000 | 670 us | 452 us | 439 us | 425 us | 459 us |
| axpySelf | contig | f64 | 10000000 | 8.31 ms | 6.60 ms | 6.63 ms | 6.19 ms | 6.67 ms |
| scal | contig | f64 | 1 | 3.01 ns | 527 ns | 3.81 ns | 3.35 ns | 5.84 ns |
| scal | contig | f64 | 4 | 3.33 ns | 28.6 ns | 5.40 ns | 4.37 ns | 9.17 ns |
| scal | contig | f64 | 16 | 11.3 ns | 27.7 ns | 10.7 ns | 9.81 ns | 11.0 ns |
| scal | contig | f64 | 64 | 28.6 ns | 25.1 ns | 31.5 ns | 37.0 ns | 10.8 ns |
| scal | contig | f64 | 256 | 120 ns | 38.5 ns | 49.1 ns | 48.7 ns | 17.9 ns |
| scal | contig | f64 | 1000 | 455 ns | 118 ns | 138 ns | 129 ns | 54.9 ns |
| scal | contig | f64 | 10000 | 4.34 us | 1.50 us | 1.51 us | 1.56 us | 1.73 us |
| scal | contig | f64 | 100000 | 52.5 us | 18.7 us | 19.3 us | 18.6 us | 21.5 us |
| scal | contig | f64 | 1000000 | 570 us | 407 us | 400 us | 412 us | 328 us |
| scal | contig | f64 | 10000000 | 6.62 ms | 4.22 ms | 4.17 ms | 4.35 ms | 4.27 ms |
| mul | contig | f64 | 1 | 3.18 ns | 681 ns | 3.47 ns | 4.28 ns | - |
| mul | contig | f64 | 4 | 3.16 ns | 36.7 ns | 4.95 ns | 6.42 ns | - |
| mul | contig | f64 | 16 | 10.2 ns | 36.8 ns | 14.7 ns | 19.1 ns | - |
| mul | contig | f64 | 64 | 36.6 ns | 42.5 ns | 46.4 ns | 65.2 ns | - |
| mul | contig | f64 | 256 | 153 ns | 71.0 ns | 77.5 ns | 104 ns | - |
| mul | contig | f64 | 1000 | 704 ns | 206 ns | 218 ns | 200 ns | - |
| mul | contig | f64 | 10000 | 7.22 us | 2.95 us | 2.97 us | 2.43 us | - |
| mul | contig | f64 | 100000 | 64.2 us | 43.9 us | 42.7 us | 42.7 us | - |
| mul | contig | f64 | 1000000 | 624 us | 445 us | 445 us | 432 us | - |
| mul | contig | f64 | 10000000 | 8.74 ms | 6.79 ms | 6.80 ms | 6.54 ms | - |
| gemv | contig | f64 | 4 | 19.6 ns | 1.32 us | 22.2 ns | 22.5 ns | 36.1 ns |
| gemv | contig | f64 | 16 | 125 ns | 1.44 us | 144 ns | 128 ns | 79.3 ns |
| gemv | contig | f64 | 64 | 1.92 us | 2.67 us | 1.92 us | 1.53 us | 343 ns |
| gemv | contig | f64 | 288 | 50.2 us | 17.8 us | 17.0 us | 12.8 us | 8.48 us |
| gemv | contig | f64 | 1000 | 605 us | 173 us | 177 us | 164 us | 139 us |
| gemv | contig | f64 | 2000 | 2.54 ms | 1.08 ms | 1.04 ms | 1.05 ms | 929 us |
| gemvNew | contig | f64 | 4 | 50.2 ns | 741 ns | 53.5 ns | 55.4 ns | 37.7 ns |
| gemvNew | contig | f64 | 16 | 163 ns | 832 ns | 164 ns | 170 ns | 79.3 ns |
| gemvNew | contig | f64 | 64 | 1.54 us | 1.56 us | 1.72 us | 1.50 us | 341 ns |
| gemvNew | contig | f64 | 288 | 53.1 us | 15.5 us | 15.6 us | 12.4 us | 8.73 us |
| gemvNew | contig | f64 | 1000 | 724 us | 191 us | 181 us | 162 us | 154 us |
| gemvNew | contig | f64 | 2000 | 2.51 ms | 1.05 ms | 1.08 ms | 1.05 ms | 959 us |
| ger | contig | f64 | 4 | 28.5 ns | 68.7 ns | 29.5 ns | 32.3 ns | 28.1 ns |
| ger | contig | f64 | 16 | 223 ns | 112 ns | 112 ns | 112 ns | 99.7 ns |
| ger | contig | f64 | 64 | 2.97 us | 704 ns | 698 ns | 596 ns | 720 ns |
| ger | contig | f64 | 288 | 52.1 us | 17.5 us | 18.6 us | 13.3 us | 13.8 us |
| ger | contig | f64 | 1000 | 773 us | 426 us | 408 us | 334 us | 421 us |
| ger | contig | f64 | 2000 | 3.47 ms | 1.63 ms | 1.57 ms | 1.29 ms | 1.35 ms |
| gemm | contig | f64 | 4 | 78.4 ns | 1.33 us | 77.6 ns | 98.9 ns | 104 ns |
| gemm | contig | f64 | 16 | 2.01 us | 1.98 us | 1.97 us | 2.98 us | 389 ns |
| gemm | contig | f64 | 64 | 99.3 us | 16.5 us | 17.3 us | 17.1 us | 13.8 us |
| gemm | contig | f64 | 288 | 15.7 ms | 1.46 ms | 1.46 ms | 1.22 ms | 1.01 ms |
| gemm | contig | f64 | 1000 | 680 ms | 55.6 ms | 60.1 ms | 49.4 ms | 50.1 ms |
| gemm | contig | f64 | 2000 | 14.1 s | 527 ms | 546 ms | 483 ms | 349 ms |
| gemmNew | contig | f64 | 4 | 313 ns | 648 ns | 316 ns | 279 ns | 71.2 ns |
| gemmNew | contig | f64 | 16 | 2.53 us | 1.47 us | 982 ns | 1.48 us | 369 ns |
| gemmNew | contig | f64 | 64 | 95.6 us | 12.9 us | 13.0 us | 13.7 us | 13.4 us |
| gemmNew | contig | f64 | 288 | 16.3 ms | 1.09 ms | 1.10 ms | 1.10 ms | 1.00 ms |
| gemmNew | contig | f64 | 1000 | 686 ms | 46.2 ms | 48.8 ms | 48.5 ms | 52.2 ms |
| gemmNew | contig | f64 | 2000 | 14.4 s | 483 ms | 490 ms | 479 ms | 344 ms |
| sum | strided | f64 | 1 | 2.30 ns | 448 ns | 3.45 ns | 3.65 ns | - |
| sum | strided | f64 | 4 | 2.58 ns | 44.3 ns | 4.43 ns | 4.05 ns | - |
| sum | strided | f64 | 16 | 5.24 ns | 57.7 ns | 7.09 ns | 5.78 ns | - |
| sum | strided | f64 | 64 | 19.2 ns | 70.4 ns | 20.1 ns | 16.0 ns | - |
| sum | strided | f64 | 256 | 95.4 ns | 89.8 ns | 98.0 ns | 96.6 ns | - |
| sum | strided | f64 | 1000 | 487 ns | 235 ns | 499 ns | 253 ns | - |
| sum | strided | f64 | 10000 | 5.22 us | 2.05 us | 5.41 us | 2.17 us | - |
| sum | strided | f64 | 100000 | 52.2 us | 21.6 us | 56.2 us | 23.4 us | - |
| sum | strided | f64 | 1000000 | 678 us | 316 us | 721 us | 281 us | - |
| sum | strided | f64 | 10000000 | 8.39 ms | 7.20 ms | 8.13 ms | 6.49 ms | - |
| dot | strided | f64 | 1 | 2.98 ns | 786 ns | 4.27 ns | 4.39 ns | 7.59 ns |
| dot | strided | f64 | 4 | 3.90 ns | 71.1 ns | 5.70 ns | 5.81 ns | 8.76 ns |
| dot | strided | f64 | 16 | 6.77 ns | 60.2 ns | 8.90 ns | 11.2 ns | 13.4 ns |
| dot | strided | f64 | 64 | 23.4 ns | 80.0 ns | 24.8 ns | 31.2 ns | 25.7 ns |
| dot | strided | f64 | 256 | 121 ns | 153 ns | 122 ns | 151 ns | 81.6 ns |
| dot | strided | f64 | 1000 | 538 ns | 442 ns | 561 ns | 566 ns | 321 ns |
| dot | strided | f64 | 10000 | 6.92 us | 5.40 us | 7.18 us | 4.31 us | 5.31 us |
| dot | strided | f64 | 100000 | 76.2 us | 67.2 us | 80.0 us | 50.6 us | 78.4 us |
| dot | strided | f64 | 1000000 | 1.01 ms | 1.02 ms | 1.03 ms | 909 us | 1.10 ms |
| dot | strided | f64 | 10000000 | 12.7 ms | 12.3 ms | 12.0 ms | 12.3 ms | 12.4 ms |
| axpy | strided | f64 | 1 | 2.59 ns | 703 ns | 4.60 ns | 4.62 ns | 6.35 ns |
| axpy | strided | f64 | 4 | 4.92 ns | 50.3 ns | 7.31 ns | 7.01 ns | 9.02 ns |
| axpy | strided | f64 | 16 | 16.5 ns | 57.3 ns | 16.7 ns | 16.0 ns | 14.2 ns |
| axpy | strided | f64 | 64 | 49.7 ns | 65.9 ns | 43.9 ns | 54.1 ns | 26.6 ns |
| axpy | strided | f64 | 256 | 164 ns | 137 ns | 171 ns | 195 ns | 90.5 ns |
| axpy | strided | f64 | 1000 | 584 ns | 369 ns | 382 ns | 512 ns | 320 ns |
| axpy | strided | f64 | 10000 | 6.95 us | 4.41 us | 4.47 us | 5.56 us | 5.96 us |
| axpy | strided | f64 | 100000 | 108 us | 118 us | 118 us | 105 us | 121 us |
| axpy | strided | f64 | 1000000 | 1.53 ms | 1.39 ms | 1.48 ms | 1.17 ms | 1.24 ms |
| axpy | strided | f64 | 10000000 | 15.5 ms | 14.3 ms | 14.2 ms | 14.1 ms | 14.2 ms |
| axpySelf | strided | f64 | 1 | 3.05 ns | 590 ns | 4.88 ns | 4.98 ns | 6.38 ns |
| axpySelf | strided | f64 | 4 | 4.63 ns | 38.2 ns | 7.38 ns | 6.33 ns | 9.34 ns |
| axpySelf | strided | f64 | 16 | 15.5 ns | 53.3 ns | 17.4 ns | 13.3 ns | 14.6 ns |
| axpySelf | strided | f64 | 64 | 52.3 ns | 79.8 ns | 58.5 ns | 47.2 ns | 26.7 ns |
| axpySelf | strided | f64 | 256 | 167 ns | 160 ns | 191 ns | 180 ns | 87.7 ns |
| axpySelf | strided | f64 | 1000 | 789 ns | 641 ns | 643 ns | 589 ns | 320 ns |
| axpySelf | strided | f64 | 10000 | 8.09 us | 5.45 us | 5.15 us | 5.47 us | 6.17 us |
| axpySelf | strided | f64 | 100000 | 87.5 us | 99.5 us | 104 us | 106 us | 123 us |
| axpySelf | strided | f64 | 1000000 | 1.83 ms | 1.70 ms | 1.72 ms | 1.37 ms | 1.45 ms |
| axpySelf | strided | f64 | 10000000 | 16.2 ms | 13.9 ms | 13.8 ms | 14.2 ms | 13.8 ms |
| scal | strided | f64 | 1 | 2.82 ns | 473 ns | 3.35 ns | 4.46 ns | 5.83 ns |
| scal | strided | f64 | 4 | 2.83 ns | 25.1 ns | 4.59 ns | 5.91 ns | 8.92 ns |
| scal | strided | f64 | 16 | 8.65 ns | 25.2 ns | 9.74 ns | 13.0 ns | 11.2 ns |
| scal | strided | f64 | 64 | 27.2 ns | 39.3 ns | 37.6 ns | 50.4 ns | 17.5 ns |
| scal | strided | f64 | 256 | 147 ns | 99.9 ns | 158 ns | 92.5 ns | 51.2 ns |
| scal | strided | f64 | 1000 | 559 ns | 328 ns | 313 ns | 266 ns | 185 ns |
| scal | strided | f64 | 10000 | 4.87 us | 2.92 us | 2.95 us | 2.86 us | 3.75 us |
| scal | strided | f64 | 100000 | 62.3 us | 67.4 us | 67.5 us | 69.4 us | 81.0 us |
| scal | strided | f64 | 1000000 | 666 us | 687 us | 688 us | 682 us | 899 us |
| scal | strided | f64 | 10000000 | 11.3 ms | 9.40 ms | 9.84 ms | 8.64 ms | 9.32 ms |
| mul | strided | f64 | 1 | 2.67 ns | 628 ns | 3.46 ns | 3.51 ns | - |
| mul | strided | f64 | 4 | 3.16 ns | 39.7 ns | 5.62 ns | 5.11 ns | - |
| mul | strided | f64 | 16 | 12.6 ns | 52.8 ns | 14.7 ns | 12.1 ns | - |
| mul | strided | f64 | 64 | 50.3 ns | 74.4 ns | 47.5 ns | 55.3 ns | - |
| mul | strided | f64 | 256 | 157 ns | 131 ns | 166 ns | 144 ns | - |
| mul | strided | f64 | 1000 | 568 ns | 357 ns | 576 ns | 370 ns | - |
| mul | strided | f64 | 10000 | 6.15 us | 4.14 us | 6.23 us | 4.09 us | - |
| mul | strided | f64 | 100000 | 86.4 us | 91.6 us | 88.6 us | 88.7 us | - |
| mul | strided | f64 | 1000000 | 1.42 ms | 1.33 ms | 1.46 ms | 1.23 ms | - |
| mul | strided | f64 | 10000000 | 17.3 ms | 15.1 ms | 15.5 ms | 15.9 ms | - |
| gemv | strided | f64 | 4 | 26.4 ns | 1.31 us | 27.4 ns | 26.1 ns | 43.0 ns |
| gemv | strided | f64 | 16 | 129 ns | 1.41 us | 131 ns | 148 ns | 65.8 ns |
| gemv | strided | f64 | 64 | 1.90 us | 3.94 us | 1.96 us | 1.87 us | 405 ns |
| gemv | strided | f64 | 288 | 51.7 us | 45.8 us | 56.7 us | 44.8 us | 6.71 us |
| gemv | strided | f64 | 1000 | 607 us | 439 us | 454 us | 521 us | 182 us |
| gemv | strided | f64 | 2000 | 2.64 ms | 2.09 ms | 2.11 ms | 2.55 ms | 975 us |
| gemvNew | strided | f64 | 4 | 61.7 ns | 745 ns | 60.3 ns | 63.4 ns | 49.6 ns |
| gemvNew | strided | f64 | 16 | 172 ns | 907 ns | 172 ns | 177 ns | 64.3 ns |
| gemvNew | strided | f64 | 64 | 1.57 us | 2.59 us | 1.62 us | 1.63 us | 375 ns |
| gemvNew | strided | f64 | 288 | 52.6 us | 43.1 us | 54.0 us | 34.9 us | 6.69 us |
| gemvNew | strided | f64 | 1000 | 722 us | 521 us | 539 us | 468 us | 182 us |
| gemvNew | strided | f64 | 2000 | 2.65 ms | 2.06 ms | 2.11 ms | 2.43 ms | 995 us |
| ger | strided | f64 | 4 | 37.8 ns | 82.0 ns | 36.8 ns | 31.3 ns | 37.5 ns |
| ger | strided | f64 | 16 | 225 ns | 190 ns | 202 ns | 214 ns | 89.8 ns |
| ger | strided | f64 | 64 | 2.76 us | 1.74 us | 1.78 us | 1.63 us | 588 ns |
| ger | strided | f64 | 288 | 51.2 us | 34.9 us | 36.2 us | 31.7 us | 13.5 us |
| ger | strided | f64 | 1000 | 792 us | 559 us | 564 us | 395 us | 445 us |
| ger | strided | f64 | 2000 | 3.51 ms | 2.77 ms | 2.61 ms | 2.30 ms | 1.48 ms |
| gemm | strided | f64 | 4 | 74.8 ns | 3.57 us | 76.0 ns | 85.3 ns | 88.3 ns |
| gemm | strided | f64 | 16 | 2.44 us | 7.24 us | 2.54 us | 2.19 us | 305 ns |
| gemm | strided | f64 | 64 | 163 us | 62.9 us | 63.3 us | 47.0 us | 13.4 us |
| gemm | strided | f64 | 288 | 15.9 ms | 1.99 ms | 2.06 ms | 1.67 ms | 1.10 ms |
| gemm | strided | f64 | 1000 | 856 ms | 62.7 ms | 67.5 ms | 55.9 ms | 52.2 ms |
| gemm | strided | f64 | 2000 | 15.3 s | 694 ms | 701 ms | 521 ms | 377 ms |
| gemmNew | strided | f64 | 4 | 268 ns | 2.66 us | 256 ns | 290 ns | 73.6 ns |
| gemmNew | strided | f64 | 16 | 2.14 us | 4.57 us | 2.18 us | 2.38 us | 288 ns |
| gemmNew | strided | f64 | 64 | 109 us | 43.2 us | 44.3 us | 46.9 us | 13.2 us |
| gemmNew | strided | f64 | 288 | 16.4 ms | 1.79 ms | 1.96 ms | 1.95 ms | 1.07 ms |
| gemmNew | strided | f64 | 1000 | 1.01 s | 56.9 ms | 57.8 ms | 68.2 ms | 51.5 ms |
| gemmNew | strided | f64 | 2000 | 15.2 s | 497 ms | 519 ms | 511 ms | 333 ms |
| sum | colmajor | f64 | 1 | 4.43 ns | 550 ns | 6.32 ns | 7.63 ns | - |
| sum | colmajor | f64 | 4 | 4.74 ns | 743 ns | 7.37 ns | 9.50 ns | - |
| sum | colmajor | f64 | 16 | 12.1 ns | 1.17 us | 16.0 ns | 20.1 ns | - |
| sum | colmajor | f64 | 64 | 49.4 ns | 1.32 us | 51.5 ns | 66.8 ns | - |
| sum | colmajor | f64 | 256 | 281 ns | 2.42 us | 279 ns | 314 ns | - |
| sum | colmajor | f64 | 1000 | 1.18 us | 5.54 us | 1.21 us | 1.24 us | - |
| sum | colmajor | f64 | 10000 | 9.77 us | 33.7 us | 9.51 us | 10.7 us | - |
| sum | colmajor | f64 | 100000 | 93.0 us | 319 us | 92.6 us | 95.0 us | - |
| sum | colmajor | f64 | 1000000 | 928 us | 3.22 ms | 952 us | 926 us | - |
| sum | colmajor | f64 | 10000000 | 9.86 ms | 33.0 ms | 9.85 ms | 9.52 ms | - |
| dot | colmajor | f64 | 1 | 5.99 ns | 875 ns | 8.91 ns | 8.30 ns | 5.78 ns |
| dot | colmajor | f64 | 4 | 8.61 ns | 1.47 us | 11.2 ns | 9.35 ns | 8.82 ns |
| dot | colmajor | f64 | 16 | 21.7 ns | 2.34 us | 23.2 ns | 18.8 ns | 8.13 ns |
| dot | colmajor | f64 | 64 | 65.1 ns | 1.93 us | 66.7 ns | 66.7 ns | 9.90 ns |
| dot | colmajor | f64 | 256 | 241 ns | 2.55 us | 251 ns | 298 ns | 22.6 ns |
| dot | colmajor | f64 | 1000 | 947 ns | 5.12 us | 956 ns | 1.18 us | 91.0 ns |
| dot | colmajor | f64 | 10000 | 9.55 us | 37.0 us | 9.54 us | 12.2 us | 1.93 us |
| dot | colmajor | f64 | 100000 | 114 us | 454 us | 123 us | 122 us | 23.3 us |
| dot | colmajor | f64 | 1000000 | 1.26 ms | 4.71 ms | 1.26 ms | 1.26 ms | 281 us |
| dot | colmajor | f64 | 10000000 | 10.9 ms | 39.0 ms | 11.0 ms | 12.9 ms | 5.81 ms |
| axpy | colmajor | f64 | 1 | 4.57 ns | 600 ns | 6.51 ns | 6.70 ns | 5.76 ns |
| axpy | colmajor | f64 | 4 | 7.25 ns | 931 ns | 12.9 ns | 10.1 ns | 8.20 ns |
| axpy | colmajor | f64 | 16 | 29.8 ns | 1.34 us | 31.8 ns | 24.2 ns | 7.37 ns |
| axpy | colmajor | f64 | 64 | 88.5 ns | 1.22 us | 87.0 ns | 90.6 ns | 16.1 ns |
| axpy | colmajor | f64 | 256 | 272 ns | 1.31 us | 298 ns | 271 ns | 41.0 ns |
| axpy | colmajor | f64 | 1000 | 1.02 us | 2.05 us | 1.06 us | 991 ns | 149 ns |
| axpy | colmajor | f64 | 10000 | 10.6 us | 10.9 us | 10.7 us | 10.9 us | 2.47 us |
| axpy | colmajor | f64 | 100000 | 111 us | 110 us | 125 us | 107 us | 39.8 us |
| axpy | colmajor | f64 | 1000000 | 1.38 ms | 1.29 ms | 1.40 ms | 1.23 ms | 461 us |
| axpy | colmajor | f64 | 10000000 | 14.3 ms | 12.7 ms | 13.3 ms | 13.2 ms | 6.89 ms |
| axpySelf | colmajor | f64 | 1 | 5.52 ns | 509 ns | 9.08 ns | 9.63 ns | 6.22 ns |
| axpySelf | colmajor | f64 | 4 | 7.31 ns | 656 ns | 13.6 ns | 14.2 ns | 8.40 ns |
| axpySelf | colmajor | f64 | 16 | 23.9 ns | 1.04 us | 35.6 ns | 31.5 ns | 7.23 ns |
| axpySelf | colmajor | f64 | 64 | 111 ns | 1.30 us | 116 ns | 102 ns | 10.1 ns |
| axpySelf | colmajor | f64 | 256 | 443 ns | 1.59 us | 401 ns | 305 ns | 22.7 ns |
| axpySelf | colmajor | f64 | 1000 | 1.33 us | 2.12 us | 1.37 us | 1.07 us | 86.1 ns |
| axpySelf | colmajor | f64 | 10000 | 11.6 us | 9.90 us | 10.8 us | 10.1 us | 2.10 us |
| axpySelf | colmajor | f64 | 100000 | 113 us | 95.4 us | 112 us | 93.6 us | 37.8 us |
| axpySelf | colmajor | f64 | 1000000 | 1.14 ms | 982 us | 1.17 ms | 937 us | 451 us |
| axpySelf | colmajor | f64 | 10000000 | 14.8 ms | 12.1 ms | 15.4 ms | 9.23 ms | 6.74 ms |
| scal | colmajor | f64 | 1 | 5.03 ns | 515 ns | 7.54 ns | 6.21 ns | 7.14 ns |
| scal | colmajor | f64 | 4 | 6.82 ns | 656 ns | 12.6 ns | 11.8 ns | 9.15 ns |
| scal | colmajor | f64 | 16 | 25.7 ns | 697 ns | 30.3 ns | 28.8 ns | 8.41 ns |
| scal | colmajor | f64 | 64 | 60.7 ns | 714 ns | 61.8 ns | 87.6 ns | 16.0 ns |
| scal | colmajor | f64 | 256 | 184 ns | 849 ns | 212 ns | 193 ns | 17.4 ns |
| scal | colmajor | f64 | 1000 | 645 ns | 1.31 us | 752 ns | 1.00 us | 67.0 ns |
| scal | colmajor | f64 | 10000 | 11.0 us | 8.83 us | 9.05 us | 8.34 us | 1.78 us |
| scal | colmajor | f64 | 100000 | 92.5 us | 79.7 us | 96.2 us | 80.9 us | 16.3 us |
| scal | colmajor | f64 | 1000000 | 787 us | 692 us | 789 us | 840 us | 341 us |
| scal | colmajor | f64 | 10000000 | 7.50 ms | 7.09 ms | 8.05 ms | 8.60 ms | 4.55 ms |
| mul | colmajor | f64 | 1 | 4.18 ns | 579 ns | 6.04 ns | 8.07 ns | - |
| mul | colmajor | f64 | 4 | 5.59 ns | 733 ns | 12.1 ns | 15.9 ns | - |
| mul | colmajor | f64 | 16 | 19.3 ns | 1000 ns | 26.5 ns | 34.1 ns | - |
| mul | colmajor | f64 | 64 | 71.6 ns | 1.23 us | 88.0 ns | 93.9 ns | - |
| mul | colmajor | f64 | 256 | 260 ns | 1.57 us | 280 ns | 310 ns | - |
| mul | colmajor | f64 | 1000 | 902 ns | 2.12 us | 849 ns | 775 ns | - |
| mul | colmajor | f64 | 10000 | 8.71 us | 10.7 us | 8.28 us | 7.86 us | - |
| mul | colmajor | f64 | 100000 | 89.9 us | 99.3 us | 92.0 us | 90.5 us | - |
| mul | colmajor | f64 | 1000000 | 909 us | 1.01 ms | 949 us | 892 us | - |
| mul | colmajor | f64 | 10000000 | 10.9 ms | 12.7 ms | 13.1 ms | 10.1 ms | - |
| gemv | colmajor | f64 | 4 | 19.7 ns | 1.25 us | 22.5 ns | 29.4 ns | 31.1 ns |
| gemv | colmajor | f64 | 16 | 127 ns | 1.43 us | 134 ns | 155 ns | 52.1 ns |
| gemv | colmajor | f64 | 64 | 1.78 us | 3.97 us | 1.91 us | 1.65 us | 265 ns |
| gemv | colmajor | f64 | 288 | 69.6 us | 83.3 us | 71.8 us | 60.8 us | 6.20 us |
| gemv | colmajor | f64 | 1000 | 800 us | 779 us | 779 us | 663 us | 174 us |
| gemv | colmajor | f64 | 2000 | 6.27 ms | 5.09 ms | 5.10 ms | 5.13 ms | 984 us |
| gemvNew | colmajor | f64 | 4 | 49.8 ns | 743 ns | 53.6 ns | 72.8 ns | 31.5 ns |
| gemvNew | colmajor | f64 | 16 | 160 ns | 864 ns | 161 ns | 217 ns | 48.0 ns |
| gemvNew | colmajor | f64 | 64 | 1.49 us | 2.61 us | 1.54 us | 1.97 us | 316 ns |
| gemvNew | colmajor | f64 | 288 | 62.8 us | 76.6 us | 68.3 us | 76.8 us | 6.49 us |
| gemvNew | colmajor | f64 | 1000 | 895 us | 842 us | 855 us | 753 us | 176 us |
| gemvNew | colmajor | f64 | 2000 | 6.58 ms | 5.19 ms | 5.15 ms | 5.32 ms | 1.01 ms |
| ger | colmajor | f64 | 4 | 29.0 ns | 70.2 ns | 29.4 ns | 30.7 ns | 31.8 ns |
| ger | colmajor | f64 | 16 | 211 ns | 113 ns | 123 ns | 127 ns | 82.0 ns |
| ger | colmajor | f64 | 64 | 3.01 us | 775 ns | 770 ns | 765 ns | 527 ns |
| ger | colmajor | f64 | 288 | 123 us | 17.5 us | 17.0 us | 16.9 us | 14.1 us |
| ger | colmajor | f64 | 1000 | 1.67 ms | 413 us | 405 us | 415 us | 423 us |
| ger | colmajor | f64 | 2000 | 10.6 ms | 1.76 ms | 1.83 ms | 1.55 ms | 1.36 ms |
| gemm | colmajor | f64 | 4 | 85.3 ns | 4.24 us | 88.7 ns | 79.7 ns | 91.8 ns |
| gemm | colmajor | f64 | 16 | 2.51 us | 7.26 us | 2.62 us | 2.07 us | 313 ns |
| gemm | colmajor | f64 | 64 | 127 us | 54.6 us | 52.1 us | 45.6 us | 13.4 us |
| gemm | colmajor | f64 | 288 | 16.0 ms | 2.07 ms | 2.08 ms | 2.05 ms | 1.18 ms |
| gemm | colmajor | f64 | 1000 | 621 ms | 84.9 ms | 78.1 ms | 71.9 ms | 52.2 ms |
| gemm | colmajor | f64 | 2000 | 7.79 s | 536 ms | 533 ms | 524 ms | 371 ms |
| gemmNew | colmajor | f64 | 4 | 253 ns | 2.51 us | 252 ns | 341 ns | 74.1 ns |
| gemmNew | colmajor | f64 | 16 | 2.62 us | 5.79 us | 2.87 us | 2.98 us | 308 ns |
| gemmNew | colmajor | f64 | 64 | 117 us | 54.9 us | 55.2 us | 59.2 us | 13.5 us |
| gemmNew | colmajor | f64 | 288 | 16.4 ms | 1.78 ms | 1.79 ms | 2.20 ms | 1.19 ms |
| gemmNew | colmajor | f64 | 1000 | 594 ms | 66.5 ms | 73.0 ms | 59.3 ms | 45.7 ms |
| gemmNew | colmajor | f64 | 2000 | 7.92 s | 514 ms | 529 ms | 517 ms | 344 ms |
