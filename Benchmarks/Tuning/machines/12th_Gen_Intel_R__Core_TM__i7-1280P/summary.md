## The tables against the best of the two implementations

For every row, `best` is the faster of `generic` and `compiled`. A table's **choice** is the implementation
whose time its `auto` is closer to; the choice is **wrong** when it is more than 10% slower than the other one
(what a better table fixes). **Choice loss** is `chosen / best`, **dispatch** is `auto / chosen` (the cost
of the dispatch itself, which no table removes), **total** is `auto / best`. Geometric means.

| precision | layout | rows | default: wrong | default: choice loss | default: dispatch | default: total | tuned: wrong | tuned: choice loss | tuned: dispatch | tuned: total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | colmajor | 90 | 6 | 1.01 | 1.07 | 1.08 | 7 | 1.02 | 1.07 | 1.09 |
| f32 | contig | 90 | 6 | 1.03 | 1.10 | 1.13 | 5 | 1.03 | 1.09 | 1.13 |
| f32 | strided | 90 | 15 | 1.07 | 1.07 | 1.15 | 12 | 1.03 | 1.12 | 1.16 |
| f64 | colmajor | 90 | 8 | 1.02 | 1.08 | 1.10 | 6 | 1.02 | 1.09 | 1.11 |
| f64 | contig | 90 | 5 | 1.02 | 1.09 | 1.11 | 5 | 1.01 | 1.10 | 1.11 |
| f64 | strided | 90 | 16 | 1.07 | 1.10 | 1.18 | 12 | 1.04 | 1.12 | 1.16 |
| all | all | 540 | 56 | 1.04 | 1.08 | 1.12 | 47 | 1.03 | 1.10 | 1.13 |

### Wrong choices (the chosen implementation more than 10% slower than the other)

`work` is the unit of the tuning tables: `n` for vectors, `n^2` for `gemv`, `gemvNew`, `ger`, `n^3` for
`gemm`, `gemmNew`.

| op | layout | prec | n | work | generic | compiled | default | tuned | default chose | tuned chose |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| sum | contig | f32 | 256 | 256 | 91.1 ns | 44.5 ns | 94.5 ns | 69.1 ns | **generic** (2.05x) | **generic** (2.05x) |
| dot | contig | f32 | 256 | 256 | 156 ns | 78.8 ns | 158 ns | 70.4 ns | **generic** (1.98x) | compiled |
| axpy | contig | f32 | 64 | 64 | 60.3 ns | 49.4 ns | 61.1 ns | 57.4 ns | **generic** (1.22x) | **generic** (1.22x) |
| axpySelf | contig | f32 | 64 | 64 | 45.8 ns | 35.8 ns | 49.8 ns | 62.2 ns | **generic** (1.28x) | **generic** (1.28x) |
| scal | contig | f32 | 16 | 16 | 8.81 ns | 24.0 ns | 14.4 ns | 16.9 ns | generic | **compiled** (2.72x) |
| scal | contig | f32 | 64 | 64 | 41.7 ns | 23.3 ns | 42.9 ns | 37.0 ns | **generic** (1.79x) | **generic** (1.79x) |
| gemvNew | contig | f32 | 64 | 4096 | 1.83 us | 1.39 us | 1.91 us | 1.16 us | **generic** (1.32x) | compiled |
| sum | strided | f32 | 1000 | 1000 | 557 ns | 289 ns | 512 ns | 283 ns | **generic** (1.93x) | compiled |
| sum | strided | f32 | 10000 | 10000 | 5.15 us | 2.42 us | 5.26 us | 2.50 us | **generic** (2.12x) | compiled |
| sum | strided | f32 | 100000 | 100000 | 51.5 us | 22.6 us | 51.5 us | 24.8 us | **generic** (2.28x) | compiled |
| sum | strided | f32 | 1000000 | 1000000 | 543 us | 238 us | 543 us | 252 us | **generic** (2.28x) | compiled |
| sum | strided | f32 | 10000000 | 10000000 | 7.65 ms | 4.48 ms | 7.65 ms | 4.43 ms | **generic** (1.71x) | compiled |
| dot | strided | f32 | 100000 | 100000 | 55.9 us | 49.0 us | 55.9 us | 50.6 us | **generic** (1.14x) | compiled |
| dot | strided | f32 | 1000000 | 1000000 | 627 us | 542 us | 607 us | 518 us | **generic** (1.16x) | compiled |
| axpy | strided | f32 | 256 | 256 | 172 ns | 148 ns | 197 ns | 163 ns | **generic** (1.16x) | **generic** (1.16x) |
| axpy | strided | f32 | 100000 | 100000 | 64.0 us | 47.1 us | 47.1 us | 61.3 us | compiled | **generic** (1.36x) |
| axpy | strided | f32 | 1000000 | 1000000 | 648 us | 506 us | 507 us | 658 us | compiled | **generic** (1.28x) |
| axpySelf | strided | f32 | 1000 | 1000 | 585 ns | 463 ns | 477 ns | 588 ns | compiled | **generic** (1.26x) |
| axpySelf | strided | f32 | 1000000 | 1000000 | 690 us | 531 us | 515 us | 625 us | compiled | **generic** (1.30x) |
| scal | strided | f32 | 64 | 64 | 34.4 ns | 45.3 ns | 32.9 ns | 48.7 ns | generic | **compiled** (1.32x) |
| scal | strided | f32 | 256 | 256 | 117 ns | 82.5 ns | 124 ns | 102 ns | **generic** (1.42x) | **generic** (1.42x) |
| mul | strided | f32 | 256 | 256 | 203 ns | 173 ns | 198 ns | 150 ns | **generic** (1.17x) | compiled |
| mul | strided | f32 | 1000 | 1000 | 583 ns | 371 ns | 594 ns | 382 ns | **generic** (1.57x) | compiled |
| mul | strided | f32 | 10000 | 10000 | 5.59 us | 3.62 us | 5.61 us | 4.30 us | **generic** (1.54x) | compiled |
| mul | strided | f32 | 100000 | 100000 | 60.1 us | 42.3 us | 60.1 us | 48.1 us | **generic** (1.42x) | compiled |
| mul | strided | f32 | 1000000 | 1000000 | 643 us | 474 us | 656 us | 509 us | **generic** (1.36x) | compiled |
| mul | strided | f32 | 10000000 | 10000000 | 9.99 ms | 8.71 ms | 9.95 ms | 8.04 ms | **generic** (1.15x) | compiled |
| gemv | strided | f32 | 1000 | 1000000 | 649 us | 543 us | 537 us | 630 us | compiled | **generic** (1.20x) |
| gemv | strided | f32 | 2000 | 4000000 | 2.49 ms | 2.11 ms | 2.11 ms | 2.49 ms | compiled | **generic** (1.18x) |
| gemvNew | strided | f32 | 1000 | 1000000 | 628 us | 535 us | 519 us | 653 us | compiled | **generic** (1.17x) |
| gemvNew | strided | f32 | 2000 | 4000000 | 2.47 ms | 2.11 ms | 2.05 ms | 2.65 ms | compiled | **generic** (1.17x) |
| ger | strided | f32 | 16 | 256 | 222 ns | 197 ns | 200 ns | 271 ns | compiled | **generic** (1.13x) |
| axpySelf | colmajor | f32 | 100000 | 100000 | 109 us | 97.7 us | 105 us | 122 us | **generic** (1.12x) | **generic** (1.12x) |
| axpySelf | colmajor | f32 | 1000000 | 1000000 | 1.13 ms | 1.02 ms | 1.10 ms | 1.25 ms | **generic** (1.11x) | **generic** (1.11x) |
| axpySelf | colmajor | f32 | 10000000 | 10000000 | 11.9 ms | 10.5 ms | 11.1 ms | 12.5 ms | compiled | **generic** (1.14x) |
| scal | colmajor | f32 | 100000 | 100000 | 72.2 us | 60.8 us | 73.2 us | 62.0 us | **generic** (1.19x) | compiled |
| scal | colmajor | f32 | 1000000 | 1000000 | 738 us | 636 us | 708 us | 649 us | **generic** (1.16x) | compiled |
| mul | colmajor | f32 | 10000 | 10000 | 8.19 us | 10.3 us | 8.25 us | 10.7 us | generic | **compiled** (1.25x) |
| mul | colmajor | f32 | 100000 | 100000 | 76.1 us | 93.4 us | 76.9 us | 93.6 us | generic | **compiled** (1.23x) |
| gemv | colmajor | f32 | 1000 | 1000000 | 649 us | 799 us | 801 us | 777 us | **compiled** (1.23x) | **compiled** (1.23x) |
| gemvNew | colmajor | f32 | 1000 | 1000000 | 629 us | 774 us | 775 us | 704 us | **compiled** (1.23x) | **compiled** (1.23x) |
| sum | contig | f64 | 256 | 256 | 87.9 ns | 49.6 ns | 93.3 ns | 78.8 ns | **generic** (1.77x) | **generic** (1.77x) |
| dot | contig | f64 | 256 | 256 | 139 ns | 80.5 ns | 129 ns | 81.6 ns | **generic** (1.73x) | compiled |
| axpy | contig | f64 | 64 | 64 | 47.7 ns | 55.4 ns | 63.2 ns | 57.2 ns | **compiled** (1.16x) | **compiled** (1.16x) |
| axpySelf | contig | f64 | 64 | 64 | 45.2 ns | 40.8 ns | 51.9 ns | 70.0 ns | **generic** (1.11x) | **generic** (1.11x) |
| mul | contig | f64 | 64 | 64 | 50.3 ns | 45.1 ns | 50.3 ns | 53.2 ns | **generic** (1.12x) | **generic** (1.12x) |
| mul | contig | f64 | 10000000 | 10000000 | 8.50 ms | 6.67 ms | 6.75 ms | 8.10 ms | compiled | **generic** (1.27x) |
| sum | strided | f64 | 1000 | 1000 | 487 ns | 234 ns | 496 ns | 255 ns | **generic** (2.08x) | compiled |
| sum | strided | f64 | 10000 | 10000 | 5.25 us | 2.04 us | 5.26 us | 2.16 us | **generic** (2.58x) | compiled |
| sum | strided | f64 | 100000 | 100000 | 51.5 us | 21.6 us | 55.3 us | 26.1 us | **generic** (2.38x) | compiled |
| sum | strided | f64 | 1000000 | 1000000 | 560 us | 299 us | 646 us | 305 us | **generic** (1.87x) | compiled |
| sum | strided | f64 | 10000000 | 10000000 | 8.92 ms | 7.57 ms | 9.40 ms | 7.53 ms | **generic** (1.18x) | compiled |
| dot | strided | f64 | 1000 | 1000 | 644 ns | 544 ns | 666 ns | 452 ns | **generic** (1.18x) | compiled |
| dot | strided | f64 | 10000 | 10000 | 5.58 us | 4.34 us | 5.58 us | 4.23 us | **generic** (1.29x) | compiled |
| dot | strided | f64 | 100000 | 100000 | 56.5 us | 49.7 us | 59.9 us | 51.6 us | **generic** (1.14x) | compiled |
| axpy | strided | f64 | 64 | 64 | 46.7 ns | 60.5 ns | 49.0 ns | 71.4 ns | generic | **compiled** (1.30x) |
| axpy | strided | f64 | 256 | 256 | 190 ns | 167 ns | 209 ns | 189 ns | **generic** (1.14x) | **generic** (1.14x) |
| axpy | strided | f64 | 1000000 | 1000000 | 1.32 ms | 1.14 ms | 1.18 ms | 1.29 ms | compiled | **generic** (1.16x) |
| axpySelf | strided | f64 | 64 | 64 | 45.1 ns | 61.1 ns | 49.0 ns | 54.7 ns | generic | **compiled** (1.35x) |
| axpySelf | strided | f64 | 1000 | 1000 | 638 ns | 538 ns | 571 ns | 596 ns | compiled | **generic** (1.18x) |
| axpySelf | strided | f64 | 1000000 | 1000000 | 1.32 ms | 1.18 ms | 1.18 ms | 1.32 ms | compiled | **generic** (1.12x) |
| scal | strided | f64 | 64 | 64 | 29.4 ns | 40.5 ns | 42.8 ns | 48.9 ns | **compiled** (1.38x) | **compiled** (1.38x) |
| scal | strided | f64 | 256 | 256 | 115 ns | 77.4 ns | 130 ns | 110 ns | **generic** (1.48x) | **generic** (1.48x) |
| scal | strided | f64 | 10000 | 10000 | 4.57 us | 2.77 us | 2.83 us | 3.72 us | compiled | **generic** (1.65x) |
| mul | strided | f64 | 256 | 256 | 180 ns | 140 ns | 172 ns | 144 ns | **generic** (1.29x) | compiled |
| mul | strided | f64 | 1000 | 1000 | 585 ns | 364 ns | 577 ns | 378 ns | **generic** (1.61x) | compiled |
| mul | strided | f64 | 10000 | 10000 | 6.18 us | 4.16 us | 6.20 us | 4.12 us | **generic** (1.49x) | compiled |
| gemv | strided | f64 | 288 | 82944 | 52.5 us | 47.4 us | 51.5 us | 45.8 us | **generic** (1.11x) | compiled |
| gemv | strided | f64 | 1000 | 1000000 | 594 us | 432 us | 447 us | 550 us | compiled | **generic** (1.38x) |
| gemvNew | strided | f64 | 1000 | 1000000 | 581 us | 432 us | 432 us | 565 us | compiled | **generic** (1.35x) |
| ger | strided | f64 | 16 | 256 | 222 ns | 189 ns | 217 ns | 266 ns | **generic** (1.18x) | **generic** (1.18x) |
| axpy | colmajor | f64 | 10000000 | 10000000 | 15.0 ms | 13.5 ms | 15.0 ms | 11.5 ms | **generic** (1.11x) | compiled |
| axpySelf | colmajor | f64 | 10000 | 10000 | 12.5 us | 10.5 us | 11.5 us | 11.8 us | **generic** (1.19x) | **generic** (1.19x) |
| axpySelf | colmajor | f64 | 100000 | 100000 | 110 us | 93.3 us | 114 us | 115 us | **generic** (1.18x) | **generic** (1.18x) |
| axpySelf | colmajor | f64 | 1000000 | 1000000 | 1.13 ms | 960 us | 1.15 ms | 1.19 ms | **generic** (1.17x) | **generic** (1.17x) |
| axpySelf | colmajor | f64 | 10000000 | 10000000 | 13.3 ms | 11.1 ms | 15.1 ms | 11.5 ms | **generic** (1.20x) | compiled |
| scal | colmajor | f64 | 100000 | 100000 | 73.1 us | 63.2 us | 73.0 us | 63.2 us | **generic** (1.16x) | compiled |
| scal | colmajor | f64 | 10000000 | 10000000 | 10.0 ms | 8.71 ms | 10.5 ms | 6.87 ms | **generic** (1.15x) | compiled |
| mul | colmajor | f64 | 1000 | 1000 | 776 ns | 1.88 us | 728 ns | 1.30 us | generic | **compiled** (2.42x) |
| mul | colmajor | f64 | 10000 | 10000 | 9.18 us | 10.2 us | 8.20 us | 9.97 us | generic | **compiled** (1.11x) |
| mul | colmajor | f64 | 100000 | 100000 | 85.3 us | 105 us | 102 us | 101 us | **compiled** (1.23x) | **compiled** (1.23x) |

## Against OpenBLAS (one thread)

`ours` is the tuned `auto` (the default `auto` where there is no tuned row); `ours / blas` above 1 means
OpenBLAS is faster. The largest two sizes of every operation, and `gemm` at every size.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| dot | contig | f32 | 1000000 | 141 us | 134 us | 1.05 |
| dot | contig | f32 | 10000000 | 3.27 ms | 3.13 ms | 1.04 |
| axpy | contig | f32 | 1000000 | 215 us | 213 us | 1.01 |
| axpy | contig | f32 | 10000000 | 3.21 ms | 3.65 ms | 0.88 |
| axpySelf | contig | f32 | 1000000 | 214 us | 212 us | 1.01 |
| axpySelf | contig | f32 | 10000000 | 3.26 ms | 3.71 ms | 0.88 |
| scal | contig | f32 | 1000000 | 167 us | 161 us | 1.04 |
| scal | contig | f32 | 10000000 | 1.76 ms | 2.06 ms | 0.85 |
| gemv | contig | f32 | 1000 | 91.0 us | 75.3 us | 1.21 |
| gemv | contig | f32 | 2000 | 416 us | 297 us | 1.40 |
| gemvNew | contig | f32 | 1000 | 89.7 us | 72.7 us | 1.23 |
| gemvNew | contig | f32 | 2000 | 429 us | 294 us | 1.46 |
| ger | contig | f32 | 1000 | 198 us | 186 us | 1.06 |
| ger | contig | f32 | 2000 | 769 us | 745 us | 1.03 |
| gemm | contig | f32 | 4 | 84.1 ns | 83.1 ns | 1.01 |
| gemm | contig | f32 | 16 | 2.16 us | 193 ns | 11.17 |
| gemm | contig | f32 | 64 | 11.5 us | 6.23 us | 1.85 |
| gemm | contig | f32 | 288 | 510 us | 581 us | 0.88 |
| gemm | contig | f32 | 1000 | 21.4 ms | 20.6 ms | 1.04 |
| gemm | contig | f32 | 2000 | 201 ms | 160 ms | 1.26 |
| gemmNew | contig | f32 | 4 | 341 ns | 68.0 ns | 5.01 |
| gemmNew | contig | f32 | 16 | 1.27 us | 183 ns | 6.93 |
| gemmNew | contig | f32 | 64 | 9.19 us | 6.04 us | 1.52 |
| gemmNew | contig | f32 | 288 | 604 us | 587 us | 1.03 |
| gemmNew | contig | f32 | 1000 | 26.4 ms | 19.9 ms | 1.33 |
| gemmNew | contig | f32 | 2000 | 170 ms | 164 ms | 1.04 |
| dot | strided | f32 | 1000000 | 518 us | 443 us | 1.17 |
| dot | strided | f32 | 10000000 | 6.83 ms | 7.80 ms | 0.88 |
| axpy | strided | f32 | 1000000 | 658 us | 497 us | 1.32 |
| axpy | strided | f32 | 10000000 | 7.73 ms | 8.47 ms | 0.91 |
| axpySelf | strided | f32 | 1000000 | 625 us | 499 us | 1.25 |
| axpySelf | strided | f32 | 10000000 | 7.97 ms | 8.49 ms | 0.94 |
| scal | strided | f32 | 1000000 | 428 us | 331 us | 1.29 |
| scal | strided | f32 | 10000000 | 6.12 ms | 5.98 ms | 1.02 |
| gemv | strided | f32 | 1000 | 630 us | 84.0 us | 7.50 |
| gemv | strided | f32 | 2000 | 2.49 ms | 338 us | 7.36 |
| gemvNew | strided | f32 | 1000 | 653 us | 82.8 us | 7.88 |
| gemvNew | strided | f32 | 2000 | 2.65 ms | 338 us | 7.85 |
| ger | strided | f32 | 1000 | 421 us | 209 us | 2.02 |
| ger | strided | f32 | 2000 | 1.63 ms | 871 us | 1.87 |
| gemm | strided | f32 | 4 | 88.2 ns | 74.4 ns | 1.18 |
| gemm | strided | f32 | 16 | 2.38 us | 187 ns | 12.72 |
| gemm | strided | f32 | 64 | 50.9 us | 6.72 us | 7.57 |
| gemm | strided | f32 | 288 | 1.41 ms | 637 us | 2.21 |
| gemm | strided | f32 | 1000 | 36.4 ms | 20.0 ms | 1.82 |
| gemm | strided | f32 | 2000 | 204 ms | 163 ms | 1.25 |
| gemmNew | strided | f32 | 4 | 370 ns | 60.9 ns | 6.07 |
| gemmNew | strided | f32 | 16 | 3.10 us | 179 ns | 17.37 |
| gemmNew | strided | f32 | 64 | 52.1 us | 7.08 us | 7.35 |
| gemmNew | strided | f32 | 288 | 1.24 ms | 605 us | 2.05 |
| gemmNew | strided | f32 | 1000 | 29.1 ms | 19.8 ms | 1.47 |
| gemmNew | strided | f32 | 2000 | 203 ms | 202 ms | 1.00 |
| dot | colmajor | f32 | 1000000 | 1.07 ms | 157 us | 6.80 |
| dot | colmajor | f32 | 10000000 | 10.8 ms | 3.35 ms | 3.22 |
| axpy | colmajor | f32 | 1000000 | 1.23 ms | 273 us | 4.49 |
| axpy | colmajor | f32 | 10000000 | 12.6 ms | 3.67 ms | 3.42 |
| axpySelf | colmajor | f32 | 1000000 | 1.25 ms | 263 us | 4.75 |
| axpySelf | colmajor | f32 | 10000000 | 12.5 ms | 3.46 ms | 3.62 |
| scal | colmajor | f32 | 1000000 | 649 us | 195 us | 3.33 |
| scal | colmajor | f32 | 10000000 | 6.25 ms | 1.89 ms | 3.30 |
| gemv | colmajor | f32 | 1000 | 777 us | 66.5 us | 11.68 |
| gemv | colmajor | f32 | 2000 | 3.12 ms | 287 us | 10.88 |
| gemvNew | colmajor | f32 | 1000 | 704 us | 68.6 us | 10.26 |
| gemvNew | colmajor | f32 | 2000 | 2.75 ms | 315 us | 8.72 |
| ger | colmajor | f32 | 1000 | 182 us | 174 us | 1.05 |
| ger | colmajor | f32 | 2000 | 790 us | 763 us | 1.03 |
| gemm | colmajor | f32 | 4 | 85.4 ns | 74.0 ns | 1.15 |
| gemm | colmajor | f32 | 16 | 2.09 us | 218 ns | 9.59 |
| gemm | colmajor | f32 | 64 | 42.3 us | 8.21 us | 5.16 |
| gemm | colmajor | f32 | 288 | 1.11 ms | 544 us | 2.04 |
| gemm | colmajor | f32 | 1000 | 29.5 ms | 20.7 ms | 1.43 |
| gemm | colmajor | f32 | 2000 | 217 ms | 206 ms | 1.05 |
| gemmNew | colmajor | f32 | 4 | 305 ns | 63.3 ns | 4.81 |
| gemmNew | colmajor | f32 | 16 | 2.43 us | 248 ns | 9.77 |
| gemmNew | colmajor | f32 | 64 | 39.4 us | 8.75 us | 4.51 |
| gemmNew | colmajor | f32 | 288 | 1.07 ms | 534 us | 2.01 |
| gemmNew | colmajor | f32 | 1000 | 28.2 ms | 20.6 ms | 1.36 |
| gemmNew | colmajor | f32 | 2000 | 258 ms | 175 ms | 1.47 |
| dot | contig | f64 | 1000000 | 276 us | 268 us | 1.03 |
| dot | contig | f64 | 10000000 | 6.69 ms | 6.90 ms | 0.97 |
| axpy | contig | f64 | 1000000 | 435 us | 446 us | 0.97 |
| axpy | contig | f64 | 10000000 | 6.70 ms | 7.88 ms | 0.85 |
| axpySelf | contig | f64 | 1000000 | 448 us | 451 us | 0.99 |
| axpySelf | contig | f64 | 10000000 | 6.77 ms | 7.86 ms | 0.86 |
| scal | contig | f64 | 1000000 | 337 us | 348 us | 0.97 |
| scal | contig | f64 | 10000000 | 4.19 ms | 4.82 ms | 0.87 |
| gemv | contig | f64 | 1000 | 165 us | 141 us | 1.17 |
| gemv | contig | f64 | 2000 | 1.18 ms | 1.17 ms | 1.01 |
| gemvNew | contig | f64 | 1000 | 164 us | 141 us | 1.16 |
| gemvNew | contig | f64 | 2000 | 1.20 ms | 1.17 ms | 1.02 |
| ger | contig | f64 | 1000 | 378 us | 366 us | 1.03 |
| ger | contig | f64 | 2000 | 1.65 ms | 1.63 ms | 1.02 |
| gemm | contig | f64 | 4 | 91.4 ns | 72.0 ns | 1.27 |
| gemm | contig | f64 | 16 | 1.87 us | 316 ns | 5.92 |
| gemm | contig | f64 | 64 | 15.1 us | 15.6 us | 0.97 |
| gemm | contig | f64 | 288 | 1.09 ms | 1.25 ms | 0.87 |
| gemm | contig | f64 | 1000 | 45.3 ms | 42.7 ms | 1.06 |
| gemm | contig | f64 | 2000 | 433 ms | 344 ms | 1.26 |
| gemmNew | contig | f64 | 4 | 309 ns | 59.6 ns | 5.19 |
| gemmNew | contig | f64 | 16 | 1.81 us | 300 ns | 6.03 |
| gemmNew | contig | f64 | 64 | 16.6 us | 15.7 us | 1.05 |
| gemmNew | contig | f64 | 288 | 1.29 ms | 1.19 ms | 1.09 |
| gemmNew | contig | f64 | 1000 | 49.5 ms | 41.9 ms | 1.18 |
| gemmNew | contig | f64 | 2000 | 425 ms | 335 ms | 1.27 |
| dot | strided | f64 | 1000000 | 951 us | 983 us | 0.97 |
| dot | strided | f64 | 10000000 | 12.1 ms | 14.1 ms | 0.86 |
| axpy | strided | f64 | 1000000 | 1.29 ms | 1.10 ms | 1.17 |
| axpy | strided | f64 | 10000000 | 13.5 ms | 15.7 ms | 0.86 |
| axpySelf | strided | f64 | 1000000 | 1.32 ms | 1.14 ms | 1.16 |
| axpySelf | strided | f64 | 10000000 | 13.7 ms | 15.9 ms | 0.86 |
| scal | strided | f64 | 1000000 | 782 us | 722 us | 1.08 |
| scal | strided | f64 | 10000000 | 9.81 ms | 10.1 ms | 0.97 |
| gemv | strided | f64 | 1000 | 550 us | 141 us | 3.89 |
| gemv | strided | f64 | 2000 | 2.35 ms | 1.21 ms | 1.94 |
| gemvNew | strided | f64 | 1000 | 565 us | 141 us | 4.01 |
| gemvNew | strided | f64 | 2000 | 2.39 ms | 1.30 ms | 1.83 |
| ger | strided | f64 | 1000 | 499 us | 381 us | 1.31 |
| ger | strided | f64 | 2000 | 2.55 ms | 1.77 ms | 1.44 |
| gemm | strided | f64 | 4 | 92.4 ns | 71.5 ns | 1.29 |
| gemm | strided | f64 | 16 | 2.58 us | 314 ns | 8.23 |
| gemm | strided | f64 | 64 | 58.2 us | 17.0 us | 3.41 |
| gemm | strided | f64 | 288 | 2.10 ms | 1.16 ms | 1.81 |
| gemm | strided | f64 | 1000 | 65.7 ms | 42.2 ms | 1.56 |
| gemm | strided | f64 | 2000 | 459 ms | 387 ms | 1.18 |
| gemmNew | strided | f64 | 4 | 330 ns | 59.6 ns | 5.54 |
| gemmNew | strided | f64 | 16 | 3.18 us | 297 ns | 10.72 |
| gemmNew | strided | f64 | 64 | 53.9 us | 16.7 us | 3.22 |
| gemmNew | strided | f64 | 288 | 1.82 ms | 1.08 ms | 1.69 |
| gemmNew | strided | f64 | 1000 | 52.6 ms | 42.0 ms | 1.25 |
| gemmNew | strided | f64 | 2000 | 461 ms | 420 ms | 1.10 |
| dot | colmajor | f64 | 1000000 | 1.08 ms | 351 us | 3.07 |
| dot | colmajor | f64 | 10000000 | 10.7 ms | 6.11 ms | 1.75 |
| axpy | colmajor | f64 | 1000000 | 1.24 ms | 572 us | 2.17 |
| axpy | colmajor | f64 | 10000000 | 11.5 ms | 6.86 ms | 1.67 |
| axpySelf | colmajor | f64 | 1000000 | 1.19 ms | 561 us | 2.12 |
| axpySelf | colmajor | f64 | 10000000 | 11.5 ms | 6.88 ms | 1.67 |
| scal | colmajor | f64 | 1000000 | 655 us | 394 us | 1.66 |
| scal | colmajor | f64 | 10000000 | 6.87 ms | 4.43 ms | 1.55 |
| gemv | colmajor | f64 | 1000 | 696 us | 139 us | 5.03 |
| gemv | colmajor | f64 | 2000 | 8.71 ms | 1.01 ms | 8.63 |
| gemvNew | colmajor | f64 | 1000 | 688 us | 145 us | 4.74 |
| gemvNew | colmajor | f64 | 2000 | 10.0 ms | 1.05 ms | 9.60 |
| ger | colmajor | f64 | 1000 | 370 us | 355 us | 1.04 |
| ger | colmajor | f64 | 2000 | 1.56 ms | 1.39 ms | 1.12 |
| gemm | colmajor | f64 | 4 | 86.8 ns | 72.0 ns | 1.20 |
| gemm | colmajor | f64 | 16 | 2.12 us | 432 ns | 4.90 |
| gemm | colmajor | f64 | 64 | 46.9 us | 17.8 us | 2.64 |
| gemm | colmajor | f64 | 288 | 1.75 ms | 1.14 ms | 1.55 |
| gemm | colmajor | f64 | 1000 | 57.6 ms | 47.9 ms | 1.20 |
| gemm | colmajor | f64 | 2000 | 505 ms | 389 ms | 1.30 |
| gemmNew | colmajor | f64 | 4 | 272 ns | 59.9 ns | 4.55 |
| gemmNew | colmajor | f64 | 16 | 2.40 us | 447 ns | 5.38 |
| gemmNew | colmajor | f64 | 64 | 44.8 us | 16.6 us | 2.70 |
| gemmNew | colmajor | f64 | 288 | 1.60 ms | 1.13 ms | 1.42 |
| gemmNew | colmajor | f64 | 1000 | 53.1 ms | 47.8 ms | 1.11 |
| gemmNew | colmajor | f64 | 2000 | 459 ms | 395 ms | 1.16 |

## Kernel problems (what no table fixes)

Found automatically; `Benchmarks/Tuning/README.md` says what each kind means for the kernels. `ours` is the
faster of `generic` and `compiled`.

### Far from OpenBLAS (ours more than 1.5 times its time)

For the vector operations of `colmajor` OpenBLAS runs the contiguous vector (to BLAS the shape `(n/4, 4)`
read column-major is the same entries in another order): the gap is what reading the layout costs.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| scal | contig | f32 | 10000 | 774 ns | 255 ns | 3.03 |
| gemv | contig | f32 | 288 | 10.1 us | 5.35 us | 1.89 |
| gemvNew | contig | f32 | 288 | 9.34 us | 5.19 us | 1.80 |
| gemm | contig | f32 | 64 | 11.3 us | 6.23 us | 1.82 |
| gemmNew | contig | f32 | 64 | 9.47 us | 6.04 us | 1.57 |
| dot | strided | f32 | 10000 | 5.38 us | 3.58 us | 1.51 |
| gemv | strided | f32 | 288 | 52.2 us | 5.22 us | 9.99 |
| gemv | strided | f32 | 1000 | 543 us | 84.0 us | 6.46 |
| gemv | strided | f32 | 2000 | 2.11 ms | 338 us | 6.25 |
| gemvNew | strided | f32 | 288 | 52.7 us | 5.05 us | 10.43 |
| gemvNew | strided | f32 | 1000 | 535 us | 82.8 us | 6.46 |
| gemvNew | strided | f32 | 2000 | 2.11 ms | 338 us | 6.24 |
| ger | strided | f32 | 288 | 38.7 us | 7.46 us | 5.19 |
| ger | strided | f32 | 1000 | 447 us | 209 us | 2.14 |
| ger | strided | f32 | 2000 | 1.50 ms | 871 us | 1.72 |
| gemm | strided | f32 | 64 | 52.8 us | 6.72 us | 7.85 |
| gemm | strided | f32 | 288 | 1.17 ms | 637 us | 1.84 |
| gemm | strided | f32 | 1000 | 30.0 ms | 20.0 ms | 1.50 |
| gemm | strided | f32 | 2000 | 253 ms | 163 ms | 1.55 |
| gemmNew | strided | f32 | 64 | 38.9 us | 7.08 us | 5.50 |
| gemmNew | strided | f32 | 288 | 1.12 ms | 605 us | 1.86 |
| dot | colmajor (BLAS: contiguous) | f32 | 10000 | 9.48 us | 753 ns | 12.58 |
| dot | colmajor (BLAS: contiguous) | f32 | 100000 | 95.2 us | 7.79 us | 12.22 |
| dot | colmajor (BLAS: contiguous) | f32 | 1000000 | 952 us | 157 us | 6.06 |
| dot | colmajor (BLAS: contiguous) | f32 | 10000000 | 13.1 ms | 3.35 ms | 3.93 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000 | 10.4 us | 1.06 us | 9.78 |
| axpy | colmajor (BLAS: contiguous) | f32 | 100000 | 97.8 us | 12.4 us | 7.91 |
| axpy | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.02 ms | 273 us | 3.73 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000000 | 10.3 ms | 3.67 ms | 2.80 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000 | 12.6 us | 833 ns | 15.07 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 100000 | 97.7 us | 10.0 us | 9.73 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.02 ms | 263 us | 3.89 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000000 | 10.5 ms | 3.46 ms | 3.02 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000 | 6.75 us | 322 ns | 20.96 |
| scal | colmajor (BLAS: contiguous) | f32 | 100000 | 60.8 us | 6.81 us | 8.94 |
| scal | colmajor (BLAS: contiguous) | f32 | 1000000 | 636 us | 195 us | 3.26 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000000 | 8.08 ms | 1.89 ms | 4.27 |
| gemv | colmajor | f32 | 288 | 52.7 us | 3.69 us | 14.28 |
| gemv | colmajor | f32 | 1000 | 649 us | 66.5 us | 9.76 |
| gemv | colmajor | f32 | 2000 | 7.17 ms | 287 us | 25.04 |
| gemvNew | colmajor | f32 | 288 | 51.4 us | 3.58 us | 14.36 |
| gemvNew | colmajor | f32 | 1000 | 629 us | 68.6 us | 9.17 |
| gemvNew | colmajor | f32 | 2000 | 7.64 ms | 315 us | 24.25 |
| gemm | colmajor | f32 | 64 | 60.2 us | 8.21 us | 7.33 |
| gemm | colmajor | f32 | 288 | 1.75 ms | 544 us | 3.21 |
| gemm | colmajor | f32 | 1000 | 37.0 ms | 20.7 ms | 1.79 |
| gemmNew | colmajor | f32 | 64 | 37.8 us | 8.75 us | 4.32 |
| gemmNew | colmajor | f32 | 288 | 1.26 ms | 534 us | 2.36 |
| gemv | strided | f64 | 288 | 47.4 us | 8.12 us | 5.84 |
| gemv | strided | f64 | 1000 | 432 us | 141 us | 3.06 |
| gemv | strided | f64 | 2000 | 2.20 ms | 1.21 ms | 1.81 |
| gemvNew | strided | f64 | 288 | 45.3 us | 7.70 us | 5.88 |
| gemvNew | strided | f64 | 1000 | 432 us | 141 us | 3.07 |
| gemvNew | strided | f64 | 2000 | 2.13 ms | 1.30 ms | 1.64 |
| ger | strided | f64 | 288 | 41.2 us | 13.7 us | 3.01 |
| gemm | strided | f64 | 64 | 52.3 us | 17.0 us | 3.07 |
| gemmNew | strided | f64 | 64 | 42.8 us | 16.7 us | 2.56 |
| dot | colmajor (BLAS: contiguous) | f64 | 10000 | 9.47 us | 1.49 us | 6.37 |
| dot | colmajor (BLAS: contiguous) | f64 | 100000 | 95.5 us | 23.6 us | 4.04 |
| dot | colmajor (BLAS: contiguous) | f64 | 1000000 | 965 us | 351 us | 2.75 |
| dot | colmajor (BLAS: contiguous) | f64 | 10000000 | 12.0 ms | 6.11 ms | 1.97 |
| axpy | colmajor (BLAS: contiguous) | f64 | 10000 | 10.3 us | 2.10 us | 4.88 |
| axpy | colmajor (BLAS: contiguous) | f64 | 100000 | 101 us | 42.5 us | 2.37 |
| axpy | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.04 ms | 572 us | 1.81 |
| axpy | colmajor (BLAS: contiguous) | f64 | 10000000 | 13.5 ms | 6.86 ms | 1.97 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000 | 10.5 us | 1.64 us | 6.38 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 100000 | 93.3 us | 41.0 us | 2.28 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 1000000 | 960 us | 561 us | 1.71 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000000 | 11.1 ms | 6.88 ms | 1.61 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000 | 6.70 us | 1.37 us | 4.90 |
| scal | colmajor (BLAS: contiguous) | f64 | 100000 | 63.2 us | 18.7 us | 3.39 |
| scal | colmajor (BLAS: contiguous) | f64 | 1000000 | 756 us | 394 us | 1.92 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000000 | 8.71 ms | 4.43 ms | 1.97 |
| gemv | colmajor | f64 | 288 | 64.5 us | 8.36 us | 7.71 |
| gemv | colmajor | f64 | 1000 | 730 us | 139 us | 5.27 |
| gemv | colmajor | f64 | 2000 | 8.82 ms | 1.01 ms | 8.74 |
| gemvNew | colmajor | f64 | 288 | 63.9 us | 8.40 us | 7.61 |
| gemvNew | colmajor | f64 | 1000 | 710 us | 145 us | 4.89 |
| gemvNew | colmajor | f64 | 2000 | 8.67 ms | 1.05 ms | 8.29 |
| gemm | colmajor | f64 | 64 | 73.5 us | 17.8 us | 4.14 |
| gemm | colmajor | f64 | 288 | 2.34 ms | 1.14 ms | 2.06 |
| gemmNew | colmajor | f64 | 64 | 43.1 us | 16.6 us | 2.60 |
| gemmNew | colmajor | f64 | 288 | 1.92 ms | 1.13 ms | 1.70 |

### Matrix products: GFLOP/s by size (a drop at the large sizes: no blocking for the caches)

`2 n^3 / time`; `gemm` with `beta`, `gemmNew` fresh. ours = the faster of the two implementations.

| op | layout | prec | n=4 | n=16 | n=64 | n=288 | n=1000 | n=2000 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gemm | contig | f32 | 1.6 | 3.4 | 46.4 | 73.0 | 67.7 | 91.7 |
| gemm (openblas) | contig | f32 | 1.5 | 42.5 | 84.2 | 82.2 | 97.1 | 100.2 |
| gemm | contig | f64 | 1.4 | 3.3 | 24.3 | 37.2 | 35.2 | 37.0 |
| gemm (openblas) | contig | f64 | 1.8 | 26.0 | 33.7 | 38.2 | 46.8 | 46.6 |
| gemm | strided | f32 | 1.6 | 3.2 | 9.9 | 40.9 | 66.6 | 63.3 |
| gemm (openblas) | strided | f32 | 1.7 | 43.7 | 78.0 | 75.0 | 100.0 | 97.9 |
| gemm | strided | f64 | 1.4 | 3.3 | 10.0 | 28.4 | 37.1 | 31.6 |
| gemm (openblas) | strided | f64 | 1.8 | 26.1 | 30.8 | 41.0 | 47.4 | 41.3 |
| gemm | colmajor | f32 | 1.5 | 4.0 | 8.7 | 27.4 | 54.1 | 74.1 |
| gemm (openblas) | colmajor | f32 | 1.7 | 37.5 | 63.9 | 87.8 | 96.8 | 77.5 |
| gemm | colmajor | f64 | 1.6 | 4.0 | 7.1 | 20.4 | 33.8 | 32.9 |
| gemm (openblas) | colmajor | f64 | 1.8 | 18.9 | 29.5 | 42.1 | 41.8 | 41.1 |
| gemmNew | contig | f32 | 0.4 | 6.7 | 55.4 | 77.0 | 88.0 | 97.4 |
| gemmNew (openblas) | contig | f32 | 1.9 | 44.7 | 86.8 | 81.5 | 100.5 | 97.5 |
| gemmNew | contig | f64 | 0.4 | 4.4 | 30.6 | 41.1 | 43.6 | 32.4 |
| gemmNew (openblas) | contig | f64 | 2.1 | 27.3 | 33.3 | 40.3 | 47.7 | 47.7 |
| gemmNew | strided | f32 | 0.4 | 2.9 | 13.5 | 42.5 | 72.0 | 71.1 |
| gemmNew (openblas) | strided | f32 | 2.1 | 45.8 | 74.1 | 79.0 | 100.9 | 79.1 |
| gemmNew | strided | f64 | 0.4 | 3.0 | 12.2 | 30.2 | 38.2 | 35.0 |
| gemmNew (openblas) | strided | f64 | 2.1 | 27.6 | 31.3 | 44.2 | 47.6 | 38.1 |
| gemmNew | colmajor | f32 | 0.4 | 3.8 | 13.9 | 37.9 | 71.3 | 65.6 |
| gemmNew (openblas) | colmajor | f32 | 2.0 | 33.0 | 60.0 | 89.5 | 96.9 | 91.3 |
| gemmNew | colmajor | f64 | 0.5 | 3.8 | 12.2 | 24.9 | 38.9 | 34.7 |
| gemmNew (openblas) | colmajor | f64 | 2.1 | 18.3 | 31.6 | 42.3 | 41.8 | 40.5 |

### The compiled kernel slower than the generic loop at a large size

A kernel that loses to NumLean's own loops where the work is large: a problem of the kernel or of its
launch (a gather, a walk by strides), not of a threshold.

| op | layout | prec | n | generic | compiled | compiled / generic |
|---|---|---|---:|---:|---:|---:|
| sum | colmajor | f32 | 10000 | 11.7 us | 40.2 us | 3.43 |
| sum | colmajor | f32 | 100000 | 92.4 us | 319 us | 3.45 |
| sum | colmajor | f32 | 1000000 | 925 us | 3.20 ms | 3.46 |
| sum | colmajor | f32 | 10000000 | 9.51 ms | 33.0 ms | 3.47 |
| dot | colmajor | f32 | 10000 | 9.48 us | 35.9 us | 3.79 |
| dot | colmajor | f32 | 100000 | 95.2 us | 346 us | 3.63 |
| dot | colmajor | f32 | 1000000 | 952 us | 3.56 ms | 3.74 |
| dot | colmajor | f32 | 10000000 | 13.1 ms | 47.9 ms | 3.65 |
| mul | colmajor | f32 | 10000 | 8.19 us | 10.3 us | 1.25 |
| mul | colmajor | f32 | 100000 | 76.1 us | 93.4 us | 1.23 |
| mul | colmajor | f32 | 1000000 | 1.04 ms | 1.18 ms | 1.13 |
| mul | colmajor | f32 | 10000000 | 11.6 ms | 13.5 ms | 1.17 |
| gemv | colmajor | f32 | 1000 | 649 us | 799 us | 1.23 |
| gemvNew | colmajor | f32 | 1000 | 629 us | 774 us | 1.23 |
| sum | colmajor | f64 | 10000 | 10.0 us | 34.1 us | 3.40 |
| sum | colmajor | f64 | 100000 | 92.5 us | 327 us | 3.54 |
| sum | colmajor | f64 | 1000000 | 926 us | 3.20 ms | 3.46 |
| sum | colmajor | f64 | 10000000 | 9.78 ms | 34.1 ms | 3.49 |
| dot | colmajor | f64 | 10000 | 9.47 us | 36.9 us | 3.90 |
| dot | colmajor | f64 | 100000 | 95.5 us | 355 us | 3.72 |
| dot | colmajor | f64 | 1000000 | 965 us | 4.04 ms | 4.19 |
| dot | colmajor | f64 | 10000000 | 12.0 ms | 38.5 ms | 3.20 |
| mul | colmajor | f64 | 10000 | 9.18 us | 10.2 us | 1.11 |
| mul | colmajor | f64 | 100000 | 85.3 us | 105 us | 1.23 |
| mul | colmajor | f64 | 1000000 | 1.14 ms | 1.30 ms | 1.14 |
| gemv | colmajor | f64 | 288 | 64.5 us | 72.1 us | 1.12 |

### Dispatch overhead at a large size

`auto` more than 25% slower than the implementation it chose where the call is large: the cost of the
dispatch (the class of the layouts, the look-up) should vanish there. `auto` is measured in another pass
than `generic` and `compiled`, so differences up to the run-to-run noise of the machine (10-20% on a laptop)
are not findings. Tuned table where measured.

| op | layout | prec | n | chosen | auto | auto / chosen |
|---|---|---|---:|---|---:|---:|
| axpySelf | contig | f32 | 100000 | compiled | 12.4 us | 1.26 |
| scal | strided | f32 | 10000 | compiled | 3.14 us | 1.34 |
| scal | strided | f32 | 100000 | compiled | 31.3 us | 1.27 |
| gemmNew | strided | f32 | 64 | compiled | 52.1 us | 1.34 |
| dot | colmajor | f32 | 10000 | generic | 12.3 us | 1.29 |
| gemm | strided | f64 | 288 | compiled | 2.10 ms | 1.25 |
| gemmNew | strided | f64 | 64 | compiled | 53.9 us | 1.26 |
| dot | colmajor | f64 | 10000 | generic | 12.6 us | 1.33 |

## Every row

| op | layout | prec | n | generic | compiled | auto (default) | auto (tuned) | openblas |
|---|---|---|---:|---:|---:|---:|---:|---:|
| sum | contig | f32 | 1 | 2.88 ns | 546 ns | 4.60 ns | 3.70 ns | - |
| sum | contig | f32 | 4 | 3.12 ns | 54.4 ns | 5.01 ns | 4.43 ns | - |
| sum | contig | f32 | 16 | 4.33 ns | 43.6 ns | 5.75 ns | 6.68 ns | - |
| sum | contig | f32 | 64 | 14.5 ns | 41.4 ns | 16.1 ns | 19.8 ns | - |
| sum | contig | f32 | 256 | 91.1 ns | 44.5 ns | 94.5 ns | 69.1 ns | - |
| sum | contig | f32 | 1000 | 462 ns | 65.8 ns | 75.7 ns | 102 ns | - |
| sum | contig | f32 | 10000 | 5.97 us | 431 ns | 458 ns | 508 ns | - |
| sum | contig | f32 | 100000 | 66.9 us | 5.35 us | 5.62 us | 5.43 us | - |
| sum | contig | f32 | 1000000 | 774 us | 86.3 us | 80.9 us | 73.2 us | - |
| sum | contig | f32 | 10000000 | 5.78 ms | 1.44 ms | 1.48 ms | 1.51 ms | - |
| dot | contig | f32 | 1 | 2.19 ns | 587 ns | 3.26 ns | 3.54 ns | 6.19 ns |
| dot | contig | f32 | 4 | 3.03 ns | 51.5 ns | 4.49 ns | 4.62 ns | 7.90 ns |
| dot | contig | f32 | 16 | 6.40 ns | 50.9 ns | 8.80 ns | 8.78 ns | 13.0 ns |
| dot | contig | f32 | 64 | 28.6 ns | 65.9 ns | 30.9 ns | 24.1 ns | 7.68 ns |
| dot | contig | f32 | 256 | 156 ns | 78.8 ns | 158 ns | 70.4 ns | 13.3 ns |
| dot | contig | f32 | 1000 | 539 ns | 115 ns | 120 ns | 126 ns | 53.4 ns |
| dot | contig | f32 | 10000 | 5.39 us | 908 ns | 920 ns | 947 ns | 824 ns |
| dot | contig | f32 | 100000 | 54.3 us | 8.44 us | 8.64 us | 8.96 us | 9.46 us |
| dot | contig | f32 | 1000000 | 574 us | 129 us | 129 us | 141 us | 134 us |
| dot | contig | f32 | 10000000 | 7.88 ms | 3.23 ms | 3.32 ms | 3.27 ms | 3.13 ms |
| axpy | contig | f32 | 1 | 2.43 ns | 610 ns | 4.08 ns | 5.57 ns | 7.10 ns |
| axpy | contig | f32 | 4 | 3.75 ns | 36.7 ns | 5.54 ns | 7.42 ns | 7.46 ns |
| axpy | contig | f32 | 16 | 13.4 ns | 46.6 ns | 17.8 ns | 18.7 ns | 11.1 ns |
| axpy | contig | f32 | 64 | 60.3 ns | 49.4 ns | 61.1 ns | 57.4 ns | 8.37 ns |
| axpy | contig | f32 | 256 | 192 ns | 65.9 ns | 69.2 ns | 68.5 ns | 15.8 ns |
| axpy | contig | f32 | 1000 | 587 ns | 107 ns | 114 ns | 114 ns | 83.0 ns |
| axpy | contig | f32 | 10000 | 5.62 us | 1.16 us | 1.17 us | 1.16 us | 1.03 us |
| axpy | contig | f32 | 100000 | 57.7 us | 11.2 us | 11.2 us | 11.2 us | 10.5 us |
| axpy | contig | f32 | 1000000 | 606 us | 217 us | 236 us | 215 us | 213 us |
| axpy | contig | f32 | 10000000 | 7.91 ms | 3.84 ms | 3.87 ms | 3.21 ms | 3.65 ms |
| axpySelf | contig | f32 | 1 | 3.14 ns | 581 ns | 4.82 ns | 6.06 ns | 7.08 ns |
| axpySelf | contig | f32 | 4 | 4.48 ns | 33.8 ns | 6.17 ns | 8.21 ns | 7.26 ns |
| axpySelf | contig | f32 | 16 | 11.2 ns | 34.3 ns | 13.2 ns | 17.3 ns | 10.9 ns |
| axpySelf | contig | f32 | 64 | 45.8 ns | 35.8 ns | 49.8 ns | 62.2 ns | 8.21 ns |
| axpySelf | contig | f32 | 256 | 168 ns | 55.4 ns | 69.4 ns | 88.0 ns | 17.1 ns |
| axpySelf | contig | f32 | 1000 | 731 ns | 118 ns | 115 ns | 129 ns | 52.6 ns |
| axpySelf | contig | f32 | 10000 | 7.13 us | 1.21 us | 1.18 us | 1.26 us | 836 ns |
| axpySelf | contig | f32 | 100000 | 59.2 us | 9.87 us | 9.87 us | 12.4 us | 10.7 us |
| axpySelf | contig | f32 | 1000000 | 598 us | 212 us | 212 us | 214 us | 212 us |
| axpySelf | contig | f32 | 10000000 | 6.65 ms | 3.16 ms | 3.13 ms | 3.26 ms | 3.71 ms |
| scal | contig | f32 | 1 | 3.06 ns | 496 ns | 3.45 ns | 4.40 ns | 8.39 ns |
| scal | contig | f32 | 4 | 4.07 ns | 23.7 ns | 4.38 ns | 5.74 ns | 10.00 ns |
| scal | contig | f32 | 16 | 8.81 ns | 24.0 ns | 14.4 ns | 16.9 ns | 7.91 ns |
| scal | contig | f32 | 64 | 41.7 ns | 23.3 ns | 42.9 ns | 37.0 ns | 9.72 ns |
| scal | contig | f32 | 256 | 125 ns | 31.8 ns | 43.6 ns | 43.5 ns | 14.2 ns |
| scal | contig | f32 | 1000 | 563 ns | 92.9 ns | 100 ns | 82.5 ns | 41.4 ns |
| scal | contig | f32 | 10000 | 5.60 us | 774 ns | 754 ns | 647 ns | 255 ns |
| scal | contig | f32 | 100000 | 46.9 us | 10.0 us | 9.98 us | 8.15 us | 8.33 us |
| scal | contig | f32 | 1000000 | 517 us | 168 us | 173 us | 167 us | 161 us |
| scal | contig | f32 | 10000000 | 4.96 ms | 1.77 ms | 1.87 ms | 1.76 ms | 2.06 ms |
| mul | contig | f32 | 1 | 2.93 ns | 683 ns | 3.82 ns | 3.45 ns | - |
| mul | contig | f32 | 4 | 3.96 ns | 44.9 ns | 6.20 ns | 5.26 ns | - |
| mul | contig | f32 | 16 | 12.6 ns | 46.5 ns | 15.5 ns | 12.1 ns | - |
| mul | contig | f32 | 64 | 41.1 ns | 40.1 ns | 41.4 ns | 47.6 ns | - |
| mul | contig | f32 | 256 | 161 ns | 56.9 ns | 63.6 ns | 65.2 ns | - |
| mul | contig | f32 | 1000 | 583 ns | 105 ns | 109 ns | 112 ns | - |
| mul | contig | f32 | 10000 | 5.92 us | 1.18 us | 1.17 us | 1.32 us | - |
| mul | contig | f32 | 100000 | 66.4 us | 13.1 us | 13.6 us | 14.1 us | - |
| mul | contig | f32 | 1000000 | 755 us | 274 us | 273 us | 273 us | - |
| mul | contig | f32 | 10000000 | 6.98 ms | 3.32 ms | 3.29 ms | 3.83 ms | - |
| gemv | contig | f32 | 4 | 20.2 ns | 1.30 us | 21.6 ns | 20.4 ns | 39.7 ns |
| gemv | contig | f32 | 16 | 126 ns | 1.27 us | 127 ns | 131 ns | 48.3 ns |
| gemv | contig | f32 | 64 | 1.86 us | 2.10 us | 1.91 us | 1.52 us | 210 ns |
| gemv | contig | f32 | 288 | 49.9 us | 10.1 us | 10.1 us | 8.11 us | 5.35 us |
| gemv | contig | f32 | 1000 | 605 us | 96.4 us | 96.6 us | 91.0 us | 75.3 us |
| gemv | contig | f32 | 2000 | 2.40 ms | 406 us | 406 us | 416 us | 297 us |
| gemvNew | contig | f32 | 4 | 54.2 ns | 670 ns | 59.4 ns | 58.9 ns | 39.5 ns |
| gemvNew | contig | f32 | 16 | 169 ns | 780 ns | 169 ns | 164 ns | 47.0 ns |
| gemvNew | contig | f32 | 64 | 1.83 us | 1.39 us | 1.91 us | 1.16 us | 209 ns |
| gemvNew | contig | f32 | 288 | 50.1 us | 9.34 us | 9.79 us | 7.51 us | 5.19 us |
| gemvNew | contig | f32 | 1000 | 588 us | 92.5 us | 92.5 us | 89.7 us | 72.7 us |
| gemvNew | contig | f32 | 2000 | 2.35 ms | 394 us | 400 us | 429 us | 294 us |
| ger | contig | f32 | 4 | 27.6 ns | 70.2 ns | 29.3 ns | 31.2 ns | 32.8 ns |
| ger | contig | f32 | 16 | 216 ns | 124 ns | 127 ns | 128 ns | 161 ns |
| ger | contig | f32 | 64 | 3.60 us | 392 ns | 403 ns | 402 ns | 402 ns |
| ger | contig | f32 | 288 | 64.7 us | 8.29 us | 8.27 us | 8.50 us | 8.79 us |
| ger | contig | f32 | 1000 | 695 us | 181 us | 180 us | 198 us | 186 us |
| ger | contig | f32 | 2000 | 2.51 ms | 710 us | 702 us | 769 us | 745 us |
| gemm | contig | f32 | 4 | 80.6 ns | 1.39 us | 85.1 ns | 84.1 ns | 83.1 ns |
| gemm | contig | f32 | 16 | 2.61 us | 2.38 us | 2.44 us | 2.16 us | 193 ns |
| gemm | contig | f32 | 64 | 123 us | 11.3 us | 11.5 us | 11.5 us | 6.23 us |
| gemm | contig | f32 | 288 | 14.3 ms | 654 us | 660 us | 510 us | 581 us |
| gemm | contig | f32 | 1000 | 625 ms | 29.5 ms | 27.1 ms | 21.4 ms | 20.6 ms |
| gemm | contig | f32 | 2000 | 15.7 s | 174 ms | 207 ms | 201 ms | 160 ms |
| gemmNew | contig | f32 | 4 | 293 ns | 616 ns | 323 ns | 341 ns | 68.0 ns |
| gemmNew | contig | f32 | 16 | 2.91 us | 1.23 us | 1.05 us | 1.27 us | 183 ns |
| gemmNew | contig | f32 | 64 | 128 us | 9.47 us | 9.54 us | 9.19 us | 6.04 us |
| gemmNew | contig | f32 | 288 | 14.5 ms | 621 us | 603 us | 604 us | 587 us |
| gemmNew | contig | f32 | 1000 | 703 ms | 22.7 ms | 22.4 ms | 26.4 ms | 19.9 ms |
| gemmNew | contig | f32 | 2000 | 15.3 s | 164 ms | 176 ms | 170 ms | 164 ms |
| sum | strided | f32 | 1 | 2.43 ns | 473 ns | 3.75 ns | 4.07 ns | - |
| sum | strided | f32 | 4 | 2.56 ns | 45.2 ns | 4.02 ns | 4.14 ns | - |
| sum | strided | f32 | 16 | 4.19 ns | 43.7 ns | 5.60 ns | 5.87 ns | - |
| sum | strided | f32 | 64 | 17.9 ns | 65.4 ns | 19.9 ns | 16.1 ns | - |
| sum | strided | f32 | 256 | 119 ns | 123 ns | 124 ns | 106 ns | - |
| sum | strided | f32 | 1000 | 557 ns | 289 ns | 512 ns | 283 ns | - |
| sum | strided | f32 | 10000 | 5.15 us | 2.42 us | 5.26 us | 2.50 us | - |
| sum | strided | f32 | 100000 | 51.5 us | 22.6 us | 51.5 us | 24.8 us | - |
| sum | strided | f32 | 1000000 | 543 us | 238 us | 543 us | 252 us | - |
| sum | strided | f32 | 10000000 | 7.65 ms | 4.48 ms | 7.65 ms | 4.43 ms | - |
| dot | strided | f32 | 1 | 2.68 ns | 666 ns | 3.66 ns | 4.78 ns | 8.12 ns |
| dot | strided | f32 | 4 | 3.06 ns | 52.8 ns | 4.51 ns | 6.26 ns | 7.96 ns |
| dot | strided | f32 | 16 | 6.39 ns | 55.5 ns | 8.39 ns | 11.7 ns | 10.3 ns |
| dot | strided | f32 | 64 | 23.7 ns | 77.1 ns | 24.8 ns | 28.9 ns | 25.5 ns |
| dot | strided | f32 | 256 | 144 ns | 204 ns | 152 ns | 147 ns | 87.3 ns |
| dot | strided | f32 | 1000 | 669 ns | 638 ns | 661 ns | 543 ns | 439 ns |
| dot | strided | f32 | 10000 | 6.28 us | 5.38 us | 5.74 us | 4.95 us | 3.58 us |
| dot | strided | f32 | 100000 | 55.9 us | 49.0 us | 55.9 us | 50.6 us | 40.8 us |
| dot | strided | f32 | 1000000 | 627 us | 542 us | 607 us | 518 us | 443 us |
| dot | strided | f32 | 10000000 | 8.20 ms | 7.53 ms | 8.76 ms | 6.83 ms | 7.80 ms |
| axpy | strided | f32 | 1 | 2.69 ns | 680 ns | 4.23 ns | 4.22 ns | 8.08 ns |
| axpy | strided | f32 | 4 | 3.76 ns | 38.8 ns | 5.46 ns | 5.95 ns | 8.10 ns |
| axpy | strided | f32 | 16 | 10.4 ns | 42.0 ns | 12.1 ns | 13.7 ns | 10.6 ns |
| axpy | strided | f32 | 64 | 38.3 ns | 69.2 ns | 40.1 ns | 50.2 ns | 24.8 ns |
| axpy | strided | f32 | 256 | 172 ns | 148 ns | 197 ns | 163 ns | 84.6 ns |
| axpy | strided | f32 | 1000 | 733 ns | 466 ns | 476 ns | 497 ns | 377 ns |
| axpy | strided | f32 | 10000 | 7.07 us | 4.86 us | 4.78 us | 5.48 us | 4.02 us |
| axpy | strided | f32 | 100000 | 64.0 us | 47.1 us | 47.1 us | 61.3 us | 43.1 us |
| axpy | strided | f32 | 1000000 | 648 us | 506 us | 507 us | 658 us | 497 us |
| axpy | strided | f32 | 10000000 | 8.84 ms | 8.37 ms | 8.65 ms | 7.73 ms | 8.47 ms |
| axpySelf | strided | f32 | 1 | 4.01 ns | 733 ns | 6.10 ns | 5.29 ns | 8.09 ns |
| axpySelf | strided | f32 | 4 | 5.78 ns | 46.1 ns | 8.21 ns | 6.53 ns | 7.85 ns |
| axpySelf | strided | f32 | 16 | 12.2 ns | 42.1 ns | 13.7 ns | 13.9 ns | 10.7 ns |
| axpySelf | strided | f32 | 64 | 45.3 ns | 62.6 ns | 50.0 ns | 49.2 ns | 24.3 ns |
| axpySelf | strided | f32 | 256 | 153 ns | 143 ns | 161 ns | 174 ns | 91.3 ns |
| axpySelf | strided | f32 | 1000 | 585 ns | 463 ns | 477 ns | 588 ns | 377 ns |
| axpySelf | strided | f32 | 10000 | 6.96 us | 5.31 us | 5.48 us | 5.47 us | 4.00 us |
| axpySelf | strided | f32 | 100000 | 76.2 us | 58.9 us | 58.6 us | 57.1 us | 42.7 us |
| axpySelf | strided | f32 | 1000000 | 690 us | 531 us | 515 us | 625 us | 499 us |
| axpySelf | strided | f32 | 10000000 | 8.34 ms | 7.88 ms | 7.82 ms | 7.97 ms | 8.49 ms |
| scal | strided | f32 | 1 | 2.93 ns | 488 ns | 3.46 ns | 3.35 ns | 7.95 ns |
| scal | strided | f32 | 4 | 3.22 ns | 29.8 ns | 5.31 ns | 4.62 ns | 9.73 ns |
| scal | strided | f32 | 16 | 10.9 ns | 32.8 ns | 13.1 ns | 10.6 ns | 10.5 ns |
| scal | strided | f32 | 64 | 34.4 ns | 45.3 ns | 32.9 ns | 48.7 ns | 17.7 ns |
| scal | strided | f32 | 256 | 117 ns | 82.5 ns | 124 ns | 102 ns | 69.6 ns |
| scal | strided | f32 | 1000 | 419 ns | 243 ns | 249 ns | 307 ns | 288 ns |
| scal | strided | f32 | 10000 | 4.28 us | 2.34 us | 2.35 us | 3.14 us | 2.45 us |
| scal | strided | f32 | 100000 | 43.7 us | 24.7 us | 26.0 us | 31.3 us | 25.4 us |
| scal | strided | f32 | 1000000 | 568 us | 404 us | 409 us | 428 us | 331 us |
| scal | strided | f32 | 10000000 | 7.45 ms | 5.54 ms | 5.75 ms | 6.12 ms | 5.98 ms |
| mul | strided | f32 | 1 | 2.94 ns | 646 ns | 3.38 ns | 4.77 ns | - |
| mul | strided | f32 | 4 | 3.20 ns | 37.8 ns | 4.95 ns | 6.70 ns | - |
| mul | strided | f32 | 16 | 10.0 ns | 44.4 ns | 13.3 ns | 13.7 ns | - |
| mul | strided | f32 | 64 | 47.0 ns | 75.1 ns | 51.3 ns | 55.7 ns | - |
| mul | strided | f32 | 256 | 203 ns | 173 ns | 198 ns | 150 ns | - |
| mul | strided | f32 | 1000 | 583 ns | 371 ns | 594 ns | 382 ns | - |
| mul | strided | f32 | 10000 | 5.59 us | 3.62 us | 5.61 us | 4.30 us | - |
| mul | strided | f32 | 100000 | 60.1 us | 42.3 us | 60.1 us | 48.1 us | - |
| mul | strided | f32 | 1000000 | 643 us | 474 us | 656 us | 509 us | - |
| mul | strided | f32 | 10000000 | 9.99 ms | 8.71 ms | 9.95 ms | 8.04 ms | - |
| gemv | strided | f32 | 4 | 27.0 ns | 1.27 us | 25.5 ns | 30.9 ns | 44.0 ns |
| gemv | strided | f32 | 16 | 135 ns | 1.39 us | 130 ns | 162 ns | 61.4 ns |
| gemv | strided | f32 | 64 | 1.76 us | 3.95 us | 1.86 us | 1.91 us | 240 ns |
| gemv | strided | f32 | 288 | 52.2 us | 54.3 us | 49.0 us | 52.4 us | 5.22 us |
| gemv | strided | f32 | 1000 | 649 us | 543 us | 537 us | 630 us | 84.0 us |
| gemv | strided | f32 | 2000 | 2.49 ms | 2.11 ms | 2.11 ms | 2.49 ms | 338 us |
| gemvNew | strided | f32 | 4 | 69.6 ns | 737 ns | 78.1 ns | 96.1 ns | 46.7 ns |
| gemvNew | strided | f32 | 16 | 174 ns | 841 ns | 172 ns | 230 ns | 60.4 ns |
| gemvNew | strided | f32 | 64 | 1.81 us | 3.42 us | 1.87 us | 1.98 us | 214 ns |
| gemvNew | strided | f32 | 288 | 52.7 us | 55.0 us | 50.7 us | 51.5 us | 5.05 us |
| gemvNew | strided | f32 | 1000 | 628 us | 535 us | 519 us | 653 us | 82.8 us |
| gemvNew | strided | f32 | 2000 | 2.47 ms | 2.11 ms | 2.05 ms | 2.65 ms | 338 us |
| ger | strided | f32 | 4 | 41.5 ns | 90.8 ns | 35.8 ns | 44.2 ns | 33.2 ns |
| ger | strided | f32 | 16 | 222 ns | 197 ns | 200 ns | 271 ns | 166 ns |
| ger | strided | f32 | 64 | 3.39 us | 1.91 us | 2.02 us | 2.19 us | 409 ns |
| ger | strided | f32 | 288 | 65.8 us | 38.7 us | 38.3 us | 39.5 us | 7.46 us |
| ger | strided | f32 | 1000 | 835 us | 447 us | 421 us | 421 us | 209 us |
| ger | strided | f32 | 2000 | 2.65 ms | 1.50 ms | 1.48 ms | 1.63 ms | 871 us |
| gemm | strided | f32 | 4 | 81.7 ns | 4.02 us | 85.6 ns | 88.2 ns | 74.4 ns |
| gemm | strided | f32 | 16 | 2.52 us | 6.96 us | 2.45 us | 2.38 us | 187 ns |
| gemm | strided | f32 | 64 | 120 us | 52.8 us | 52.8 us | 50.9 us | 6.72 us |
| gemm | strided | f32 | 288 | 15.6 ms | 1.17 ms | 1.17 ms | 1.41 ms | 637 us |
| gemm | strided | f32 | 1000 | 639 ms | 30.0 ms | 29.7 ms | 36.4 ms | 20.0 ms |
| gemm | strided | f32 | 2000 | 15.0 s | 253 ms | 209 ms | 204 ms | 163 ms |
| gemmNew | strided | f32 | 4 | 352 ns | 3.50 us | 333 ns | 370 ns | 60.9 ns |
| gemmNew | strided | f32 | 16 | 2.81 us | 5.76 us | 2.88 us | 3.10 us | 179 ns |
| gemmNew | strided | f32 | 64 | 98.0 us | 38.9 us | 37.8 us | 52.1 us | 7.08 us |
| gemmNew | strided | f32 | 288 | 14.9 ms | 1.12 ms | 1.11 ms | 1.24 ms | 605 us |
| gemmNew | strided | f32 | 1000 | 640 ms | 27.8 ms | 28.5 ms | 29.1 ms | 19.8 ms |
| gemmNew | strided | f32 | 2000 | 16.9 s | 225 ms | 270 ms | 203 ms | 202 ms |
| sum | colmajor | f32 | 1 | 5.96 ns | 637 ns | 7.27 ns | 8.65 ns | - |
| sum | colmajor | f32 | 4 | 4.88 ns | 798 ns | 7.15 ns | 8.69 ns | - |
| sum | colmajor | f32 | 16 | 14.0 ns | 1.15 us | 16.3 ns | 20.8 ns | - |
| sum | colmajor | f32 | 64 | 49.8 ns | 1.31 us | 54.0 ns | 70.1 ns | - |
| sum | colmajor | f32 | 256 | 223 ns | 1.90 us | 261 ns | 275 ns | - |
| sum | colmajor | f32 | 1000 | 1.15 us | 5.33 us | 1.16 us | 998 ns | - |
| sum | colmajor | f32 | 10000 | 11.7 us | 40.2 us | 10.4 us | 9.49 us | - |
| sum | colmajor | f32 | 100000 | 92.4 us | 319 us | 94.4 us | 90.8 us | - |
| sum | colmajor | f32 | 1000000 | 925 us | 3.20 ms | 902 us | 902 us | - |
| sum | colmajor | f32 | 10000000 | 9.51 ms | 33.0 ms | 9.53 ms | 9.26 ms | - |
| dot | colmajor | f32 | 1 | 5.66 ns | 729 ns | 7.75 ns | 8.39 ns | 5.18 ns |
| dot | colmajor | f32 | 4 | 6.48 ns | 1.05 us | 8.66 ns | 10.6 ns | 6.51 ns |
| dot | colmajor | f32 | 16 | 15.4 ns | 1.63 us | 19.6 ns | 21.9 ns | 13.0 ns |
| dot | colmajor | f32 | 64 | 74.1 ns | 2.24 us | 77.3 ns | 77.7 ns | 9.01 ns |
| dot | colmajor | f32 | 256 | 321 ns | 3.19 us | 293 ns | 330 ns | 21.0 ns |
| dot | colmajor | f32 | 1000 | 1.01 us | 5.32 us | 983 ns | 1.26 us | 54.6 ns |
| dot | colmajor | f32 | 10000 | 9.48 us | 35.9 us | 9.49 us | 12.3 us | 753 ns |
| dot | colmajor | f32 | 100000 | 95.2 us | 346 us | 93.1 us | 117 us | 7.79 us |
| dot | colmajor | f32 | 1000000 | 952 us | 3.56 ms | 952 us | 1.07 ms | 157 us |
| dot | colmajor | f32 | 10000000 | 13.1 ms | 47.9 ms | 13.1 ms | 10.8 ms | 3.35 ms |
| axpy | colmajor | f32 | 1 | 4.89 ns | 596 ns | 6.68 ns | 6.51 ns | 5.99 ns |
| axpy | colmajor | f32 | 4 | 6.13 ns | 718 ns | 10.2 ns | 10.3 ns | 6.64 ns |
| axpy | colmajor | f32 | 16 | 23.3 ns | 966 ns | 25.7 ns | 25.8 ns | 11.0 ns |
| axpy | colmajor | f32 | 64 | 76.8 ns | 1.06 us | 79.2 ns | 91.5 ns | 10.2 ns |
| axpy | colmajor | f32 | 256 | 324 ns | 1.59 us | 343 ns | 288 ns | 24.0 ns |
| axpy | colmajor | f32 | 1000 | 1.22 us | 2.47 us | 1.26 us | 1.24 us | 71.4 ns |
| axpy | colmajor | f32 | 10000 | 10.4 us | 11.2 us | 10.3 us | 12.0 us | 1.06 us |
| axpy | colmajor | f32 | 100000 | 98.9 us | 97.8 us | 96.3 us | 118 us | 12.4 us |
| axpy | colmajor | f32 | 1000000 | 1.09 ms | 1.02 ms | 1.07 ms | 1.23 ms | 273 us |
| axpy | colmajor | f32 | 10000000 | 11.0 ms | 10.3 ms | 12.1 ms | 12.6 ms | 3.67 ms |
| axpySelf | colmajor | f32 | 1 | 6.96 ns | 579 ns | 8.85 ns | 8.89 ns | 5.81 ns |
| axpySelf | colmajor | f32 | 4 | 7.29 ns | 664 ns | 11.6 ns | 12.7 ns | 6.70 ns |
| axpySelf | colmajor | f32 | 16 | 25.1 ns | 936 ns | 26.5 ns | 27.6 ns | 11.0 ns |
| axpySelf | colmajor | f32 | 64 | 77.1 ns | 999 ns | 84.7 ns | 99.9 ns | 10.5 ns |
| axpySelf | colmajor | f32 | 256 | 278 ns | 1.31 us | 357 ns | 302 ns | 20.8 ns |
| axpySelf | colmajor | f32 | 1000 | 1.31 us | 2.38 us | 1.33 us | 1.14 us | 52.4 ns |
| axpySelf | colmajor | f32 | 10000 | 13.9 us | 12.6 us | 12.2 us | 12.5 us | 833 ns |
| axpySelf | colmajor | f32 | 100000 | 109 us | 97.7 us | 105 us | 122 us | 10.0 us |
| axpySelf | colmajor | f32 | 1000000 | 1.13 ms | 1.02 ms | 1.10 ms | 1.25 ms | 263 us |
| axpySelf | colmajor | f32 | 10000000 | 11.9 ms | 10.5 ms | 11.1 ms | 12.5 ms | 3.46 ms |
| scal | colmajor | f32 | 1 | 4.54 ns | 436 ns | 6.39 ns | 7.04 ns | 6.99 ns |
| scal | colmajor | f32 | 4 | 5.52 ns | 558 ns | 11.3 ns | 12.0 ns | 9.52 ns |
| scal | colmajor | f32 | 16 | 24.7 ns | 732 ns | 32.6 ns | 28.2 ns | 8.09 ns |
| scal | colmajor | f32 | 64 | 84.0 ns | 947 ns | 83.0 ns | 80.0 ns | 11.5 ns |
| scal | colmajor | f32 | 256 | 253 ns | 1.15 us | 294 ns | 202 ns | 16.0 ns |
| scal | colmajor | f32 | 1000 | 756 ns | 1.43 us | 760 ns | 769 ns | 38.5 ns |
| scal | colmajor | f32 | 10000 | 7.83 us | 6.75 us | 6.99 us | 6.92 us | 322 ns |
| scal | colmajor | f32 | 100000 | 72.2 us | 60.8 us | 73.2 us | 62.0 us | 6.81 us |
| scal | colmajor | f32 | 1000000 | 738 us | 636 us | 708 us | 649 us | 195 us |
| scal | colmajor | f32 | 10000000 | 8.88 ms | 8.08 ms | 9.44 ms | 6.25 ms | 1.89 ms |
| mul | colmajor | f32 | 1 | 4.29 ns | 573 ns | 6.03 ns | 7.63 ns | - |
| mul | colmajor | f32 | 4 | 5.43 ns | 706 ns | 13.2 ns | 14.3 ns | - |
| mul | colmajor | f32 | 16 | 33.9 ns | 1.23 us | 33.2 ns | 31.7 ns | - |
| mul | colmajor | f32 | 64 | 81.7 ns | 1.33 us | 90.8 ns | 102 ns | - |
| mul | colmajor | f32 | 256 | 214 ns | 1.23 us | 223 ns | 390 ns | - |
| mul | colmajor | f32 | 1000 | 742 ns | 1.87 us | 747 ns | 1.08 us | - |
| mul | colmajor | f32 | 10000 | 8.19 us | 10.3 us | 8.25 us | 10.7 us | - |
| mul | colmajor | f32 | 100000 | 76.1 us | 93.4 us | 76.9 us | 93.6 us | - |
| mul | colmajor | f32 | 1000000 | 1.04 ms | 1.18 ms | 1.10 ms | 987 us | - |
| mul | colmajor | f32 | 10000000 | 11.6 ms | 13.5 ms | 11.7 ms | 9.19 ms | - |
| gemv | colmajor | f32 | 4 | 20.2 ns | 1.28 us | 21.6 ns | 23.4 ns | 29.7 ns |
| gemv | colmajor | f32 | 16 | 128 ns | 1.41 us | 134 ns | 135 ns | 34.8 ns |
| gemv | colmajor | f32 | 64 | 1.86 us | 4.19 us | 1.90 us | 1.57 us | 211 ns |
| gemv | colmajor | f32 | 288 | 52.7 us | 54.6 us | 52.0 us | 40.6 us | 3.69 us |
| gemv | colmajor | f32 | 1000 | 649 us | 799 us | 801 us | 777 us | 66.5 us |
| gemv | colmajor | f32 | 2000 | 7.57 ms | 7.17 ms | 7.20 ms | 3.12 ms | 287 us |
| gemvNew | colmajor | f32 | 4 | 57.1 ns | 704 ns | 60.9 ns | 69.8 ns | 28.0 ns |
| gemvNew | colmajor | f32 | 16 | 169 ns | 825 ns | 186 ns | 182 ns | 35.0 ns |
| gemvNew | colmajor | f32 | 64 | 1.92 us | 3.65 us | 1.92 us | 1.61 us | 204 ns |
| gemvNew | colmajor | f32 | 288 | 51.4 us | 56.5 us | 49.4 us | 40.8 us | 3.58 us |
| gemvNew | colmajor | f32 | 1000 | 629 us | 774 us | 775 us | 704 us | 68.6 us |
| gemvNew | colmajor | f32 | 2000 | 8.24 ms | 7.64 ms | 7.42 ms | 2.75 ms | 315 us |
| ger | colmajor | f32 | 4 | 44.6 ns | 69.5 ns | 25.8 ns | 32.6 ns | 27.2 ns |
| ger | colmajor | f32 | 16 | 289 ns | 138 ns | 161 ns | 142 ns | 169 ns |
| ger | colmajor | f32 | 64 | 3.70 us | 420 ns | 434 ns | 461 ns | 478 ns |
| ger | colmajor | f32 | 288 | 74.0 us | 8.52 us | 7.89 us | 8.85 us | 7.25 us |
| ger | colmajor | f32 | 1000 | 1.65 ms | 178 us | 176 us | 182 us | 174 us |
| ger | colmajor | f32 | 2000 | 8.63 ms | 740 us | 739 us | 790 us | 763 us |
| gemm | colmajor | f32 | 4 | 85.2 ns | 3.76 us | 81.9 ns | 85.4 ns | 74.0 ns |
| gemm | colmajor | f32 | 16 | 2.07 us | 6.49 us | 1.97 us | 2.09 us | 218 ns |
| gemm | colmajor | f32 | 64 | 120 us | 60.2 us | 60.3 us | 42.3 us | 8.21 us |
| gemm | colmajor | f32 | 288 | 15.3 ms | 1.75 ms | 1.48 ms | 1.11 ms | 544 us |
| gemm | colmajor | f32 | 1000 | 584 ms | 37.0 ms | 39.6 ms | 29.5 ms | 20.7 ms |
| gemm | colmajor | f32 | 2000 | 6.08 s | 216 ms | 213 ms | 217 ms | 206 ms |
| gemmNew | colmajor | f32 | 4 | 289 ns | 2.85 us | 263 ns | 305 ns | 63.3 ns |
| gemmNew | colmajor | f32 | 16 | 2.18 us | 4.51 us | 2.17 us | 2.43 us | 248 ns |
| gemmNew | colmajor | f32 | 64 | 92.2 us | 37.8 us | 36.8 us | 39.4 us | 8.75 us |
| gemmNew | colmajor | f32 | 288 | 12.7 ms | 1.26 ms | 1.30 ms | 1.07 ms | 534 us |
| gemmNew | colmajor | f32 | 1000 | 570 ms | 28.0 ms | 28.0 ms | 28.2 ms | 20.6 ms |
| gemmNew | colmajor | f32 | 2000 | 5.35 s | 244 ms | 207 ms | 258 ms | 175 ms |
| sum | contig | f64 | 1 | 2.88 ns | 544 ns | 4.19 ns | 3.47 ns | - |
| sum | contig | f64 | 4 | 2.92 ns | 46.6 ns | 4.39 ns | 4.57 ns | - |
| sum | contig | f64 | 16 | 4.20 ns | 42.0 ns | 5.56 ns | 6.88 ns | - |
| sum | contig | f64 | 64 | 14.3 ns | 42.7 ns | 15.3 ns | 19.3 ns | - |
| sum | contig | f64 | 256 | 87.9 ns | 49.6 ns | 93.3 ns | 78.8 ns | - |
| sum | contig | f64 | 1000 | 474 ns | 81.9 ns | 92.2 ns | 122 ns | - |
| sum | contig | f64 | 10000 | 6.65 us | 1.11 us | 1.15 us | 1.20 us | - |
| sum | contig | f64 | 100000 | 69.4 us | 10.9 us | 11.7 us | 10.2 us | - |
| sum | contig | f64 | 1000000 | 609 us | 149 us | 144 us | 147 us | - |
| sum | contig | f64 | 10000000 | 6.53 ms | 3.39 ms | 3.38 ms | 3.41 ms | - |
| dot | contig | f64 | 1 | 2.24 ns | 585 ns | 3.20 ns | 3.35 ns | 7.28 ns |
| dot | contig | f64 | 4 | 2.94 ns | 51.3 ns | 4.39 ns | 4.46 ns | 6.86 ns |
| dot | contig | f64 | 16 | 6.59 ns | 57.9 ns | 10.3 ns | 8.35 ns | 7.72 ns |
| dot | contig | f64 | 64 | 28.5 ns | 71.5 ns | 30.1 ns | 23.5 ns | 10.0 ns |
| dot | contig | f64 | 256 | 139 ns | 80.5 ns | 129 ns | 81.6 ns | 27.2 ns |
| dot | contig | f64 | 1000 | 522 ns | 135 ns | 145 ns | 151 ns | 107 ns |
| dot | contig | f64 | 10000 | 5.42 us | 1.61 us | 1.63 us | 1.72 us | 1.50 us |
| dot | contig | f64 | 100000 | 55.9 us | 21.0 us | 22.8 us | 21.8 us | 22.1 us |
| dot | contig | f64 | 1000000 | 615 us | 252 us | 290 us | 276 us | 268 us |
| dot | contig | f64 | 10000000 | 9.25 ms | 6.39 ms | 6.03 ms | 6.69 ms | 6.90 ms |
| axpy | contig | f64 | 1 | 2.30 ns | 596 ns | 3.92 ns | 5.19 ns | 6.71 ns |
| axpy | contig | f64 | 4 | 3.75 ns | 36.5 ns | 5.72 ns | 7.39 ns | 6.31 ns |
| axpy | contig | f64 | 16 | 13.1 ns | 46.5 ns | 18.9 ns | 19.6 ns | 7.00 ns |
| axpy | contig | f64 | 64 | 47.7 ns | 55.4 ns | 63.2 ns | 57.2 ns | 10.3 ns |
| axpy | contig | f64 | 256 | 163 ns | 74.2 ns | 80.1 ns | 82.7 ns | 38.0 ns |
| axpy | contig | f64 | 1000 | 574 ns | 167 ns | 174 ns | 179 ns | 166 ns |
| axpy | contig | f64 | 10000 | 5.87 us | 2.27 us | 2.28 us | 2.27 us | 1.96 us |
| axpy | contig | f64 | 100000 | 61.9 us | 38.8 us | 38.6 us | 41.4 us | 36.6 us |
| axpy | contig | f64 | 1000000 | 738 us | 536 us | 551 us | 435 us | 446 us |
| axpy | contig | f64 | 10000000 | 10.6 ms | 7.46 ms | 7.06 ms | 6.70 ms | 7.88 ms |
| axpySelf | contig | f64 | 1 | 2.87 ns | 530 ns | 4.53 ns | 6.07 ns | 6.65 ns |
| axpySelf | contig | f64 | 4 | 4.42 ns | 33.7 ns | 6.17 ns | 7.96 ns | 6.48 ns |
| axpySelf | contig | f64 | 16 | 12.9 ns | 34.0 ns | 13.3 ns | 17.3 ns | 7.02 ns |
| axpySelf | contig | f64 | 64 | 45.2 ns | 40.8 ns | 51.9 ns | 70.0 ns | 10.4 ns |
| axpySelf | contig | f64 | 256 | 191 ns | 91.2 ns | 98.9 ns | 111 ns | 28.7 ns |
| axpySelf | contig | f64 | 1000 | 735 ns | 169 ns | 194 ns | 201 ns | 87.2 ns |
| axpySelf | contig | f64 | 10000 | 6.32 us | 2.13 us | 2.09 us | 2.40 us | 2.05 us |
| axpySelf | contig | f64 | 100000 | 59.9 us | 38.4 us | 38.4 us | 38.0 us | 36.6 us |
| axpySelf | contig | f64 | 1000000 | 661 us | 441 us | 450 us | 448 us | 451 us |
| axpySelf | contig | f64 | 10000000 | 9.41 ms | 7.62 ms | 7.70 ms | 6.77 ms | 7.86 ms |
| scal | contig | f64 | 1 | 2.81 ns | 467 ns | 3.25 ns | 4.25 ns | 7.55 ns |
| scal | contig | f64 | 4 | 2.88 ns | 23.7 ns | 4.51 ns | 5.47 ns | 7.31 ns |
| scal | contig | f64 | 16 | 8.88 ns | 23.1 ns | 9.76 ns | 11.0 ns | 8.16 ns |
| scal | contig | f64 | 64 | 27.7 ns | 25.3 ns | 30.8 ns | 38.6 ns | 10.2 ns |
| scal | contig | f64 | 256 | 135 ns | 57.0 ns | 67.8 ns | 58.3 ns | 21.4 ns |
| scal | contig | f64 | 1000 | 552 ns | 168 ns | 196 ns | 150 ns | 61.1 ns |
| scal | contig | f64 | 10000 | 5.06 us | 1.80 us | 1.75 us | 1.65 us | 1.40 us |
| scal | contig | f64 | 100000 | 43.2 us | 16.2 us | 16.2 us | 16.3 us | 17.4 us |
| scal | contig | f64 | 1000000 | 465 us | 356 us | 348 us | 337 us | 348 us |
| scal | contig | f64 | 10000000 | 6.86 ms | 4.29 ms | 4.30 ms | 4.19 ms | 4.82 ms |
| mul | contig | f64 | 1 | 3.04 ns | 707 ns | 3.82 ns | 3.45 ns | - |
| mul | contig | f64 | 4 | 3.81 ns | 45.9 ns | 6.19 ns | 5.10 ns | - |
| mul | contig | f64 | 16 | 15.2 ns | 42.9 ns | 16.4 ns | 15.1 ns | - |
| mul | contig | f64 | 64 | 50.3 ns | 45.1 ns | 50.3 ns | 53.2 ns | - |
| mul | contig | f64 | 256 | 159 ns | 70.8 ns | 77.5 ns | 82.0 ns | - |
| mul | contig | f64 | 1000 | 586 ns | 176 ns | 182 ns | 186 ns | - |
| mul | contig | f64 | 10000 | 5.79 us | 2.34 us | 2.48 us | 2.67 us | - |
| mul | contig | f64 | 100000 | 73.1 us | 47.2 us | 46.9 us | 50.9 us | - |
| mul | contig | f64 | 1000000 | 805 us | 591 us | 547 us | 552 us | - |
| mul | contig | f64 | 10000000 | 8.50 ms | 6.67 ms | 6.75 ms | 8.10 ms | - |
| gemv | contig | f64 | 4 | 19.7 ns | 1.22 us | 20.9 ns | 20.9 ns | 38.4 ns |
| gemv | contig | f64 | 16 | 128 ns | 1.42 us | 150 ns | 132 ns | 63.0 ns |
| gemv | contig | f64 | 64 | 1.89 us | 2.42 us | 1.92 us | 1.53 us | 337 ns |
| gemv | contig | f64 | 288 | 56.2 us | 15.9 us | 15.1 us | 12.8 us | 11.0 us |
| gemv | contig | f64 | 1000 | 571 us | 165 us | 170 us | 165 us | 141 us |
| gemv | contig | f64 | 2000 | 2.59 ms | 1.11 ms | 1.13 ms | 1.18 ms | 1.17 ms |
| gemvNew | contig | f64 | 4 | 52.2 ns | 663 ns | 57.0 ns | 55.3 ns | 37.7 ns |
| gemvNew | contig | f64 | 16 | 177 ns | 871 ns | 207 ns | 163 ns | 63.0 ns |
| gemvNew | contig | f64 | 64 | 1.99 us | 1.82 us | 1.97 us | 1.42 us | 364 ns |
| gemvNew | contig | f64 | 288 | 50.3 us | 14.8 us | 14.1 us | 12.3 us | 10.8 us |
| gemvNew | contig | f64 | 1000 | 570 us | 162 us | 168 us | 164 us | 141 us |
| gemvNew | contig | f64 | 2000 | 2.59 ms | 1.10 ms | 1.11 ms | 1.20 ms | 1.17 ms |
| ger | contig | f64 | 4 | 27.2 ns | 68.8 ns | 28.6 ns | 31.4 ns | 25.2 ns |
| ger | contig | f64 | 16 | 212 ns | 113 ns | 120 ns | 116 ns | 79.3 ns |
| ger | contig | f64 | 64 | 3.72 us | 702 ns | 704 ns | 731 ns | 780 ns |
| ger | contig | f64 | 288 | 68.2 us | 16.7 us | 15.9 us | 18.1 us | 20.1 us |
| ger | contig | f64 | 1000 | 633 us | 348 us | 348 us | 378 us | 366 us |
| ger | contig | f64 | 2000 | 2.89 ms | 1.35 ms | 1.38 ms | 1.65 ms | 1.63 ms |
| gemm | contig | f64 | 4 | 91.8 ns | 1.55 us | 101 ns | 91.4 ns | 72.0 ns |
| gemm | contig | f64 | 16 | 2.53 us | 2.47 us | 2.53 us | 1.87 us | 316 ns |
| gemm | contig | f64 | 64 | 129 us | 21.6 us | 20.6 us | 15.1 us | 15.6 us |
| gemm | contig | f64 | 288 | 17.4 ms | 1.29 ms | 1.29 ms | 1.09 ms | 1.25 ms |
| gemm | contig | f64 | 1000 | 736 ms | 56.8 ms | 54.1 ms | 45.3 ms | 42.7 ms |
| gemm | contig | f64 | 2000 | 22.0 s | 432 ms | 433 ms | 433 ms | 344 ms |
| gemmNew | contig | f64 | 4 | 306 ns | 653 ns | 312 ns | 309 ns | 59.6 ns |
| gemmNew | contig | f64 | 16 | 3.11 us | 1.85 us | 1.21 us | 1.81 us | 300 ns |
| gemmNew | contig | f64 | 64 | 133 us | 17.1 us | 16.0 us | 16.6 us | 15.7 us |
| gemmNew | contig | f64 | 288 | 17.8 ms | 1.16 ms | 1.17 ms | 1.29 ms | 1.19 ms |
| gemmNew | contig | f64 | 1000 | 699 ms | 45.8 ms | 46.9 ms | 49.5 ms | 41.9 ms |
| gemmNew | contig | f64 | 2000 | 19.0 s | 494 ms | 423 ms | 425 ms | 335 ms |
| sum | strided | f64 | 1 | 2.36 ns | 455 ns | 3.52 ns | 3.70 ns | - |
| sum | strided | f64 | 4 | 2.51 ns | 42.4 ns | 3.93 ns | 4.17 ns | - |
| sum | strided | f64 | 16 | 4.40 ns | 50.8 ns | 6.76 ns | 5.79 ns | - |
| sum | strided | f64 | 64 | 17.9 ns | 67.7 ns | 20.0 ns | 15.5 ns | - |
| sum | strided | f64 | 256 | 122 ns | 119 ns | 114 ns | 94.6 ns | - |
| sum | strided | f64 | 1000 | 487 ns | 234 ns | 496 ns | 255 ns | - |
| sum | strided | f64 | 10000 | 5.25 us | 2.04 us | 5.26 us | 2.16 us | - |
| sum | strided | f64 | 100000 | 51.5 us | 21.6 us | 55.3 us | 26.1 us | - |
| sum | strided | f64 | 1000000 | 560 us | 299 us | 646 us | 305 us | - |
| sum | strided | f64 | 10000000 | 8.92 ms | 7.57 ms | 9.40 ms | 7.53 ms | - |
| dot | strided | f64 | 1 | 2.36 ns | 621 ns | 3.41 ns | 4.67 ns | 8.91 ns |
| dot | strided | f64 | 4 | 2.95 ns | 52.0 ns | 4.30 ns | 5.99 ns | 7.61 ns |
| dot | strided | f64 | 16 | 6.32 ns | 56.8 ns | 8.18 ns | 10.8 ns | 10.3 ns |
| dot | strided | f64 | 64 | 22.8 ns | 79.5 ns | 25.3 ns | 27.2 ns | 23.6 ns |
| dot | strided | f64 | 256 | 146 ns | 186 ns | 156 ns | 137 ns | 92.5 ns |
| dot | strided | f64 | 1000 | 644 ns | 544 ns | 666 ns | 452 ns | 378 ns |
| dot | strided | f64 | 10000 | 5.58 us | 4.34 us | 5.58 us | 4.23 us | 3.94 us |
| dot | strided | f64 | 100000 | 56.5 us | 49.7 us | 59.9 us | 51.6 us | 52.8 us |
| dot | strided | f64 | 1000000 | 962 us | 934 us | 1.00 ms | 951 us | 983 us |
| dot | strided | f64 | 10000000 | 16.5 ms | 12.1 ms | 11.9 ms | 12.1 ms | 14.1 ms |
| axpy | strided | f64 | 1 | 2.45 ns | 618 ns | 3.97 ns | 4.16 ns | 7.53 ns |
| axpy | strided | f64 | 4 | 3.68 ns | 37.2 ns | 5.60 ns | 6.03 ns | 7.75 ns |
| axpy | strided | f64 | 16 | 13.1 ns | 42.5 ns | 15.0 ns | 17.9 ns | 11.2 ns |
| axpy | strided | f64 | 64 | 46.7 ns | 60.5 ns | 49.0 ns | 71.4 ns | 24.4 ns |
| axpy | strided | f64 | 256 | 190 ns | 167 ns | 209 ns | 189 ns | 106 ns |
| axpy | strided | f64 | 1000 | 733 ns | 459 ns | 492 ns | 477 ns | 358 ns |
| axpy | strided | f64 | 10000 | 6.97 us | 4.34 us | 4.35 us | 5.37 us | 4.48 us |
| axpy | strided | f64 | 100000 | 86.3 us | 89.6 us | 86.9 us | 109 us | 84.8 us |
| axpy | strided | f64 | 1000000 | 1.32 ms | 1.14 ms | 1.18 ms | 1.29 ms | 1.10 ms |
| axpy | strided | f64 | 10000000 | 17.0 ms | 14.8 ms | 14.3 ms | 13.5 ms | 15.7 ms |
| axpySelf | strided | f64 | 1 | 3.73 ns | 711 ns | 5.83 ns | 5.12 ns | 7.53 ns |
| axpySelf | strided | f64 | 4 | 5.38 ns | 39.2 ns | 6.93 ns | 6.58 ns | 7.68 ns |
| axpySelf | strided | f64 | 16 | 13.1 ns | 41.1 ns | 13.3 ns | 14.1 ns | 11.0 ns |
| axpySelf | strided | f64 | 64 | 45.1 ns | 61.1 ns | 49.0 ns | 54.7 ns | 24.5 ns |
| axpySelf | strided | f64 | 256 | 154 ns | 148 ns | 164 ns | 180 ns | 102 ns |
| axpySelf | strided | f64 | 1000 | 638 ns | 538 ns | 571 ns | 596 ns | 337 ns |
| axpySelf | strided | f64 | 10000 | 7.71 us | 5.58 us | 5.68 us | 5.76 us | 4.44 us |
| axpySelf | strided | f64 | 100000 | 97.1 us | 94.8 us | 91.8 us | 106 us | 84.8 us |
| axpySelf | strided | f64 | 1000000 | 1.32 ms | 1.18 ms | 1.18 ms | 1.32 ms | 1.14 ms |
| axpySelf | strided | f64 | 10000000 | 16.9 ms | 15.5 ms | 15.8 ms | 13.7 ms | 15.9 ms |
| scal | strided | f64 | 1 | 2.97 ns | 523 ns | 3.69 ns | 3.28 ns | 7.19 ns |
| scal | strided | f64 | 4 | 3.59 ns | 30.6 ns | 5.41 ns | 4.32 ns | 7.04 ns |
| scal | strided | f64 | 16 | 11.5 ns | 34.4 ns | 19.4 ns | 14.4 ns | 8.55 ns |
| scal | strided | f64 | 64 | 29.4 ns | 40.5 ns | 42.8 ns | 48.9 ns | 15.9 ns |
| scal | strided | f64 | 256 | 115 ns | 77.4 ns | 130 ns | 110 ns | 60.3 ns |
| scal | strided | f64 | 1000 | 417 ns | 238 ns | 250 ns | 309 ns | 187 ns |
| scal | strided | f64 | 10000 | 4.57 us | 2.77 us | 2.83 us | 3.72 us | 2.75 us |
| scal | strided | f64 | 100000 | 69.2 us | 67.9 us | 71.7 us | 71.0 us | 55.5 us |
| scal | strided | f64 | 1000000 | 832 us | 820 us | 828 us | 782 us | 722 us |
| scal | strided | f64 | 10000000 | 12.0 ms | 9.62 ms | 9.65 ms | 9.81 ms | 10.1 ms |
| mul | strided | f64 | 1 | 2.67 ns | 616 ns | 3.16 ns | 4.64 ns | - |
| mul | strided | f64 | 4 | 3.27 ns | 38.8 ns | 4.95 ns | 6.01 ns | - |
| mul | strided | f64 | 16 | 15.6 ns | 51.0 ns | 18.6 ns | 15.9 ns | - |
| mul | strided | f64 | 64 | 61.1 ns | 76.6 ns | 63.5 ns | 58.4 ns | - |
| mul | strided | f64 | 256 | 180 ns | 140 ns | 172 ns | 144 ns | - |
| mul | strided | f64 | 1000 | 585 ns | 364 ns | 577 ns | 378 ns | - |
| mul | strided | f64 | 10000 | 6.18 us | 4.16 us | 6.20 us | 4.12 us | - |
| mul | strided | f64 | 100000 | 85.9 us | 89.8 us | 85.9 us | 88.6 us | - |
| mul | strided | f64 | 1000000 | 1.41 ms | 1.28 ms | 1.47 ms | 1.12 ms | - |
| mul | strided | f64 | 10000000 | 15.1 ms | 13.8 ms | 14.8 ms | 15.1 ms | - |
| gemv | strided | f64 | 4 | 26.0 ns | 1.24 us | 25.6 ns | 31.8 ns | 35.8 ns |
| gemv | strided | f64 | 16 | 135 ns | 1.39 us | 145 ns | 165 ns | 60.7 ns |
| gemv | strided | f64 | 64 | 1.90 us | 3.94 us | 1.98 us | 1.99 us | 466 ns |
| gemv | strided | f64 | 288 | 52.5 us | 47.4 us | 51.5 us | 45.8 us | 8.12 us |
| gemv | strided | f64 | 1000 | 594 us | 432 us | 447 us | 550 us | 141 us |
| gemv | strided | f64 | 2000 | 2.78 ms | 2.20 ms | 2.24 ms | 2.35 ms | 1.21 ms |
| gemvNew | strided | f64 | 4 | 66.7 ns | 709 ns | 65.6 ns | 82.6 ns | 40.7 ns |
| gemvNew | strided | f64 | 16 | 173 ns | 867 ns | 201 ns | 232 ns | 62.2 ns |
| gemvNew | strided | f64 | 64 | 2.05 us | 3.30 us | 2.13 us | 2.07 us | 448 ns |
| gemvNew | strided | f64 | 288 | 55.0 us | 45.3 us | 49.6 us | 46.6 us | 7.70 us |
| gemvNew | strided | f64 | 1000 | 581 us | 432 us | 432 us | 565 us | 141 us |
| gemvNew | strided | f64 | 2000 | 2.70 ms | 2.13 ms | 2.17 ms | 2.39 ms | 1.30 ms |
| ger | strided | f64 | 4 | 37.1 ns | 79.3 ns | 33.7 ns | 45.2 ns | 29.9 ns |
| ger | strided | f64 | 16 | 222 ns | 189 ns | 217 ns | 266 ns | 87.7 ns |
| ger | strided | f64 | 64 | 3.76 us | 2.16 us | 2.24 us | 2.33 us | 713 ns |
| ger | strided | f64 | 288 | 66.8 us | 41.2 us | 42.5 us | 41.7 us | 13.7 us |
| ger | strided | f64 | 1000 | 720 us | 444 us | 429 us | 499 us | 381 us |
| ger | strided | f64 | 2000 | 2.99 ms | 2.41 ms | 2.41 ms | 2.55 ms | 1.77 ms |
| gemm | strided | f64 | 4 | 89.0 ns | 4.26 us | 99.3 ns | 92.4 ns | 71.5 ns |
| gemm | strided | f64 | 16 | 2.48 us | 6.93 us | 2.54 us | 2.58 us | 314 ns |
| gemm | strided | f64 | 64 | 144 us | 52.3 us | 49.5 us | 58.2 us | 17.0 us |
| gemm | strided | f64 | 288 | 15.7 ms | 1.68 ms | 1.73 ms | 2.10 ms | 1.16 ms |
| gemm | strided | f64 | 1000 | 900 ms | 53.9 ms | 55.4 ms | 65.7 ms | 42.2 ms |
| gemm | strided | f64 | 2000 | 21.7 s | 507 ms | 537 ms | 459 ms | 387 ms |
| gemmNew | strided | f64 | 4 | 311 ns | 3.25 us | 311 ns | 330 ns | 59.6 ns |
| gemmNew | strided | f64 | 16 | 2.69 us | 5.25 us | 2.50 us | 3.18 us | 297 ns |
| gemmNew | strided | f64 | 64 | 109 us | 42.8 us | 43.8 us | 53.9 us | 16.7 us |
| gemmNew | strided | f64 | 288 | 15.5 ms | 1.58 ms | 1.59 ms | 1.82 ms | 1.08 ms |
| gemmNew | strided | f64 | 1000 | 998 ms | 52.4 ms | 63.9 ms | 52.6 ms | 42.0 ms |
| gemmNew | strided | f64 | 2000 | 22.6 s | 457 ms | 557 ms | 461 ms | 420 ms |
| sum | colmajor | f64 | 1 | 4.85 ns | 563 ns | 6.50 ns | 8.19 ns | - |
| sum | colmajor | f64 | 4 | 4.88 ns | 775 ns | 7.64 ns | 11.2 ns | - |
| sum | colmajor | f64 | 16 | 12.6 ns | 1.17 us | 14.4 ns | 19.1 ns | - |
| sum | colmajor | f64 | 64 | 48.4 ns | 1.31 us | 49.5 ns | 59.8 ns | - |
| sum | colmajor | f64 | 256 | 267 ns | 2.37 us | 285 ns | 260 ns | - |
| sum | colmajor | f64 | 1000 | 1.15 us | 5.56 us | 1.17 us | 973 ns | - |
| sum | colmajor | f64 | 10000 | 10.0 us | 34.1 us | 9.25 us | 9.25 us | - |
| sum | colmajor | f64 | 100000 | 92.5 us | 327 us | 92.5 us | 90.2 us | - |
| sum | colmajor | f64 | 1000000 | 926 us | 3.20 ms | 926 us | 910 us | - |
| sum | colmajor | f64 | 10000000 | 9.78 ms | 34.1 ms | 10.1 ms | 9.62 ms | - |
| dot | colmajor | f64 | 1 | 5.35 ns | 711 ns | 7.47 ns | 8.83 ns | 5.80 ns |
| dot | colmajor | f64 | 4 | 6.43 ns | 1.05 us | 9.81 ns | 11.9 ns | 6.68 ns |
| dot | colmajor | f64 | 16 | 22.4 ns | 1.96 us | 25.9 ns | 26.6 ns | 7.55 ns |
| dot | colmajor | f64 | 64 | 81.6 ns | 2.29 us | 83.9 ns | 84.5 ns | 13.7 ns |
| dot | colmajor | f64 | 256 | 272 ns | 2.61 us | 255 ns | 330 ns | 33.2 ns |
| dot | colmajor | f64 | 1000 | 941 ns | 5.04 us | 936 ns | 1.26 us | 102 ns |
| dot | colmajor | f64 | 10000 | 9.47 us | 36.9 us | 9.55 us | 12.6 us | 1.49 us |
| dot | colmajor | f64 | 100000 | 95.5 us | 355 us | 95.7 us | 111 us | 23.6 us |
| dot | colmajor | f64 | 1000000 | 965 us | 4.04 ms | 1.15 ms | 1.08 ms | 351 us |
| dot | colmajor | f64 | 10000000 | 12.0 ms | 38.5 ms | 10.6 ms | 10.7 ms | 6.11 ms |
| axpy | colmajor | f64 | 1 | 4.46 ns | 575 ns | 6.35 ns | 6.32 ns | 5.32 ns |
| axpy | colmajor | f64 | 4 | 5.91 ns | 718 ns | 11.8 ns | 11.8 ns | 6.26 ns |
| axpy | colmajor | f64 | 16 | 25.3 ns | 994 ns | 28.4 ns | 28.5 ns | 7.16 ns |
| axpy | colmajor | f64 | 64 | 82.6 ns | 1.21 us | 98.1 ns | 90.1 ns | 20.8 ns |
| axpy | colmajor | f64 | 256 | 324 ns | 1.54 us | 398 ns | 321 ns | 43.9 ns |
| axpy | colmajor | f64 | 1000 | 1.12 us | 2.13 us | 1.08 us | 1.17 us | 136 ns |
| axpy | colmajor | f64 | 10000 | 10.3 us | 10.4 us | 10.2 us | 12.6 us | 2.10 us |
| axpy | colmajor | f64 | 100000 | 104 us | 101 us | 108 us | 120 us | 42.5 us |
| axpy | colmajor | f64 | 1000000 | 1.10 ms | 1.04 ms | 1.15 ms | 1.24 ms | 572 us |
| axpy | colmajor | f64 | 10000000 | 15.0 ms | 13.5 ms | 15.0 ms | 11.5 ms | 6.86 ms |
| axpySelf | colmajor | f64 | 1 | 5.69 ns | 508 ns | 8.04 ns | 8.59 ns | 5.48 ns |
| axpySelf | colmajor | f64 | 4 | 7.10 ns | 650 ns | 12.4 ns | 12.7 ns | 6.50 ns |
| axpySelf | colmajor | f64 | 16 | 25.9 ns | 902 ns | 24.6 ns | 26.0 ns | 7.74 ns |
| axpySelf | colmajor | f64 | 64 | 77.5 ns | 980 ns | 83.3 ns | 99.8 ns | 13.0 ns |
| axpySelf | colmajor | f64 | 256 | 335 ns | 1.45 us | 375 ns | 308 ns | 29.5 ns |
| axpySelf | colmajor | f64 | 1000 | 1.31 us | 2.26 us | 1.37 us | 1.44 us | 95.9 ns |
| axpySelf | colmajor | f64 | 10000 | 12.5 us | 10.5 us | 11.5 us | 11.8 us | 1.64 us |
| axpySelf | colmajor | f64 | 100000 | 110 us | 93.3 us | 114 us | 115 us | 41.0 us |
| axpySelf | colmajor | f64 | 1000000 | 1.13 ms | 960 us | 1.15 ms | 1.19 ms | 561 us |
| axpySelf | colmajor | f64 | 10000000 | 13.3 ms | 11.1 ms | 15.1 ms | 11.5 ms | 6.88 ms |
| scal | colmajor | f64 | 1 | 4.14 ns | 421 ns | 6.21 ns | 6.59 ns | 6.00 ns |
| scal | colmajor | f64 | 4 | 5.78 ns | 547 ns | 7.49 ns | 7.41 ns | 7.31 ns |
| scal | colmajor | f64 | 16 | 27.1 ns | 841 ns | 33.4 ns | 26.3 ns | 10.8 ns |
| scal | colmajor | f64 | 64 | 86.3 ns | 986 ns | 88.1 ns | 80.7 ns | 20.8 ns |
| scal | colmajor | f64 | 256 | 275 ns | 1.06 us | 254 ns | 203 ns | 21.4 ns |
| scal | colmajor | f64 | 1000 | 737 ns | 1.32 us | 730 ns | 802 ns | 69.5 ns |
| scal | colmajor | f64 | 10000 | 7.00 us | 6.70 us | 6.96 us | 6.70 us | 1.37 us |
| scal | colmajor | f64 | 100000 | 73.1 us | 63.2 us | 73.0 us | 63.2 us | 18.7 us |
| scal | colmajor | f64 | 1000000 | 791 us | 756 us | 886 us | 655 us | 394 us |
| scal | colmajor | f64 | 10000000 | 10.0 ms | 8.71 ms | 10.5 ms | 6.87 ms | 4.43 ms |
| mul | colmajor | f64 | 1 | 4.04 ns | 542 ns | 5.86 ns | 7.54 ns | - |
| mul | colmajor | f64 | 4 | 6.74 ns | 892 ns | 12.0 ns | 12.3 ns | - |
| mul | colmajor | f64 | 16 | 31.3 ns | 1.24 us | 28.0 ns | 28.1 ns | - |
| mul | colmajor | f64 | 64 | 78.5 ns | 1.16 us | 69.7 ns | 99.2 ns | - |
| mul | colmajor | f64 | 256 | 208 ns | 1.20 us | 215 ns | 361 ns | - |
| mul | colmajor | f64 | 1000 | 776 ns | 1.88 us | 728 ns | 1.30 us | - |
| mul | colmajor | f64 | 10000 | 9.18 us | 10.2 us | 8.20 us | 9.97 us | - |
| mul | colmajor | f64 | 100000 | 85.3 us | 105 us | 102 us | 101 us | - |
| mul | colmajor | f64 | 1000000 | 1.14 ms | 1.30 ms | 1.20 ms | 948 us | - |
| mul | colmajor | f64 | 10000000 | 11.3 ms | 11.0 ms | 10.8 ms | 10.6 ms | - |
| gemv | colmajor | f64 | 4 | 19.7 ns | 1.22 us | 21.0 ns | 22.3 ns | 25.4 ns |
| gemv | colmajor | f64 | 16 | 141 ns | 1.59 us | 156 ns | 136 ns | 51.5 ns |
| gemv | colmajor | f64 | 64 | 1.90 us | 3.91 us | 1.90 us | 1.52 us | 458 ns |
| gemv | colmajor | f64 | 288 | 64.5 us | 72.1 us | 60.7 us | 65.1 us | 8.36 us |
| gemv | colmajor | f64 | 1000 | 730 us | 760 us | 761 us | 696 us | 139 us |
| gemv | colmajor | f64 | 2000 | 9.65 ms | 8.82 ms | 8.94 ms | 8.71 ms | 1.01 ms |
| gemvNew | colmajor | f64 | 4 | 53.5 ns | 672 ns | 57.2 ns | 64.2 ns | 25.7 ns |
| gemvNew | colmajor | f64 | 16 | 198 ns | 1.01 us | 205 ns | 179 ns | 56.4 ns |
| gemvNew | colmajor | f64 | 64 | 1.94 us | 3.34 us | 1.94 us | 1.57 us | 522 ns |
| gemvNew | colmajor | f64 | 288 | 63.9 us | 70.2 us | 59.0 us | 64.2 us | 8.40 us |
| gemvNew | colmajor | f64 | 1000 | 710 us | 760 us | 791 us | 688 us | 145 us |
| gemvNew | colmajor | f64 | 2000 | 9.51 ms | 8.67 ms | 8.77 ms | 10.0 ms | 1.05 ms |
| ger | colmajor | f64 | 4 | 25.1 ns | 70.7 ns | 26.0 ns | 32.3 ns | 26.0 ns |
| ger | colmajor | f64 | 16 | 224 ns | 126 ns | 136 ns | 122 ns | 94.3 ns |
| ger | colmajor | f64 | 64 | 3.74 us | 762 ns | 815 ns | 810 ns | 838 ns |
| ger | colmajor | f64 | 288 | 141 us | 16.6 us | 16.4 us | 17.6 us | 14.6 us |
| ger | colmajor | f64 | 1000 | 1.44 ms | 362 us | 365 us | 370 us | 355 us |
| ger | colmajor | f64 | 2000 | 9.85 ms | 1.43 ms | 1.45 ms | 1.56 ms | 1.39 ms |
| gemm | colmajor | f64 | 4 | 81.6 ns | 3.55 us | 84.4 ns | 86.8 ns | 72.0 ns |
| gemm | colmajor | f64 | 16 | 2.02 us | 7.16 us | 2.27 us | 2.12 us | 432 ns |
| gemm | colmajor | f64 | 64 | 134 us | 73.5 us | 73.7 us | 46.9 us | 17.8 us |
| gemm | colmajor | f64 | 288 | 20.3 ms | 2.34 ms | 2.27 ms | 1.75 ms | 1.14 ms |
| gemm | colmajor | f64 | 1000 | 624 ms | 59.2 ms | 70.1 ms | 57.6 ms | 47.9 ms |
| gemm | colmajor | f64 | 2000 | 15.0 s | 486 ms | 544 ms | 505 ms | 389 ms |
| gemmNew | colmajor | f64 | 4 | 243 ns | 2.51 us | 238 ns | 272 ns | 59.9 ns |
| gemmNew | colmajor | f64 | 16 | 2.18 us | 4.55 us | 2.22 us | 2.40 us | 447 ns |
| gemmNew | colmajor | f64 | 64 | 94.3 us | 43.1 us | 43.2 us | 44.8 us | 16.6 us |
| gemmNew | colmajor | f64 | 288 | 18.9 ms | 1.92 ms | 1.99 ms | 1.60 ms | 1.13 ms |
| gemmNew | colmajor | f64 | 1000 | 593 ms | 51.4 ms | 54.2 ms | 53.1 ms | 47.8 ms |
| gemmNew | colmajor | f64 | 2000 | 15.3 s | 462 ms | 475 ms | 459 ms | 395 ms |
