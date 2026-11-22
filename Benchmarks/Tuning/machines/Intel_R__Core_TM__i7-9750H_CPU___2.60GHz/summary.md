## The tables against the best of the two implementations

For every row, `best` is the faster of `generic` and `compiled`. A table's **choice** is the implementation
whose time its `auto` is closer to; the choice is **wrong** when it is more than 10% slower than the other one
(what a better table fixes). **Choice loss** is `chosen / best`, **dispatch** is `auto / chosen` (the cost
of the dispatch itself, which no table removes), **total** is `auto / best`. Geometric means.

| precision | layout | rows | default: wrong | default: choice loss | default: dispatch | default: total | tuned: wrong | tuned: choice loss | tuned: dispatch | tuned: total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | colmajor | 89 | 3 | 1.02 | 1.09 | 1.11 | 6 | 1.02 | 1.14 | 1.17 |
| f32 | contig | 90 | 6 | 1.04 | 1.11 | 1.15 | 1 | 1.00 | 1.21 | 1.21 |
| f32 | strided | 90 | 22 | 1.17 | 1.09 | 1.27 | 1 | 1.01 | 1.10 | 1.10 |
| f64 | colmajor | 90 | 15 | 1.03 | 1.08 | 1.11 | 11 | 1.03 | 1.12 | 1.16 |
| f64 | contig | 90 | 7 | 1.04 | 1.11 | 1.16 | 4 | 1.01 | 1.20 | 1.21 |
| f64 | strided | 90 | 21 | 1.12 | 1.11 | 1.25 | 3 | 1.01 | 1.12 | 1.13 |
| all | all | 539 | 74 | 1.07 | 1.10 | 1.17 | 26 | 1.01 | 1.15 | 1.16 |

### Wrong choices (the chosen implementation more than 10% slower than the other)

`work` is the unit of the tuning tables: `n` for vectors, `n^2` for `gemv`, `gemvNew`, `ger`, `n^3` for
`gemm`, `gemmNew`.

| op | layout | prec | n | work | generic | compiled | default | tuned | default chose | tuned chose |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| sum | contig | f32 | 256 | 256 | 205 ns | 74.7 ns | 205 ns | 108 ns | **generic** (2.75x) | compiled |
| dot | contig | f32 | 256 | 256 | 228 ns | 96.9 ns | 223 ns | 128 ns | **generic** (2.35x) | compiled |
| scal | contig | f32 | 64 | 64 | 50.5 ns | 37.4 ns | 52.8 ns | 59.2 ns | **generic** (1.35x) | **generic** (1.35x) |
| gemv | contig | f32 | 64 | 4096 | 2.84 us | 2.30 us | 2.95 us | 2.36 us | **generic** (1.24x) | compiled |
| gemvNew | contig | f32 | 64 | 4096 | 2.83 us | 1.45 us | 2.83 us | 1.68 us | **generic** (1.95x) | compiled |
| gemm | contig | f32 | 16 | 4096 | 3.04 us | 1.67 us | 3.02 us | 1.97 us | **generic** (1.82x) | compiled |
| sum | strided | f32 | 256 | 256 | 237 ns | 135 ns | 234 ns | 160 ns | **generic** (1.76x) | compiled |
| sum | strided | f32 | 1000 | 1000 | 1.04 us | 320 ns | 1.07 us | 343 ns | **generic** (3.24x) | compiled |
| sum | strided | f32 | 10000 | 10000 | 10.8 us | 2.58 us | 10.9 us | 2.62 us | **generic** (4.18x) | compiled |
| sum | strided | f32 | 100000 | 100000 | 108 us | 26.9 us | 109 us | 27.4 us | **generic** (4.02x) | compiled |
| sum | strided | f32 | 1000000 | 1000000 | 1.12 ms | 328 us | 1.12 ms | 272 us | **generic** (3.42x) | compiled |
| sum | strided | f32 | 10000000 | 10000000 | 11.4 ms | 4.66 ms | 11.4 ms | 4.84 ms | **generic** (2.45x) | compiled |
| dot | strided | f32 | 256 | 256 | 265 ns | 219 ns | 259 ns | 239 ns | **generic** (1.21x) | compiled |
| dot | strided | f32 | 1000 | 1000 | 1.05 us | 589 ns | 1.08 us | 615 ns | **generic** (1.78x) | compiled |
| dot | strided | f32 | 10000 | 10000 | 10.9 us | 5.11 us | 10.9 us | 5.21 us | **generic** (2.13x) | compiled |
| dot | strided | f32 | 100000 | 100000 | 108 us | 52.3 us | 108 us | 53.1 us | **generic** (2.07x) | compiled |
| dot | strided | f32 | 1000000 | 1000000 | 1.26 ms | 773 us | 1.26 ms | 801 us | **generic** (1.63x) | compiled |
| dot | strided | f32 | 10000000 | 10000000 | 12.5 ms | 9.62 ms | 12.7 ms | 9.52 ms | **generic** (1.30x) | compiled |
| axpy | strided | f32 | 256 | 256 | 191 ns | 242 ns | 230 ns | 232 ns | **compiled** (1.27x) | **compiled** (1.27x) |
| axpySelf | strided | f32 | 256 | 256 | 227 ns | 175 ns | 235 ns | 192 ns | **generic** (1.30x) | compiled |
| mul | strided | f32 | 256 | 256 | 218 ns | 172 ns | 229 ns | 189 ns | **generic** (1.26x) | compiled |
| mul | strided | f32 | 1000 | 1000 | 821 ns | 475 ns | 833 ns | 492 ns | **generic** (1.73x) | compiled |
| mul | strided | f32 | 10000 | 10000 | 8.06 us | 4.68 us | 8.21 us | 4.59 us | **generic** (1.72x) | compiled |
| mul | strided | f32 | 100000 | 100000 | 81.9 us | 51.7 us | 81.9 us | 51.4 us | **generic** (1.58x) | compiled |
| mul | strided | f32 | 1000000 | 1000000 | 1.06 ms | 786 us | 1.06 ms | 798 us | **generic** (1.34x) | compiled |
| mul | strided | f32 | 10000000 | 10000000 | 12.3 ms | 10.5 ms | 12.1 ms | 10.9 ms | **generic** (1.16x) | compiled |
| gemv | strided | f32 | 288 | 82944 | 84.9 us | 46.5 us | 84.9 us | 47.5 us | **generic** (1.83x) | compiled |
| gemvNew | strided | f32 | 288 | 82944 | 84.7 us | 45.3 us | 85.1 us | 46.5 us | **generic** (1.87x) | compiled |
| axpy | colmajor | f32 | 10000 | 10000 | 13.8 us | 16.4 us | 13.8 us | 16.0 us | generic | **compiled** (1.19x) |
| axpy | colmajor | f32 | 1000000 | 1000000 | 1.50 ms | 1.73 ms | 1.47 ms | 1.79 ms | generic | **compiled** (1.15x) |
| axpy | colmajor | f32 | 10000000 | 10000000 | 15.1 ms | 16.8 ms | 14.8 ms | 18.7 ms | generic | **compiled** (1.11x) |
| scal | colmajor | f32 | 10000 | 10000 | 8.97 us | 10.2 us | 9.32 us | 11.2 us | generic | **compiled** (1.14x) |
| mul | colmajor | f32 | 1000 | 1000 | 1.09 us | 2.18 us | 1.38 us | 1.64 us | generic | **compiled** (2.01x) |
| mul | colmajor | f32 | 10000 | 10000 | 10.8 us | 13.3 us | 14.0 us | 17.1 us | **compiled** (1.23x) | **compiled** (1.23x) |
| gemv | colmajor | f32 | 288 | 82944 | 90.7 us | 66.8 us | 92.1 us | 55.7 us | **generic** (1.36x) | compiled |
| gemvNew | colmajor | f32 | 288 | 82944 | 91.7 us | 65.9 us | 97.4 us | 52.7 us | **generic** (1.39x) | compiled |
| sum | contig | f64 | 256 | 256 | 199 ns | 79.6 ns | 205 ns | 107 ns | **generic** (2.50x) | compiled |
| dot | contig | f64 | 256 | 256 | 225 ns | 102 ns | 229 ns | 135 ns | **generic** (2.20x) | compiled |
| axpy | contig | f64 | 64 | 64 | 52.5 ns | 59.6 ns | 56.0 ns | 58.1 ns | **compiled** (1.14x) | **compiled** (1.14x) |
| scal | contig | f64 | 64 | 64 | 49.8 ns | 37.9 ns | 52.6 ns | 59.0 ns | **generic** (1.31x) | **generic** (1.31x) |
| mul | contig | f64 | 64 | 64 | 51.5 ns | 59.4 ns | 45.8 ns | 56.8 ns | generic | **compiled** (1.16x) |
| gemv | contig | f64 | 64 | 4096 | 2.82 us | 2.42 us | 2.94 us | 2.78 us | **generic** (1.16x) | **generic** (1.16x) |
| gemvNew | contig | f64 | 64 | 4096 | 2.93 us | 1.81 us | 2.83 us | 2.02 us | **generic** (1.62x) | compiled |
| gemm | contig | f64 | 16 | 4096 | 3.06 us | 1.95 us | 3.02 us | 2.23 us | **generic** (1.57x) | compiled |
| sum | strided | f64 | 256 | 256 | 228 ns | 138 ns | 232 ns | 155 ns | **generic** (1.65x) | compiled |
| sum | strided | f64 | 1000 | 1000 | 1.04 us | 314 ns | 1.08 us | 339 ns | **generic** (3.30x) | compiled |
| sum | strided | f64 | 10000 | 10000 | 10.8 us | 3.00 us | 10.8 us | 2.84 us | **generic** (3.61x) | compiled |
| sum | strided | f64 | 100000 | 100000 | 108 us | 34.7 us | 108 us | 34.2 us | **generic** (3.13x) | compiled |
| sum | strided | f64 | 1000000 | 1000000 | 1.19 ms | 691 us | 1.19 ms | 668 us | **generic** (1.72x) | compiled |
| sum | strided | f64 | 10000000 | 10000000 | 12.0 ms | 8.60 ms | 11.7 ms | 8.14 ms | **generic** (1.40x) | compiled |
| dot | strided | f64 | 256 | 256 | 256 ns | 232 ns | 259 ns | 251 ns | **generic** (1.10x) | **generic** (1.10x) |
| dot | strided | f64 | 1000 | 1000 | 1.06 us | 671 ns | 1.09 us | 697 ns | **generic** (1.59x) | compiled |
| dot | strided | f64 | 10000 | 10000 | 10.9 us | 6.73 us | 10.9 us | 6.67 us | **generic** (1.61x) | compiled |
| dot | strided | f64 | 100000 | 100000 | 108 us | 69.7 us | 107 us | 74.2 us | **generic** (1.55x) | compiled |
| axpy | strided | f64 | 64 | 64 | 46.2 ns | 85.0 ns | 64.9 ns | 68.5 ns | **compiled** (1.84x) | **compiled** (1.84x) |
| axpySelf | strided | f64 | 256 | 256 | 219 ns | 176 ns | 232 ns | 192 ns | **generic** (1.24x) | compiled |
| axpySelf | strided | f64 | 1000000 | 1000000 | 1.83 ms | 1.62 ms | 1.85 ms | 1.70 ms | **generic** (1.13x) | compiled |
| scal | strided | f64 | 64 | 64 | 52.4 ns | 57.7 ns | 57.6 ns | 141 ns | **compiled** (1.10x) | **compiled** (1.10x) |
| scal | strided | f64 | 256 | 256 | 215 ns | 123 ns | 272 ns | 149 ns | **generic** (1.75x) | compiled |
| mul | strided | f64 | 256 | 256 | 217 ns | 173 ns | 196 ns | 188 ns | **generic** (1.26x) | compiled |
| mul | strided | f64 | 1000 | 1000 | 820 ns | 487 ns | 695 ns | 503 ns | **generic** (1.68x) | compiled |
| mul | strided | f64 | 10000 | 10000 | 8.61 us | 6.67 us | 8.63 us | 6.63 us | **generic** (1.29x) | compiled |
| mul | strided | f64 | 100000 | 100000 | 90.2 us | 73.4 us | 90.6 us | 76.9 us | **generic** (1.23x) | compiled |
| gemv | strided | f64 | 288 | 82944 | 86.0 us | 53.4 us | 87.1 us | 54.3 us | **generic** (1.61x) | compiled |
| gemvNew | strided | f64 | 288 | 82944 | 86.3 us | 51.7 us | 86.0 us | 53.2 us | **generic** (1.67x) | compiled |
| axpy | colmajor | f64 | 10000 | 10000 | 13.3 us | 15.1 us | 14.2 us | 15.1 us | **compiled** (1.13x) | **compiled** (1.13x) |
| axpy | colmajor | f64 | 1000000 | 1000000 | 1.91 ms | 1.57 ms | 1.81 ms | 1.68 ms | **generic** (1.21x) | compiled |
| axpySelf | colmajor | f64 | 1000 | 1000 | 1.41 us | 2.18 us | 1.41 us | 1.76 us | generic | **compiled** (1.55x) |
| axpySelf | colmajor | f64 | 10000 | 10000 | 16.6 us | 13.5 us | 15.5 us | 15.0 us | **generic** (1.23x) | **generic** (1.23x) |
| axpySelf | colmajor | f64 | 100000 | 100000 | 149 us | 124 us | 147 us | 166 us | **generic** (1.21x) | **generic** (1.21x) |
| axpySelf | colmajor | f64 | 1000000 | 1000000 | 2.05 ms | 1.46 ms | 1.90 ms | 1.77 ms | **generic** (1.40x) | **generic** (1.40x) |
| axpySelf | colmajor | f64 | 10000000 | 10000000 | 18.1 ms | 15.6 ms | 18.0 ms | 15.7 ms | **generic** (1.16x) | compiled |
| scal | colmajor | f64 | 1000 | 1000 | 1.20 us | 1.73 us | 1.23 us | 1.68 us | generic | **compiled** (1.44x) |
| scal | colmajor | f64 | 10000 | 10000 | 12.0 us | 10.7 us | 12.7 us | 12.9 us | **generic** (1.12x) | **generic** (1.12x) |
| scal | colmajor | f64 | 100000 | 100000 | 119 us | 96.2 us | 119 us | 118 us | **generic** (1.24x) | **generic** (1.24x) |
| scal | colmajor | f64 | 1000000 | 1000000 | 1.33 ms | 1.13 ms | 1.27 ms | 1.48 ms | **generic** (1.17x) | **generic** (1.17x) |
| scal | colmajor | f64 | 10000000 | 10000000 | 13.3 ms | 11.2 ms | 13.4 ms | 12.6 ms | **generic** (1.19x) | **generic** (1.19x) |
| mul | colmajor | f64 | 1000000 | 1000000 | 1.76 ms | 1.55 ms | 1.65 ms | 1.74 ms | compiled | **generic** (1.14x) |
| gemv | colmajor | f64 | 288 | 82944 | 91.6 us | 80.1 us | 91.4 us | 64.6 us | **generic** (1.14x) | compiled |
| gemv | colmajor | f64 | 1000 | 1000000 | 1.41 ms | 1.58 ms | 1.57 ms | 913 us | **compiled** (1.12x) | generic |
| gemvNew | colmajor | f64 | 64 | 4096 | 2.89 us | 3.92 us | 3.39 us | 2.91 us | **compiled** (1.35x) | generic |
| gemvNew | colmajor | f64 | 288 | 82944 | 91.8 us | 78.8 us | 92.5 us | 63.8 us | **generic** (1.16x) | compiled |
| gemvNew | colmajor | f64 | 1000 | 1000000 | 1.41 ms | 1.58 ms | 1.59 ms | 961 us | **compiled** (1.12x) | generic |

## Against OpenBLAS (one thread)

`ours` is the tuned `auto` (the default `auto` where there is no tuned row); `ours / blas` above 1 means
OpenBLAS is faster. The largest two sizes of every operation, and `gemm` at every size.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| dot | contig | f32 | 1000000 | 180 us | 146 us | 1.23 |
| dot | contig | f32 | 10000000 | 3.51 ms | 3.58 ms | 0.98 |
| axpy | contig | f32 | 1000000 | 198 us | 167 us | 1.18 |
| axpy | contig | f32 | 10000000 | 4.17 ms | 4.48 ms | 0.93 |
| axpySelf | contig | f32 | 1000000 | 193 us | 172 us | 1.12 |
| axpySelf | contig | f32 | 10000000 | 4.08 ms | 4.47 ms | 0.91 |
| scal | contig | f32 | 1000000 | 107 us | 104 us | 1.03 |
| scal | contig | f32 | 10000000 | 2.63 ms | 2.89 ms | 0.91 |
| gemv | contig | f32 | 1000 | 101 us | 57.5 us | 1.76 |
| gemv | contig | f32 | 2000 | 676 us | 507 us | 1.33 |
| gemvNew | contig | f32 | 1000 | 99.8 us | 59.1 us | 1.69 |
| gemvNew | contig | f32 | 2000 | 676 us | 526 us | 1.29 |
| ger | contig | f32 | 1000 | 114 us | 101 us | 1.13 |
| ger | contig | f32 | 2000 | 796 us | 890 us | 0.89 |
| gemm | contig | f32 | 4 | 116 ns | 112 ns | 1.04 |
| gemm | contig | f32 | 16 | 1.97 us | 427 ns | 4.61 |
| gemm | contig | f32 | 64 | 10.7 us | 9.13 us | 1.17 |
| gemm | contig | f32 | 288 | 652 us | 503 us | 1.30 |
| gemm | contig | f32 | 1000 | 41.9 ms | 19.7 ms | 2.13 |
| gemm | contig | f32 | 2000 | 445 ms | 151 ms | 2.95 |
| gemmNew | contig | f32 | 4 | 348 ns | 99.8 ns | 3.49 |
| gemmNew | contig | f32 | 16 | 1.01 us | 377 ns | 2.67 |
| gemmNew | contig | f32 | 64 | 9.01 us | 8.36 us | 1.08 |
| gemmNew | contig | f32 | 288 | 638 us | 485 us | 1.31 |
| gemmNew | contig | f32 | 1000 | 40.8 ms | 19.3 ms | 2.11 |
| gemmNew | contig | f32 | 2000 | 444 ms | 150 ms | 2.96 |
| dot | strided | f32 | 1000000 | 801 us | 804 us | 1.00 |
| dot | strided | f32 | 10000000 | 9.52 ms | 9.04 ms | 1.05 |
| axpy | strided | f32 | 1000000 | 902 us | 795 us | 1.13 |
| axpy | strided | f32 | 10000000 | 11.3 ms | 10.4 ms | 1.08 |
| axpySelf | strided | f32 | 1000000 | 799 us | 859 us | 0.93 |
| axpySelf | strided | f32 | 10000000 | 10.3 ms | 10.6 ms | 0.97 |
| scal | strided | f32 | 1000000 | 375 us | 434 us | 0.86 |
| scal | strided | f32 | 10000000 | 6.65 ms | 7.11 ms | 0.94 |
| gemv | strided | f32 | 1000 | 528 us | 65.9 us | 8.01 |
| gemv | strided | f32 | 2000 | 2.53 ms | 571 us | 4.44 |
| gemvNew | strided | f32 | 1000 | 528 us | 66.4 us | 7.95 |
| gemvNew | strided | f32 | 2000 | 2.56 ms | 582 us | 4.40 |
| ger | strided | f32 | 1000 | 562 us | 114 us | 4.92 |
| ger | strided | f32 | 2000 | 2.66 ms | 996 us | 2.67 |
| gemm | strided | f32 | 4 | 110 ns | 114 ns | 0.96 |
| gemm | strided | f32 | 16 | 3.40 us | 429 ns | 7.93 |
| gemm | strided | f32 | 64 | 66.2 us | 8.85 us | 7.48 |
| gemm | strided | f32 | 288 | 1.71 ms | 507 us | 3.38 |
| gemm | strided | f32 | 1000 | 55.3 ms | 19.9 ms | 2.79 |
| gemm | strided | f32 | 2000 | 502 ms | 151 ms | 3.32 |
| gemmNew | strided | f32 | 4 | 346 ns | 101 ns | 3.44 |
| gemmNew | strided | f32 | 16 | 3.56 us | 379 ns | 9.40 |
| gemmNew | strided | f32 | 64 | 62.9 us | 7.95 us | 7.90 |
| gemmNew | strided | f32 | 288 | 1.67 ms | 490 us | 3.42 |
| gemmNew | strided | f32 | 1000 | 54.7 ms | 19.3 ms | 2.84 |
| gemmNew | strided | f32 | 2000 | 497 ms | 149 ms | 3.34 |
| dot | colmajor | f32 | 1000000 | 1.82 ms | 142 us | 12.77 |
| dot | colmajor | f32 | 10000000 | 18.3 ms | 3.58 ms | 5.11 |
| axpy | colmajor | f32 | 1000000 | 1.79 ms | 170 us | 10.49 |
| axpy | colmajor | f32 | 10000000 | 18.7 ms | 4.53 ms | 4.13 |
| axpySelf | colmajor | f32 | 1000000 | 1.52 ms | 166 us | 9.20 |
| axpySelf | colmajor | f32 | 10000000 | 16.1 ms | 4.66 ms | 3.44 |
| scal | colmajor | f32 | 1000000 | 1.02 ms | 105 us | 9.68 |
| scal | colmajor | f32 | 10000000 | 11.2 ms | 2.93 ms | 3.82 |
| gemv | colmajor | f32 | 1000 | 674 us | 55.1 us | 12.23 |
| gemv | colmajor | f32 | 2000 | 5.74 ms | 473 us | 12.14 |
| gemvNew | colmajor | f32 | 1000 | 681 us | 56.4 us | 12.07 |
| gemvNew | colmajor | f32 | 2000 | 5.70 ms | 488 us | 11.68 |
| ger | colmajor | f32 | 1000 | 95.7 us | 100.0 us | 0.96 |
| ger | colmajor | f32 | 2000 | 911 us | 866 us | 1.05 |
| gemm | colmajor | f32 | 4 | 111 ns | 115 ns | 0.96 |
| gemm | colmajor | f32 | 16 | 2.98 us | 434 ns | 6.86 |
| gemm | colmajor | f32 | 64 | 57.5 us | 8.83 us | 6.52 |
| gemm | colmajor | f32 | 288 | 1.59 ms | 502 us | 3.16 |
| gemm | colmajor | f32 | 1000 | 49.0 ms | 19.9 ms | 2.46 |
| gemm | colmajor | f32 | 2000 | 436 ms | 151 ms | 2.89 |
| gemmNew | colmajor | f32 | 4 | 315 ns | 107 ns | 2.94 |
| gemmNew | colmajor | f32 | 16 | 3.16 us | 420 ns | 7.52 |
| gemmNew | colmajor | f32 | 64 | 54.4 us | 8.73 us | 6.23 |
| gemmNew | colmajor | f32 | 288 | 1.52 ms | 511 us | 2.97 |
| gemmNew | colmajor | f32 | 1000 | 48.0 ms | 19.3 ms | 2.49 |
| gemmNew | colmajor | f32 | 2000 | 439 ms | 150 ms | 2.92 |
| dot | contig | f64 | 1000000 | 528 us | 512 us | 1.03 |
| dot | contig | f64 | 10000000 | 7.38 ms | 7.16 ms | 1.03 |
| axpy | contig | f64 | 1000000 | 566 us | 607 us | 0.93 |
| axpy | contig | f64 | 10000000 | 8.42 ms | 9.21 ms | 0.91 |
| axpySelf | contig | f64 | 1000000 | 552 us | 580 us | 0.95 |
| axpySelf | contig | f64 | 10000000 | 8.41 ms | 9.22 ms | 0.91 |
| scal | contig | f64 | 1000000 | 244 us | 264 us | 0.92 |
| scal | contig | f64 | 10000000 | 5.34 ms | 6.45 ms | 0.83 |
| gemv | contig | f64 | 1000 | 293 us | 166 us | 1.77 |
| gemv | contig | f64 | 2000 | 1.71 ms | 1.30 ms | 1.32 |
| gemvNew | contig | f64 | 1000 | 299 us | 167 us | 1.79 |
| gemvNew | contig | f64 | 2000 | 1.64 ms | 1.26 ms | 1.30 |
| ger | contig | f64 | 1000 | 298 us | 252 us | 1.18 |
| ger | contig | f64 | 2000 | 2.06 ms | 2.19 ms | 0.94 |
| gemm | contig | f64 | 4 | 112 ns | 121 ns | 0.93 |
| gemm | contig | f64 | 16 | 2.23 us | 493 ns | 4.53 |
| gemm | contig | f64 | 64 | 20.7 us | 14.9 us | 1.39 |
| gemm | contig | f64 | 288 | 1.72 ms | 1.01 ms | 1.70 |
| gemm | contig | f64 | 1000 | 65.8 ms | 40.0 ms | 1.65 |
| gemm | contig | f64 | 2000 | 1.17 s | 310 ms | 3.77 |
| gemmNew | contig | f64 | 4 | 331 ns | 111 ns | 2.98 |
| gemmNew | contig | f64 | 16 | 1.40 us | 443 ns | 3.16 |
| gemmNew | contig | f64 | 64 | 19.0 us | 14.5 us | 1.31 |
| gemmNew | contig | f64 | 288 | 1.69 ms | 993 us | 1.70 |
| gemmNew | contig | f64 | 1000 | 64.6 ms | 39.4 ms | 1.64 |
| gemmNew | contig | f64 | 2000 | 1.16 s | 308 ms | 3.78 |
| dot | strided | f64 | 1000000 | 1.47 ms | 1.43 ms | 1.03 |
| dot | strided | f64 | 10000000 | 17.7 ms | 15.8 ms | 1.12 |
| axpy | strided | f64 | 1000000 | 1.55 ms | 1.72 ms | 0.90 |
| axpy | strided | f64 | 10000000 | 18.0 ms | 19.2 ms | 0.94 |
| axpySelf | strided | f64 | 1000000 | 1.70 ms | 1.80 ms | 0.94 |
| axpySelf | strided | f64 | 10000000 | 18.9 ms | 18.9 ms | 1.00 |
| scal | strided | f64 | 1000000 | 885 us | 894 us | 0.99 |
| scal | strided | f64 | 10000000 | 11.5 ms | 12.4 ms | 0.92 |
| gemv | strided | f64 | 1000 | 705 us | 175 us | 4.03 |
| gemv | strided | f64 | 2000 | 3.23 ms | 1.36 ms | 2.38 |
| gemvNew | strided | f64 | 1000 | 700 us | 175 us | 4.01 |
| gemvNew | strided | f64 | 2000 | 3.24 ms | 1.38 ms | 2.35 |
| ger | strided | f64 | 1000 | 571 us | 304 us | 1.88 |
| ger | strided | f64 | 2000 | 3.25 ms | 2.45 ms | 1.33 |
| gemm | strided | f64 | 4 | 112 ns | 121 ns | 0.92 |
| gemm | strided | f64 | 16 | 3.45 us | 495 ns | 6.97 |
| gemm | strided | f64 | 64 | 73.1 us | 14.9 us | 4.90 |
| gemm | strided | f64 | 288 | 2.57 ms | 1.03 ms | 2.49 |
| gemm | strided | f64 | 1000 | 88.2 ms | 40.0 ms | 2.20 |
| gemm | strided | f64 | 2000 | 1.23 s | 311 ms | 3.94 |
| gemmNew | strided | f64 | 4 | 333 ns | 111 ns | 3.00 |
| gemmNew | strided | f64 | 16 | 3.55 us | 445 ns | 7.97 |
| gemmNew | strided | f64 | 64 | 69.6 us | 14.2 us | 4.89 |
| gemmNew | strided | f64 | 288 | 2.51 ms | 993 us | 2.53 |
| gemmNew | strided | f64 | 1000 | 86.4 ms | 39.2 ms | 2.20 |
| gemmNew | strided | f64 | 2000 | 1.22 s | 308 ms | 3.97 |
| dot | colmajor | f64 | 1000000 | 2.05 ms | 490 us | 4.18 |
| dot | colmajor | f64 | 10000000 | 20.9 ms | 7.30 ms | 2.86 |
| axpy | colmajor | f64 | 1000000 | 1.68 ms | 597 us | 2.82 |
| axpy | colmajor | f64 | 10000000 | 18.7 ms | 9.42 ms | 1.99 |
| axpySelf | colmajor | f64 | 1000000 | 1.77 ms | 589 us | 3.01 |
| axpySelf | colmajor | f64 | 10000000 | 15.7 ms | 9.44 ms | 1.66 |
| scal | colmajor | f64 | 1000000 | 1.48 ms | 263 us | 5.65 |
| scal | colmajor | f64 | 10000000 | 12.6 ms | 6.22 ms | 2.03 |
| gemv | colmajor | f64 | 1000 | 913 us | 151 us | 6.04 |
| gemv | colmajor | f64 | 2000 | 5.76 ms | 1.26 ms | 4.57 |
| gemvNew | colmajor | f64 | 1000 | 961 us | 153 us | 6.30 |
| gemvNew | colmajor | f64 | 2000 | 5.80 ms | 1.27 ms | 4.56 |
| ger | colmajor | f64 | 1000 | 233 us | 238 us | 0.98 |
| ger | colmajor | f64 | 2000 | 2.15 ms | 2.14 ms | 1.00 |
| gemm | colmajor | f64 | 4 | 106 ns | 123 ns | 0.87 |
| gemm | colmajor | f64 | 16 | 3.05 us | 496 ns | 6.16 |
| gemm | colmajor | f64 | 64 | 64.6 us | 14.9 us | 4.33 |
| gemm | colmajor | f64 | 288 | 2.40 ms | 1.00 ms | 2.40 |
| gemm | colmajor | f64 | 1000 | 76.4 ms | 40.2 ms | 1.90 |
| gemm | colmajor | f64 | 2000 | 1.13 s | 312 ms | 3.61 |
| gemmNew | colmajor | f64 | 4 | 293 ns | 111 ns | 2.65 |
| gemmNew | colmajor | f64 | 16 | 3.10 us | 520 ns | 5.96 |
| gemmNew | colmajor | f64 | 64 | 60.9 us | 15.3 us | 3.98 |
| gemmNew | colmajor | f64 | 288 | 2.39 ms | 1.01 ms | 2.37 |
| gemmNew | colmajor | f64 | 1000 | 77.3 ms | 40.3 ms | 1.92 |
| gemmNew | colmajor | f64 | 2000 | 1.12 s | 313 ms | 3.60 |

## Kernel problems (what no table fixes)

Found automatically; `Benchmarks/Tuning/README.md` says what each kind means for the kernels. `ours` is the
faster of `generic` and `compiled`.

### Far from OpenBLAS (ours more than 1.5 times its time)

For the vector operations of `colmajor` OpenBLAS runs the contiguous vector (to BLAS the shape `(n/4, 4)`
read column-major is the same entries in another order): the gap is what reading the layout costs.

| op | layout | prec | n | ours | openblas | ours / blas |
|---|---|---|---:|---:|---:|---:|
| gemv | contig | f32 | 288 | 10.2 us | 5.15 us | 1.99 |
| gemv | contig | f32 | 1000 | 89.5 us | 57.5 us | 1.56 |
| gemvNew | contig | f32 | 288 | 9.36 us | 5.19 us | 1.80 |
| gemm | contig | f32 | 1000 | 38.4 ms | 19.7 ms | 1.95 |
| gemm | contig | f32 | 2000 | 432 ms | 151 ms | 2.86 |
| gemmNew | contig | f32 | 1000 | 37.8 ms | 19.3 ms | 1.96 |
| gemmNew | contig | f32 | 2000 | 479 ms | 150 ms | 3.19 |
| axpy | strided | f32 | 10000 | 6.81 us | 4.18 us | 1.63 |
| axpy | strided | f32 | 100000 | 68.0 us | 45.3 us | 1.50 |
| gemv | strided | f32 | 288 | 46.5 us | 6.56 us | 7.09 |
| gemv | strided | f32 | 1000 | 535 us | 65.9 us | 8.12 |
| gemv | strided | f32 | 2000 | 2.54 ms | 571 us | 4.45 |
| gemvNew | strided | f32 | 288 | 45.3 us | 6.53 us | 6.94 |
| gemvNew | strided | f32 | 1000 | 531 us | 66.4 us | 8.00 |
| gemvNew | strided | f32 | 2000 | 2.52 ms | 582 us | 4.34 |
| ger | strided | f32 | 288 | 46.9 us | 9.09 us | 5.17 |
| ger | strided | f32 | 1000 | 563 us | 114 us | 4.92 |
| ger | strided | f32 | 2000 | 2.67 ms | 996 us | 2.68 |
| gemm | strided | f32 | 64 | 64.8 us | 8.85 us | 7.32 |
| gemm | strided | f32 | 288 | 1.74 ms | 507 us | 3.43 |
| gemm | strided | f32 | 1000 | 52.9 ms | 19.9 ms | 2.66 |
| gemm | strided | f32 | 2000 | 491 ms | 151 ms | 3.25 |
| gemmNew | strided | f32 | 64 | 61.6 us | 7.95 us | 7.75 |
| gemmNew | strided | f32 | 288 | 1.68 ms | 490 us | 3.44 |
| gemmNew | strided | f32 | 1000 | 52.1 ms | 19.3 ms | 2.70 |
| gemmNew | strided | f32 | 2000 | 495 ms | 149 ms | 3.32 |
| dot | colmajor (BLAS: contiguous) | f32 | 10000 | 12.8 us | 740 ns | 17.30 |
| dot | colmajor (BLAS: contiguous) | f32 | 100000 | 129 us | 10.4 us | 12.45 |
| dot | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.34 ms | 142 us | 9.44 |
| dot | colmajor (BLAS: contiguous) | f32 | 10000000 | 14.7 ms | 3.58 ms | 4.11 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000 | 13.8 us | 917 ns | 15.00 |
| axpy | colmajor (BLAS: contiguous) | f32 | 100000 | 141 us | 13.9 us | 10.12 |
| axpy | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.50 ms | 170 us | 8.80 |
| axpy | colmajor (BLAS: contiguous) | f32 | 10000000 | 15.1 ms | 4.53 ms | 3.34 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000 | 13.8 us | 908 ns | 15.22 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 100000 | 131 us | 14.1 us | 9.25 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 1000000 | 1.47 ms | 166 us | 8.91 |
| axpySelf | colmajor (BLAS: contiguous) | f32 | 10000000 | 14.7 ms | 4.66 ms | 3.15 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000 | 8.97 us | 842 ns | 10.65 |
| scal | colmajor (BLAS: contiguous) | f32 | 100000 | 91.7 us | 9.95 us | 9.22 |
| scal | colmajor (BLAS: contiguous) | f32 | 1000000 | 990 us | 105 us | 9.44 |
| scal | colmajor (BLAS: contiguous) | f32 | 10000000 | 9.77 ms | 2.93 ms | 3.33 |
| gemv | colmajor | f32 | 288 | 66.8 us | 4.18 us | 15.99 |
| gemv | colmajor | f32 | 1000 | 796 us | 55.1 us | 14.45 |
| gemv | colmajor | f32 | 2000 | 14.0 ms | 473 us | 29.58 |
| gemvNew | colmajor | f32 | 288 | 65.9 us | 4.14 us | 15.92 |
| gemvNew | colmajor | f32 | 1000 | 787 us | 56.4 us | 13.95 |
| gemvNew | colmajor | f32 | 2000 | 14.2 ms | 488 us | 29.12 |
| gemm | colmajor | f32 | 64 | 57.8 us | 8.83 us | 6.55 |
| gemm | colmajor | f32 | 288 | 1.85 ms | 502 us | 3.68 |
| gemm | colmajor | f32 | 1000 | 57.8 ms | 19.9 ms | 2.91 |
| gemm | colmajor | f32 | 2000 | 515 ms | 151 ms | 3.41 |
| gemmNew | colmajor | f32 | 64 | 54.7 us | 8.73 us | 6.27 |
| gemmNew | colmajor | f32 | 288 | 1.79 ms | 511 us | 3.51 |
| gemmNew | colmajor | f32 | 1000 | 56.8 ms | 19.3 ms | 2.94 |
| gemv | contig | f64 | 288 | 17.7 us | 10.9 us | 1.62 |
| gemvNew | contig | f64 | 288 | 17.0 us | 11.1 us | 1.53 |
| gemvNew | contig | f64 | 1000 | 251 us | 167 us | 1.50 |
| gemm | contig | f64 | 288 | 1.65 ms | 1.01 ms | 1.63 |
| gemm | contig | f64 | 1000 | 91.1 ms | 40.0 ms | 2.28 |
| gemm | contig | f64 | 2000 | 1.16 s | 310 ms | 3.76 |
| gemmNew | contig | f64 | 288 | 1.60 ms | 993 us | 1.61 |
| gemmNew | contig | f64 | 1000 | 88.0 ms | 39.4 ms | 2.23 |
| gemmNew | contig | f64 | 2000 | 1.16 s | 308 ms | 3.76 |
| gemv | strided | f64 | 288 | 53.4 us | 10.2 us | 5.22 |
| gemv | strided | f64 | 1000 | 709 us | 175 us | 4.06 |
| gemv | strided | f64 | 2000 | 3.05 ms | 1.36 ms | 2.24 |
| gemvNew | strided | f64 | 288 | 51.7 us | 10.3 us | 5.02 |
| gemvNew | strided | f64 | 1000 | 702 us | 175 us | 4.02 |
| gemvNew | strided | f64 | 2000 | 3.00 ms | 1.38 ms | 2.18 |
| ger | strided | f64 | 288 | 40.6 us | 17.2 us | 2.36 |
| ger | strided | f64 | 1000 | 584 us | 304 us | 1.92 |
| gemm | strided | f64 | 64 | 71.2 us | 14.9 us | 4.77 |
| gemm | strided | f64 | 288 | 2.71 ms | 1.03 ms | 2.62 |
| gemm | strided | f64 | 1000 | 82.4 ms | 40.0 ms | 2.06 |
| gemm | strided | f64 | 2000 | 1.16 s | 311 ms | 3.73 |
| gemmNew | strided | f64 | 64 | 67.2 us | 14.2 us | 4.72 |
| gemmNew | strided | f64 | 288 | 2.64 ms | 993 us | 2.66 |
| gemmNew | strided | f64 | 1000 | 83.6 ms | 39.2 ms | 2.13 |
| gemmNew | strided | f64 | 2000 | 1.13 s | 308 ms | 3.67 |
| dot | colmajor (BLAS: contiguous) | f64 | 10000 | 12.7 us | 1.55 us | 8.16 |
| dot | colmajor (BLAS: contiguous) | f64 | 100000 | 128 us | 20.4 us | 6.25 |
| dot | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.59 ms | 490 us | 3.25 |
| dot | colmajor (BLAS: contiguous) | f64 | 10000000 | 15.1 ms | 7.30 ms | 2.07 |
| axpy | colmajor (BLAS: contiguous) | f64 | 10000 | 13.3 us | 1.90 us | 7.02 |
| axpy | colmajor (BLAS: contiguous) | f64 | 100000 | 133 us | 27.7 us | 4.81 |
| axpy | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.57 ms | 597 us | 2.64 |
| axpy | colmajor (BLAS: contiguous) | f64 | 10000000 | 15.4 ms | 9.42 ms | 1.63 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000 | 13.5 us | 1.88 us | 7.16 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 100000 | 124 us | 28.0 us | 4.41 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.46 ms | 589 us | 2.48 |
| axpySelf | colmajor (BLAS: contiguous) | f64 | 10000000 | 15.6 ms | 9.44 ms | 1.65 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000 | 10.7 us | 1.70 us | 6.29 |
| scal | colmajor (BLAS: contiguous) | f64 | 100000 | 96.2 us | 20.7 us | 4.65 |
| scal | colmajor (BLAS: contiguous) | f64 | 1000000 | 1.13 ms | 263 us | 4.32 |
| scal | colmajor (BLAS: contiguous) | f64 | 10000000 | 11.2 ms | 6.22 ms | 1.81 |
| gemv | colmajor | f64 | 288 | 80.1 us | 10.3 us | 7.81 |
| gemv | colmajor | f64 | 1000 | 1.41 ms | 151 us | 9.31 |
| gemv | colmajor | f64 | 2000 | 7.18 ms | 1.26 ms | 5.69 |
| gemvNew | colmajor | f64 | 288 | 78.8 us | 10.3 us | 7.62 |
| gemvNew | colmajor | f64 | 1000 | 1.41 ms | 153 us | 9.26 |
| gemvNew | colmajor | f64 | 2000 | 7.17 ms | 1.27 ms | 5.64 |
| gemm | colmajor | f64 | 64 | 75.0 us | 14.9 us | 5.03 |
| gemm | colmajor | f64 | 288 | 2.90 ms | 1.00 ms | 2.90 |
| gemm | colmajor | f64 | 1000 | 95.7 ms | 40.2 ms | 2.38 |
| gemm | colmajor | f64 | 2000 | 1.25 s | 312 ms | 4.01 |
| gemmNew | colmajor | f64 | 64 | 70.9 us | 15.3 us | 4.63 |
| gemmNew | colmajor | f64 | 288 | 2.78 ms | 1.01 ms | 2.75 |
| gemmNew | colmajor | f64 | 1000 | 130 ms | 40.3 ms | 3.23 |
| gemmNew | colmajor | f64 | 2000 | 1.24 s | 313 ms | 3.97 |

### Matrix products: GFLOP/s by size (a drop at the large sizes: no blocking for the caches)

`2 n^3 / time`; `gemm` with `beta`, `gemmNew` fresh. ours = the faster of the two implementations.

| op | layout | prec | n=4 | n=16 | n=64 | n=288 | n=1000 | n=2000 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gemm | contig | f32 | 1.3 | 4.9 | 53.3 | 76.6 | 52.1 | 37.1 |
| gemm (openblas) | contig | f32 | 1.1 | 19.2 | 57.5 | 94.9 | 101.8 | 106.0 |
| gemm | contig | f64 | 1.3 | 4.2 | 26.9 | 29.0 | 22.0 | 13.7 |
| gemm (openblas) | contig | f64 | 1.1 | 16.6 | 35.1 | 47.2 | 50.0 | 51.6 |
| gemm | strided | f32 | 1.2 | 2.5 | 8.1 | 27.4 | 37.8 | 32.6 |
| gemm (openblas) | strided | f32 | 1.1 | 19.1 | 59.2 | 94.2 | 100.6 | 106.0 |
| gemm | strided | f64 | 1.2 | 2.4 | 7.4 | 17.6 | 24.3 | 13.8 |
| gemm (openblas) | strided | f64 | 1.1 | 16.5 | 35.1 | 46.3 | 50.0 | 51.4 |
| gemm | colmajor | f32 | 1.3 | 2.7 | 9.1 | 25.8 | 34.6 | 31.1 |
| gemm (openblas) | colmajor | f32 | 1.1 | 18.9 | 59.4 | 95.1 | 100.7 | 106.0 |
| gemm | colmajor | f64 | 1.3 | 2.7 | 7.0 | 16.5 | 20.9 | 12.8 |
| gemm (openblas) | colmajor | f64 | 1.0 | 16.5 | 35.1 | 47.7 | 49.7 | 51.3 |
| gemmNew | contig | f32 | 0.4 | 9.4 | 61.4 | 77.0 | 52.9 | 33.4 |
| gemmNew (openblas) | contig | f32 | 1.3 | 21.7 | 62.7 | 98.5 | 103.6 | 106.6 |
| gemmNew | contig | f64 | 0.4 | 7.8 | 29.6 | 29.9 | 22.7 | 13.8 |
| gemmNew (openblas) | contig | f64 | 1.2 | 18.5 | 36.1 | 48.1 | 50.7 | 51.9 |
| gemmNew | strided | f32 | 0.4 | 2.3 | 8.5 | 28.4 | 38.4 | 32.3 |
| gemmNew (openblas) | strided | f32 | 1.3 | 21.6 | 65.9 | 97.6 | 103.7 | 107.4 |
| gemmNew | strided | f64 | 0.4 | 2.4 | 7.8 | 18.1 | 23.9 | 14.1 |
| gemmNew (openblas) | strided | f64 | 1.2 | 18.4 | 36.8 | 48.1 | 51.0 | 51.9 |
| gemmNew | colmajor | f32 | 0.4 | 2.6 | 9.6 | 26.6 | 35.2 | 29.5 |
| gemmNew (openblas) | colmajor | f32 | 1.2 | 19.5 | 60.0 | 93.4 | 103.5 | 106.6 |
| gemmNew | colmajor | f64 | 0.4 | 2.6 | 7.4 | 17.2 | 15.3 | 12.9 |
| gemmNew (openblas) | colmajor | f64 | 1.2 | 15.7 | 34.3 | 47.2 | 49.6 | 51.2 |

### The compiled kernel slower than the generic loop at a large size

A kernel that loses to NumLean's own loops where the work is large: a problem of the kernel or of its
launch (a gather, a walk by strides), not of a threshold.

| op | layout | prec | n | generic | compiled | compiled / generic |
|---|---|---|---:|---:|---:|---:|
| sum | colmajor | f32 | 10000 | 12.5 us | 56.1 us | 4.47 |
| sum | colmajor | f32 | 100000 | 126 us | 554 us | 4.41 |
| sum | colmajor | f32 | 1000000 | 1.30 ms | 5.67 ms | 4.38 |
| sum | colmajor | f32 | 10000000 | 14.1 ms | 58.3 ms | 4.14 |
| dot | colmajor | f32 | 10000 | 12.8 us | 63.0 us | 4.92 |
| dot | colmajor | f32 | 100000 | 129 us | 608 us | 4.70 |
| dot | colmajor | f32 | 1000000 | 1.34 ms | 6.25 ms | 4.65 |
| dot | colmajor | f32 | 10000000 | 14.7 ms | 62.7 ms | 4.25 |
| axpy | colmajor | f32 | 10000 | 13.8 us | 16.4 us | 1.19 |
| axpy | colmajor | f32 | 1000000 | 1.50 ms | 1.73 ms | 1.15 |
| axpy | colmajor | f32 | 10000000 | 15.1 ms | 16.8 ms | 1.11 |
| scal | colmajor | f32 | 10000 | 8.97 us | 10.2 us | 1.14 |
| mul | colmajor | f32 | 10000 | 10.8 us | 13.3 us | 1.23 |
| sum | colmajor | f64 | 10000 | 12.4 us | 55.9 us | 4.50 |
| sum | colmajor | f64 | 100000 | 126 us | 538 us | 4.27 |
| sum | colmajor | f64 | 1000000 | 1.36 ms | 5.74 ms | 4.22 |
| sum | colmajor | f64 | 10000000 | 14.0 ms | 55.0 ms | 3.93 |
| dot | colmajor | f64 | 10000 | 12.7 us | 63.3 us | 4.99 |
| dot | colmajor | f64 | 100000 | 128 us | 593 us | 4.65 |
| dot | colmajor | f64 | 1000000 | 1.59 ms | 6.49 ms | 4.08 |
| dot | colmajor | f64 | 10000000 | 15.1 ms | 60.0 ms | 3.97 |
| axpy | colmajor | f64 | 10000 | 13.3 us | 15.1 us | 1.13 |
| gemv | colmajor | f64 | 1000 | 1.41 ms | 1.58 ms | 1.12 |
| gemvNew | colmajor | f64 | 1000 | 1.41 ms | 1.58 ms | 1.12 |

### Dispatch overhead at a large size

`auto` more than 25% slower than the implementation it chose where the call is large: the cost of the
dispatch (the class of the layouts, the look-up) should vanish there. `auto` is measured in another pass
than `generic` and `compiled`, so differences up to the run-to-run noise of the machine (10-20% on a laptop)
are not findings. Tuned table where measured.

| op | layout | prec | n | chosen | auto | auto / chosen |
|---|---|---|---:|---|---:|---:|
| dot | contig | f32 | 1000000 | compiled | 180 us | 1.26 |
| sum | colmajor | f32 | 1000000 | generic | 1.63 ms | 1.26 |
| dot | colmajor | f32 | 1000000 | generic | 1.82 ms | 1.35 |
| mul | colmajor | f32 | 10000 | compiled | 17.1 us | 1.29 |
| mul | colmajor | f32 | 100000 | compiled | 166 us | 1.34 |
| mul | colmajor | f32 | 10000000 | compiled | 17.2 ms | 1.30 |
| sum | contig | f64 | 1000000 | compiled | 200 us | 1.28 |
| gemv | contig | f64 | 1000 | compiled | 293 us | 1.27 |
| sum | colmajor | f64 | 10000 | generic | 16.6 us | 1.34 |
| sum | colmajor | f64 | 1000000 | generic | 1.79 ms | 1.32 |
| sum | colmajor | f64 | 10000000 | generic | 18.0 ms | 1.29 |
| dot | colmajor | f64 | 10000 | generic | 17.1 us | 1.34 |
| dot | colmajor | f64 | 100000 | generic | 174 us | 1.36 |
| dot | colmajor | f64 | 1000000 | generic | 2.05 ms | 1.29 |
| dot | colmajor | f64 | 10000000 | generic | 20.9 ms | 1.38 |
| axpy | colmajor | f64 | 100000 | compiled | 182 us | 1.33 |

## Every row

| op | layout | prec | n | generic | compiled | auto (default) | auto (tuned) | openblas |
|---|---|---|---:|---:|---:|---:|---:|---:|
| sum | contig | f32 | 1 | 3.78 ns | 508 ns | 5.58 ns | 5.99 ns | - |
| sum | contig | f32 | 4 | 4.13 ns | 70.2 ns | 6.26 ns | 6.61 ns | - |
| sum | contig | f32 | 16 | 6.73 ns | 69.0 ns | 9.92 ns | 10.5 ns | - |
| sum | contig | f32 | 64 | 35.0 ns | 70.2 ns | 38.2 ns | 43.9 ns | - |
| sum | contig | f32 | 256 | 205 ns | 74.7 ns | 205 ns | 108 ns | - |
| sum | contig | f32 | 1000 | 913 ns | 121 ns | 141 ns | 159 ns | - |
| sum | contig | f32 | 10000 | 9.76 us | 680 ns | 711 ns | 810 ns | - |
| sum | contig | f32 | 100000 | 95.6 us | 6.59 us | 6.80 us | 7.71 us | - |
| sum | contig | f32 | 1000000 | 958 us | 65.9 us | 68.0 us | 78.0 us | - |
| sum | contig | f32 | 10000000 | 10.1 ms | 1.69 ms | 1.69 ms | 1.83 ms | - |
| dot | contig | f32 | 1 | 3.77 ns | 664 ns | 5.66 ns | 6.05 ns | 4.90 ns |
| dot | contig | f32 | 4 | 4.62 ns | 81.7 ns | 6.72 ns | 7.09 ns | 6.82 ns |
| dot | contig | f32 | 16 | 9.88 ns | 79.8 ns | 12.6 ns | 13.4 ns | 14.8 ns |
| dot | contig | f32 | 64 | 41.5 ns | 82.9 ns | 47.6 ns | 54.9 ns | 11.5 ns |
| dot | contig | f32 | 256 | 228 ns | 96.9 ns | 223 ns | 128 ns | 21.6 ns |
| dot | contig | f32 | 1000 | 946 ns | 142 ns | 160 ns | 179 ns | 56.3 ns |
| dot | contig | f32 | 10000 | 9.56 us | 1.09 us | 1.10 us | 1.25 us | 737 ns |
| dot | contig | f32 | 100000 | 94.8 us | 12.8 us | 12.8 us | 14.7 us | 11.3 us |
| dot | contig | f32 | 1000000 | 992 us | 143 us | 143 us | 180 us | 146 us |
| dot | contig | f32 | 10000000 | 10.5 ms | 3.68 ms | 3.33 ms | 3.51 ms | 3.58 ms |
| axpy | contig | f32 | 1 | 4.02 ns | 633 ns | 6.88 ns | 7.48 ns | 7.78 ns |
| axpy | contig | f32 | 4 | 6.35 ns | 54.9 ns | 8.56 ns | 8.96 ns | 8.29 ns |
| axpy | contig | f32 | 16 | 14.3 ns | 54.2 ns | 16.5 ns | 16.5 ns | 14.3 ns |
| axpy | contig | f32 | 64 | 58.1 ns | 56.7 ns | 47.7 ns | 49.0 ns | 11.4 ns |
| axpy | contig | f32 | 256 | 206 ns | 66.1 ns | 80.3 ns | 90.5 ns | 20.5 ns |
| axpy | contig | f32 | 1000 | 770 ns | 113 ns | 129 ns | 143 ns | 62.7 ns |
| axpy | contig | f32 | 10000 | 7.65 us | 976 ns | 1.01 us | 1.11 us | 903 ns |
| axpy | contig | f32 | 100000 | 79.4 us | 15.5 us | 15.3 us | 17.5 us | 13.9 us |
| axpy | contig | f32 | 1000000 | 828 us | 163 us | 164 us | 198 us | 167 us |
| axpy | contig | f32 | 10000000 | 9.01 ms | 4.29 ms | 4.31 ms | 4.17 ms | 4.48 ms |
| axpySelf | contig | f32 | 1 | 3.96 ns | 591 ns | 8.06 ns | 8.74 ns | 7.78 ns |
| axpySelf | contig | f32 | 4 | 6.47 ns | 46.5 ns | 10.7 ns | 11.8 ns | 8.35 ns |
| axpySelf | contig | f32 | 16 | 15.3 ns | 46.9 ns | 18.2 ns | 19.5 ns | 14.3 ns |
| axpySelf | contig | f32 | 64 | 51.4 ns | 50.9 ns | 54.8 ns | 59.1 ns | 11.6 ns |
| axpySelf | contig | f32 | 256 | 209 ns | 58.3 ns | 81.9 ns | 89.2 ns | 19.1 ns |
| axpySelf | contig | f32 | 1000 | 782 ns | 110 ns | 125 ns | 135 ns | 59.0 ns |
| axpySelf | contig | f32 | 10000 | 7.77 us | 925 ns | 971 ns | 1.06 us | 907 ns |
| axpySelf | contig | f32 | 100000 | 77.9 us | 14.8 us | 14.7 us | 16.7 us | 14.2 us |
| axpySelf | contig | f32 | 1000000 | 819 us | 158 us | 160 us | 193 us | 172 us |
| axpySelf | contig | f32 | 10000000 | 9.43 ms | 4.50 ms | 4.20 ms | 4.08 ms | 4.47 ms |
| scal | contig | f32 | 1 | 3.36 ns | 477 ns | 5.45 ns | 5.85 ns | 6.46 ns |
| scal | contig | f32 | 4 | 5.99 ns | 37.5 ns | 7.41 ns | 8.18 ns | 7.88 ns |
| scal | contig | f32 | 16 | 14.0 ns | 36.0 ns | 16.3 ns | 17.0 ns | 8.62 ns |
| scal | contig | f32 | 64 | 50.5 ns | 37.4 ns | 52.8 ns | 59.2 ns | 9.88 ns |
| scal | contig | f32 | 256 | 205 ns | 42.2 ns | 58.6 ns | 64.6 ns | 20.9 ns |
| scal | contig | f32 | 1000 | 781 ns | 75.0 ns | 90.2 ns | 98.1 ns | 67.6 ns |
| scal | contig | f32 | 10000 | 7.74 us | 716 ns | 735 ns | 822 ns | 839 ns |
| scal | contig | f32 | 100000 | 77.2 us | 9.17 us | 9.25 us | 10.3 us | 10.0 us |
| scal | contig | f32 | 1000000 | 775 us | 93.5 us | 94.9 us | 107 us | 104 us |
| scal | contig | f32 | 10000000 | 8.52 ms | 2.55 ms | 2.61 ms | 2.63 ms | 2.89 ms |
| mul | contig | f32 | 1 | 3.55 ns | 623 ns | 5.96 ns | 6.59 ns | - |
| mul | contig | f32 | 4 | 5.78 ns | 52.5 ns | 8.20 ns | 8.85 ns | - |
| mul | contig | f32 | 16 | 14.1 ns | 54.8 ns | 14.7 ns | 15.7 ns | - |
| mul | contig | f32 | 64 | 51.6 ns | 55.9 ns | 45.3 ns | 48.5 ns | - |
| mul | contig | f32 | 256 | 206 ns | 64.7 ns | 80.8 ns | 89.7 ns | - |
| mul | contig | f32 | 1000 | 782 ns | 108 ns | 126 ns | 140 ns | - |
| mul | contig | f32 | 10000 | 7.75 us | 972 ns | 1.02 us | 1.11 us | - |
| mul | contig | f32 | 100000 | 77.3 us | 15.4 us | 15.4 us | 17.5 us | - |
| mul | contig | f32 | 1000000 | 835 us | 166 us | 163 us | 198 us | - |
| mul | contig | f32 | 10000000 | 8.94 ms | 4.54 ms | 4.10 ms | 4.18 ms | - |
| gemv | contig | f32 | 4 | 29.0 ns | 1.56 us | 32.4 ns | 33.2 ns | 38.1 ns |
| gemv | contig | f32 | 16 | 203 ns | 1.61 us | 203 ns | 224 ns | 66.8 ns |
| gemv | contig | f32 | 64 | 2.84 us | 2.30 us | 2.95 us | 2.36 us | 274 ns |
| gemv | contig | f32 | 288 | 74.4 us | 10.2 us | 10.5 us | 11.6 us | 5.15 us |
| gemv | contig | f32 | 1000 | 951 us | 89.5 us | 90.7 us | 101 us | 57.5 us |
| gemv | contig | f32 | 2000 | 4.07 ms | 687 us | 723 us | 676 us | 507 us |
| gemvNew | contig | f32 | 4 | 67.7 ns | 786 ns | 72.5 ns | 78.6 ns | 38.4 ns |
| gemvNew | contig | f32 | 16 | 235 ns | 886 ns | 234 ns | 259 ns | 64.1 ns |
| gemvNew | contig | f32 | 64 | 2.83 us | 1.45 us | 2.83 us | 1.68 us | 273 ns |
| gemvNew | contig | f32 | 288 | 75.5 us | 9.36 us | 9.19 us | 10.6 us | 5.19 us |
| gemvNew | contig | f32 | 1000 | 946 us | 88.2 us | 88.7 us | 99.8 us | 59.1 us |
| gemvNew | contig | f32 | 2000 | 4.05 ms | 685 us | 708 us | 676 us | 526 us |
| ger | contig | f32 | 4 | 30.1 ns | 96.7 ns | 32.8 ns | 34.8 ns | 32.2 ns |
| ger | contig | f32 | 16 | 256 ns | 141 ns | 151 ns | 164 ns | 197 ns |
| ger | contig | f32 | 64 | 3.43 us | 456 ns | 474 ns | 524 ns | 526 ns |
| ger | contig | f32 | 288 | 68.7 us | 7.46 us | 7.49 us | 8.36 us | 8.23 us |
| ger | contig | f32 | 1000 | 806 us | 100 us | 101 us | 114 us | 101 us |
| ger | contig | f32 | 2000 | 3.46 ms | 934 us | 843 us | 796 us | 890 us |
| gemm | contig | f32 | 4 | 98.8 ns | 1.40 us | 104 ns | 116 ns | 112 ns |
| gemm | contig | f32 | 16 | 3.04 us | 1.67 us | 3.02 us | 1.97 us | 427 ns |
| gemm | contig | f32 | 64 | 180 us | 9.84 us | 9.92 us | 10.7 us | 9.13 us |
| gemm | contig | f32 | 288 | 21.6 ms | 624 us | 634 us | 652 us | 503 us |
| gemm | contig | f32 | 1000 | 975 ms | 38.4 ms | 37.4 ms | 41.9 ms | 19.7 ms |
| gemm | contig | f32 | 2000 | 13.0 s | 432 ms | 473 ms | 445 ms | 151 ms |
| gemmNew | contig | f32 | 4 | 295 ns | 560 ns | 311 ns | 348 ns | 99.8 ns |
| gemmNew | contig | f32 | 16 | 3.21 us | 867 ns | 932 ns | 1.01 us | 377 ns |
| gemmNew | contig | f32 | 64 | 180 us | 8.54 us | 8.60 us | 9.01 us | 8.36 us |
| gemmNew | contig | f32 | 288 | 22.0 ms | 620 us | 614 us | 638 us | 485 us |
| gemmNew | contig | f32 | 1000 | 1.01 s | 37.8 ms | 36.9 ms | 40.8 ms | 19.3 ms |
| gemmNew | contig | f32 | 2000 | 12.9 s | 479 ms | 475 ms | 444 ms | 150 ms |
| sum | strided | f32 | 1 | 4.23 ns | 550 ns | 7.22 ns | 6.98 ns | - |
| sum | strided | f32 | 4 | 4.54 ns | 78.3 ns | 7.33 ns | 7.32 ns | - |
| sum | strided | f32 | 16 | 7.78 ns | 80.5 ns | 10.6 ns | 10.6 ns | - |
| sum | strided | f32 | 64 | 40.4 ns | 90.0 ns | 43.8 ns | 43.7 ns | - |
| sum | strided | f32 | 256 | 237 ns | 135 ns | 234 ns | 160 ns | - |
| sum | strided | f32 | 1000 | 1.04 us | 320 ns | 1.07 us | 343 ns | - |
| sum | strided | f32 | 10000 | 10.8 us | 2.58 us | 10.9 us | 2.62 us | - |
| sum | strided | f32 | 100000 | 108 us | 26.9 us | 109 us | 27.4 us | - |
| sum | strided | f32 | 1000000 | 1.12 ms | 328 us | 1.12 ms | 272 us | - |
| sum | strided | f32 | 10000000 | 11.4 ms | 4.66 ms | 11.4 ms | 4.84 ms | - |
| dot | strided | f32 | 1 | 4.22 ns | 777 ns | 6.50 ns | 6.34 ns | 5.56 ns |
| dot | strided | f32 | 4 | 5.12 ns | 96.6 ns | 7.36 ns | 7.06 ns | 6.90 ns |
| dot | strided | f32 | 16 | 11.3 ns | 103 ns | 13.5 ns | 13.3 ns | 11.9 ns |
| dot | strided | f32 | 64 | 48.2 ns | 123 ns | 54.0 ns | 54.5 ns | 34.1 ns |
| dot | strided | f32 | 256 | 265 ns | 219 ns | 259 ns | 239 ns | 132 ns |
| dot | strided | f32 | 1000 | 1.05 us | 589 ns | 1.08 us | 615 ns | 496 ns |
| dot | strided | f32 | 10000 | 10.9 us | 5.11 us | 10.9 us | 5.21 us | 4.97 us |
| dot | strided | f32 | 100000 | 108 us | 52.3 us | 108 us | 53.1 us | 52.1 us |
| dot | strided | f32 | 1000000 | 1.26 ms | 773 us | 1.26 ms | 801 us | 804 us |
| dot | strided | f32 | 10000000 | 12.5 ms | 9.62 ms | 12.7 ms | 9.52 ms | 9.04 ms |
| axpy | strided | f32 | 1 | 3.68 ns | 725 ns | 8.20 ns | 7.80 ns | 7.62 ns |
| axpy | strided | f32 | 4 | 6.06 ns | 65.1 ns | 11.0 ns | 10.5 ns | 9.54 ns |
| axpy | strided | f32 | 16 | 16.2 ns | 71.6 ns | 19.7 ns | 19.6 ns | 13.6 ns |
| axpy | strided | f32 | 64 | 46.6 ns | 104 ns | 58.6 ns | 59.5 ns | 31.4 ns |
| axpy | strided | f32 | 256 | 191 ns | 242 ns | 230 ns | 232 ns | 102 ns |
| axpy | strided | f32 | 1000 | 689 ns | 742 ns | 758 ns | 838 ns | 381 ns |
| axpy | strided | f32 | 10000 | 6.81 us | 6.92 us | 6.84 us | 6.90 us | 4.18 us |
| axpy | strided | f32 | 100000 | 71.1 us | 68.0 us | 68.1 us | 68.1 us | 45.3 us |
| axpy | strided | f32 | 1000000 | 962 us | 881 us | 878 us | 902 us | 795 us |
| axpy | strided | f32 | 10000000 | 11.7 ms | 10.7 ms | 10.8 ms | 11.3 ms | 10.4 ms |
| axpySelf | strided | f32 | 1 | 4.60 ns | 639 ns | 9.05 ns | 8.70 ns | 7.53 ns |
| axpySelf | strided | f32 | 4 | 7.13 ns | 56.0 ns | 12.2 ns | 11.7 ns | 9.54 ns |
| axpySelf | strided | f32 | 16 | 16.1 ns | 57.3 ns | 19.8 ns | 19.5 ns | 13.8 ns |
| axpySelf | strided | f32 | 64 | 55.2 ns | 79.3 ns | 58.6 ns | 58.4 ns | 31.4 ns |
| axpySelf | strided | f32 | 256 | 227 ns | 175 ns | 235 ns | 192 ns | 102 ns |
| axpySelf | strided | f32 | 1000 | 819 ns | 524 ns | 529 ns | 529 ns | 381 ns |
| axpySelf | strided | f32 | 10000 | 8.12 us | 4.63 us | 4.70 us | 4.66 us | 4.15 us |
| axpySelf | strided | f32 | 100000 | 83.0 us | 49.2 us | 49.3 us | 49.0 us | 45.2 us |
| axpySelf | strided | f32 | 1000000 | 1.13 ms | 824 us | 815 us | 799 us | 859 us |
| axpySelf | strided | f32 | 10000000 | 12.2 ms | 10.3 ms | 10.3 ms | 10.3 ms | 10.6 ms |
| scal | strided | f32 | 1 | 4.17 ns | 512 ns | 6.24 ns | 6.06 ns | 6.82 ns |
| scal | strided | f32 | 4 | 6.44 ns | 43.4 ns | 8.26 ns | 8.00 ns | 7.50 ns |
| scal | strided | f32 | 16 | 14.4 ns | 44.4 ns | 14.5 ns | 14.4 ns | 10.5 ns |
| scal | strided | f32 | 64 | 53.7 ns | 60.3 ns | 40.6 ns | 51.9 ns | 25.0 ns |
| scal | strided | f32 | 256 | 218 ns | 125 ns | 162 ns | 141 ns | 84.1 ns |
| scal | strided | f32 | 1000 | 816 ns | 387 ns | 398 ns | 405 ns | 328 ns |
| scal | strided | f32 | 10000 | 8.15 us | 3.45 us | 3.47 us | 3.52 us | 3.46 us |
| scal | strided | f32 | 100000 | 81.3 us | 36.8 us | 36.8 us | 36.9 us | 36.2 us |
| scal | strided | f32 | 1000000 | 884 us | 436 us | 438 us | 375 us | 434 us |
| scal | strided | f32 | 10000000 | 9.70 ms | 6.48 ms | 6.85 ms | 6.65 ms | 7.11 ms |
| mul | strided | f32 | 1 | 4.22 ns | 707 ns | 7.09 ns | 6.85 ns | - |
| mul | strided | f32 | 4 | 6.46 ns | 64.5 ns | 8.97 ns | 8.92 ns | - |
| mul | strided | f32 | 16 | 14.7 ns | 65.7 ns | 18.0 ns | 18.3 ns | - |
| mul | strided | f32 | 64 | 61.1 ns | 84.6 ns | 57.3 ns | 57.2 ns | - |
| mul | strided | f32 | 256 | 218 ns | 172 ns | 229 ns | 189 ns | - |
| mul | strided | f32 | 1000 | 821 ns | 475 ns | 833 ns | 492 ns | - |
| mul | strided | f32 | 10000 | 8.06 us | 4.68 us | 8.21 us | 4.59 us | - |
| mul | strided | f32 | 100000 | 81.9 us | 51.7 us | 81.9 us | 51.4 us | - |
| mul | strided | f32 | 1000000 | 1.06 ms | 786 us | 1.06 ms | 798 us | - |
| mul | strided | f32 | 10000000 | 12.3 ms | 10.5 ms | 12.1 ms | 10.9 ms | - |
| gemv | strided | f32 | 4 | 38.8 ns | 1.56 us | 38.0 ns | 38.4 ns | 43.8 ns |
| gemv | strided | f32 | 16 | 229 ns | 1.82 us | 227 ns | 234 ns | 82.4 ns |
| gemv | strided | f32 | 64 | 3.19 us | 4.28 us | 3.26 us | 3.37 us | 356 ns |
| gemv | strided | f32 | 288 | 84.9 us | 46.5 us | 84.9 us | 47.5 us | 6.56 us |
| gemv | strided | f32 | 1000 | 1.09 ms | 535 us | 533 us | 528 us | 65.9 us |
| gemv | strided | f32 | 2000 | 4.62 ms | 2.54 ms | 2.56 ms | 2.53 ms | 571 us |
| gemvNew | strided | f32 | 4 | 80.3 ns | 876 ns | 81.3 ns | 82.9 ns | 46.1 ns |
| gemvNew | strided | f32 | 16 | 260 ns | 1.14 us | 263 ns | 267 ns | 75.8 ns |
| gemvNew | strided | f32 | 64 | 3.20 us | 3.46 us | 3.22 us | 3.27 us | 315 ns |
| gemvNew | strided | f32 | 288 | 84.7 us | 45.3 us | 85.1 us | 46.5 us | 6.53 us |
| gemvNew | strided | f32 | 1000 | 1.09 ms | 531 us | 531 us | 528 us | 66.4 us |
| gemvNew | strided | f32 | 2000 | 4.64 ms | 2.52 ms | 2.53 ms | 2.56 ms | 582 us |
| ger | strided | f32 | 4 | 40.0 ns | 122 ns | 41.1 ns | 40.5 ns | 39.1 ns |
| ger | strided | f32 | 16 | 275 ns | 290 ns | 307 ns | 312 ns | 207 ns |
| ger | strided | f32 | 64 | 3.47 us | 2.47 us | 2.45 us | 2.52 us | 545 ns |
| ger | strided | f32 | 288 | 69.6 us | 46.9 us | 47.7 us | 47.9 us | 9.09 us |
| ger | strided | f32 | 1000 | 841 us | 563 us | 563 us | 562 us | 114 us |
| ger | strided | f32 | 2000 | 3.71 ms | 2.67 ms | 2.63 ms | 2.66 ms | 996 us |
| gemm | strided | f32 | 4 | 104 ns | 3.94 us | 110 ns | 110 ns | 114 ns |
| gemm | strided | f32 | 16 | 3.33 us | 7.61 us | 3.26 us | 3.40 us | 429 ns |
| gemm | strided | f32 | 64 | 213 us | 64.8 us | 65.1 us | 66.2 us | 8.85 us |
| gemm | strided | f32 | 288 | 25.0 ms | 1.74 ms | 1.75 ms | 1.71 ms | 507 us |
| gemm | strided | f32 | 1000 | 1.09 s | 52.9 ms | 53.1 ms | 55.3 ms | 19.9 ms |
| gemm | strided | f32 | 2000 | 10.4 s | 491 ms | 485 ms | 502 ms | 151 ms |
| gemmNew | strided | f32 | 4 | 321 ns | 2.77 us | 332 ns | 346 ns | 101 ns |
| gemmNew | strided | f32 | 16 | 3.52 us | 6.29 us | 3.57 us | 3.56 us | 379 ns |
| gemmNew | strided | f32 | 64 | 203 us | 61.6 us | 61.9 us | 62.9 us | 7.95 us |
| gemmNew | strided | f32 | 288 | 25.3 ms | 1.68 ms | 1.69 ms | 1.67 ms | 490 us |
| gemmNew | strided | f32 | 1000 | 1.09 s | 52.1 ms | 52.2 ms | 54.7 ms | 19.3 ms |
| gemmNew | strided | f32 | 2000 | 10.4 s | 495 ms | 493 ms | 497 ms | 149 ms |
| sum | colmajor | f32 | 1 | 7.28 ns | 567 ns | 10.7 ns | 12.2 ns | - |
| sum | colmajor | f32 | 4 | 6.89 ns | 829 ns | 11.3 ns | 12.7 ns | - |
| sum | colmajor | f32 | 16 | 17.3 ns | 1.31 us | 19.8 ns | 23.0 ns | - |
| sum | colmajor | f32 | 64 | 68.2 ns | 1.58 us | 71.7 ns | 85.9 ns | - |
| sum | colmajor | f32 | 256 | 307 ns | 2.64 us | 311 ns | 393 ns | - |
| sum | colmajor | f32 | 1000 | 1.23 us | 6.70 us | 1.27 us | 1.51 us | - |
| sum | colmajor | f32 | 10000 | 12.5 us | 56.1 us | 12.4 us | 15.5 us | - |
| sum | colmajor | f32 | 100000 | 126 us | 554 us | 126 us | 150 us | - |
| sum | colmajor | f32 | 1000000 | 1.30 ms | 5.67 ms | 1.32 ms | 1.63 ms | - |
| sum | colmajor | f32 | 10000000 | 14.1 ms | 58.3 ms | 13.2 ms | 15.9 ms | - |
| dot | colmajor | f32 | 1 | 7.92 ns | 782 ns | 11.6 ns | 13.1 ns | 5.15 ns |
| dot | colmajor | f32 | 4 | 9.79 ns | 1.21 us | 12.6 ns | 16.5 ns | 6.81 ns |
| dot | colmajor | f32 | 16 | 23.6 ns | 1.94 us | 25.7 ns | 29.3 ns | 14.8 ns |
| dot | colmajor | f32 | 64 | 80.4 ns | 2.24 us | 84.7 ns | 100.0 ns | 11.5 ns |
| dot | colmajor | f32 | 256 | 329 ns | 3.38 us | 329 ns | 398 ns | 21.7 ns |
| dot | colmajor | f32 | 1000 | 1.27 us | 7.92 us | 1.29 us | 1.51 us | 57.1 ns |
| dot | colmajor | f32 | 10000 | 12.8 us | 63.0 us | 12.6 us | 15.5 us | 740 ns |
| dot | colmajor | f32 | 100000 | 129 us | 608 us | 126 us | 153 us | 10.4 us |
| dot | colmajor | f32 | 1000000 | 1.34 ms | 6.25 ms | 1.40 ms | 1.82 ms | 142 us |
| dot | colmajor | f32 | 10000000 | 14.7 ms | 62.7 ms | 14.6 ms | 18.3 ms | 3.58 ms |
| axpy | colmajor | f32 | 1 | 6.75 ns | 579 ns | 10.4 ns | 11.4 ns | 7.78 ns |
| axpy | colmajor | f32 | 4 | 9.03 ns | 742 ns | 12.9 ns | 15.5 ns | 8.34 ns |
| axpy | colmajor | f32 | 16 | 24.9 ns | 1.06 us | 29.2 ns | 33.1 ns | 14.4 ns |
| axpy | colmajor | f32 | 64 | 97.3 ns | 1.13 us | 100 ns | 122 ns | 11.6 ns |
| axpy | colmajor | f32 | 256 | 359 ns | 1.43 us | 372 ns | 435 ns | 20.8 ns |
| axpy | colmajor | f32 | 1000 | 1.37 us | 2.56 us | 1.37 us | 1.52 us | 61.9 ns |
| axpy | colmajor | f32 | 10000 | 13.8 us | 16.4 us | 13.8 us | 16.0 us | 917 ns |
| axpy | colmajor | f32 | 100000 | 141 us | 153 us | 139 us | 176 us | 13.9 us |
| axpy | colmajor | f32 | 1000000 | 1.50 ms | 1.73 ms | 1.47 ms | 1.79 ms | 170 us |
| axpy | colmajor | f32 | 10000000 | 15.1 ms | 16.8 ms | 14.8 ms | 18.7 ms | 4.53 ms |
| axpySelf | colmajor | f32 | 1 | 8.32 ns | 527 ns | 11.8 ns | 13.4 ns | 7.79 ns |
| axpySelf | colmajor | f32 | 4 | 10.2 ns | 689 ns | 13.6 ns | 16.8 ns | 8.36 ns |
| axpySelf | colmajor | f32 | 16 | 26.6 ns | 1.01 us | 28.9 ns | 32.5 ns | 14.4 ns |
| axpySelf | colmajor | f32 | 64 | 101 ns | 1.07 us | 104 ns | 123 ns | 11.7 ns |
| axpySelf | colmajor | f32 | 256 | 361 ns | 1.33 us | 378 ns | 430 ns | 19.7 ns |
| axpySelf | colmajor | f32 | 1000 | 1.38 us | 2.29 us | 1.39 us | 1.57 us | 59.1 ns |
| axpySelf | colmajor | f32 | 10000 | 13.8 us | 13.9 us | 13.8 us | 16.0 us | 908 ns |
| axpySelf | colmajor | f32 | 100000 | 143 us | 131 us | 142 us | 155 us | 14.1 us |
| axpySelf | colmajor | f32 | 1000000 | 1.64 ms | 1.47 ms | 1.45 ms | 1.52 ms | 166 us |
| axpySelf | colmajor | f32 | 10000000 | 15.9 ms | 14.7 ms | 16.6 ms | 16.1 ms | 4.66 ms |
| scal | colmajor | f32 | 1 | 6.57 ns | 418 ns | 10.8 ns | 12.6 ns | 6.53 ns |
| scal | colmajor | f32 | 4 | 8.55 ns | 527 ns | 12.2 ns | 14.4 ns | 8.09 ns |
| scal | colmajor | f32 | 16 | 19.6 ns | 744 ns | 23.4 ns | 26.5 ns | 8.69 ns |
| scal | colmajor | f32 | 64 | 74.8 ns | 788 ns | 77.8 ns | 114 ns | 9.96 ns |
| scal | colmajor | f32 | 256 | 253 ns | 976 ns | 257 ns | 304 ns | 20.9 ns |
| scal | colmajor | f32 | 1000 | 965 ns | 1.68 us | 982 ns | 1.18 us | 67.2 ns |
| scal | colmajor | f32 | 10000 | 8.97 us | 10.2 us | 9.32 us | 11.2 us | 842 ns |
| scal | colmajor | f32 | 100000 | 91.7 us | 94.3 us | 92.3 us | 111 us | 9.95 us |
| scal | colmajor | f32 | 1000000 | 990 us | 995 us | 925 us | 1.02 ms | 105 us |
| scal | colmajor | f32 | 10000000 | 9.77 ms | 10.5 ms | 10.4 ms | 11.2 ms | 2.93 ms |
| mul | colmajor | f32 | 1 | 6.26 ns | 576 ns | 9.50 ns | 10.2 ns | - |
| mul | colmajor | f32 | 4 | 7.51 ns | 740 ns | 11.5 ns | 13.1 ns | - |
| mul | colmajor | f32 | 16 | 20.7 ns | 1.02 us | 28.4 ns | 32.3 ns | - |
| mul | colmajor | f32 | 64 | 80.6 ns | 1.08 us | 97.0 ns | 112 ns | - |
| mul | colmajor | f32 | 256 | 284 ns | 1.34 us | 383 ns | 431 ns | - |
| mul | colmajor | f32 | 1000 | 1.09 us | 2.18 us | 1.38 us | 1.64 us | - |
| mul | colmajor | f32 | 10000 | 10.8 us | 13.3 us | 14.0 us | 17.1 us | - |
| mul | colmajor | f32 | 100000 | 114 us | 124 us | 144 us | 166 us | - |
| mul | colmajor | f32 | 1000000 | 1.23 ms | 1.34 ms | 1.53 ms | 1.43 ms | - |
| mul | colmajor | f32 | 10000000 | 12.4 ms | 13.3 ms | 15.3 ms | 17.2 ms | - |
| gemv | colmajor | f32 | 4 | 28.5 ns | 1.41 us | 30.4 ns | 30.4 ns | 32.0 ns |
| gemv | colmajor | f32 | 16 | 197 ns | 1.63 us | 203 ns | 200 ns | 48.4 ns |
| gemv | colmajor | f32 | 64 | 2.79 us | 3.68 us | 2.95 us | 2.92 us | 177 ns |
| gemv | colmajor | f32 | 288 | 90.7 us | 66.8 us | 92.1 us | 55.7 us | 4.18 us |
| gemv | colmajor | f32 | 1000 | 1.12 ms | 796 us | 798 us | 674 us | 55.1 us |
| gemv | colmajor | f32 | 2000 | 14.0 ms | 14.8 ms | 14.8 ms | 5.74 ms | 473 us |
| gemvNew | colmajor | f32 | 4 | 67.3 ns | 788 ns | 71.7 ns | 73.0 ns | 31.9 ns |
| gemvNew | colmajor | f32 | 16 | 228 ns | 1.02 us | 233 ns | 228 ns | 46.4 ns |
| gemvNew | colmajor | f32 | 64 | 2.85 us | 3.09 us | 2.78 us | 2.77 us | 175 ns |
| gemvNew | colmajor | f32 | 288 | 91.7 us | 65.9 us | 97.4 us | 52.7 us | 4.14 us |
| gemvNew | colmajor | f32 | 1000 | 1.11 ms | 787 us | 797 us | 681 us | 56.4 us |
| gemvNew | colmajor | f32 | 2000 | 14.2 ms | 15.0 ms | 14.8 ms | 5.70 ms | 488 us |
| ger | colmajor | f32 | 4 | 29.9 ns | 104 ns | 34.0 ns | 32.5 ns | 32.5 ns |
| ger | colmajor | f32 | 16 | 257 ns | 154 ns | 165 ns | 163 ns | 201 ns |
| ger | colmajor | f32 | 64 | 3.32 us | 451 ns | 460 ns | 459 ns | 525 ns |
| ger | colmajor | f32 | 288 | 118 us | 9.55 us | 9.48 us | 8.01 us | 7.93 us |
| ger | colmajor | f32 | 1000 | 1.10 ms | 115 us | 116 us | 95.7 us | 100.0 us |
| ger | colmajor | f32 | 2000 | 14.9 ms | 900 us | 941 us | 911 us | 866 us |
| gemm | colmajor | f32 | 4 | 97.8 ns | 3.65 us | 106 ns | 111 ns | 115 ns |
| gemm | colmajor | f32 | 16 | 2.98 us | 6.76 us | 3.04 us | 2.98 us | 434 ns |
| gemm | colmajor | f32 | 64 | 183 us | 57.8 us | 58.4 us | 57.5 us | 8.83 us |
| gemm | colmajor | f32 | 288 | 26.0 ms | 1.85 ms | 1.88 ms | 1.59 ms | 502 us |
| gemm | colmajor | f32 | 1000 | 1.15 s | 57.8 ms | 57.4 ms | 49.0 ms | 19.9 ms |
| gemm | colmajor | f32 | 2000 | 28.2 s | 515 ms | 513 ms | 436 ms | 151 ms |
| gemmNew | colmajor | f32 | 4 | 301 ns | 2.58 us | 307 ns | 315 ns | 107 ns |
| gemmNew | colmajor | f32 | 16 | 3.18 us | 5.71 us | 3.24 us | 3.16 us | 420 ns |
| gemmNew | colmajor | f32 | 64 | 179 us | 54.7 us | 55.3 us | 54.4 us | 8.73 us |
| gemmNew | colmajor | f32 | 288 | 26.3 ms | 1.79 ms | 1.79 ms | 1.52 ms | 511 us |
| gemmNew | colmajor | f32 | 1000 | 1.14 s | 56.8 ms | 56.6 ms | 48.0 ms | 19.3 ms |
| gemmNew | colmajor | f32 | 2000 | - | 543 ms | 544 ms | 439 ms | 150 ms |
| sum | contig | f64 | 1 | 2.83 ns | 462 ns | 5.72 ns | 6.09 ns | - |
| sum | contig | f64 | 4 | 3.47 ns | 69.4 ns | 6.70 ns | 7.15 ns | - |
| sum | contig | f64 | 16 | 6.55 ns | 70.7 ns | 9.06 ns | 10.1 ns | - |
| sum | contig | f64 | 64 | 35.2 ns | 72.3 ns | 37.8 ns | 42.6 ns | - |
| sum | contig | f64 | 256 | 199 ns | 79.6 ns | 205 ns | 107 ns | - |
| sum | contig | f64 | 1000 | 918 ns | 127 ns | 145 ns | 161 ns | - |
| sum | contig | f64 | 10000 | 9.64 us | 1.15 us | 1.18 us | 1.30 us | - |
| sum | contig | f64 | 100000 | 96.9 us | 13.7 us | 14.1 us | 15.7 us | - |
| sum | contig | f64 | 1000000 | 1.05 ms | 157 us | 158 us | 200 us | - |
| sum | contig | f64 | 10000000 | 10.3 ms | 3.55 ms | 3.84 ms | 3.91 ms | - |
| dot | contig | f64 | 1 | 2.57 ns | 631 ns | 5.26 ns | 5.63 ns | 6.81 ns |
| dot | contig | f64 | 4 | 4.65 ns | 83.2 ns | 7.25 ns | 7.66 ns | 7.79 ns |
| dot | contig | f64 | 16 | 9.48 ns | 83.2 ns | 12.0 ns | 12.9 ns | 9.93 ns |
| dot | contig | f64 | 64 | 41.0 ns | 86.6 ns | 47.6 ns | 54.4 ns | 12.6 ns |
| dot | contig | f64 | 256 | 225 ns | 102 ns | 229 ns | 135 ns | 29.5 ns |
| dot | contig | f64 | 1000 | 943 ns | 179 ns | 199 ns | 221 ns | 107 ns |
| dot | contig | f64 | 10000 | 9.58 us | 2.05 us | 2.06 us | 2.23 us | 1.50 us |
| dot | contig | f64 | 100000 | 95.6 us | 25.5 us | 25.7 us | 29.0 us | 20.6 us |
| dot | contig | f64 | 1000000 | 1.16 ms | 521 us | 535 us | 528 us | 512 us |
| dot | contig | f64 | 10000000 | 11.9 ms | 7.56 ms | 7.32 ms | 7.38 ms | 7.16 ms |
| axpy | contig | f64 | 1 | 3.96 ns | 649 ns | 7.25 ns | 7.88 ns | 7.53 ns |
| axpy | contig | f64 | 4 | 6.48 ns | 55.3 ns | 9.35 ns | 9.96 ns | 8.43 ns |
| axpy | contig | f64 | 16 | 15.0 ns | 55.8 ns | 18.0 ns | 19.1 ns | 9.48 ns |
| axpy | contig | f64 | 64 | 52.5 ns | 59.6 ns | 56.0 ns | 58.1 ns | 12.8 ns |
| axpy | contig | f64 | 256 | 212 ns | 80.9 ns | 94.2 ns | 107 ns | 31.7 ns |
| axpy | contig | f64 | 1000 | 799 ns | 174 ns | 191 ns | 213 ns | 114 ns |
| axpy | contig | f64 | 10000 | 7.77 us | 2.00 us | 2.02 us | 2.13 us | 1.86 us |
| axpy | contig | f64 | 100000 | 78.6 us | 30.6 us | 30.6 us | 34.9 us | 27.5 us |
| axpy | contig | f64 | 1000000 | 1.05 ms | 552 us | 560 us | 566 us | 607 us |
| axpy | contig | f64 | 10000000 | 11.7 ms | 8.58 ms | 9.21 ms | 8.42 ms | 9.21 ms |
| axpySelf | contig | f64 | 1 | 4.52 ns | 596 ns | 7.08 ns | 7.77 ns | 7.81 ns |
| axpySelf | contig | f64 | 4 | 6.68 ns | 49.7 ns | 9.13 ns | 9.67 ns | 8.40 ns |
| axpySelf | contig | f64 | 16 | 16.1 ns | 50.3 ns | 18.4 ns | 19.6 ns | 9.74 ns |
| axpySelf | contig | f64 | 64 | 53.7 ns | 54.7 ns | 56.1 ns | 58.4 ns | 12.9 ns |
| axpySelf | contig | f64 | 256 | 216 ns | 80.7 ns | 101 ns | 112 ns | 31.0 ns |
| axpySelf | contig | f64 | 1000 | 793 ns | 168 ns | 190 ns | 212 ns | 107 ns |
| axpySelf | contig | f64 | 10000 | 7.92 us | 1.98 us | 2.04 us | 2.01 us | 1.73 us |
| axpySelf | contig | f64 | 100000 | 79.7 us | 28.9 us | 29.1 us | 33.2 us | 27.8 us |
| axpySelf | contig | f64 | 1000000 | 1.08 ms | 674 us | 562 us | 552 us | 580 us |
| axpySelf | contig | f64 | 10000000 | 11.6 ms | 9.17 ms | 9.45 ms | 8.41 ms | 9.22 ms |
| scal | contig | f64 | 1 | 2.68 ns | 481 ns | 5.55 ns | 6.07 ns | 6.68 ns |
| scal | contig | f64 | 4 | 4.46 ns | 34.4 ns | 7.38 ns | 8.07 ns | 8.26 ns |
| scal | contig | f64 | 16 | 12.8 ns | 34.4 ns | 15.4 ns | 16.3 ns | 9.88 ns |
| scal | contig | f64 | 64 | 49.8 ns | 37.9 ns | 52.6 ns | 59.0 ns | 14.0 ns |
| scal | contig | f64 | 256 | 206 ns | 58.5 ns | 68.9 ns | 74.9 ns | 36.8 ns |
| scal | contig | f64 | 1000 | 782 ns | 123 ns | 140 ns | 154 ns | 127 ns |
| scal | contig | f64 | 10000 | 7.75 us | 1.41 us | 1.44 us | 1.59 us | 1.67 us |
| scal | contig | f64 | 100000 | 77.2 us | 19.1 us | 19.1 us | 21.4 us | 20.3 us |
| scal | contig | f64 | 1000000 | 843 us | 235 us | 219 us | 244 us | 264 us |
| scal | contig | f64 | 10000000 | 9.36 ms | 5.83 ms | 5.37 ms | 5.34 ms | 6.45 ms |
| mul | contig | f64 | 1 | 3.57 ns | 628 ns | 6.02 ns | 6.62 ns | - |
| mul | contig | f64 | 4 | 5.80 ns | 55.1 ns | 8.45 ns | 8.99 ns | - |
| mul | contig | f64 | 16 | 14.2 ns | 55.1 ns | 14.7 ns | 15.6 ns | - |
| mul | contig | f64 | 64 | 51.5 ns | 59.4 ns | 45.8 ns | 56.8 ns | - |
| mul | contig | f64 | 256 | 207 ns | 78.9 ns | 96.3 ns | 106 ns | - |
| mul | contig | f64 | 1000 | 785 ns | 173 ns | 190 ns | 212 ns | - |
| mul | contig | f64 | 10000 | 7.77 us | 2.01 us | 2.01 us | 2.13 us | - |
| mul | contig | f64 | 100000 | 78.1 us | 30.7 us | 30.7 us | 34.9 us | - |
| mul | contig | f64 | 1000000 | 1.00 ms | 561 us | 575 us | 576 us | - |
| mul | contig | f64 | 10000000 | 12.4 ms | 9.18 ms | 9.33 ms | 8.94 ms | - |
| gemv | contig | f64 | 4 | 30.4 ns | 1.42 us | 32.6 ns | 34.5 ns | 37.1 ns |
| gemv | contig | f64 | 16 | 194 ns | 1.53 us | 203 ns | 221 ns | 70.6 ns |
| gemv | contig | f64 | 64 | 2.82 us | 2.42 us | 2.94 us | 2.78 us | 469 ns |
| gemv | contig | f64 | 288 | 74.9 us | 17.7 us | 17.8 us | 20.2 us | 10.9 us |
| gemv | contig | f64 | 1000 | 1.03 ms | 231 us | 237 us | 293 us | 166 us |
| gemv | contig | f64 | 2000 | 4.80 ms | 1.62 ms | 1.62 ms | 1.71 ms | 1.30 ms |
| gemvNew | contig | f64 | 4 | 65.4 ns | 791 ns | 71.8 ns | 79.4 ns | 37.2 ns |
| gemvNew | contig | f64 | 16 | 227 ns | 945 ns | 237 ns | 260 ns | 69.6 ns |
| gemvNew | contig | f64 | 64 | 2.93 us | 1.81 us | 2.83 us | 2.02 us | 488 ns |
| gemvNew | contig | f64 | 288 | 74.8 us | 17.0 us | 17.0 us | 19.0 us | 11.1 us |
| gemvNew | contig | f64 | 1000 | 1.01 ms | 251 us | 228 us | 299 us | 167 us |
| gemvNew | contig | f64 | 2000 | 4.84 ms | 1.62 ms | 1.62 ms | 1.64 ms | 1.26 ms |
| ger | contig | f64 | 4 | 30.6 ns | 102 ns | 32.9 ns | 35.3 ns | 32.7 ns |
| ger | contig | f64 | 16 | 257 ns | 140 ns | 154 ns | 165 ns | 116 ns |
| ger | contig | f64 | 64 | 3.84 us | 745 ns | 775 ns | 855 ns | 808 ns |
| ger | contig | f64 | 288 | 68.7 us | 16.5 us | 16.5 us | 18.3 us | 16.6 us |
| ger | contig | f64 | 1000 | 863 us | 249 us | 251 us | 298 us | 252 us |
| ger | contig | f64 | 2000 | 4.03 ms | 2.05 ms | 2.10 ms | 2.06 ms | 2.19 ms |
| gemm | contig | f64 | 4 | 99.2 ns | 1.42 us | 102 ns | 112 ns | 121 ns |
| gemm | contig | f64 | 16 | 3.06 us | 1.95 us | 3.02 us | 2.23 us | 493 ns |
| gemm | contig | f64 | 64 | 189 us | 19.5 us | 19.5 us | 20.7 us | 14.9 us |
| gemm | contig | f64 | 288 | 22.4 ms | 1.65 ms | 1.63 ms | 1.72 ms | 1.01 ms |
| gemm | contig | f64 | 1000 | 1.10 s | 91.1 ms | 90.9 ms | 65.8 ms | 40.0 ms |
| gemm | contig | f64 | 2000 | 13.3 s | 1.16 s | 1.15 s | 1.17 s | 310 ms |
| gemmNew | contig | f64 | 4 | 301 ns | 555 ns | 313 ns | 331 ns | 111 ns |
| gemmNew | contig | f64 | 16 | 3.16 us | 1.05 us | 1.23 us | 1.40 us | 443 ns |
| gemmNew | contig | f64 | 64 | 185 us | 17.7 us | 17.7 us | 19.0 us | 14.5 us |
| gemmNew | contig | f64 | 288 | 22.6 ms | 1.60 ms | 1.61 ms | 1.69 ms | 993 us |
| gemmNew | contig | f64 | 1000 | 1.16 s | 88.0 ms | 90.2 ms | 64.6 ms | 39.4 ms |
| gemmNew | contig | f64 | 2000 | 13.2 s | 1.16 s | 1.15 s | 1.16 s | 308 ms |
| sum | strided | f64 | 1 | 3.20 ns | 522 ns | 7.07 ns | 6.84 ns | - |
| sum | strided | f64 | 4 | 3.64 ns | 78.3 ns | 7.96 ns | 7.74 ns | - |
| sum | strided | f64 | 16 | 7.22 ns | 81.6 ns | 10.0 ns | 10.0 ns | - |
| sum | strided | f64 | 64 | 40.4 ns | 91.4 ns | 44.4 ns | 45.5 ns | - |
| sum | strided | f64 | 256 | 228 ns | 138 ns | 232 ns | 155 ns | - |
| sum | strided | f64 | 1000 | 1.04 us | 314 ns | 1.08 us | 339 ns | - |
| sum | strided | f64 | 10000 | 10.8 us | 3.00 us | 10.8 us | 2.84 us | - |
| sum | strided | f64 | 100000 | 108 us | 34.7 us | 108 us | 34.2 us | - |
| sum | strided | f64 | 1000000 | 1.19 ms | 691 us | 1.19 ms | 668 us | - |
| sum | strided | f64 | 10000000 | 12.0 ms | 8.60 ms | 11.7 ms | 8.14 ms | - |
| dot | strided | f64 | 1 | 2.84 ns | 720 ns | 5.72 ns | 5.60 ns | 7.53 ns |
| dot | strided | f64 | 4 | 5.02 ns | 95.1 ns | 7.70 ns | 7.46 ns | 9.54 ns |
| dot | strided | f64 | 16 | 10.3 ns | 100 ns | 12.8 ns | 12.9 ns | 12.3 ns |
| dot | strided | f64 | 64 | 47.2 ns | 126 ns | 55.6 ns | 56.2 ns | 27.4 ns |
| dot | strided | f64 | 256 | 256 ns | 232 ns | 259 ns | 251 ns | 87.3 ns |
| dot | strided | f64 | 1000 | 1.06 us | 671 ns | 1.09 us | 697 ns | 329 ns |
| dot | strided | f64 | 10000 | 10.9 us | 6.73 us | 10.9 us | 6.67 us | 5.30 us |
| dot | strided | f64 | 100000 | 108 us | 69.7 us | 107 us | 74.2 us | 54.5 us |
| dot | strided | f64 | 1000000 | 1.58 ms | 1.48 ms | 1.56 ms | 1.47 ms | 1.43 ms |
| dot | strided | f64 | 10000000 | 16.9 ms | 17.0 ms | 17.2 ms | 17.7 ms | 15.8 ms |
| axpy | strided | f64 | 1 | 3.68 ns | 738 ns | 8.18 ns | 7.90 ns | 8.05 ns |
| axpy | strided | f64 | 4 | 5.83 ns | 63.0 ns | 11.4 ns | 11.0 ns | 9.29 ns |
| axpy | strided | f64 | 16 | 14.3 ns | 65.2 ns | 19.5 ns | 19.7 ns | 13.5 ns |
| axpy | strided | f64 | 64 | 46.2 ns | 85.0 ns | 64.9 ns | 68.5 ns | 31.5 ns |
| axpy | strided | f64 | 256 | 184 ns | 179 ns | 232 ns | 189 ns | 104 ns |
| axpy | strided | f64 | 1000 | 687 ns | 485 ns | 514 ns | 515 ns | 394 ns |
| axpy | strided | f64 | 10000 | 8.23 us | 6.68 us | 6.71 us | 6.66 us | 6.21 us |
| axpy | strided | f64 | 100000 | 86.3 us | 72.5 us | 72.9 us | 73.3 us | 63.3 us |
| axpy | strided | f64 | 1000000 | 1.81 ms | 1.61 ms | 1.57 ms | 1.55 ms | 1.72 ms |
| axpy | strided | f64 | 10000000 | 20.3 ms | 17.8 ms | 18.8 ms | 18.0 ms | 19.2 ms |
| axpySelf | strided | f64 | 1 | 5.10 ns | 665 ns | 8.03 ns | 7.73 ns | 8.35 ns |
| axpySelf | strided | f64 | 4 | 7.36 ns | 54.9 ns | 10.00 ns | 9.62 ns | 9.32 ns |
| axpySelf | strided | f64 | 16 | 16.9 ns | 57.8 ns | 19.4 ns | 19.6 ns | 13.7 ns |
| axpySelf | strided | f64 | 64 | 56.4 ns | 82.3 ns | 58.5 ns | 62.6 ns | 31.3 ns |
| axpySelf | strided | f64 | 256 | 219 ns | 176 ns | 232 ns | 192 ns | 103 ns |
| axpySelf | strided | f64 | 1000 | 826 ns | 512 ns | 533 ns | 543 ns | 392 ns |
| axpySelf | strided | f64 | 10000 | 8.62 us | 6.79 us | 6.89 us | 6.85 us | 6.29 us |
| axpySelf | strided | f64 | 100000 | 85.3 us | 69.1 us | 69.5 us | 68.9 us | 62.9 us |
| axpySelf | strided | f64 | 1000000 | 1.83 ms | 1.62 ms | 1.85 ms | 1.70 ms | 1.80 ms |
| axpySelf | strided | f64 | 10000000 | 18.9 ms | 17.6 ms | 17.6 ms | 18.9 ms | 18.9 ms |
| scal | strided | f64 | 1 | 2.96 ns | 536 ns | 6.70 ns | 6.50 ns | 6.31 ns |
| scal | strided | f64 | 4 | 4.92 ns | 40.3 ns | 9.13 ns | 8.75 ns | 7.36 ns |
| scal | strided | f64 | 16 | 13.5 ns | 42.1 ns | 17.7 ns | 17.6 ns | 10.8 ns |
| scal | strided | f64 | 64 | 52.4 ns | 57.7 ns | 57.6 ns | 141 ns | 20.7 ns |
| scal | strided | f64 | 256 | 215 ns | 123 ns | 272 ns | 149 ns | 68.4 ns |
| scal | strided | f64 | 1000 | 823 ns | 382 ns | 411 ns | 412 ns | 257 ns |
| scal | strided | f64 | 10000 | 8.19 us | 3.73 us | 3.74 us | 3.51 us | 3.36 us |
| scal | strided | f64 | 100000 | 81.3 us | 46.0 us | 46.0 us | 46.0 us | 40.5 us |
| scal | strided | f64 | 1000000 | 1.21 ms | 938 us | 928 us | 885 us | 894 us |
| scal | strided | f64 | 10000000 | 12.8 ms | 11.8 ms | 11.5 ms | 11.5 ms | 12.4 ms |
| mul | strided | f64 | 1 | 4.22 ns | 712 ns | 6.53 ns | 6.29 ns | - |
| mul | strided | f64 | 4 | 6.41 ns | 64.9 ns | 8.37 ns | 7.95 ns | - |
| mul | strided | f64 | 16 | 15.0 ns | 66.6 ns | 16.0 ns | 16.2 ns | - |
| mul | strided | f64 | 64 | 54.2 ns | 88.1 ns | 49.7 ns | 52.0 ns | - |
| mul | strided | f64 | 256 | 217 ns | 173 ns | 196 ns | 188 ns | - |
| mul | strided | f64 | 1000 | 820 ns | 487 ns | 695 ns | 503 ns | - |
| mul | strided | f64 | 10000 | 8.61 us | 6.67 us | 8.63 us | 6.63 us | - |
| mul | strided | f64 | 100000 | 90.2 us | 73.4 us | 90.6 us | 76.9 us | - |
| mul | strided | f64 | 1000000 | 1.76 ms | 1.62 ms | 1.76 ms | 1.54 ms | - |
| mul | strided | f64 | 10000000 | 20.2 ms | 19.2 ms | 20.6 ms | 19.7 ms | - |
| gemv | strided | f64 | 4 | 38.5 ns | 1.58 us | 40.3 ns | 38.5 ns | 42.6 ns |
| gemv | strided | f64 | 16 | 222 ns | 1.84 us | 222 ns | 226 ns | 78.1 ns |
| gemv | strided | f64 | 64 | 3.27 us | 4.46 us | 3.32 us | 3.45 us | 488 ns |
| gemv | strided | f64 | 288 | 86.0 us | 53.4 us | 87.1 us | 54.3 us | 10.2 us |
| gemv | strided | f64 | 1000 | 1.16 ms | 709 us | 705 us | 705 us | 175 us |
| gemv | strided | f64 | 2000 | 4.87 ms | 3.05 ms | 2.93 ms | 3.23 ms | 1.36 ms |
| gemvNew | strided | f64 | 4 | 81.5 ns | 850 ns | 80.0 ns | 81.4 ns | 44.9 ns |
| gemvNew | strided | f64 | 16 | 265 ns | 1.12 us | 260 ns | 266 ns | 72.5 ns |
| gemvNew | strided | f64 | 64 | 3.21 us | 3.70 us | 3.24 us | 3.32 us | 461 ns |
| gemvNew | strided | f64 | 288 | 86.3 us | 51.7 us | 86.0 us | 53.2 us | 10.3 us |
| gemvNew | strided | f64 | 1000 | 1.17 ms | 702 us | 702 us | 700 us | 175 us |
| gemvNew | strided | f64 | 2000 | 4.80 ms | 3.00 ms | 2.97 ms | 3.24 ms | 1.38 ms |
| ger | strided | f64 | 4 | 40.3 ns | 117 ns | 39.2 ns | 40.0 ns | 40.0 ns |
| ger | strided | f64 | 16 | 275 ns | 279 ns | 288 ns | 293 ns | 125 ns |
| ger | strided | f64 | 64 | 3.90 us | 2.10 us | 2.08 us | 2.10 us | 730 ns |
| ger | strided | f64 | 288 | 69.5 us | 40.6 us | 40.6 us | 42.4 us | 17.2 us |
| ger | strided | f64 | 1000 | 950 us | 584 us | 595 us | 571 us | 304 us |
| ger | strided | f64 | 2000 | 4.21 ms | 3.07 ms | 3.00 ms | 3.25 ms | 2.45 ms |
| gemm | strided | f64 | 4 | 107 ns | 4.13 us | 109 ns | 112 ns | 121 ns |
| gemm | strided | f64 | 16 | 3.34 us | 7.62 us | 3.33 us | 3.45 us | 495 ns |
| gemm | strided | f64 | 64 | 221 us | 71.2 us | 71.0 us | 73.1 us | 14.9 us |
| gemm | strided | f64 | 288 | 26.1 ms | 2.71 ms | 2.72 ms | 2.57 ms | 1.03 ms |
| gemm | strided | f64 | 1000 | 1.26 s | 82.4 ms | 105 ms | 88.2 ms | 40.0 ms |
| gemm | strided | f64 | 2000 | 15.1 s | 1.16 s | 1.12 s | 1.23 s | 311 ms |
| gemmNew | strided | f64 | 4 | 326 ns | 2.89 us | 329 ns | 333 ns | 111 ns |
| gemmNew | strided | f64 | 16 | 3.44 us | 6.43 us | 3.49 us | 3.55 us | 445 ns |
| gemmNew | strided | f64 | 64 | 220 us | 67.2 us | 68.2 us | 69.6 us | 14.2 us |
| gemmNew | strided | f64 | 288 | 26.0 ms | 2.64 ms | 2.64 ms | 2.51 ms | 993 us |
| gemmNew | strided | f64 | 1000 | 1.34 s | 83.6 ms | 102 ms | 86.4 ms | 39.2 ms |
| gemmNew | strided | f64 | 2000 | 14.7 s | 1.13 s | 1.12 s | 1.22 s | 308 ms |
| sum | colmajor | f64 | 1 | 6.76 ns | 536 ns | 9.85 ns | 11.3 ns | - |
| sum | colmajor | f64 | 4 | 7.16 ns | 834 ns | 10.1 ns | 11.7 ns | - |
| sum | colmajor | f64 | 16 | 17.1 ns | 1.32 us | 19.6 ns | 22.5 ns | - |
| sum | colmajor | f64 | 64 | 68.8 ns | 1.58 us | 74.5 ns | 87.5 ns | - |
| sum | colmajor | f64 | 256 | 312 ns | 2.60 us | 310 ns | 407 ns | - |
| sum | colmajor | f64 | 1000 | 1.22 us | 6.59 us | 1.26 us | 1.65 us | - |
| sum | colmajor | f64 | 10000 | 12.4 us | 55.9 us | 12.6 us | 16.6 us | - |
| sum | colmajor | f64 | 100000 | 126 us | 538 us | 123 us | 155 us | - |
| sum | colmajor | f64 | 1000000 | 1.36 ms | 5.74 ms | 1.44 ms | 1.79 ms | - |
| sum | colmajor | f64 | 10000000 | 14.0 ms | 55.0 ms | 13.7 ms | 18.0 ms | - |
| dot | colmajor | f64 | 1 | 8.33 ns | 744 ns | 11.2 ns | 12.9 ns | 6.81 ns |
| dot | colmajor | f64 | 4 | 9.84 ns | 1.22 us | 13.2 ns | 14.5 ns | 7.96 ns |
| dot | colmajor | f64 | 16 | 23.1 ns | 1.96 us | 25.1 ns | 27.9 ns | 10.0 ns |
| dot | colmajor | f64 | 64 | 82.3 ns | 2.24 us | 85.6 ns | 97.4 ns | 12.7 ns |
| dot | colmajor | f64 | 256 | 327 ns | 3.36 us | 336 ns | 393 ns | 31.0 ns |
| dot | colmajor | f64 | 1000 | 1.26 us | 7.82 us | 1.30 us | 1.54 us | 106 ns |
| dot | colmajor | f64 | 10000 | 12.7 us | 63.3 us | 14.0 us | 17.1 us | 1.55 us |
| dot | colmajor | f64 | 100000 | 128 us | 593 us | 129 us | 174 us | 20.4 us |
| dot | colmajor | f64 | 1000000 | 1.59 ms | 6.49 ms | 1.47 ms | 2.05 ms | 490 us |
| dot | colmajor | f64 | 10000000 | 15.1 ms | 60.0 ms | 15.2 ms | 20.9 ms | 7.30 ms |
| axpy | colmajor | f64 | 1 | 6.51 ns | 582 ns | 10.1 ns | 11.4 ns | 7.53 ns |
| axpy | colmajor | f64 | 4 | 8.21 ns | 748 ns | 11.5 ns | 12.7 ns | 8.50 ns |
| axpy | colmajor | f64 | 16 | 22.3 ns | 1.07 us | 26.4 ns | 28.1 ns | 9.52 ns |
| axpy | colmajor | f64 | 64 | 86.0 ns | 1.13 us | 95.9 ns | 104 ns | 17.6 ns |
| axpy | colmajor | f64 | 256 | 314 ns | 1.40 us | 346 ns | 371 ns | 38.2 ns |
| axpy | colmajor | f64 | 1000 | 1.20 us | 2.39 us | 1.26 us | 1.49 us | 114 ns |
| axpy | colmajor | f64 | 10000 | 13.3 us | 15.1 us | 14.2 us | 15.1 us | 1.90 us |
| axpy | colmajor | f64 | 100000 | 133 us | 137 us | 134 us | 182 us | 27.7 us |
| axpy | colmajor | f64 | 1000000 | 1.91 ms | 1.57 ms | 1.81 ms | 1.68 ms | 597 us |
| axpy | colmajor | f64 | 10000000 | 15.4 ms | 15.9 ms | 15.6 ms | 18.7 ms | 9.42 ms |
| axpySelf | colmajor | f64 | 1 | 8.57 ns | 529 ns | 12.5 ns | 14.9 ns | 7.79 ns |
| axpySelf | colmajor | f64 | 4 | 10.8 ns | 714 ns | 14.8 ns | 16.9 ns | 8.51 ns |
| axpySelf | colmajor | f64 | 16 | 27.1 ns | 1.04 us | 30.9 ns | 34.8 ns | 9.78 ns |
| axpySelf | colmajor | f64 | 64 | 100 ns | 1.08 us | 105 ns | 119 ns | 13.1 ns |
| axpySelf | colmajor | f64 | 256 | 367 ns | 1.34 us | 383 ns | 433 ns | 31.2 ns |
| axpySelf | colmajor | f64 | 1000 | 1.41 us | 2.18 us | 1.41 us | 1.76 us | 108 ns |
| axpySelf | colmajor | f64 | 10000 | 16.6 us | 13.5 us | 15.5 us | 15.0 us | 1.88 us |
| axpySelf | colmajor | f64 | 100000 | 149 us | 124 us | 147 us | 166 us | 28.0 us |
| axpySelf | colmajor | f64 | 1000000 | 2.05 ms | 1.46 ms | 1.90 ms | 1.77 ms | 589 us |
| axpySelf | colmajor | f64 | 10000000 | 18.1 ms | 15.6 ms | 18.0 ms | 15.7 ms | 9.44 ms |
| scal | colmajor | f64 | 1 | 6.99 ns | 436 ns | 10.4 ns | 12.3 ns | 6.77 ns |
| scal | colmajor | f64 | 4 | 9.66 ns | 578 ns | 13.2 ns | 14.8 ns | 8.31 ns |
| scal | colmajor | f64 | 16 | 24.3 ns | 784 ns | 27.4 ns | 31.3 ns | 9.87 ns |
| scal | colmajor | f64 | 64 | 85.7 ns | 849 ns | 89.3 ns | 119 ns | 13.9 ns |
| scal | colmajor | f64 | 256 | 315 ns | 1.03 us | 336 ns | 376 ns | 36.6 ns |
| scal | colmajor | f64 | 1000 | 1.20 us | 1.73 us | 1.23 us | 1.68 us | 128 ns |
| scal | colmajor | f64 | 10000 | 12.0 us | 10.7 us | 12.7 us | 12.9 us | 1.70 us |
| scal | colmajor | f64 | 100000 | 119 us | 96.2 us | 119 us | 118 us | 20.7 us |
| scal | colmajor | f64 | 1000000 | 1.33 ms | 1.13 ms | 1.27 ms | 1.48 ms | 263 us |
| scal | colmajor | f64 | 10000000 | 13.3 ms | 11.2 ms | 13.4 ms | 12.6 ms | 6.22 ms |
| mul | colmajor | f64 | 1 | 6.35 ns | 568 ns | 9.82 ns | 11.6 ns | - |
| mul | colmajor | f64 | 4 | 7.51 ns | 732 ns | 11.8 ns | 13.4 ns | - |
| mul | colmajor | f64 | 16 | 20.6 ns | 1.01 us | 26.0 ns | 29.8 ns | - |
| mul | colmajor | f64 | 64 | 79.4 ns | 1.07 us | 86.1 ns | 98.8 ns | - |
| mul | colmajor | f64 | 256 | 288 ns | 1.32 us | 314 ns | 361 ns | - |
| mul | colmajor | f64 | 1000 | 1.09 us | 2.16 us | 1.15 us | 1.35 us | - |
| mul | colmajor | f64 | 10000 | 11.7 us | 12.7 us | 11.6 us | 14.4 us | - |
| mul | colmajor | f64 | 100000 | 115 us | 119 us | 122 us | 144 us | - |
| mul | colmajor | f64 | 1000000 | 1.76 ms | 1.55 ms | 1.65 ms | 1.74 ms | - |
| mul | colmajor | f64 | 10000000 | 14.1 ms | 14.1 ms | 14.0 ms | 15.7 ms | - |
| gemv | colmajor | f64 | 4 | 28.1 ns | 1.44 us | 32.7 ns | 31.7 ns | 32.8 ns |
| gemv | colmajor | f64 | 16 | 191 ns | 1.61 us | 200 ns | 200 ns | 61.0 ns |
| gemv | colmajor | f64 | 64 | 2.85 us | 4.68 us | 3.54 us | 2.94 us | 366 ns |
| gemv | colmajor | f64 | 288 | 91.6 us | 80.1 us | 91.4 us | 64.6 us | 10.3 us |
| gemv | colmajor | f64 | 1000 | 1.41 ms | 1.58 ms | 1.57 ms | 913 us | 151 us |
| gemv | colmajor | f64 | 2000 | 7.18 ms | 7.45 ms | 7.43 ms | 5.76 ms | 1.26 ms |
| gemvNew | colmajor | f64 | 4 | 64.7 ns | 772 ns | 71.5 ns | 70.1 ns | 32.5 ns |
| gemvNew | colmajor | f64 | 16 | 231 ns | 1.02 us | 232 ns | 229 ns | 59.4 ns |
| gemvNew | colmajor | f64 | 64 | 2.89 us | 3.92 us | 3.39 us | 2.91 us | 431 ns |
| gemvNew | colmajor | f64 | 288 | 91.8 us | 78.8 us | 92.5 us | 63.8 us | 10.3 us |
| gemvNew | colmajor | f64 | 1000 | 1.41 ms | 1.58 ms | 1.59 ms | 961 us | 153 us |
| gemvNew | colmajor | f64 | 2000 | 7.17 ms | 7.52 ms | 7.47 ms | 5.80 ms | 1.27 ms |
| ger | colmajor | f64 | 4 | 29.8 ns | 101 ns | 34.2 ns | 31.9 ns | 32.6 ns |
| ger | colmajor | f64 | 16 | 256 ns | 145 ns | 156 ns | 152 ns | 115 ns |
| ger | colmajor | f64 | 64 | 3.93 us | 873 ns | 872 ns | 737 ns | 742 ns |
| ger | colmajor | f64 | 288 | 126 us | 18.9 us | 18.8 us | 15.7 us | 16.1 us |
| ger | colmajor | f64 | 1000 | 1.69 ms | 285 us | 286 us | 233 us | 238 us |
| ger | colmajor | f64 | 2000 | 9.56 ms | 2.11 ms | 2.19 ms | 2.15 ms | 2.14 ms |
| gemm | colmajor | f64 | 4 | 97.9 ns | 3.82 us | 102 ns | 106 ns | 123 ns |
| gemm | colmajor | f64 | 16 | 2.98 us | 6.85 us | 3.00 us | 3.05 us | 496 ns |
| gemm | colmajor | f64 | 64 | 220 us | 75.0 us | 75.5 us | 64.6 us | 14.9 us |
| gemm | colmajor | f64 | 288 | 26.5 ms | 2.90 ms | 2.93 ms | 2.40 ms | 1.00 ms |
| gemm | colmajor | f64 | 1000 | 1.41 s | 95.7 ms | 96.3 ms | 76.4 ms | 40.2 ms |
| gemm | colmajor | f64 | 2000 | 13.6 s | 1.25 s | 1.24 s | 1.13 s | 312 ms |
| gemmNew | colmajor | f64 | 4 | 292 ns | 2.69 us | 300 ns | 293 ns | 111 ns |
| gemmNew | colmajor | f64 | 16 | 3.13 us | 5.80 us | 3.20 us | 3.10 us | 520 ns |
| gemmNew | colmajor | f64 | 64 | 213 us | 70.9 us | 71.4 us | 60.9 us | 15.3 us |
| gemmNew | colmajor | f64 | 288 | 26.1 ms | 2.78 ms | 2.75 ms | 2.39 ms | 1.01 ms |
| gemmNew | colmajor | f64 | 1000 | 1.37 s | 130 ms | 129 ms | 77.3 ms | 40.3 ms |
| gemmNew | colmajor | f64 | 2000 | 13.4 s | 1.24 s | 1.23 s | 1.12 s | 313 ms |
