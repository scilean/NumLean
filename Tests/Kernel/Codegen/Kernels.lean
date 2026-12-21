/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import NumLean.Kernel.Codegen.Print
public meta import NumLean.Kernel.Codegen.Print

/-!
# Kernels for the tests of the code generator

Small kernels that together use every construct the lowering has a case for; `Tests/Kernel/Codegen/Text.lean`
pins the text of some, `Tests/Kernel/Codegen/HostCheck.lean` compiles the host text of all and compares with the
interpreter.

* `zooReal`: the real operations, comparisons, `select`, `if`, loads outside their buffers;
* `expK`, `sinK`, `powK`, `cosLitK`: one elementary function in a loop that a compiler would give to a vector library,
  a power with a constant exponent, a function of a constant (`Dialect.hostElementary`);
* `elemVecK`: one elementary function of the four components of an entry, neighbouring calls that a compiler would
  join into one call of a vector library, loop or not;
* `zooInt`: the integer operations (a quotient and a remainder by a parameter that is `0` or `-1` in some
  launches, by literals, `min`/`max`), a loop, an integer as a real;
* `zooVec`: small arrays: a parameter, a buffer and an output of vectors, a component set and read at a computed
  index, the dot product, componentwise arithmetic;
* `rows3`: a stencil on a grid of two axes (a short inner axis);
* `prevRow`: the periodic row before, `x[(i + (n - 1)) % n, c]`, as `compile_ofFn` writes it: a residue by a parameter
  that the conditions of the bounds make at least `1`, the plain C `%` in the copy without tests;
* `swapPairs`, `normPairs`, `rotateTriples`: elements whose components load scalars that the others are stored to, when the launch is
  in place;
* `spmv`, `hashed`, `meshK`: buffers of integers (loop bounds and indices read from them), a buffer of `u32` with
  the primitives of `Lib/UInt.lean`, a buffer and an output of small arrays with `inv`, `det`, `matmul`;
* `ivecOps`, `wangHash`, `xorshift`, `edges`, `scramble`, `mix`: small arrays of integers, unsigned integers of
  both widths (parameters, conversions, the operations that C leaves undefined), a `bool` parameter;
* `mixedAxes`: the position on the axes of a launch, read for two different numbers of axes (so it is computed
  from `gid` by divisions);
* `sharedVecs`: a shared array of small arrays, stored to and loaded from outside its bounds;
* `swapShared`, `ownShared`: steps that load and store a shared array at the own entry of the work item;
* `fastMath`: the floating-point semantics that `-ffast-math` would change (contraction, reassociation, NaNs,
  signed zeros);
* `twoSteps`: a work-group of 2 x 3 work items with a shared array, a loop of the group, a private small array
  and a private variable that lives across the steps.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Codegen

open NumLean.KernelLang NumLean NumLean.Tensor

/-- Real operations on two loads that are outside their buffers for some work items. -/
def zooReal : ElemKernel .real := kernel% (a : real) (m : int) [x, y] =>
  let u := x[gid - 1]
  let v := y[gid + m]
  let mut acc := min(u, v) + max(u, a) * 0.1
  acc := acc + sqrt(abs(u)) + exp(v * 0.25) - log(abs(a) + 1.5) + sin(u) * cos(v)
  if u < v && !(a == u) || v <= 0.0 then
    acc := -acc / 3.0
  return select(u != v, acc, real(gid) + 0.001)

/-- The exponential of every entry. -/
def expK : ElemKernel .real := kernel% [x] => return exp(x[gid])

/-- The sine of every entry. -/
def sinK : ElemKernel .real := kernel% [x] => return sin(x[gid])

/-- The seventh power of every entry (`kernel%` has no notation for a power). -/
def powK : ElemKernel .real where
  sig := { params := [], bufs := [.real] }
  body := .ret (.runa (.npow 7) (.load .here .gid))

/-- The cosine of a constant, times every entry. -/
def cosLitK : ElemKernel .real := kernel% [x] => return cos(0.85) * x[gid]

/-- The function `op` of every component of the vectors `x[gid]`. -/
def elemVecK (op : RUn) : ElemKernel (.vec 4) where
  sig := { params := [], bufs := [.vec 4] }
  body := .ret (.vuna op (.load .here .gid))

/-- Integer operations; `d` is `0` or `-1` in some launches. -/
def zooInt : ElemKernel .real := kernel% (m d : int) [x] =>
  let i := gid - 3
  let q := i / d + i % d
  let r := (i * m) / 7 + (i * m) % 7 - (0 - i) / 2 + i / (-1) + i % 0
  let s := min(i, d) * 2 + max(i * i, m)
  let mut c := 0
  for k in [i : i + 3] do
    c := c + k * k
  return real(q) + real(r) * 0.5 + real(s) * 0.25 + real(c) + x[q]

/-- Small arrays. -/
def zooVec : ElemKernel (.vec 3) := kernel% (s : real[3]) (j : int) [p : real[3]] : real[3] =>
  let mut v := p[gid] * 2.0 + s
  v[j] := dot(v, s)
  let w := sqrt(abs(v)) - s
  v[gid % 3] := v[(gid + 1) % 3] + w[2]
  return v

/-- A stencil on a grid of two axes, `x[i, c] - x[i - 1, c] / 2` (the row `0` copied): on a grid `n × 3` the inner axis is
short, as Euler's `R^[n, 3]`; its ranges run full rows in plain loops and the two ends clamped (`Codegen.rangeNest`). -/
def rows3 : ElemKernel .real := kernel% [x] @[i < _n, c < m] =>
  return select(i == 0, x[i * m + c], x[i * m + c] - 0.5 * x[max(i - 1, 0) * m + c])

/-- The periodic row before, `x[i, c] - x[(i + (n - 1)) % n, c] / 2` on a grid `n × m`, the Nat subtraction as `compile_ofFn`
writes it (`max(n - 1, 0)`); the residue by `n`, whose bounds ask `n ≥ 1`, and a quotient by `d`, which no bound asks
about. -/
def prevRow : ElemKernel .real := kernel% (n d : int) [x] @[i < _n, c < m] =>
  return x[i * m + c] - 0.5 * x[((i + max(n - 1, 0)) % n) * m + c] + real(c / d)

/-- Pairs exchanged, in a flat buffer: in place, each component loads the scalar that the other one is stored to. -/
def swapPairs : ElemKernel (.vec 2) := kernel% [x] : real[2] => return vec(x[2 * gid + 1], x[2 * gid + 0])

/-- The sum of the moduli of a pair, and its first scalar: a scalar that two components load, in a flat buffer. -/
def normPairs : ElemKernel (.vec 2) := kernel% [x] : real[2] =>
  return vec(abs(x[2 * gid + 0]) + abs(x[2 * gid + 1]), x[2 * gid + 0])

/-- Triples rotated, in a flat buffer. -/
def rotateTriples : ElemKernel (.vec 3) := kernel% [x] : real[3] =>
  return vec(x[3 * gid + 1], x[3 * gid + 2], x[3 * gid + 0])

/-- `y = A x` for `A` in CSR form: row `gid` has the entries `rowptr[gid] … rowptr[gid + 1] - 1`. -/
def spmv : ElemKernel .real := kernel% [rowptr : int, col : int, val, x] =>
  let mut acc : real := 0
  for k in [rowptr[gid] : rowptr[gid + 1]] do
    acc := acc + val[k] * x[col[k]]
  return acc

/-- A table of unsigned integers: every entry mixed with the index. -/
def hashed : ElemKernel .real := kernel% [t : u32] =>
  let h := (t[gid] ^^^ u32(gid)) * 2654435761
  return ureal(h >>> 8)

/-- The stiffness matrix of every triangle of a mesh: `tri[t, a]` is node `a` of triangle `t`. -/
def meshK : ElemKernel (.mat 3 3) := kernel% [X : real[2], tri[_nt, _three] : int] : real[3, 3] =>
  let p0 := X[tri[gid, 0]]
  let p1 := X[tri[gid, 1]]
  let p2 := X[tri[gid, 2]]
  let J : real[2, 2] := [[p1[0] - p0[0], p2[0] - p0[0]], [p1[1] - p0[1], p2[1] - p0[1]]]
  let Ji := inv(J)
  let G : real[3, 2] := [[0.0 - Ji[0, 0] - Ji[1, 0], 0.0 - Ji[0, 1] - Ji[1, 1]], [Ji[0, 0], Ji[0, 1]],
    [Ji[1, 0], Ji[1, 1]]]
  return (abs(det(J)) * 0.5) * matmul(G, transpose(G))

/-- Small arrays of integers (`Lib/IVec.lean`): components set and read at literal and at computed indices, also
outside the array. -/
def ivecOps : ElemKernel .real := kernel% =>
  let p : int[3] := ivec(gid, gid * 2, 7)
  let mut q : int[3] := p + ivec(1, 1, 1)
  q[gid % 3] := 100
  let k := q[(gid + 1) % 3]
  let r := p * q
  let s := q - p
  q[1] := q[1] + 5
  return real(q[0] + q[1] + q[2] + k + r[2] - s[1] + q[5] + q[gid - 7])

/-- Unsigned arithmetic with a `u32` parameter (`Lib/UInt.lean`). -/
def wangHash : ElemKernel .real := kernel% (seed : u32) =>
  let mut h : u32 := u32(gid) ^^^ seed
  h := (h ^^^ 61) ^^^ (h >>> 16)
  h := h * 9
  h := h ^^^ (h >>> 4)
  h := h * 668265261
  h := h ^^^ (h >>> 15)
  return ureal(h) * 2.3283064365386963e-10

/-- 64-bit unsigned arithmetic. -/
def xorshift : ElemKernel .real := kernel% =>
  let mut s : u64 := u64(gid) * 6364136223846793005 + 1442695040888963407
  s := s ^^^ (s >>> 12)
  s := s ^^^ (s <<< 25)
  s := s ^^^ (s >>> 27)
  s := s * 2685821657736338717
  return ureal(narrow(s >>> 32))

/-- What C leaves undefined on unsigned integers: `/ 0`, `% 0`, a shift by 37, and comparisons. -/
def edges : ElemKernel .real := kernel% =>
  let a : u32 := u32(gid) * 2654435761 + 12345
  let z : u32 := a &&& 0
  let q := a / z
  let r := a % z
  let s := a <<< 37
  let t := a >>> 32
  let c : u32 := select(a < 2147483648, 1, 2)
  return ureal(q) + ureal(r) * 2.0 + ureal(s) * 3.0 + ureal(t) * 5.0 + ureal(c)

/-- A read at an index computed with unsigned arithmetic. -/
def scramble : ElemKernel .real := kernel% [x] =>
  let k : u32 := (u32(gid) * 2654435761) % u32(len(x))
  return x[int(k)]

/-- A `bool` parameter, a `bool` local, `min`/`max` clamps. -/
def mix : ElemKernel .real := kernel% (lo hi : real) (flip : bool) [x] =>
  let mut v := min(max(x[gid], lo), hi)
  let mut j := gid * 3 - 7
  if (j > 10 && !flip) || v == lo then
    v := sqrt(abs(v)) + real(j)
  let mut far := gid >= len(x) - 5
  return select(flip || far, -v, v) * 0.5

/-- The position read on three axes and on two: neither can be the counters of the loops. -/
def mixedAxes : ElemKernel .real where
  sig := { params := [], bufs := [.real] }
  body := .ret (.rbin .add
    (.toReal (.ibin .add (.ibin .mul (.gaxis 3 1) (.litInt 100))
      (.ibin .add (.ibin .mul (.gaxis 3 0) (.litInt 10000)) (.ibin .add (.gaxis 3 2) (.ibin .mul (.gaxis 2 1) (.odim 2))))))
    (.load .here (.ibin .add (.gaxis 2 0) .gid)))

/-- **What `-ffast-math` changes** (NumLeanNativeFalse `config/*`): by the work item modulo 7, a product and a sum
(contraction), `(u + v) - v` (reassociation), `u != u` (a NaN), `u + 0` (a negative zero), `max(u, v)` (whose
text tests for a NaN), `u * 1e300 - u * 1e300` (`inf - inf`) and a sum along a loop (reassociation,
vectorisation). The host text keeps their IEEE meaning under the flags its pragmas cover
(`Dialect.bodyPragmas`) and refuses the others (`Dialect.hostGuards`); the host check compiles it under both. -/
def fastMath : ElemKernel .real := kernel% (m : int) [x, y] =>
  let u := x[gid]
  let v := y[gid]
  let k := gid % 7
  let mut acc : real := 0.0
  for j in [0 : m] do
    acc := acc + x[j] * y[j]
  return select(k == 0, u * v + u, select(k == 1, (u + v) - v, select(k == 2, select(u != u, 1.0, 0.0),
    select(k == 3, u + 0.0, select(k == 4, max(u, v), select(k == 5, u * 1e300 - u * 1e300,
      acc + exp(u) * 0.5))))))

/-- A work-group of 2 x 3 work items: every work item stores its entry of `x` to the shared array, then, in a
loop of the group, adds the entry of its neighbour (cyclically) to a private sum and to a private vector. -/
def twoSteps : Kernel :=
  kernel% (rounds gxn : int) [x] -> [out] shared [buf[6]] items [ty < 2, tx < 3] groups [gy, gx] =>
    let base := (gy * gxn + gx) * 6
    let mut acc : real := 0
    let mut hist : real[2] := vec(0.0, 0.0)
    buf[lid] := x[base + lid]
    syncgroup
    for t in [0:rounds] do
      acc := acc + buf[(lid + t) % 6]
      hist[t % 2] := hist[t % 2] + acc * real(ty * 3 + tx + 1)
      syncgroup
    out[base + lid] := acc + hist[0] - hist[1]

/-- A shared array of vectors, with a store and a load outside it: the work item `lid` stores the vector
`(x[3 gid + lid], x[3 gid + lid] + 1)` at `lid - 1` (the first one outside, dropped), and after the step stores
the dot product of the entries `lid` and `lid + 1` (the last one outside, zero) to the output. -/
def sharedVecs : Kernel where
  sig := { params := [], bufs := [.real], outs := [.real] }
  shared := [.vec 2]
  sharedSizes := [3]
  groupAxes := [3]
  body :=
    .seq
      (.step (.store .here (.ibin .sub (.param .here) (.litInt 1))
        (.vofFn (s := h(2)) fun c =>
          .rbin .add (.load (.there .here) (.ibin .add (.ibin .mul .gid (.litInt 3)) (.param .here)))
            (.toReal (.litInt (c.val : Int))))))
      (.step (.store (.there .here) (.ibin .add (.ibin .mul .gid (.litInt 3)) (.param .here))
        (.dot (.load .here (.param .here)) (.load .here (.ibin .add (.param .here) (.litInt 1))))))

/-- The parts of a shared pair exchanged: a step that loads and stores the shared array at the own entry of the work item. -/
def swapShared : Kernel := kernel% [x] -> [out] shared [s[4] : real[2]] items 4 =>
  s[lid] := vec(x[gid * 4 + lid], 7.0)
  syncgroup
  s[lid] := vec(s[lid][1], s[lid][0])
  syncgroup
  out[gid * 4 + lid] := s[lid][0] * 100.0 + s[lid][1]

/-- A work-group of 2 x 3 work items that update their own entries of two shared arrays in a loop of the group, under a
condition on what they load, and then read their neighbours'. -/
def ownShared : Kernel := kernel% [x] -> [out] shared [s[6], t[6]] items [ty < 2, tx < 3] =>
  s[lid] := x[gid * 6 + lid]
  t[lid] := real(tx - ty)
  syncgroup
  for k in [0:3] do
    if s[lid] < t[lid] then
      t[lid] := t[lid] * 0.5 + s[lid]
      s[lid] := real(k) + 0.25
    else
      s[lid] := s[lid] * 0.5 - 1.0
    syncgroup
  out[gid * 6 + lid] := s[lid] + t[(lid + 1) % 6]

end NumLean.Tests.KernelLang.Codegen
