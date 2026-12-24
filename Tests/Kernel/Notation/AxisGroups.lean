/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Util
public meta import Tests.Kernel.Util
public import Tests.Kernel.Host.JitCore

/-!
# Groups of launch axes: `@[ib < nb, i[d] < e]`

One kernel for every dimension `d`, launched over `nb :: [e₀, …, e_{d-1}]`. The case is that of SciLeanAMR (its gap amr-31): points
splatted onto the elements of the tiles of blocks in the pull form (`splatK`, the `P2GSketch` of its spike), whose per-element axes
had to be written out for one `d`.

* `splatK d` at `d = 2` has the bits of `splat2K`, the same kernel with the axes `iy < ny, ix < nx` written out;
* at `d = 1, 2, 3` its compiled code (`run`, the group `KernelLang.AxisGroups.run`) has the bits of the interpreter, at `Float32`
  and `Float64`, on a grid whose extents differ, and one launch per dimension compiles one kernel;
* the mass of the points is that of the elements (the weights of a point are a partition of unity), up to rounding;
* `cellK d`: the entry of an array over the grid, by Horner over the group: **the bounds analysis proves the load** (the
  verdict of the launch is the code without bounds tests), for every `d` of the test, and not when the array is smaller;
* `partsK d`: the group as a vector (`let j := i`), at an index of run time, at a numeral, an extent out of range (`0`);
* the errors of the front end: a name declared twice, an assignment to a group or an axis, a group where an `int` is expected.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.AxisGroups

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang
open NumLean.Tests.KernelLang.Host.JitCore (bits64 bits32 same counts since)

/-! ### The kernels -/

/-- The mass of the element `i` of the block `ib` from the points of the `3 ^ d` cells around it, with hat functions: the points of
the cell `c` of the block `b` are `cbeg[b * ncell + c], …`, the coordinates of the point `j` are `xs[j * d], …`. -/
def splatK (d : Nat) : ElemKernel .real := kernel% (ncell : int) [xs, mass, cbeg : int] @[ib < _nb, i[d] < e] =>
  let mut acc : real := 0
  for s in [0 : ↑(3 ^ d)] do
    let mut q := s
    let mut cell := 0
    let mut inside := 1
    for% a in [0:d] do
      let c := i[a] - 1 + q % 3
      q := q / 3
      cell := cell * e[a] + c
      if c < 0 || c >= e[a] then
        inside := 0
    if inside == 1 then
      for j in [cbeg[ib * ncell + cell] : cbeg[ib * ncell + cell + 1]] do
        let mut w : real := 1
        for% a in [0:d] do
          w := w * max(1.0 - abs(xs[j * ↑(d) + a] - real(i[a])), 0.0)
        acc := acc + w * mass[j]
  return acc

/-- `splatK 2` with the axes written out. -/
def splat2K : ElemKernel .real := kernel% (ncell : int) [xs, mass, cbeg : int] @[ib < _nb, iy < ny, ix < nx] =>
  let mut acc : real := 0
  for s in [0:9] do
    let cy := iy - 1 + s % 3
    let cx := ix - 1 + s / 3 % 3
    if cy >= 0 && cy < ny && cx >= 0 && cx < nx then
      let cell := cy * nx + cx
      for j in [cbeg[ib * ncell + cell] : cbeg[ib * ncell + cell + 1]] do
        let wy := max(1.0 - abs(xs[j * 2] - real(iy)), 0.0)
        let wx := max(1.0 - abs(xs[j * 2 + 1] - real(ix)), 0.0)
        acc := acc + wy * wx * mass[j]
  return acc

/-- The entry of an array over the grid `nb × e`. -/
def cellK (d : Nat) : ElemKernel .real := kernel% [x] @[ib < _nb, i[d] < e] =>
  let mut p := ib
  for% a in [0:d] do
    p := p * e[a] + i[a]
  return x[p] * 2.0

/-- The group as a vector and by its components. -/
def partsK (d : Nat) : ElemKernel .real := kernel% (m : int) @[ib < _nb, i[d] < e] =>
  let j := i
  let mut s := 0
  for a in [0:m] do
    s := s * 10 + j[a]
  return real(s * 100 + i[0] * 10 + e[5]) + real(ib) * 0.5

/-! ### Data: the points of `nb` blocks of the extents `es`, sorted by cell -/

/-- The extents of the tiles at the dimension `d`: `5, 4, 6`, the first `d` of them. -/
def extents (d : Nat) : List Nat := [5, 4, 6].take d

/-- The number of blocks. -/
def blocks : Nat := 7

/-- The number of points of a cell: `0`, `1` or `2`, none in the last cell of an axis (a point there has a part of its mass outside). -/
def pointsOf (es : List Nat) (b c : Nat) : Nat :=
  if ((Axes.digits es c).zip es).any (fun (i, n) => i + 1 == n) then 0 else (b * 5 + c * 3) % 3

/-- The points in the order of the cells, `(cell, number in the cell)`, and the beginnings of the cells. -/
def binned (es : List Nat) : Array (Nat × Nat) × Array Nat := Id.run do
  let mut pts := #[]
  let mut beg := #[0]
  for b in [0:blocks] do
    for c in [0:es.prod] do
      for k in [0:pointsOf es b c] do pts := pts.push (c, k)
      beg := beg.push pts.size
  return (pts, beg)

/-- The coordinates of the points at the dimension of `es`. -/
def coordinates (es : List Nat) : Array Float :=
  (binned es).1.flatMap fun (c, k) =>
    ((Axes.digits es c).mapIdx fun a i => i.toFloat + ((c * 37 + k * 11 + a * 5) % 97).toFloat / 97.0).toArray

/-- The masses of the points. -/
def masses (es : List Nat) : Array Float := (Array.range (binned es).1.size).map fun j => 1.0 + (Util.g64 5 j).abs

/-- The beginnings of the cells as an integer tensor. -/
def begins (es : List Nat) : Int32^[(binned es).2.size] := Tensor.ofFn fun i => Int32.ofNat (binned es).2[i]!

/-- `splatK d` at `Float64` by the backend `ops`. -/
def splat64 (ops : KernelOps Float64) (d : Nat) : Array UInt64 :=
  letI := ops
  let es := extents d
  let b := begins es
  bits64 ((splatK d).runFlat (((es.prod : Nat) : Int), ())
    (v64 (coordinates es), v64 (masses es), AnyBuf.ofInt32Ranged b, ()) (blocks :: es))

/-- `splatK d` at `Float32` by the backend `ops`. -/
def splat32 (ops : KernelOps Float32) (d : Nat) : Array UInt64 :=
  letI := ops
  let es := extents d
  let b := begins es
  bits32 ((splatK d).runFlat (((es.prod : Nat) : Int), ())
    (v32 ((coordinates es).map (·.toFloat32)), v32 ((masses es).map (·.toFloat32)), AnyBuf.ofInt32Ranged b, ()) (blocks :: es))

/-- `splat2K` at `Float64` on tiles of two extents `es`. (An argument, so that no launch is a closed term, which would run whenever
the program of the tests starts.) -/
def splatWritten (es : List Nat) : Array UInt64 :=
  let b := begins es
  bits64 (splat2K.runFlat (((es.prod : Nat) : Int), ())
    (v64 (coordinates es), v64 (masses es), AnyBuf.ofInt32Ranged b, ()) (blocks :: es))

/-- The verdict of the launch of `cellK d` over `blocks` tiles on an array of `size` entries. -/
def cellVerdict (d size : Nat) : Host.Verdict :=
  let x : Float64^[size] := Tensor.ofFn fun i => Util.g64 1 i.val
  let g := blocks :: extents d
  Host.verdict (cellK d).toKernel () (AnyBuf.ofTensor x, ()) g [g.prod] true

-- every one of them has compiled code on the host
#guard [1, 2, 3].all fun d => [splatK d, cellK d, partsK d].all (·.toKernel.codegenIssues.isEmpty)

-- the load of `cellK` is in bounds, for an array that has the grid; not for a smaller one
#guard [0, 1, 2, 3].all fun d => cellVerdict d (blocks * (extents d).prod) == .i64In
#guard [1, 2, 3].all fun d => cellVerdict d (blocks * (extents d).prod - 1) == .i64

/-- **The group**: the compiled code against the interpreter. -/
def run : IO Unit := do
  let base ← counts
  for d in [1, 2, 3] do
    let es := extents d
    let got := splat64 inferInstance d
    same s!"axis groups: the splat at Float64, d = {d}" got (splat64 instKernelOpsDefault d)
    same s!"axis groups: the splat at Float32, d = {d}" (splat32 inferInstance d)
      (splat32 instKernelOpsDefault d)
    if d == 2 then same "axis groups: the axes written out, d = 2" got (splatWritten es)
    let total := (masses es).foldl (· + ·) 0.0
    let sum := (got.map Float.ofBits).foldl (· + ·) 0.0
    unless total > 10 && (sum - total).abs ≤ 1e-12 * total do
      throw <| IO.userError s!"axis groups: d = {d}: the mass {sum} of the elements, {total} of the points"
    let n := blocks * es.prod
    let x : Float64^[n] := Tensor.ofFn fun i => Util.g64 1 i.val
    same s!"axis groups: the entry of the grid, d = {d}"
      (bits64 ((cellK d).runFlat () (AnyBuf.ofTensor x, ()) (blocks :: es))) (bits64 (Tensor.ofFn fun i => x[i] * 2.0 : Float64^[n]))
    -- the components, against the digits of the position
    let parts : Array UInt64 := (Array.range n).map fun g =>
      let i := Axes.digits es (g % es.prod)
      let s := (List.range 3).foldl (fun s a => s * 10 + i.getD a 0) 0
      ((s * 100 + i.getD 0 0 * 10).toFloat + (g / es.prod).toFloat * 0.5).toBits
    same s!"axis groups: the components, d = {d}" (bits64 ((partsK d).runFlat ((3 : Int), ()) () (blocks :: es))) parts
  let (c, l) ← since base
  -- per dimension the splat at two scalars, `cellK` and `partsK`; and `splat2K`
  unless c + l == 13 do throw <| IO.userError s!"axis groups: compiled {c}, loaded {l}, expected 13 kernels"
  IO.println s!"axis groups: d = 1, 2, 3: compiled {c}, loaded {l}; the bits of the interpreter; the mass is kept"

/-! ### Errors -/

/-- error: 'i' is declared twice -/
#guard_msgs in
example : ElemKernel .real := kernel% [i] @[i[2] < e] => return 0.0

/-- error: 'i' is declared twice -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] @[i[2] < i] => return 0.0

/-- error: 'e' is declared twice -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] @[i[2] < e, e < n] => return 0.0

/-- error: 'i' is a group of axes of the launch and cannot be assigned -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] @[i[2] < e] =>
  i := 0
  return 0.0

/-- error: 'e' is a group of axes of the launch and cannot be assigned -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] @[i[2] < e] =>
  e[0] := 3
  return 0.0

/-- error: 'ib' is not mutable (a 'let' or a loop variable) and cannot be assigned -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] @[ib < nb, i[2] < e] =>
  ib := 0
  return 0.0

/-- error: type mismatch: this has type an integer vector, but int is expected -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] @[i[2] < e] => return x[i]

end NumLean.Tests.KernelLang.AxisGroups
