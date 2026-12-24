/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Util
public meta import Tests.Kernel.Util

/-!
# Fragments: `kernel_frag` and `splice%`

* `cellAt3` loads the cell `j` of a buffer of three scalars per cell into `c`; `loads3` the cells around `gid`
  on a periodic grid into `a`, `b`, `c` (it splices `cellAt3` three times, renaming its result by a `let`);
* `smoothK` splices `loads3` in a kernel, `smoothOfK` the same with other names for the parameter and the buffer;
  `smoothLongK` is the kernel written out; `sumNbK` splices a fragment twice in a kernel function;
* `smoothK_body`: a spliced kernel is the kernel written out, as IR (`rfl`);
* the errors of a splice: an unknown fragment, a wrong number of names, an error inside the fragment;
* `run` (the group `KernelLang.NotationFragments.run`): the kernels on the host at `Float64`, the same bits as the
  kernel written out, 1000 cells.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.NotationFragments

open NumLean NumLean.KernelLang NumLean.Tensor NumLean.Tests.KernelLang

/-- The cell `j` of `u`, in `c`. -/
kernel_frag cellAt3 (j : int) [u] =>
  let c := vec(u[3 * j], u[3 * j + 1], u[3 * j + 2])

/-- The cells `gid - 1`, `gid`, `gid + 1` of `u` on a periodic grid of `n` cells, in `a`, `b`, `c`. -/
kernel_frag loads3 (n : int) [u] =>
  let jm1 := (gid - 1 + n) % n
  let jp1 := (gid + 1) % n
  splice% cellAt3(jm1, u)
  let a := c
  splice% cellAt3(gid, u)
  let b := c
  splice% cellAt3(jp1, u)

/-- A three-point smoothing of the cells. -/
@[kernel_body] def smoothK : ElemKernel (.vec 3) := kernel% (n : int) [u] : real[3] =>
  splice% loads3(n, u)
  return (a + b) + (b + c)

/-- The same, with other names for the parameter and the buffer. -/
def smoothOfK : ElemKernel (.vec 3) := kernel% (m : int) [v] : real[3] =>
  splice% loads3(m, v)
  return (a + b) + (b + c)

/-- The kernel written out. -/
@[kernel_body] def smoothLongK : ElemKernel (.vec 3) := kernel% (n : int) [u] : real[3] =>
  let jm1 := (gid - 1 + n) % n
  let jp1 := (gid + 1) % n
  let c := vec(u[3 * jm1], u[3 * jm1 + 1], u[3 * jm1 + 2])
  let a := c
  let c := vec(u[3 * gid], u[3 * gid + 1], u[3 * gid + 2])
  let b := c
  let c := vec(u[3 * jp1], u[3 * jp1 + 1], u[3 * jp1 + 2])
  return (a + b) + (b + c)

/-- A spliced kernel is the kernel written out. -/
theorem smoothK_body : smoothK.body = smoothLongK.body := rfl

/-- The first scalar of the cell `j` of `u`, in `r`. -/
kernel_frag readAt (j : int) [u] =>
  let r := u[3 * j]

/-- The first scalars of the cells `j` and `j + 1`, summed: a fragment in a kernel function. -/
kernel_fn sumNbK [u] (j : int) : real where
  spec := u.read (3 * j) + u.read (3 * (j + 1))
  impl :=
    splice% readAt(j, u)
    let x := r
    let j1 := j + 1
    splice% readAt(j1, u)
    return x + r
  correct := by
    intro R _ Rt _ S Γ c ρ bs xs ds
    simp only [Stmt.eval, kernel_eval, IBin.eval]

/-- error: unknown kernel fragment 'nope' (declared with 'kernel_frag') -/
#guard_msgs in
example : ElemKernel .real := kernel% [u] =>
  splice% nope(u)
  return 0.0

/-- Adds one through a local `t` of its own. -/
kernel_frag addOne (x : real) =>
  let t := 1.0
  let r := x + t

/-- A loop variable and a summation index are locals of a fragment too. -/
kernel_frag sumTo (x : real) [v] =>
  let mut acc := x
  for i in [0:3] do
    acc := acc + v[i]
  let s := sum% k in [0:3], v[k]

-- the caller's `t` would be the fragment's: refused (it computed `1.0 + 1.0`)
/-- error: 't' is a local of the fragment 'addOne': give it another name -/
#guard_msgs in
example : ElemKernel .real := kernel% [u] =>
  let t := u[gid]
  splice% addOne(t)
  return r

/-- error: 'i' is a local of the fragment 'sumTo': give it another name -/
#guard_msgs in
example : ElemKernel .real := kernel% [u] =>
  let i := u[gid]
  splice% sumTo(i, u)
  return acc + s

/-- error: 'k' is a local of the fragment 'sumTo': give it another name -/
#guard_msgs in
example : ElemKernel .real := kernel% [u] =>
  let k := u[gid]
  splice% sumTo(k, u)
  return acc + s

/-- Adds to `x` a `y` that it sets itself (an in/out header name). -/
kernel_frag addTo (x : real) (y : real) =>
  let y := 2.0
  let r := x + y

-- one name for `x` and for `y`, which the fragment binds: `x` would read `2.0`; refused
/-- error: 'a' is given for both 'x' and 'y', and the fragment 'addTo' binds 'y': give them different names -/
#guard_msgs in
example : ElemKernel .real := kernel% [u] =>
  let a := u[gid]
  splice% addTo(a, a)
  return r

/-- Two header names read only: one name for both is allowed. -/
kernel_frag addBoth (x y : real) =>
  let r := x + y

example : (kernel% [u] =>
      let a := u[gid]
      splice% addBoth(a, a)
      return r : ElemKernel .real).body =
    (kernel% [u] =>
      let a := u[gid]
      let r := a + a
      return r : ElemKernel .real).body := rfl

/-- A Lean constant bounding a range. -/
def rangeN : Nat := 3

/-- `x` plus the sum of the first `rangeN` scalars of `v`. -/
kernel_frag addSumN (x : real) [v] =>
  let s := x + sum% k in [0:rangeN], v[k]

-- `rangeN` in the range is a Lean constant, not a local of the fragment: a caller's local of that name is accepted
example : ElemKernel .real := kernel% [u] =>
  let rangeN := u[gid]
  splice% addSumN(rangeN, u)
  return s

/-- With another name it is the intended kernel. -/
example : (kernel% [u] =>
      let w := u[gid]
      splice% addOne(w)
      return r : ElemKernel .real).body =
    (kernel% [u] =>
      let w := u[gid]
      let t := 1.0
      let r := w + t
      return r : ElemKernel .real).body := rfl

/-- error: the fragment 'cellAt3' takes 2 name(s) ([j, u]), this gives 1 -/
#guard_msgs in
example : ElemKernel .real := kernel% [u] =>
  splice% cellAt3(u)
  return 0.0

/-- error: unknown variable 'w' -/
#guard_msgs in
example : ElemKernel .real := kernel% [u] =>
  splice% readAt(gid, w)
  return r

/-- The host launches at `Float64`: the entries that differ from the kernel written out. -/
def mismatches (n : Nat) : Nat :=
  let xs : Array Float64 := Array.ofFn fun i : Fin (3 * n) => Util.g64 13 i.val
  let ins : Ins Float64 [Ty.real] := (v64 xs, ())
  let long := (smoothLongK.runFlat ((n : Int), ()) ins [n]).data.toArray
  mism64 (smoothK.runFlat ((n : Int), ()) ins [n]).data.toArray long +
    mism64 (smoothOfK.runFlat ((n : Int), ()) ins [n]).data.toArray long

def run : IO Unit := do
  for n in [1, 4, 1000] do
    let m := mismatches n
    check (m == 0) s!"NotationFragments: n = {n}: {m} entries differ from the kernel written out"

#eval run

end NumLean.Tests.KernelLang.NotationFragments
