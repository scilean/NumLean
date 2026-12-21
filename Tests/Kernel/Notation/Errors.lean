/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean

/-!
# The errors of the `kernel%` syntax (pinned)
-/

@[expose] public section

open NumLean.KernelLang

/-- error: unknown variable 'z' -/
#guard_msgs in
example : ElemKernel .real := kernel% (a : real) [x] =>
  return a * z

/-- error: type mismatch: this has type int, but real is expected -/
#guard_msgs in
example : ElemKernel .real := kernel% (a : real) (m : int) [x] =>
  return a + m

/-- error: 'x' is a buffer: read it with x[i] -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] =>
  return x

/-- error: 'a' is a parameter and cannot be assigned -/
#guard_msgs in
example : ElemKernel .real := kernel% (a : real) [x] =>
  a := 1.0
  return a

/-- error: 'g' is fixed by the launch and cannot be assigned -/
#guard_msgs in
example := kernel% [x] -> [y] items [i < 4] groups [g] =>
  g := 0
  y[4 * group + i] := x[i]

/-- error: 'k' is not mutable (a 'let' or a loop variable) and cannot be assigned -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] =>
  let mut s := 0.0
  for k in [0:3] do
    k := 2
  return s

/-- error: the kernel must end with 'return e' -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] =>
  let mut s := 0.0

/-- error: type mismatch: this has type real, but int is expected -/
#guard_msgs in
example : ElemKernel .real := kernel% (a : real) [x] =>
  return real(a % 2)

/-- error: unknown type 'float': expected real, int, bool, u32, u64 or real[n] -/
#guard_msgs in
example : ElemKernel .real := kernel% (a : float) [x] =>
  return a

/-- error: 'x' is not a relation: declare it in the header as 'x : rel[s]' -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] =>
  let mut acc : real := 0
  for (e, a) in x[gid] do
    acc := acc + 1.0
  return acc

/-- error: a grid loop needs as many names (2) as extents (2) and coordinates (1) -/
#guard_msgs in
example : ElemKernel .real := kernel% [x[ny, nx]] =>
  let mut acc : real := 0
  for (jy, jx) in grid[ny, nx](gid) do
    acc := acc + 1.0
  return acc

/-- error: 'syncgroup' under a condition: a step ends for the whole group, not for some work items -/
#guard_msgs in
example : Kernel := kernel% [x] -> [y] shared [s[4]] items 4 =>
  if lid < 2 then
    s[lid] := x[gid]
    syncgroup
  y[gid] := s[lid]

/-- error: unknown variable 'acc' -/
#guard_msgs in
example : Kernel := kernel% (n : int) [x] -> [y] shared [s[4]] items 4 =>
  let mut acc : int := 0
  for t in [0 : acc] do
    s[lid] := x[gid]
    syncgroup
  y[gid] := s[lid]

