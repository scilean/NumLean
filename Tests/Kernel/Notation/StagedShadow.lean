/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# A name that is a staged variable and something else

The variable of a staged loop, sum or vector (`for% a in [0:d]`) and a local, a parameter or an axis of the same name: the one
declared further inside is meant (`Elab.findStaged`), at every place that takes an index known when the kernel is built. Each kernel
has the body of a twin whose names are all different.

* a local inside the staged loop: `i[a]` of a group of axes, `v[a]` of a vector of integers or reals, `M[a, b]`, `v[a] := …`;
* the staged variable inside a local, a parameter, a group of axes and an axis, and inside another staged one;
* the counter of a loop of the whole group (one with a `syncgroup`), a parameter of the code inside, against a staged variable and a local;
* the errors: an exponent that is a local, an assignment to a staged variable.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.StagedShadow

open NumLean.KernelLang NumLean

-- the names that are hidden are not used
set_option linter.unusedVariables false

/-! ### A local inside -/

example : (kernel% @[i[2] < e] =>
      let mut s : real := 0
      for% a in [0:1] do
        let a := 1
        s := s + real(i[a])
      return s : ElemKernel .real).body =
    (kernel% @[i[2] < e] =>
      let mut s : real := 0
      for% a in [0:1] do
        let q := 1
        s := s + real(i[q])
      return s : ElemKernel .real).body := rfl

example : (kernel% (v : int[2]) (w : real[2]) (M : real[2, 2]) [x] =>
      let mut s : real := 0
      for% a in [0:1] do
        let a := 1
        s := s + real(v[a]) + w[a] + M[a, 0]
      return s : ElemKernel .real).body =
    (kernel% (v : int[2]) (w : real[2]) (M : real[2, 2]) [x] =>
      let mut s : real := 0
      for% a in [0:1] do
        let q := 1
        s := s + real(v[q]) + w[q] + M[q, 0]
      return s : ElemKernel .real).body := rfl

example : (kernel% [x] =>
      let mut v : int[2] := 0
      for% a in [0:1] do
        let a := 1
        v[a] := 5
      return real(v[0]) : ElemKernel .real).body =
    (kernel% [x] =>
      let mut v : int[2] := 0
      for% a in [0:1] do
        let q := 1
        v[q] := 5
      return real(v[0]) : ElemKernel .real).body := rfl

/-! ### The staged variable inside -/

example : (kernel% (a : int) (v : real[2]) [x] =>
      let b := 7
      return sum% a in [0:2], sum% b in [0:2], (v[a] * real(a) + v[b] * real(b)) : ElemKernel .real).body =
    (kernel% (a : int) (v : real[2]) [x] =>
      let b := 7
      return sum% p in [0:2], sum% q in [0:2], (v[p] * real(p) + v[q] * real(q)) : ElemKernel .real).body := rfl

example : (kernel% @[i[2] < e] => return sum% e in [0:2], (real(i[e]) * real(e)) : ElemKernel .real).body =
    (kernel% @[i[2] < e] => return sum% q in [0:2], (real(i[q]) * real(q)) : ElemKernel .real).body := rfl

example : (kernel% [x[m, n]] @[i < ni, j < nj] => return sum% j in [0:2], x[i, j] : ElemKernel .real).body =
    (kernel% [x[m, n]] @[i < ni, j < nj] => return sum% q in [0:2], x[i, q] : ElemKernel .real).body := rfl

example : (kernel% (v : real[2]) [x] => return sum% a in [0:2], sum% a in [0:2], (v[a] * real(a)) : ElemKernel .real).body =
    (kernel% (v : real[2]) [x] => return sum% p in [0:2], sum% q in [0:2], (v[q] * real(q)) : ElemKernel .real).body := rfl

/-! ### The counter of a loop of the whole group -/

example : (kernel% [x] -> [out] shared [s[4]] items 4 =>
      let mut acc : real := 0
      for% t in [0:2] do
        for t in [0:3] do
          acc := acc + real(t)
          syncgroup
      out[gid * 4 + lid] := acc) =
    (kernel% [x] -> [out] shared [s[4]] items 4 =>
      let mut acc : real := 0
      for% t in [0:2] do
        for q in [0:3] do
          acc := acc + real(q)
          syncgroup
      out[gid * 4 + lid] := acc) := rfl

-- and a staged loop inside it, and a local outside it
example : (kernel% [x] -> [out] shared [s[4]] items 4 =>
      let mut acc : real := 0
      let u : real := 7
      for t in [0:3] do
        for% t in [0:2] do
          acc := acc + real(t)
          syncgroup
      for u in [0:3] do
        acc := acc + real(u)
        syncgroup
      out[gid * 4 + lid] := acc) =
    (kernel% [x] -> [out] shared [s[4]] items 4 =>
      let mut acc : real := 0
      let u : real := 7
      for t in [0:3] do
        for% q in [0:2] do
          acc := acc + real(q)
          syncgroup
      for p in [0:3] do
        acc := acc + real(p)
        syncgroup
      out[gid * 4 + lid] := acc) := rfl

/-! ### Errors -/

/-- error: an exponent is a numeral, the variable of a staged loop or ↑(n), a Lean natural -/
#guard_msgs in
example : ElemKernel .real := kernel% (w : real) [x] =>
  let mut s : real := 0
  for% a in [0:2] do
    let a := 1
    s := s + w ^ a
  return s

/-- error: 'a' is the variable of a staged loop and cannot be assigned -/
#guard_msgs in
example : ElemKernel .real := kernel% [x] =>
  let mut a := 0
  for% a in [0:2] do
    a := 1
  return real(a)

end NumLean.Tests.KernelLang.StagedShadow
