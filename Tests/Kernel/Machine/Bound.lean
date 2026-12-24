/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Kernel.Machine.Util
public meta import Tests.Kernel.Machine.Util
public import NumLean.Kernel.Machine.BoundLemmas
public meta import NumLean.Kernel.Machine.BoundLemmas
public import NumLean.Kernel.Lib.Gemm.Tiled
public meta import NumLean.Kernel.Lib.Gemm.Tiled
public import NumLean.Kernel.Lib.Gemm.Entry
public meta import NumLean.Kernel.Lib.Gemm.Entry
public import NumLean.Kernel.Lib.Gather
public meta import NumLean.Kernel.Lib.Gather
public import NumLean.Kernel.Lib.Update.Layout
public meta import NumLean.Kernel.Lib.Update.Layout
public import NumLean.Kernel.Lib.Reduce
public meta import NumLean.Kernel.Lib.Reduce
public import NumLean.Kernel.Lib.Reduce.Lanes
public meta import NumLean.Kernel.Lib.Reduce.Lanes
public import NumLean.Kernel.Lib.Update
public meta import NumLean.Kernel.Lib.Update
public import Tests.Kernel.Lib.Examples.Blas
public meta import Tests.Kernel.Lib.Examples.Blas
public import Tests.Kernel.Lib.Examples.Gemv
public meta import Tests.Kernel.Lib.Examples.Gemv
public import Tests.Kernel.Lib.Examples.Update
public meta import Tests.Kernel.Lib.Examples.Update
public import Tests.Kernel.Lib.Examples.Slice
public meta import Tests.Kernel.Lib.Examples.Slice
public import Tests.Kernel.Lib.Examples.Reduce
public meta import Tests.Kernel.Lib.Examples.Reduce
public import Tests.Kernel.Lib.Examples.Gemm
public meta import Tests.Kernel.Lib.Examples.Gemm

/-!
# The bound of a kernel: the kernels of `Lib/` and the test of a launch

Checks of `Kernel.bound` and `Kernel.width` (`NumLean/Kernel/Machine/Bound.lean`), by evaluation:

* every kernel of `Lib/` and of the examples of the tests (`Tests/Kernel/Lib/Examples/`) has a polynomial: the
  per-element kernels and the store kernels through `toKernel`, the work-group programs as they are;
* a kernel that remembers a loop variable has one, and so has one that counts in a loop (`init + trips * step`);
  one that doubles a variable in a loop has none;
* a value known without the numbers of a launch keeps its sign; a small array of integers and the result of a
  primitive have a bound when the arguments are literal intervals;
* `Kernel.width` gives 32-bit integers for a small launch, 64-bit ones for a launch whose indices pass `2 ^ 31`,
  and nothing for one whose indices pass `2 ^ 63`;
* the range of a buffer of integers decides the width of a kernel that loads its indices from it;
* the index of a group along the first axis is bounded by the extent of that axis, not by the number of groups.

The launches are described by their numbers only (`BufView`s with a size and no data): the test of a launch
reads nothing else.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.MachineBound

open NumLean NumLean.KernelLang NumLean.Tests.KernelLang.MachineUtil
open NumLean.Tests.KernelLang.Examples

/-! ### Every kernel of `Lib/` and of the examples has a polynomial -/

#guard vecMat.toKernel.bound.isSome
#guard outerK.toKernel.bound.isSome
#guard axpyK.toKernel.bound.isSome
#guard addK.toKernel.bound.isSome
#guard subK.toKernel.bound.isSome
#guard negK.toKernel.bound.isSome
#guard scalK.toKernel.bound.isSome
#guard gemv.toKernel.bound.isSome
#guard gemmBatch.toKernel.bound.isSome
#guard sliceK.toKernel.bound.isSome
#guard (List.range 5).all fun r => (gatherN r).toKernel.bound.isSome

#guard axpyS.toKernel.bound.isSome
#guard scalS.toKernel.bound.isSome
#guard mulS.toKernel.bound.isSome
#guard axpySelfS.toKernel.bound.isSome
#guard gemvS.toKernel.bound.isSome
#guard gerS.toKernel.bound.isSome
#guard placeS.toKernel.bound.isSome
#guard (List.range 5).all fun r => (updN .axpy r).toKernel.bound.isSome
#guard (List.range 5).all fun r => (gerN r).toKernel.bound.isSome
#guard (List.range 5).all fun r => (updN .set r).toKernel.bound.isSome
#guard (List.range 5).all fun r => (updN .xpby r).toKernel.bound.isSome

#guard (sumLanes 4).bound.isSome
#guard (dotLanes 4).bound.isSome
#guard (sumLanesN 4 2).bound.isSome
#guard (gemmTiled 16).bound.isSome
#guard (gemmReg 4 4 2 2 4).bound.isSome
#guard (gemmReg 4 4 2 2 4 (v := 2)).bound.isSome

/-- A kernel of one step without private variables: it stores `1` at the index `e`. -/
def storeAt (e : Expr (stepSig { params := [.int], bufs := [], outs := [.real] } [] 0) [] .int) : Kernel where
  sig := { params := [.int], bufs := [], outs := [.real] }
  shared := []
  sharedSizes := []
  groupAxes := []
  body := .step (.store .here e (.litNat 1))

/-- The maximum of two integers as a primitive with a range rule on intervals (as `imaxP` of the tests of
`Lib/`). -/
def imaxF : Prim [.int, .int] .int where
  name := "imax"
  spec xs := if xs.1 < xs.2.1 then xs.2.1 else xs.1
  range rs :=
    match rs ⟨0, by decide⟩, rs ⟨1, by decide⟩ with
    | some a, some b => some ⟨max a.lo b.lo, max a.hi b.hi⟩
    | _, _ => none
  range_sound := by
    intro R _ Rt _ v rs h _
    have h0 := h ⟨0, by decide⟩
    have h1 := h ⟨1, by decide⟩
    rcases ha : rs ⟨0, by decide⟩ with _ | a <;> rcases hb : rs ⟨1, by decide⟩ with _ | b <;>
      simp only [ha, hb] at h0 h1 ⊢ <;> try exact Range.Lemmas.InR.none _ _
    have key : ∀ p q : Int, a.lo ≤ p ∧ p ≤ a.hi → b.lo ≤ q ∧ q ≤ b.hi →
        max a.lo b.lo ≤ (if p < q then q else p) ∧ (if p < q then q else p) ≤ max a.hi b.hi := by
      intro p q hp hq
      split <;> omega
    exact key _ _ h0 h1

/-- The two arguments of a call of `imaxF`. -/
def args2 {S : Sig} {Γ : List Ty} (a b : Expr S Γ .int) : (i : Fin 2) → Expr S Γ ([Ty.int, Ty.int].get i)
  | ⟨0, _⟩ => a
  | ⟨1, _⟩ => b

/-- A kernel of one step with one private `int[3]` set to `e`, which stores `1` at the index `0`. -/
def oneStepArr (e : Expr (stepSig { params := [.int], bufs := [], outs := [.real] } [] 0) [] (.iarr h(3))) : Kernel where
  sig := { params := [.int], bufs := [], outs := [.real] }
  shared := []
  sharedSizes := []
  groupAxes := []
  body := .letMut e (.step (.store .here (.litInt 0) (.litNat 1)))

/-! ### Loops: a remembered index, a counter, a doubled variable -/

/-- A kernel of one step with one private `int`, for the programs below. -/
def oneStep (s : Stmt (stepSig { params := [.int], bufs := [], outs := [.real] } [] 0) [.int]) : Kernel where
  sig := { params := [.int], bufs := [], outs := [.real] }
  shared := []
  sharedSizes := []
  groupAxes := []
  body := .letMut (.litInt 0) (.step s)

/-- `for i in [0:n] do c := c + 1`: a counter. -/
def counter : Kernel :=
  oneStep (.forRange (.litInt 0) (.param (.there .here))
    (.assign (.there .here) (.ibin .add (.var (.there .here)) (.litInt 1))))

/-- `for i in [0:n] do c := i`: the variable `c` is below `n`. -/
def lastIndex : Kernel :=
  oneStep (.forRange (.litInt 0) (.param (.there .here)) (.assign (.there .here) (.var .here)))

/-- `for i in [0:n] do (if i < 3 then c := c + i * i else c := c - 2); c := 7 + c`: a counter with steps in the
branches of an `if` and in a sequence. -/
def counterSteps : Kernel :=
  oneStep (.forRange (.litInt 0) (.param (.there .here))
    (.seq
      (.ite (.icmp .lt (.var .here) (.litInt 3))
        (.assign (.there .here) (.ibin .add (.var (.there .here)) (.ibin .mul (.var .here) (.var .here))))
        (.assign (.there .here) (.ibin .sub (.var (.there .here)) (.litInt 2))))
      (.assign (.there .here) (.ibin .add (.litInt 7) (.var (.there .here))))))

/-- `for i in [0:4] do c := c + 3`: a counter in a loop with literal ends, used as an index afterwards. -/
def counterLit : Kernel :=
  oneStep (.seq
    (.forRange (.litInt 0) (.litInt 4) (.assign (.there .here) (.ibin .add (.var (.there .here)) (.litInt 3))))
    (.store .here (.var .here) (.litNat 1)))

/-- `for i in [0:n] do c := c + (c + 1)`: the step depends on the variable. -/
def doubling : Kernel :=
  oneStep (.forRange (.litInt 0) (.param (.there .here))
    (.assign (.there .here) (.ibin .add (.var (.there .here)) (.ibin .add (.var (.there .here)) (.litInt 1)))))

/-- `for i in [0:n] do c := 2 * c + 1`: not a step. -/
def affine : Kernel :=
  oneStep (.forRange (.litInt 0) (.param (.there .here))
    (.assign (.there .here) (.ibin .add (.ibin .mul (.litInt 2) (.var (.there .here))) (.litInt 1))))

/-- `for i in [0:n] do (for j in [0:n] do c := c + 1)`: a counter of the inner loop only. -/
def nested : Kernel :=
  oneStep (.forRange (.litInt 0) (.param (.there .here))
    (.forRange (.litInt 0) (.param (.there .here))
      (.assign (.there (.there .here)) (.ibin .add (.var (.there (.there .here))) (.litInt 1)))))

/-- The polynomial of a kernel at the launch of one group with the parameter `n` and one output element. The
polynomial is the coefficient-wise maximum of the bounds of the integers: here the greatest constant of the code,
plus `groups + osize` (the numbers a backend addresses, `1 + 1`), plus the terms in `n`. -/
def valAt (k : Kernel) (hp : k.sig.params = [.int]) (hb : k.sig.bufs = []) (n : Int) : Option Nat :=
  k.bound.map fun p => p.eval (k.atoms (R := Float32) (hp ▸ (n, ())) (hb ▸ ()) [1] [1] [])

#guard lastIndex.bound.isSome
#guard counter.bound.isSome
#guard counterSteps.bound.isSome
#guard counterLit.bound.isSome
#guard doubling.bound.isNone
#guard affine.bound.isNone
#guard nested.bound.isNone
-- the counter of at most `n` iterations of step `1` from `0` is at most `n`, and `c + 1` at most `n + 1`
#guard valAt counter rfl rfl 1000 == some (1000 + 1 + 2)
#guard valAt counter rfl rfl 0 == some (0 + 1 + 2)
-- four iterations of step `3`: the counter is at most `12`, and `c + 3` at most `15`
#guard valAt counterLit rfl rfl 5 == some (15 + 2 + 5)
-- a step is at most `n * n + 2 + 7` (the coefficient-wise maximum of `i * i` and `2`, then `7`), over at most `n`
-- iterations: the counter is at most `n ^ 3 + 9 n`
#guard valAt counterSteps rfl rfl 10 == some (10 ^ 3 + 10 ^ 2 + 9 * 10 + 9 + 2)
#guard counter.width (R := Float32) ((1000 : Int), ()) () [1] [1] [] == some .i32
#guard counter.width (R := Float32) ((2 ^ 40 : Int), ()) () [1] [1] [] == some .i64

/-! ### Literal intervals: signs, small arrays of integers, primitives -/

-- `3 - 5` is `-2`: the greatest magnitude of the kernel is `5`
#guard valAt (storeAt (.ibin .sub (.litInt 3) (.litInt 5))) rfl rfl 0 == some (5 + 2)
-- `(3 - 5) * (0 - 4)` is `8`
#guard valAt (storeAt (.ibin .mul (.ibin .sub (.litInt 3) (.litInt 5)) (.ibin .sub (.litInt 0) (.litInt 4)))) rfl rfl 0
  == some (8 + 2)

-- the rule is asked with the literal intervals of the arguments: `max (2 - 9) 4 = 4`, and `9` is the greatest
#guard valAt (storeAt (.call imaxF (args2 (.ibin .sub (.litInt 2) (.litInt 9)) (.litInt 4)))) rfl rfl 0 == some (9 + 2)
-- an argument that depends on a number of the launch has no literal interval: no polynomial
#guard (storeAt (.call imaxF (args2 (.ibin .sub .gid (.litInt 5)) (.litInt 3)))).bound.isNone
-- the analysis of the launch asks the rule with `[-5, groups - 6]` and `[3, 3]`
#guard (storeAt (.call imaxF (args2 (.ibin .sub .gid (.litInt 5)) (.litInt 3)))).boundAt (R := Float32)
  ((0 : Int), ()) () [100] [100] [] == some 100
#guard (storeAt (.call imaxF (args2 (.ibin .sub .gid (.litInt 5)) (.litInt 3)))).widthAt (R := Float32)
  ((0 : Int), ()) () [100] [100] [] == some .i32
-- a small array of integers: the zero array is a literal, and so is a choice between two of them
#guard valAt
  (oneStepArr (.select (.icmp .lt .gid (.litInt 1)) .izero .izero)) rfl rfl 0 == some (1 + 2)

/-! ### The test of a launch -/

/-- The width of a launch of `gemv` (`y[i] = Σ_k A[i K + k] x[k]`) with `m` rows and `K` columns. -/
def gemvWidth (m K : Nat) : Option IntW :=
  gemv.toKernel.width (R := Float32) ((K : Int), ()) (rbuf (m * K), rbuf K, ()) [m] [m] []

#guard gemvWidth 1000 1000 = some .i32
#guard gemvWidth 30000 30000 = some .i32
-- `m K` passes `2 ^ 31`
#guard gemvWidth 50000 50000 = some .i64
#guard gemvWidth (2 ^ 32) (2 ^ 32) = none

/-- The width of a launch of the tiled product of an `I × K` and a `K × J` matrix, with tiles of 16. -/
def gemmWidth (I J K : Nat) : Option IntW :=
  (gemmTiled 16).width (R := Float32) ((I : Int), (J : Int), (K : Int), ())
    (rbuf (I * K), rbuf (K * J), ()) [(I + 15) / 16, (J + 15) / 16] [I * J] []

#guard gemmWidth 4096 4096 4096 = some .i32
-- the index of a group along the first axis is bounded by the extent of the axis: `8192 ^ 2` entries fit
#guard gemmWidth 8192 8192 8192 = some .i32
#guard gemmWidth 65536 65536 65536 = some .i64

/-! ### The range of a buffer of integers -/

/-- `y[i] = x[idx[i]]`: the index is loaded from a buffer of integers. -/
def gatherIdx : ElemKernel .real where
  sig := { params := [], bufs := [.int, .real] }
  body := .ret (.load (.there .here) (.ibin .mul (.litInt 4) (.load .here .gid)))

/-- A buffer of `n` integers, as the test of a launch sees it. -/
def ibuf (n : Nat) : BufView Float32 .int := { size := n, get := fun _ => 0 }

/-- The width of a launch of `gatherIdx` over `n` items, with indices of magnitude at most `mag`. -/
def gatherWidth (n mag : Nat) : Option IntW :=
  gatherIdx.toKernel.width (R := Float32) () (ibuf n, rbuf (4 * mag + 4), ()) [n] [n] [mag]

#guard gatherIdx.toKernel.bound.isSome
-- indices proved to be below `10 ^ 6`: 32-bit integers
#guard gatherWidth 1000 (10 ^ 6) = some .i32
-- only the range of a 32-bit storage is known: `4 * idx` may pass `2 ^ 31`
#guard gatherWidth 1000 (2 ^ 31) = some .i64

/-! ### Small arrays of integers bounded by polynomials (SciLeanAMR gap 28)

A component stored to an `int[d]` and read back keeps the bound of what was stored (`Prim.picks` of `Lib.iset` and
`Lib.iget`), also when that bound is a polynomial in the numbers of the launch and not a literal interval. -/

/-- `b[0] := c[gid]; x[b[0]]`: an entry of a table through a small array. -/
def tableIdx : ElemKernel .real := kernel% [c : int, x] =>
  let mut b : int[1] := 0
  b[0] := c[gid]
  return x[b[0]]

/-- The base of a block on `d` axes, `gid + k + 2` on each, and its first component as an index. -/
def blockBase (d : Nat) : ElemKernel .real := kernel% (k : int) [x] =>
  let mut base : int[d] := 0
  for% a in [0:d] do
    base[a] := gid + k + 2
  return x[base[0]]

#guard tableIdx.toKernel.bound.isSome
#guard (blockBase 1).toKernel.bound.isSome
#guard (blockBase 3).toKernel.bound.isSome
-- the entries of the table are below `10 ^ 6`: 32-bit integers; up to `2 ^ 31`, 64-bit ones
#guard tableIdx.toKernel.width (R := Float32) () (ibuf 1000, rbuf (10 ^ 6), ()) [1000] [1000] [10 ^ 6] = some .i32
#guard tableIdx.toKernel.width (R := Float32) () (ibuf 1000, rbuf (10 ^ 6), ()) [1000] [1000] [2 ^ 31] = some .i64
-- a computed index into the array: the bound is the join of the stored values and `0`
#guard (blockBase 2).toKernel.width (R := Float32) ((5 : Int), ()) (rbuf 100, ()) [90] [90] [] = some .i32

/-! ### The theorems do not depend on anything unproved -/

/-- info: 'NumLean.KernelLang.Kernel.Lemmas.evalGroupW_eq_evalGroup' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Kernel.Lemmas.evalGroupW_eq_evalGroup

end NumLean.Tests.KernelLang.MachineBound
