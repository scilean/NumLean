/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Lib.Prim
public import NumLean.Kernel.Notation.Kernel
public import NumLean.Kernel.IR.Prog
public import NumLean.Kernel.IR.Steps

/-!
# Reductions: the sum as a fixed tree, and lane programs

The kernels of the sum, of the dot product and of the matrix-vector product are in this file and in
`Lib/Reduce/`. This docstring relates them; this file holds the simplest one, `sumLanes`, and what they share.

## Lanes and the halving tree

`P = G L` **lanes**: `G` work-groups of `L = 2 ^ lg` work items. The lane `p = g L + v` adds the entries
`p, p + P, p + 2 P, …` below `n` in this order, from `0`. The `L` lane sums of a group go to shared memory and are
added by the halving tree: for `s = L / 2, …, 1` the lane `v < s` adds the sum of the lane `v + s` to its own; the
group stores the sum of the lane `0` at `part[g]`. What is added to what is fixed by `n`, `G` and `L`, so the
result does not depend on the backend that runs the kernel.

A dot product adds each product by one fused multiply-add; a matrix-vector product has a group per row, whose
lanes run over the columns.

## The kernels

Two orders of the loops (for a sum and a dot product they add in different orders, and differ in the last bits
on floats): **lanes that
walk the whole array with the stride `P`** (a device: every step reads one contiguous block of `P` entries), and
**lanes over consecutive memory** (the host: one loop over the blocks of `L` entries, `Lib/Reduce/Chunk.lean`).

| kernels | file | what distinguishes it | launched by | runs on |
|---|---|---|---|---|
| `sumLanes lg`, `sumLanes8` | here, `Reduce/Run.lean` | the sum of a flat tensor `x[i]`; the launches `sumPartials`, `sumPartialsNew` | the second launch of `Ops.sumByLanes`, `Ops.dotByLanes`: the sum of the `G` partial sums by one group | a device |
| `sumLanesN lg r`, `sumLanesN8` | `Reduce/Lanes.lean` | the sum of the entries of a layout of `r` axes | `Ops.sumByLanes` (`Ops.sumPartialsByLanes`) | a device |
| `dotLanesN lg r`, `dotLanesN8` | `Reduce/Lanes.lean` | the dot product of the entries of two layouts | `Ops.dotByLanes` (`Ops.dotPartialsByLanes`) | a device |
| `gemvLanesAN lg ra rx`, `gemvLanesANc lg` | `Reduce/Lanes.lean` | the rows of `alpha * A x`, `A` and `x` through their layouts, `alpha` in the kernel; `gemvLanesAN8`, `gemvLanesAN6`, `gemvLanesAN5` are its tables by the number of lanes | `Ops.gemvNewByLanes` | a device |
| `gemvLanesN lg r` | `Reduce/Lanes.lean` | the rows of `A x` for a row-major `x` | the reference form of the proofs (`Kernel/Ops/Internal/Gemv.lean`); `gemvLanesN8` and its table are used by tests only | |
| `sumChunkN lg r`, `sumChunkN4` | `Reduce/Chunk.lean` | the sum of a layout, one group of `16` lanes over consecutive entries | `Ops.sumByChunks` | the host |
| `dotChunkN lg r`, `dotChunkN4` | `Reduce/Chunk.lean` | the dot product of two layouts, the same order | `Ops.dotByChunks` | the host |
| `gemvChunkN lg r`, `gemvChunkN4` | `Reduce/Chunk.lean` | the rows of `A x` for a layout of any rank and a row-major `x` | `Ops.gemvRowsByChunks` | the host |
| `gemvMatChunk lg`, `gemvMatChunk4` | `Reduce/Chunk.lean` | the rows of `A x` for a matrix, from the offsets and strides of `A` and `x`: no division, no gather | `Ops.gemvRowsMat` | the host |
| `gemvMatSet lg`, `gemvMatSet4` | `Reduce/Chunk.lean` | `gemvMatChunk` storing `alpha` times the row through a layout of `y` | `Ops.gemvNewMat`, `Ops.gemvSetMat` | the host |
| `gemvCol tr` | `Reduce/Col.lean`, `Reduce/ColRun.lean` | `alpha * A x` for a matrix stored by columns: a block of `tr` rows per group, summed column after column; the launch `Gemv.colNew` | `Ops.gemvNewCols` | the host |
| `gemvColAdd tr` | `Reduce/Col.lean` | `beta * y + alpha * A x` in place, the same sums, for consecutive entries of `y` | `Ops.gemvAddCols` | the host |

The kernels of the rows of a matrix-vector product with the same number of lanes store the same bits, in either
order of the loops (a lane of a row is the same sum): a launch of `gemvChunkN lg r` stores what a launch of
`gemvLanesN lg r` stores (`Reduce.Lemmas.outStores_gemvChunkN_eq`), the lane of `gemvMatChunk` is the lane of
`gemvChunkN` (`Reduce.Lemmas.matLane_eq_rowLane`, both in `Lib/Reduce/ChunkLemmas.lean`), and the entries of
`Gemv.colNew` are those of `gemvMatChunk 4` (`Gemv.Lemmas.getElem_colNew`, `Lib/Reduce/ColRunLemmas.lean`). The
operations by lanes and by chunks are in `Kernel/Ops/Reduce.lean` and `Kernel/Ops/Gemv.lean`.

## This file

* `sumLanes lg`: the entries are `x[i]`;
* `Reduce.levelRead`, `Reduce.levelStore`, `Reduce.levels`: the halving tree as steps of a program;
* **lane programs** (`Reduce.sigU`, `Reduce.lanesStepU`, `Reduce.lanesStepF`, `Reduce.lanesBodyF`): a first step in
  which every lane runs a loop of updates and stores its value to the shared array, the halving tree, and a last
  step in which the lane `0` stores an expression of the value of the group. `Reduce.lanesStepV` and
  `Reduce.lanesBody` are the case that stores the value itself; `Reduce.psC N`: a count, then `N` integers;
* the specification side: `Reduce.tree` (the halving tree), `Reduce.laneCount`, and the lane values
  `Reduce.laneSumF`, `Reduce.laneDotF`, `Reduce.rowLaneX` (`Reduce.laneSum` and `Reduce.rowLane` are their cases
  with the identity for a layout).

The theorems are in `Lib/ReduceLemmas.lean`, in the namespace `Reduce.Lemmas`; over `ℝ` in
`Lib/Reduce/RealLemmas.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-- The lane sums of `x` and the halving tree of every group: `part[g]` is the sum of the lanes of the group `g`.
`n` is the number of entries and `P` the number of lanes (`groups * 2 ^ lg`). -/
def sumLanes (lg : Nat) : Kernel :=
  kernel% (n P : int) [x] -> [part] shared [buf[2 ^ lg]] items [v < 2 ^ lg] groups [g] =>
    let p := g * ↑(2 ^ lg) + v
    let mut acc : real := 0
    for j in [0 : (n - p + P - 1) / P] do
      acc := acc + x[p + j * P]
    buf[v] := acc
    syncgroup
    -- the halving tree: a level adds the upper half of the first `2 s` lane sums onto the lower half. A work item
    -- keeps its sum in `acc`; a step either reads the shared array or stores to it
    for% lvl in [0:lg] do
      if v < ↑(2 ^ (lg - 1 - lvl)) then
        acc := acc + buf[v + ↑(2 ^ (lg - 1 - lvl))]
      syncgroup
      if v < ↑(2 ^ (lg - 1 - lvl)) then
        buf[v] := acc
      syncgroup
    if v < 1 then
      part[g] := acc

derive_steps sumLanes

namespace Reduce

/-- A level of the halving tree, the step that reads: the work item `v < s` adds the sum of the lane `v + s`. The
private variables are `(acc, p, v)`, the shared array is the first buffer. -/
def levelRead {S : Sig} (s : Int) : Stmt (stepSig S [Ty.real] 0) [.real, .int, .int] :=
  Stmt.ite (Expr.icmp Cmp.lt (Expr.var (.there (.there .here))) (Expr.litInt s))
    (Stmt.assign .here (Expr.rbin RBin.add (Expr.var .here)
      (Expr.loadN .here [Expr.ibin IBin.add (Expr.var (.there (.there .here))) (Expr.litInt s)])))
    Stmt.skip

/-- A level of the halving tree, the step that stores: the work item `v < s` stores its sum at `buf[v]`. -/
def levelStore {S : Sig} (s : Int) : Stmt (stepSig S [Ty.real] 0) [.real, .int, .int] :=
  Stmt.ite (Expr.icmp Cmp.lt (Expr.var (.there (.there .here))) (Expr.litInt s))
    (Stmt.store .here (Expr.var (.there (.there .here))) (Expr.var .here)) Stmt.skip

/-- The levels of the tree over `2 ^ lg` lanes, one after the other: the strides `2 ^ (lg - 1), …, 2, 1`. -/
def levels {S : Sig} (lg : Nat) : Prog S [Ty.real] 0 [.real, .int, .int] :=
  Prog.seqOf (List.ofFn fun lvl : Fin lg =>
    (Prog.step (levelRead ((2 : Int) ^ (lg - 1 - lvl.val)))).seq
      ((Prog.step (levelStore ((2 : Int) ^ (lg - 1 - lvl.val)))).seq Prog.skip))

variable {R : Type} [ROps R]

/-- **The halving tree**: the sums of `2 ^ lg` lanes after `k` levels. The level `k` adds, for the lanes below
`2 ^ (lg - 1 - k)`, the sum of the lane that far above. After `lg` levels the lane `0` holds the sum of the
tree. -/
def tree (lg : Nat) (f : Nat → R) : Nat → Nat → R
  | 0, v => f v
  | k + 1, v => if v < 2 ^ (lg - 1 - k) then tree lg f k v + tree lg f k (v + 2 ^ (lg - 1 - k)) else tree lg f k v

/-- The number of entries of the lane `p` of `P` lanes over `n` entries: `p, p + P, …` below `n`. -/
def laneCount (n P p : Int) : Nat := ((n - p + P - 1).tdiv P).toNat

variable {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-! ### Lane programs

The private variables of a work item are `(acc, p, v)`: its value, its lane `p = g L + v`, its index `v` in the
group. -/

/-- The signature of a lane program with the parameters `ps` and the input buffers `bs`. -/
@[reducible] def sigU (ps bs : List Ty) : Sig := { params := ps, bufs := bs, outs := [.real] }

/-- **The first step of a general lane program**: the lane `v` of the group runs `cnt` iterations of
`acc := upd`, from `0`, and stores the result at `buf[v]`. `cnt` sees the locals `(acc, p, v)` (with
`p = g L + v`, `g` the index of the group) and `upd` sees `(j, acc, p, v)`: which entries a lane adds, and how, is
theirs. -/
def lanesStepU (lg : Nat) (ps bs : List Ty)
    (cnt : Expr (stepSig (sigU ps bs) [Ty.real] 0) [.real, .int, .int] .int)
    (upd : Expr (stepSig (sigU ps bs) [Ty.real] 0) [.int, .real, .int, .int] .real) :
    Stmt (stepSig (sigU ps bs) [Ty.real] 0) [.real, .int, .int] :=
  (Stmt.assign (.there .here)
      (.ibin .add (.ibin .mul (.gaxis 1 0) (.litInt (2 ^ lg))) (.var (.there (.there .here))))).seq
    ((Stmt.assign .here (.litNat 0)).seq
      ((Stmt.forRange (.litInt 0) cnt (Stmt.assign (.there .here) upd)).seq
        (Stmt.store .here (.var (.there (.there .here))) (.var .here))))

/-- The parameters of a kernel that counts entries (or columns): the count, then `N` integers. -/
@[reducible] def psC (N : Nat) : List Ty := .int :: List.replicate N Ty.int

/-- **The last step of a lane program that stores an expression of the value of the tree**: the lane `0` stores
`fin` (which sees the locals `(acc, p, v)`, `acc` the value of the tree) at `part[g]`. -/
def lanesStepF (ps bs : List Ty) (fin : Expr (stepSig (sigU ps bs) [Ty.real] 0) [.real, .int, .int] .real) :
    Stmt (stepSig (sigU ps bs) [Ty.real] 0) [.real, .int, .int] :=
  Stmt.ite (.icmp .lt (.var (.there (.there .here))) (.litInt 1))
    (Stmt.store (.there .here) (.gaxis 1 0) fin) Stmt.skip

/-- **A general lane program with a last step of its own**: the first step `lanesStepU`, the halving tree, the
store of `fin` of the value of the group (`lanesStepF`). -/
def lanesBodyF (lg : Nat) (ps bs : List Ty)
    (cnt : Expr (stepSig (sigU ps bs) [Ty.real] 0) [.real, .int, .int] .int)
    (upd : Expr (stepSig (sigU ps bs) [Ty.real] 0) [.int, .real, .int, .int] .real)
    (fin : Expr (stepSig (sigU ps bs) [Ty.real] 0) [.real, .int, .int] .real) :
    Prog (sigU ps bs) [Ty.real] 0 [.int] :=
  Prog.letMut (Expr.zeroOf Ty.int) (Prog.letMut (Expr.zeroOf Ty.real)
    ((Prog.step (lanesStepU lg ps bs cnt upd)).seq
      ((levels lg).seq ((Prog.step (lanesStepF ps bs fin)).seq Prog.skip))))

/-- The last step of a general lane program: the lane `0` stores the value of the group at `part[g]`
(`lanesStepF` of the value). -/
def lanesStepV (ps bs : List Ty) : Stmt (stepSig (sigU ps bs) [Ty.real] 0) [.real, .int, .int] :=
  lanesStepF ps bs (.var .here)

/-- **A general lane program**: the first step `lanesStepU`, the halving tree, the store of the group
(`lanesBodyF` with the last step `lanesStepV`). -/
def lanesBody (lg : Nat) (ps bs : List Ty)
    (cnt : Expr (stepSig (sigU ps bs) [Ty.real] 0) [.real, .int, .int] .int)
    (upd : Expr (stepSig (sigU ps bs) [Ty.real] 0) [.int, .real, .int, .int] .real) :
    Prog (sigU ps bs) [Ty.real] 0 [.int] :=
  lanesBodyF lg ps bs cnt upd (.var .here)

/-! ### The values of the lanes -/

/-- The sum of the lane `p` of the entries at the positions `F e` of `x`, for the row-major positions
`e = p, p + P, …` below `n`: added in this order, from `0`. -/
def laneSumF (x : BufView R .real) (F : Int → Int) (n P p : Int) : R :=
  forLoop 0 (laneCount n P p) (fun i acc => acc + x.read (F (p + i * P))) 0

/-- The dot product of the lane `p` of the entries of two layouts (at the positions `Fx e`, `Fy e` of `x`, `y`) for
the row-major positions `e = p, p + P, …` below `n`: each product added by one fused multiply-add, from `0`. -/
def laneDotF (x y : BufView R .real) (Fx Fy : Int → Int) (n P p : Int) : R :=
  forLoop 0 (laneCount n P p) (fun i acc => ROps.fma (x.read (Fx (p + i * P))) (y.read (Fy (p + i * P))) acc) 0

/-- The lane `v` of the row `row` of a matrix-vector product with `x` through a layout: the products
`A[FA (row K + k)] * x[Fx k]` for the columns `k = v, v + L, …` below `K`, each added by one fused multiply-add,
from `0`. -/
def rowLaneX (A x : BufView R .real) (FA Fx : Int → Int) (K L row v : Int) : R :=
  forLoop 0 (laneCount K L v)
    (fun i acc => ROps.fma (A.read (FA (row * K + (v + i * L)))) (x.read (Fx (v + i * L))) acc) 0

/-- The lane `v` of the row `row` of a matrix-vector product for a row-major `x`: the products
`A[F (row K + k)] * x[k]` for the columns `k = v, v + L, …` below `K`, each added by one fused multiply-add, from
`0` (`rowLaneX` with `x` read at `k`). -/
def rowLane (A x : BufView R .real) (F : Int → Int) (K L row v : Int) : R := rowLaneX A x F id K L row v

/-- The sum of the lane `p`: the entries `x[p], x[p + P], …` added in this order, from `0` (`laneSumF` with `x`
read at the position itself). -/
def laneSum (x : BufView R .real) (n P p : Int) : R := laneSumF x id n P p

end Reduce

end NumLean.KernelLang
