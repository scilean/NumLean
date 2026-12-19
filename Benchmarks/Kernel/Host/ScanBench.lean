/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import NumLean.Kernel.Scan
public import NumLean.Kernel.Ops.ReduceBlocks
public import Benchmarks.Kernel.Host.Common
public import Tests.Kernel.Scan
public import Tests.Tensor.Counts

/-!
# Timings of `Tensor.scan` on the host, against a copy of the same memory

Not a test: `lake exe hostScanBench [REPS] [LOG2N]` builds and runs it (`.lake/build/bin/hostScanBench`), at the threads
of the process (`NUMLEAN_THREADS`). At `Float64`:

* `scan excl`, `scan incl`: the exclusive and the inclusive scan of a vector of `2^LOG2N` entries (default `24`);
* `copy`: the copy of the same vector by the compiled launch `Ops.copySlice` (the threads of the update), and by one
  `memcpy` (`ArrayType.copySlice` of two contiguous layouts);
* `rows`, `cols`: the scans of the rows and of the columns of a `2^(LOG2N/2) x 2^(LOG2N/2)` matrix;
* `scan excl 1024`: a short vector.

`hostScanBench test` runs the checks of `Tests/Kernel/Scan.lean` (also its child processes).
-/

@[expose] public section

namespace NumLean.Benchmarks.Host.ScanBench

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Benchmarks.Host NumLean.Tests.KernelLang.Scan

/-- A row: the time of one call of `f` on `x`. -/
def row {n : Nat} (name : String) (reps : Nat) (x : Float^[n]) (f : Float^[n] → Float^[n]) : IO Float := do
  let (t, y, _) ← timeCall reps x f
  IO.println s!"{name} {n}: {showNs t}   ({first id y})"
  return t

/-- A row of the sums: the blocked sum and dot product against those of one group, at `2^lg` entries. -/
def sumRow (reps lg : Nat) : IO Unit := do
  let n := 2 ^ lg + (← IO.rand 0 0)
  let x : Float^[n] := mk id n 3
  let y : Float^[n] := mk id n 7
  let lc : Layout h(n) h(n) := Layout.contiguous1D 0 (by omega)
  let st : Float^[n] × Float := (x, 0)
  let (tb, (_, sb), _) ← timeCall reps st fun (x, a) => (x, a + (KernelLang.Ops.foldSums
    (KernelLang.Ops.blockSums n 0 (by omega) x))[(0 : Fin 1)])
  let (tc, (_, sc), _) ← timeCall reps st fun (x, a) => (x, a + (KernelLang.Ops.sumByChunksDense x lc)[(0 : Fin 1)])
  let (td, (_, db), _) ← timeCall reps st fun (x, a) => (x, a + (KernelLang.Ops.foldSums
    (KernelLang.Ops.blockDots n 0 0 (by omega) (by omega) x y))[(0 : Fin 1)])
  let (te, (_, dc), _) ← timeCall reps st fun (x, a) => (x, a + (KernelLang.Ops.dotByChunksDense x lc y lc)[(0 : Fin 1)])
  IO.println s!"sum 2^{lg}: blocks {showNs tb}, one group {showNs tc} ({fmt2 (tc / tb)}x)   dot: blocks {showNs td}, one group {showNs te} ({fmt2 (te / td)}x)   [{sb} {sc} {db} {dc}]"

/-- The rows of the budget at `2^lg` entries: `Tensor.sum`, `Tensor.dot` (what user code runs), the dispatch of the host
specification `sumByBlocksDense` and the one group `sumByChunksDense` it replaced. -/
def budgetRow (reps lg : Nat) : IO Unit := do
  let n := 2 ^ lg + (← IO.rand 0 0)
  let x : Float^[n] := mk id n 3
  let y : Float^[n] := mk id n 7
  let lc : Layout h(n) h(n) := Layout.contiguous1D 0 (by omega)
  let st : Float^[n] × Float := (x, 0)
  let (tp, _, _) ← timeCall reps st fun (x, a) => (x, a + x.sum)
  let (tb, _, _) ← timeCall reps st fun (x, a) => (x, a + (KernelLang.Ops.sumByBlocksDense x lc)[(0 : Fin 1)])
  let (tc, _, _) ← timeCall reps st fun (x, a) => (x, a + (KernelLang.Ops.sumByChunksDense x lc)[(0 : Fin 1)])
  let (dp, _, _) ← timeCall reps st fun (x, a) => (x, a + Tensor.dot x y)
  let (db, _, _) ← timeCall reps st fun (x, a) => (x, a + (KernelLang.Ops.dotByBlocksDense x lc y lc)[(0 : Fin 1)])
  let (dc, _, _) ← timeCall reps st fun (x, a) => (x, a + (KernelLang.Ops.dotByChunksDense x lc y lc)[(0 : Fin 1)])
  IO.println s!"sum 2^{lg}: Tensor.sum {showNs tp}, sumByBlocksDense {showNs tb}, one group {showNs tc} (one group / Tensor.sum {fmt2 (tc / tp)})"
  IO.println s!"dot 2^{lg}: Tensor.dot {showNs dp}, dotByBlocksDense {showNs db}, one group {showNs dc} (one group / Tensor.dot {fmt2 (dc / dp)})"

/-- The launches of the scan of one row of `2^lg` entries, one by one. -/
def partsRow (reps lg : Nat) : IO Unit := do
  let n := 2 ^ lg + (← IO.rand 0 0)
  let x : Float^[1, n] := Tensor.ofFn fun ij => (ij.2.val % 7).toFloat
  let p0 : Float^[1, Scan.numBlocks n] := Tensor.replicate 0
  let (ts, _, _) ← timeCall reps (x, p0) fun (x, _) => (x, Scan.blockSums x)
  let offs : Float^[1, Scan.numBlocks n] := Tensor.replicate 1
  let (tb, _, _) ← timeCall reps x fun x => Scan.blocks 0 (by omega) x offs
  let (tr, _, _) ← timeCall reps x fun x => scanRows .exclusive x
  IO.println s!"2^{lg}: blockSums {showNs ts}, blocks {showNs tb}, scanRows {showNs tr}"

/-- The integer prefix sums at `n` counts below `8`: `Offsets.ofCounts` (the total, then the unboxed `prefixLoop`)
against its cold formula `prefixTable` (a boxed `Array Nat`, then the copy into the table) and `Tensor.countOffsets`
of the same `n` values as keys into `n` buckets (the counting pass and `prefixLoop`). -/
def countsRow (reps n : Nat) : IO Unit := do
  let a := (Array.range n).map fun i => (i * 2654435761 + 7) % 1000003 % 8
  let c : IndexArray a.size := IndexArray.ofArray a
  let (tOf, _, _) ← timeCall reps 0 fun acc => acc + (Offsets.ofCounts c).table[a.size]
  let (tb, _, _) ← timeCall reps 0 fun acc => acc + (Counts.Internal.prefixTable c)[a.size]
  if h : c.Bounded a.size then
    let (tc, _, _) ← timeCall reps 0 fun acc => acc + (Tensor.countOffsets a.size c h)[a.size]
    IO.println s!"counts {n}: Offsets.ofCounts {showNs tOf}, boxed {showNs tb}, countOffsets {showNs tc} (ofCounts / boxed {fmt2 (tOf / tb)}, / countOffsets {fmt2 (tOf / tc)})"
  else IO.println "counts: keys out of range"

def main (args : List String) : IO Unit := do
  if args.head? == some "parts" then
    partsRow 3 ((args[1]? >>= String.toNat?).getD 24)
    return
  if args.head? == some "budget" then
    let reps := (args[1]? >>= String.toNat?).getD 5
    budgetRow reps 10
    budgetRow reps 24
    return
  if args.head? == some "counts" then
    for n in [1000000, 10000000] do countsRow ((args[1]? >>= String.toNat?).getD 3) n
    return
  if args.head? == some "sums" then
    let reps := (args[1]? >>= String.toNat?).getD 3
    for lg in ((args[2]? >>= String.toNat?).map ([·])).getD [10, 14, 17, 20, 24] do sumRow reps lg
    return
  if args.head? == some "test" then
    NumLean.Tests.KernelLang.Scan.run
    NumLean.Tests.Counts.run
    return
  let reps := (args.head? >>= String.toNat?).getD 5
  let lg := (args[1]? >>= String.toNat?).getD 24
  let n := 2 ^ lg + (← IO.rand 0 0)
  let x : Float^[n] := mk id n 3
  -- the result is fed back: the scan of a scan grows, but its time does not depend on the values
  let te ← row "scan excl" reps x fun x => x.scan .exclusive (vecL n) (vecL_bij n)
  let ti ← row "scan incl" reps x fun x => x.scan .inclusive (vecL n) (vecL_bij n)
  let lc : Layout h(n) h(n) := Layout.contiguous1D 0 (by omega)
  have hlc : lc.Injective := FinHTupleMap.Lemmas.injective_contiguous1D _ _
  let dst : Float^[n] := mk id n 5
  let tk ← row "copy kernel" reps x fun x => KernelLang.Ops.copySlice x lc dst lc hlc
  let tm ← row "copy memcpy" reps x fun x => ArrayType.copySlice x lc dst lc hlc
  IO.println s!"scan excl / copy kernel {fmt2 (te / tk)}, / memcpy {fmt2 (te / tm)}; scan incl / copy kernel {fmt2 (ti / tk)}"
  let m := 2 ^ (lg / 2)
  let A : Float^[m, m] := Tensor.ofFn fun ij => rval (ij.1.val * m + ij.2.val)
  let (tr, _, _) ← timeCall reps A fun A => A.scan .exclusive (rowsL m m) (rowsL_bij m m)
  let (tc, _, _) ← timeCall reps A fun A => A.scan .exclusive (colsL m m) (colsL_bij m m)
  IO.println s!"rows {m}x{m}: {showNs tr}, cols: {showNs tc}"
  let s : Float^[1024] := mk id 1024 3
  discard <| row "scan excl" reps s fun x => x.scan .exclusive (vecL 1024) (vecL_bij 1024)

end NumLean.Benchmarks.Host.ScanBench

def main (args : List String) : IO Unit := do
  if let some c ← IO.getEnv "NUMLEAN_TEST_SCAN_CHILD" then
    NumLean.Tests.KernelLang.Scan.child c
    return
  NumLean.Benchmarks.Host.ScanBench.main args
