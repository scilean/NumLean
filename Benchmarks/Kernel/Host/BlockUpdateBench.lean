/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import Benchmarks.Kernel.Host.Common

/-!
# Timings of `y + Vᵀ c` and `V w` for a matrix of few long rows

Not a test: `lake exe hostBlockUpdateBench [ROUNDS [parts] [large]]` builds and runs it (`.lake/build/bin/hostBlockUpdateBench`), at the
threads of the process (`NUMLEAN_THREADS`). `V` has `k` rows of length `n`, stored by rows. For every `n`, `k` and scalar:

* `axpys`: `y := y + cᵢ vᵢ`, one `tensorAxpy` per row, the unit of the ratios;
* `update`: `tensorGemv` with `beta = 1` on the transposed layout, what `y + Vᵀ c` runs;
* `inners`: `tensorGemvNew`, what `V w` runs, and `dots`: one `tensorDot` per row;
* with `parts`: `chunks`, the update by `Ops.gemvByChunks` whatever the size, and the two passes of an update through a fresh
  product: `cols`, `gemvNewCols` into a vector that is there, and `sum`, `scatterOpt` into `y`.

The lengths are 1e3 and 1e4, with `large` 1e5 and 1e6.

The variants run one after the other in every round. A cell is the least time over the rounds and the median over the rounds of
its ratio to `axpys` of the same round.
-/

@[expose] public section

namespace NumLean.Benchmarks.Host.BlockUpdateBench

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Benchmarks.Host

/-- One variant: its name and the time of `iters` runs, in nanoseconds per run. -/
structure Variant where
  /-- The name of the column. -/
  name : String
  /-- The time of `iters` runs, in nanoseconds per run. -/
  time : (iters : Nat) → IO Float

/-- The variant that applies `f` to a vector, again and again. -/
@[inline] def Variant.ofStep {α : Type} (name : String) (state : IO.Ref α) (f : α → α) (dummy : α) : Variant where
  name
  time iters := do
    let x ← state.swap dummy
    let t0 ← IO.monoNanosNow
    let x := iterate f iters x
    state.set x
    let t1 ← IO.monoNanosNow
    return (t1 - t0).toFloat / iters.toFloat

/-- The median of some numbers. -/
def median (xs : Array Float) : Float := (xs.qsort (· < ·))[xs.size / 2]!

section

variable {R Rs : Type} [ROps R] [HasDefaultFlatRepr R Rs] [ArrayType Rs R] {Rt : {r : Rank} → Shape r → Type}
  [SmallTensorOps R Rt] [TensorRingOps Rs R] [KernelOps R]

/-- The layout of `Vᵀ` over the storage of `V`. -/
@[inline] def transposed (n k : Nat) : Layout h(n, k) h(k * n) := (Layout.colMajor h(n, k)).cast _ _ rfl (by simp [Nat.mul_comm])

/-- The identity layout. -/
@[inline] def line (n : Nat) : Layout h(n) h(n) := Layout.id h(n)

/-- `y + Vᵀ c` by one `tensorAxpy` per row. -/
@[inline] def axpys {n k : Nat} (V : R^[k * n]) (c : R^[k]) (y : R^[n]) : R^[n] :=
  Fin.foldl k (fun y i => TensorRingOps.tensorAxpy c[i] V (FinHTupleMap.contiguous1D (i.val * n) (by
      have := Nat.mul_le_mul_right n (Nat.succ_le_of_lt i.isLt)
      rwa [Nat.succ_mul] at this)) y (line n) (Layout.Lemmas.injective_id _)) y

/-- `V w` by one `tensorDot` per row, the sum of the entries. -/
@[inline] def dots {n k : Nat} (V : R^[k * n]) (w : R^[n]) (s : R) : R :=
  Fin.foldl k (fun s i => s + TensorRingOps.tensorDot V (FinHTupleMap.contiguous1D (i.val * n) (by
      have := Nat.mul_le_mul_right n (Nat.succ_le_of_lt i.isLt)
      rwa [Nat.succ_mul] at this)) w (line n)) s

/-- The variants for `k` rows of length `n`. -/
@[specialize] def variants (ofFloat : Float → R) (n k : Nat) (parts : Bool) : IO (List Variant) := do
  let V : R^[k * n] := mk ofFloat (k * n) 3
  let c : R^[k] := Tensor.ofFn fun i => ofFloat (if i.val % 2 = 0 then 0.001 else -0.001)
  let w : R^[n] := mk ofFloat n 5
  let nil : R^[n] := Tensor.replicate 0
  let base := [
    Variant.ofStep "axpys" (← IO.mkRef w) (axpys V c) nil,
    Variant.ofStep "update" (← IO.mkRef w)
      (fun y => TensorRingOps.tensorGemv false (1 : R) (some 1) V (transposed n k) c (line k) y (line n) (Layout.Lemmas.injective_id _)) nil,
    Variant.ofStep "inners" (← IO.mkRef c)
      (fun _ => TensorRingOps.tensorGemvNew (rows := h(k)) (cols := h(n)) false (1 : R) V (Layout.rowMajor h(k, n)) w (line n)) c,
    Variant.ofStep "dots" (← IO.mkRef 0) (dots V w) 0]
  if !parts then return base
  return base ++ [
    Variant.ofStep "chunks" (← IO.mkRef w)
      (fun y => Ops.gemvByChunks (1 : R) (some 1) V (transposed n k) c (line k) y (line n) (Layout.Lemmas.injective_id _)) nil,
    Variant.ofStep "cols" (← IO.mkRef w) (fun y => Ops.gemvNewCols (1 : R) V (transposed n k) c (line k) y) nil,
    Variant.ofStep "sum" (← IO.mkRef w) (fun y => Ops.scatterOpt (shape := h(n)) (some 1) w y (line n) (Layout.Lemmas.injective_id _)) nil]

end

/-- One line: the variants for `k` rows of length `n`. -/
def line' (label : String) (n k rounds : Nat) (vs : List Variant) : IO Unit := do
  -- the first launch of a kernel loads it
  for v in vs do discard <| v.time 1
  let iters := max 1 (400000 / (n * k))
  let mut times : Array (Array Float) := #[]
  for r in [0:rounds] do
    let vs := if r % 2 = 0 then vs.toArray.mapIdx (·, ·) else (vs.toArray.mapIdx (·, ·)).reverse
    let mut ts := Array.replicate vs.size 0.0
    for (i, v) in vs do ts := ts.set! i (← v.time iters)
    times := times.push ts
  let cells := vs.mapIdx fun i v =>
    let best := times.foldl (fun b t => min b t[i]!) 1e30
    let ratio := median (times.map fun t => t[i]! / t[0]!)
    s!"{v.name} {showNs best} ({fmt2 ratio})"
  IO.println s!"{label} n={n} k={k}: {String.intercalate ", " cells}"
  (← IO.getStdout).flush

/-- The program (see the module documentation). -/
def main (args : List String) : IO Unit := do
  let rounds := (args[0]?.bind (·.toNat?)).getD 21
  let parts := args.contains "parts"
  let load ← try IO.FS.readFile "/proc/loadavg" catch _ => pure "?"
  IO.println s!"threads {← Host.Par.threads}, load {load.trimAscii}"
  let ns := if args.contains "large" then [100000, 1000000] else [1000, 10000]
  for n in ns do
    for k in [1, 4, 10, 20, 100] do
      if n * k ≤ 20000000 then
        line' "f64" n k rounds (← variants (R := Float) id n k parts)
        line' "f32" n k rounds (← variants (R := Float32) Float.toFloat32 n k parts)

end NumLean.Benchmarks.Host.BlockUpdateBench

public def main (args : List String) : IO Unit := NumLean.Benchmarks.Host.BlockUpdateBench.main args
