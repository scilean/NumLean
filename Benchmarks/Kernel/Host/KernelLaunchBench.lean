/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Benchmarks.Kernel.Host.Common
public import Benchmarks.Kernel.Host.KernelLaunchBench.Kernels
public import Benchmarks.Kernel.Host.KernelLaunchBench.Registered
public import Benchmarks.Kernel.Host.KernelLaunchBench.Generic
public import Tests.Kernel.Host.HaloFill.Kernel

/-!
# The launch of `KernelOps` at the host: its fixed cost, its bodies, its first launch

Not a test: `lake build hostKernelLaunchBench && taskset -c CPU .lake/build/bin/hostKernelLaunchBench [MODE] [REPS]`, at
`Float64`. The budgets and the numbers are in `docs/design/kernel-launch.md`.

* `launch` (the default): the launches of `KernelLaunchBench/Kernels.lean` at `n = 1, 1000, 10^6`. On one core:
  `ofFnK`, `ofFnK generic`,
  a `Tensor.ofFnK`, concrete, and generic, both with `@[jit_precompile Float64]`; `host`, the launch by the
  `KernelOps` of the host; `launch inlined`, `axes given` without the call of `launchNewImpl`; `algebra`, the update by `Host.tensorRingOps64`; `memo`, the same of a kernel that `Kernel.memo` gives. Every row of a kernel has the bits of the
  first one (`bits`);
* `one`: the rows at `n = 1`, three times;
* `large`: `bz` and `value` on many points by the launch of the host, to be run with several `NUMLEAN_THREADS` and no
  `taskset` (a launch chooses its team);
* `first`: the first and the second launch of each kernel in the process, and what the first one computes;
* `halo`: launches that only the last of many lists of conditions accepts, so that all are evaluated: the halo fills
  of `Tests/Kernel/Host/HaloFill/Kernel.lean`, on one axis (74 conditions) and on two (127), the first launch and a later one;
* `generic`: the launches of `KernelLaunchBench/Generic.lean` at `n = 1, 128, 1000, 10^4`, written inside a generic definition
  and as definitions of their own; the two are to take the same time;
* `check`, run with `NUMLEAN_JIT=off`: the registered entries serve launches that the interpreter would refuse.
-/

@[expose] public section

namespace NumLean.Benchmarks.Host.KernelLaunchBench

open NumLean NumLean.Tensor NumLean.KernelLang NumLean.Benchmarks.Host

/-! ### `bz` -/

/-- The parameters of the kernel of `bz`. -/
@[inline] def bzParams (nx ny : Nat) (ax ay : Float) : Env Float bz.ofFnK_1.sig.params := (ax, (nx : Int), (ny : Int), ay, ())

/-- The buffers of the kernel of `bz`. -/
@[inline] def bzIns {nx ny : Nat} (Ex Ey Bz : Float^[nx, ny]) : Ins Float bz.ofFnK_1.sig.bufs :=
  (AnyBuf.ofTensor (flatT Bz), AnyBuf.ofTensor (flatT Ey), AnyBuf.ofTensor (flatT Ex), ())

@[noinline] def bzGeneric {nx ny : Nat} (ax ay : Float) (Ex Ey Bz : Float^[nx, ny]) : Float^[nx, ny] := bz ax ay Ex Ey Bz
@[noinline] def bzHost {nx ny : Nat} (ax ay : Float) (Ex Ey Bz : Float^[nx, ny]) : Float^[nx, ny] :=
  bz.ofFnK_1.run (bzParams nx ny ax ay) (bzIns Ex Ey Bz) (Fin nx × Fin ny)

/-- `bzHost` by `Kernel.runNewCovered` with the list of the axes given: without the axes of the index type as a list. -/
@[noinline] def bzHostAxes {nx ny : Nat} (ax ay : Float) (Ex Ey Bz : Float^[nx, ny]) : Float^[nx, ny] :=
  (bz.ofFnK_1.toKernel.runNewCovered (bzParams nx ny ax ay) (bzIns Ex Ey Bz) [nx, ny] _
    (ElemKernel.Lemmas.independent_toKernel bz.ofFnK_1 _ _ _ _)
    (ElemKernel.Lemmas.covers_toKernel bz.ofFnK_1 _ _ _)).reindex (J := Fin nx × Fin ny) (by simp [axesSize, Ty.outWidth])

/-- `bzHostAxes` with the launch written into this function (`Host.Jit.launchNewWith`, whose compiled code is inlined), in the place
of the call of `Host.Jit.launchNewImpl`: what the call costs. -/
@[noinline] def bzHostInlined {nx ny : Nat} (ax ay : Float) (Ex Ey Bz : Float^[nx, ny]) : Float^[nx, ny] :=
  let k := bz.ofFnK_1.toKernel
  (Host.Jit.launchNewWith HasHostScalar.hostScalar k (bzParams nx ny ax ay) (bzIns Ex Ey Bz) [nx, ny] [axesSize [nx, ny] * 1] true
    (ElemKernel.Lemmas.independent_toKernel bz.ofFnK_1 _ _ _ _)
    (fun _ => Kernel.Lemmas.covers_single k _ _ _ (ElemKernel.Lemmas.covers_toKernel bz.ofFnK_1 _ _ _)) false nofun).1.reindex
      (J := Fin nx × Fin ny) (by simp [axesSize])

/-! ### `upd` -/

@[noinline] def updAlgebra {n : Nat} (l : @& Layout h(n) h(n)) (hl : l.Injective) (a : Float) (x : @& Float^[n])
    (y : Float^[n]) : Float^[n] := Host.tensorRingOps64.tensorAxpy a x l y l hl
@[noinline] def updHost {n : Nat} (l : @& Layout h(n) h(n)) (hl : l.Injective) (a : Float) (x : @& Float^[n])
    (y : Float^[n]) : Float^[n] := updLaunch a x l y l hl

/-! ### `value` -/

/-- The data of a launch of `pointValue 2`: `n` points in one block of `64 × 64` cells. -/
structure ValueData (n : Nat) where
  /-- The parameters. -/
  params : Env Float PointParams
  /-- The buffers. -/
  ins : Ins Float PointBufs

/-- The data. -/
def ValueData.mk' (n : Nat) : ValueData n :=
  let x : Float^[n * 2] := Tensor.ofFn fun i => 64.0 * (Float.ofNat ((i.val * 7919 + 13) % 4001)) / 4002.0
  let perm : Int32^[n] := Tensor.ofFn fun i => Int32.ofNat i.val
  let blk : Int32^[n] := Tensor.ofFn fun _ => 0
  let res : Int32^[1] := Tensor.ofFn fun _ => 64
  let toff : Int32^[1] := Tensor.ofFn fun _ => 0
  let zero2 : Float^[2] := Tensor.replicate 0
  let one1 : Float^[1] := Tensor.replicate 1
  let tiles : Float^[68 * 68] := Host.mk id (68 * 68) 3
  { params := (0, 1, 3, 1.0, 1.0, ())
    ins := (AnyBuf.ofTensor x, AnyBuf.ofInt32 perm, AnyBuf.ofInt32 blk, AnyBuf.ofTensor zero2, AnyBuf.ofTensor one1,
      AnyBuf.ofTensor zero2, AnyBuf.ofInt32 res, AnyBuf.ofInt32 toff, AnyBuf.ofTensor one1, AnyBuf.ofTensor tiles, ()) }

/-- The launch obligation of the data. -/
abbrev ValueData.Pre {n : Nat} (D : ValueData n) : Prop :=
  (pointValue 2 cellBound).toKernel.CallsPre D.params (Ins.views PointBufs D.ins) [n]

/-- The fact about the points that gives it, which is decided. -/
abbrev ValueData.Fits {n : Nat} (D : ValueData n) : Prop :=
  ∀ g < n, ∀ a : Fin 2, FloorPre 0 cellBound (xiOf 2 (Ins.views PointBufs D.ins).1 (Ins.views PointBufs D.ins).2.1
    (Ins.views PointBufs D.ins).2.2.1 (Ins.views PointBufs D.ins).2.2.2.1 (Ins.views PointBufs D.ins).2.2.2.2.1
    (Ins.views PointBufs D.ins).2.2.2.2.2.1 D.params.2.2.2.1 D.params.2.2.2.2.1 D.params.1 g a)

@[noinline] def valueHost {n : Nat} (D : @& ValueData n) (h : D.Pre) : Float^[n] :=
  valueLaunch 2 D.params D.ins n h

/-- `valueHost` of a kernel that `Kernel.memo` gives, the dimension and the bound an argument of the family. -/
@[noinline] def valueMemo {n : Nat} (d B : Nat) (D : @& ValueData n)
    (h : (pointValue d B).toKernel.CallsPre D.params (Ins.views PointBufs D.ins) [n]) : Float^[n] :=
  let K := Kernel.memo (fun p : Nat × Nat => (pointValue p.1 p.2).toKernel) (d, B)
  let ops : KernelOps Float := inferInstance
  let y : Outs Float [n * 1] := (ops.launchNewPre K D.params D.ins [n] [n * 1] false
    (ElemKernel.Lemmas.independent_toKernel (pointValue d B) D.params (Ins.views PointBufs D.ins) [n] _) nofun h).val
  y.1.reindex (J := Fin n) (by omega)

/-! ### Parts of the launch of `bz` -/

/-- The tuples of a launch of `bz` alone, and the list of the extents. -/
@[noinline] def bzTuples {nx ny : Nat} (ax ay : Float) (Ex Ey Bz : Float^[nx, ny]) :
    Env Float bz.ofFnK_1.sig.params × Ins Float bz.ofFnK_1.sig.bufs × List Nat :=
  (bzParams nx ny ax ay, bzIns Ex Ey Bz, [nx, ny])

/-- `bzHost` on tuples that are there. -/
@[noinline] def bzHostOn (nx ny : Nat) (params : @& Env Float bz.ofFnK_1.sig.params)
    (ins : @& Ins Float bz.ofFnK_1.sig.bufs) : Float^[nx, ny] :=
  bz.ofFnK_1.run params ins (Fin nx × Fin ny)

/-! ### The rows -/

/-- The time of a call: at a small size the best of many short loops, so that a moment without other programs on
the core is enough; `reps` loops of `25` ms otherwise. -/
@[specialize] def time {α : Type} (reps n : Nat) (init : α) (f : α → α) : IO Float := do
  let (t, _, _) ← if n ≤ 1000 then timeCall (reps * 40) init f (calib := 2e5) (budget := 5e5) else timeCall reps init f
  pure t

/-- The bits of a tensor. -/
def bits {n : Nat} (x : Float^[n]) : Array UInt64 := (Array.finRange n).map fun i => x[i].toBits

/-- A row: the name, the time, whether the bits are those of the first row of the kernel. -/
def row (kernel path : String) (n : Nat) (t : Float) (same : Bool) : IO Unit :=
  IO.println s!"| {kernel} | {path} | {n} | {showNs t} | {if same then "equal" else "DIFFER"} |"

/-- The rows of `bz` on `nx × ny` points. -/
def bzRows (reps nx ny : Nat) : IO Unit := do
  let t (s : Nat) : Float^[nx, ny] := (mk id (h(nx, ny).numel) s : Float^[h(nx, ny).numel]).reindex rfl
  let ex := t 1
  let ey := t 2
  let bz0 := t 3
  let b (f : Float → Float → Float^[nx, ny] → Float^[nx, ny] → Float^[nx, ny] → Float^[nx, ny]) :=
    bits (flatT (f 0.1 0.2 ex ey bz0))
  let ref := b bzC
  let go (nm : String) (f : Float → Float → Float^[nx, ny] → Float^[nx, ny] → Float^[nx, ny] → Float^[nx, ny]) : IO Unit := do
    let tm ← time reps (nx * ny) bz0 (f 0.1 0.2 ex ey)
    row "bz" nm (nx * ny) tm (b f == ref)
  go "ofFnK" bzC
  go "ofFnK generic" bzGeneric
  go "host" bzHost
  go "host, axes given" bzHostAxes
  go "host, launch inlined" bzHostInlined
  if nx * ny ≤ 1000 then
    let params := bzParams nx ny 0.1 0.2
    let ins := bzIns ex ey bz0
    let tm ← time reps (nx * ny) (0 : Nat) fun s => s + (bzTuples 0.1 (Float.ofNat s) ex ey bz0).2.2.length
    row "bz" "the tuples alone" (nx * ny) tm true
    let tm ← time reps (nx * ny) (params, 0.0) fun (p, s) => (p, s + first id (flatT (bzHostOn nx ny p ins)))
    row "bz" "host, tuples given" (nx * ny) tm true

/-- The rows of `upd` on `n` entries. -/
def updRows (reps n : Nat) : IO Unit := do
  let x : Float^[n] := mk id n 1
  let y : Float^[n] := mk id n 2
  let l : Layout h(n) h(n) := Layout.rowMajor h(n)
  have hl : l.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap h(n)
  let ref := bits (updAlgebra l hl 0.5 x y)
  let go (nm : String) (f : Float^[n] → Float^[n]) : IO Unit := do
    let tm ← time reps n y f
    row "upd" nm n tm (bits (f y) == ref)
  go "algebra" (updAlgebra l hl 0.5 x)
  go "host" (updHost l hl 0.5 x)

/-- The rows of `value` on `n` points. -/
def valueRows (reps n : Nat) : IO Unit := do
  let D := ValueData.mk' n
  if hf : D.Fits then
    have h : D.Pre := Lemmas.pointValue_callsPre 2 cellBound D.params (Ins.views PointBufs D.ins) [n]
      (fun g hg a => hf g (by simpa [axesSize] using hg) a)
    let D : { D : ValueData n // D.Pre } := ⟨D, h⟩
    let ref := bits (valueMemo 2 cellBound D.1 D.2)
    let go (nm : String) (f : (D : ValueData n) → D.Pre → Float^[n]) : IO Unit := do
      -- the data are part of the state, so that the compiler does not take the launch out of the loop
      let tm ← time reps n (D, (0.0 : Float)) fun (D, s) => (D, s + Host.first id (f D.1 D.2))
      row "value" nm n tm (bits (f D.1 D.2) == ref)
    go "host" fun D h => valueHost D h
    go "memo" fun D h => valueMemo 2 cellBound D h
  else IO.println "value: a point is not in its block"

/-! ### A launch by a team -/

/-- `bz` on `nx × ny` points and `value` on `n` points by the launch of the host, whose team is its own choice. -/
def largeRows (reps nx ny n : Nat) : IO Unit := do
  let t (s : Nat) : Float^[nx, ny] := (mk id (h(nx, ny).numel) s : Float^[h(nx, ny).numel]).reindex rfl
  let ex := t 1
  let ey := t 2
  let bz0 := t 3
  let tm ← time reps (nx * ny) bz0 (bzHost 0.1 0.2 ex ey)
  row "bz" "host" (nx * ny) tm (bits (flatT (bzHost 0.1 0.2 ex ey bz0)) == bits (flatT (bzC 0.1 0.2 ex ey bz0)))
  let D := ValueData.mk' n
  if hf : D.Fits then
    have h : D.Pre := Lemmas.pointValue_callsPre 2 cellBound D.params (Ins.views PointBufs D.ins) [n]
      (fun g hg a => hf g (by simpa [axesSize] using hg) a)
    let D : { D : ValueData n // D.Pre } := ⟨D, h⟩
    let tm ← time reps n (D, (0.0 : Float)) fun (D, s) => (D, s + Host.first id (valueHost D.1 D.2))
    row "value" "host" n tm (bits (valueHost D.1 D.2) == bits (valueMemo 2 cellBound D.1 D.2))
  else IO.println "value: a point is not in its block"

/-! ### The first launch -/

/-- The least of `reps` times of `f k` in microseconds; `size` of the value is printed, so that it is computed. The kernel
is an argument of `f`, so that the compiler does not compute the value once for all calls. -/
@[noinline, nospecialize] def part {κ : Type 2} {α : Type} (reps : Nat) (nm : String) (k : κ) (f : κ → α) (size : α → Nat) : IO Unit := do
  let mut best := 1e9
  let mut sz := 0
  for _ in [0:reps] do
    let t0 ← IO.monoNanosNow
    let a ← IO.lazyPure fun _ => f k
    let t1 ← IO.monoNanosNow
    best := min best ((t1 - t0).toFloat / 1000.0)
    sz := size a
  IO.println s!"  {nm}: {fmt2 best} us ({sz})"

/-- What the first launch of the kernel `k` at `Float64` computes, part by part. -/
def parts (reps : Nat) (nm : String) (k : Kernel) : IO Unit := do
  let t ← Host.Jit.theTarget
  let pl := Host.Plan.of k
  let body := Host.bodyText k .f64 .i64
  let entry := Host.Jit.entryPiece k pl .f64 Host.Jit.bodyName
  let txt := Host.Jit.textOf body entry t
  IO.println s!"parts of the first launch of {nm}"
  part reps "Kernel.bound" k (·.bound) fun b => (b.map (·.terms.length)).getD 0
  part reps "Kernel.boundsWhen" k (·.boundsWhen true) fun b => (b.map (·.flatten.length)).getD 0
  part reps "the body" k (Host.bodyText · .f64 .i64) (·.length)
  part reps "the entry, plan given" k (Host.Jit.entryPiece · pl .f64 Host.Jit.bodyName) (·.length)
  part reps "the text from its pieces" k (fun k => Host.Jit.textOf body (entry ++ toString k.groupSize) t) (·.length)
  part reps "the digest of the text" k (fun k => Host.Jit.hashText (txt ++ toString k.groupSize)) (·.length)
  part reps "the facts" k Host.Jit.Facts.of (·.words.toNat)

/-- The time of the first and of the second launch of each kernel in this process (`hostKernelLaunchBench first`): the
first prints the text of the kernel and looks it up. -/
def first (reps : Nat) : IO Unit := do
  let t (s : Nat) : Float^[2, 2] := (Host.mk id (h(2, 2).numel) s : Float^[h(2, 2).numel]).reindex rfl
  let x : Float^[4] := Host.mk id 4 1
  let l : Layout h(4) h(4) := Layout.rowMajor h(4)
  have hl : l.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap h(4)
  let run {n : Nat} (nm : String) (f : Float → Float^[n]) : IO Unit := do
    for i in [0:2] do
      let t0 ← IO.monoNanosNow
      let s := (bits (f (0.5 + i.toFloat))).size
      let t1 ← IO.monoNanosNow
      IO.println s!"{nm}, launch {i + 1}: {(t1 - t0) / 1000} us ({s})"
  run "bz" fun a => flatT (bzHost a 0.2 (t 1) (t 2) (t 3))
  run "upd" fun a => updHost l hl a x x
  let D := ValueData.mk' 4
  if hf : D.Fits then
    have h : D.Pre := Lemmas.pointValue_callsPre 2 cellBound D.params (Ins.views PointBufs D.ins) [4]
      (fun g hg a => hf g (by simpa [axesSize] using hg) a)
    run "value" fun a => if a < 0 then valueMemo 2 cellBound D h else valueHost D h
  parts reps "bz" bz.ofFnK_1.toKernel
  parts reps "upd" (updN .axpy 1).toKernel
  parts reps "value" (pointValue.built 2)

/-! ### Halo fills: launches with many lists of conditions -/

open NumLean.Tests.KernelLang.Host in
/-- The launches of the halo fill of an axis (`plane := false`) or of a plane, periodic: the first one, a later one, and a hash of
the bits. -/
def haloRows (reps : Nat) (plane : Bool) : IO Unit := do
  let row {J : Type} {nJ : Nat} [IndexType J nJ] (nm : String) (f : Float → Tensor (Float^⟦3⟧) J) : IO Unit := do
    let t0 ← IO.monoNanosNow
    let y ← IO.lazyPure fun _ => f 0.5
    let t1 ← IO.monoNanosNow
    let hash := (Array.finRange nJ).foldl (init := (1469598103934665603 : UInt64)) fun h j =>
      (List.finRange 3).foldl (init := h) fun h k => (h ^^^ y[IndexType.fromFin (I := J) j][k].toBits) * 1099511628211
    -- the state is a number computed from the result, so that every launch runs
    let (t, _, _) ← timeCall reps 0.5 fun a =>
      let y := f a
      if h : 0 < nJ then y[IndexType.fromFin (I := J) ⟨0, h⟩][(0 : Fin 3)] else a
    IO.println s!"{nm}: first {showNs (t1 - t0).toFloat}, later {showNs t}, bits {hash}"
    (← IO.getStdout).flush
  if plane then
    let g : Float^[2, 2, 3] := (Host.mk id 12 5 : Float^[12]).reindex rfl
    for (n, m) in [(1, 1), (32, 32), (300, 300)] do
      let u : Float^[n, m, 3] := (Host.mk id (n * (m * 3)) 9 : Float^[n * (m * 3)]).reindex rfl
      row s!"fill2 {n} x {m}" fun a => HaloFill.fill2At64 (if a == a then 3 else 0) 3 3 3 g u
  else
    let g : Float^[1, 2, 3] := (Host.mk id 6 5 : Float^[6]).reindex rfl
    for n in [1, 100, 100000] do
      let u : Float^[n, 3] := (Host.mk id (n * 3) 9 : Float^[n * 3]).reindex rfl
      row s!"fill {n}" fun a => HaloFill.fill64 (if a == a then 3 else 0) 3 g u

/-! ### Launches inside a generic definition -/

/-- The operations `ops` on `n` entries, named `path`: the time of each, and whether the bits are those of `ref`. -/
@[noinline] def genericRows (reps n : Nat) (path : String) (ops ref : StepOps Float n) : IO Unit := do
  let u : Float^[n] := Host.mk id n 1
  let v : Float^[n] := Host.mk id n 2
  let w : Float^[n + 1] := Host.mk id (n + 1) 3
  let go (nm : String) (op : StepOps Float n → Float^[n] → Float^[n]) : IO Unit := do
    row nm path n (← time reps n u (op ops)) (bits (op ops u) == bits (op ref u))
  go "stage" fun o => o.stage 0.001
  go "map" fun o => o.scale 0.5
  go "updateK" fun o x => o.relax 0.1 x v
  let num (nm : String) (op : StepOps Float n → Float → Float) : IO Unit := do
    row nm path n (← time reps n 0.0 (op ops)) ((op ops 1.0).toBits == (op ref 1.0).toBits)
  num "mapMax" fun o s => s + o.speed w
  num "mapSum" fun o s => s + o.total u

/-- The stages `ops` on `n` entries of two numbers, as `genericRows`. -/
@[noinline] def vecRows (reps n : Nat) (path : String) (ops ref : VecOps Float 2 n) : IO Unit := do
  let x : Float^[n, 2] := (Host.mk id (n * 2) 1 : Float^[n * 2]).reindex rfl
  let u : Tensor (Float^⟦2⟧) (Fin n) := Tensor.ofFnK fun i => ⊞ (k : Fin 2) => x[(i, k)]
  let bits (v : Tensor (Float^⟦2⟧) (Fin n)) : Array UInt64 :=
    (Array.finRange n).flatMap fun i => #[v[i][(0 : Fin 2)].toBits, v[i][(1 : Fin 2)].toBits]
  let go (nm : String) (op : VecOps Float 2 n → Tensor (Float^⟦2⟧) (Fin n) → Tensor (Float^⟦2⟧) (Fin n)) : IO Unit := do
    row nm path n (← time reps n u (op ops)) (bits (op ops u) == bits (op ref u))
  go "small tensors 1" fun o => o.euler 0.001
  go "small tensors 2" fun o v => o.combine 0.5 0.001 u v

/-- **The registered entries serve the launches** (`hostKernelLaunchBench check`, run with `NUMLEAN_JIT=off`): launches
so large that the interpreter would stop the program, with the bits of other compiled code or of a loop, and no kernel
that the JIT compiled or loaded. Fails (exit code `1`) otherwise. -/
def check : IO Unit := do
  let n := 200000
  let bad ← IO.mkRef false
  let say (nm : String) (ok : Bool) : IO Unit := do
    IO.println s!"{nm}: {if ok then "equal" else "DIFFER"}"
    unless ok do bad.set true
  let t (s : Nat) : Float^[400, 500] := (Host.mk id (h(400, 500).numel) s : Float^[h(400, 500).numel]).reindex rfl
  say "bz" (bits (flatT (bzHost 0.1 0.2 (t 1) (t 2) (t 3))) == bits (flatT (bzC 0.1 0.2 (t 1) (t 2) (t 3))))
  let x : Float^[n] := Host.mk id n 1
  let y : Float^[n] := Host.mk id n 2
  let l : Layout h(n) h(n) := Layout.rowMajor h(n)
  have hl : l.Injective := FinHTupleMap.Lemmas.injective_rowMajorMap h(n)
  say "upd" (bits (updHost l hl 0.5 x y) == bits (updAlgebra l hl 0.5 x y))
  let D := ValueData.mk' n
  if hf : D.Fits then
    have h : D.Pre := Lemmas.pointValue_callsPre 2 cellBound D.params (Ins.views PointBufs D.ins) [n]
      (fun g hg a => hf g (by simpa [axesSize] using hg) a)
    say "value" (bits (valueHost D h) == bits (valueMemo 2 cellBound D h))
  else
    IO.println "value: a point is not in its block"
    bad.set true
  let compiled ← Host.Jit.count 0
  let loaded ← Host.Jit.count 1
  IO.println s!"compiled {compiled}, loaded {loaded}"
  if (← bad.get) || compiled != 0 || loaded != 0 then
    throw <| IO.userError "check: a launch differs, or an entry was not registered"

end NumLean.Benchmarks.Host.KernelLaunchBench

open NumLean.KernelLang NumLean.Benchmarks.Host.KernelLaunchBench in
def main (args : List String) : IO Unit := do
  let reps := (args.tail.head?.bind String.toNat?).getD 10
  if args.head? == some "one" then
    for _ in [0:3] do bzRows reps 1 1; updRows reps 1; valueRows reps 1
    return
  if args.head? == some "large" then
    IO.println s!"threads {← (Host.Par.threads : BaseIO UInt32)}\n| kernel | path | n | time | bits |\n|---|---|---|---|---|"
    for (nx, ny, n) in [(100, 100, 10000), (1000, 1000, 1000000), (4000, 2500, 1000000)] do largeRows reps nx ny n
    return
  if args.head? == some "first" then
    first reps
    return
  if args.head? == some "halo" then
    haloRows reps false
    haloRows reps true
    return
  if args.head? == some "generic" then
    IO.println s!"load {(← IO.FS.readFile "/proc/loadavg").trimAscii}\n| kernel | path | n | time | bits |\n|---|---|---|---|---|"
    for n in [1, 128, 1000, 10000] do
      genericRows reps n "own definition" handOps handOps
      genericRows reps n "in a generic one" genericOps handOps
      vecRows reps n "own definition" handVec handVec
      vecRows reps n "in a generic one" genericVec handVec
    return
  if args.head? == some "check" then
    check
    return
  if args.head? == some "bz" then
    bzRows reps 10 100; bzRows reps 1000 1000
    return
  let load := (← IO.FS.readFile "/proc/loadavg").trimAscii
  IO.println s!"load {load}\n| kernel | path | n | time | bits |\n|---|---|---|---|---|"
  for (nx, ny) in [(1, 1), (10, 100), (1000, 1000)] do bzRows reps nx ny
  for n in [1, 1000, 1000000] do updRows reps n
  for n in [1, 1000, 1000000] do valueRows reps n
