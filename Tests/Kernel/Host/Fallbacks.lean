/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Host.JitOperands

/-!
# No silent fall-backs: interpreted launches, launches with bounds tests, the CPU

The paths of a launch that give the right value slowly are reported (`docs/design/kernels.md`, "No silent
fall-backs"). Each case runs in a child process (this test program, `NUMLEAN_TEST_FALLBACK_CHILD=<case>`), since the
environment and the counts are those of a process:

* `interp`: a launch of four work items that the host's test refuses (an offset of `10 ^ 30`), five times. The child prints
  `interpretedLaunches` before (empty: the test program interprets nothing when it starts) and after: one description,
  five launches, and the C of the kernel printed for the description once (`Host.Jit.describedCount`). Without settings nothing is printed on standard error; under
  `NUMLEAN_JIT=warn` one line, at the first launch; under `NUMLEAN_STRICT_COMPILED=1` the child stops with the reason
  and the variable (exit code `1`), and with `NUMLEAN_ALLOW_SEMANTICS=1` beside it runs with the line of the opt-in.

* `tested`: `offK` over `13` entries at the offsets `1`, `2`, `1` (the last loads are out of bounds: the C with bounds
  tests, `Host.Verdict.i64`) and `0` (without). The child prints `Host.Jit.testedLaunches`: one kernel, three launches,
  the first by the general way, the others by the fast path of C. Under `NUMLEAN_JIT=warn` one line.

* `paths`: launches with bounds tests in place on tuples (`launch_one_in`) and on operands (`launch_on`), three of each
  kernel, each counted by its own fast path after the first.
* `rebuilt`: the launches of `genericOps`, a structure of functions generic in the scalar and the size whose lambdas launch: each
  three times, none with a kernel object made for the launch (`Host.Jit.rebuiltLaunches` is empty); so too `vecOps`, whose kernels
  are arguments of a library function (`libOps`) and store small tensors. Then a kernel made from a number at each
  of five launches: one kernel, five launches, and under `NUMLEAN_JIT=warn` one line, at the second.
* `asked`: five times a question for the code (`KernelOps.loopOr`) and the launch of the same object: five, not ten.
* `forgotten`: kernels that the memo of the runtime does not recognise, each counted and reported from its first launch on: `tableK`,
  whose object is too large to compare, three times, and a kernel that the memo has dropped for 20000 others.
* `default`: `lostSquare`, generic without `[KernelOps R]`, at `Float`: the default `KernelOps`, five times. Counted under
  the kernel (named as the host names it, described once), one line under `NUMLEAN_JIT=warn`, a stop under `NUMLEAN_STRICT_COMPILED=1`.

The kernels of this module (`kernels_of%`), the verdicts of `offK` and of three `Tensor.ofFnK` call sites (`Tensor.ofFnKVerdict`) are checked when this module is
compiled. The type of `Host.Jit.cpuSupports` is pinned when this module is compiled (gap `nf-cpu-supports`, closed by
`e71a802c`): an action, so `native_decide` has no value of it to evaluate.

Run: `NUMLEAN_TEST_GROUP=KernelLang.Host.Fallbacks.run .lake/build/bin/tests`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.Fallbacks

open NumLean NumLean.KernelLang NumLean.Tensor

/-! ### The CPU is asked in `BaseIO` -/

/-- `cpuSupports` and `theTarget` are actions: what the CPU has is no value of the logic. -/
example : (Host.Jit.cpuSupports : String → BaseIO Bool) = Host.Jit.cpuSupports := rfl
example : (Host.Jit.theTarget : BaseIO String) = Host.Jit.theTarget := rfl
example : (Host.Jit.cpuTargets : BaseIO (List String)) = Host.Jit.cpuTargets := rfl

/-! ### The kernels -/

/-- A load at an offset that is a parameter. -/
def offK : ElemKernel .real := kernel% (p : int) [x] => return x[gid + p]

/-- `13` entries. -/
def input : Float^[13] := Tensor.ofFn fun i => Float.ofNat i.val + 0.5

/-- A digest of the bits of a tensor. -/
def digest {m : Nat} (t : Float^[m]) : UInt64 :=
  (List.finRange m).foldl (fun h i => mixHash h t[i].toBits) 7

/-- The launch of `offK` at the offset `p` over `n` work items. -/
@[noinline] def offRun (p : Int) (n : Nat) : UInt64 :=
  digest (offK.runFlat (p, ()) (↑input, ()) [n])

/-! ### Verdicts

`offK` at the offset `p` over `13` work items of a buffer of `13`: in bounds at `p = 0`; at `p = 1` the last load is not,
so the C runs with its bounds tests. -/

/-- The buffers of `offK`. -/
def offIns : Ins Float offK.toKernel.sig.bufs := (↑input, ())

#guard Host.verdict offK.toKernel ((0 : Int), ()) offIns [13] [13] false == .i64In
#guard Host.verdict offK.toKernel ((1 : Int), ()) offIns [13] [13] false == .i64

/-! The verdict of a `Tensor.ofFnK` call site, from its function (`Tensor.ofFnKVerdict`). -/

/-- A map over the entries: in bounds by typing. -/
def twice (x : Float^[13]) : Host.Verdict := Tensor.ofFnKVerdict fun i : Fin 13 => x[i] * 2

/-- The next entry by a selection, at a literal size: in bounds. -/
def next (x : Float^[13]) : Host.Verdict :=
  Tensor.ofFnKVerdict fun i : Fin 13 => x[(⟨if i.val + 1 < 13 then i.val + 1 else 0, by split <;> omega⟩ : Fin 13)]

/-- The same at a size known at run time, as Lanyon's Maxwell: the selected index is at most `n - 1` when `n ≥ 1` (a
bound of one branch under the condition that it is at least the literal of the other, `upperIf`), so the launch runs
without bounds tests. The guard of the selection itself is still not used. -/
def nextN {n : Nat} (x : Float^[n]) : Host.Verdict :=
  Tensor.ofFnKVerdict fun i : Fin n => x[(⟨if i.val + 1 < n then i.val + 1 else 0, by split <;> omega⟩ : Fin n)]

/-- Lanyon's Burgers neighbour `i - 1` by a comparison and a subtraction on `ℕ` (`compile_ofFn`: `max(i - 1, 0)`): the guard
`1 ≤ i` bounds `i - 1` below by `0`, so the clamp is `i - 1` itself, and `i + n - 1 ≤ n - 1` where `i ≤ 0`
(`Tests/Kernel/Machine/Neighbours.lean`). -/
def prevN {n : Nat} (x : Float^[n]) : Host.Verdict :=
  Tensor.ofFnKVerdict fun i : Fin n =>
    x[(⟨if 1 ≤ i.val then i.val - 1 else i.val + n - 1, by have := i.isLt; split <;> omega⟩ : Fin n)]

/-- `i + 2` modulo `n` by two comparisons and a subtraction on `ℕ` (Lanyon's `next2`). -/
def next2N {n : Nat} (x : Float^[n]) : Host.Verdict :=
  Tensor.ofFnKVerdict fun i : Fin n =>
    x[(⟨if i.val + 2 < n then i.val + 2 else if i.val + 2 < 2 * n then i.val + 2 - n else 0,
      by have := i.isLt; split <;> (try split) <;> omega⟩ : Fin n)]

/-- A load guarded by `h : 1 ≤ i` at `i - 1`. -/
def guardN {n : Nat} (x : Float^[n]) : Host.Verdict :=
  Tensor.ofFnKVerdict fun i : Fin n => if h : 1 ≤ i.val then x[(⟨i.val - 1, by omega⟩ : Fin n)] else 0

#guard twice input == .i64In
#guard next input == .i64In
#guard nextN input == .i64In
#guard prevN input == .i64In
#guard next2N input == .i64In
#guard guardN input == .i64In

/-! ### The kernels of this module (`kernels_of%`) -/

namespace Given

/-- A launch of a kernel that is an argument: it is known when the definition is called only. -/
def runGiven (k : ElemKernel .real) (ps : Env Float k.sig.params) (ins : Ins Float k.sig.bufs) :
    Float^[axesSize [4] * Ty.real.outWidth] :=
  k.runFlat ps ins [4]

end Given

/-- A private helper that launches: found by the name it has in the source. -/
private def privTriple (x : Float^[13]) : Float^[13] := Tensor.ofFnK fun i => x[i] * 3

/-- The kernels that the declarations of this module launch: `offK`, by hand in `offRun`, and the kernel of the private
`privTriple`. (`child` launches through `offRun`; `twice`, `next`, `nextN` launch nothing.) -/
def mine : List (Lean.Name × Kernel) :=
  kernels_of% NumLean.Tests.KernelLang.Host.Fallbacks without NumLean.Tests.KernelLang.Host.Fallbacks.Given

#guard mine.map (·.1) ==
  [`NumLean.Tests.KernelLang.Host.Fallbacks.offRun, `NumLean.Tests.KernelLang.Host.Fallbacks.privTriple]
#guard mine.map (fun (_, k) => k.toHostC .f64 .i32) ==
  [offK.toKernel.toHostC .f64 .i32, (ElemKernel.toKernel privTriple.ofFnK_1).toHostC .f64 .i32]

/-- error: kernels_of%: the kernels of 1 declarations cannot be read closed -/
#guard_msgs (substring := true) in
example : List (Lean.Name × Kernel) := kernels_of% NumLean.Tests.KernelLang.Host.Fallbacks.Given

/-! ### A generic definition without `[KernelOps R]`

It finds the default instance, the interpreter, at every scalar (SciLeanAMR's gap 22; `Tests/Kernel/OfFn/Pow.lean` was one). -/

section Lost

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

/-- Squares, by the default `KernelOps` at every scalar. -/
@[noinline] def lostSquare {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] * x[i]

end Lost

/-! ### Launches with bounds tests by the other fast paths of C

`updN` at positions outside of the tensors (`[5, 1, -4, 2]` over `19` work items, as `JitOperands.updatesAt`): the C with
bounds tests. `updN .axpy` is launched as an update in place on tuples (`Host.Jit.launchOperandsSlow`, then
`numlean_jit_launch_one_in`), `updN .set` on operands (`JitOperands.launch`, then `numlean_jit_launch_on` by
`JitOperands.one`): two kernels, so each count is of one path. -/

section Paths

variable {R Rs : Type} [RealModelOps R Rs]

/-- The run-time body of `onTuples`. -/
unsafe def onTuplesImpl (l : JitOperands.Launch R) {m n p : Nat} (y : R^[m]) (x : R^[n]) (z : R^[p]) : R^[m] :=
  let i := fun j => l.ints.getD j 0
  (Host.Jit.launchOperandsSlow (HasHostScalar.hostScalar : Option (HostScalar R Rs)) l.k l.real l.ints.length l.own l.reads
    lcProof lcProof l.c (i 0) (i 1) (i 2) (i 3) (i 4) (i 5) (i 6) (i 7) y x z l.axis l.e lcProof lcProof).1

/-- The launch of `l` on tuples, whose one output is the storage of its first input (`launchOneIn` first). -/
@[implemented_by onTuplesImpl, noinline]
opaque onTuples (l : JitOperands.Launch R) {m n p : Nat} (y : R^[m]) (x : R^[n]) (z : R^[p]) : R^[m]

end Paths

/-- `updN op` outside of the tensors. -/
def outside (op : Update.Op) : JitOperands.Launch Float :=
  { k := updN.built op 1, real := true, own := true, reads := 1, c := 0.3, ints := [5, 1, -4, 2], axis := true, e := 19 }

/-- The tensors of `outside`. -/
@[noinline] def ys (seed : Nat) : Float^[23] := Tensor.ofFn fun i => Float.ofNat ((i.val + seed) * 3 % 7) * 0.21 + 0.1

/-! ### Kernel objects made for a launch -/

section Objects

variable {R Rs : Type} [RealModelOps R Rs]

/-- Functions that launch, one of each kind of launch of `compile_ofFn` and `compile_map`. -/
structure LaunchOps (R : Type) {Rs : Type} [RealModelOps R Rs] (n : Nat) where
  scalars : R → R^[n] → R^[n]
  vectors : R^[n] → Tensor (R^⟦2⟧) (Fin n)
  pair : R^[n] → R^[n] × R^[n]
  mapped : R → R^[n] → R^[n]
  zipped : R^[n] → R^[n] → R^[n]
  updated : R^[n] → R^[n] → R^[n]
  sum : R^[n] → R
  largest : R^[n + 1] → R

-- without the constants that the compiler of Lean makes of closed terms: the kernel objects are constants by themselves
set_option compiler.extract_closed false in
/-- Every launch is in a lambda of a generic definition. -/
@[noinline] def genericOps {n : Nat} : LaunchOps R n where
  scalars := fun a x => Tensor.ofFnK fun i => a * x[i] + 1
  vectors := fun x => Tensor.ofFnK fun i => ⊞ (k : Fin 2) => if k.val = 0 then x[i] else x[i] * x[i]
  pair := fun x => Tensor.ofFnK₂ fun i => (x[i] + 1, x[i] * 2)
  mapped := fun a x => x.map fun v => v * v + a
  zipped := fun x y => x.zipWith (fun v w => v * w + 3) y
  updated := fun x y => x.updateK fun j v => v - y[j] * 2
  sum := fun x => x.mapSum fun v => v * 5
  largest := fun x => x.mapMax fun v => v * 7

/-- The launches of `genericOps`, once each, at the seed `s`. -/
@[noinline] def launchAll {n : Nat} (ops : LaunchOps Float n) (s : Nat) : UInt64 :=
  let x (s : Nat) : Float^[n] := Tensor.ofFn fun i => Float.ofNat ((i.val + s) * 3 % 7) * 0.21 + 0.1
  let w : Float^[n + 1] := Tensor.ofFn fun i => Float.ofNat ((i.val + s) * 5 % 11)
  let v := ops.vectors (x s)
  let p := ops.pair (x s)
  let ds := [digest (ops.scalars 0.5 (x s)), digest p.1, digest p.2, digest (ops.mapped 0.5 (x s)),
    digest (ops.zipped (x s) (x (s + 1))), digest (ops.updated (x s) (x (s + 1))), (ops.sum (x s)).toBits, (ops.largest w).toBits]
  (List.finRange n).foldl (fun h i => mixHash h v[i][(1 : Fin 2)].toBits) (ds.foldl mixHash 7)

/-- Two steps whose entries are small tensors. -/
structure VecOps (R : Type) {Rs : Type} [RealModelOps R Rs] (m n : Nat) where
  step : R → Tensor (R^⟦m⟧) (Fin n) → Tensor (R^⟦m⟧) (Fin n)
  join : R → Tensor (R^⟦m⟧) (Fin n) → Tensor (R^⟦m⟧) (Fin n) → Tensor (R^⟦m⟧) (Fin n)

/-- **The steps of any functions of a cell**, whose kernels are arguments, compiled where it is used. The extent `m` of an entry is
part of the type of a kernel object and a variable of the lambdas. -/
@[inline, jit_unfold] def libOps {m n : Nat} (cell : R → Tensor (R^⟦m⟧) (Fin n) → Fin n → R^⟦m⟧)
    (pair : R → Tensor (R^⟦m⟧) (Fin n) → Tensor (R^⟦m⟧) (Fin n) → Fin n → R^⟦m⟧)
    (kS : ∀ (t : R) (u : Tensor (R^⟦m⟧) (Fin n)), KernelLang.OfFnKernel R (cell t u))
    (kJ : ∀ (t : R) (u v : Tensor (R^⟦m⟧) (Fin n)), KernelLang.OfFnKernel R (pair t u v)) : VecOps R m n where
  step := fun t u => Tensor.ofFnK _ (kS t u)
  join := fun t u v => Tensor.ofFnK _ (kJ t u v)

set_option compiler.extract_closed false in
/-- `libOps` at a rotation, generic in the scalar and the size. -/
@[noinline] def vecOps {n : Nat} : VecOps R 2 n :=
  libOps (fun t u i => ⊞ (k : Fin 2) => if k.val = 0 then u[i][(0 : Fin 2)] + t * u[i][(1 : Fin 2)] else
      u[i][(1 : Fin 2)] - t * u[i][(0 : Fin 2)])
    (fun t u v i => ⊞ (k : Fin 2) => t * u[i][k] + v[i][k]) (by intro t u; compile_ofFn) (by intro t u v; compile_ofFn)

/-- The launches of `vecOps`, once each, at the seed `s`. -/
@[noinline] def launchVec {n : Nat} (ops : VecOps Float 2 n) (s : Nat) : UInt64 :=
  let u : Tensor (Float^⟦2⟧) (Fin n) := Tensor.ofFn fun i => ⊞ (k : Fin 2) => Float.ofNat ((i.val + k.val + s) * 3 % 7) * 0.21
  let v := ops.join 0.5 (ops.step 0.25 u) u
  (List.finRange n).foldl (fun h i => mixHash (mixHash h v[i][(0 : Fin 2)].toBits) v[i][(1 : Fin 2)].toBits) 7

/-- A load at an offset that is part of the kernel: another kernel for every `p`. -/
def shiftK (p : Nat) : ElemKernel .real := kernel% [x] => return x[gid + ↑(p)]

/-- The launch of `shiftK p`, whose kernel object is made here. -/
@[noinline] def shiftRun (p : Nat) (x : Float^[13]) : UInt64 :=
  digest ((shiftK p).runFlat () (↑x, ()) [13 - p])

/-- The launch of `shiftK p` by the object `K`. -/
@[noinline] def shiftRunBy (p : Nat) (K : Kernel) (hK : K = (shiftK p).toKernel) (x : Float^[13]) : UInt64 :=
  digest ((shiftK p).runFlat () (↑x, ()) [13 - p] K hK)

/-- `KernelOps.loopOr` above every floor, whose loop and whose launch are one launch, of the object that the question for the code
has. -/
@[noinline] def askRun (p : Nat) (x : Float^[13]) : UInt64 :=
  let K := (shiftK p).toKernel
  let go : Unit → UInt64 := fun _ => shiftRunBy p K rfl x
  KernelOps.loopOr Float .entries 1000000 K go go (Eq.refl (go ()))

/-- A kernel that holds the numbers `t`: the first two of them are in its C, the graph of the object has all. -/
@[reducible] def tableK (t : List Nat) : ElemKernel .real where
  sig := { params := [], bufs := [.real] }
  body := .ret (.rbin .add (.load .here .gid)
    (.comp (.vofFn (s := h(2)) fun i => .litNat (t.getD i.val 0)) (.litInt 1)))

/-- The launch of `tableK t`, whose kernel object is made here. -/
@[noinline] def tableRun (t : List Nat) (x : Float^[13]) : UInt64 := digest ((tableK t).runFlat () (↑x, ()) [13])

/-- `Host.Jit.Prepared.ofKernelMemo` of `n` kernels, so that the memo has each: more than it keeps, for a large `n`. -/
unsafe def fillMemoImpl (n : Nat) : BaseIO USize := do
  let mut s : USize := 0
  for p in [0:n] do
    s := s + (Host.Jit.Prepared.ofKernelMemo (shiftK (1000 + p)).toKernel).cell.peek 0
  return s

@[implemented_by fillMemoImpl]
opaque fillMemo (n : Nat) : BaseIO USize

end Objects

/-! ### The children -/

-- A case is a closed term: extracted, it would be computed when the program starts, not when the case runs.
set_option compiler.extract_closed false in
/-- **The child** of the case `c`: runs it and prints what it counted. -/
def child (c : String) : IO Unit := do
  match c with
  | "interp" =>
    IO.println s!"before: {← interpretedLaunches}"
    let mut vs : Array UInt64 := #[]
    -- two offsets, so that the compiler does not share one launch between the two
    let d0 ← Host.Jit.describedCount
    for p in [10 ^ 30, 10 ^ 30 + 1, 10 ^ 30 + 2, 10 ^ 30 + 3, 10 ^ 30 + 4] do
      vs := vs.push (offRun p 4)
    IO.println s!"values: {vs}"
    -- the C of the kernel is printed for its description once, not at each of the five launches
    IO.println s!"described: {(← Host.Jit.describedCount) - d0}"
    IO.println s!"interpreted: {← interpretedLaunches}"
  | "tested" =>
    IO.println s!"before: {← Host.Jit.testedLaunches}"
    let mut vs : Array UInt64 := #[]
    for p in [1, 2, 1, 0] do
      vs := vs.push (offRun p 13)
    IO.println s!"values: {vs}"
    IO.println s!"tested: {← Host.Jit.testedLaunches}"
    IO.println s!"interpreted: {← interpretedLaunches}"
  | "paths" =>
    let no : Float^[0] := Tensor.replicate 0
    let x := ys 5
    -- in place on tuples, three times: the first by the general way, then `launch_one_in`
    let mut d : UInt64 := 0
    for s in [0, 1, 2] do
      d := mixHash d (digest (onTuples (outside .axpy) (ys s) x no))
    -- on operands: the first by the general way, then `launch_on` twice
    d := mixHash d (digest (JitOperands.launch (outside .set) (ys 3) x no))
    let mut ran := 0
    for s in [4, 6] do
      let (r, t) := JitOperands.one (outside .set) (ys s) x no
      if r then ran := ran + 1
      d := mixHash d (digest t)
    IO.println s!"values: {d}, launch_on ran {ran}"
    IO.println s!"tested: {← Host.Jit.testedLaunches}"
  | "rebuilt" =>
    let mut vs : Array UInt64 := #[]
    for s in [1, 2, 3] do
      -- above the sizes at which a map is Lean's loop
      vs := vs.push (launchAll (genericOps (n := 1000)) s)
      vs := vs.push (launchVec (vecOps (n := 9)) s)
    IO.println s!"constants: {← Host.Jit.rebuiltLaunches}"
    for s in [1, 2, 3, 4, 5] do
      vs := vs.push (shiftRun 2 (Tensor.ofFn fun i => Float.ofNat (i.val * s)))
    IO.println s!"values: {vs}"
    IO.println s!"rebuilt: {← Host.Jit.rebuiltLaunches}"
  | "asked" =>
    let mut vs : Array UInt64 := #[]
    for s in [1, 2, 3, 4, 5] do
      vs := vs.push (askRun 2 (ys s |> fun y => Tensor.ofFn fun i => y[(⟨i.val, by omega⟩ : Fin 23)]))
    IO.println s!"values: {vs}"
    IO.println s!"rebuilt: {← Host.Jit.rebuiltLaunches}"
  | "forgotten" =>
    let mut vs : Array UInt64 := #[]
    -- objects too large to compare
    let t := (List.range 300000).map (· + 3)
    let x (s : Nat) : Float^[13] := Tensor.ofFn fun i => Float.ofNat (i.val * s)
    vs := vs.push (tableRun t (x 1))
    IO.println s!"first: {← Host.Jit.rebuiltLaunches}"
    for s in [2, 3] do
      vs := vs.push (tableRun t (x s))
    IO.println s!"table: {← Host.Jit.rebuiltLaunches}"
    -- a kernel that the memo knows and has dropped
    vs := vs.push (shiftRun 2 (x 1))
    let _ ← fillMemo 20000
    IO.println s!"known: {← Host.Jit.rebuiltLaunches}"
    vs := vs.push (shiftRun 2 (x 2))
    IO.println s!"values: {vs}"
    IO.println s!"dropped: {← Host.Jit.rebuiltLaunches}"
  | "default" =>
    IO.println s!"before: {← interpretedLaunches}"
    let mut vs : Array UInt64 := #[]
    let d0 ← Host.Jit.describedCount
    for s in [1, 2, 3, 4, 5] do
      vs := vs.push (digest (lostSquare (ys s)))
    IO.println s!"values: {vs}"
    IO.println s!"described: {(← Host.Jit.describedCount) - d0}"
    IO.println s!"interpreted: {← interpretedLaunches}"
  | _ => throw <| IO.userError s!"no fallback case {c}"

/-- Runs the case `c` in a child process with the variables `env` (and none of those of the test). -/
def spawn (c : String) (env : List (String × String)) : IO IO.Process.Output := do
  let app ← IO.appPath
  let vars := ["NUMLEAN_JIT", "NUMLEAN_STRICT_COMPILED", "NUMLEAN_ALLOW_SEMANTICS"].map fun v => (v, env.lookup v)
  IO.Process.output { cmd := app.toString, env := (("NUMLEAN_TEST_FALLBACK_CHILD", some c) :: vars).toArray }

/-- Whether `sub` occurs in `s`. -/
def has (s sub : String) : Bool := (s.splitOn sub).length > 1

/-- The number of occurrences of `sub` in `s`. -/
def count (s sub : String) : Nat := (s.splitOn sub).length - 1

/-- **The test** (see the module documentation). -/
def run : IO Unit := do
  let fail (m : String) : IO Unit := throw <| IO.userError s!"Fallbacks: {m}"
  -- interpreted launches
  let o ← spawn "interp" []
  unless o.exitCode == 0 && has o.stdout "before: []" && has o.stdout "(host), 5)]" && count o.stdout "(host)" == 1 &&
      has o.stdout "described: 1\n" &&
      !has o.stderr "NumLean:" do
    fail s!"interp: five small refused launches are not counted once each, described once, silently (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  let o ← spawn "interp" [("NUMLEAN_JIT", "warn")]
  unless o.exitCode == 0 && count o.stderr "runs the reference semantics" == 1 &&
      has o.stderr "(host) runs the reference semantics" && has o.stderr "not below 2^63" do
    fail s!"interp: under NUMLEAN_JIT=warn not one line with the reason (exit {o.exitCode}):\n{o.stderr}"
  let o ← spawn "interp" [("NUMLEAN_STRICT_COMPILED", "1")]
  unless o.exitCode == 1 && has o.stdout "before: []" && !has o.stdout "values:" &&
      has o.stderr "NUMLEAN_STRICT_COMPILED=1" && has o.stderr "(host) has no compiled code for this launch" do
    fail s!"interp: under NUMLEAN_STRICT_COMPILED=1 a small launch does not stop (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  let o ← spawn "interp" [("NUMLEAN_STRICT_COMPILED", "1"), ("NUMLEAN_ALLOW_SEMANTICS", "1")]
  unless o.exitCode == 0 && has o.stdout "values:" && has o.stderr "running the reference semantics" do
    fail s!"interp: the opt-in does not run a strict launch (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  -- launches with bounds tests
  let o ← spawn "tested" []
  unless o.exitCode == 0 && has o.stdout "before: []" && has o.stdout "parameters and the C" && has o.stdout ", 3)]" &&
      count o.stdout "parameters and the C" == 1 && has o.stdout "interpreted: []" && !has o.stderr "NumLean:" do
    fail s!"tested: three launches with bounds tests are not counted once each, silently (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  let o ← spawn "tested" [("NUMLEAN_JIT", "warn")]
  unless o.exitCode == 0 && count o.stderr "runs with bounds tests" == 1 && has o.stdout ", 3)]" do
    fail s!"tested: under NUMLEAN_JIT=warn not one line (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  let o ← spawn "paths" []
  unless o.exitCode == 0 && has o.stdout "launch_on ran 2" && count o.stdout ", 3)" == 2 && !has o.stderr "NumLean:" do
    fail s!"paths: the launches with bounds tests in place and on operands are not counted, 3 each (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  IO.println "Fallbacks: launches with bounds tests are counted and reported under NUMLEAN_JIT=warn, on the three fast paths"
  -- kernel objects made for a launch
  let o ← spawn "rebuilt" []
  unless o.exitCode == 0 && has o.stdout "constants: []" && has o.stdout ", 5)]" && count o.stdout "parameters and the C" == 1 &&
      !has o.stderr "NumLean:" do
    fail s!"rebuilt: the launches of genericOps build their kernels, or those of shiftK are not counted (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  let o ← spawn "rebuilt" [("NUMLEAN_JIT", "warn")]
  unless o.exitCode == 0 && count o.stderr "a kernel object made for the launch" == 1 do
    fail s!"rebuilt: under NUMLEAN_JIT=warn not one line (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  -- a question for the code and the launch after it count once
  let o ← spawn "asked" []
  unless o.exitCode == 0 && has o.stdout ", 5)]" && count o.stdout "parameters and the C" == 1 do
    fail s!"asked: five launches after a question for the code are not counted as five (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  -- kernels that the memo does not recognise are counted from the first launch on
  let o ← spawn "forgotten" [("NUMLEAN_JIT", "warn")]
  let lines := o.stdout.splitOn "\n"
  let row (what : String) : String := (lines.find? (·.startsWith what)).getD ""
  unless o.exitCode == 0 && has (row "first: ") ", 1)]" && has (row "table: ") ", 3)]" && has (row "known: ") ", 3)]" &&
      has (row "dropped: ") ", 3), " && has (row "dropped: ") ", 1)]" &&
      count o.stderr "a kernel object made for the launch" == 2 && count o.stderr "prepares the kernel again" == 2 do
    fail s!"forgotten: a kernel that the memo cannot compare or has dropped is not counted from its first launch on, with one line \
      (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  IO.println "Fallbacks: a launch in a generic definition has a constant kernel object; one that builds it is counted and reported"
  -- the default `KernelOps`, found by a generic definition without `[KernelOps R]`
  let dflt := "(the default `KernelOps`)"
  let o ← spawn "default" []
  unless o.exitCode == 0 && has o.stdout "before: []" && has o.stdout s!"{dflt}, 5)]" && count o.stdout dflt == 1 &&
      has o.stdout "described: 1\n" &&
      has o.stdout "parameters and the C" && !has o.stderr "NumLean:" do
    fail s!"default: five launches of the default KernelOps are not counted under their kernel, described once (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  let o ← spawn "default" [("NUMLEAN_JIT", "warn")]
  unless o.exitCode == 0 && count o.stderr "runs the reference semantics" == 1 &&
      has o.stderr s!"{dflt} runs the reference semantics" && has o.stderr "no backend for this scalar" do
    fail s!"default: under NUMLEAN_JIT=warn not one line (exit {o.exitCode}):\n{o.stderr}"
  let o ← spawn "default" [("NUMLEAN_STRICT_COMPILED", "1")]
  unless o.exitCode == 1 && has o.stdout "before: []" && !has o.stdout "values:" &&
      has o.stderr s!"{dflt} has no compiled code for this launch" do
    fail s!"default: under NUMLEAN_STRICT_COMPILED=1 the launch does not stop (exit {o.exitCode}):\n{o.stdout}{o.stderr}"
  IO.println "Fallbacks: the default KernelOps names its kernel, is counted, reported, and stopped under NUMLEAN_STRICT_COMPILED=1"
  IO.println "Fallbacks: small interpreted launches are counted, reported under NUMLEAN_JIT=warn, stopped under NUMLEAN_STRICT_COMPILED=1"

end NumLean.Tests.KernelLang.Host.Fallbacks
