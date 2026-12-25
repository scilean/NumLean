/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import NumLean.Kernel.Host.Jit
public meta import NumLean.Kernel.Host.Jit

/-!
# The core of the host JIT: every `extern` once, and the same bits as the precompiled launches

`run` (the group `KernelLang.Host.JitCore`) runs the cases below in child processes of the test program
(`NUMLEAN_TEST_JIT_CHILD`), with the cache of the JIT in fresh directories (`XDG_CACHE_HOME`), so that what a
process finds on the disk is known. Each case counts the kernels compiled and loaded from its own start
(`Host.Jit.count`):

* `externs`: every `extern` of `Kernel/Host/Jit/` called once, outside a launch, with the value it must give;
* `concurrent`: eight tasks launch `dotChunkN 3 1` at `Float32` for the first time at once: one compilation (the
  lock of the key);
* `bits`: kernels prepared at run time (`Host.Jit.Prepared.ofKernel`), launched through their entries
  (`runBy`), against the precompiled launches of the same kernels (that of a `Tensor.ofFnK`: against the loop), bit for bit, at `Float32` and `Float64`: an update
  (`updS 1`, into a fresh output and in place), a reduction (`dotChunkN 3 1`), the per-element kernel of a
  `Tensor.ofFnK`, and that of a `Tensor.map`; then the test of the entries against
  `Host.verdict` on launches whose numbers pass `2^31`, `2^63`, `2^64`, and the flag that phase `1` leaves (`caseFlag`). In a first process 7 compilations (`dotChunkN 3 1` at
  `Float32` is the concurrent case's), in a second process on the same directory none and 8 loads;
* `cache` (`caseCache`, of processes that resolve three texts): a missing cache directory is made private, a library that
  was cut is compiled again, the compiler gets an environment of its own;
* `memo`: `Prepared.ofKernelMemo` of a kernel made at run time twice, and of a copy of it: one cell; more keys than the memo has buckets: none is made twice;
* `off`: with `NUMLEAN_JIT=off` and `NUMLEAN_ALLOW_SEMANTICS=1` a launch without code runs the semantics: the same
  bits, nothing compiled.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitCore

open NumLean.KernelLang NumLean NumLean.Tensor

/-! ### The kernels, compiled at a concrete scalar (the references), and prepared at run time -/

/-- A per-element kernel, translated by `compile_ofFn`. -/
def sq64 {n : Nat} (x : Float^[n]) : Float^[n] := Tensor.ofFnK fun i => x[i] * x[i] + x[i] / 3.0

/-- A map at `Float64`. -/
def mapE64 {n : Nat} (x : Float^[n]) : Float^[n] := x.map fun v => ROps.exp v * v - 1.0

/-- The update `y := (a y + x) x` through layouts of `r` axes. The kernels of this file are none that a module registers (the
library in `Kernel/Host/Precompiled.lean`): the cases count compilations, and a registered kernel is never compiled. -/
def updS (r : Nat) : StoreKernel where
  sig := updN.sig r
  count := .ret (.litInt 1)
  dest := .ret (updN.yPos false r)
  val := .ret (.rbin .mul (Update.Op.expr .xpby r false (updN.xPos false r)) (.load (.there .here) (updN.xPos false r)))

/-- `updS 1` as a kernel. -/
def updK : Kernel := (updS 1).toKernel

/-- The partial sums of a dot product over one axis, by `8` lanes. -/
def dotK : Kernel := dotChunkN 3 1

/-- `updK`, prepared at run time. -/
def updP : Host.Jit.Prepared updK := Host.Jit.Prepared.ofKernel _ "updK"

/-- `dotK`, prepared at run time. -/
def dotP : Host.Jit.Prepared dotK := Host.Jit.Prepared.ofKernel _ "dotK"

/-- The kernel of `sq64`, prepared at run time (the kernel does not depend on the scalar). -/
def sqP : Host.Jit.Prepared sq64.ofFnK_1.toKernel := Host.Jit.Prepared.ofKernel _ "sq64.ofFnK_1"

/-- The kernel of `mapE64`, prepared at run time (the kernel does not depend on the scalar). -/
def mapP : Host.Jit.Prepared mapE64.ofFnK_1.toKernel := Host.Jit.Prepared.ofKernel _ "mapE64.ofFnK_1"

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- The run-time body of `runBy`: the launch through the entry of the prepared kernel. -/
unsafe def runByImpl {k : Kernel} (c : Host.Jit.Prepared k) (hs : HostScalar R Rs) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m)) : Tensor R (Fin m) :=
  let outs : Outs R [m] := (init, ())
  (c.launchOuts hs params ins gdims outs [] false).1

/-- **The launch of a prepared kernel with one output** from the contents `init`, for launches that are independent (as
those of this file are: no proof is asked). -/
@[implemented_by runByImpl]
def runBy {k : Kernel} (_c : Host.Jit.Prepared k) (_hs : HostScalar R Rs) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m)) : Tensor R (Fin m) :=
  k.evalTensorAt params ins gdims 0 init

/-- A launch with one output: the kernel, the parameters, the inputs, the grid, the initial contents. -/
def LaunchOf (R : Type) [ROps R] [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs] [ArrayType Rs R] : Type _ :=
  (k : Kernel) → Host.Jit.Prepared k → Env R k.sig.params → Ins R k.sig.bufs → List Nat → {m : Nat} →
    Tensor R (Fin m) → Tensor R (Fin m)

/-- `y := (a y + x) x` by the launch `run`, into a fresh output. -/
def updBy (run : LaunchOf (Rt := Rt) (Rs := Rs) R) {n : Nat} (a : R) (o s : Int) (x y : R^[n]) : R^[n] :=
  run updK updP (a, (o, (s, (o, (s, ()))))) (AnyBuf.ofTensor y, (AnyBuf.ofTensor x, ())) [n] y

/-- The partial sums of `x · y` by the launch `run`. -/
def dotBy (run : LaunchOf (Rt := Rt) (Rs := Rs) R) {n : Nat} (x y : R^[n]) : R^[1] :=
  run dotK dotP ((n : Int), ((1 : Int), ((n : Int), ((0 : Int), ((1 : Int), ((0 : Int), ((1 : Int), ())))))))
    (AnyBuf.ofTensor x, (AnyBuf.ofTensor y, ())) [1] (Tensor.replicate 0)

/-- The launch by the interpreter: the reference. -/
def interp : LaunchOf (Rt := Rt) (Rs := Rs) R := fun k _ params ins gdims _ init => k.evalTensorAt params ins gdims 0 init

/-- `y := (a y + x) x` by the JIT. -/
def updJit (hs : HostScalar R Rs) {n : Nat} (a : R) (o s : Int) (x y : R^[n]) : R^[n] :=
  updBy (fun _ c params ins gdims _ init => runBy c hs params ins gdims init) a o s x y

/-- `y := (a y + x) x` by the interpreter. -/
def updRef {n : Nat} (a : R) (o s : Int) (x y : R^[n]) : R^[n] := updBy interp a o s x y

/-- The partial sums of `x · y` by the JIT. -/
def dotJit (hs : HostScalar R Rs) {n : Nat} (x y : R^[n]) : R^[1] :=
  dotBy (fun _ c params ins gdims _ init => runBy c hs params ins gdims init) x y

/-- The partial sums of `x · y` by the interpreter. -/
def dotRef {n : Nat} (x y : R^[n]) : R^[1] := dotBy interp x y

/-- The map by the JIT, into its input. -/
def mapJit (hs : HostScalar R Rs) {n : Nat} (x : R^[n]) : R^[n] := runBy mapP hs () (AnyBuf.ofTensor x, ()) [n] x

/-- The kernel of `sq64` by the JIT on `x`. -/
def sqJit (hs : HostScalar R Rs) {n : Nat} (x : R^[n]) : R^[n] :=
  runBy sqP hs () (AnyBuf.ofTensor x, ()) [n] (Tensor.replicate 0)

/-! ### The cases -/

/-- The bits of the entries of a tensor of `Float64`. -/
def bits64 {n : Nat} (x : Float^[n]) : Array UInt64 := (Array.finRange n).map fun i => x[i].toBits

/-- The bits of the entries of a tensor of `Float32`. -/
def bits32 {n : Nat} (x : Float32^[n]) : Array UInt64 := (Array.finRange n).map fun i => x[i].toBits.toUInt64

/-- A test vector: entries in `[-2, 2)`. -/
def vecF {n : Nat} (seed : Nat) : Float^[n] :=
  Tensor.ofFn fun i => (Float.ofNat (((i.val + seed) * 7919 + 13) % 4001) - 2000.0) * 0.001

/-- The test vector at `Float32`. -/
def vecF32 {n : Nat} (seed : Nat) : Float32^[n] := Tensor.ofFn fun i => (vecF (n := n) seed)[i].toFloat32

/-- Fails with `what` unless the bits agree. -/
def same (what : String) (x y : Array UInt64) : IO Unit := do
  unless x == y do throw <| IO.userError s!"jit: {what}: the bits differ"

/-- The kernels compiled (`0`) and loaded from the disk (`1`) so far in this process. -/
def counts : IO (Nat × Nat) := do
  pure ((← Host.Jit.count 0).toNat, (← Host.Jit.count 1).toNat)

/-- The kernels compiled and loaded since `base` (an earlier `counts`). -/
def since (base : Nat × Nat) : IO (Nat × Nat) := do
  let (c, l) ← counts
  pure (c - base.1, l - base.2)

/-- Times `f ()` in microseconds. -/
@[noinline] def timed {α : Type} (f : Unit → α) : IO (α × Float) := do
  let t0 ← IO.monoNanosNow
  let a ← IO.lazyPure f
  let t1 ← IO.monoNanosNow
  pure (a, (t1 - t0).toFloat / 1000.0)

/-- The run-time body of `entryVerdict`: the word `1` of the context that the entry fills. -/
unsafe def entryVerdictImpl {k : Kernel} (c : Host.Jit.Prepared k) (hs : HostScalar R Rs)
    (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat) {ms : List Nat} (outs : Outs R ms)
    (proved : Bool) : Nat :=
  let c' : Host.Jit.Prepared c.kern := unsafeCast c
  (Host.Jit.ctxWord (c'.begin_ hs (unsafeCast params) (unsafeCast ins) gdims outs proved) 1).toNat

/-- The verdict of the entry of a prepared kernel on a launch: `0`, `1` or `2` (a value of the runtime). -/
@[implemented_by entryVerdictImpl]
opaque entryVerdict {k : Kernel} (c : Host.Jit.Prepared k) (hs : HostScalar R Rs) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {ms : List Nat} (outs : Outs R ms) (proved : Bool) : Nat

/-- The run-time body of `entryFlag`: phase `0` of the entry (`Prepared.begin_`), and when its verdict is not `0` the run of
the launch (`Host.Jit.finish`, whose phase `1` may raise the flag), then the word of the flag `all_in` in the context. The
actions are in this order: the flag is read after the launch. -/
unsafe def entryFlagImpl {k : Kernel} (c : Host.Jit.Prepared k) (hs : HostScalar R Rs) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m)) (shared : List Nat) :
    IO (Nat × Nat × Tensor R (Fin m)) := do
  let c' : Host.Jit.Prepared c.kern := unsafeCast c
  let outs : Outs R [m] := (init, ())
  let ctx := c'.begin_ hs (unsafeCast params) (unsafeCast ins) gdims outs false
  let v := (Host.Jit.ctxWord ctx 1).toNat
  if v == 0 then return (0, 0, init)
  let o ← IO.lazyPure fun _ => Host.Jit.finish ctx ins outs shared 1
  let i := ((c.kern.launchArgs).findIdx? (·.role matches .inBounds)).getD 0
  let w ← IO.lazyPure fun _ => (Host.Jit.ctxWord ctx (Host.Jit.Entry.ctxHead + i).toUSize).toNat
  return (v, w, o.1)

/-- **The verdict of a launch, the flag its code runs with, and its output**: the entry's verdict (`0`, `1`, `2`), the word
`all_in` after phase `1` (`0`: bounds tests, `1`: without, `Codegen.flagOwn`: without, and no output is the storage of an
input), and the output from `init`, whose storage is the one of the input `shared[0] - 1`, or its own for `0`. -/
@[implemented_by entryFlagImpl]
opaque entryFlag {k : Kernel} (c : Host.Jit.Prepared k) (hs : HostScalar R Rs) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m)) (shared : List Nat) :
    IO (Nat × Nat × Tensor R (Fin m))

/-- A verdict of `Host.verdict` as the entry writes it. -/
def verdictWord : Host.Verdict → Nat
  | .i64 => 1
  | .i64In => 2
  | _ => 0

/-- The verdict of the entry and that of `Host.verdict`, interpreted. -/
@[noinline] def verdicts {k : Kernel} (c : Host.Jit.Prepared k) (hs : HostScalar R Rs) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {ms : List Nat} (outs : Outs R ms) (proved : Bool) : Nat × Nat :=
  (entryVerdict c hs params ins gdims outs proved, verdictWord (Host.verdict k params ins gdims ms proved))

/-- What was seen of a comparison of verdicts: how often each pair (entry, logic) occurred. -/
abbrev Seen := Std.TreeMap (Nat × Nat) Nat (fun a b => compare (a.1 * 3 + a.2) (b.1 * 3 + b.2))

/-- Counts the pairs `vs`; fails on one where the entry is less safe than `Host.verdict`. -/
def agree (what : String) (seen : Seen) (vs : List (Nat × Nat)) : IO Seen := do
  let mut seen := seen
  for (a, b) in vs do
    unless a ≤ b do
      throw <| IO.userError s!"jit test {what}: the entry gives {a}, Host.verdict {b} (all: {repr vs})"
    seen := seen.insert (a, b) (seen.getD (a, b) 0 + 1)
  pure seen

/-- **The test of the entry against `Host.verdict`** on launches of the kernels whose bodies are loaded: small and
large operands, numbers of a launch beyond `2^31`, `2^63` and `2^64` (the strides of `updS 1` and the grid), an
output larger than the operands. The entry may be safer, only where a number passes `2^63`. -/
def caseTest : IO Unit := do
  let x : Float^[3] := vecF 1
  let y : Float^[3] := vecF 2
  let big : List Int := [0, 1, 2, 3, 2 ^ 20, 2 ^ 31 - 1, 2 ^ 31, 2 ^ 40, 2 ^ 62, 2 ^ 63 - 1, 2 ^ 63, 2 ^ 64,
    2 ^ 70, -1, -(2 ^ 31), -(2 ^ 63)]
  let mut seen : Seen := {}
  let mut small : Seen := {}
  for o in big do
    for st in big do
      for e in [0, 3, 4, 2 ^ 31, 2 ^ 40, 2 ^ 63, 2 ^ 64] do
        let v := verdicts updP hostScalar64 ((0.5 : Float), (o, (st, (o, (st, ())))))
          (AnyBuf.ofTensor y, (AnyBuf.ofTensor x, ())) [e] (ms := [3]) (y, ()) false
        seen ← agree s!"upd {o} {st} [{e}]" seen [v]
        if o.natAbs ≤ 2 ^ 20 && st.natAbs ≤ 2 ^ 20 && e ≤ 2 ^ 40 then
          small ← agree s!"upd {o} {st} [{e}]" small [v]
  for n in ([0, 1, 3, 1000, 2 ^ 31, 2 ^ 40] : List Nat) do
    for g in [[1], [3], [2 ^ 32], [2, 3]] do
      seen ← agree s!"dot {n} {g}" seen [verdicts dotP hostScalar64
        (((n : Int), ((1 : Int), ((n : Int), ((0 : Int), ((1 : Int), ((0 : Int), ((1 : Int), ()))))))) : Env Float _)
        (AnyBuf.ofTensor x, (AnyBuf.ofTensor y, ())) g (ms := [1]) ((Tensor.replicate 0 : Float^[1]), ()) false]
  for n in ([0, 1, 3, 1000] : List Nat) do
    for g in [[], [0], [1], [3], [2 ^ 32], [2 ^ 70], [2 ^ 32, 2 ^ 32], [2, 3]] do
      for proved in [false, true] do
        small ← agree s!"sq {n} {g}" small [verdicts sqP hostScalar64 () (AnyBuf.ofTensor x, ()) g (ms := [n])
          ((Tensor.replicate 0 : Float^[n]), ()) proved]
  IO.println s!"jit test: (entry, Host.verdict) and how often: {seen.toList}; of small numbers: {small.toList}"
  for v in [0, 1, 2] do
    unless seen.contains (v, v) do throw <| IO.userError s!"jit test: the verdict {v} was not seen"
  unless small.toList.all fun ((a, b), _) => a == b do
    throw <| IO.userError "jit test: the entry is safer than Host.verdict on small numbers"

/-- **The flag that phase `1` of the entry leaves** (`Host.Jit.Entry.finish`), on launches of `sqP` at `Float64`, each with its
output against the loop: a fresh output in bounds runs with `Codegen.flagOwn` (its components may be stored as they are
computed); the same into the storage of the input (`shared = [1]`) with `1`; a launch past the end of the input with `0` (bounds
tests), not raised. A regression of phase `1` that never raised the flag would leave every other test green. -/
def caseFlag : IO Unit := do
  let n := 64
  let x : Float^[n] := vecF 1
  let want : Float^[n] := Tensor.ofFn fun i => x[i] * x[i] + x[i] / 3.0
  let zeros : Float^[n] := Tensor.replicate 0
  -- a fresh output
  let (v, w, y) ← entryFlag sqP hostScalar64 () (AnyBuf.ofTensor x, ()) [n] zeros []
  unless v == 2 && w == Codegen.flagOwn do
    throw <| IO.userError s!"jit flag: a fresh output: verdict {v}, flag {w}, expected 2 and {Codegen.flagOwn}"
  same "flag: a fresh output" (bits64 y) (bits64 want)
  -- the output is the storage of the input
  let x' : Float^[n] := vecF 1
  let (v, w, y) ← entryFlag sqP hostScalar64 () (AnyBuf.ofTensor x', ()) [n] x' [1]
  unless v == 2 && w == 1 do
    throw <| IO.userError s!"jit flag: in place: verdict {v}, flag {w}, expected 2 and 1"
  same "flag: in place" (bits64 y) (bits64 want)
  -- more work items than the input has entries: bounds tests
  let short : Float^[n - 1] := vecF 1
  let (v, w, _) ← entryFlag sqP hostScalar64 () (AnyBuf.ofTensor short, ()) [n] zeros []
  unless v == 1 && w == 0 do
    throw <| IO.userError s!"jit flag: past the input: verdict {v}, flag {w}, expected 1 and 0"
  IO.println "jit flag: fresh 2, in place 1, with bounds tests 0"

/-- The first launch of each kernel (timed: it compiles or loads it), then the bits against the interpreter. `n` above the size from which `Tensor.map` runs its compiled kernel. -/
def caseBits : IO Unit := do
  let base ← counts
  let n := 3000
  let x : Float^[n] := vecF 1
  let y : Float^[n] := vecF 2
  let x32 : Float32^[n] := vecF32 1
  let y32 : Float32^[n] := vecF32 2
  let mut firsts : Array Float := #[]
  -- the first launches, one per kernel and precision
  let (a64, t) ← timed (fun _ => updJit hostScalar64 (0.75 : Float) 0 1 x y); firsts := firsts.push t
  let (a32, t) ← timed (fun _ => updJit hostScalar32 (0.75 : Float32) 0 1 x32 y32); firsts := firsts.push t
  let (d64, t) ← timed (fun _ => dotJit hostScalar64 x y); firsts := firsts.push t
  let (d32, t) ← timed (fun _ => dotJit hostScalar32 x32 y32); firsts := firsts.push t
  let (s64, t) ← timed (fun _ => sqJit hostScalar64 x); firsts := firsts.push t
  let (s32, t) ← timed (fun _ => sqJit hostScalar32 x32); firsts := firsts.push t
  let (m64, t) ← timed (fun _ => mapJit hostScalar64 x); firsts := firsts.push t
  let (m32, t) ← timed (fun _ => mapJit hostScalar32 x32); firsts := firsts.push t
  same "upd 64" (bits64 a64) (bits64 (updRef (0.75 : Float) 0 1 x y))
  same "upd 32" (bits32 a32) (bits32 (updRef (0.75 : Float32) 0 1 x32 y32))
  same "dot 64" (bits64 d64)
    (bits64 (dotRef x y))
  same "dot 32" (bits32 d32)
    (bits32 (dotRef x32 y32))
  same "ofFnK 64" (bits64 s64) (bits64 (Tensor.ofFn fun i => x[i] * x[i] + x[i] / 3.0 : Float^[n]))
  same "ofFnK 32" (bits32 s32) (bits32 (Tensor.ofFn fun i => x32[i] * x32[i] + x32[i] / 3.0 : Float32^[n]))
  same "map 64" (bits64 m64) (bits64 (Tensor.ofFn fun i => ROps.exp x[i] * x[i] - 1.0 : Float^[n]))
  same "map 32" (bits32 m32) (bits32 (Tensor.ofFn fun i => ROps.exp x32[i] * x32[i] - 1.0 : Float32^[n]))
  -- a later launch: from the cell of the kernel
  let (_, later) ← timed (fun _ => updJit hostScalar64 (0.5 : Float) 0 1 x y)
  let (c, l) ← since base
  IO.println s!"jit bits: compiled {c}, loaded {l}; first launches (us): {firsts.toList.map (·.round)}; a later one: {later} us"
  caseTest
  caseFlag

/-- Eight tasks launch one kernel for the first time at once. -/
def caseConcurrent : IO Unit := do
  let base ← counts
  let x : Float32^[1000] := vecF32 3
  let tasks ← (List.range 8).mapM fun i => IO.asTask (prio := .dedicated) do
    pure (bits32 (dotJit hostScalar32 x (vecF32 (n := 1000) i)))
  let mut i := 0
  for t in tasks do
    let r ← IO.ofExcept t.get
    unless r == bits32 (dotRef x (vecF32 (n := 1000) i)) do
      throw <| IO.userError s!"jit concurrent: task {i}: the bits differ"
    i := i + 1
  let (c, l) ← since base
  IO.println s!"jit concurrent: compiled {c}, loaded {l}"
  unless c + l == 1 do throw <| IO.userError s!"jit concurrent: {c + l} compilations or loads, expected 1"

/-- The kernel of `updS r`, made at run time from `r` (a new object at each call). -/
@[noinline] def updKernel (r : Nat) : Kernel := (updS r).toKernel

universe u in
/-- The run-time body of `sameObject`. -/
unsafe def sameObjectImpl {α β : Type u} (a : α) (b : β) : Bool := ptrAddrUnsafe a == ptrAddrUnsafe b

universe u in
/-- Whether two values are one object at run time (a test of the memo only; logically unspecified). -/
@[implemented_by sameObjectImpl] opaque sameObject {α β : Type u} (a : α) (b : β) : Bool

/-- `Prepared.ofKernelMemo` of a kernel made at run time twice, and of a structural copy: one cell (the same
object), and the copy's launch needs no compilation of its own. -/
def caseMemo : IO Unit := do
  let base ← counts
  let k1 := updKernel 1
  let k2 := updKernel 1
  let p1 := Host.Jit.Prepared.ofKernelMemo k1
  let p1' := Host.Jit.Prepared.ofKernelMemo k1
  let p2 := Host.Jit.Prepared.ofKernelMemo k2
  unless sameObject p1 p1' && sameObject p1 p2 do
    throw <| IO.userError "jit memo: the prepared kernels of one kernel are not one object"
  let (c, l) ← since base
  IO.println s!"jit memo: one prepared kernel; compiled {c}, loaded {l}"

/-- The values of `memoForImpl` (tag `6`) for `keys`, asked twice: how often each round makes one. -/
unsafe def memoRounds {α : Type} (keys : Array α) : IO (Nat × Nat) := do
  let made ← IO.mkRef 0
  let round : IO Nat := do
    made.set 0
    for h : i in [0:keys.size] do
      let v : Nat := memoForImpl keys[i] 6 fun _ => unsafeBaseIO do made.modify (· + 1); pure i
      unless v == i do throw <| IO.userError s!"jit memo: the key {i} has the value {v}"
    made.get
  let a ← round
  pure (a, ← round)

/-- **Keys that share a bucket of the memo all stay**: more keys than a table has buckets (`MEMO_BUCKETS`, 4096), so some
share one whatever the addresses of the process are; none is made again, nor any of those with large integers. Once by
structure, and once by address (a thunk in a key cannot be compared). -/
def caseMemoCollisions : IO Unit := do
  let n := 6000
  let stamp := toString (← IO.monoNanosNow)
  let a ← unsafe memoRounds (Array.ofFn fun i : Fin n => (stamp, i.val))
  let b ← unsafe memoRounds (Array.ofFn fun i : Fin n => (i.val, Thunk.mk fun _ => i.val))
  -- numbers that are not small objects: one hash for all of them would make more than `MEMO_ALIKE` again at every round
  let big (f : Nat → Int) : IO (Nat × Nat) := unsafe memoRounds (Array.ofFn fun i : Fin 100 => (stamp, f i.val))
  let families : List (String × (Nat → Int)) := [("2^31 + i", fun i => (2 : Int) ^ 31 + i), ("-2^40 - i", fun i => -(2 : Int) ^ 40 - i),
      ("2^63 + i", fun i => (2 : Int) ^ 63 + i), ("2^64 i + 2^70", fun i => (2 : Int) ^ 64 * i + (2 : Int) ^ 70),
      ("-2^200 i - 2^90", fun i => -(2 : Int) ^ 200 * i - (2 : Int) ^ 90)]
  for (what, f) in families do
    let r ← big f
    unless r == (100, 0) do throw <| IO.userError s!"jit memo: 100 keys {what} twice: made {r}"
  unless a == (n, 0) && b == (n, 0) do
    throw <| IO.userError s!"jit memo: {n} keys twice: made {a} by structure, {b} by address"
  IO.println s!"jit memo: {n} keys in 4096 buckets and 500 with large integers, none made twice"

/-- The value `x`, unknown to the compiler. -/
@[noinline] def hide {α : Type} (x : α) : α := x

/-- **Every `extern` of `Kernel/Host/Jit/` once**, outside a launch, with the value it must give. The ones that a
launch calls (`numlean_jit_prepare`, `numlean_jit_ctx_word`, `numlean_jit_finish`, `numlean_jit_load_checked`) are called
by `bits`, the others (`numlean_jit_new_bytes`, `numlean_jit_push64`) by `Tests/Kernel/Host/JitLayout.lean`. -/
def caseExterns : IO Unit := do
  -- the table: a key never added has no body; a body is found only for its own text, and the first body stays
  unless (← Host.Jit.find "no such key" "") == 0 do throw <| IO.userError "jit externs: find of an unknown key"
  let tk : String := "a key " ++ toString (← IO.monoNanosNow)
  unsafe Host.Jit.add tk "text A" 5
  unless (← Host.Jit.find tk "text A") == 5 do throw <| IO.userError "jit externs: add, find"
  unless (← Host.Jit.find tk "text B") == 0 do throw <| IO.userError "jit externs: find of another text"
  unsafe Host.Jit.add tk "text B" 6
  unless (← Host.Jit.find tk "text A") == 5 && (← Host.Jit.find tk "text B") == 0 do
    throw <| IO.userError "jit externs: the first body of a key stays"
  -- the counts
  let c0 ← Host.Jit.count 3
  Host.Jit.countAdd 3
  unless (← Host.Jit.count 3) == c0 + 1 do throw <| IO.userError "jit externs: countAdd"
  -- the CPU: the default target is always supported
  unless ← Host.Jit.cpuSupports "sse2" do throw <| IO.userError "jit externs: cpuSupports sse2"
  -- the lock of a key, twice in a row (released between)
  let h ← Host.Jit.keyLock "a key"
  Host.Jit.keyUnlock h
  let h ← Host.Jit.keyLock "a key"
  Host.Jit.keyUnlock h
  -- the lock of a file
  let dir ← IO.FS.createTempDir
  try
    let fd ← Host.Jit.fileLock (dir / "x.lock").toString
    Host.Jit.fileUnlock fd
    -- a library that is not there
    match ← (Host.Jit.loadChecked (dir / "none.so").toString "").toBaseIO with
    | .ok _ => throw <| IO.userError "jit externs: loadChecked of a missing library"
    | .error _ => pure ()
    -- a private directory (`createTempDir`: the user's, mode 0700, under the sticky `/tmp`), and not once the group
    -- or the others can write in it; `/tmp` itself is not private
    unless ← Host.Jit.dirPrivate dir.toString do throw <| IO.userError s!"jit externs: dirPrivate of {dir}"
    if ← Host.Jit.dirPrivate "/tmp" then throw <| IO.userError "jit externs: dirPrivate of /tmp"
    let rwx : IO.AccessRight := { read := true, write := true, execution := true }
    IO.setAccessRights dir { user := rwx, group := rwx }
    if ← Host.Jit.dirPrivate dir.toString then throw <| IO.userError "jit externs: dirPrivate of a dir the group writes"
    IO.setAccessRights dir { user := rwx, other := rwx }
    if ← Host.Jit.dirPrivate dir.toString then throw <| IO.userError "jit externs: dirPrivate of a dir others write"
    IO.setAccessRights dir Host.Jit.ownerOnly
    -- the missing directories are made `0700`
    Host.Jit.createPrivateDir (dir / "new" / "sub").toString
    for d in [dir / "new", dir / "new" / "sub"] do
      unless ← Host.Jit.dirPrivate d.toString do throw <| IO.userError s!"jit externs: createPrivateDir: {d}"
    -- a link in a private directory into one below a directory that everybody writes: not private, by neither name;
    -- a link to a private directory is private by the name of its target only; a relative path is not
    let open_ := dir / "open"
    Host.Jit.createPrivateDir (open_ / "mine" / "sub").toString
    IO.setAccessRights open_ { user := rwx, group := rwx, other := rwx }
    for (target, link) in [("../open/mine", "bad"), ("sub", "good")] do
      let o ← IO.Process.output { cmd := "ln", args := #["-s", target, (dir / "new" / link).toString] }
      unless o.exitCode == 0 do throw <| IO.userError s!"jit externs: ln: {o.stderr}"
    for (d, want) in [(dir / "new" / "bad" / "sub", false), (← IO.FS.realPath (dir / "new" / "bad" / "sub"), false),
        (dir / "new" / "good", false), (← IO.FS.realPath (dir / "new" / "good"), true), (("new" : System.FilePath), false)] do
      unless (← Host.Jit.dirPrivate d.toString) == want do
        throw <| IO.userError s!"jit externs: dirPrivate of {d} is {!want}"
    let cwd ← IO.currentDir
    IO.Process.setCurrentDir dir
    let relative ← Host.Jit.dirPrivate "new/sub"
    IO.Process.setCurrentDir cwd
    if relative then throw <| IO.userError "jit externs: dirPrivate of a relative path"
    -- the contents of a file on the disk
    IO.FS.writeFile (dir / "f") "x"
    Host.Jit.fileSync (dir / "f").toString
    match ← (Host.Jit.fileSync (dir / "none").toString).toBaseIO with
    | .ok _ => throw <| IO.userError "jit externs: fileSync of a missing file"
    | .error _ => pure ()
  finally
    IO.FS.removeDirAll dir
  -- the compiler of the process: the first that is set stays (the real one, found first: a later set changes
  -- nothing, so the cases after this one still compile)
  let cc ← Host.Jit.findCompiler
  Host.Jit.ccSet "cc-b"
  unless (← Host.Jit.ccGet) == cc do throw <| IO.userError "jit externs: ccSet"
  -- a cell: set, then peek, the ten slots (the entries, the marks, the facts, the two counts of launches); a slot past
  -- them is `0`; `testedAdd` counts in the slot `8`, `rebuiltAdd` in the slot `9`
  let cell := Host.Jit.Cell.new "a cell" (updKernel 1)
  unsafe cell.set 2 7
  unsafe cell.set 7 9
  unsafe cell.set 10 11
  let t0 ← cell.testedAdd
  let t1 ← cell.testedAdd
  let r0 ← cell.rebuiltAdd
  let r1 ← cell.rebuiltAdd
  unless (unsafe cell.peek 2) == 7 && (unsafe cell.peek 7) == 9 && (unsafe cell.peek 10) == 0 && t0 == 0 && t1 == 1 &&
      (unsafe cell.peek 8) == 2 && r0 == 0 && r1 == 1 && (unsafe cell.peek 9) == 2 do
    throw <| IO.userError "jit externs: Cell.set, Cell.peek, Cell.testedAdd, Cell.rebuiltAdd"
  -- the number of operations below which a launch does not ask for its team: there the team is one thread, and it is the
  -- least such number when the process has several
  for p in [HostPrec.f32, HostPrec.f64] do
    let f := (Host.Jit.teamFloor p).toNat
    let floor := match p with
      | .f32 => (Host.Tuning.current.f32.schedOf .axpy .fast).memory.floor
      | .f64 => (Host.Tuning.current.f64.schedOf .axpy .fast).memory.floor
    -- no team at any size: only without a floor in the tuning table
    unless (f == USize.size - 1) == (floor == 0) do
      throw <| IO.userError s!"jit externs: teamFloor is {f}, the floor of the table {floor}"
    unless f == USize.size - 1 || (Host.Jit.launchTeam p 8 (f - 1) == 1 && Host.Jit.launchTeam p 1 f == 1 &&
        Host.Jit.launchTeam p 8 f != 1) do
      throw <| IO.userError s!"jit externs: teamFloor is {f}"
  -- the team of an element-wise launch of `n` entries is at least that of `n` entries by the schedule, which is the unit of the
  -- dispatch: so a call that the dispatch takes because it is worth a team (`Host.teamWorth`) has one
  let kernels : List (String × Kernel) :=
    ([.axpy, .set, .mul, .xpby] : List Update.Op).map (fun op => (s!"updN {op.ctorIdx}", updN.built op 1)) ++
      [("scalN", scalN.built 1), ("axpySelfN", axpySelfN.built 1)]
  for (name, k) in kernels do
    let .lit w := k.work | throw <| IO.userError s!"jit externs: the work of an entry of {name} is no number"
    for (p, t) in [(HostPrec.f32, Host.Tuning.current.f32), (HostPrec.f64, Host.Tuning.current.f64)] do
      let point := (t.schedOf .axpy .fast).memory
      for n in [point.floor, 2 * point.floor - 1, 2 * point.floor, 2 * point.floor + 1, 3 * point.floor, 10 * point.floor] do
        for cap in [1, 2, 4, 16] do
          let team := Host.Jit.launchTeam p cap (w * n)
          unless Host.teamPer point.floor point.max.word cap n ≤ team && (cap == 1 || !Host.teamWorth point n || 1 < team) do
            throw <| IO.userError s!"jit externs: {name}, {n} entries of {w} operations, {cap} threads: the team is {team}"
  -- the memo of a key
  let key : String := "memo " ++ toString (← IO.monoNanosNow)
  let a : Nat := unsafe memoForImpl key 5 fun _ => 1
  let b : Nat := unsafe memoForImpl key 5 fun _ => 2
  unless a == 1 && b == 1 do throw <| IO.userError "jit externs: memoForImpl"
  -- the value is made from the key: a small object (which the memo does not keep), and objects that it keeps by their
  -- structure and by their address
  let n : Nat := unsafe memoForImpl (hide (5 : Nat)) 7 fun x => x + 1
  let z : Int := unsafe memoForImpl (hide (-3 : Int)) 8 fun x => x + 1
  let t : Bool := unsafe memoForImpl (hide true) 9 fun x => !x
  let s : String := unsafe memoForImpl key 10 fun x => x ++ "!"
  let h : Nat := unsafe memoForImpl (hide (Thunk.mk fun _ => key.length)) 11 fun x => x.get + 1
  unless n == 6 && z == -2 && t == false && s == key ++ "!" && h == key.length + 1 do
    throw <| IO.userError s!"jit externs: memoForImpl of a key: {n}, {z}, {t}, {s}, {h}"
  IO.println "jit externs: every extern answered"

/-- A cell of `updS 1` whose code `caseCollision` sets by hand. -/
def collisionP : Host.Jit.Prepared updK := Host.Jit.Prepared.ofKernel _ "collision"

/-- Puts the entry `e` into the slot of the precision `p` of `collisionP`. -/
unsafe def setCollisionCode (p : Prec) (e : USize) : IO Unit := do
  collisionP.cell.set (Host.Jit.precSlot p) e

/-- **Two texts of one key** (a collision of the hash, forced: `resolveKeyed` with one key for both): each gets the
body of its own library, and that body computes its own kernel. The texts are those of `updS 1` at `Float64`
(`A`) and at `Float32` (`B`). `A` is resolved (compiled into `D.so` and loaded), then `B` under the same key: the
table finds no body for `B` (the texts differ), the library `D.so` on disk is `A`'s (refused), `B` is compiled.
Before the fix of review 2 the second `dlopen` of `D.so` gave the library already loaded, `A`'s, and `B`'s launches
ran `A`'s body. Then each is resolved again (the table), and the bodies stay apart. Then each body runs a launch
(put into a cell by hand): `A`'s gives the bits of the precompiled launch at `Float64`, `B`'s those at `Float32`
(`A`'s body on `Float32` data would read them as doubles). -/
def caseCollision : IO Unit := do
  let key := "collision " ++ toString (← IO.monoNanosNow)
  let ta := Host.Jit.text updK .f64
  let tb := Host.Jit.text updK .f32
  unless ta != tb do throw <| IO.userError "jit collision: the two texts are equal"
  let ba ← unsafe Host.Jit.resolveKeyed "A" .f64 "" ta key
  let bb ← unsafe Host.Jit.resolveKeyed "B" .f32 "" tb key
  let ba' ← unsafe Host.Jit.resolveKeyed "A" .f64 "" ta key
  let bb' ← unsafe Host.Jit.resolveKeyed "B" .f32 "" tb key
  IO.println s!"jit collision: A {ba}, B {bb}, A again {ba'}, B again {bb'}"
  unless ba != 0 && bb != 0 do throw <| IO.userError "jit collision: no body"
  unless ba != bb do throw <| IO.userError "jit collision: the text B runs the body of the text A"
  unless ba' == ba do throw <| IO.userError "jit collision: A resolved again is another body"
  unless bb' != ba do throw <| IO.userError "jit collision: B resolved again runs the body of A"
  -- each body runs its own kernel
  (unsafe setCollisionCode .f64 ba : IO Unit)
  (unsafe setCollisionCode .f32 bb : IO Unit)
  let n := 1000
  let x : Float^[n] := vecF 3
  let y : Float^[n] := vecF 4
  let x32 : Float32^[n] := vecF32 3
  let y32 : Float32^[n] := vecF32 4
  let pa : Float × Int × Int × Int × Int × Unit := (0.75, 0, 1, 0, 1, ())
  let pb : Float32 × Int × Int × Int × Int × Unit := (0.75, 0, 1, 0, 1, ())
  same "collision: the body of A" (bits64 (runBy collisionP hostScalar64 pa
      (AnyBuf.ofTensor y, (AnyBuf.ofTensor x, ())) [n] y))
    (bits64 (updRef (0.75 : Float) 0 1 x y))
  same "collision: the body of B" (bits32 (runBy collisionP hostScalar32 pb
      (AnyBuf.ofTensor y32, (AnyBuf.ofTensor x32, ())) [n] y32))
    (bits32 (updRef (0.75 : Float32) 0 1 x32 y32))
  IO.println "jit collision: each body computes its own kernel"
  -- the cache directory that the JIT made is private (`0700`), whatever the umask (`0002` here makes the group
  -- writable): `runCase` made the directory above it private
  let some d ← Host.Jit.sharedCacheDir | throw <| IO.userError "jit collision: no cache directory"
  unless ← Host.Jit.dirPrivate d.toString do throw <| IO.userError s!"jit collision: the cache {d} is not private"

/-- `NUMLEAN_JIT=off`: the semantics, the same bits, nothing compiled. -/
def caseOff : IO Unit := do
  let base ← counts
  let x : Float^[100] := vecF 1
  let y : Float^[100] := vecF 2
  same "off dot 64" (bits64 (dotJit hostScalar64 x y))
    (bits64 (dotRef x y))
  let (c, l) ← since base
  IO.println s!"jit off: compiled {c}, loaded {l}"
  unless c + l == 0 do throw <| IO.userError "jit off: something was compiled"

/-- **The notice of a cache refused**: several texts resolved (each a miss of the table, so each asks `cacheDir`);
the parent counts the lines on standard error. Also the case of what is kept on the disk (`caseCache`). -/
def caseNotice : IO Unit := do
  let base ← counts
  for (k, p) in [(updKernel 1, Prec.f64), (updKernel 1, .f32), (updKernel 2, .f64)] do
    let txt := Host.Jit.text k p
    let b ← unsafe Host.Jit.resolve "notice" p "" txt
    unless b != 0 || (← Host.Jit.mode) == .off do throw <| IO.userError "jit notice: no body"
  let (c, l) ← since base
  IO.println s!"jit notice: three texts resolved, compiled {c}, loaded {l}"

/-- **A case in a child process** (`NUMLEAN_TEST_JIT_CHILD`). -/
def child (c : String) : IO Unit :=
  match c with
  | "first" => do caseExterns; caseCollision; caseConcurrent; caseBits; caseMemo; caseMemoCollisions
  | "second" => caseBits
  | "off" => caseOff
  | "notice" => caseNotice
  | "which" => Host.Jit.whichCommand "numlean-test-cc" >>= IO.println
  | _ => throw <| IO.userError s!"jit: no case {c}"

/-- Runs the case `c` in a child process with the cache in `dir` and the extra environment `env`; its standard output
and its standard error. `dir` is made private (`0700`, whatever the umask), as `~/.cache` is (else the JIT would not
share it between processes, `Host.Jit.cacheDir`), or writable by the group when `groupWrites`; with `missing` it is not
made, and the child runs under the umask `0002`. -/
def runCaseErr (c : String) (dir : System.FilePath) (env : Array (String × Option String) := #[])
    (groupWrites : Bool := false) (missing : Bool := false) : IO (String × String) := do
  let app ← IO.appPath
  unless missing do
    IO.FS.createDirAll dir
    let rwx : IO.AccessRight := { read := true, write := true, execution := true }
    IO.setAccessRights dir (if groupWrites then { user := rwx, group := rwx } else Host.Jit.ownerOnly)
  let env := #[("NUMLEAN_TEST_JIT_CHILD", some c), ("XDG_CACHE_HOME", some dir.toString)] ++ env
  let out ← IO.Process.output <|
    if missing then { cmd := "sh", args := #["-c", "umask 0002; exec \"$0\"", app.toString], env := env }
    else { cmd := app.toString, env := env }
  IO.eprint out.stderr
  unless out.exitCode == 0 do throw <| IO.userError s!"jit: the case {c} exited with {out.exitCode}:\n{out.stdout}"
  IO.print out.stdout
  pure (out.stdout, out.stderr)

/-- `runCaseErr` with a private `dir`; the standard output. -/
def runCase (c : String) (dir : System.FilePath) (env : Array (String × Option String) := #[]) : IO String :=
  return (← runCaseErr c dir env).1

/-- The number of lines of `err` that report a cache refused (`Host.Jit.cacheDir`). -/
def noticesIn (err : String) : Nat :=
  (err.splitOn "\n").filter (fun l => (l.splitOn "compiled kernels are not kept between processes").length > 1)
    |>.length

/-- The numbers `compiled c, loaded l` in the output of a case. -/
def countsIn (out : String) : Nat × Nat :=
  let num (after : String) : Nat :=
    match out.splitOn after with
    | _ :: rest :: _ => (rest.takeWhile Char.isDigit).toString.toNat!
    | _ => 0
  (num "compiled ", num "loaded ")

/-- **What is kept on the disk**, by the three texts of `caseNotice`:

* a directory `XDG_CACHE_HOME` that is missing is made `0700`, also under the umask `0002`, and used: a second process
  loads the three libraries;
* a library that was cut (to nothing, to a page, to half) is refused and compiled again, where `dlopen` ends the process
  with SIGBUS; the process after that loads the three again;
* the compiler sees the variables `Host.Jit.compilerEnv` only (a script in its place writes down its environment);
* a script that calls a compiler by its name: another `PATH`, with another compiler of that name, compiles again, and the
  first `PATH` finds its libraries. -/
def caseCache (base : System.FilePath) : IO Unit := do
  let expect (what : String) (dir : System.FilePath) (want : Nat × Nat) (missing : Bool := false) : IO Unit := do
    let (out, err) ← runCaseErr "notice" dir #[("NUMLEAN_JIT", some "warn")] (missing := missing)
    unless countsIn out == want && noticesIn err == 0 do
      throw <| IO.userError s!"jit cache: {what}: (compiled, loaded) = {countsIn out}, expected {want}:\n{err}"
  let dir := base / "missing" / "xdg"
  expect "a missing directory" dir (3, 0) (missing := true)
  for d in [base / "missing", dir] do
    unless ← Host.Jit.dirPrivate (← IO.FS.realPath d).toString do throw <| IO.userError s!"jit cache: {d} is not private"
  expect "the directory that was made" dir (0, 3)
  let libs := (← (dir / "numlean" / "jit").readDir).map (·.path) |>.filter (·.extension == some "so")
  unless libs.size == 3 do throw <| IO.userError s!"jit cache: {libs.size} libraries, expected 3"
  for (f, i) in libs.zipIdx do
    let b ← IO.FS.readBinFile f
    IO.FS.writeBinFile f (b.extract 0 (#[0, 4096, b.size / 2][i]!))
  expect "three libraries that were cut" dir (3, 0)
  expect "the libraries compiled again" dir (0, 3)
  -- the environment of the compiler
  let cc := ((← Host.Jit.findCompiler).splitOn "\n").headD "cc"
  let script := base / "cc.sh"
  let seen := base / "cc-env.txt"
  IO.FS.writeFile script s!"#!/bin/sh\nenv >> '{seen}'\nexec '{cc}' \"$@\"\n"
  IO.setAccessRights script Host.Jit.ownerOnly
  let vars := ["CPATH", "C_INCLUDE_PATH", "GCC_EXEC_PREFIX", "COMPILER_PATH", "CCC_OVERRIDE_OPTIONS", "SOME_OTHER_VARIABLE"]
  let (out, _) ← runCaseErr "notice" (base / "env")
    (#[("NUMLEAN_CC", some script.toString)] ++ (vars.map fun v => (v, some "x")).toArray)
  unless countsIn out == (3, 0) do throw <| IO.userError s!"jit cache: with a script for the compiler: {out}"
  let names := (← IO.FS.lines seen).toList.map fun l => (l.splitOn "=").headD ""
  unless names.contains "PATH" && vars.all (!names.contains ·) do
    throw <| IO.userError s!"jit cache: the compiler was given the variables {names.eraseDups}"
  -- the `PATH` that chooses the compiler of a script
  let named := base / "cc-named.sh"
  IO.FS.writeFile named "#!/bin/sh\nexec numlean-test-cc \"$@\"\n"
  IO.setAccessRights named Host.Jit.ownerOnly
  let path := (← IO.getEnv "PATH").getD ""
  for (d, want) in [("pa", (3, 0)), ("pb", (3, 0)), ("pa", (0, 3))] do
    IO.FS.createDirAll (base / d)
    let f := base / d / "numlean-test-cc"
    unless ← f.pathExists do
      IO.FS.writeFile f s!"#!/bin/sh\nexec '{cc}' \"$@\"\n"
      IO.setAccessRights f Host.Jit.ownerOnly
    let (out, _) ← runCaseErr "notice" (base / "path")
      #[("NUMLEAN_CC", some named.toString), ("PATH", some s!"{base / d}:{path}")]
    unless countsIn out == want do throw <| IO.userError s!"jit cache: a compiler by its name in {d}: {out}, expected {want}"
  -- a directory of the name of a command is no command
  IO.FS.createDirAll (base / "pd" / "numlean-test-cc")
  let (out, _) ← runCaseErr "which" (base / "path")
    #[("PATH", some s!"{base / "pd"}:{base / "pa"}:{path}")]
  unless out.trimAscii.toString == (base / "pa" / "numlean-test-cc").toString do
    throw <| IO.userError s!"jit cache: whichCommand: {out}"
  IO.println "jit cache: made private, cut libraries compiled again, the compiler in an environment of its own"

/-! ### Nothing on standard error by default, under a build-time `#eval`

A build-time `#eval` turns standard error into a message of the module, so a line of the JIT in the default mode
breaks a `#guard_msgs` of a package that launches a JIT kernel at build time (it did downstream, on the line of a
library of the cache compiled again). `caseQuiet` writes a small file whose `#guard_msgs` over an `#eval` that
launches a JIT kernel expects its value only, and elaborates it with `lean` (the shared libraries of NumLean and its dependencies
loaded, as in a build) in a child with the environment of the case. -/

/-- The source of the file of `caseQuiet`: a `#guard_msgs` over an `#eval` that launches `updS 1` by the JIT
(`upd`) or a map above the floor through the instance (`map`), and expects `true` only. -/
def quietSource (upd : Bool) : String :=
  "import Tests.Kernel.Host.JitCore\n" ++
  "open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang.Host.JitCore\n" ++
  "/-- info: true -/\n#guard_msgs in\n#eval show IO Bool from do\n" ++
  (if upd then
    "  let x : Float^[3000] := vecF 1\n  let y : Float^[3000] := vecF 2\n" ++
    "  pure (bits64 (updJit hostScalar64 0.75 0 1 x y) == " ++
    "bits64 (updRef (0.75 : Float) 0 1 x y))\n"
  else
    "  let x : Float^[20000] := vecF 1\n" ++
    "  pure (bits64 (x.map fun v => v * 0.5 + 0.25) == " ++
    "bits64 (Tensor.ofFn fun i => x[i] * 0.5 + 0.25 : Float^[20000]))\n")

/-- The shared libraries that Lake loads into `lean` for a module that imports NumLean (`precompileLibrary`), in
the order of the dependencies: those of the packages, then NumLean's precompiled libraries, NumLean's last. The
packages are those of `lake-manifest.json`, which lists dependents before their dependencies: read backwards, each
package's `lib*.so` (a package without one, such as `Cli`, is skipped), so a change of the manifest needs no change
here. -/
def quietDynlibs (root : System.FilePath) : IO (Array System.FilePath) := do
  let j ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (root / "lake-manifest.json")))
  let pkgs ← IO.ofExcept (j.getObjValAs? (Array Lean.Json) "packages")
  let mut out := #[]
  for p in pkgs.reverse do
    let dir := root / ".lake" / "packages" / (← IO.ofExcept (p.getObjValAs? String "name")) / ".lake" / "build" / "lib"
    if ← dir.isDir then
      let sos := (← dir.readDir).filter (·.fileName.endsWith ".so") |>.map (·.path)
      out := out ++ sos.qsort (·.toString < ·.toString)
  let lib := root / ".lake" / "build" / "lib"
  return out ++ #[lib / "libNumLean_NumLean_Storage_Internal_Native.so",
    lib / "libNumLean_NumLean_Scalar_Internal_FastLiterals.so",
    lib / "libNumLean_NumLean_Scalar_Internal_ElementaryCalls.so", lib / "libNumLean_NumLeanTuning.so",
    lib / "libNumLean_NumLeanTuningBuilt.so", lib / "libNumLean_NumLean.so"]

/-- `lean` on the file `source` (`Quiet<tag>.lean` in `base`), as Lake elaborates a module of a package that imports
NumLean: the `.olean` files of the build, and with `native` the shared libraries of `quietDynlibs` loaded (`lake lean`
itself is not used: it checks the traces of the whole build first, minutes here), with the cache in `dir` (writable by
the group when `groupWrites`) and the extra environment `env`: its exit code and its output. -/
def runLean (tag source : String) (native : Bool) (base dir : System.FilePath)
    (env : Array (String × Option String) := #[]) (groupWrites : Bool := false) : IO (UInt32 × String) := do
  let root := ((← IO.appPath).parent.bind (·.parent) |>.bind (·.parent) |>.bind (·.parent)).getD "."
  IO.FS.createDirAll dir
  let rwx : IO.AccessRight := { read := true, write := true, execution := true }
  IO.setAccessRights dir (if groupWrites then { user := rwx, group := rwx } else Host.Jit.ownerOnly)
  let file := base / s!"Quiet{tag}.lean"
  IO.FS.writeFile file source
  let pfx := (← IO.Process.output { cmd := "lean", args := #["--print-prefix"], cwd := some root }).stdout.trimAscii.toString
  let mut leanPath := #[(root / ".lake" / "build" / "lib" / "lean").toString]
  for e in ← (root / ".lake" / "packages").readDir do
    leanPath := leanPath.push (e.path / ".lake" / "build" / "lib" / "lean").toString
  let env := #[("XDG_CACHE_HOME", some dir.toString), ("NUMLEAN_TEST_JIT_CHILD", none),
    ("LEAN_PATH", some (":".intercalate leanPath.toList)), ("LD_LIBRARY_PATH", some s!"{pfx}/lib/lean")] ++ env
  let libs ← if native then quietDynlibs root else pure #[]
  let args := libs.map (s!"--load-dynlib={·}") |>.push file.toString
  let sa : IO.Process.SpawnArgs := { cmd := "lean", args := args, cwd := some root, env := env }
  let out ← IO.Process.output sa
  pure (out.exitCode, out.stdout ++ out.stderr)

/-- `runLean` on the file of `quietSource upd` with NumLean's native code. -/
def runQuiet (tag : String) (upd : Bool) (base dir : System.FilePath) (env : Array (String × Option String) := #[])
    (groupWrites : Bool := false) : IO (UInt32 × String) :=
  runLean tag (quietSource upd) true base dir env groupWrites

/-- **The JIT is quiet by default under a build-time `#eval`**: a refused (group-writable) cache with a compiler that
fails (the map above the floor: the loop), and a foreign library in the cache under the key of the kernel (`upd`):
`#guard_msgs` passes. The same files under `NUMLEAN_JIT=warn`, whose lines are what the default mode printed before
`Host.Jit.note`, fail on them (so the test sees the lines). -/
def caseQuiet (base : System.FilePath) : IO Unit := do
  -- a foreign library under the key of the text of `updS 1`: the process `lean` makes the library (its `PATH` and
  -- `LD_LIBRARY_PATH` are in the key), whose contents are then replaced, before each run (which compiles it again)
  let foreign := base / "qf"
  discard <| runQuiet "ForeignP" true base foreign
  let plant : IO Unit := do
    let libs := (← (foreign / "numlean" / "jit").readDir).map (·.path) |>.filter (·.extension == some "so")
    unless libs.size == 1 do throw <| IO.userError s!"jit quiet: {libs.size} libraries in the cache, expected 1"
    for f in libs do IO.FS.writeFile f "not a library"
  let expectQuiet (what : String) (r : UInt32 × String) : IO Unit := do
    unless r.1 == 0 && (r.2.splitOn "NumLean JIT").length == 1 do
      throw <| IO.userError s!"jit quiet: {what}: exit {r.1}:\n{r.2}"
    IO.println s!"jit quiet: {what}: #guard_msgs passes"
  let expectLoud (what : String) (needles : List String) (r : UInt32 × String) : IO Unit := do
    unless r.1 != 0 && needles.all (fun n => (r.2.splitOn n).length > 1) do
      throw <| IO.userError s!"jit quiet: {what} under warn: expected a failure naming {needles}, exit {r.1}:\n{r.2}"
    IO.println s!"jit quiet: {what} under warn: #guard_msgs fails on {needles}"
  let noCc := #[("NUMLEAN_CC", some "false")]
  let warn := #[("NUMLEAN_JIT", some "warn")]
  expectQuiet "a refused cache, a compiler that fails" (← runQuiet "Refused" false base (base / "qg") noCc
    (groupWrites := true))
  plant
  expectQuiet "a foreign library in the cache" (← runQuiet "Foreign" true base foreign)
  expectLoud "a refused cache, a compiler that fails" ["is not private", "NumLean JIT: the compilation"]
    (← runQuiet "RefusedW" false base (base / "qgw") (noCc ++ warn) (groupWrites := true))
  plant
  expectLoud "a foreign library in the cache" ["is not the text of the kernel"]
    (← runQuiet "ForeignW" true base foreign warn)

/-- **The group**: the cases in three child processes, the counts of each case taken from its start. -/
def run : IO Unit := do
  let base ← IO.FS.createTempDir
  try
    let first ← runCase "first" (base / "a")
    let (c1, l1) := countsIn ((first.splitOn "jit bits:").getD 1 "")
    unless c1 == 7 && l1 == 0 do
      throw <| IO.userError s!"jit: the first process compiled {c1} and loaded {l1} for `bits`, expected 7 and 0"
    let (c2, l2) := countsIn (← runCase "second" (base / "a"))
    unless c2 == 0 && l2 == 8 do
      throw <| IO.userError s!"jit: the second process compiled {c2} and loaded {l2}, expected 0 and 8"
    discard <| runCase "off" (base / "c") #[("NUMLEAN_JIT", some "off"), ("NUMLEAN_ALLOW_SEMANTICS", some "1")]
    -- the cache refused (a group-writable `XDG_CACHE_HOME`): under `NUMLEAN_JIT=warn` one line for three
    -- resolutions; in the default mode, with a private cache and with `NUMLEAN_JIT=off`: none (`Host.Jit.note`)
    let warn := #[("NUMLEAN_JIT", some "warn")]
    let (_, e1) ← runCaseErr "notice" (base / "g") warn (groupWrites := true)
    unless noticesIn e1 == 1 && (e1.splitOn (toString (base / "g" / "numlean" / "jit"))).length > 1 do
      throw <| IO.userError s!"jit notice: {noticesIn e1} notices of the cache refused under warn, expected 1"
    let (_, e0) ← runCaseErr "notice" (base / "g0") (groupWrites := true)
    unless e0.isEmpty do throw <| IO.userError s!"jit notice: the default mode printed:\n{e0}"
    let (_, e2) ← runCaseErr "notice" (base / "p") warn
    unless noticesIn e2 == 0 do throw <| IO.userError "jit notice: a notice with a private cache"
    let (_, e3) ← runCaseErr "notice" (base / "o") #[("NUMLEAN_JIT", some "off")] (groupWrites := true)
    unless noticesIn e3 == 0 do throw <| IO.userError "jit notice: a notice with NUMLEAN_JIT=off"
    IO.println "jit notice: once under warn with a refused cache; never by default, with a private cache, or off"
    caseCache base
    caseQuiet base
    IO.println "jit: done"
  finally
    IO.FS.removeDirAll base

end NumLean.Tests.KernelLang.Host.JitCore
