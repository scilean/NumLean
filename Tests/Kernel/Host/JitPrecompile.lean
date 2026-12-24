/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Host.JitCore
public import Tests.Kernel.Host.JitPrecompile.Kernels
public meta import Tests.Kernel.Host.JitPrecompile.Kernels
public import Tests.Kernel.Host.JitPrecompile.Unexposed
public meta import Tests.Kernel.Host.JitPrecompile.Unexposed

/-!
# `@[jit_precompile]` and `@[jit_unfold]`

**At run time** (`run`, the group `KernelLang.Host.JitPrecompile`), in child processes with a fresh cache, at `Float32` and
`Float64`, each launch above the size up to which the semantics run silently (`semanticsSmall`):

* `off`: with `NUMLEAN_JIT=off` and no C compiler every declaration of `JitPrecompile/Kernels.lean` and
  `JitPrecompile/Unexposed.lean` runs, nothing is compiled or loaded, and where a plain loop computes the same, the bits are those
  of the loop;
* `narrow`: the same with `NUMLEAN_JIT_TARGET=default`, so by the other one of the two builds;
* `jit`: the same bits with the JIT on; and the twins that no module compiled, by the JIT, have the bits of the precompiled ones;
* `other`: a member that is not listed stops under `NUMLEAN_JIT=off`.

**When this module is elaborated**:

* equal texts are compiled once, across modules: `again` has the kernels of `scaleAdd`, and adds no entry;
* the heartbeats of a declaration bound each choice of values, not all of them together (`manyChoices`);
* a `match` on a listed value and a launch is decided by the value, also when both are in one tuple or
  `Option`, and a launch met several times is collected once (`multiples`);
* both builds are there, or those of `(target …)`;
* a called declaration is a warning when it is compiled at another scalar only, also where the call is a parameter of a launch,
  when one of its values is `_`, and through a declaration without the attribute; a family of kernels is no such call; none when it is compiled, also when that call is all that the caller launches;
* the body of another module that does not expose it is refused, with what to do;
* the messages: an unlisted parameter, a number computed at run time, also the variable of a `fun`, a declaration that launches nothing, a recursive one, a `partial` one, an
  unknown parameter, a wrong number of values, a called declaration whose launches are not compiled;
* `(d := _)` leaves the launches that depend on `d` to the JIT and compiles the others;
* the linter `linter.numlean.jitSites`: a warning at a definition that launches, also through a helper that is looked
  through, none with either attribute, and one at a helper that is not tagged; none with `@[jit_at_launch]`, which is an
  error at a definition that launches no kernel of its own.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitPrecompile

open NumLean NumLean.KernelLang NumLean.Tensor
open NumLean.Tests.KernelLang.Host.JitCore (bits64 bits32 same counts since)

/-! ### At run time -/

section Run

variable {R Rs : Type} [RealModelOps R Rs]

/-- The number of work items of the launches. -/
def size : Nat := semanticsSmall + 1000

/-- A test vector: entries in `[-2, 2)`, `conv` to the scalar. -/
def vec (conv : Float → R) (n seed : Nat) : R^[n] :=
  Tensor.ofFn fun i => conv ((Float.ofNat (((i.val + seed) * 7919 + 13) % 4001) - 2000.0) * 0.001)

/-- Coordinates in `[0, 4)`. -/
def coords (conv : Float → R) (n : Nat) : R^[n] :=
  Tensor.ofFn fun i => conv (Float.ofNat ((i.val * 7919 + 13) % 3999) * 0.001)

/-- `pointValue`, after a test of its precondition. -/
def points (conv : Float → R) [∀ v : R, Decidable (FloorPre 0 4 v)] (d p tag : Nat) : IO (R^[size * 1]) := do
  let x : R^[size * d] := coords conv _
  let nodes : R^[(4 + p) ^ d] := vec conv _ 5
  let h : R := conv 1.0
  let xv : BufView R .real := (AnyBuf.ofTensor x : AnyBuf R .real).view
  if hp : ∀ g < size, ∀ a : Fin d, FloorPre 0 4 (xv.read ((g : Int) * (d : Int) + ((a.val : Nat) : Int)) / h) then
    return pointValue d p tag h x nodes size
      (Lemmas.pointKernel_callsPre d p 4 tag _ _ [size] fun g hg a => hp g (by simpa [axesSize] using hg) a)
  else throw <| IO.userError "jit precompile: the precondition does not hold"

/-- `ballUnion` with two balls at every sample. -/
def balls (conv : Float → R) (d tag : Nat) : R^[size] :=
  let m := 50
  let bptr : Int32^[size + 1] := Tensor.ofFn fun i => Int32.ofNat (2 * i.val)
  let src : Int32^[2 * size] := Tensor.ofFn fun i => Int32.ofNat (i.val * 7 % m)
  ballUnion d tag (conv 3.0) (AnyBuf.ofTensor (vec conv (size * d) 1 : R^[size * d]),
    (AnyBuf.ofTensor (vec conv (m * d) 2 : R^[m * d]), (AnyBuf.ofTensor (coords conv m : R^[m]),
      (AnyBuf.ofInt32Ranged bptr, (AnyBuf.ofInt32Ranged src, ()))))) size

/-- `cellSums` with two pieces per cell. -/
def cells (conv : Float → R) (tag : Nat) : R^[size * 4] :=
  let tbl : Int32^[6] := Tensor.ofFn fun i => Int32.ofNat (#[0, 1, 3, 0, 2, 3][i.val]!)
  cellSums tag size (vec conv (size * 4) 3 : R^[size * 4]) tbl

/-- The kernels with a twin, the members `tag`. -/
def twins (conv : Float → R) [∀ v : R, Decidable (FloorPre 0 4 v)] (bits : {n : Nat} → R^[n] → Array UInt64) (tag : Nat) :
    IO (List (String × Array UInt64)) := do
  return [("pointValue 2 1", bits (← points conv 2 1 tag)), ("pointValue 3 2", bits (← points conv 3 2 tag)),
    ("ballUnion 2", bits (balls conv 2 tag)), ("ballUnion 3", bits (balls conv 3 tag)), ("cellSums", bits (cells conv tag))]

/-- The other declarations, each with the result of a loop. -/
def loops (conv : Float → R) (bits : {n : Nat} → R^[n] → Array UInt64) : List (String × Array UInt64 × Array UInt64) :=
  let n := size
  let x : R^[n] := vec conv n 1
  let y : R^[n] := vec conv n 2
  let ones : R^[n] := Tensor.ofFn fun _ => conv 1
  let a := conv 0.75
  let (I, J, K) := (270, 271, 4)
  let A : R^[I * K] := vec conv _ 3
  let B : R^[K * J] := vec conv _ 4
  let prod : R^[I * J] := Tensor.ofFn fun p =>
    Gemm.entry (AnyBuf.ofTensor A : AnyBuf R .real).view (AnyBuf.ofTensor B : AnyBuf R .real).view J K (p.val / J) (p.val % J) K
  let X : R^[n, 3] := Tensor.ofFn fun (i, k) => conv (Float.ofNat ((i.val * 31 + k.val * 7) % 101) * 0.01)
  let f := fluxes a X
  let fRef : (R^⟦3⟧)^[n] := Tensor.ofFn fun i => let v : R^⟦3⟧ := ⊞ k => a * X[i, k]; v + v.dot v • v
  let flat (z : (R^⟦3⟧)^[n]) : R^[n * 3] := Tensor.ofFn fun p =>
    (z[(⟨p.val / 3, by have := p.isLt; omega⟩ : Fin n)])[(⟨p.val % 3, Nat.mod_lt _ (by decide)⟩ : Fin 3)]
  let row : Layout h(n) h(n) := FinHTupleMap.contiguous1D 0 (by omega)
  let s2 (z : R^[n]) : R^[n] := Tensor.ofFn fun i => conv 7 * z[i] - a
  let s3 (z : R^[n]) : R^[n] := Tensor.ofFn fun i => conv 8 * z[i] - a
  let ref (f : R → R) (old : R^[n]) : R^[n] := Tensor.ofFn fun i => if i.val < n / 4 * 4 then f x[i] else old[i]
  let (u, v) := twoOutputs x
  let (u', v') := twoOutputsFrom x y ones
  let sc (c : Float) (z : R^[n]) : R^[n] := Tensor.ofFn fun i => conv c * z[i] + a
  [("matchValue", bits (matchValue 1 a x), bits (sc 22 (sc 21 x))),
    ("matchSucc", bits (matchSucc 2 a x), bits (sc 25 (sc 21 x))),
    ("pairValue", bits (pairValue 1 a x), bits (sc 22 (sc 21 x))),
    ("pairNumber", bits (pairNumber 21 a x), bits (sc 22 (sc 21 x))),
    ("levels", bits (levels 21 a x), bits (sc 23 (sc 22 (sc 21 x)))),
    ("optional, 1", bits (optional 1 a x), bits (sc 22 (sc 21 x))),
    ("optional, 2", bits (optional 2 a x), bits (sc 23 x)),
    ("pairNested", bits (pairNested 1 a x), bits (sc 25 (Tensor.zipWith (fun u v => u + v) (sc 21 x) (sc 22 (sc 21 x))))),
    ("plainHelper", bits (plainHelper 21 a x), bits (sc 22 (sc 21 x))),
    ("plainHelperValue", bits (plainHelperValue 21 a x), bits (sc 22 (sc 21 x))),
    ("swapped", bits (swapped 22 a x), bits (sc 22 (sc 21 x))),
    ("composedSteps", bits (composedSteps 21 a x), bits (sc 23 (sc 22 (sc 21 x)))),
    ("composedLets", bits (composedLets 21 a x), bits (sc 23 (sc 22 (sc 21 x)))),
    ("levelIf, 21", bits (levelIf 21 a x), bits (sc 22 (sc 21 x))),
    ("levelIf, 22", bits (levelIf 22 a x), bits (sc 23 (sc 22 x))),
    ("halved", bits (halved 42 a x), bits (sc 21 (sc 22 x))),
    ("coarserTwice, 21", bits (coarserTwice 21 a x), bits (sc 21 (sc 21 (sc 21 x)))),
    ("coarserTwice, 24", bits (coarserTwice 24 a x), bits (sc 22 (sc 23 (sc 24 x)))),
    ("coarserIf, 22", bits (coarserIf 22 a x), bits (sc 22 (sc 22 x))),
    ("coarserIf, 24", bits (coarserIf 24 a x), bits (sc 23 (sc 24 x))),
    ("threshold", bits (threshold a x), bits (if n + 4096 ≤ 65536 then sc 21 x else sc 22 x)),
    ("largeConstants", bits (largeConstants 3 a x), bits (if min (n * 1000000) (2 ^ 30) < 30000000 then sc 22 x else sc 24 x)),
    ("counted", bits (counted 20 a x), bits (sc 22 (sc 21 x))),
    ("tooDeep", bits (tooDeep 1000 a x), bits (if min 1000 n = 5 then sc 21 x else sc 22 x)),
    ("levelBif, 21", bits (levelBif 21 a x), bits (sc 22 (sc 21 x))),
    ("levelBif, 22", bits (levelBif 22 a x), bits (sc 23 (sc 22 x))),
    ("ifValue", bits (ifValue 2 a x), bits (sc 22 x)),
    ("twoOutputs, 1", bits u, bits (ref (fun t => t * conv 2) (Tensor.replicate 0))),
    ("twoOutputs, 2", bits v, bits (ref (fun t => t + conv 1) (Tensor.replicate 0))),
    ("twoOutputsFrom, 1", bits u', bits (ref (fun t => t * conv 2) y)),
    ("twoOutputsFrom, 2", bits v', bits (ref (fun t => t + conv 1) ones)),
    ("tileProduct 2", bits (tileProduct 2 I J K A B), bits prod), ("tileProduct 3", bits (tileProduct 3 I J K A B), bits prod),
    ("fluxes", bits (flat f), bits (flat fRef)),
    ("mulLayout 1", bits (mulLayout a x row y row (FinHTupleMap.Lemmas.injective_contiguous1D _ _)),
      bits (Tensor.ofFn fun i => y[i] * x[i] : R^[n])),
    ("xpbyVec", bits (xpbyVec a x y), bits (Tensor.ofFn fun i => ROps.fma a y[i] x[i] : R^[n])),
    ("sumVec", bits (sumVec ones), #[(conv (Float.ofNat n))].flatMap fun v => bits (Tensor.ofFn fun _ => v : R^[1])),
    ("hiddenRun", bits (hiddenRun 3 a x), bits (Tensor.ofFn fun i => conv 3 * x[i] - conv 2 * a : R^[n])),
    ("hiddenOfFn", bits (hiddenOfFn a x), bits (Tensor.ofFn fun i => x[i] * x[i] * a - conv 5 : R^[n])),
    ("hiddenPrivate", bits (hiddenPrivate a x), bits (Tensor.ofFn fun i => x[i] / conv 4 + a : R^[n])),
    ("scaleAddTwice", bits (scaleAddTwice 7 a x), bits (s3 (s2 (s2 x)))),
    ("scaleAdd 5", bits (scaleAddLaunch 5 a x), bits (Tensor.ofFn fun i => conv 5 * x[i] + a : R^[n]))]

end Run

/-- Everything at both scalars, against the loops, with the digests of the twins; with `jit` also the members that no module
compiled. -/
def caseAll (jit : Bool) : IO Unit := do
  let base ← counts
  let t64 ← twins (fun v => v) bits64 0
  let t32 ← twins Float.toFloat32 bits32 0
  for (p, l) in [("64", loops (fun v : Float => v) bits64), ("32", loops Float.toFloat32 bits32)] do
    for (what, got, want) in l do same s!"precompile: {what} at Float{p}" got want
  let (c, l) ← since base
  unless c + l == 0 do throw <| IO.userError s!"jit precompile: compiled {c}, loaded {l}, expected nothing"
  for (p, t) in [("64", t64), ("32", t32)] do
    for (what, b) in t do IO.println s!"jit precompile: {what} at Float{p}: {hash b}"
  if jit then
    for (p, t, t') in [("64", t64, ← twins (fun v => v) bits64 1), ("32", t32, ← twins Float.toFloat32 bits32 1)] do
      for ((what, b), (_, b')) in t.zip t' do same s!"precompile: {what} at Float{p}, the JIT" b b'
    let (c, _) ← since base
    unless c == 10 do throw <| IO.userError s!"jit precompile: the twins compiled {c}, expected 10"

/-- What a child process runs. -/
def child (c : String) : IO Unit := do
  match c with
  | "off" | "narrow" => caseAll false
  | "jit" => caseAll true
  | "other" => IO.println s!"ran {hash (bits64 (balls (fun v : Float => v) 4 0))}"
  | _ => throw <| IO.userError s!"jit precompile: no case {c}"

/-- The case `c` in a child process. -/
def runChild (c : String) (dir : System.FilePath) (env : Array (String × Option String)) : IO IO.Process.Output := do
  IO.Process.output { cmd := (← IO.appPath).toString, env := #[("NUMLEAN_TEST_JITPRE_CHILD", some c),
    ("XDG_CACHE_HOME", some dir.toString), ("NUMLEAN_ALLOW_SEMANTICS", none)] ++ env }

/-- **The group.** -/
def run : IO Unit := do
  let base ← IO.FS.createTempDir
  try
    let off (target : Option String) := #[("NUMLEAN_JIT_TARGET", target), ("NUMLEAN_JIT", some "off"), ("NUMLEAN_CC", some "/nonexistent/cc"), ("PATH", some "")]
    let a ← runChild "off" (base / "off") (off none)
    unless a.exitCode == 0 do throw <| IO.userError s!"jit precompile: without a compiler, exit {a.exitCode}:\n{a.stderr}"
    let a' ← runChild "narrow" (base / "narrow") (off "default")
    unless a'.exitCode == 0 do throw <| IO.userError s!"jit precompile: the default target, exit {a'.exitCode}:\n{a'.stderr}"
    unless a.stdout == a'.stdout do throw <| IO.userError s!"jit precompile: the targets differ:\n{a.stdout}\n{a'.stdout}"
    let b ← runChild "jit" (base / "jit") #[("NUMLEAN_JIT_TARGET", none), ("NUMLEAN_JIT", none)]
    unless b.exitCode == 0 do throw <| IO.userError s!"jit precompile: with the JIT, exit {b.exitCode}:\n{b.stderr}"
    unless a.stdout == b.stdout do throw <| IO.userError s!"jit precompile: the results differ:\n{a.stdout}\n{b.stdout}"
    IO.print a.stdout
    IO.println "jit precompile: every declaration runs without a compiler, at both targets, with the bits of the loops and of the JIT"
    let o ← runChild "other" (base / "other") (off none)
    if o.exitCode == 0 || (o.stderr.splitOn "semanticsSmall").length < 2 then
      throw <| IO.userError s!"jit precompile: a member that is not listed, exit {o.exitCode}:\n{o.stdout}{o.stderr}"
    IO.println "jit precompile: a member that is not listed stops without a compiler"
  finally
    IO.FS.removeDirAll base

/-! ### When the module is elaborated -/

variable {R Rs : Type} [RealModelOps R Rs]

/-- The number of kernels that a declaration of this module compiled. -/
meta def entries (env : Lean.Environment) (n : Lean.Name) : Nat :=
  let base := env.mainModule ++ `NumLean.Tests.KernelLang.Host.JitPrecompile ++ n
  ((List.range 20).filter fun i => env.contains (base ++ Lean.Name.mkSimple s!"jitEntry_{i + 1}" ++ `registered)).length

/-- The launch of `scaleAdd c false`, read by the attribute of the declaration that calls it. -/
@[jit_unfold]
def launchAdd (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchOn (scaleAdd c false) rfl rfl s x

/-- The kernels of `scaleAdd 5 false`, `scaleAdd 6 false`, which another module compiled. -/
@[jit_precompile Float32, Float64 (c := 5, 6)]
def again (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchOn (scaleAdd c false) rfl rfl s x

/-- Only the second launch is compiled. -/
@[jit_precompile Float64 (c := _)]
def partly (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  launchOn (scaleAdd c false) rfl rfl s (launchOn (scaleAdd 11 false) rfl rfl s x)

#guard_msgs in
run_meta do
  let env ← Lean.getEnv
  unless entries env `again == 0 do throwError "an equal text was compiled again"
  unless entries env `partly == 1 do throwError "(c := _): {entries env `partly} kernels, expected 1"

/-- Twenty choices of values, the kernels of which are there already. -/
def manyChoices (e : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  launchAdd (e % 2 + 5) s (launchAdd (6 - e % 2) s (launchAdd (e % 2 + 5) s x))

-- every choice has the heartbeats of a declaration (one takes about 15 of the 200): the number of choices is not bounded by them
#guard_msgs in
set_option maxHeartbeats 200 in
attribute [jit_precompile Float64 (e := 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)] manyChoices

-- and it is bounded by them
/-- error: (deterministic) timeout -/
#guard_msgs (substring := true) in
set_option maxHeartbeats 10 in
attribute [jit_precompile Float32 (e := 1)] manyChoices

open NumLean.KernelLang.Host.Jit in
/-- The kernels of `n` at `Float64` with the value `d` of its parameter `d`: the multiple `c` for `scaleAdd c false`, and `0` for one
that is written in `n` itself (of a `Tensor.zipWith`). Any other is an error. -/
meta def multiples (n : Lean.Name) (d : Option Nat) : Lean.MetaM (List Nat) := do
  let vals := d.toList.map fun d => (`d, Lean.mkNatLit d)
  let (ks, _) ← kernelsOf n (some (Lean.mkConst ``Float64)) vals [] []
  ks.toList.mapM fun (_, k) => do
    let some e := k.find? (·.isAppOf ``scaleAdd) | do
      unless k.getUsedConstants.any (n.isPrefixOf ·) do throwError "{n} launches another kernel:{Lean.indentExpr k}"
      return 0
    let some c ← Lean.Meta.evalNat e.getAppArgs[0]! | throwError "{n} launches{Lean.indentExpr e}"
    return c

-- a listed value decides a `match` that is also on a launch, and every kernel is collected once
#guard_msgs in
run_meta do
  for (n, d, want) in [(``matchValue, some 1, [21, 22]), (``matchValue, some 3, [21, 23]), (``matchSucc, some 0, [21, 22]),
      (``matchSucc, some 2, [21, 25]), (``matchTwice, none, [0, 0, 21, 22]),
      (``pairValue, some 1, [21, 22]), (``pairValue, some 2, [21, 23]), (``pairNumber, some 21, [21, 22]),
      (``levels, some 21, [21, 22, 23]), (``optional, some 1, [21, 22]), (``optional, some 2, [23]),
      (``pairNested, some 1, [0, 21, 22, 25]), (``pairNested, some 0, [21, 22, 23]), (``ifValue, some 1, [21]), (``ifValue, some 2, [22]),
      (``plainHelper, some 21, [21, 22]), (``plainHelperValue, some 21, [21, 22]), (``plainHelperValue, some 5, [21, 23]),
      (``swapped, some 22, [21, 22]), (``composedSteps, some 21, [21, 22, 23]), (``composedLets, some 21, [21, 22, 23]),
      (``levelIf, some 21, [21, 22]), (``levelIf, some 22, [22, 23]), (``levelBif, some 21, [21, 22]), (``levelBif, some 22, [22, 23]),
      (``levelBif, some 23, [23, 24]),
      (``halved, some 42, [21, 22]), (``coarserTwice, some 21, [21]), (``coarserTwice, some 24, [22, 23, 24]), (``coarserIf, some 22, [22]),
      (``coarserIf, some 24, [23, 24]), (``manySteps, some 11, [21, 22]), (``manySteps, some 12, [21, 23]),
      (``tooDeep, some 1000, [21, 22]), (``threshold, none, [21, 22]), (``largeConstants, some 3, [21, 22, 23, 24]),
      (``counted, some 20, [21, 22]), (``counted, some 100000, [21, 22, 23])] do
    let got ← multiples n d
    unless (got.toArray.qsort (· < ·)).toList == want && got.length == want.length do throwError "{n} at {d}: {got}, expected {want}"

set_option linter.numlean.jitSites false in
/-- The number of a kernel is the variable of a `fun`, in the scope of which the message has to be made. -/
def folded (s : R) {n : Nat} (x : R^[n]) : R^[n] := (List.range 3).foldl (fun y k => launchScale (k + 5) s y) x

/--
error: `folded` launches the kernel
  (scaleAdd (k + 5) false).toKernel
which depends on the run-time number
  k + 5
list the values to compile, (_ := …), or give the attribute to the family of the kernel
-/
#guard_msgs in
attribute [jit_precompile Float64] folded

-- and the values of the number can be listed: `5`, `6`, there already
#guard_msgs in
attribute [jit_precompile Float64 (_ := 5, 6)] folded

/-- The target `avx2,fma` only. -/
@[jit_precompile Float64 (target "avx2,fma")]
def wideOnly (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchAdd 15 s x

/-- The default target only. -/
@[jit_precompile Float64 (target "default")]
def defaultOnly (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchAdd 16 s x

#guard_msgs in
run_meta do
  let env ← Lean.getEnv
  let has (n t : Lean.Name) : Bool :=
    env.contains (env.mainModule ++ `NumLean.Tests.KernelLang.Host.JitPrecompile ++ n ++ `jitEntry_1 ++ t ++ `registered)
  for (n, narrow, wide) in [(`partly, true, true), (`wideOnly, false, true), (`defaultOnly, true, false)] do
    unless has n .anonymous == narrow && has n `avx2_fma == wide do throwError "{n}: the builds are not those named"

/--
error: no launch looks for the target `avx2`; the targets are `avx512f`, `avx2,fma`, `default`
-/
#guard_msgs in
@[jit_precompile Float64 (target "avx2")]
def wrongTarget (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchAdd 16 s x

/--
error: `noValue` launches the kernel
  (scaleAdd c false).toKernel
which depends on [c]: list the values to compile, (c := …), or `_` as the value to leave the launch to the JIT at run time
-/
#guard_msgs in
@[jit_precompile Float64]
def noValue (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := (scaleAdd c false).run (by exact (s, ())) (by exact (AnyBuf.ofTensor x, ())) (Fin n)

/-- error: `nothing` launches no kernel -/
#guard_msgs (substring := true) in
@[jit_precompile Float64]
def nothing {n : Nat} (x : R^[n]) : R^[n] := x

/-- error: `steps` is recursive, and its launches are not collected: make one step a definition of its own, and give it the attribute -/
#guard_msgs in
@[jit_precompile Float64]
def steps (k : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  match k with
  | 0 => x
  | k + 1 => steps k s (launchOn (scaleAdd 12 false) rfl rfl s x)

/-- error: `stepsPartial` is `partial` (or `opaque`), and its launches are not collected: make one step a definition of its own, and give it the attribute -/
#guard_msgs in
@[jit_precompile Float64]
partial def stepsPartial (k : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  if k = 0 then x else stepsPartial (k - 1) s (launchAdd 12 s x)

/-- error: `hiddenPlain` has no definition to read its launches from: `Tests.Kernel.Host.JitPrecompile.Unexposed` does not expose the body. Add `@[expose]` there, or give it the attribute in that module -/
#guard_msgs in
attribute [jit_precompile Float64] hiddenPlain

/-- error: `unknown` has no parameter `q` -/
#guard_msgs in
@[jit_precompile Float64 (q := 1)]
def unknown (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchOn (scaleAdd 12 false) rfl rfl s x

/-- error: 2 values expected, one per parameter -/
#guard_msgs in
@[jit_precompile Float64 ((c, e) := (1, 2), (3))]
def wrongRow (c e : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchOn (scaleAdd (c + e) false) rfl rfl s x

/-- error: `axpyRank` launches the kernel -/
#guard_msgs (substring := true) in
@[jit_precompile Float64]
def axpyRank {q : Rank} {shape : Shape q} {n m : Nat} (a : R) (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) (h : ymap.Injective) : R^[m] :=
  Ops.update .axpy a xs xmap ys ymap h

/--
error: `setVec` launches the kernel
  (updN Update.Op.set
      (Layout.grid2 (FinHTupleMap.contiguous1D 0 ⋯) (FinHTupleMap.contiguous1D 0 ⋯)).dims.length).toKernel
which depends on [n] through the number
  (Layout.grid2 (FinHTupleMap.contiguous1D 0 ⋯) (FinHTupleMap.contiguous1D 0 ⋯)).dims.length
list the values of this number, (_ := …), or those of the parameters, (n := …), or `_` as the value to leave the launch to the JIT at run time
-/
#guard_msgs in
@[jit_precompile Float64]
def setVec {n : Nat} (a : R) (x y : R^[n]) : R^[n] :=
  let row : Layout h(n) h(n) := FinHTupleMap.contiguous1D 0 (by omega)
  Ops.update .set a x row y row (FinHTupleMap.Lemmas.injective_contiguous1D _ _)

/-- error: `bareNumber` launches the kernel -/
#guard_msgs (substring := true) in
-- a parameter is listed by its name, and `(_ := …)` does not stand for it
@[jit_precompile Float64 (_ := 1)]
def bareNumber (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchAdd c s x

/-! ### Calls of other declarations that launch -/

/--
warning: `caller` calls `scaleAddLaunch`, which launches kernels that are not compiled with a module at `Float64`: give it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here
-/
#guard_msgs in
@[jit_precompile Float64]
def caller (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchAdd 13 s (scaleAddLaunch 5 s x)

/-- Compiled at `Float32` only. -/
@[jit_precompile Float32 (c := 5)]
def only32 (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchAdd c s x

/--
warning: `callerOf32` calls `only32`, which launches kernels that are not compiled with a module at `Float64`: give it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here
-/
#guard_msgs in
@[jit_precompile Float32, Float64]
def callerOf32 (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchAdd 13 s (only32 5 s x)

/-- Nothing compiled. -/
@[jit_precompile Float64 (c := _)]
def leftToJit (c : Nat) (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchAdd c s x

/--
warning: `callerOfLeft` calls `leftToJit`, which launches kernels that are not compiled with a module at `Float64`: give it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here
-/
#guard_msgs in
@[jit_precompile Float64]
def callerOfLeft (s : R) {n : Nat} (x : R^[n]) : R^[n] := leftToJit 9 s x

/-- A declaration without the attribute, all of whose launches are those of `only32`. -/
def between (s : R) {n : Nat} (x : R^[n]) : R^[n] := only32 5 s x

-- the calls are compiled, and are all that is launched: neither an error nor a warning
#guard_msgs in
@[jit_precompile Float32]
def onlyCalls (s : R) {n : Nat} (x : R^[n]) : R^[n] := between s (only32 5 s x)

/--
warning: `throughBetween` calls `between`, which launches kernels that are not compiled with a module at `Float64`: give it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here
-/
#guard_msgs in
@[jit_precompile Float64]
def throughBetween (s : R) {n : Nat} (x : R^[n]) : R^[n] := between s x

-- a value that is not listed is not seen (the documentation of the attribute)
#guard_msgs in
@[jit_precompile Float32]
def atAnotherValue (s : R) {n : Nat} (x : R^[n]) : R^[n] := only32 9 s x

-- at concrete scalars the call names the scalar
#guard_msgs in
@[jit_precompile]
def concrete32 (x : Float32^[7]) : Float32^[7] := only32 5 1.0 x

/--
warning: `concrete64` calls `only32`, which launches kernels that are not compiled with a module: give it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here
-/
#guard_msgs in
@[jit_precompile]
def concrete64 (x : Float^[7]) : Float^[7] := only32 5 1.0 x

/-- A number by a launch, compiled at `Float32` only. -/
@[jit_precompile Float32]
def sum32 (s : R) {n : Nat} (x : R^[n]) : R := (launchAdd 5 s x).sum

/--
warning: `asParameter` calls `sum32`, which launches kernels that are not compiled with a module at `Float64`: give it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here
-/
#guard_msgs in
-- the scalar of the call is written `Ty.denote Float64 .real` among the parameters of a launch
@[jit_precompile Float32, Float64]
def asParameter (s : R) {n : Nat} (x : R^[n]) : R^[n] :=
  (scaleAdd 13 false).run (by exact (sum32 s x, ())) (by exact (AnyBuf.ofTensor x, ())) (Fin n)

/--
warning: `callsAsParameter` calls `asParameter`, which launches kernels that are not compiled with a module at `Float64`: give it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here
-/
#guard_msgs in
@[jit_precompile Float32, Float64]
def callsAsParameter (s : R) {n : Nat} (x : R^[n]) : R^[n] := asParameter s x

/-- A launch at `Float64`, a parameter of which is a call at `Float64`. -/
@[jit_unfold]
def parameter64 (x : Float^[7]) : Float^[7] :=
  (scaleAdd 13 false).run (by exact (sum32 (1.0 : Float) x, ())) (by exact (AnyBuf.ofTensor x, ())) (Fin 7)

/-- The same at `Float32`, where the call is compiled, in a declaration without an attribute. -/
def number32 (x : Float32^[7]) : Float32 := let p : Env Float32 [.real] := (sum32 1.0 x, ()); p.1

/-- The same at `Float64`, where it is not. -/
def number64 (x : Float^[7]) : Float := let p : Env Float [.real] := (sum32 1.0 x, ()); p.1

/--
warning: `callsParameter64` calls `sum32`, which launches kernels that are not compiled with a module: give it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here
-/
#guard_msgs in
@[jit_precompile]
def callsParameter64 (x : Float^[7]) : Float^[7] := parameter64 x

-- the record has the scalar of such a call too
#guard_msgs in
@[jit_precompile]
def callsNumber32 (x : Float32^[7]) : Float32 := number32 x

/--
warning: `callsNumber64` calls `number64`, which launches kernels that are not compiled with a module: give it `@[jit_precompile …]`, or `@[jit_unfold]` to compile its kernels here
-/
#guard_msgs in
@[jit_precompile]
def callsNumber64 (x : Float^[7]) : Float := number64 x

/-- A family of kernels compiled at `Float32` only. -/
def family32 (c : Nat) : ElemKernel .real := kernel% (s : real) [x] => return real(↑(c)) * x[gid] + 3.0 * s

attribute [jit_precompile Float32 (c := 2)] family32

/-- Mentions a family of kernels, and launches nothing. -/
def familyParams (s : R) : R := if (family32 2).sig.params.length = 1 then s else s + s

#guard_msgs in
@[jit_precompile Float64]
def callsFamilyParams (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchAdd 13 (familyParams s) x

/-- error: `onlyFamilyParams` launches no kernel -/
#guard_msgs (substring := true) in
@[jit_precompile Float32]
def onlyFamilyParams (s : R) : R := familyParams s

#guard_msgs in
@[jit_precompile Float64]
def callsConcrete (s : R) {n : Nat} (x : R^[n]) (y : Float32^[7]) : R^[n] :=
  if (concrete32 y).sum < 0 then x else launchAdd 13 s x

/-! ### The linter -/

/--
warning: `unmarked` launches kernels that are not compiled with the module: at `Float32` and `Float64` the first launch compiles them (the JIT). Compile them with `@[jit_precompile Float32, Float64]`, leave them to its callers with `@[jit_unfold]`, or say that the JIT is meant with `@[jit_at_launch]`

Note: This linter can be disabled with `set_option linter.numlean.jitSites false`
-/
#guard_msgs in
set_option linter.numlean.jitSites true in
def unmarked (s : R) {n : Nat} (x : R^[n]) : R^[n] := (launchOn (scaleAdd 14 false) rfl rfl s) x

/-- warning: `unmarkedOfFn` launches kernels -/
#guard_msgs (substring := true) in
set_option linter.numlean.jitSites true in
def unmarkedOfFn {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] * x[i]

#guard_msgs in
set_option linter.numlean.jitSites true in
@[jit_unfold] def marked (s : R) {n : Nat} (x : R^[n]) : R^[n] := launchOn (scaleAdd 14 false) rfl rfl s x

#guard_msgs in
set_option linter.numlean.jitSites true in
@[jit_precompile Float64] def compiled (s : R) {n : Nat} (x : R^[n]) : R^[n] := marked s x

-- the call of a declaration that launches is the warning of that declaration, not of its caller
#guard_msgs in
set_option linter.numlean.jitSites true in
def callsUnmarked (s : R) {n : Nat} (x : R^[n]) : R^[n] := scaleAddLaunch 5 s x

-- the silencer of one definition: its kernels are meant to compile at their first launch (SciLeanAMR 129)
#guard_msgs in
set_option linter.numlean.jitSites true in
@[jit_at_launch] def atLaunch {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] + x[i]

-- also given after the definition
set_option linter.numlean.jitSites false in
def atLaunchLater {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] - x[i]

attribute [jit_at_launch] atLaunchLater

-- a definition that launches no kernel of its own: the attribute would say nothing, and is an error
/-- error: `callsOnly` launches no kernel itself that is compiled at its first launch -/
#guard_msgs (substring := true) in
@[jit_at_launch] def callsOnly (s : R) {n : Nat} (x : R^[n]) : R^[n] := scaleAddLaunch 5 s x

end NumLean.Tests.KernelLang.Host.JitPrecompile
