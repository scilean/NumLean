/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Host.JitCore
public meta import Tests.Kernel.Host.JitCore

/-!
# Code generic in the scalar reaches compiled code at the host scalars

Functions written once for every scalar, `{R Rs : Type} [RealModelOps R Rs]` and no other binder:

* `sqG`: a `Tensor.ofFnK` without annotation (its launches go to the JIT at both host scalars);
* `sqA`: the same with `@[jit_precompile Float64]` (precompiled at `Float64`, where it serves `sqG` too: one text; the JIT at
  `Float32`);
* `mapG`, `zipG`: `Tensor.map`, `Tensor.zipWith` (the kernel by the JIT from `KernelOps.loopBelow` entries on);
* `unionG`: SciLeanAMR's union of level sets, `Tensor.zipWith` of `ROps.min` (its gap 39: compiled at the call site's
  scalar);
* `foldD`: a `Tensor.ofFnK` whose loop has the length `d`, a parameter of the launch, with
  `@[jit_precompile Float64]`: one kernel for every `d`, no compilation at `Float64`;
* `powG`: a `Tensor.ofFnK` with powers: `x ^ 5` calls `pow` at `Float64` and `powf` at `Float32`, through the table
  of functions of the JIT (`Host.Jit.fnNames`), `x ^ 2` is a product;
* `runG`: `ElemKernel.run` of a kernel of a user through `KernelOps R` (the host's `KernelOps` of generic code,
  `instKernelOpsHost`).

The values are ordinary finite numbers, and then **the special values** (`specials64`, `specials32`): NaNs with
payloads and either sign, the infinities, both zeros, subnormals, the extremes of the finite numbers.

**Statements** about them are proved once, from `[LawfulRealModelOps R]`, and apply at `ℝ` (`mapG_getElem`,
`sqG_eq`, and their instances at `ℝ` below); **the logical definitions do not mention the certificate**: the
constants that the values of `sqG`, `sqA`, `mapG` and their call sites mention, transitively through the
definitions of this module and of the call sites, include no `HostScalar` and no `HasHostScalar`
(`#guard` below).

`run` (the group `KernelLang.Host.JitGeneric`) runs them at `Float64` and `Float32` in a child process with a fresh
cache (`Tests/Kernel/Host/JitCore.lean`), bit for bit against Lean's loops.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitGeneric

open NumLean.KernelLang NumLean NumLean.Tensor
open NumLean.Tests.KernelLang.Host.JitCore (vecF vecF32 bits64 bits32 same counts since)

variable {R Rs : Type} [RealModelOps R Rs]

/-- A per-element kernel, generic in the scalar, without annotation. -/
def sqG {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] * x[i] + x[i]

/-- The same, precompiled at `Float64`. -/
@[jit_precompile Float64]
def sqA {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] * x[i] + x[i]

/-- A map, generic in the scalar. -/
def mapG {n : Nat} (x : R^[n]) : R^[n] := x.map fun v => v * v + v

/-- A zip, generic in the scalar. -/
def zipG {n : Nat} (x y : R^[n]) : R^[n] := Tensor.zipWith (fun a b => a * b + a) x y

/-- The union of two level sets of SciLeanAMR (`LevelSet.unionSamples`): a zip by `ROps.min`, generic in the scalar. -/
def unionG {n : Nat} (x y : R^[n]) : R^[n] := Tensor.zipWith (fun a b => ROps.min a b) x y

/-- Powers, generic in the scalar: the JIT's `pow` / `powf` for `x ^ 5`, a product for `x ^ 2`. -/
def powG {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] ^ 5 + x[i] ^ 2

/-- The kernel of a user, launched through `KernelOps R` from generic code. -/
def runG {n : Nat} (x : R^[n]) : R^[n] :=
  JitCore.sq64.ofFnK_1.run () (AnyBuf.ofTensor x, ()) (Fin n)

/-- A kernel whose loop has the length `d`, a parameter of the launch: precompiled at `Float64` for every `d`. -/
@[jit_precompile Float64]
def foldD (d : Nat) {n : Nat} (x : R^[n]) : R^[n] :=
  Tensor.ofFnK fun i => Fin.foldl d (fun s _ => s * x[i] + x[i]) 0

/-- The same at `Float64`, by Lean's `Fin.foldl` (the reference bits). -/
def foldRef (d : Nat) {n : Nat} (x : Float^[n]) : Float^[n] :=
  Tensor.ofFn fun i => Fin.foldl d (fun s _ => s * x[i] + x[i]) 0

/-- The same at `Float32`. -/
def foldRef32 (d : Nat) {n : Nat} (x : Float32^[n]) : Float32^[n] :=
  Tensor.ofFn fun i => Fin.foldl d (fun s _ => s * x[i] + x[i]) 0

/-! ### Statements, proved once, at `ℝ` -/

/-- **The map is the function entry by entry**, at every lawful scalar. -/
theorem mapG_getElem [ToReal R] [LawfulRealModelOps R] {n : Nat} (x : R^[n]) (i : Fin n) :
    (mapG x)[i] = x[i] * x[i] + x[i] := by
  simp only [mapG, Tensor.Lemmas.getElem_map]

/-- **The per-element kernel is the function**, entry by entry, at every scalar. -/
theorem sqG_eq {n : Nat} (x : R^[n]) (i : Fin n) : (sqG x)[i] = x[i] * x[i] + x[i] := by
  unfold sqG
  rw [Tensor.Lemmas.getElem_ofFnK]

/-- At `ℝ`. -/
example (x : ℝ^[3]) (i : Fin 3) : (mapG x)[i] = x[i] * x[i] + x[i] := mapG_getElem x i

/-- At `ℝ`. -/
example (x : ℝ^[3]) (i : Fin 3) : (sqG x)[i] = x[i] * x[i] + x[i] := sqG_eq x i

/-! ### The logical definitions do not mention the certificate -/

open Lean in
/-- The constants that the value of `c` mentions, and the values of the constants of this module and of the call
sites that it mentions, transitively. -/
meta partial def mentions (env : Environment) (c : Name) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut todo := #[c]
  while h : todo.size > 0 do
    let n := todo.back
    todo := todo.pop
    if seen.contains n then continue
    seen := seen.insert n
    let some (.defnInfo d) := env.find? n | continue
    let ours := (`NumLean.Tests.KernelLang.Host.JitGeneric).isPrefixOf n
    if ours || n == c then
      for m in d.value.getUsedConstants do todo := todo.push m
  return seen

open Lean in
/-- No constant about the certificate in the logical definitions of the generic functions. -/
meta def noCertificate (env : Environment) (c : Name) : Bool :=
  (mentions env c).toList.all fun n =>
    !(`NumLean.HostScalar).isPrefixOf n && n != `NumLean.HasHostScalar.hostScalar &&
      n != `NumLean.hostScalar64 && n != `NumLean.hostScalar32

open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  for c in [``sqG, ``sqA, ``mapG, ``zipG, ``unionG, ``powG, ``runG] do
    unless noCertificate env c do throwError "the logical definition of {c} mentions the certificate"

/-! ### The run -/

/-- The special values of binary64 (bits): a quiet NaN with a payload and either sign, a signalling NaN's payload,
the infinities, both zeros, the least and the greatest subnormal, the least normal, the greatest finite, one, and a
negative subnormal. -/
def specialBits64 : Array UInt64 :=
  #[0x7FF8000000000123, 0xFFF8000000000456, 0x7FF4000000000789, 0x7FF0000000000000, 0xFFF0000000000000,
    0x0000000000000000, 0x8000000000000000, 0x0000000000000001, 0x000FFFFFFFFFFFFF, 0x0010000000000000,
    0x7FEFFFFFFFFFFFFF, 0x3FF0000000000000, 0x800FFFFFFFFFFFF0, 0xC000000000000000]

/-- The special values of binary32 (bits), as `specialBits64`. -/
def specialBits32 : Array UInt32 :=
  #[0x7FC00123, 0xFFC00456, 0x7FA00789, 0x7F800000, 0xFF800000, 0x00000000, 0x80000000, 0x00000001, 0x007FFFFF,
    0x00800000, 0x7F7FFFFF, 0x3F800000, 0x807FFFF0, 0xC0000000]

/-- `n` entries cycling through the special values of binary64, shifted by `s`. -/
def specials64 {n : Nat} (s : Nat) : Float^[n] :=
  Tensor.ofFn fun i => Float.ofBits specialBits64[(i.val + s) % specialBits64.size]!

/-- `n` entries cycling through the special values of binary32, shifted by `s`. -/
def specials32 {n : Nat} (s : Nat) : Float32^[n] :=
  Tensor.ofFn fun i => Float32.ofBits specialBits32[(i.val + s) % specialBits32.size]!

/-- The special values (every pair of them, by the shift `s` of the second operand) through the generic
`Tensor.ofFnK`, `Tensor.map`, `Tensor.zipWith` of `x * y + x` (two roundings: the JIT compiles with `-mfma` and
`-ffp-contract=off`, so no fused multiply-add may appear), bit for bit against Lean's loops (`n` above the floor
of the maps, so that the JIT runs them). -/
def caseSpecials : IO Unit := do
  let n := 5000
  for s in [0:specialBits64.size] do
    let x : Float^[n] := specials64 0
    let y : Float^[n] := specials64 s
    let x32 : Float32^[n] := specials32 0
    let y32 : Float32^[n] := specials32 s
    let sq64 : Float^[n] := Tensor.ofFn fun i => x[i] * x[i] + x[i]
    let sq32 : Float32^[n] := Tensor.ofFn fun i => x32[i] * x32[i] + x32[i]
    same s!"specials ofFnK 64 ({s})" (bits64 (sqG x)) (bits64 sq64)
    same s!"specials ofFnK 32 ({s})" (bits32 (sqG x32)) (bits32 sq32)
    same s!"specials map 64 ({s})" (bits64 (mapG x)) (bits64 sq64)
    same s!"specials map 32 ({s})" (bits32 (mapG x32)) (bits32 sq32)
    same s!"specials zip 64 ({s})" (bits64 (zipG x y)) (bits64 (Tensor.ofFn fun i => x[i] * y[i] + x[i] : Float^[n]))
    same s!"specials zip 32 ({s})" (bits32 (zipG x32 y32))
      (bits32 (Tensor.ofFn fun i => x32[i] * y32[i] + x32[i] : Float32^[n]))
  IO.println s!"jit generic: the special values, {specialBits64.size} shifts: the bits of the loops"

/-- `powG` by the JIT at both scalars (two compilations), bit for bit against Lean's loops of `Float.pow` and
`Float32.pow`: on ordinary values, on the special values, and at `Float32` on 4096 consecutive floats around
`0x1.ff66f2p+1` (bits `0x407fb379`), where `powf (x, 5)` and `pow` in double rounded to `float` differ. -/
def casePow : IO Unit := do
  let base ← counts
  let n := 5000
  let ref64 (x : Float^[n]) : Float^[n] := Tensor.ofFn fun i => Float.pow x[i] 5 + x[i] * x[i]
  let ref32 (x : Float32^[n]) : Float32^[n] := Tensor.ofFn fun i => Float32.pow x[i] 5 + x[i] * x[i]
  for (what, x) in [("values", (vecF 1 : Float^[n])), ("specials", specials64 0)] do
    same s!"pow 64, {what}" (bits64 (powG x)) (bits64 (ref64 x))
  let near : Float32^[n] := Tensor.ofFn fun i => Float32.ofBits (0x407fb379 - 2048 + (i.val % 4096).toUInt32)
  for (what, x) in [("values", (vecF32 1 : Float32^[n])), ("specials", specials32 0), ("near 0x407fb379", near)] do
    same s!"pow 32, {what}" (bits32 (powG x)) (bits32 (ref32 x))
  -- not vacuous: on `near` a `pow` in double gives other bits
  let dbl : Float32^[n] := Tensor.ofFn fun i => (Float.pow near[i].toFloat 5).toFloat32 + near[i] * near[i]
  if bits32 dbl == bits32 (ref32 near) then
    throw <| IO.userError "jit generic: powf and pow in double agree near 0x407fb379: the case tests nothing"
  let (c, _) ← since base
  IO.println s!"jit generic: powers, compiled {c}"
  unless c == 2 do throw <| IO.userError s!"jit generic: powers compiled {c}, expected 2"

/-- At `Float64` and `Float32`, bit for bit against the concrete launches; the kernels compiled. -/
def caseGeneric : IO Unit := do
  let base ← counts
  -- above the floor `KernelOps.loopBelow` of the maps, so that they launch
  let n := 5000
  let x : Float^[n] := vecF 1
  let y : Float^[n] := vecF 2
  let x32 : Float32^[n] := vecF32 1
  let y32 : Float32^[n] := vecF32 2
  let sq64 : Float^[n] := Tensor.ofFn fun i => x[i] * x[i] + x[i]
  let sq32 : Float32^[n] := Tensor.ofFn fun i => x32[i] * x32[i] + x32[i]
  same "ofFnK generic 64" (bits64 (sqG x)) (bits64 sq64)
  same "ofFnK generic 32" (bits32 (sqG x32)) (bits32 sq32)
  same "ofFnK annotated 64" (bits64 (sqA x)) (bits64 sq64)
  same "ofFnK annotated 32" (bits32 (sqA x32)) (bits32 sq32)
  same "map generic 64" (bits64 (mapG x)) (bits64 sq64)
  same "map generic 32" (bits32 (mapG x32)) (bits32 sq32)
  same "zip generic 64" (bits64 (zipG x y)) (bits64 (Tensor.ofFn fun i => x[i] * y[i] + x[i] : Float^[n]))
  same "zip generic 32" (bits32 (zipG x32 y32)) (bits32 (Tensor.ofFn fun i => x32[i] * y32[i] + x32[i] : Float32^[n]))
  same "union generic 64" (bits64 (unionG x y)) (bits64 (Tensor.ofFn fun i => ROps.min x[i] y[i] : Float^[n]))
  same "union generic 32" (bits32 (unionG x32 y32)) (bits32 (Tensor.ofFn fun i => ROps.min x32[i] y32[i] : Float32^[n]))
  same "run generic 64" (bits64 (runG x)) (bits64 (Tensor.ofFn fun i => x[i] * x[i] + x[i] / 3.0 : Float^[n]))
  let (c, l) ← since base
  IO.println s!"jit generic: compiled {c}, loaded {l}"
  -- sqG at Float32 (sqA has the text of sqG: at Float64 the kernel compiled with this module, at Float32 the body of the
  -- table; mapG has that text too, so it shares both), the zip at both, the union at both, the kernel of the user at Float64
  unless c == 6 do throw <| IO.userError s!"jit generic: compiled {c}, expected 6"
  -- the length of the loop is a parameter of the launch: one kernel, compiled with this module
  let x1 : Float^[64] := vecF 3
  let base ← counts
  same "fold d=2" (bits64 (foldD 2 x1)) (bits64 (foldRef 2 x1))
  same "fold d=3" (bits64 (foldD 3 x1)) (bits64 (foldRef 3 x1))
  same "fold d=4" (bits64 (foldD 4 x1)) (bits64 (foldRef 4 x1))
  same "fold d=5" (bits64 (foldD 5 x1)) (bits64 (foldRef 5 x1))
  let (c, _) ← since base
  IO.println s!"jit generic: d = 2, 3, 4, 5 at Float64 compiled {c}"
  unless c == 0 do throw <| IO.userError s!"jit generic: d = 2, 3, 4, 5 compiled {c}, expected 0"
  let y1 : Float32^[64] := vecF32 3
  same "fold d=2 32" (bits32 (foldD 2 y1)) (bits32 (foldRef32 2 y1))
  same "fold d=4 32" (bits32 (foldD 4 y1)) (bits32 (foldRef32 4 y1))
  caseSpecials
  casePow

/-- **The group**: `caseGeneric` in a child process with a fresh cache. -/
def run : IO Unit := do
  let base ← IO.FS.createTempDir
  try
    discard <| JitCore.runCase "generic" (base / "a")
  finally
    IO.FS.removeDirAll base

end NumLean.Tests.KernelLang.Host.JitGeneric
