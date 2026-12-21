/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean

/-!
# The host JIT: what a user cannot do

Elaboration-time checks (no group to run) of the attack list of the host JIT (`docs/design/host-jit.md`):

* **the certificate of a host scalar cannot be made**: `HostScalar.Seal R Rs p bits ops arr flat` has no constructor;
  the certificates of NumLean (`hostCert64`, `hostCert32`) are of one scalar, one storage, one precision and
  NumLean's instances each, so they certify no other (`Float64` at binary32, `Float32` as `Float64`);
* **a model whose operations are not NumLean's cannot carry it** (the probe of the review,
  `review-jit-platform.md`: an `ROps Float` whose `mul` adds, with the certificate `some hostScalar64`): refused at
  every reader of the certificate, the class `HasHostScalar`, the launches `launchWith` and `launchNewWith`, `kernelCompiled`, and
  likewise for `ArrayType`, `HasDefaultFlatRepr` (an `ArrayType` is lawful, `get_eq`, so one that reads other values
  cannot be written; the index is the binding all the same); and at run time (the group
  `KernelLang.Host.JitAttacks.run`) such a model without the certificate computes the logical value through the
  launches of the host, the generic call sites of `@[jit_precompile]`, a concrete `Tensor.ofFnK` and `Tensor.map`;
* **a prepared kernel holds the cell of its kernel** (`Prepared.cell_eq`), and the `extern`s that put a code
  address or a value of any type somewhere (`Cell.set`, `Jit.add`, `Jit.resolve`, `memoForImpl`,
  `memoName`) are `unsafe`, and so is the reader of a name (`Kernel.memoNameOf`), which depends on what ran before;
* **a safe declaration cannot register an address** for the text of a kernel (`registerDigest`, `register`), nor use what
  `kernel_precompile` generates;
* **a certificate from `Classical.choice`** (the type is `Nonempty`) is noncomputable: no compiled code can hold it,
  so no instance that runs can carry it;
* **`@[jit_precompile …]`** names only the host scalars (what it compiles, and its messages: `JitPrecompile.lean`);
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitAttacks

open NumLean NumLean.Tensor NumLean.KernelLang

/-! ### A term that elaboration refuses -/

open Lean Elab Command Term in
/-- `#refuse_term "s" t`: the elaboration of `t` (errors raised, not recovered) fails with a message that mentions
one of the `|`-separated words of `s` (any message when `s` is empty); an error when it succeeds. -/
elab "#refuse_term " s:str t:term : command => do
  let r ← liftTermElabM do
    try
      let e ← withoutErrToSorry <| Term.elabTermAndSynthesize t none
      let e ← instantiateMVars e
      Meta.check e
      if e.hasSyntheticSorry then return some "sorry" else return none
    catch ex => return some (← ex.toMessageData.toString)
  match r with
  | none => throwError "#refuse_term: the term was accepted"
  | some msg =>
    unless s.getString.isEmpty || (s.getString.splitOn "|").any (fun a => (msg.splitOn a).length > 1) do
      throwError "#refuse_term: refused, but the message does not mention `{s.getString}`:\n{msg}"
    logInfo m!"refused"

/-! ### The certificate -/

/-- info: refused -/
#guard_msgs in
#refuse_term "Seal" (hostCert64 : HostScalar.Seal Float64 (Buffer Float64) .f32 hostBits64 inferInstance inferInstance inferInstance)

/-- info: refused -/
#guard_msgs in
-- a certificate is of one reading of the bits of the scalar
#refuse_term "Seal" (hostCert64 : HostScalar.Seal Float64 (Buffer Float64) .f64 (fun _ => 0) inferInstance inferInstance inferInstance)

/-- info: refused -/
#guard_msgs in
#refuse_term "HostScalar" (hostScalar64 : HostScalar Float32 (Buffer Float32))

/--
error: `Classical.choice` not supported by code generator; consider marking definition as `noncomputable`
-/
#guard_msgs in
def forged : HostScalar Float64 (Buffer Float64) := ⟨.f64, fun _ => 0, Classical.choice inferInstance⟩

/-! ### A model whose operations are not NumLean's cannot carry the certificate

The probe of the review (`review-jit-platform.md`, must-fix 1): `ROps Float` with `mul := (· + ·)`, NumLean's
`Buffer` storage, and the certificate of `Float64`. Before the certificate was indexed by the instances, the host's
`KernelOps` ran the C of `x * x` (`9.0` at `3.0`) where the logic says `x + x` (`6.0`). Every reader of the
certificate is refused. -/

/-- An `ROps Float` whose `mul` adds: not NumLean's. -/
@[instance_reducible] def weirdROps : ROps Float := { (inferInstance : ROps Float) with mul := fun a b => a + b }

section Weird
attribute [local instance 100000] weirdROps

/-- info: refused -/
#guard_msgs in
#refuse_term "HostScalar|instROpsFloat64|instArrayTypeBuffer" (hostScalar64 : HostScalar Float (Buffer Float))

-- The class that carries it to generic code.
/-- info: refused -/
#guard_msgs in
#refuse_term "HostScalar|instROpsFloat64|instArrayTypeBuffer" (⟨some hostScalar64⟩ : HasHostScalar Float (Buffer Float))

-- The instance of `Float64` is not found at these operations.
/-- info: refused -/
#guard_msgs in
#refuse_term "HasHostScalar" (inferInstance : HasHostScalar Float (Buffer Float))

-- The launches at a certificate.
/-- info: refused -/
#guard_msgs in
#refuse_term "HostScalar|instROpsFloat64|instArrayTypeBuffer" (KernelLang.Host.Jit.launchWith (R := Float) (Rs := Buffer Float)
  (Rt := fun s => SmallTensor Float s) (some hostScalar64))

/-- info: refused -/
#guard_msgs in
#refuse_term "HostScalar|instROpsFloat64|instArrayTypeBuffer" (KernelLang.Host.Jit.launchNewWith (R := Float) (Rs := Buffer Float)
  (Rt := fun s => SmallTensor Float s) (some hostScalar64))

-- Whether the JIT serves a kernel.
/-- info: refused -/
#guard_msgs in
#refuse_term "HostScalar|instROpsFloat64|instArrayTypeBuffer" (KernelLang.Host.Jit.kernelCompiled (R := Float) (Rs := Buffer Float) hostScalar64)

end Weird

/-! ### The cell of a prepared kernel, and the `unsafe` externs -/

/-- info: refused -/
#guard_msgs in
#refuse_term "" (fun (k1 k2 : KernelLang.Kernel) =>
  ({ KernelLang.Host.Jit.Prepared.ofKernel k2 "x" with cell := (KernelLang.Host.Jit.Prepared.ofKernel k1 "x").cell } :
    KernelLang.Host.Jit.Prepared k2))

/--
error: (kernel) invalid declaration, it uses unsafe declaration 'NumLean.KernelLang.Host.Jit.add'
-/
#guard_msgs in
def addBody : BaseIO Unit := KernelLang.Host.Jit.add "a key" "a text" 1

/--
error: (kernel) invalid declaration, it uses unsafe declaration 'NumLean.KernelLang.Host.Jit.Cell.set'
-/
#guard_msgs in
def setCell (c : KernelLang.Host.Jit.Cell) : BaseIO Unit := c.set 0 1

/--
error: (kernel) invalid declaration, it uses unsafe declaration 'NumLean.KernelLang.Host.Jit.resolve'
-/
#guard_msgs in
def resolveOther : IO USize := KernelLang.Host.Jit.resolve "x" .f64 "" "a text"

/--
error: (kernel) invalid declaration, it uses unsafe declaration 'NumLean.KernelLang.memoForImpl'
-/
#guard_msgs in
def memoOther (k : KernelLang.Kernel) : Nat := KernelLang.memoForImpl k 0 fun _ => 1

/--
error: (kernel) invalid declaration, it uses unsafe declaration 'NumLean.KernelLang.memoName'
-/
#guard_msgs in
def nameOther (k : KernelLang.Kernel) : KernelLang.Kernel := KernelLang.memoName k "x"

-- the name depends on what ran before: a safe constant that read it would have two values
/--
error: (kernel) invalid declaration, it uses unsafe declaration 'NumLean.KernelLang.Kernel.memoNameOf'
-/
#guard_msgs in
def readName (k : KernelLang.Kernel) : String := k.memoNameOf

/-! ### The registration (`Host/Jit/Register.lean`)

The attack of review 2: an address under the digest of the text of a kernel that is not its code would run in every launch of the
kernel, and no axiom would show it. So neither the function that registers, nor what `kernel_precompile` generates, can be
used by a safe declaration. -/

/--
error: (kernel) invalid declaration, it uses unsafe declaration 'NumLean.KernelLang.Host.Jit.registerDigest'
-/
#guard_msgs in
def registerOther : UInt8 := KernelLang.Host.Jit.registerDigest "a key" "" 4096

/--
error: (kernel) invalid declaration, it uses unsafe declaration 'NumLean.KernelLang.Host.Jit.register'
-/
#guard_msgs in
def registerKey : BaseIO Unit := KernelLang.Host.Jit.register "a key" 4096

-- a kernel that the library does not register (`Kernel/Host/Precompiled.lean` has the ranks `0` to `6`)
kernel_precompile KernelLang.updN .mul 7 at Float64

open Lean Elab Command in
/-- The declarations that `kernel_precompile` added to this module, and whether each that takes or has an address is
`unsafe`. -/
def generated : CommandElabM (List Name) := do
  let env ← getEnv
  let mut out := []
  for (n, ci) in env.constants.map₂.toList do
    if (n.toString.splitOn "jitEntry_").length > 1 && !n.isInternal then
      unless ci.isUnsafe do throwError "`{n}`, generated by `kernel_precompile`, is safe"
      out := n :: out
  return out

run_cmd do
  let names ← generated
  unless names.length ≥ 6 do throwError "`kernel_precompile` generated {names}"
  let some r := names.find? (·.getString! == "registered") | throwError "no registration among {names}"
  let some a := names.find? (·.getString! == "addr") | throwError "no address among {names}"
  -- a safe declaration that uses one of them is refused by the kernel of Lean
  for (n, ty, e) in [(`useRegistered, Lean.mkConst ``UInt8, Lean.mkConst r),
      (`useAddr, Lean.mkConst ``USize, Lean.mkApp (Lean.mkConst a) (Lean.mkConst ``Unit.unit))] do
    let d := Lean.Declaration.defnDecl (Lean.mkDefinitionValEx n [] ty e .opaque .safe [n])
    let refused := match (← Lean.getEnv).toKernelEnv.addDecl (← Lean.getOptions) d with
      | .ok _ => false
      | .error _ => true
    unless refused do throwError "a safe declaration uses `{e}`"

/-! ### The attribute -/

variable {R Rs : Type} [RealModelOps R Rs]

/--
error: `@[jit_precompile]`: the host scalars are `Float32` and `Float64`, not `UInt8` (another attribute goes before `jit_precompile`)
-/
#guard_msgs in
@[jit_precompile UInt8]
def wrongScalar {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] + x[i]

/-! ### At run time: the logical value

A model whose `mul` adds (`weirdModel`, without the certificate, the only one safe code can make) runs the paths of
the host that read the certificate and gets the value of the logic, `3 + 3`: the launch through the host's
`KernelOps` (a generic `Tensor.ofFnK` without the attribute), a generic call site of `@[jit_precompile]`, and a
generic `Tensor.map` (above the floor of the maps, where the model without the certificate runs the Lean loop). The same functions at NumLean's instances give `3 * 3`, by the
compiled code. A concrete `Tensor.ofFnK` in a context whose `ROps Float` is that one is refused
(`sqConcreteW`), and so is a concrete `Tensor.map`: the kernel would multiply where the function adds (`sqMapW`). -/

section Generic

variable {R Rs : Type} [RealModelOps R Rs]

set_option linter.numlean.jitSites false in
/-- `x * x`, a generic `Tensor.ofFnK` without the attribute: the launch through the host's `KernelOps`. -/
def sqPlain {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] * x[i]

/-- `x * x`, a generic `Tensor.ofFnK` precompiled at the host scalars. -/
@[jit_precompile Float64, Float32]
def sqAnnotated {n : Nat} (x : R^[n]) : R^[n] := Tensor.ofFnK fun i => x[i] * x[i]

/-- `x * x`, a generic `Tensor.map`. -/
def sqMapG {n : Nat} (x : R^[n]) : R^[n] := x.map fun v => v * v

end Generic

section WeirdRun
attribute [local instance 100000] weirdROps

/-- The model of the review's probe without the certificate (`HasHostScalar` with its default, `none`), and the host's backend of it. -/
@[instance_reducible] def weirdModel : RealModelOps Float (Buffer Float) where
  toTensorRingOps := @instTensorRingOpsOfArrayType _ _ _ _ weirdROps.toRCOps.toRingOps _
  toHasHostScalar := {}
  toAxpy := inferInstance
  SmallRep := fun s => SmallTensor Float s
  toSmallTensorOps := inferInstance
  toKernelOps :=
    letI : HasHostScalar Float (Buffer Float) := {}
    Host.Jit.instKernelOpsHost

-- A concrete `Tensor.ofFnK` with the `ROps Float` whose `mul` adds: `x[i] * x[i]` is the product of `Float`, the kernel computes
-- with `mul`, so the proof that they are equal is refused.
/-- error: (kernel) application type mismatch -/
#guard_msgs (substring := true) in
def sqConcreteW {n : Nat} (x : Float^[n]) : Float^[n] := Tensor.ofFnK fun i => x[i] * x[i]

-- The same of a concrete `Tensor.map`.
/-- error: (kernel) application type mismatch -/
#guard_msgs (substring := true) in
def sqMapW {n : Nat} (x : Float^[n]) : Float^[n] := x.map fun v => v * v

end WeirdRun

/-- A concrete `Tensor.ofFnK` at NumLean's instances. -/
def sqConcrete {n : Nat} (x : Float^[n]) : Float^[n] := Tensor.ofFnK fun i => x[i] * x[i]

/-- A concrete `Tensor.map` at NumLean's instances. -/
def sqMap {n : Nat} (x : Float^[n]) : Float^[n] := x.map fun v => v * v

/-- Fails unless `v` is `want`. -/
def expect (what : String) (v want : Float) : IO Unit := do
  IO.println s!"jit attacks: {what}: {v}"
  unless v == want do throw <| IO.userError s!"jit attacks: {what} is {v}, the logic says {want}"

/-- **The group**: each path at the weird model gives the logical `6`, at NumLean's instances `9`. -/
def run : IO Unit := do
  let x : Float^[5000] := Tensor.replicate 3.0
  let e0 (y : Float^[5000]) : Float := y[(0 : Fin 5000)]
  -- the weird model: the logic is `3 + 3`
  expect "host KernelOps, weird model" (e0 (@sqPlain Float (Buffer Float) weirdModel 5000 x)) 6.0
  expect "jit_precompile site, weird model" (e0 (@sqAnnotated Float (Buffer Float) weirdModel 5000 x)) 6.0
  expect "generic map, weird model" (e0 (@sqMapG Float (Buffer Float) weirdModel 5000 x)) 6.0
  -- NumLean's instances: `3 * 3`, by the compiled code
  expect "host KernelOps, Float" (e0 (sqPlain x)) 9.0
  expect "jit_precompile site, Float" (e0 (sqAnnotated x)) 9.0
  expect "concrete ofFnK, Float" (e0 (sqConcrete x)) 9.0
  expect "concrete map, Float" (e0 (sqMap x)) 9.0
  expect "generic map, Float" (e0 (sqMapG x)) 9.0

end NumLean.Tests.KernelLang.Host.JitAttacks
