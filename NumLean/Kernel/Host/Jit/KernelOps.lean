/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Host.Jit.Launch

/-!
# The host as a backend of code generic in the scalar

`instKernelOpsHost`: the instance of `KernelOps R` for a scalar with `HasHostScalar R Rs`. It is the backend of the models of
`Float32`, `Float64` and `ℝ` (`RealModelOps.toKernelOps`, `Kernel/Host/Model.lean`), so code generic in the model that launches kernels
(`Tensor.ofFnK`, `ElemKernel.run`, `Kernel.run`, the operations of `Kernel/Ops/`) runs on it there, and on the backend of a device
at a device scalar.

**Logically it is the interpreter** (`instKernelOpsDefault`): its launches are those of the default instance by
definition, so a statement about generic code is the same at every scalar, and no logical definition of a launch
mentions the certificate of a host scalar.

**Its compiled code** (`launchImpl` and the others, which `@[csimp]` puts in the place of the launches) reads the host
scalar of the dictionary (`HasHostScalar.hostScalar`) and is `Host.Jit.launchWith`, `launchNewWith` at it: at `Float32`
and `Float64` the entry and the body of the kernel, registered by a module or compiled at run time, for any number of
outputs, each fresh or the storage of an input; the interpreter at another scalar (`ℝ`, a scalar of a user), for a
launch that the test refuses, and without compiled code (`NUMLEAN_JIT=off`, no C compiler). `launchPre` and
`launchNewPre` hand over the proof of the preconditions, so a kernel that calls a primitive with one (`floorIn`) runs
its compiled code there, and the interpreter in `launch` and `launchNew`. `launchOperands` is `Host.Jit.launchOperandsWith`, whose
definition takes the host scalar for the compiled code only: its value is that of the interpreter (its type says so).

**A launch is one call in the code that launches**: `launchImpl` and the others are neither inlined nor specialised. Inlined, each
module that launches at a concrete scalar has a copy of the launch and of the interpreter, specialised to its scalar, and generic code
that launches many kernels one copy more of the launch per kernel (`Tests/Kernel/Host/LaunchCode.lean`). The call reads the
dictionaries of the scalar at run time, the prices of which are in `docs/performance/host.md`. The launch on operands
(`launchOperandsWith`), whose callers are loops over small tensors, stays inlined (`Tests/Kernel/Host/CallerIR.lean`).

The instance applies to every scalar with a `HasHostScalar`, so it has the priority `100`: below the instances of a backend (default
priority) and the backend of a model (`500`), above the interpreter (`low`, declared before it). It is imported by the root `NumLean` and not by the modules of the host's own tensor algebra
(`Kernel/Host/Auto.lean`), whose code at the concrete scalars is unchanged.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Jit

open NumLean NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- **The launch of the host**: the launch of the interpreter. Its compiled code is `launchImpl`. (The instance of
`HasHostScalar` is an argument for the compiled code; the definition does not mention it.) -/
def launch [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds) : Outs R (OutDecl.sizes ins ds) :=
  dfltLaunch k params ins gdims ds inits h hs

/-- **The launch of the host with a proof of the preconditions**: the launch of the interpreter. Its compiled code is
`launchPreImpl`. -/
def launchPre [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds)
    (_hp : k.CallsPre params (Ins.views k.sig.bufs ins) gdims) : Outs R (OutDecl.sizes ins ds) :=
  dfltLaunch k params ins gdims ds inits h hs

/-- The compiled code of `launch`: `launchWith` at the host scalar of the dictionary. -/
@[noinline, nospecialize] def launchImpl [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds) : Outs R (OutDecl.sizes ins ds) :=
  launchWith (HasHostScalar.hostScalar (R := R)) k params ins gdims ds inits h hs false nofun

/-- The compiled code of `launchPre`, with the proof. -/
@[noinline, nospecialize] def launchPreImpl [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds)
    (hp : k.CallsPre params (Ins.views k.sig.bufs ins) gdims) : Outs R (OutDecl.sizes ins ds) :=
  launchWith (HasHostScalar.hostScalar (R := R)) k params ins gdims ds inits h hs true fun _ => hp

/-- **The launch into fresh outputs of the host**: that of the interpreter. Its compiled code is `launchNewImpl`. -/
def launchNew [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) (covered : Bool)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms) : Outs R ms :=
  dfltLaunchNew k params ins gdims ms covered h hc

/-- **The launch into fresh outputs of the host with a proof of the preconditions**: that of the interpreter. Its
compiled code is `launchNewPreImpl`. -/
def launchNewPre [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) (covered : Bool)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms)
    (_hp : k.CallsPre params (Ins.views k.sig.bufs ins) gdims) : Outs R ms :=
  dfltLaunchNew k params ins gdims ms covered h hc

/-- The compiled code of `launchNew`: `launchNewWith` at the host scalar of the dictionary. -/
@[noinline, nospecialize] def launchNewImpl [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) (covered : Bool)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms) : Outs R ms :=
  launchNewWith (HasHostScalar.hostScalar (R := R)) k params ins gdims ms covered h hc false nofun

/-- The compiled code of `launchNewPre`, with the proof. -/
@[noinline, nospecialize] def launchNewPreImpl [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) (covered : Bool)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms)
    (hp : k.CallsPre params (Ins.views k.sig.bufs ins) gdims) : Outs R ms :=
  launchNewWith (HasHostScalar.hostScalar (R := R)) k params ins gdims ms covered h hc true fun _ => hp

/-- **The compiled code of the launch of the host is the launch** (`@[csimp]`). -/
@[csimp] theorem Lemmas.launch_eq_impl : @launch = @launchImpl := rfl

/-- The compiled code of `launchPre` is `launchPre` (`@[csimp]`). -/
@[csimp] theorem Lemmas.launchPre_eq_impl : @launchPre = @launchPreImpl := rfl

/-- The compiled code of `launchNew` is `launchNew` (`@[csimp]`). -/
@[csimp] theorem Lemmas.launchNew_eq_impl : @launchNew = @launchNewImpl := rfl

/-- The compiled code of `launchNewPre` is `launchNewPre` (`@[csimp]`). -/
@[csimp] theorem Lemmas.launchNewPre_eq_impl : @launchNewPre = @launchNewPreImpl := rfl

/-- Below this many entries the host runs the Lean loop of an element-wise operation (`KernelOps.loopOr`). A launch costs
about 150 to 400 ns before its first entry. The numbers are in `docs/performance/host.md`, "Element-wise maps as launches":

* `entries`: the loop costs about 1 ns per entry of a short function, and the launch overtakes it between 256 and 500;
* `sum`: the launch never overtakes a loop that is specialised to its function, and costs about 0.15 µs (a fifth) more at 400
  entries. It is taken from there on all the same, for code generic in the scalar that is not specialised: at 399 entries its
  loop takes 40 µs, at 400 its launch 0.8 µs;
* `max`: the loop costs about 8 ns per entry, and the launch overtakes it at about 50.

One number cannot suit both kinds of code, and the backend does not see which one calls it. The floors are those of a specialised
loop. A loop that is not specialised costs 100 to 150 ns per entry, reads and writes through the dictionary included, and the
launch overtakes it at 2 or 3 entries. -/
@[inline] def loopFloor : LoopKind → Nat
  | .entries => 400
  | .sum => 400
  | .max => 128

/-- **The host as the backend of generic code** (see the module documentation): logically the interpreter
(`instKernelOpsDefault`), its compiled code compiled kernels at a host scalar. -/
instance (priority := 100) instKernelOpsHost [HasHostScalar R Rs] : KernelOps R where
  launch := launch
  launch_eq k params ins gdims ds inits h hs :=
    KernelOps.launch_eq (self := instKernelOpsDefault) k params ins gdims ds inits h hs
  launchNew := launchNew
  launchNew_eq k params ins gdims ms covered h hc :=
    KernelOps.launchNew_eq (self := instKernelOpsDefault) k params ins gdims ms covered h hc
  launchPre k params ins gdims ds inits h hs hp := ⟨launchPre k params ins gdims ds inits h hs hp,
    KernelOps.launch_eq (self := instKernelOpsDefault) k params ins gdims ds inits h hs⟩
  launchNewPre k params ins gdims ms covered h hc hp := ⟨launchNewPre k params ins gdims ms covered h hc hp,
    KernelOps.launchNew_eq (self := instKernelOpsDefault) k params ins gdims ms covered h hc⟩
  launchOperands := launchOperandsWith HasHostScalar.hostScalar
  hostScalar := HasHostScalar.hostScalar
  loopBelow := loopFloor
  compiled k := match HasHostScalar.hostScalar (R := R) with
    | some hs => kernelCompiled hs k
    | none => Trunc.mk .no

end NumLean.KernelLang.Host.Jit
