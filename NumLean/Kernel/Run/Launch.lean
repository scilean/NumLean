/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Mathlib.Data.Quot
public import NumLean.Kernel.Run.Independent
public import NumLean.Kernel.Run.JitUnfold
public import NumLean.Kernel.Run.Operands
public meta import NumLean.Kernel.Run.JitUnfold
public import NumLean.Kernel.Run.Semantics
public import NumLean.Storage.HostScalar

/-!
# Launches of a kernel on tensors, and the class `KernelOps` of a backend

`Kernel.run k params ins gdims init h` runs a grid of `gdims` work-groups of the kernel on NumLean tensors: the
output starts as `init` and receives the stores of all work items to the first output buffer of the kernel. An
output is the flat storage of a tensor: a buffer of reals, into which a store of a small array is the stores of
its components.

* `Kernel.evalTensorAt`, `Kernel.evalAll`: the reference, the stores in the sequential order of the semantics
  (`Kernel.evalTensor` is the output `0`). This is what a launch means.
* `Outs`, `OutDecl`, `Kernel.InPlaceAll`: the outputs of a launch, each a tensor of its own or declared to be
  the storage of an input buffer, and the in-place proposition for the declared ones.
* The class `KernelOps R`: the two launches a backend implements, `launch` (every output stored as declared) and
  `launchNew` (into fresh outputs, with or without the proof `Kernel.Covers`), each with the law that it
  computes the reference. The instance here is the interpreter `instKernelOpsDefault`; who else implements it is
  said at the class.
* `KernelOps.launchOperands`: a launch on one axis whose numbers and tensors are arguments (`Run/Operands.lean`), by default
  `launch`; `Kernel.operandsVia` is that default over any launch.
* The launches, definitions over the class: `Kernel.run` (one output, from `init`), `Kernel.runNew` (one fresh
  output: logically `run` from zeros), `Kernel.runNewCovered` (fresh, with the proof that every position is
  stored, so a backend never fills it), `Kernel.runInPlace` (the output is the storage of an input buffer),
  `Kernel.runInPlaceArr` (the same for a buffer of small arrays), and `Kernel.runAll`, `Kernel.runAllNew`,
  `Kernel.runAllInPlace` for every output.
* `Kernel.built spec K h`: the kernel `spec` launched as the object `K` built once (a constant or a table
  entry).

The propositions the launches demand (`Kernel.Independent`, `Kernel.InPlace`, …) are in `Run/Independent.lean`.
The theorems are in `Run/LaunchLemmas.lean` (the laws of the launches: `Kernel.Lemmas.run_eq`, `runAll_eq`,
`runNew_eq`, …) and `Run/InPlaceLemmas.lean` (`runInPlace_eq`, `runAllInPlace_eq`, `runInPlaceArr_eq`). Proof
obligations kept here: `Kernel.Lemmas.built_eq_impl` (the `@[csimp]` equation of `Kernel.built`),
`OutDecl.Lemmas.sizes_map_fresh`, `Kernel.Lemmas.inPlaceAll_fresh` (`Kernel.runAll`),
`Kernel.Lemmas.covers_single` (`Kernel.runNewCovered`).
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

section Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- The elements of a tensor by position (zero beyond its length). -/
def initFn {m : Nat} (init : Tensor R (Fin m)) : Nat → R := fun j => if h : j < m then init[(⟨j, h⟩ : Fin m)] else 0

/-- The reference for the output number `j`: that output after the stores of the launch to it in the
sequential order, from its contents `init`. -/
@[nospecialize] def Kernel.evalTensorAt (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (j : Nat) {m : Nat} (init : Tensor R (Fin m)) : Tensor R (Fin m) :=
  let a := Stores.runArray (k.outStores params (Ins.views k.sig.bufs ins) gdims j)
    (Array.ofFn fun i : Fin m => init[i])
  Tensor.ofFn fun i : Fin m => a.getD i.val init[i]

/-- The reference: the output number `0` after the stores of the launch in the sequential order, from
`init`. -/
def Kernel.evalTensor (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m)) : Tensor R (Fin m) :=
  k.evalTensorAt params ins gdims 0 init

/-- The tensors of the outputs of a launch: one tensor of reals per output, of `ms[j]` elements for the
output number `j`. -/
@[reducible] def Outs (R : Type) {Rs : Type} [HasDefaultFlatRepr R Rs] [ArrayType Rs R] : List Nat → Type
  | [] => Unit
  | m :: ms => Tensor R (Fin m) × Outs R ms

/-- The tensor of the output number `j`. -/
def Outs.get : {ms : List Nat} → Outs R ms → (j : Fin ms.length) → Tensor R (Fin ms[j.val])
  | _ :: _, (t, _), ⟨0, _⟩ => t
  | _ :: _, (_, ts), ⟨j + 1, h⟩ => Outs.get ts ⟨j, Nat.lt_of_succ_lt_succ h⟩

/-- The outputs of zeros: every output is `Tensor.replicate 0`, one fill each. What a launch into fresh
outputs starts from, logically (`Kernel.runAllNew`). -/
def Outs.zeros : (ms : List Nat) → Outs R ms
  | [] => ()
  | _ :: ms => (Tensor.replicate 0, Outs.zeros ms)

/-- The reference for the outputs `j, j + 1, …`, from their contents. -/
@[nospecialize] def Kernel.evalFrom (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) : (j : Nat) → {ms : List Nat} → Outs R ms → Outs R ms
  | _, [], _ => ()
  | j, _ :: _, (t, ts) => (k.evalTensorAt params ins gdims j t, k.evalFrom params ins gdims (j + 1) ts)

/-- The reference for every output: each output after the stores of the launch to it, from its own contents.
The outputs may have different sizes. -/
@[nospecialize] def Kernel.evalAll (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) {ms : List Nat} (inits : Outs R ms) : Outs R ms :=
  k.evalFrom params ins gdims 0 inits

/-! ### Outputs that are the storage of input buffers -/

/-- Where an output of a launch is stored: in a tensor of its own of `m` scalars (`fresh m`), which the
launch is given with its initial contents; in the storage of the input buffer `v` of reals (`buf v`); or in the
flat storage of the input buffer `v` of small arrays of the shape `s` (`bufArr v`: an output of
`s.numel` scalars per element, the element `i` is the scalars `s.numel * i + c`). The contents of a buffer before
the launch are the initial contents of the output. -/
inductive OutDecl (Γ : List Ty) : Type where
  | fresh (m : Nat) : OutDecl Γ
  | buf (v : Var Γ .real) : OutDecl Γ
  | bufArr {r : Rank} {s : Shape r} (v : Var Γ (.arr s)) : OutDecl Γ

/-- The number of scalars of a declared output. -/
def OutDecl.size {Γ : List Ty} (ins : Ins R Γ) : OutDecl Γ → Nat
  | .fresh m => m
  | .buf v => (ins.get v).size
  | @OutDecl.bufArr _ _ s v => (ins.get v).size * s.numel

/-- The numbers of scalars of the declared outputs. -/
def OutDecl.sizes {Γ : List Ty} (ins : Ins R Γ) : List (OutDecl Γ) → List Nat
  | [] => []
  | d :: ds => d.size ins :: OutDecl.sizes ins ds

/-- The tensors a launch is given for its declared outputs: the initial contents of every output that has a
tensor of its own, in order. An output that is the storage of a buffer has none: its buffer is among the
inputs. -/
@[reducible] def OutDecl.Inits (R : Type) {Rs : Type} [HasDefaultFlatRepr R Rs] [ArrayType Rs R] {Γ : List Ty} :
    List (OutDecl Γ) → Type
  | [] => Unit
  | .fresh m :: ds => Tensor R (Fin m) × OutDecl.Inits R ds
  | .buf _ :: ds => OutDecl.Inits R ds
  | .bufArr _ :: ds => OutDecl.Inits R ds

/-- The initial contents of every declared output: the given tensor, the tensor of the buffer, or the flat
storage of the buffer of small arrays. -/
def OutDecl.outs {Γ : List Ty} (ins : Ins R Γ) :
    (ds : List (OutDecl Γ)) → OutDecl.Inits R ds → Outs R (OutDecl.sizes ins ds)
  | [], _ => ()
  | .fresh _ :: ds, (t, ts) => (t, OutDecl.outs ins ds ts)
  | .buf v :: ds, ts => ((ins.get v).tensor, OutDecl.outs ins ds ts)
  | .bufArr v :: ds, ts => ((ins.get v).flat, OutDecl.outs ins ds ts)

/-- The positions of the input buffers that are the storage of an output. -/
def OutDecl.bufIdxs {Γ : List Ty} : List (OutDecl Γ) → List Nat
  | [] => []
  | .fresh _ :: ds => OutDecl.bufIdxs ds
  | .buf v :: ds => v.idx :: OutDecl.bufIdxs ds
  | .bufArr v :: ds => v.idx :: OutDecl.bufIdxs ds

/-- The launch may store the outputs `o, o + 1, …` as declared: `Kernel.InPlaceAt` for each of them that is the
storage of an input buffer, with the number of scalars of an element of that buffer. -/
def Kernel.InPlaceFrom (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat) :
    (o : Nat) → List (OutDecl k.sig.bufs) → Prop
  | _, [] => True
  | o, .fresh _ :: ds => k.InPlaceFrom params ins gdims (o + 1) ds
  | o, .buf v :: ds =>
    k.InPlaceAt params (Ins.views k.sig.bufs ins) gdims o 1 v.idx (ins.get v).size ∧
      k.InPlaceFrom params ins gdims (o + 1) ds
  | o, @OutDecl.bufArr _ _ s v :: ds =>
    k.InPlaceAt params (Ins.views k.sig.bufs ins) gdims o s.numel v.idx ((ins.get v).size * s.numel) ∧
      k.InPlaceFrom params ins gdims (o + 1) ds

/-- The launch may store its outputs as declared. For every output `o` that is declared to be the storage of
an input buffer `v`, the launch may store that output into that buffer (`Kernel.InPlaceAt`, with the
destinations of the stores to the output `o`); and no buffer is the storage of two outputs. A conjunction over
the outputs: for a list of declarations that is written out it is one `Kernel.InPlaceAt` per buffer, and the
second part is decided (`by decide`); `Kernel.Lemmas.inPlaceAll_iff` states it by the output number. It is the
proposition that `Kernel.runAllInPlace` demands, next to independence for every output. -/
def Kernel.InPlaceAll (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    (ds : List (OutDecl k.sig.bufs)) : Prop :=
  k.InPlaceFrom params ins gdims 0 ds ∧ (OutDecl.bufIdxs ds).Nodup

/-- The initial contents of outputs that all have a tensor of their own, as the tensors given for the
declarations `OutDecl.fresh`. -/
def OutDecl.freshInits {Γ : List Ty} : {ms : List Nat} → Outs R ms → OutDecl.Inits R (ms.map (OutDecl.fresh (Γ := Γ)))
  | [], _ => ()
  | _ :: _, (t, ts) => (t, OutDecl.freshInits ts)

/-- The outputs of the declarations `OutDecl.fresh`, as outputs of their sizes. -/
def OutDecl.ofFresh {Γ : List Ty} (ins : Ins R Γ) :
    {ms : List Nat} → Outs R (OutDecl.sizes ins (ms.map (OutDecl.fresh (Γ := Γ)))) → Outs R ms
  | [], _ => ()
  | _ :: _, (t, ts) => (t, OutDecl.ofFresh ins ts)

/-- Whether a backend has compiled code for a kernel (`KernelOps.compiled`). Not a `Bool`: in the branch where a `Bool` is `true` the
compiler writes that variable for every other `true` of the branch, and the literal `1.5`, which is `OfScientific.ofScientific 15 true 1`,
would be a constant whose value waits for the answer. Such constants are computed when the program starts, and the kernel would be
compiled then. -/
inductive HasCode where
  | no
  | yes
  deriving Inhabited

/-- The Lean loops that a launch competes with (`KernelOps.loopBelow`): a compiled kernel gains differently on each. -/
inductive LoopKind where
  /-- A function of every entry, which a compiled kernel vectorizes. -/
  | entries
  /-- A sum in the order of the entries: neither side can be faster than one addition after the other. -/
  | sum
  /-- A maximum, which a compiled kernel vectorizes and for which the Lean loop calls `ROps.max` at every entry. -/
  | max

/-! ### A launch on operands through a launch on tuples

For the default of `KernelOps.launchOperands`. Proof obligation kept here: `Kernel.Lemmas.evalTensorAt_cast`. -/

/-- The reference from equal contents of equal sizes. -/
theorem Kernel.Lemmas.evalTensorAt_cast (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    {a b : Nat} (h : a = b) (t : R^[a]) (y : R^[b]) (ht : HEq t y) :
    h ▸ k.evalTensorAt params ins gdims 0 t = k.evalTensorAt params ins gdims 0 y := by
  subst h
  cases ht
  rfl

/-- The launch into the first input buffer `y`, through a given launch `L` of a backend: the tensor. -/
@[inline] def Kernel.updateVia (k : Kernel) {ps bs : List Ty} (hp : ps = k.sig.params) (hb : .real :: bs = k.sig.bufs)
    (params : Env R ps) (reads : Ins R bs) (gdims : List Nat) {m : Nat} (y : R^[m])
    (h : k.Independent (params.cast hp) (Ins.views _ (Ins.cast hb (AnyBuf.ofTensor y, reads))) gdims m)
    (hs : k.InPlace (params.cast hp) (Ins.views _ (Ins.cast hb (AnyBuf.ofTensor y, reads))) gdims 0 m)
    (L : (k : Kernel) → (params : Env R k.sig.params) → (ins : Ins R k.sig.bufs) → (gdims : List Nat) →
      (ds : List (OutDecl k.sig.bufs)) → (inits : OutDecl.Inits R ds) →
      (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds)) →
      (hs : k.InPlaceAll params ins gdims ds) →
      { o : Outs R (OutDecl.sizes ins ds) // o = k.evalAll params ins gdims (OutDecl.outs ins ds inits) }) :
    { o : R^[m] // o = k.evalTensorAt (params.cast hp) (Ins.cast hb (AnyBuf.ofTensor y, reads)) gdims 0 y } :=
  let v : Var k.sig.bufs .real := hb ▸ Var.here
  have hv : (Ins.cast hb (AnyBuf.ofTensor y, reads)).get v = AnyBuf.ofTensor y ∧ v.idx = 0 := by
    obtain ⟨⟨ps', bs', os⟩, _⟩ := k
    dsimp only at hb
    subst hb
    exact ⟨rfl, rfl⟩
  have hm : ((Ins.cast hb (AnyBuf.ofTensor y, reads)).get v).size = m := by rw [hv.1]; rfl
  let o := L k (params.cast hp) (Ins.cast hb (AnyBuf.ofTensor y, reads)) gdims [.buf v] ()
    (by show k.Independent _ _ _ ((Ins.cast hb (AnyBuf.ofTensor y, reads)).get v).size; rw [hm]; exact h)
    ⟨⟨by show k.InPlace _ _ _ v.idx ((Ins.cast hb (AnyBuf.ofTensor y, reads)).get v).size; rw [hm, hv.2]; exact hs, trivial⟩,
      List.nodup_singleton _⟩
  ⟨hm ▸ o.1.1, by
    rw [o.2]
    exact Kernel.Lemmas.evalTensorAt_cast k _ _ _ hm _ _ (by rw [hv.1]; rfl)⟩

/-- The launch from the contents `y`, through a given launch `L` of a backend: the tensor. -/
@[inline] def Kernel.freshVia (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) {m : Nat} (y : R^[m]) (h : k.Independent params (Ins.views _ ins) gdims m)
    (L : (k : Kernel) → (params : Env R k.sig.params) → (ins : Ins R k.sig.bufs) → (gdims : List Nat) →
      (ds : List (OutDecl k.sig.bufs)) → (inits : OutDecl.Inits R ds) →
      (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds)) →
      (hs : k.InPlaceAll params ins gdims ds) →
      { o : Outs R (OutDecl.sizes ins ds) // o = k.evalAll params ins gdims (OutDecl.outs ins ds inits) }) :
    { o : R^[m] // o = k.evalTensorAt params ins gdims 0 y } :=
  let o := L k params ins gdims [.fresh m] (y, ()) h ⟨trivial, List.nodup_nil⟩
  ⟨o.1.1, by rw [o.2]; rfl⟩

/-- The launch on operands (`KernelOps.launchOperands`) through a given launch `L` of a backend, with its tuples. -/
def Kernel.operandsVia (k : Kernel) (real : Bool) (N : Nat) (own : Bool) (B : Nat)
    (hp : Operands.params real N = k.sig.params) (hb : Operands.bufs own B = k.sig.bufs) (c : R)
    (i0 i1 i2 i3 i4 i5 i6 i7 : Int) {m n p : Nat} (y : Tensor R (Fin m)) (x : Tensor R (Fin n)) (z : Tensor R (Fin p))
    (axis : Bool) (e : Nat)
    (h : k.Independent (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
      (Ins.views _ (Ins.cast hb (Operands.ins y x z own B))) (Operands.grid axis e) m)
    (hs : own = true → k.InPlace (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
      (Ins.views _ (Ins.cast hb (Operands.ins y x z own B))) (Operands.grid axis e) 0 m)
    (L : (k : Kernel) → (params : Env R k.sig.params) → (ins : Ins R k.sig.bufs) → (gdims : List Nat) →
      (ds : List (OutDecl k.sig.bufs)) → (inits : OutDecl.Inits R ds) →
      (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds)) →
      (hs : k.InPlaceAll params ins gdims ds) →
      { o : Outs R (OutDecl.sizes ins ds) // o = k.evalAll params ins gdims (OutDecl.outs ins ds inits) }) :
    { o : Tensor R (Fin m) // o = k.evalTensorAt
      (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
      (Ins.cast hb (Operands.ins y x z own B)) (Operands.grid axis e) 0 y } :=
  match own, hb, h, hs with
  | true, hb, h, hs => k.updateVia hp hb _ (Operands.insReads x z B) _ y h (hs rfl) L
  | false, _, h, _ => k.freshVia _ _ _ y h L

/-- The launches that a backend implements for the tensors of `R`: `launch` and `launchNew`, each with the law
that it computes the reference (`launch_eq`, `launchNew_eq`). Every launch of a kernel (`Kernel.run`,
`Kernel.runInPlace`, `Kernel.runInPlaceArr`, `Kernel.runAll`, `Kernel.runAllInPlace`, `Kernel.runNew`,
`Kernel.runNewCovered`, `Kernel.runAllNew`) is a definition over these two, and its law is a theorem that holds
in every instance (`Run/LaunchLemmas.lean`, `Run/InPlaceLemmas.lean`).

Who implements the class: the interpreter (`instKernelOpsDefault`, low priority); the host (`instKernelOpsHost`,
`Kernel/Host/Jit/KernelOps.lean`), logically the interpreter, whose compiled code runs compiled kernels at `Float32` and
`Float64`; and a device backend outside this repository. A model carries the backend of its scalar (`RealModelOps.toKernelOps`,
`Kernel/Model.lean`).

* `launch`: one launch that returns every output, each stored as declared (`OutDecl`): in a tensor of its own,
  given with its initial contents, or in the storage of an input buffer (of reals or of small arrays), which a
  work item may also read;
* `launchNew`: one launch into fresh outputs, without initial contents. Logically they start as tensors of
  zeros. With `covered = true` the caller proves that the launch stores to every position of every output
  (`Kernel.Covers`), so that a backend may leave them uninitialised; with `covered = false` a backend fills them
  with zeros unless it can tell by itself that the launch stores everywhere;
* `launchPre`, `launchNewPre`: the two launches with a proof of the launch obligation `Kernel.CallsPre`, for a
  backend whose compiled primitives are trusted only under their preconditions (`Kernel.hasPre`,
  `Machine/CallsPre.lean`): the host and a device run no compiled code for a kernel with `Kernel.hasPre` in `launch` and
  `launchNew`, and run it in these two. By default they are `launch` and `launchNew`;
* `hostScalar`, `loopBelow`, `compiled`: what code above the launches may ask the backend. They have no law; the only logical
  definition that reads them is `KernelOps.loopOr`, whose value does not depend on the answers. -/
class KernelOps (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [ROps R] [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- The launch that returns every output, each stored as declared. -/
  launch (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds) : Outs R (OutDecl.sizes ins ds)
  launch_eq (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds) :
    launch k params ins gdims ds inits h hs = k.evalAll params ins gdims (OutDecl.outs ins ds inits)
  /-- The launch that returns every output, into fresh outputs of `ms[j]` scalars without initial contents. -/
  launchNew (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    (ms : List Nat) (covered : Bool) (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms) : Outs R ms
  launchNew_eq (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    (ms : List Nat) (covered : Bool) (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms) :
    launchNew k params ins gdims ms covered h hc = k.evalAll params ins gdims (Outs.zeros ms)
  /-- `launch` with a proof of `Kernel.CallsPre` (every call of a primitive with a precondition satisfies it):
  a backend whose compiled primitives are trusted only under their preconditions overrides it. By default it is `launch`; the value
  is a subtype, so that the default carries the law of `launch`. -/
  launchPre (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds) (_hp : k.CallsPre params (Ins.views k.sig.bufs ins) gdims) :
    { o : Outs R (OutDecl.sizes ins ds) // o = k.evalAll params ins gdims (OutDecl.outs ins ds inits) } :=
    ⟨launch k params ins gdims ds inits h hs, launch_eq k params ins gdims ds inits h hs⟩
  /-- `launchNew` with a proof of `Kernel.CallsPre`, as `launchPre`; by default `launchNew`. -/
  launchNewPre (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    (ms : List Nat) (covered : Bool) (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms)
    (hc : covered = true → k.Covers params (Ins.views k.sig.bufs ins) gdims ms)
    (_hp : k.CallsPre params (Ins.views k.sig.bufs ins) gdims) :
    { o : Outs R ms // o = k.evalAll params ins gdims (Outs.zeros ms) } :=
    ⟨launchNew k params ins gdims ms covered h hc, launchNew_eq k params ins gdims ms covered h hc⟩
  /-- **The launch on operands**: an update of the tensor `y` by a kernel whose tuples are those of `Run/Operands.lean`, given as
  numbers and tensors; nothing is built for it when the backend can do without. `own`: `y` is the first input buffer of the
  kernel, and its storage is the output; else `y` is the initial contents of the output. By default it is `launch`; the value is
  a subtype, so that the default carries the law of `launch`. -/
  launchOperands (k : Kernel) (real : Bool) (N : Nat) (own : Bool) (B : Nat) (hp : Operands.params real N = k.sig.params)
    (hb : Operands.bufs own B = k.sig.bufs) (c : R) (i0 i1 i2 i3 i4 i5 i6 i7 : Int) {m n p : Nat}
    (y : Tensor R (Fin m)) (x : Tensor R (Fin n)) (z : Tensor R (Fin p)) (axis : Bool) (e : Nat)
    (h : k.Independent (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
      (Ins.views _ (Ins.cast hb (Operands.ins y x z own B))) (Operands.grid axis e) m)
    (hs : own = true → k.InPlace (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
      (Ins.views _ (Ins.cast hb (Operands.ins y x z own B))) (Operands.grid axis e) 0 m) :
    { o : Tensor R (Fin m) // o = k.evalTensorAt
      (Env.cast hp (Operands.env c (Operands.ints i0 i1 i2 i3 i4 i5 i6 i7) real N))
      (Ins.cast hb (Operands.ins y x z own B)) (Operands.grid axis e) 0 y } :=
    k.operandsVia real N own B hp hb c i0 i1 i2 i3 i4 i5 i6 i7 y x z axis e h hs fun k params ins gdims ds inits h hs =>
      ⟨launch k params ins gdims ds inits h hs, launch_eq k params ins gdims ds inits h hs⟩
  /-- The certificate of a host scalar, if this backend is the host. -/
  hostScalar : Option (HostScalar R Rs) := none
  /-- Below this many entries the Lean loop, of the given kind, is faster than the launch (`KernelOps.loopOr`); `0`: never. -/
  loopBelow (loop : LoopKind) : Nat := 0
  /-- Whether a launch of `k` runs compiled code; otherwise the Lean loop of the launch is faster than the launch
  (`KernelOps.loopOr`). The answer may depend on the process (a setting, a C compiler that fails), so it is a `Trunc`: it
  can be used only where it does not matter for the value. -/
  compiled (k : Kernel) : Trunc HasCode := Trunc.mk .yes

/-- Why a launch by the interpreter as a backend (`instKernelOpsDefault`) runs the interpreter (`runSemanticsLarge` adds
the size to a stop). -/
def defaultWhy : Unit → String := fun _ =>
  "there is no backend for this scalar (no instance of `KernelOps` but the default, the interpreter)"

/-- **How the default `KernelOps` names a kernel**, erased (`Kernel → String` is no `Type` an `IO.Ref` holds): none, its
shape (the number of buffers and parameters: one description, and one count, for every kernel of a shape; a program without
the host's JIT only), until the host's JIT puts its own (`Host.Jit.describe`: the name, or the end of the C) here when its module is
initialised (`setKernelLabel`). -/
initialize kernelLabelRef : IO.Ref (Option NonScalar) ← IO.mkRef none

/-- The run-time body of `setKernelLabel`. -/
unsafe def setKernelLabelImpl (f : Kernel → String) : BaseIO Unit := kernelLabelRef.set (some (unsafeCast f))

/-- **Name the kernels of the messages and counts of the default `KernelOps` by `f`** from now on (the host's JIT does). An
action: what it changes is printed and counted, never a value. -/
@[implemented_by setKernelLabelImpl]
opaque setKernelLabel (f : Kernel → String) : BaseIO Unit

/-- The run-time body of `defaultWhat`. -/
unsafe def defaultWhatImpl (k : Kernel) : BaseIO String := do
  let l := match ← kernelLabelRef.get with
    | some f => (unsafeCast f : Kernel → String) k
    | none => s!"with {k.sig.bufs.length} buffers and {k.sig.params.length} parameters"
  return s!"the kernel {l} (the default `KernelOps`)"

/-- **The description of a launch of `k` by the default `KernelOps`** (`interpretedLaunches`, the line under
`NUMLEAN_JIT=warn`, a stop): the kernel as `setKernelLabel` names it. An action, read by `runSemanticsLargeBy`: no value of
the logic depends on it. -/
@[implemented_by defaultWhatImpl]
opaque defaultWhat (k : Kernel) : BaseIO String

/-- Without a backend the kernel is interpreted: the reference itself. A launch of more than `semanticsSmall`
work items stops the program unless `NUMLEAN_ALLOW_SEMANTICS=1` (`runSemanticsLarge`, `Kernel/Run/Semantics.lean`):
the interpreter is slow, and a program that runs it at a large size looks hung. -/
instance (priority := low) instKernelOpsDefault : KernelOps R where
  launch k params ins gdims ds inits _ _ :=
    runSemanticsLargeBy (axesSize gdims * k.groupSize) (defaultWhat k) defaultWhy fun _ =>
      k.evalAll params ins gdims (OutDecl.outs ins ds inits)
  launch_eq _ _ _ _ _ _ _ _ := by simp only [runSemanticsLargeBy]
  launchNew k params ins gdims ms _ _ _ :=
    runSemanticsLargeBy (axesSize gdims * k.groupSize) (defaultWhat k) defaultWhy fun _ =>
      k.evalAll params ins gdims (Outs.zeros ms)
  launchNew_eq _ _ _ _ _ _ _ _ := by simp only [runSemanticsLargeBy]
  compiled _ := Trunc.mk .no

/-- **The Lean loop or the launch**: the one place that chooses. `loop` and `launch` compute the same value (`h`); `n` is
the number of entries (one less for `Tensor.mapMax`, the steps of its fold), `kind` the kind of the loop and `k` the kernel of
the launch. The loop runs below `KernelOps.loopBelow kind` entries, and at every size when the backend has no compiled code for `k` (`KernelOps.compiled`). So an operation that has a Lean loop
runs the interpreter only for a kernel that has code whose launch the test of the host refuses (`docs/design/host-jit.md`). It is the
loop (`KernelOps.Lemmas.loopOr_eq`).

The form is for the compiler (`Tests/IR/MapIR.lean`):

* the test of the size is outermost, so that below it nothing of the launch is built: an operand of the launch would hold a second
  reference to the tensor that the loop updates in place;
* `Quot.lift` and not `Trunc.lift`, which is not inlined. Lean copies a call on constants into the loops that use its value and
  relies on making it a constant afterwards. It cannot once the call is inlined to this branch, and `let s := x.mapSum f` of a
  constant `x` would be computed again for every `i` of `Tensor.ofFn fun i => x[i] / s`;
* the answer is a `HasCode` and not a `Bool` (see there). -/
@[inline] def KernelOps.loopOr (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [ROps R] [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [ops : KernelOps R] {α : Type} (kind : LoopKind) (n : Nat) (k : Kernel) (loop launch : Unit → α)
    (h : loop () = launch ()) : α :=
  if n < ops.loopBelow kind then loop ()
  else Quot.lift (fun c => match c with | .no => loop () | .yes => launch ()) (fun a b _ => by cases a <;> cases b <;> simp [h])
    (ops.compiled k)

/-- `KernelOps.loopOr` is the loop. -/
theorem KernelOps.Lemmas.loopOr_eq (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [ROps R] [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] [ops : KernelOps R] {α : Type} (kind : LoopKind) (n : Nat) (k : Kernel) (loop launch : Unit → α)
    (h : loop () = launch ()) : KernelOps.loopOr R kind n k loop launch h = loop () := by
  unfold KernelOps.loopOr
  split
  · rfl
  induction ops.compiled k using Trunc.ind with
  | _ c =>
    show (match c with | .no => loop () | .yes => launch ()) = loop ()
    cases c
    · rfl
    · exact h.symm

/-! ### A kernel that is built once

Proof obligation kept here: `Kernel.Lemmas.built_eq_impl`, the `@[csimp]` equation of `Kernel.built`. -/

/-- The kernel `spec`, launched as the object `K` that was **built once**. The caller proves that `K` is `spec`
(`rfl` when `K` is a constant or an entry of a table defined as `spec`). Logically it is `spec`, and it is
reducible: its signature is seen to be that of `spec`, and a launch of it is the launch of `spec` by `rfl`, so
nothing changes in a statement or a proof. Its compiled code is `K` (`Kernel.Lemmas.built_eq_impl`), and `spec`
is not computed.

What it is for: a kernel that is the value of a function (`StoreKernel.toKernel`, `ElemKernel.toKernel`, a
member of a family) is a new object at every call. The launches through `KernelOps` rely on `Kernel.built` to
hand the instance the same object every time: the interpreter then does not build the kernel at every launch,
and the host and a device backend can keep what they know about a kernel (its bound, its text, its compiled code) by the
kernel object (`Host.Jit.Prepared.ofKernelKept`). -/
@[reducible] def Kernel.built (spec K : Kernel) (_h : K = spec) : Kernel := spec

/-- The compiled `Kernel.built`: the object given. -/
@[inline] def Kernel.built.impl (_spec K : Kernel) (_h : K = _spec) : Kernel := K

/-- The compiled `Kernel.built` is the object given (`@[csimp]`). -/
@[csimp] theorem Kernel.Lemmas.built_eq_impl : @Kernel.built = @Kernel.built.impl := by
  funext spec K h
  exact h.symm

/-! ### Proof obligations of the launches

`OutDecl.Lemmas.sizes_map_fresh` and `Kernel.Lemmas.inPlaceAll_fresh` (`Kernel.runAll`: outputs that all have a
tensor of their own), `Kernel.Lemmas.covers_single` (`Kernel.runNewCovered`: the one output is covered). -/

omit [ROps R] in
/-- The sizes of the declarations `OutDecl.fresh` are the sizes they declare (needed by `Kernel.runAll`). -/
theorem OutDecl.Lemmas.sizes_map_fresh {Γ : List Ty} (ins : Ins R Γ) :
    ∀ ms : List Nat, OutDecl.sizes ins (ms.map (OutDecl.fresh (Γ := Γ))) = ms
  | [] => rfl
  | m :: ms => congrArg (m :: ·) (OutDecl.Lemmas.sizes_map_fresh ins ms)

/-- Outputs that all have a tensor of their own may be stored as declared (needed by `Kernel.runAll`). -/
theorem Kernel.Lemmas.inPlaceAll_fresh (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) : k.InPlaceAll params ins gdims (ms.map OutDecl.fresh) := by
  have h : ∀ (o : Nat) (ms : List Nat), k.InPlaceFrom params ins gdims o (ms.map OutDecl.fresh) ∧
      (OutDecl.bufIdxs (ms.map (OutDecl.fresh (Γ := k.sig.bufs)))) = [] := by
    intro o ms
    induction ms generalizing o with
    | nil => exact ⟨trivial, rfl⟩
    | cons m ms ih => exact ⟨(ih (o + 1)).1, (ih (o + 1)).2⟩
  exact ⟨(h 0 ms).1, (h 0 ms).2 ▸ List.nodup_nil⟩

/-- A store at every position of the one output covers it (needed by `Kernel.runNewCovered`). -/
theorem Kernel.Lemmas.covers_single (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims : List Nat) {m : Nat}
    (hc : ∀ d : Fin m, ∃ x : R, ((d.val : Int), x) ∈ k.outStores params bufs gdims 0) :
    k.Covers params bufs gdims [m] := by
  intro j hj d
  have : j = 0 := by simpa using hj
  subst this
  exact hc d

/-! ### The launches -/

/-- The work-group program on tensors: a grid of `gdims` groups (one number per axis of the work-group) store
into the output that starts as `init`. It takes the proof that the launch is independent; nothing is checked when
it runs. On device tensors this is one launch that stores into the buffer of `init`. -/
@[jit_unfold]
def Kernel.run [KernelOps R] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) {m : Nat} (init : Tensor R (Fin m))
    (h : k.Independent params (Ins.views k.sig.bufs ins) gdims m) : Tensor R (Fin m) :=
  (KernelOps.launch k params ins gdims [.fresh m] (init, ()) h ⟨trivial, List.nodup_nil⟩).1

/-- The work-group program on tensors, into a fresh output: the launch has no initial contents. A grid of
`gdims` groups store into an output of `m` scalars that the launch makes; logically it starts as the tensor of
zeros, so this is `Kernel.run` from `Tensor.replicate 0` (`Kernel.Lemmas.runNew_eq_run`) and every theorem about
`Kernel.run` is one about it. On device tensors this is one allocation and one launch: no contents are uploaded,
and the backend fills the output with zeros only if it cannot tell that the launch stores to every location. -/
@[jit_unfold]
def Kernel.runNew [KernelOps R] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (m : Nat) (h : k.Independent params (Ins.views k.sig.bufs ins) gdims m) :
    Tensor R (Fin m) :=
  (KernelOps.launchNew k params ins gdims [m] false h (fun e => absurd e Bool.false_ne_true)).1

/-- The work-group program on tensors, into a fresh output that it stores entirely: `Kernel.runNew` with the
proof `hc` that the launch stores to every position of the output. Logically it is `Kernel.runNew`
(`Kernel.Lemmas.runNewCovered_eq_runNew`); on device tensors the output is allocated and never filled, whatever
the backend can tell about the kernel by itself. -/
@[jit_unfold]
def Kernel.runNewCovered [KernelOps R] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (m : Nat) (h : k.Independent params (Ins.views k.sig.bufs ins) gdims m)
    (hc : ∀ d : Fin m, ∃ x : R, ((d.val : Int), x) ∈ k.outStores params (Ins.views k.sig.bufs ins) gdims 0) :
    Tensor R (Fin m) :=
  (KernelOps.launchNew k params ins gdims [m] true h
    (fun _ => Kernel.Lemmas.covers_single k params _ gdims hc)).1

/-- The work-group program on tensors, every output, into fresh outputs: one launch stores into outputs of
`ms[j]` scalars that the launch makes, and returns them all. Logically they start as tensors of zeros: this is
`Kernel.runAll` from `Outs.zeros ms` (`Kernel.Lemmas.runAllNew_eq_runAll`). -/
@[jit_unfold]
def Kernel.runAllNew [KernelOps R] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ms : List Nat) (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms) :
    Outs R ms :=
  KernelOps.launchNew k params ins gdims ms false h (fun e => absurd e Bool.false_ne_true)

/-- An update in place: the input buffer `j` of the kernel is the output. The launch stores into the tensor
of that input, and a work item may read it. Logically the stores are computed from the contents of the tensor
before the launch (`Kernel.run` with the tensor as an input and as the initial contents); on device tensors this
is one launch that reads and stores into the one buffer, without a copy. It takes the proof of independence and
the proof that the launch may store into the buffer it reads (`Kernel.InPlace`). Nothing is checked when it
runs. -/
@[jit_unfold]
def Kernel.runInPlace [KernelOps R] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (j : Var k.sig.bufs .real)
    (h : k.Independent params (Ins.views k.sig.bufs ins) gdims (ins.get j).size)
    (hs : k.InPlace params (Ins.views k.sig.bufs ins) gdims j.idx (ins.get j).size) :
    Tensor R (Fin (ins.get j).size) :=
  (KernelOps.launch k params ins gdims [.buf j] () h ⟨⟨hs, trivial⟩, List.nodup_singleton _⟩).1

/-- An update in place of a tensor of small arrays: the input buffer `j` of the kernel, a buffer of small
arrays of the shape `s`, is the output. The launch stores into the storage of that input (the element `i` is the
scalars `s.numel * i + c`), and a work item may read it. Logically the stores are computed from the contents of
the buffer before the launch: the result is `Kernel.run` from its flat storage, read as small arrays again
(`Kernel.Lemmas.runInPlaceArr_eq`). On device tensors this is one launch that reads and stores into the one
buffer, without a copy. It takes the proof of independence and the proof that the launch may store into the
buffer it reads (`Kernel.InPlaceW` with `w = s.numel`). Nothing is checked when it runs. -/
@[jit_unfold]
def Kernel.runInPlaceArr [KernelOps R] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) {r : Rank} {s : Shape r} (j : Var k.sig.bufs (.arr s))
    (h : k.Independent params (Ins.views k.sig.bufs ins) gdims ((ins.get j).size * s.numel))
    (hs : k.InPlaceW params (Ins.views k.sig.bufs ins) gdims s.numel j.idx ((ins.get j).size * s.numel)) :
    Tensor (SmallTensor R s) (Fin (ins.get j).size) :=
  Tensor.ofFlat (KernelOps.launch k params ins gdims [.bufArr j] () h
    ⟨⟨hs, trivial⟩, List.nodup_singleton _⟩).1

/-- The work-group program on tensors, every output: one launch stores into all the outputs, each starting as
its tensor of `inits` (the outputs may have different sizes), and returns them all. It takes the proof that the
launch is independent for every output; nothing is checked when it runs. On device tensors this is one launch
that stores into the buffers of `inits`. -/
@[jit_unfold]
def Kernel.runAll [KernelOps R] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) {ms : List Nat} (inits : Outs R ms)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims ms) : Outs R ms :=
  OutDecl.ofFresh ins (KernelOps.launch k params ins gdims (ms.map .fresh) (OutDecl.freshInits inits)
    ((OutDecl.Lemmas.sizes_map_fresh ins ms).symm ▸ h) (Kernel.Lemmas.inPlaceAll_fresh k params ins gdims ms))

/-- The work-group program on tensors, every output, in place: one launch stores into all the outputs and
returns them all, where each output is stored as `ds` declares: `OutDecl.fresh m` is a tensor of its own, which
starts as its tensor of `inits`; `OutDecl.buf v` (`OutDecl.bufArr v`) is the storage of the input buffer `v`,
which a work item may also read. Logically the stores are computed from the contents of the buffers before the
launch (`Kernel.runAll` with the tensors of these buffers as initial contents); on device tensors this is one
launch that reads and stores into the buffers, without a copy. It takes the proof of independence for every
output and the proof that the launch may store as declared (`Kernel.InPlaceAll`). Nothing is checked when it
runs. -/
@[jit_unfold]
def Kernel.runAllInPlace [KernelOps R] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (ds : List (OutDecl k.sig.bufs)) (inits : OutDecl.Inits R ds)
    (h : k.IndependentAll params (Ins.views k.sig.bufs ins) gdims (OutDecl.sizes ins ds))
    (hs : k.InPlaceAll params ins gdims ds) : Outs R (OutDecl.sizes ins ds) :=
  KernelOps.launch k params ins gdims ds inits h hs

end Tensor

end NumLean.KernelLang
