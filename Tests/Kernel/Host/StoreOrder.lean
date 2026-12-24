/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public import Tests.Kernel.Util
public import Tests.Kernel.Codegen.Kernels
public meta import Tests.Kernel.Codegen.Kernels
public import Tests.Util

/-!
# Kernels that load from where they store

In the semantics the value of a store is computed, with all its components, before anything is stored, and a step of a
work-group program reads the shared arrays as they were when it began. Compiled launches of the host against the interpreter
(`Kernel.evalTensor`), bit for bit, at `Float32` and `Float64`, for kernels that would show an earlier store:

* `swapPairs`, `normPairs`, `rotateTriples` (`Tests/Kernel/Codegen/Kernels.lean`): elements of two and three scalars in the
  storage of the input, whose components load scalars that the others are stored to. Each is launched as a kernel made at run
  time (`ElemKernel.runFlatInPlace`, the general way) and as a constant of the program, which from its second launch on is
  one call of C (`Host.Jit.launchOneIn`): the checks ask that this call ran it;
* `swapShared` (same file), `addShared`: a step that loads and stores a shared array at the own entry of each work item. It is
  compiled (`Prog.stepsOK`), also on more work items than the interpreter runs;
* `rotateShared`: a step that loads its neighbour's entry of the shared array it stores to. The code stores at once, so the last
  work item would load what the first has stored: such a kernel has no compiled code (`Kernel.codegenIssues`), and the interpreter
  runs it. `rotatePrivate` is the same function with the load in a step of its own, into a private variable: it is compiled.
  The notation writes such a step as two (`rotateCopied`, `relaxCopied`): a copy of the shared array made by the group, and the
  step reading it. These have compiled code (`checkCode`), and the interpreter gives `rotateCopied` the values of
  `rotateShared`; `rotateCopied` is launched (`rotateCopied_independent`, with `stepSafe_copy` for the step of the copy)
  and its compiled code gives the same, and at 80000 work items. `relaxCopied` is not launched: its independence needs
  a step that stores to the neighbour's entry, for which there is no lemma here.

`run` (the group `KernelLang.Host.StoreOrder.run`) checks the results, and which kernels have compiled code.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.StoreOrder

open NumLean.KernelLang NumLean NumLean.Tensor NumLean.Tests.KernelLang NumLean.Tests.KernelLang.Codegen

/-! ### Steps that load from the shared array they store to -/

/-- One added to every entry of a shared array. -/
def addShared : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  syncgroup
  s[lid] := s[lid] + 1.0
  syncgroup
  out[gid * 4 + lid] := s[lid]

/-- Every work item stores the entry of its neighbour: the array rotated, in one step that reads the shared array it
stores to. The IR written out (the notation makes two steps of it, `rotateCopied`). -/
def rotateShared : Kernel :=
  { sig := { params := [], bufs := [.real], outs := [.real] }, shared := [.real], sharedSizes := [4], groupAxes := [4]
    body :=
      .seq (.step (.store .here (.param .here)
          (.loadN (.there .here) [.ibin .add (.ibin .mul .gid (.litInt 4)) (.param .here)])))
        (.seq (.step (.store .here (.param .here)
            (.loadN .here [.ibin .mod (.ibin .add (.param .here) (.litInt 1)) (.litInt 4)])))
          (.seq (.step (.store (.there .here) (.ibin .add (.ibin .mul .gid (.litInt 4)) (.param .here))
              (.loadN .here [.param .here])))
            .skip)) }

/-- `rotateShared` in the notation: the step that reads its neighbour's entry reads a copy of the shared array, made by the
group in a step before it (`Elab.copyShared`), so it is compiled. -/
def rotateCopied : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  syncgroup
  s[lid] := s[(lid + 1) % 4]
  syncgroup
  out[gid * 4 + lid] := s[lid]

/-- A Gauss–Seidel-like step: every work item stores the minimum of its entry and its neighbours', read in one step
(SciLeanAMR's `NUMLEAN_GAPS.md` 37 (2), a hyperplane update `tile[c] := min(tile[c], U)`); twice, in a loop of the
group. -/
def relaxCopied : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  s[lid] := x[gid * 4 + lid]
  syncgroup
  for _t in [0:2] do
    s[(lid + 1) % 4] := min(s[(lid + 1) % 4], s[lid] + 1.0)
    syncgroup
  out[gid * 4 + lid] := s[lid]

/-- The array rotated through a private variable. -/
def rotatePrivate : Kernel := kernel% [x] -> [out] shared [s[4]] items 4 =>
  let mut v : real := 0
  s[lid] := x[gid * 4 + lid]
  syncgroup
  v := s[(lid + 1) % 4]
  syncgroup
  s[lid] := v
  syncgroup
  out[gid * 4 + lid] := s[lid]

#guard [swapPairs.toKernel, normPairs.toKernel, rotateTriples.toKernel, swapShared, ownShared, addShared, rotatePrivate,
  rotateCopied, relaxCopied].all (·.codegenIssues.isEmpty)

/-- Steps that read a shared array they store to at another entry than `[lid]`: the notation makes each two steps (the
copy, then the step reading it), and they are compiled. -/
def copied : List Kernel := [
  rotateCopied,
  relaxCopied,
  -- the own entry and the neighbour's
  kernel% [x] -> [out] shared [s[4]] items 4 =>
    s[lid] := s[lid] + s[(lid + 1) % 4]
    syncgroup
    out[gid * 4 + lid] := s[lid],
  -- a store to the neighbour's entry
  kernel% [x] -> [out] shared [s[4]] items 4 =>
    s[(lid + 1) % 4] := s[lid]
    syncgroup
    out[gid * 4 + lid] := s[lid],
  -- the work items of a row share the entry `ty`
  kernel% [x] -> [out] shared [s[6]] items [ty < 2, tx < 3] =>
    s[ty] := s[ty] + x[tx]
    syncgroup
    out[gid * 6 + lid] := s[lid],
  -- two other spellings of the own entry: the axis of a group with one axis, and a name for `lid`
  kernel% [x] -> [out] shared [s[4]] items [tx < 4] =>
    s[tx] := s[tx] + 1.0
    syncgroup
    out[gid * 4 + lid] := s[lid],
  kernel% [x] -> [out] shared [s[4]] items 4 =>
    let i := lid
    s[i] := s[i] + 1.0
    syncgroup
    out[gid * 4 + lid] := s[lid]]

#guard copied.all (·.codegenIssues.isEmpty)
-- one more shared array (the copy) and one more step than written
#guard rotateCopied.shared.length == 2 && rotateShared.shared.length == 1

/-- Steps whose code would differ from the semantics, or is not recognised: all are refused. The steps at `[lid]` only are
not copied: the check of `Prog.stepsOK` decides them. -/
def refused : List Kernel := [
  rotateShared,
  -- a load after the store: the semantics loads what was there before the step
  kernel% [x] -> [out] shared [s[4]] items 4 =>
    s[lid] := x[gid * 4 + lid]
    out[gid * 4 + lid] := s[lid],
  -- a store under a condition, then a load
  kernel% [x] -> [out] shared [s[4]] items 4 =>
    if x[gid] < 0.0 then
      s[lid] := 1.0
    out[gid * 4 + lid] := s[lid],
  -- a loop whose next iteration loads what this one has stored
  kernel% [x] -> [out] shared [s[4]] items 4 =>
    for i in [0:3] do
      s[lid] := s[lid] + x[i]
    syncgroup
    out[gid * 4 + lid] := s[lid],
  -- a vector load of the array
  { sig := { params := [], bufs := [.real], outs := [.real] }, shared := [.real], sharedSizes := [4], groupAxes := [4]
    body := .step (.store .here (.param .here) (.comp (.loadv .here 2 (.param .here)) (.litInt 0))) }]

#guard refused.all (·.codegenIssues == [Kernel.stepIssue])

-- the message of a large launch names the issue, and not the compiler
#guard
  let why := Host.Jit.whyRefused (R := Float) rotateShared false () (AnyBuf.ofTensor (Tensor.replicate 0 : Float^[4]), ()) [1] [4] false
  (why.splitOn Kernel.stepIssue).length == 2 && (why.splitOn "NUMLEAN_JIT").length == 1

/-! ### The constants -/

def swapPairsK : Kernel := swapPairs.toKernel
def normPairsK : Kernel := normPairs.toKernel
def rotateTriplesK : Kernel := rotateTriples.toKernel

/-! ### The launches are independent -/

section Independence

open NumLean.KernelLang.Prog.Lemmas

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- A step with one store, to a shared array at the local index, is safe. -/
theorem stepSafe_lid {S : Sig} {shared Γ : List Ty} (n : Nat) (gdims : List Nat) (params : Env R S.params)
    (bufs : Bufs R S.bufs) (g : Nat) {τ : Ty} (v : Var shared τ) (w : Var (shared ++ S.outs) τ)
    (hw : Var.split shared w = .inl v) (e : Expr (stepSig S shared 0) Γ τ) :
    Stmt.StepSafe (R := R) n gdims params bufs g (.store w (.param .here) e : Stmt (stepSig S shared 0) Γ) := by
  refine stepSafe_of_disjoint _ _ _ _ _ _ ?_ ?_
  · intro δ sh ρ lid
    simp [Write.sharedKeysAll, Stmt.writes, hw]
  · intro δ sh ρ ρ' lid lid' k hk hk'
    simp [Write.sharedKeysAll, Stmt.writes, hw, Expr.eval, stepCtx, Env.get] at hk hk'
    have h := hk.symm.trans hk'
    simp only [Prod.mk.injEq, true_and] at h
    exact Fin.ext (by exact_mod_cast h)

/-- The same after an assignment to a private variable. -/
theorem stepSafe_assign_lid {S : Sig} {shared Γ : List Ty} (n : Nat) (gdims : List Nat) (params : Env R S.params)
    (bufs : Bufs R S.bufs) (g : Nat) {τ σ : Ty} (u : Var Γ σ) (c : Expr (stepSig S shared 0) Γ σ) (v : Var shared τ)
    (w : Var (shared ++ S.outs) τ) (hw : Var.split shared w = .inl v) (e : Expr (stepSig S shared 0) Γ τ) :
    Stmt.StepSafe (R := R) n gdims params bufs g
      (.seq (.assign u c) (.store w (.param .here) e) : Stmt (stepSig S shared 0) Γ) := by
  refine stepSafe_of_disjoint _ _ _ _ _ _ ?_ ?_
  · intro δ sh ρ lid
    simp [Write.sharedKeysAll, Stmt.writes, hw]
  · intro δ sh ρ ρ' lid lid' k hk hk'
    simp [Write.sharedKeysAll, Stmt.writes, hw, Expr.eval, stepCtx, Env.get] at hk hk'
    have h := hk.symm.trans hk'
    simp only [Prod.mk.injEq, true_and] at h
    exact Fin.ext (by exact_mod_cast h)

/-- The copy of a shared array of four entries by a group of four (`Elab.copyShared`): one iteration, at the local
index, so it is safe as a store at `[lid]` is. -/
theorem stepSafe_copy {S : Sig} {shared Γ : List Ty} (gdims : List Nat) (params : Env R S.params)
    (bufs : Bufs R S.bufs) (g : Nat) {τ : Ty} (v : Var shared τ) (w : Var (shared ++ S.outs) τ)
    (hw : Var.split shared w = .inl v) (e : Expr (stepSig S shared 0) (.int :: Γ) τ) :
    Stmt.StepSafe (R := R) 4 gdims params bufs g
      (Stmt.groupFor (.param .here) 4 4 (.store w (.var .here) e) : Stmt (stepSig S shared 0) Γ) := by
  refine stepSafe_of_disjoint _ _ _ _ _ _ ?_ ?_
  · intro δ sh ρ lid
    simp [Stmt.groupFor, Stmt.seqOf, Write.sharedKeysAll, Stmt.writes]
    split <;> simp [hw]
  · intro δ sh ρ ρ' lid lid' k hk hk'
    simp [Stmt.groupFor, Stmt.seqOf, Write.sharedKeysAll, Stmt.writes, hw, Expr.eval, stepCtx, Env.get, IBin.eval] at hk hk'
    have h := hk.2.trans hk'.2.symm
    simp only [Prod.mk.injEq, true_and] at h
    exact Fin.ext (by exact_mod_cast h)

/-- A launch is independent when its steps are safe and the group `g` stores at `4 g, …, 4 g + 3`. -/
theorem independent_of_keys (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (n m : Nat)
    (hs : ∀ g, k.body.AllSteps (fun s => Stmt.StepSafe (R := R) k.groupSize [n] params bufs g s))
    (hk : ∀ g, ((k.evalGroup params bufs [n] g).flatMap (Write.scalarsAt 0)).map Prod.fst
      = (List.finRange 4).map fun l => ((g * 4 + l.val : Nat) : Int)) :
    k.Independent params bufs [n] m := by
  refine Kernel.Lemmas.independent_of (fun g _ => raceFree_of_allSteps _ _ _ _ _ _ (hs g) () _) ?_
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine Stores.Lemmas.independent_flatMap _ _ List.nodup_range (fun g _ => ?_) (fun i _ j _ a ha b hb _ hab => ?_)
  · unfold Stores.Independent
    refine List.Nodup.sublist (List.Sublist.map _ List.filter_sublist) ?_
    rw [hk]
    refine (List.nodup_finRange 4).map fun a b h => Fin.ext ?_
    simp only [Int.natCast_inj] at h
    omega
  · have ha' := hk i ▸ List.mem_map_of_mem (f := Prod.fst) ha
    have hb' := hk j ▸ List.mem_map_of_mem (f := Prod.fst) hb
    obtain ⟨la, _, ea⟩ := List.mem_map.mp ha'
    obtain ⟨lb, _, eb⟩ := List.mem_map.mp hb'
    have := la.isLt
    have := lb.isLt
    omega

theorem rotateShared_independent (x : BufView R .real) (n m : Nat) :
    rotateShared.Independent (R := R) () (x, ()) [n] m := by
  refine independent_of_keys rotateShared _ _ n m (fun g => ?_) (fun g => ?_)
  · simp only [rotateShared, Prog.AllSteps]
    exact ⟨stepSafe_lid _ _ _ _ _ .here _ rfl _, stepSafe_lid _ _ _ _ _ .here _ rfl _,
      stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩
  · unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
    simp only [rotateShared, eval_seq, eval_skip]
    rw [out_eval_step, out_eval_of_noOut _ _ _ _ _ _ (by decide), out_eval_of_noOut _ _ _ _ _ _ (by decide)]
    simp [Stmt.writes, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, stepCtx, Var.idx, List.finRange_succ,
      axesSize, IBin.eval, Env.get]

theorem rotateCopied_independent (x : BufView R .real) (n m : Nat) :
    rotateCopied.Independent (R := R) () (x, ()) [n] m := by
  refine independent_of_keys rotateCopied _ _ n m (fun g => ?_) (fun g => ?_)
  · simp only [rotateCopied, Prog.AllSteps]
    exact ⟨stepSafe_lid _ _ _ _ _ .here _ rfl _, stepSafe_copy _ _ _ _ (.there .here) _ rfl _,
      stepSafe_lid _ _ _ _ _ .here _ rfl _, stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩
  · unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
    simp only [rotateCopied, eval_seq, eval_skip]
    rw [out_eval_step, out_eval_of_noOut _ _ _ _ _ _ (by decide), out_eval_of_noOut _ _ _ _ _ _ (by decide),
      out_eval_of_noOut _ _ _ _ _ _ (by decide)]
    simp [Stmt.writes, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, stepCtx, Var.idx, List.finRange_succ,
      axesSize, IBin.eval, Env.get]

theorem addShared_independent (x : BufView R .real) (n m : Nat) :
    addShared.Independent (R := R) () (x, ()) [n] m := by
  refine independent_of_keys addShared _ _ n m (fun g => ?_) (fun g => ?_)
  · simp only [addShared, Prog.AllSteps]
    exact ⟨stepSafe_lid _ _ _ _ _ .here _ rfl _, stepSafe_lid _ _ _ _ _ .here _ rfl _,
      stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩
  · unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
    simp only [addShared, eval_seq, eval_skip]
    rw [out_eval_step, out_eval_of_noOut _ _ _ _ _ _ (by decide), out_eval_of_noOut _ _ _ _ _ _ (by decide)]
    simp [Stmt.writes, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, stepCtx, Var.idx, List.finRange_succ,
      axesSize, IBin.eval, Env.get]

theorem rotatePrivate_independent (x : BufView R .real) (n m : Nat) :
    rotatePrivate.Independent (R := R) () (x, ()) [n] m := by
  refine independent_of_keys rotatePrivate _ _ n m (fun g => ?_) (fun g => ?_)
  · simp only [rotatePrivate, Prog.AllSteps]
    exact ⟨stepSafe_assign_lid _ _ _ _ _ _ _ .here _ rfl _, stepSafe_of_noShared _ _ _ _ _ _ (by decide),
      stepSafe_lid _ _ _ _ _ .here _ rfl _, stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩
  · unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
    simp only [rotatePrivate, eval_seq, out_eval_letMut, eval_skip]
    rw [out_eval_step, out_eval_of_noOut _ _ _ _ _ _ (by decide), out_eval_of_noOut _ _ _ _ _ _ (by decide),
      out_eval_of_noOut _ _ _ _ _ _ (by decide)]
    simp [Stmt.writes, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, stepCtx, Var.idx, List.finRange_succ,
      axesSize, IBin.eval, Env.get]

theorem swapShared_independent (x : BufView R .real) (n m : Nat) :
    swapShared.Independent (R := R) () (x, ()) [n] m := by
  refine independent_of_keys swapShared _ _ n m (fun g => ?_) (fun g => ?_)
  · simp only [swapShared, Prog.AllSteps]
    exact ⟨stepSafe_lid _ _ _ _ _ .here _ rfl _, stepSafe_lid _ _ _ _ _ .here _ rfl _,
      stepSafe_of_noShared _ _ _ _ _ _ (by decide), trivial⟩
  · unfold Kernel.evalGroup Kernel.initState Kernel.groupSize
    simp only [swapShared, eval_seq, eval_skip]
    rw [out_eval_step, out_eval_of_noOut _ _ _ _ _ _ (by decide), out_eval_of_noOut _ _ _ _ _ _ (by decide)]
    simp [Stmt.writes, Write.toOuts, Var.split, Write.scalarsAt, Expr.eval, stepCtx, Var.idx, List.finRange_succ,
      axesSize, IBin.eval, Env.get]

end Independence

/-! ### The checks -/

section Checks

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

set_option linter.numlean.jitSites false

/-- The run-time body of `oneIn`. -/
unsafe def oneInImpl [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs)
    (gdims : List Nat) (m : Nat) : Option (R^[m]) :=
  match (HasHostScalar.hostScalar : Option (HostScalar R Rs)) with
  | none => none
  | some hs =>
    let x := Host.Jit.launchOneIn k (Host.Jit.precSlot (Host.Jit.precOf hs.prec)) false params ins gdims 0 ByteArray.empty
    if x.done then some (unsafeCast x) else none

/-- What `Host.Jit.launchOneIn` gives for the launch of `k` into the storage of its first input, of `m` scalars. -/
@[implemented_by oneInImpl]
opaque oneIn [HasHostScalar R Rs] (k : Kernel) (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (gdims : List Nat)
    (m : Nat) : Option (R^[m])

/-- Fails unless the two tensors have the same bits. -/
def same (bits : R → UInt64) (what : String) {m : Nat} (got want : R^[m]) : IO Unit :=
  let bad := (List.finRange m).filter fun i => bits got[i] != bits want[i]
  check bad.isEmpty s!"StoreOrder: {what}: {bad.length} of {m} scalars differ, first {bad.head?}"

/-- Launches in place of one kernel with the bits of `want`: `general`, by a kernel object made for it, and `constant`, by a
constant of the program, twice; between the two, `one` (`oneIn` of the constant) must have run when there is compiled code. -/
@[noinline] def inPlace (jit : Bool) (bits : R → UInt64) (what : String) {m : Nat} (want : R^[m])
    (general constant : Unit → R^[m]) (one : Unit → Option (R^[m])) : IO Unit := do
  same bits s!"{what}, the general way" (general ()) want
  same bits s!"{what}, a constant, the first launch" (constant ()) want
  match one () with
  | some y =>
    check jit s!"StoreOrder: {what}: `launchOneIn` ran without compiled code"
    same bits s!"{what}, `launchOneIn`" y want
  | none => check (!jit) s!"StoreOrder: {what}: `launchOneIn` gave the inputs back after the first launch"
  same bits s!"{what}, a constant, the second launch" (constant ()) want

/-- The launches of the kernels of this file on `n` work items (groups of four) at one scalar, against the interpreter; `ofFloat`
and `bits` of the scalar; `jit`: there is compiled code. -/
def checkAt [HasHostScalar R Rs] (name : String) (jit : Bool) (ofFloat : Float → R) (bits : R → UInt64) (n : Nat) :
    IO Unit := do
  let at_ (what : String) : String := s!"{what} at {name}, {n} work items"
  let vec (m : Nat) : R^[m] := Tensor.ofFn fun i => ofFloat (f64 i.val)
  let x2 := vec (2 * n)
  let i2 : Ins R [.real] := (AnyBuf.ofTensor x2, ())
  inPlace jit bits (at_ "pairs exchanged") (swapPairs.toKernel.evalTensor () i2 [n] x2)
    (fun _ => swapPairs.runFlatInPlace () i2 [n] .here (ElemKernel.Lemmas.inPlace_of_ownLoads swapPairs () _ _ .here _ rfl))
    (fun _ => swapPairs.runFlatInPlace () i2 [n] .here (ElemKernel.Lemmas.inPlace_of_ownLoads swapPairs () _ _ .here _ rfl)
      swapPairsK rfl)
    (fun _ => oneIn swapPairsK () i2 [n] (2 * n))
  inPlace jit bits (at_ "sums of moduli") (normPairs.toKernel.evalTensor () i2 [n] x2)
    (fun _ => normPairs.runFlatInPlace () i2 [n] .here (ElemKernel.Lemmas.inPlace_of_ownLoads normPairs () _ _ .here _ rfl))
    (fun _ => normPairs.runFlatInPlace () i2 [n] .here (ElemKernel.Lemmas.inPlace_of_ownLoads normPairs () _ _ .here _ rfl)
      normPairsK rfl)
    (fun _ => oneIn normPairsK () i2 [n] (2 * n))
  let x3 := vec (3 * n)
  let i3 : Ins R [.real] := (AnyBuf.ofTensor x3, ())
  inPlace jit bits (at_ "triples rotated") (rotateTriples.toKernel.evalTensor () i3 [n] x3)
    (fun _ => rotateTriples.runFlatInPlace () i3 [n] .here
      (ElemKernel.Lemmas.inPlace_of_ownLoads rotateTriples () _ _ .here _ rfl))
    (fun _ => rotateTriples.runFlatInPlace () i3 [n] .here
      (ElemKernel.Lemmas.inPlace_of_ownLoads rotateTriples () _ _ .here _ rfl) rotateTriplesK rfl)
    (fun _ => oneIn rotateTriplesK () i3 [n] (3 * n))
  let i4 : Ins R [.real] := (AnyBuf.ofTensor (vec (4 * n)), ())
  let z : R^[4 * n] := Tensor.replicate 0
  same bits (at_ "a shared array rotated") (rotateShared.run () i4 [n] z (rotateShared_independent _ _ _))
    (rotateShared.evalTensor () i4 [n] z)
  -- the copy: the interpreter gives the values of the step written out, and so does the launch (compiled code)
  same bits (at_ "a shared array rotated, by a copy") (rotateCopied.evalTensor () i4 [n] z) (rotateShared.evalTensor () i4 [n] z)
  same bits (at_ "a shared array rotated, by a copy, launched")
    (rotateCopied.run () i4 [n] z (rotateCopied_independent _ _ _)) (rotateShared.evalTensor () i4 [n] z)
  same bits (at_ "a shared array rotated through a private variable")
    (rotatePrivate.run () i4 [n] z (rotatePrivate_independent _ _ _)) (rotateShared.evalTensor () i4 [n] z)
  same bits (at_ "one added to a shared array") (addShared.run () i4 [n] z (addShared_independent _ _ _))
    (addShared.evalTensor () i4 [n] z)
  same bits (at_ "the parts of a shared pair exchanged") (swapShared.run () i4 [n] z (swapShared_independent _ _ _))
    (swapShared.evalTensor () i4 [n] z)

/-- A launch of `addShared` on 80000 work items, more than the interpreter runs (`semanticsSmall`): the process ends unless
compiled code runs. -/
def checkLarge (name : String) (ofFloat : Float → R) (bits : R → UInt64) : IO Unit := do
  let x : R^[80000] := Tensor.ofFn fun i => ofFloat (f64 i.val)
  same bits s!"one added to a shared array at {name}, 80000 work items"
    (addShared.run () (AnyBuf.ofTensor x, ()) [20000] (Tensor.replicate 0 : R^[80000]) (addShared_independent _ _ _))
    (Tensor.ofFn fun i => x[i] + ofFloat 1.0)
  same bits s!"a shared array rotated, by a copy, at {name}, 80000 work items"
    (rotateCopied.run () (AnyBuf.ofTensor x, ()) [20000] (Tensor.replicate 0 : R^[80000]) (rotateCopied_independent _ _ _))
    (Tensor.ofFn fun i => x[(⟨i.val / 4 * 4 + (i.val % 4 + 1) % 4, by omega⟩ : Fin 80000)])

variable (R) in
/-- Whether the host has compiled code for `k` at `R`. -/
def hasCode (k : Kernel) : IO Bool :=
  Util.hasCode (KernelOps.compiled (R := R) (Rs := Rs) (Rt := Rt) (k := k))

variable (R) in
/-- The kernels in place have compiled code (unless the JIT is off), `rotateShared` has none. -/
def checkCode (name : String) (jit : Bool) : IO Unit := do
  for (what, k, want) in [("swapPairs", swapPairs.toKernel, jit), ("normPairs", normPairs.toKernel, jit),
      ("rotateTriples", rotateTriples.toKernel, jit),
      ("swapShared", swapShared, jit), ("addShared", addShared, jit), ("rotatePrivate", rotatePrivate, jit),
      ("rotateCopied", rotateCopied, jit), ("relaxCopied", relaxCopied, jit), ("rotateShared", rotateShared, false)] do
    let got ← hasCode (R := R) (Rs := Rs) (Rt := Rt) k
    check (got == want) s!"StoreOrder: compiled code of {what} at {name}: {got}, expected {want}"

end Checks

/-- The checks of this file. -/
def run : IO Unit := do
  let jit := (← IO.getEnv "NUMLEAN_JIT") != some "off"
  for n in [1, 5, 1000] do
    checkAt "Float32" jit Float.toFloat32 (fun v : Float32 => v.toBits.toUInt64) n
    checkAt "Float64" jit id Float.toBits n
  checkCode Float32 "Float32" jit
  checkCode Float64 "Float64" jit
  if jit then
    checkLarge "Float32" Float.toFloat32 (fun v : Float32 => v.toBits.toUInt64)
    checkLarge "Float64" id Float.toBits
  IO.println "launches that load from where they store: the bits of the interpreter"

end NumLean.Tests.KernelLang.Host.StoreOrder
