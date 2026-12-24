/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Machine.InBounds
public import NumLean.Kernel.Machine.GuardedLoadsLemmas
public import NumLean.Kernel.Machine.BoundLemmas
public import NumLean.Kernel.Machine.Internal.InBoundsProg

/-!
# The conditions of a launch are sound: loads and stores in bounds

For a kernel `k` with the conditions `Kernel.boundsWhen k lz = some alts` (`Machine/InBounds.lean`), and a launch
over a grid of `gdims` groups in which the conditions hold, all those of one of the lists `alts` (`Kernel.condsHold`,
`Kernel.inBounds`):

* **`Kernel.Lemmas.loadsInBounds_of_boundsWhen`** (`lz = false`): for every group of the launch and every step of
  its run, the statement of every work item satisfies `Stmt.InBounds` in its context (`Prog.LoadsInBounds`):
  every load that the semantics evaluates, of a buffer of the launch or of a shared array, is inside it;
* **`Kernel.Lemmas.guardedLoadsInBounds_of_boundsWhen`** (`lz = true`): the same for the loads that are performed
  when `select`, `&&` and `||` are evaluated lazily (`Prog.GuardedLoadsInBounds`): what code needs that keeps a
  load under its guard;
* **`Kernel.Lemmas.storesInBounds_of_boundsWhen`**: every store that a group issues to an output has its index
  inside the output of the size the launch was checked with; `Kernel.Lemmas.stores_inBounds_of_boundsWhen` for
  the stores of the whole launch; `Kernel.Lemmas.progStoresInBounds_of_boundsWhen`: every store of every step,
  also to a shared array, is inside the buffer it goes to (`Prog.StoresInBounds`);
* the same from the test of a launch: `Kernel.Lemmas.loadsInBounds_of_inBounds`,
  `guardedLoadsInBounds_of_inBounds`, `storesInBounds_of_inBounds`; and for a launch on tensors, with no
  hypothesis on the buffers: `Kernel.Lemmas.loadsInBounds_of_launchInBounds`,
  `guardedLoadsInBounds_of_launchInBounds`, `storesInBounds_of_launchInBounds`
  (a buffer of integers carries the proof of its range: `Ins.Lemmas.read_nonneg_of_enonneg`);
* **`Kernel.Lemmas.one_le_of_mem_positiveParams`**, `one_le_of_inBounds`: a parameter of `Kernel.positiveParams` is at
  least `1` in a launch in which the conditions with lazy guards hold; the code of the host without bounds tests divides
  by it without a guard (`Codegen/Lower.lean`); `Kernel.GuardedConds.Lemmas.positiveParams_eq`: also when the conditions
  were found elsewhere and passed on;
* the specifications compared (`Machine/GuardedLoadsLemmas.lean`): `Expr.Lemmas.gLoads_false`,
  `Stmt.Lemmas.gLoads_false` (without lazy guards, `GLoads` is `Loads`; `Prog.LoadsInBounds` is
  `Prog.GLoadsInBounds false`), and `Expr.Lemmas.gLoads_of_loads`, `Stmt.Lemmas.gLoads_of_loads` (what holds of
  every load holds of the loads that are performed).

The hypotheses on the launch: `g` is a group of the grid; the elements of the buffers of integers are within the
magnitudes `eranges` (`he`), and non-negative where `enonneg` says so (`hnn`); every call of the launch satisfies
its precondition (`hpre : k.CallsPre …`, `Machine/CallsPre.lean`; `Kernel.Lemmas.callsPre_of_hasPre` for a
kernel without a primitive with a precondition). Per-element kernels and store
kernels are kernels (`ElemKernel.toKernel`, `StoreKernel.toKernel`), so the theorems hold for them.

The proofs are in `Machine/Internal/InBoundsProg.lean` (programs and the launch), `InBoundsStmt.lean`,
`InBoundsExpr.lean`, `InBoundsLocals.lean` (the symbolic atoms of the locals) and `InBoundsValues.lean`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

/-! ### Soundness -/

section Kernel

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- **Soundness of `Kernel.boundsWhen` for the loads.** Let `alts` be the conditions of the kernel, and take any
launch over a grid of `gdims` groups in which they hold (`Kernel.condsHold`: for the numbers `Kernel.atoms` of the
launch). Then for every group `g` of the launch and every step of its run, the statement of every work item
satisfies `Stmt.InBounds` in its context: every load that the semantics evaluates is inside its buffer or its
shared array (`Prog.LoadsInBounds`; the initialisers of the private variables and the bounds of the loops of the
group too). The elements of the buffers of integers must be within the magnitudes the launch was given (`he`),
and non-negative where the launch was told so (`hnn`). -/
theorem Kernel.Lemmas.loadsInBounds_of_boundsWhen (k : Kernel) (alts : List (List InBounds.Cond))
    (h : k.boundsWhen = some alts)
    (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (hcs : k.condsHold alts params bufs gdims osizes eranges enonneg = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.LoadsInBounds k.groupSize gdims params bufs g () k.initState :=
  (Kernel.Lemmas.Internal.sound k false alts h params bufs gdims osizes eranges enonneg hcs he hnn hpre g hg).1

/-- **Soundness of `Kernel.boundsWhen` for the loads under lazy guards.** Let `alts` be the conditions of the
kernel found with `lz := true`, and take any launch in which they hold. Then for every group of the launch and
every step of its run, every load that a work item performs when `select`, `&&` and `||` are evaluated lazily is
inside its buffer or its shared array (`Prog.GuardedLoadsInBounds`). -/
theorem Kernel.Lemmas.guardedLoadsInBounds_of_boundsWhen (k : Kernel) (alts : List (List InBounds.Cond))
    (h : k.boundsWhen true = some alts)
    (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (hcs : k.condsHold alts params bufs gdims osizes eranges enonneg = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.GuardedLoadsInBounds k.groupSize gdims params bufs g () k.initState :=
  (Kernel.Lemmas.Internal.sound k true alts h params bufs gdims osizes eranges enonneg hcs he hnn hpre g hg).1

/-- **Soundness of `Kernel.boundsWhen` for the stores of every step.** In a launch in which the conditions hold
(found with lazy guards or without), every store that a work item issues in a step of a group has its index
inside the buffer it goes to: a shared array of the size of the kernel, or an output of the size `osizes` the
launch was checked with (`Prog.StoresInBounds`). -/
theorem Kernel.Lemmas.progStoresInBounds_of_boundsWhen (k : Kernel) (lz : Bool) (alts : List (List InBounds.Cond))
    (h : k.boundsWhen lz = some alts)
    (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (hcs : k.condsHold alts params bufs gdims osizes eranges enonneg = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.StoresInBounds k.sharedSizes osizes k.groupSize gdims params bufs g () k.initState :=
  (Kernel.Lemmas.Internal.sound k lz alts h params bufs gdims osizes eranges enonneg hcs he hnn hpre g hg).2

/-- **The stores of a group to the outputs are inside them when the stores of its steps are**
(`Prog.StoresInBounds`): every store that the group issues to an output (`Kernel.evalGroup`) has its index inside
the output of the size in `osizes`. The assumption of `Host.Jit.launchWith` about a launch without bounds tests
rests on it. -/
theorem Kernel.Lemmas.outStores_of_storesInBounds (k : Kernel) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims osizes : List Nat) (g : Nat)
    (hs : k.body.StoresInBounds k.sharedSizes osizes k.groupSize gdims params bufs g () k.initState) :
    ∀ w ∈ k.evalGroup params bufs gdims g, 0 ≤ w.idx ∧ w.idx < (osizes.getD w.target.idx 0 : Nat) := by
  intro w hw
  rcases Prog.Lemmas.Internal.out_of_storesInBounds k.sharedSizes osizes k.groupSize gdims params bufs g k.body () k.initState hs
    w hw with h0 | h1
  · exact absurd h0 List.not_mem_nil
  · exact h1

/-- **Soundness of `Kernel.boundsWhen` for the stores to the outputs.** In a launch in which the conditions hold,
every store that a group issues to an output has its index inside the output of the size the launch was checked
with (`osizes`). -/
theorem Kernel.Lemmas.storesInBounds_of_boundsWhen (k : Kernel) (lz : Bool) (alts : List (List InBounds.Cond))
    (h : k.boundsWhen lz = some alts)
    (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (hcs : k.condsHold alts params bufs gdims osizes eranges enonneg = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) (g : Nat) (hg : g < axesSize gdims) :
    ∀ w ∈ k.evalGroup params bufs gdims g, 0 ≤ w.idx ∧ w.idx < (osizes.getD w.target.idx 0 : Nat) :=
  Kernel.Lemmas.outStores_of_storesInBounds k params bufs gdims osizes g
    (Kernel.Lemmas.progStoresInBounds_of_boundsWhen k lz alts h params bufs gdims osizes eranges enonneg hcs he hnn hpre g
      hg)

/-- **The stores of a launch in which the conditions hold** are all inside their outputs. -/
theorem Kernel.Lemmas.stores_inBounds_of_boundsWhen (k : Kernel) (lz : Bool) (alts : List (List InBounds.Cond))
    (h : k.boundsWhen lz = some alts)
    (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs) (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (hcs : k.condsHold alts params bufs gdims osizes eranges enonneg = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) :
    ∀ w ∈ k.stores params bufs gdims, 0 ≤ w.idx ∧ w.idx < (osizes.getD w.target.idx 0 : Nat) := by
  intro w hw
  obtain ⟨g, hg, hwg⟩ := List.mem_flatMap.mp hw
  exact Kernel.Lemmas.storesInBounds_of_boundsWhen k lz alts h params bufs gdims osizes eranges enonneg hcs he hnn hpre g
    (List.mem_range.mp hg) w hwg

omit [ROps R] in
/-- What the test of a launch says: the kernel has conditions, and they hold. -/
theorem Kernel.Lemmas.condsHold_of_inBounds (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims osizes eranges : List Nat) (enonneg : List Bool) (lz : Bool)
    (h : k.inBounds params bufs gdims osizes eranges enonneg lz = true) :
    ∃ alts, k.boundsWhen lz = some alts ∧ k.condsHold alts params bufs gdims osizes eranges enonneg = true := by
  unfold Kernel.inBounds at h
  split at h
  · exact absurd h (by simp)
  · rename_i alts halts; exact ⟨alts, halts, h⟩

/-- **The test of a launch is sound for the loads**: when `Kernel.inBounds` accepts a launch, every load that the
semantics evaluates in the launch is inside its buffer (`Prog.LoadsInBounds`, for every group). -/
theorem Kernel.Lemmas.loadsInBounds_of_inBounds (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (h : k.inBounds params bufs gdims osizes eranges enonneg = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.LoadsInBounds k.groupSize gdims params bufs g () k.initState := by
  obtain ⟨alts, h1, h2⟩ := Kernel.Lemmas.condsHold_of_inBounds k params bufs gdims osizes eranges enonneg false h
  exact Kernel.Lemmas.loadsInBounds_of_boundsWhen k alts h1 params bufs gdims osizes eranges enonneg h2 he hnn hpre g hg

/-- **The test of a launch is sound for the loads under lazy guards**: when `Kernel.inBounds` with `lz := true`
accepts a launch, every load that is performed when `select`, `&&` and `||` are evaluated lazily is inside its
buffer (`Prog.GuardedLoadsInBounds`, for every group). -/
theorem Kernel.Lemmas.guardedLoadsInBounds_of_inBounds (k : Kernel) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims osizes eranges : List Nat) (enonneg : List Bool)
    (h : k.inBounds params bufs gdims osizes eranges enonneg true = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.GuardedLoadsInBounds k.groupSize gdims params bufs g () k.initState := by
  obtain ⟨alts, h1, h2⟩ := Kernel.Lemmas.condsHold_of_inBounds k params bufs gdims osizes eranges enonneg true h
  exact Kernel.Lemmas.guardedLoadsInBounds_of_boundsWhen k alts h1 params bufs gdims osizes eranges enonneg h2 he hnn hpre g
    hg

/-- **The test of a launch is sound for the stores**: when `Kernel.inBounds` accepts a launch (with lazy guards or
without), every store of every step is inside the buffer it goes to, and every store that a group issues to an
output is inside the output. -/
theorem Kernel.Lemmas.storesInBounds_of_inBounds (k : Kernel) (params : Env R k.sig.params) (bufs : Bufs R k.sig.bufs)
    (gdims osizes eranges : List Nat) (enonneg : List Bool) (lz : Bool)
    (h : k.inBounds params bufs gdims osizes eranges enonneg lz = true)
    (he : ∀ (b : Var k.sig.bufs .int) (x : Int), ((bufs.get b).read x : Int).natAbs ≤ eranges.getD b.idx 0)
    (hnn : ∀ (b : Var k.sig.bufs .int) (x : Int), enonneg.getD b.idx false = true → 0 ≤ ((bufs.get b).read x : Int))
    (hpre : k.CallsPre params bufs gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.StoresInBounds k.sharedSizes osizes k.groupSize gdims params bufs g () k.initState ∧
      ∀ w ∈ k.evalGroup params bufs gdims g, 0 ≤ w.idx ∧ w.idx < (osizes.getD w.target.idx 0 : Nat) := by
  obtain ⟨alts, h1, h2⟩ := Kernel.Lemmas.condsHold_of_inBounds k params bufs gdims osizes eranges enonneg lz h
  exact ⟨Kernel.Lemmas.progStoresInBounds_of_boundsWhen k lz alts h1 params bufs gdims osizes eranges enonneg h2 he hnn
      hpre g hg,
    Kernel.Lemmas.storesInBounds_of_boundsWhen k lz alts h1 params bufs gdims osizes eranges enonneg h2 he hnn hpre g hg⟩

/-- Where a polynomial `k p_j - c` with `c ≥ 1` (`SPoly.paramAtLeastOne?`) is non-negative, the atom `param j` is at least
`1`. -/
theorem InBounds.SPoly.Lemmas.one_le_of_paramAtLeastOne? {p : InBounds.SPoly} {j : Nat} {ν : Bound.Atom → Nat}
    (h : p.paramAtLeastOne? = some j) (h0 : 0 ≤ p.eval ν) : 1 ≤ ν (.param j) := by
  unfold InBounds.SPoly.paramAtLeastOne? at h
  split at h
  · rename_i i m c hp hn
    split at h
    · rename_i hc
      injection h with h
      subst h
      simp only [InBounds.SPoly.eval, Bound.Poly.eval, hp, hn, Bound.Poly.evalTerms, Bound.Poly.mval, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons, List.prod_nil] at h0
      rcases Nat.eq_zero_or_pos (ν (.param i)) with hz | hz
      · simp only [hz] at h0
        omega
      · exact hz
    · simp at h
  · simp at h

/-- The parameters found from conditions that were passed on are those of the kernel. -/
theorem Kernel.GuardedConds.Lemmas.positiveParams_eq {k : Kernel} (c : k.GuardedConds) :
    c.positiveParams = k.positiveParams := by
  obtain ⟨_, rfl⟩ := c
  rfl

/-- A parameter of `InBounds.positiveParams cs` is at least `1` where all of `cs` hold, for a value `x` of the parameter whose
magnitude is its atom and that is non-negative when `pos` says so. -/
theorem InBounds.Lemmas.one_le_of_mem_positiveParams {ν : Bound.Atom → Nat} {pos epos : Nat → Bool}
    {cs : List InBounds.Cond} (hall : ∀ c ∈ cs, c.holds ν pos epos = true) {i : Nat} {x : Int}
    (hx : pos i = true → 0 ≤ x) (hν : ν (.param i) = x.natAbs) (hi : i ∈ InBounds.positiveParams cs) : 1 ≤ x := by
  simp only [InBounds.positiveParams, List.mem_eraseDups, List.mem_filterMap] at hi
  obtain ⟨c, hc, hi⟩ := hi
  split at hi
  · rename_i p
    obtain ⟨hp, hmem⟩ := Option.filter_eq_some_iff.mp hi
    have hpos := hx (hall _ (List.contains_iff_mem.mp hmem))
    have hany := hall _ hc
    simp only [InBounds.Cond.holds, List.any_cons, List.any_nil, Bool.or_false, Bool.and_eq_true,
      decide_eq_true_eq] at hany
    have h1 := InBounds.SPoly.Lemmas.one_le_of_paramAtLeastOne? hp hany.2
    omega
  · simp at hi

omit [ROps R] in
/-- **A parameter of `Kernel.positiveParams` is at least `1`** in every launch in which the conditions of the kernel with
lazy guards hold: the host tests them before it runs the code without bounds tests, which divides by such a parameter
with C's `/` and `%`, undefined for `0`. -/
theorem Kernel.Lemmas.one_le_of_mem_positiveParams {k : Kernel} {alts : List (List InBounds.Cond)}
    (h : k.boundsWhen true = some alts) {params : Env R k.sig.params} {bufs : Bufs R k.sig.bufs}
    {gdims osizes eranges : List Nat} {enonneg : List Bool}
    (hcs : k.condsHold alts params bufs gdims osizes eranges enonneg = true) {i : Nat} (hi : i ∈ k.positiveParams) :
    1 ≤ params.intAt i := by
  obtain ⟨cs, hmem, hall⟩ := List.any_eq_true.mp hcs
  refine InBounds.Lemmas.one_le_of_mem_positiveParams (cs := cs) (List.all_eq_true.mp hall)
    (fun hp => of_decide_eq_true hp) rfl ?_
  · simp only [Kernel.positiveParams, Kernel.GuardedConds.positiveParams, Kernel.guardedConds, h] at hi
    split at hi
    · exact absurd hi List.not_mem_nil
    · exact absurd hi List.not_mem_nil
    · rename_i ds alts heq
      injection heq with heq
      subst heq
      obtain ⟨hds, hrest⟩ := List.mem_filter.mp hi
      rcases List.mem_cons.mp hmem with rfl | hmem
      · exact hds
      · exact List.contains_iff_mem.mp (List.all_eq_true.mp hrest cs hmem)

omit [ROps R] in
/-- `one_le_of_mem_positiveParams` from the test of a launch (`Kernel.inBounds` with lazy guards). -/
theorem Kernel.Lemmas.one_le_of_inBounds {k : Kernel} {params : Env R k.sig.params} {bufs : Bufs R k.sig.bufs}
    {gdims osizes eranges : List Nat} {enonneg : List Bool}
    (h : k.inBounds params bufs gdims osizes eranges enonneg true = true) {i : Nat} (hi : i ∈ k.positiveParams) :
    1 ≤ params.intAt i := by
  obtain ⟨alts, halts, hh⟩ := Kernel.Lemmas.condsHold_of_inBounds k params bufs gdims osizes eranges enonneg true h
  exact Kernel.Lemmas.one_le_of_mem_positiveParams halts hh hi

end Kernel

/-! ### The launch on tensors -/

section Ins

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-- **An element read from a buffer of integers whose proved range has no negative number is non-negative**, in
bounds or not. -/
theorem Ins.Lemmas.read_nonneg_of_enonneg : {Γ : List Ty} → (ins : Ins R Γ) → (b : Var Γ .int) → (x : Int) →
    (Ins.enonneg Γ ins).getD b.idx false = true → 0 ≤ (((Ins.views Γ ins).get b).read x : Int)
  | _ :: Γ, ins, .here, x => by
    obtain ⟨buf, rest⟩ := ins
    cases buf with
    | ints st d r mem zero =>
      intro h
      have hr : 0 ≤ r.lo := by simpa [Ins.enonneg, Ins.eranges, AnyBuf.erange, Var.idx] using h
      show (0 : Int) ≤ (if 0 ≤ x ∧ x.toNat < st.size then st.get x.toNat else (0 : Int))
      have := mem x.toNat
      split <;> omega
  | _ :: Γ, ins, .there b, x => by
    have ih := Ins.Lemmas.read_nonneg_of_enonneg ins.2 b x
    simpa [Ins.enonneg, Ins.eranges, Ins.views, Bufs.get, Var.idx] using ih

/-- **The test of a launch on tensors is sound for the loads**: when `Kernel.launchInBounds` accepts a launch,
every load that the semantics evaluates in it is inside its buffer. -/
theorem Kernel.Lemmas.loadsInBounds_of_launchInBounds (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims osizes : List Nat) (h : k.launchInBounds params ins gdims osizes = true)
    (hpre : k.CallsPre params (Ins.views k.sig.bufs ins) gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.LoadsInBounds k.groupSize gdims params (Ins.views k.sig.bufs ins) g () k.initState :=
  Kernel.Lemmas.loadsInBounds_of_inBounds k params _ gdims osizes _ _ h (Ins.Lemmas.natAbs_read_le_emags ins)
    (Ins.Lemmas.read_nonneg_of_enonneg ins) hpre g hg

/-- **The test of a launch on tensors is sound for the loads under lazy guards.** -/
theorem Kernel.Lemmas.guardedLoadsInBounds_of_launchInBounds (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims osizes : List Nat) (h : k.launchInBounds params ins gdims osizes true = true)
    (hpre : k.CallsPre params (Ins.views k.sig.bufs ins) gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.GuardedLoadsInBounds k.groupSize gdims params (Ins.views k.sig.bufs ins) g () k.initState :=
  Kernel.Lemmas.guardedLoadsInBounds_of_inBounds k params _ gdims osizes _ _ h (Ins.Lemmas.natAbs_read_le_emags ins)
    (Ins.Lemmas.read_nonneg_of_enonneg ins) hpre g hg

/-- **The test of a launch on tensors is sound for the stores**: every store of every step is inside the buffer
it goes to, and every store that a group issues to an output is inside the output. -/
theorem Kernel.Lemmas.storesInBounds_of_launchInBounds (k : Kernel) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims osizes : List Nat) (lz : Bool)
    (h : k.launchInBounds params ins gdims osizes lz = true)
    (hpre : k.CallsPre params (Ins.views k.sig.bufs ins) gdims) (g : Nat) (hg : g < axesSize gdims) :
    k.body.StoresInBounds k.sharedSizes osizes k.groupSize gdims params (Ins.views k.sig.bufs ins) g () k.initState ∧
      ∀ w ∈ k.evalGroup params (Ins.views k.sig.bufs ins) gdims g,
        0 ≤ w.idx ∧ w.idx < (osizes.getD w.target.idx 0 : Nat) :=
  Kernel.Lemmas.storesInBounds_of_inBounds k params _ gdims osizes _ _ lz h (Ins.Lemmas.natAbs_read_le_emags ins)
    (Ins.Lemmas.read_nonneg_of_enonneg ins) hpre g hg

end Ins

end NumLean.KernelLang
