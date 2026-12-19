/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Complex.ExprLemmas
public import NumLean.Kernel.Complex.PairLemmas
public import NumLean.Kernel.Complex.Lib.Lanes
public import NumLean.Kernel.IR.AxesLemmas
public import NumLean.Kernel.Lib.Internal.Reduce
public import NumLean.Kernel.Run.LaunchLemmas

/-!
# Complex reductions as a fixed tree: what a group stores

The proofs of the theorems of `Complex/Lib/LanesLemmas.lean` about the kernels of `Complex/Lib/Lanes.lean`: the
proofs of `Lib/Internal/Reduce.lean` and `Lib/Internal/Reduce/Lanes.lean` for a shared array of `real[2]`, private
values of `real[2]` and the addition `Cx.add`.

* `Cx.Lanes.Internal.levelRead_eval`, …, `level_pair`, `levels_inv`: **the halving tree in shared memory computes
  `Cx.tree`**;
* `Cx.Lanes.Internal.lanes_out`: what a group of a program of this shape stores (a first step that computes the lane
  values, the levels, a last step in which the first work item stores a function of the value of the tree);
* `Cx.Lanes.Internal.body_group`: the same for the general lane program `Cx.Lanes.body`;
* `Cx.Internal.csumLanesN_group`, `cdotLanesN_group`, `cgemvLanesN_group`, `outStores_csumLanesN`, …, `csumLanesN_independent`, …: the three
  kernels;
* `Cx.Internal.re_tree`, `im_tree`: the parts of the tree on pairs are the real trees of the parts.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

namespace Cx.Lanes

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig}

theorem Internal.levelRead_eval (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat)
    (sh : Bufs R [Ty.vec 2]) (lid : Nat) (s : Int) (a : SmallTensor R h(2)) (p v : Int) :
    (levelRead (S := S) s).eval (stepCtx gdims params bufs g () sh lid) (a, p, v, ())
      = (if v < s then Cx.add a (sh.1.read (v + s)) else a, p, v, ()) := by
  simp only [levelRead, Stmt.eval, Expr.eval, Expr.Lemmas.eval_cadd, Env.get, Env.set, Cmp.evalInt, IBin.eval,
    stepCtx, Bufs.get, Bufs.append]
  by_cases h : v < s <;> simp [h]

theorem Internal.levelRead_writes (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat)
    (sh : Bufs R [Ty.vec 2]) (lid : Nat) (s : Int) (ρ : Env R [.vec 2, .int, .int]) :
    (levelRead (S := S) s).writes (stepCtx gdims params bufs g () sh lid) ρ = [] := by
  simp only [levelRead, Stmt.writes]
  cases Expr.eval _ ρ (Expr.icmp Cmp.lt (Expr.var (.there (.there .here))) (Expr.litInt s)) <;> rfl

theorem Internal.levelStore_eval (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat)
    (sh : Bufs R [Ty.vec 2]) (lid : Nat) (s : Int) (ρ : Env R [.vec 2, .int, .int]) :
    (levelStore (S := S) s).eval (stepCtx gdims params bufs g () sh lid) ρ = ρ := by
  simp only [levelStore, Stmt.eval]
  cases Expr.eval _ ρ (Expr.icmp Cmp.lt (Expr.var (.there (.there .here))) (Expr.litInt s)) <;> rfl

theorem Internal.levelStore_writes (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat)
    (sh : Bufs R [Ty.vec 2]) (lid : Nat) (s : Int) (a : SmallTensor R h(2)) (p v : Int) :
    (levelStore (S := S) s).writes (stepCtx gdims params bufs g () sh lid) (a, p, v, ())
      = if v < s then [{ τ := .vec 2, target := .here, idx := v, val := a }] else [] := by
  simp only [levelStore, Stmt.writes, Expr.eval, Env.get, Cmp.evalInt]
  by_cases h : v < s <;> simp [h]

/-- A store to the shared array. -/
def bufWrite (i : Int) (x : SmallTensor R h(2)) : Write R ([Ty.vec 2] ++ S.outs) := { τ := .vec 2, target := .here, idx := i, val := x }

omit [ROps R] in
/-- What a store to the shared array puts at a position. -/
theorem Internal.at?_bufWrite (i : Int) (x : SmallTensor R h(2)) (p : Nat) :
    Write.at? (S := S) (Var.here : Var [Ty.vec 2] (.vec 2)) p (bufWrite i x) = if i = (p : Int) then some x else none :=
  rfl

omit [ROps R] in
/-- The locations of a store to the shared array: at most its index, once. -/
theorem Internal.keys_bufWrite (sh : Bufs R [Ty.vec 2]) (i : Int) (x : SmallTensor R h(2)) :
    (Write.sharedKeys (S := S) sh [bufWrite i x]).Nodup ∧
    ∀ k ∈ Write.sharedKeys (S := S) sh [bufWrite i x], k = (0, i) := by
  have e : Write.sharedKeysAll (S := S) (shared := [Ty.vec 2]) [bufWrite (R := R) i x] = [(0, i)] := rfl
  unfold Write.sharedKeys
  rw [e]
  refine ⟨(List.nodup_singleton _).filter _, fun k hk => ?_⟩
  exact List.mem_singleton.mp (List.mem_of_mem_filter hk)

/-- **One level of the tree**: from a state in which the work item `v` holds `a v`, after the two steps of the
level with the stride `s` the work item `v < s` holds `a v + buf[v + s]`, the others what they held, and the
shared array holds the new sums of the work items below `s`. Nothing is stored to the outputs. -/
theorem Internal.level_pair (L : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) (s : Nat)
    (hs : 2 * s ≤ L) (st : GroupState R [Ty.vec 2] S.outs L [.vec 2, .int, .int]) (a : Nat → SmallTensor R h(2)) (p : Nat → Int)
    (hsz : st.sh.1.size = L) (hpv : ∀ v (h : v < L), st.pv[v] = (a v, p v, (v : Int), ())) :
    let st' := ((Prog.step (levelRead (S := S) (s : Int))).seq
      ((Prog.step (levelStore (S := S) (s : Int))).seq Prog.skip)).eval L gdims params bufs g () st
    st'.sh.1.size = L ∧ st'.out = st.out ∧
    (∀ v (h : v < L), st'.pv[v] = (if v < s then Cx.add (a v) (st.sh.1.get (v + s)) else a v, p v, (v : Int), ())) ∧
    (∀ v, v < s → st'.sh.1.get v = Cx.add (a v) (st.sh.1.get (v + s))) := by
  intro st'
  -- the state after the step that reads
  let st1 := (Prog.step (levelRead (S := S) (s : Int))).eval L gdims params bufs g () st
  have hst' : st' = (Prog.step (levelStore (S := S) (s : Int))).eval L gdims params bufs g () st1 := rfl
  have hpv1 : ∀ v (h : v < L), st1.pv[v] = (if v < s then Cx.add (a v) (st.sh.1.get (v + s)) else a v, p v, (v : Int), ()) := by
    intro v h
    rw [show st1.pv[v] = ((Prog.step (levelRead (S := S) (s : Int))).eval L gdims params bufs g () st).pv[v] from rfl,
      Prog.Lemmas.pv_eval_step _ _ _ _ _ _ _ _ v h, hpv v h, Internal.levelRead_eval]
    by_cases hv : v < s
    · have hv' : ((v : Int) < (s : Int)) := by exact_mod_cast hv
      rw [ite_eq_left hv', ite_eq_left hv]
      congr 2
      have : ((v : Int) + (s : Int)) = ((v + s : Nat) : Int) := by push_cast; rfl
      rw [this, BufView.Lemmas.read_natCast _ _ (by rw [hsz]; omega)]
    · have hv' : ¬((v : Int) < (s : Int)) := by exact_mod_cast hv
      rw [ite_eq_right hv', ite_eq_right hv]
  have hws1 : ((List.finRange L).flatMap fun lid : Fin L =>
      (levelRead (S := S) (s : Int)).writes (stepCtx gdims params bufs g () st.sh lid.val) st.pv[lid]) = [] := by
    simp [Internal.levelRead_writes]
  have hsh1 : st1.sh.1.size = L ∧ ∀ q, q < L → st1.sh.1.get q = st.sh.1.get q := by
    refine ⟨?_, fun q hq => ?_⟩
    · exact (Prog.Lemmas.size_sh_eval L gdims params bufs g (Var.here : Var [Ty.vec 2] (.vec 2))
        (Prog.step (levelRead (S := S) (s : Int))) () st).trans hsz
    · have := (Prog.Lemmas.get_sh_step L gdims params bufs g (levelRead (S := S) (s : Int)) () st
        (Var.here : Var [Ty.vec 2] (.vec 2)) q (by show q < st.sh.1.size; rw [hsz]; exact hq)).2
      rw [hws1] at this
      exact this
  have hout1 : st1.out = st.out := by
    rw [show st1.out = ((Prog.step (levelRead (S := S) (s : Int))).eval L gdims params bufs g () st).out from rfl,
      Prog.Lemmas.out_eval_step]
    simp [Internal.levelRead_writes, Write.toOuts]
  -- the step that stores
  have hws2 : ((List.finRange L).flatMap fun lid : Fin L =>
      (levelStore (S := S) (s : Int)).writes (stepCtx gdims params bufs g () st1.sh lid.val) st1.pv[lid])
      = (List.finRange L).flatMap fun lid : Fin L =>
          if lid.val < s then [bufWrite (S := S) (lid.val : Int) (Cx.add (a lid.val) (st.sh.1.get (lid.val + s)))]
          else [] := by
    refine List.flatMap_congr fun lid _ => ?_
    rw [show st1.pv[lid] = st1.pv[lid.val] from rfl, hpv1 lid.val lid.isLt, Internal.levelStore_writes]
    by_cases hv : lid.val < s
    · have hv' : ((lid.val : Int) < (s : Int)) := by exact_mod_cast hv
      rw [ite_eq_left hv', ite_eq_left hv, ite_eq_left hv]; rfl
    · have hv' : ¬((lid.val : Int) < (s : Int)) := by exact_mod_cast hv
      rw [ite_eq_right hv', ite_eq_right hv]
  refine ⟨?_, ?_, fun v h => ?_, fun v hv => ?_⟩
  · rw [hst']
    exact (Prog.Lemmas.size_sh_eval L gdims params bufs g (Var.here : Var [Ty.vec 2] (.vec 2))
      (Prog.step (levelStore (S := S) (s : Int))) () st1).trans hsh1.1
  · rw [hst', Prog.Lemmas.out_eval_step, hout1]
    suffices h : ((List.finRange L).flatMap fun lid : Fin L => Write.toOuts (S := S)
        ((levelStore (S := S) (s : Int)).writes (stepCtx gdims params bufs g () st1.sh lid.val) st1.pv[lid])) = [] by
      rw [h, List.append_nil]
    refine List.flatMap_eq_nil_iff.mpr fun lid _ => ?_
    rw [show st1.pv[lid] = st1.pv[lid.val] from rfl, hpv1 lid.val lid.isLt, Internal.levelStore_writes]
    split <;> simp [Write.toOuts, Var.split]
  · rw [hst', Prog.Lemmas.pv_eval_step _ _ _ _ _ _ _ _ v h, Internal.levelStore_eval]
    exact hpv1 v h
  · have hvL : v < L := by omega
    rw [hst']
    have := (Prog.Lemmas.get_sh_step L gdims params bufs g (levelStore (S := S) (s : Int)) () st1
      (Var.here : Var [Ty.vec 2] (.vec 2)) v (by show v < st1.sh.1.size; rw [hsh1.1]; exact hvL)).2
    rw [hws2] at this
    refine this.trans (Prog.Lemmas.valueAt_of_forall _ _ _ _ (fun w hw y hy => ?_)
      ⟨bufWrite (S := S) (v : Int) (Cx.add (a v) (st.sh.1.get (v + s))), ?_, ?_⟩ _)
    · obtain ⟨lid, _, hw⟩ := List.mem_flatMap.mp hw
      by_cases hl : lid.val < s
      · rw [ite_eq_left hl, List.mem_singleton] at hw
        subst hw
        rw [Internal.at?_bufWrite] at hy
        by_cases he : ((lid.val : Nat) : Int) = (v : Int)
        · have : lid.val = v := by exact_mod_cast he
          rw [ite_eq_left he] at hy
          simp only [Option.some.injEq] at hy
          rw [← hy, this]
        · rw [ite_eq_right he] at hy
          exact absurd hy (by simp)
      · rw [ite_eq_right hl] at hw; exact absurd hw (by simp)
    · exact List.mem_flatMap.mpr ⟨⟨v, hvL⟩, List.mem_finRange _, by rw [ite_eq_left hv]; exact List.mem_singleton.mpr rfl⟩
    · rw [Internal.at?_bufWrite]; simp

/-- **The two steps of a level store to different locations**: the step that reads stores nothing, and in the
step that stores every work item stores at its own index. -/
theorem Internal.level_pair_raceFree (L : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat) (s : Nat)
    (st : GroupState R [Ty.vec 2] S.outs L [.vec 2, .int, .int]) (a : Nat → SmallTensor R h(2)) (p : Nat → Int)
    (hpv : ∀ v (h : v < L), st.pv[v] = (a v, p v, (v : Int), ())) :
    ((Prog.step (levelRead (S := S) (s : Int))).seq
      ((Prog.step (levelStore (S := S) (s : Int))).seq Prog.skip)).RaceFree L gdims params bufs g () st := by
  refine ⟨?_, ?_, trivial⟩
  · show ((List.finRange L).flatMap fun lid : Fin L => Write.sharedKeys (S := S) st.sh
      ((levelRead (S := S) (s : Int)).writes (stepCtx gdims params bufs g () st.sh lid.val) st.pv[lid])).Nodup
    have : ((List.finRange L).flatMap fun lid : Fin L => Write.sharedKeys (S := S) st.sh
        ((levelRead (S := S) (s : Int)).writes (stepCtx gdims params bufs g () st.sh lid.val) st.pv[lid])) = [] :=
      List.flatMap_eq_nil_iff.mpr fun lid _ => by rw [Internal.levelRead_writes]; rfl
    rw [this]; exact List.nodup_nil
  · refine Reduce.Internal.nodup_keys L _ (fun lid => ?_) (fun lid k hk => ?_)
    · show (Write.sharedKeys (S := S) _ ((levelStore (S := S) (s : Int)).writes _
        ((Prog.step (levelRead (S := S) (s : Int))).eval L gdims params bufs g () st).pv[lid.val])).Nodup
      rw [Prog.Lemmas.pv_eval_step _ _ _ _ _ _ _ _ lid.val lid.isLt, hpv lid.val lid.isLt, Internal.levelRead_eval,
        Internal.levelStore_writes]
      split
      · exact (Internal.keys_bufWrite _ _ _).1
      · exact List.nodup_nil
    · have hk' : k ∈ Write.sharedKeys (S := S) _ ((levelStore (S := S) (s : Int)).writes _
          ((Prog.step (levelRead (S := S) (s : Int))).eval L gdims params bufs g () st).pv[lid.val]) := hk
      rw [Prog.Lemmas.pv_eval_step _ _ _ _ _ _ _ _ lid.val lid.isLt, hpv lid.val lid.isLt, Internal.levelRead_eval,
        Internal.levelStore_writes] at hk'
      split at hk'
      · exact (Internal.keys_bufWrite _ _ _).2 k hk'
      · exact absurd hk' (by simp [Write.sharedKeys, Write.sharedKeysAll])

/-- **The halving tree in shared memory computes `Reduce.tree`.** From a state in which the work item `v` of
`2 ^ lg` holds `f v` and the shared array holds these values, after the levels the work item `v` holds
`tree lg f lg v`; nothing is stored to the outputs, and in every step the stores to the shared array go to
different locations. -/
theorem Internal.levels_inv (lg : Nat) (gdims : List Nat) (params : Env R S.params) (bufs : Bufs R S.bufs) (g : Nat)
    (st : GroupState R [Ty.vec 2] S.outs (2 ^ lg) [.vec 2, .int, .int]) (f : Nat → SmallTensor R h(2)) (p : Nat → Int)
    (hsz : st.sh.1.size = 2 ^ lg) (hpv : ∀ v (h : v < 2 ^ lg), st.pv[v] = (f v, p v, (v : Int), ()))
    (hbuf : ∀ v, v < 2 ^ lg → st.sh.1.get v = f v) :
    (levels (S := S) lg).RaceFree (2 ^ lg) gdims params bufs g () st ∧
    ((levels (S := S) lg).eval (2 ^ lg) gdims params bufs g () st).out = st.out ∧
    ∀ v (h : v < 2 ^ lg), ((levels (S := S) lg).eval (2 ^ lg) gdims params bufs g () st).pv[v]
      = (tree lg f lg v, p v, (v : Int), ()) := by
  unfold levels
  have key := Reduce.Internal.seqOf_inv (2 ^ lg) gdims params bufs g ()
    (fun (k : Nat) (st' : GroupState R [Ty.vec 2] S.outs (2 ^ lg) [.vec 2, .int, .int]) =>
      st'.sh.1.size = 2 ^ lg ∧ st'.out = st.out ∧
      (∀ v (h : v < 2 ^ lg), st'.pv[v] = (tree lg f k v, p v, (v : Int), ())) ∧
      (∀ v, v < 2 ^ (lg - k) → st'.sh.1.get v = tree lg f k v))
    (List.ofFn fun lvl : Fin lg =>
      (Prog.step (levelRead (S := S) ((2 : Int) ^ (lg - 1 - lvl.val)))).seq
        ((Prog.step (levelStore (S := S) ((2 : Int) ^ (lg - 1 - lvl.val)))).seq Prog.skip))
    0 st ⟨hsz, rfl, hpv, fun v hv => hbuf v (by simpa using hv)⟩ (fun i hi st' hst' => ?_)
  · rw [List.length_ofFn, Nat.zero_add] at key
    exact ⟨key.1, key.2.2.1, key.2.2.2.1⟩
  · rw [Nat.zero_add] at hst' ⊢
    rw [List.getElem_ofFn]
    have hi' : i < lg := by simpa using hi
    obtain ⟨h1, h2, h3, h4⟩ := hst'
    have hpow : 2 * 2 ^ (lg - 1 - i) = 2 ^ (lg - i) := by
      rw [← Nat.pow_succ']; congr 1; omega
    have hle : 2 ^ (lg - i) ≤ 2 ^ lg := Nat.pow_le_pow_right (by omega) (by omega)
    have hcast : ((2 : Int) ^ (lg - 1 - i)) = ((2 ^ (lg - 1 - i) : Nat) : Int) := by push_cast; rfl
    show Prog.RaceFree _ _ _ _ _ ((Prog.step (levelRead (S := S) ((2 : Int) ^ (lg - 1 - i)))).seq
        ((Prog.step (levelStore (S := S) ((2 : Int) ^ (lg - 1 - i)))).seq Prog.skip)) _ _ ∧ _
    rw [hcast]
    refine ⟨Internal.level_pair_raceFree (2 ^ lg) gdims params bufs g (2 ^ (lg - 1 - i)) st'
      (fun v => tree lg f i v) p h3, ?_⟩
    obtain ⟨g1, g2, g3, g4⟩ := Internal.level_pair (2 ^ lg) gdims params bufs g (2 ^ (lg - 1 - i)) (by omega) st'
      (fun v => tree lg f i v) p h1 h3
    refine ⟨g1, g2.trans h2, fun v h => ?_, fun v hv => ?_⟩
    · rw [g3 v h]
      show _ = ((if v < 2 ^ (lg - 1 - i) then Cx.add (tree lg f i v) (tree lg f i (v + 2 ^ (lg - 1 - i)))
        else tree lg f i v), p v, (v : Int), ())
      by_cases hv : v < 2 ^ (lg - 1 - i)
      · rw [ite_eq_left hv, ite_eq_left hv, h4 _ (by omega)]
      · rw [ite_eq_right hv, ite_eq_right hv]
    · have hv' : v < 2 ^ (lg - 1 - i) := by
        have : lg - (i + 1) = lg - 1 - i := by omega
        rw [this] at hv; exact hv
      rw [g4 v hv', h4 _ (by omega)]
      show _ = (if v < 2 ^ (lg - 1 - i) then Cx.add (tree lg f i v) (tree lg f i (v + 2 ^ (lg - 1 - i)))
        else tree lg f i v)
      rw [ite_eq_left hv']

/-- A store to the output of the kernel. -/
def outWrite {ps bs : List Ty} (i : Int) (x : SmallTensor R h(2)) :
    Write R ([Ty.vec 2] ++ ({ params := ps, bufs := bs, outs := [.vec 2] } : Sig).outs) :=
  { τ := .vec 2, target := .there .here, idx := i, val := x }

/-- **The first step of a lane program**: every work item holds its lane value, the shared array holds the lane
values, nothing is stored to the outputs, and the stores go to different locations. -/
theorem Internal.lanes_step0 (lg : Nat) {ps bs : List Ty} (gdims : List Nat)
    (params : Env R ps) (bufs : Bufs R bs) (g : Nat)
    (s0 : Stmt (stepSig { params := ps, bufs := bs, outs := [.vec 2] } [Ty.vec 2] 0) [.vec 2, .int, .int])
    (lane : Nat → SmallTensor R h(2)) (pval : Nat → Int)
    (h0e : ∀ (sh : Bufs R [Ty.vec 2]) (v : Nat) (a : SmallTensor R h(2)) (p : Int), v < 2 ^ lg →
      s0.eval (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g () sh v)
        (a, p, (v : Int), ()) = (lane v, pval v, (v : Int), ()))
    (h0w : ∀ (sh : Bufs R [Ty.vec 2]) (v : Nat) (a : SmallTensor R h(2)) (p : Int), v < 2 ^ lg →
      s0.writes (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g () sh v)
        (a, p, (v : Int), ()) = [bufWrite (v : Int) (lane v)])
    (st0 : GroupState R [Ty.vec 2] [Ty.vec 2] (2 ^ lg) [.vec 2, .int, .int]) (hsz0 : st0.sh.1.size = 2 ^ lg)
    (hpv0 : ∀ (v : Nat) (h : v < 2 ^ lg), ∃ (a : SmallTensor R h(2)) (p : Int), st0.pv[v] = (a, p, (v : Int), ()))
    (hout0 : st0.out = []) :
    ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0).sh.1.size = 2 ^ lg ∧
    (∀ v (h : v < 2 ^ lg), ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0).pv[v]
      = (lane v, pval v, (v : Int), ())) ∧
    (∀ v, v < 2 ^ lg → ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0).sh.1.get v = lane v) ∧
    ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0).out = [] ∧
    (Prog.step s0).RaceFree (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0 := by
  have hws0 : ((List.finRange (2 ^ lg)).flatMap fun lid : Fin (2 ^ lg) =>
      s0.writes (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g () st0.sh lid.val) st0.pv[lid])
      = (List.finRange (2 ^ lg)).flatMap fun lid : Fin (2 ^ lg) => [bufWrite (lid.val : Int) (lane lid.val)] := by
    refine List.flatMap_congr fun lid _ => ?_
    obtain ⟨a, p, e⟩ := hpv0 lid.val lid.isLt
    rw [show st0.pv[lid] = st0.pv[lid.val] from rfl, e, h0w _ lid.val a p lid.isLt]
  refine ⟨?_, fun v h => ?_, fun v hv => ?_, ?_, ?_⟩
  · exact (Prog.Lemmas.size_sh_eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g (Var.here : Var [Ty.vec 2] (.vec 2))
      (Prog.step s0) () st0).trans hsz0
  · obtain ⟨a, p, e⟩ := hpv0 v h
    rw [Prog.Lemmas.pv_eval_step (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g s0 () st0 v h, e, h0e _ v a p h]
  · have := (Prog.Lemmas.get_sh_step (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g s0 () st0 (Var.here : Var [Ty.vec 2] (.vec 2)) v
      (by show v < st0.sh.1.size; rw [hsz0]; exact hv)).2
    rw [hws0] at this
    refine this.trans (Prog.Lemmas.valueAt_of_forall _ _ _ _ (fun w hw y hy => ?_)
      ⟨bufWrite (v : Int) (lane v), ?_, ?_⟩ _)
    · obtain ⟨lid, _, hw⟩ := List.mem_flatMap.mp hw
      rw [List.mem_singleton] at hw
      subst hw
      rw [Internal.at?_bufWrite] at hy
      by_cases he : ((lid.val : Nat) : Int) = (v : Int)
      · have : lid.val = v := by exact_mod_cast he
        rw [ite_eq_left he] at hy
        simp only [Option.some.injEq] at hy
        rw [← hy, this]
      · rw [ite_eq_right he] at hy
        exact absurd hy (by simp)
    · exact List.mem_flatMap.mpr ⟨⟨v, hv⟩, List.mem_finRange _, List.mem_singleton.mpr rfl⟩
    · rw [Internal.at?_bufWrite]; simp
  · rw [Prog.Lemmas.out_eval_step, hout0, List.nil_append]
    refine List.flatMap_eq_nil_iff.mpr fun lid _ => ?_
    obtain ⟨a, p, e⟩ := hpv0 lid.val lid.isLt
    rw [show st0.pv[lid] = st0.pv[lid.val] from rfl, e, h0w _ lid.val a p lid.isLt]
    simp [bufWrite, Write.toOuts, Var.split]
  · refine Reduce.Internal.nodup_keys (2 ^ lg) _ (fun lid => ?_) (fun lid k hk => ?_)
    · obtain ⟨a, p, e⟩ := hpv0 lid.val lid.isLt
      show (Write.sharedKeys (S := { params := ps, bufs := bs, outs := [.vec 2] }) _ (s0.writes _ st0.pv[lid.val])).Nodup
      rw [e, h0w _ lid.val a p lid.isLt]
      exact (Internal.keys_bufWrite _ _ _).1
    · obtain ⟨a, p, e⟩ := hpv0 lid.val lid.isLt
      have hk' : k ∈ Write.sharedKeys (S := { params := ps, bufs := bs, outs := [.vec 2] }) _ (s0.writes _ st0.pv[lid.val]) := hk
      rw [e, h0w _ lid.val a p lid.isLt] at hk'
      exact (Internal.keys_bufWrite _ _ _).2 k hk'

/-- **What a group of a lane program stores**, from the state with the private variables `(acc, p, v)`, and that
in every step its stores to the shared array go to different locations. -/
theorem Internal.lanes_out_inner (lg : Nat) {ps bs : List Ty} (gdims : List Nat)
    (params : Env R ps) (bufs : Bufs R bs) (g : Nat)
    (s0 s1 : Stmt (stepSig { params := ps, bufs := bs, outs := [.vec 2] } [Ty.vec 2] 0) [.vec 2, .int, .int])
    (lane : Nat → SmallTensor R h(2)) (pval : Nat → Int) (gi : Int)
    (Fn : SmallTensor R h(2) → SmallTensor R h(2))
    (h0e : ∀ (sh : Bufs R [Ty.vec 2]) (v : Nat) (a : SmallTensor R h(2)) (p : Int), v < 2 ^ lg →
      s0.eval (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g () sh v)
        (a, p, (v : Int), ()) = (lane v, pval v, (v : Int), ()))
    (h0w : ∀ (sh : Bufs R [Ty.vec 2]) (v : Nat) (a : SmallTensor R h(2)) (p : Int), v < 2 ^ lg →
      s0.writes (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g () sh v)
        (a, p, (v : Int), ()) = [bufWrite (v : Int) (lane v)])
    (h1w : ∀ (sh : Bufs R [Ty.vec 2]) (v : Nat) (a : SmallTensor R h(2)) (p : Int), v < 2 ^ lg →
      s1.writes (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g () sh v)
        (a, p, (v : Int), ()) = if v < 1 then [outWrite gi (Fn a)] else [])
    (st0 : GroupState R [Ty.vec 2] [Ty.vec 2] (2 ^ lg) [.vec 2, .int, .int]) (hsz0 : st0.sh.1.size = 2 ^ lg)
    (hpv0 : ∀ (v : Nat) (h : v < 2 ^ lg), ∃ (a : SmallTensor R h(2)) (p : Int), st0.pv[v] = (a, p, (v : Int), ()))
    (hout0 : st0.out = []) :
    ((Prog.step s0).seq ((levels lg).seq ((Prog.step s1).seq Prog.skip))).RaceFree
      (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0 ∧
    (((Prog.step s0).seq ((levels lg).seq ((Prog.step s1).seq Prog.skip))).eval
      (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0).out
      = [{ τ := .vec 2, target := .here, idx := gi, val := Fn (tree lg lane lg 0) }] := by
  obtain ⟨hsz1, hpv1, hbuf1, hout1, hrf0⟩ := Internal.lanes_step0 lg gdims params bufs g s0 lane pval h0e h0w st0
    hsz0 hpv0 hout0
  obtain ⟨hrfL, hout2, hpv2⟩ := Internal.levels_inv (S := { params := ps, bufs := bs, outs := [.vec 2] }) lg gdims params bufs g
    ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0) lane pval hsz1 hpv1 hbuf1
  have hw1 : ∀ lid : Fin (2 ^ lg), s1.writes (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g ()
      ((levels lg).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0)).sh
        lid.val)
      ((levels lg).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0)).pv[lid]
      = if lid.val < 1 then [outWrite gi (Fn (tree lg lane lg lid.val))] else [] := by
    intro lid
    rw [show ((levels lg).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g ()
      st0)).pv[lid] = ((levels lg).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs
      g () st0)).pv[lid.val] from rfl, hpv2 lid.val lid.isLt, h1w _ lid.val _ _ lid.isLt]
  refine ⟨⟨hrf0, hrfL, ?_, trivial⟩, ?_⟩
  · -- the last step stores to the output only
    have : ((List.finRange (2 ^ lg)).flatMap fun lid : Fin (2 ^ lg) => Write.sharedKeys (S := { params := ps, bufs := bs, outs := [.vec 2] })
        ((levels lg).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0)).sh
        (s1.writes (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g ()
          ((levels lg).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0)).sh
            lid.val)
          ((levels lg).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g ()
            st0)).pv[lid])) = [] := by
      refine List.flatMap_eq_nil_iff.mpr fun lid _ => ?_
      rw [hw1 lid]
      split <;> rfl
    show List.Nodup _
    rw [this]; exact List.nodup_nil
  · rw [Prog.Lemmas.eval_seq, Prog.Lemmas.eval_seq, Prog.Lemmas.eval_seq, Prog.Lemmas.eval_skip,
      Prog.Lemmas.out_eval_step, hout2, hout1, List.nil_append]
    have : ((List.finRange (2 ^ lg)).flatMap fun lid : Fin (2 ^ lg) => Write.toOuts (S := { params := ps, bufs := bs, outs := [.vec 2] })
        (s1.writes (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g ()
          ((levels lg).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st0)).sh
            lid.val)
          ((levels lg).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () ((Prog.step s0).eval (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g ()
            st0)).pv[lid]))
        = (List.finRange (2 ^ lg)).flatMap fun lid : Fin (2 ^ lg) =>
            if lid.val < 1 then [({ τ := .vec 2, target := .here, idx := gi, val := Fn (tree lg lane lg lid.val) } :
              Write R [Ty.vec 2])] else [] := by
      refine List.flatMap_congr fun lid _ => ?_
      rw [hw1 lid]
      split <;> simp [outWrite, Write.toOuts, Var.split]
    rw [this]
    exact Reduce.Internal.flatMap_first (fun v => [({ τ := .vec 2, target := .here, idx := gi, val := Fn (tree lg lane lg v) } :
      Write R [Ty.vec 2])]) (2 ^ lg) (Nat.pos_of_ne_zero (by positivity))

/-- **What a group of a lane program stores.** A program of the shape of `sumLanes`: a first step
in which the work item `v` computes its lane value `lane v` and stores it to the shared array, the levels of the
tree, and a last step in which the first work item stores its sum at `gi` of the output. The group stores one
value: the sum of the tree of the lane values, `tree lg lane lg 0`; and in every step its stores to the shared
array go to different locations. -/
theorem Internal.lanes_out (lg : Nat) {ps bs : List Ty} (gdims : List Nat)
    (params : Env R ps) (bufs : Bufs R bs) (g : Nat)
    (s0 s1 : Stmt (stepSig { params := ps, bufs := bs, outs := [.vec 2] } [Ty.vec 2] 0) [.vec 2, .int, .int])
    (lane : Nat → SmallTensor R h(2)) (pval : Nat → Int) (gi : Int)
    (Fn : SmallTensor R h(2) → SmallTensor R h(2))
    (h0e : ∀ (sh : Bufs R [Ty.vec 2]) (v : Nat) (a : SmallTensor R h(2)) (p : Int), v < 2 ^ lg →
      s0.eval (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g () sh v)
        (a, p, (v : Int), ()) = (lane v, pval v, (v : Int), ()))
    (h0w : ∀ (sh : Bufs R [Ty.vec 2]) (v : Nat) (a : SmallTensor R h(2)) (p : Int), v < 2 ^ lg →
      s0.writes (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g () sh v)
        (a, p, (v : Int), ()) = [bufWrite (v : Int) (lane v)])
    (h1w : ∀ (sh : Bufs R [Ty.vec 2]) (v : Nat) (a : SmallTensor R h(2)) (p : Int), v < 2 ^ lg →
      s1.writes (stepCtx (S := { params := ps, bufs := bs, outs := [.vec 2] }) gdims params bufs g () sh v)
        (a, p, (v : Int), ()) = if v < 1 then [outWrite gi (Fn a)] else [])
    (st : GroupState R [Ty.vec 2] [Ty.vec 2] (2 ^ lg) [.int]) (hsz : st.sh.1.size = 2 ^ lg)
    (hpv : ∀ (v : Nat) (h : v < 2 ^ lg), st.pv[v] = ((v : Int), ())) (hout : st.out = []) :
    (Prog.letMut (Expr.zeroOf Ty.int) (Prog.letMut (Expr.zeroOf (Ty.vec 2))
        ((Prog.step s0).seq ((levels lg).seq ((Prog.step s1).seq Prog.skip))))).RaceFree
      (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st ∧
    ((Prog.letMut (Expr.zeroOf Ty.int) (Prog.letMut (Expr.zeroOf (Ty.vec 2))
        ((Prog.step s0).seq ((levels lg).seq ((Prog.step s1).seq Prog.skip))))).eval
      (S := { params := ps, bufs := bs, outs := [.vec 2] }) (2 ^ lg) gdims params bufs g () st).out
      = [{ τ := .vec 2, target := .here, idx := gi, val := Fn (tree lg lane lg 0) }] := by
  rw [Prog.Lemmas.out_eval_letMut, Prog.Lemmas.out_eval_letMut]
  refine Internal.lanes_out_inner lg gdims params bufs g s0 s1 lane pval gi Fn h0e h0w h1w _ hsz (fun v h => ?_) hout
  simp only [Fin.getElem_fin, Vector.getElem_ofFn]
  exact ⟨_, _, by rw [hpv v h]⟩

/-! ### The general lane program -/

/-- What the first step of a complex lane program computes: the fold of the update, from `0`. -/
theorem Internal.stepU_eval (lg : Nat) {ps bs : List Ty}
    (cnt : Expr (stepSig (sigC ps bs) [Ty.vec 2] 0) [.vec 2, .int, .int] .int)
    (upd : Expr (stepSig (sigC ps bs) [Ty.vec 2] 0) [.int, .vec 2, .int, .int] (.vec 2))
    (gdims : List Nat) (params : Env R ps) (bufs : Bufs R bs) (g : Nat) (C : Int → Int)
    (U : Int → Int → SmallTensor R h(2) → SmallTensor R h(2))
    (hc : ∀ (sh : Bufs R [Ty.vec 2]) (lid : Nat) (ρ : Env R [.vec 2, .int, .int]),
      cnt.eval (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid) ρ = C ρ.2.2.1)
    (hu : ∀ (sh : Bufs R [Ty.vec 2]) (lid : Nat) (ρ : Env R [.int, .vec 2, .int, .int]),
      upd.eval (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid) ρ = U ρ.2.2.2.1 ρ.1 ρ.2.1)
    (sh : Bufs R [Ty.vec 2]) (lid : Nat) (a : SmallTensor R h(2)) (p : Int) (v : Nat) :
    (stepU lg ps bs cnt upd).eval (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid)
        (a, p, (v : Int), ())
      = (forLoop 0 (C (v : Int)).toNat (fun i acc => U (v : Int) i acc) 0, (g : Int) * 2 ^ lg + v, (v : Int), ()) := by
  simp only [stepU, Stmt.eval, Expr.eval, hc, hu]
  simp only [Env.get, Env.set, IBin.eval, stepCtx, Env.append, Reduce.Internal.axisIndex_one]
  have key := NumLean.KernelLang.Lemmas.forLoop_fold_fst_dep 0 (C (v : Int) - 0).toNat
    (fun (ρ : Int × Int × Unit) i (acc : SmallTensor R h(2)) => U ρ.2.1 i acc)
    (SmallTensor.const (litNatVal 0), (g : Int) * 2 ^ lg + (v : Int), (v : Int), ())
  rw [Int.sub_zero] at key ⊢
  exact key

/-- What the first step of a complex lane program stores: the lane value, to the shared array. -/
theorem Internal.stepU_writes (lg : Nat) {ps bs : List Ty}
    (cnt : Expr (stepSig (sigC ps bs) [Ty.vec 2] 0) [.vec 2, .int, .int] .int)
    (upd : Expr (stepSig (sigC ps bs) [Ty.vec 2] 0) [.int, .vec 2, .int, .int] (.vec 2))
    (gdims : List Nat) (params : Env R ps) (bufs : Bufs R bs) (g : Nat) (C : Int → Int)
    (U : Int → Int → SmallTensor R h(2) → SmallTensor R h(2))
    (hc : ∀ (sh : Bufs R [Ty.vec 2]) (lid : Nat) (ρ : Env R [.vec 2, .int, .int]),
      cnt.eval (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid) ρ = C ρ.2.2.1)
    (hu : ∀ (sh : Bufs R [Ty.vec 2]) (lid : Nat) (ρ : Env R [.int, .vec 2, .int, .int]),
      upd.eval (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid) ρ = U ρ.2.2.2.1 ρ.1 ρ.2.1)
    (sh : Bufs R [Ty.vec 2]) (lid : Nat) (a : SmallTensor R h(2)) (p : Int) (v : Nat) :
    (stepU lg ps bs cnt upd).writes (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid)
        (a, p, (v : Int), ())
      = [bufWrite (v : Int) (forLoop 0 (C (v : Int)).toNat (fun i acc => U (v : Int) i acc) 0)] := by
  simp only [stepU, Stmt.writes, Stmt.eval, Expr.eval, hc, hu]
  simp only [Env.get, Env.set, IBin.eval, stepCtx, Env.append, Reduce.Internal.axisIndex_one]
  have k1 := NumLean.KernelLang.Lemmas.forLoop_fold_fst_dep 0 (C (v : Int) - 0).toNat
    (fun (ρ : Int × Int × Unit) i (acc : SmallTensor R h(2)) => U ρ.2.1 i acc)
    (SmallTensor.const (litNatVal 0), (g : Int) * 2 ^ lg + (v : Int), (v : Int), ())
  have k2 := NumLean.KernelLang.Lemmas.forLoop_writes_nil
    (γ := Write R (stepSig (sigC ps bs) [Ty.vec 2] 0).outs) 0 (C (v : Int) - 0).toNat
    (fun i (ρ : SmallTensor R h(2) × Int × Int × Unit) => (U ρ.2.2.1 i ρ.1, ρ.2))
    (SmallTensor.const (litNatVal 0), (g : Int) * 2 ^ lg + (v : Int), (v : Int), ())
  rw [Int.sub_zero] at k1 k2
  simp only [List.nil_append, Int.sub_zero]
  refine (congrArg (· ++ _) (congrArg Prod.snd k2)).trans ?_
  refine (congrArg (fun L : SmallTensor R h(2) × Int × Int × Unit =>
    [({ τ := .vec 2, target := .here, idx := L.2.2.1, val := L.1 } : Write R ([Ty.vec 2] ++ [Ty.vec 2]))]) k1).trans ?_
  rfl

/-- What the last step of a complex lane program stores: the lane `0` stores the value of `fin` at the index of
the group. -/
theorem Internal.stepV_writes {ps bs : List Ty}
    (fin : Expr (stepSig (sigC ps bs) [Ty.vec 2] 0) [.vec 2, .int, .int] (.vec 2))
    (gdims : List Nat) (params : Env R ps) (bufs : Bufs R bs)
    (g : Nat) (Fn : SmallTensor R h(2) → SmallTensor R h(2))
    (hf : ∀ (sh : Bufs R [Ty.vec 2]) (lid : Nat) (ρ : Env R [.vec 2, .int, .int]),
      fin.eval (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid) ρ = Fn ρ.1)
    (sh : Bufs R [Ty.vec 2]) (lid : Nat) (a : SmallTensor R h(2)) (p : Int) (v : Nat) :
    (stepV ps bs fin).writes (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid)
        (a, p, (v : Int), ())
      = if v < 1 then [outWrite (g : Int) (Fn a)] else [] := by
  simp only [stepV, Stmt.writes, Expr.eval, Env.get, Cmp.evalInt, hf]
  simp only [stepCtx, Env.append, Reduce.Internal.axisIndex_one]
  by_cases h : v < 1
  · have h' : ((v : Int) < 1) := by exact_mod_cast h
    simp only [h', h, decide_true, Bool.cond_true, ite_true]; rfl
  · have h' : ¬((v : Int) < 1) := by exact_mod_cast h
    simp only [h', h, decide_false, Bool.cond_false, ite_false]

/-- **A group of a general complex lane program**: its stores to the shared array go to different locations in
every step, and it stores one value to the output, at the index of the group: `Fn` of the halving tree over the
values of its `2 ^ lg` lanes, each the fold of the update from `0`. In every model. -/
theorem Internal.body_group (lg : Nat) {ps bs : List Ty}
    (cnt : Expr (stepSig (sigC ps bs) [Ty.vec 2] 0) [.vec 2, .int, .int] .int)
    (upd : Expr (stepSig (sigC ps bs) [Ty.vec 2] 0) [.int, .vec 2, .int, .int] (.vec 2))
    (fin : Expr (stepSig (sigC ps bs) [Ty.vec 2] 0) [.vec 2, .int, .int] (.vec 2))
    (gdims : List Nat) (params : Env R ps) (bufs : Bufs R bs) (g : Nat) (C : Int → Int)
    (U : Int → Int → SmallTensor R h(2) → SmallTensor R h(2)) (Fn : SmallTensor R h(2) → SmallTensor R h(2))
    (hc : ∀ (sh : Bufs R [Ty.vec 2]) (lid : Nat) (ρ : Env R [.vec 2, .int, .int]),
      cnt.eval (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid) ρ = C ρ.2.2.1)
    (hu : ∀ (sh : Bufs R [Ty.vec 2]) (lid : Nat) (ρ : Env R [.int, .vec 2, .int, .int]),
      upd.eval (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid) ρ = U ρ.2.2.2.1 ρ.1 ρ.2.1)
    (hf : ∀ (sh : Bufs R [Ty.vec 2]) (lid : Nat) (ρ : Env R [.vec 2, .int, .int]),
      fin.eval (stepCtx (R := R) gdims (S := sigC ps bs) params bufs g () sh lid) ρ = Fn ρ.1)
    (st : GroupState R [Ty.vec 2] [Ty.vec 2] (2 ^ lg) [.int]) (hsz : st.sh.1.size = 2 ^ lg)
    (hpv : ∀ (v : Nat) (h : v < 2 ^ lg), st.pv[v] = ((v : Int), ())) (hout : st.out = []) :
    (body lg ps bs cnt upd fin).RaceFree (S := sigC ps bs) (2 ^ lg) gdims params bufs g () st ∧
    ((body lg ps bs cnt upd fin).eval (S := sigC ps bs) (2 ^ lg) gdims params bufs g () st).out
      = [{ τ := .vec 2, target := .here, idx := (g : Int),
           val := Fn (tree lg (fun v => forLoop 0 (C (v : Int)).toNat (fun i acc => U (v : Int) i acc) 0) lg 0) }] :=
  Internal.lanes_out lg (ps := ps) (bs := bs) gdims params bufs g
    (stepU lg ps bs cnt upd) (stepV ps bs fin) _ (fun v => (g : Int) * 2 ^ lg + (v : Int)) (g : Int) Fn
    (fun sh v a p _ => Internal.stepU_eval lg cnt upd gdims params bufs g C U hc hu sh v a p v)
    (fun sh v a p _ => Internal.stepU_writes lg cnt upd gdims params bufs g C U hc hu sh v a p v)
    (fun sh v a p _ => Internal.stepV_writes fin gdims params bufs g Fn hf sh v a p v) st hsz hpv hout

omit [ROps R] in
/-- The private variables of the work item `v` of a group of `2 ^ lg` work items, at the start: its index. -/
theorem Internal.initPv (lg : Nat) (v : Nat) (h : v < 2 ^ lg) :
    (Vector.ofFn fun lid : Fin (2 ^ lg) => axisEnvFrom (R := R) [2 ^ lg] lid.val 1 0)[v] = ((v : Int), ()) := by
  rw [Vector.getElem_ofFn]
  show ((((v / 1) % 2 ^ lg : Nat) : Int), ()) = _
  rw [Nat.div_one, Nat.mod_eq_of_lt h]

omit [ROps R] in
/-- **The scalars of a store of a pair to the output**: the real part at `2 i`, the imaginary part at
`2 i + 1`. -/
theorem Internal.scalarsAt_pair (i : Int) (v : SmallTensor R h(2)) :
    Write.scalarsAt 0 ({ τ := .vec 2, target := .here, idx := i, val := v } : Write R [Ty.vec 2])
      = (List.range 2).map fun c : Nat => ((2 : Int) * i + (c : Int), Cx.part c v) := by
  simp [Write.scalarsAt, Var.idx, List.finRange, List.range, List.range.loop, Cx.part, Cx.re, Cx.im, HTuple.numel]

omit [ROps R] in
/-- **Stores of pairs at the indices of their groups are independent**, for every output size. -/
theorem Internal.independent_pairs (G m : Nat) (V : Nat → SmallTensor R h(2)) :
    Stores.Independent m ((List.range G).flatMap fun g : Nat => (List.range 2).map fun c : Nat =>
      ((2 : Int) * (g : Int) + (c : Int), Cx.part c (V g))) := by
  refine Stores.Lemmas.independent_of_inj G (fun _ => 2) (fun g c => (2 : Int) * (g : Int) + (c : Int)) _
    fun g s g' s' _ hs _ hs' _ he => ?_
  constructor <;> omega

end Cx.Lanes

namespace Cx

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]

/-- The real part of the tree on pairs is the real tree of the real parts. -/
theorem Internal.re_tree (lg : Nat) (f : Nat → SmallTensor R h(2)) : ∀ (k v : Nat),
    re (tree lg f k v) = Reduce.tree lg (fun v => re (f v)) k v
  | 0, _ => rfl
  | k + 1, v => by
    show re (if v < 2 ^ (lg - 1 - k) then add (tree lg f k v) (tree lg f k (v + 2 ^ (lg - 1 - k))) else tree lg f k v)
      = (if v < 2 ^ (lg - 1 - k) then Reduce.tree lg (fun v => re (f v)) k v
          + Reduce.tree lg (fun v => re (f v)) k (v + 2 ^ (lg - 1 - k)) else Reduce.tree lg (fun v => re (f v)) k v)
    split
    · rw [add, Lemmas.re_mk, Internal.re_tree lg f k v, Internal.re_tree lg f k _]
    · exact Internal.re_tree lg f k v

/-- The imaginary part of the tree on pairs is the real tree of the imaginary parts. -/
theorem Internal.im_tree (lg : Nat) (f : Nat → SmallTensor R h(2)) : ∀ (k v : Nat),
    im (tree lg f k v) = Reduce.tree lg (fun v => im (f v)) k v
  | 0, _ => rfl
  | k + 1, v => by
    show im (if v < 2 ^ (lg - 1 - k) then add (tree lg f k v) (tree lg f k (v + 2 ^ (lg - 1 - k))) else tree lg f k v)
      = (if v < 2 ^ (lg - 1 - k) then Reduce.tree lg (fun v => im (f v)) k v
          + Reduce.tree lg (fun v => im (f v)) k (v + 2 ^ (lg - 1 - k)) else Reduce.tree lg (fun v => im (f v)) k v)
    split
    · rw [add, Lemmas.im_mk, Internal.im_tree lg f k v, Internal.im_tree lg f k _]
    · exact Internal.im_tree lg f k v

/-! ### `csumLanesN` -/

/-- **A group of `csumLanesN`**: its stores to the shared array go to different locations in every step, and it
stores one pair to the output, at the index of the group: the halving tree over the lane sums of its `2 ^ lg`
lanes, each the sum of the entries of the layout at its row-major positions. In every model. -/
theorem Internal.csumLanesN_group (lg r : Nat) (n P : Int) (f : Nat → Int) (x : BufView R (.vec 2)) (G g : Nat) :
    (csumLanesN lg r).body.RaceFree (R := R) (csumLanesN lg r).groupSize [G]
      (n, (P, Env.ints f (3 * r + 1))) (x, ()) g () (csumLanesN lg r).initState ∧
    (csumLanesN lg r).evalGroup (R := R) (n, (P, Env.ints f (3 * r + 1))) (x, ()) [G] g
      = [{ τ := .vec 2, target := .here, idx := (g : Int),
           val := tree lg (fun v => laneSumF x (Axes.posZ f r 0 (2 * r)) n P ((g : Int) * 2 ^ lg + (v : Int))) lg 0 }] := by
  unfold Kernel.evalGroup
  refine Lanes.Internal.body_group lg (ps := Lanes.psDot (3 * r + 1)) (bs := [.vec 2]) _ _ _ [G]
    (n, (P, Env.ints f (3 * r + 1))) (x, ()) g
    (fun v => (n - ((g : Int) * 2 ^ lg + v) + P - 1).tdiv P)
    (fun v j acc => add acc (x.read (Axes.posZ f r 0 (2 * r) ((g : Int) * 2 ^ lg + v + j * P))))
    (fun a => a)
    (fun sh lid ρ => ?_) (fun sh lid ρ => ?_) (fun sh lid ρ => rfl) _ rfl (fun v h => Lanes.Internal.initPv lg v h) rfl
  · simp only [Lanes.dotCount, Expr.eval, Env.get, IBin.eval, stepCtx, Env.append, Reduce.Internal.axisIndex_one]
  · refine (Expr.Lemmas.eval_cadd _ _ _ _).trans ?_
    have he : (Lanes.dotEntry lg (3 * r + 1) [.vec 2]).eval
        (stepCtx (R := R) [G] (S := Lanes.sigC (Lanes.psDot (3 * r + 1)) [.vec 2])
          (n, (P, Env.ints f (3 * r + 1))) (x, ()) g () sh lid) ρ
        = (g : Int) * 2 ^ lg + ρ.2.2.2.1 + ρ.1 * P := by
      simp only [Lanes.dotEntry, Expr.eval, Env.get, IBin.eval, stepCtx, Env.append, Reduce.Internal.axisIndex_one]
    have hx := Expr.Lemmas.eval_posAt
      (stepCtx (R := R) [G] (S := Lanes.sigC (Lanes.psDot (3 * r + 1)) [.vec 2])
        (n, (P, Env.ints f (3 * r + 1))) (x, ()) g () sh lid) ρ r (3 * r + 1) 0 (2 * r)
      (by omega) (by omega) Lanes.liftDot f (fun k hk => Env.Lemmas.get_ints (R := R) (3 * r + 1) k hk f)
      (Lanes.dotEntry lg (3 * r + 1) [.vec 2])
    rw [he] at hx
    exact congrArg (fun a => add ρ.2.1 (x.read a)) hx

/-- The stores of a launch of `csumLanesN` to the output: for every group, the two parts of its sum at `2 g` and
`2 g + 1`. -/
theorem Internal.outStores_csumLanesN (lg r : Nat) (n P : Int) (f : Nat → Int) (x : BufView R (.vec 2)) (G : Nat) :
    (csumLanesN lg r).outStores (R := R) (n, (P, Env.ints f (3 * r + 1))) (x, ()) [G] 0
      = (List.range G).flatMap fun g : Nat => (List.range 2).map fun c : Nat =>
          ((2 : Int) * (g : Int) + (c : Int), part c
            (tree lg (fun v => laneSumF x (Axes.posZ f r 0 (2 * r)) n P ((g : Int) * 2 ^ lg + (v : Int))) lg 0)) := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine List.flatMap_congr fun g _ => ?_
  rw [(Internal.csumLanesN_group lg r n P f x G g).2]
  exact (List.flatMap_singleton _ _).trans (Lanes.Internal.scalarsAt_pair _ _)

/-- **The launch of `csumLanesN` is independent**, for every input, layout, grid of groups and output size. -/
theorem Internal.csumLanesN_independent (lg r : Nat) (n P : Int) (f : Nat → Int) (x : BufView R (.vec 2)) (G m : Nat) :
    (csumLanesN lg r).Independent (R := R) (n, (P, Env.ints f (3 * r + 1))) (x, ()) [G] m := by
  refine Kernel.Lemmas.independent_of (fun g _ => (Internal.csumLanesN_group lg r n P f x G g).1) ?_
  rw [Internal.outStores_csumLanesN]
  exact Lanes.Internal.independent_pairs G m _

/-! ### `cdotLanesN` -/

/-- **A group of `cdotLanesN`**: it stores, at its index, the halving tree over the lane dot products of its
`2 ^ lg` lanes; its stores to the shared array go to different locations in every step. In every model. -/
theorem Internal.cdotLanesN_group (lg r : Nat) (n P : Int) (f : Nat → Int) (x y : BufView R (.vec 2)) (G g : Nat) :
    (cdotLanesN lg r).body.RaceFree (R := R) (cdotLanesN lg r).groupSize [G]
      (n, (P, Env.ints f (4 * r + 2))) (x, (y, ())) g () (cdotLanesN lg r).initState ∧
    (cdotLanesN lg r).evalGroup (R := R) (n, (P, Env.ints f (4 * r + 2))) (x, (y, ())) [G] g
      = [{ τ := .vec 2, target := .here, idx := (g : Int),
           val := tree lg (fun v => laneDotF x y (Axes.posZ f r 0 (2 * r)) (Axes.posZ f r 0 (3 * r + 1)) n P
             ((g : Int) * 2 ^ lg + (v : Int))) lg 0 }] := by
  unfold Kernel.evalGroup
  refine Lanes.Internal.body_group lg (ps := Lanes.psDot (4 * r + 2)) (bs := [.vec 2, .vec 2]) _ _ _ [G]
    (n, (P, Env.ints f (4 * r + 2))) (x, (y, ())) g
    (fun v => (n - ((g : Int) * 2 ^ lg + v) + P - 1).tdiv P)
    (fun v j acc => muladd acc (conj (x.read (Axes.posZ f r 0 (2 * r) ((g : Int) * 2 ^ lg + v + j * P))))
      (y.read (Axes.posZ f r 0 (3 * r + 1) ((g : Int) * 2 ^ lg + v + j * P))))
    (fun a => a)
    (fun sh lid ρ => ?_) (fun sh lid ρ => ?_) (fun sh lid ρ => rfl) _ rfl (fun v h => Lanes.Internal.initPv lg v h) rfl
  · simp only [Lanes.dotCount, Expr.eval, Env.get, IBin.eval, stepCtx, Env.append, Reduce.Internal.axisIndex_one]
  · refine (Expr.Lemmas.eval_cmuladd _ _ _ _ _).trans ?_
    rw [Expr.Lemmas.eval_cconj]
    have he : (Lanes.dotEntry lg (4 * r + 2) [.vec 2, .vec 2]).eval
        (stepCtx (R := R) [G] (S := Lanes.sigC (Lanes.psDot (4 * r + 2)) [.vec 2, .vec 2])
          (n, (P, Env.ints f (4 * r + 2))) (x, (y, ())) g () sh lid) ρ
        = (g : Int) * 2 ^ lg + ρ.2.2.2.1 + ρ.1 * P := by
      simp only [Lanes.dotEntry, Expr.eval, Env.get, IBin.eval, stepCtx, Env.append, Reduce.Internal.axisIndex_one]
    have hx := Expr.Lemmas.eval_posAt
      (stepCtx (R := R) [G] (S := Lanes.sigC (Lanes.psDot (4 * r + 2)) [.vec 2, .vec 2])
        (n, (P, Env.ints f (4 * r + 2))) (x, (y, ())) g () sh lid) ρ r (4 * r + 2) 0 (2 * r)
      (by omega) (by omega) Lanes.liftDot f (fun k hk => Env.Lemmas.get_ints (R := R) (4 * r + 2) k hk f)
      (Lanes.dotEntry lg (4 * r + 2) [.vec 2, .vec 2])
    have hy := Expr.Lemmas.eval_posAt
      (stepCtx (R := R) [G] (S := Lanes.sigC (Lanes.psDot (4 * r + 2)) [.vec 2, .vec 2])
        (n, (P, Env.ints f (4 * r + 2))) (x, (y, ())) g () sh lid) ρ r (4 * r + 2) 0 (3 * r + 1)
      (by omega) (by omega) Lanes.liftDot f (fun k hk => Env.Lemmas.get_ints (R := R) (4 * r + 2) k hk f)
      (Lanes.dotEntry lg (4 * r + 2) [.vec 2, .vec 2])
    rw [he] at hx hy
    exact congrArg₂ (fun a b => muladd ρ.2.1 (conj (x.read a)) (y.read b)) hx hy

/-- The stores of a launch of `cdotLanesN` to the output: for every group, the two parts of its value at `2 g`
and `2 g + 1`. -/
theorem Internal.outStores_cdotLanesN (lg r : Nat) (n P : Int) (f : Nat → Int) (x y : BufView R (.vec 2)) (G : Nat) :
    (cdotLanesN lg r).outStores (R := R) (n, (P, Env.ints f (4 * r + 2))) (x, (y, ())) [G] 0
      = (List.range G).flatMap fun g : Nat => (List.range 2).map fun c : Nat =>
          ((2 : Int) * (g : Int) + (c : Int), part c
            (tree lg (fun v => laneDotF x y (Axes.posZ f r 0 (2 * r)) (Axes.posZ f r 0 (3 * r + 1)) n P
              ((g : Int) * 2 ^ lg + (v : Int))) lg 0)) := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine List.flatMap_congr fun g _ => ?_
  rw [(Internal.cdotLanesN_group lg r n P f x y G g).2]
  exact (List.flatMap_singleton _ _).trans (Lanes.Internal.scalarsAt_pair _ _)

/-- **The launch of `cdotLanesN` is independent**, for every input, layouts, grid of groups and output size. -/
theorem Internal.cdotLanesN_independent (lg r : Nat) (n P : Int) (f : Nat → Int) (x y : BufView R (.vec 2)) (G m : Nat) :
    (cdotLanesN lg r).Independent (R := R) (n, (P, Env.ints f (4 * r + 2))) (x, (y, ())) [G] m := by
  refine Kernel.Lemmas.independent_of (fun g _ => (Internal.cdotLanesN_group lg r n P f x y G g).1) ?_
  rw [Internal.outStores_cdotLanesN]
  exact Lanes.Internal.independent_pairs G m _

/-! ### `cgemvLanesN` -/

/-- **A group of `cgemvLanesN`**: the row of its index: it stores, there, `alpha` times the halving tree over the
lanes of the row. In every model. `f` gives the integers of the layout of `A` (`3 ra + 1`) followed by those of
the layout of `x` (`3 rx + 1`). -/
theorem Internal.cgemvLanesN_group (conjA : Bool) (lg ra rx : Nat) (K : Int) (alpha : SmallTensor R h(2)) (f : Nat → Int)
    (A x : BufView R (.vec 2)) (G g : Nat) :
    (cgemvLanesN conjA lg ra rx).body.RaceFree (R := R) (cgemvLanesN conjA lg ra rx).groupSize [G]
      (K, (alpha, Env.ints f (3 * ra + 1 + (3 * rx + 1)))) (A, (x, ())) g () (cgemvLanesN conjA lg ra rx).initState ∧
    (cgemvLanesN conjA lg ra rx).evalGroup (R := R) (K, (alpha, Env.ints f (3 * ra + 1 + (3 * rx + 1))))
        (A, (x, ())) [G] g
      = [{ τ := .vec 2, target := .here, idx := (g : Int),
           val := mul alpha (tree lg (fun v => rowLane conjA A x (Axes.posZ f ra 0 (2 * ra))
             (Axes.posZ f rx (3 * ra + 1) (3 * ra + 1 + 2 * rx)) K (2 ^ lg) (g : Int) (v : Int)) lg 0) }] := by
  unfold Kernel.evalGroup
  refine Lanes.Internal.body_group lg (ps := Lanes.psGemv (3 * ra + 1 + (3 * rx + 1))) (bs := [.vec 2, .vec 2]) _ _ _ [G]
    (K, (alpha, Env.ints f (3 * ra + 1 + (3 * rx + 1)))) (A, (x, ())) g
    (fun v => (K - v + 2 ^ lg - 1).tdiv (2 ^ lg))
    (fun v j acc => muladd acc
      (conjIf conjA (A.read (Axes.posZ f ra 0 (2 * ra) ((g : Int) * K + (v + j * 2 ^ lg)))))
      (x.read (Axes.posZ f rx (3 * ra + 1) (3 * ra + 1 + 2 * rx) (v + j * 2 ^ lg))))
    (fun a => mul alpha a)
    (fun sh lid ρ => rfl) (fun sh lid ρ => ?_) (fun sh lid ρ => ?_) _ rfl (fun v h => Lanes.Internal.initPv lg v h) rfl
  · refine (Expr.Lemmas.eval_cmuladd _ _ _ _ _).trans ?_
    rw [Expr.Lemmas.eval_cconjIf]
    have hc : (Lanes.gemvCol lg (3 * ra + 1 + (3 * rx + 1))).eval
        (stepCtx (R := R) [G] (S := Lanes.sigC (Lanes.psGemv (3 * ra + 1 + (3 * rx + 1))) [.vec 2, .vec 2])
          (K, (alpha, Env.ints f (3 * ra + 1 + (3 * rx + 1)))) (A, (x, ())) g () sh lid) ρ
        = ρ.2.2.2.1 + ρ.1 * 2 ^ lg := by
      simp only [Lanes.gemvCol, Expr.eval, Env.get, IBin.eval]
    have he : (Expr.ibin .add (.ibin .mul (.gaxis 1 0) (.param (.there .here)))
          (Lanes.gemvCol lg (3 * ra + 1 + (3 * rx + 1)))).eval
        (stepCtx (R := R) [G] (S := Lanes.sigC (Lanes.psGemv (3 * ra + 1 + (3 * rx + 1))) [.vec 2, .vec 2])
          (K, (alpha, Env.ints f (3 * ra + 1 + (3 * rx + 1)))) (A, (x, ())) g () sh lid) ρ
        = (g : Int) * K + (ρ.2.2.2.1 + ρ.1 * 2 ^ lg) := by
      simp only [Lanes.gemvCol, Expr.eval, Env.get, IBin.eval, stepCtx, Env.append, Reduce.Internal.axisIndex_one]
    have hA := Expr.Lemmas.eval_posAt
      (stepCtx (R := R) [G] (S := Lanes.sigC (Lanes.psGemv (3 * ra + 1 + (3 * rx + 1))) [.vec 2, .vec 2])
        (K, (alpha, Env.ints f (3 * ra + 1 + (3 * rx + 1)))) (A, (x, ())) g () sh lid) ρ ra
      (3 * ra + 1 + (3 * rx + 1)) 0 (2 * ra)
      (by omega) (by omega) Lanes.liftGemv f
      (fun k hk => Env.Lemmas.get_ints (R := R) (3 * ra + 1 + (3 * rx + 1)) k hk f)
      (.ibin .add (.ibin .mul (.gaxis 1 0) (.param (.there .here))) (Lanes.gemvCol lg (3 * ra + 1 + (3 * rx + 1))))
    have hX := Expr.Lemmas.eval_posAt
      (stepCtx (R := R) [G] (S := Lanes.sigC (Lanes.psGemv (3 * ra + 1 + (3 * rx + 1))) [.vec 2, .vec 2])
        (K, (alpha, Env.ints f (3 * ra + 1 + (3 * rx + 1)))) (A, (x, ())) g () sh lid) ρ rx
      (3 * ra + 1 + (3 * rx + 1)) (3 * ra + 1) (3 * ra + 1 + 2 * rx)
      (by omega) (by omega) Lanes.liftGemv f
      (fun k hk => Env.Lemmas.get_ints (R := R) (3 * ra + 1 + (3 * rx + 1)) k hk f)
      (Lanes.gemvCol lg (3 * ra + 1 + (3 * rx + 1)))
    rw [he] at hA
    rw [hc] at hX
    exact congrArg₂ (fun a b => muladd ρ.2.1 (conjIf conjA (A.read a)) (x.read b)) hA hX
  · exact Expr.Lemmas.eval_cmul _ _ _ _

/-- The stores of a launch of `cgemvLanesN` to the output: for every row, the two parts of its value at `2 g`
and `2 g + 1`. -/
theorem Internal.outStores_cgemvLanesN (conjA : Bool) (lg ra rx : Nat) (K : Int) (alpha : SmallTensor R h(2))
    (f : Nat → Int) (A x : BufView R (.vec 2)) (G : Nat) :
    (cgemvLanesN conjA lg ra rx).outStores (R := R) (K, (alpha, Env.ints f (3 * ra + 1 + (3 * rx + 1))))
        (A, (x, ())) [G] 0
      = (List.range G).flatMap fun g : Nat => (List.range 2).map fun c : Nat =>
          ((2 : Int) * (g : Int) + (c : Int), part c
            (mul alpha (tree lg (fun v => rowLane conjA A x (Axes.posZ f ra 0 (2 * ra))
              (Axes.posZ f rx (3 * ra + 1) (3 * ra + 1 + 2 * rx)) K (2 ^ lg) (g : Int) (v : Int)) lg 0))) := by
  unfold Kernel.outStores Kernel.stores
  rw [List.flatMap_assoc]
  refine List.flatMap_congr fun g _ => ?_
  rw [(Internal.cgemvLanesN_group conjA lg ra rx K alpha f A x G g).2]
  exact (List.flatMap_singleton _ _).trans (Lanes.Internal.scalarsAt_pair _ _)

/-- **The launch of `cgemvLanesN` is independent**, for every input, layouts, number of rows and output size. -/
theorem Internal.cgemvLanesN_independent (conjA : Bool) (lg ra rx : Nat) (K : Int) (alpha : SmallTensor R h(2))
    (f : Nat → Int) (A x : BufView R (.vec 2)) (G m : Nat) :
    (cgemvLanesN conjA lg ra rx).Independent (R := R) (K, (alpha, Env.ints f (3 * ra + 1 + (3 * rx + 1))))
      (A, (x, ())) [G] m := by
  refine Kernel.Lemmas.independent_of (fun g _ => (Internal.cgemvLanesN_group conjA lg ra rx K alpha f A x G g).1) ?_
  rw [Internal.outStores_cgemvLanesN]
  exact Lanes.Internal.independent_pairs G m _

end Cx

end NumLean.KernelLang
