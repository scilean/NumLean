/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Complex.PairMap
public import NumLean.Kernel.Complex.ReprLemmas
public import NumLean.Kernel.OfFn.Internal.Rules

/-!
# The step lemmas of `compile_ofFn` for a complex scalar

A complex scalar `z : K` of a body is kept as its two parts, two scalar nodes with the values `RCOps.re z` and
`RCOps.im z` (`ComplexPairMapArith R K`: the operations of `K` are given, part by part, by real formulas).

* `cxRe…`, `cxIm…`: the parts of each operation from the parts of its operands;
* `cxReLoad`, `cxImLoad`: the parts of an entry of a captured tensor, loads of its flat storage (`Cx.flatPairs`);
* `cxRet`, `cxLet`, `cxStmt`: a local of type `K` is a local `real[2]`: the body `b[z]` at `z = Cx.ofPair p` for the local `p`;
* `cxDiv`, `cxAbs`, `cxFoldl`: equations that the translator rewrites with, so that an operand that occurs several times in
  a formula is a `let`, and a fold of complex scalars is a fold of pairs.
-/

@[expose] public section

namespace NumLean.KernelLang.Compile

open NumLean.Tensor NumLean.IndexType

section Parts

variable {R K : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig}
  {Γ : List Ty} {c : Ctx R S} {ρ : Env R Γ}

/-! ### Pairs -/

theorem Lemmas.cxPairRe {a : Expr S Γ .real} (z : K) (ha : a.eval c ρ = RCOps.re z) :
    a.eval c ρ = (Cx.toPair z : SmallTensor R h(2)).getFlat ⟨0, by decide⟩ :=
  ha.trans (Cx.Lemmas.re_toPair z).symm

theorem Lemmas.cxPairIm {a : Expr S Γ .real} (z : K) (ha : a.eval c ρ = RCOps.im z) :
    a.eval c ρ = (Cx.toPair z : SmallTensor R h(2)).getFlat ⟨1, by decide⟩ :=
  ha.trans (Cx.Lemmas.im_toPair z).symm

theorem Lemmas.cxReOfPair (K : Type) [RCOps R K] {a : Expr S Γ .real} (p : SmallTensor R h(2))
    (ha : a.eval c ρ = p.getFlat ⟨0, by decide⟩) : a.eval c ρ = RCOps.re (Cx.ofPair p : K) :=
  ha.trans (RCOps.re_make _ _).symm

theorem Lemmas.cxImOfPair (K : Type) [RCOps R K] [ComplexPairMapArith R K] {a : Expr S Γ .real}
    (p : SmallTensor R h(2)) (ha : a.eval c ρ = p.getFlat ⟨1, by decide⟩) :
    a.eval c ρ = RCOps.im (Cx.ofPair p : K) :=
  ha.trans (ComplexPairOps.im_make _ _).symm

/-- The value of a kernel of pairs is the pair of `z`, so its scalar is `z`. -/
theorem Lemmas.cxOut {p : SmallTensor R h(2)} {z : K} (h : p = Cx.toPair z) : (Cx.ofPair p : K) = z := by
  rw [h, Cx.Lemmas.ofPair_toPair]

/-! ### The parts of the operations -/

theorem Lemmas.cxReMake {a : Expr S Γ .real} (x y : R) (ha : a.eval c ρ = x) :
    a.eval c ρ = RCOps.re (RCOps.make x y : K) := ha.trans (RCOps.re_make _ _).symm

variable [ComplexPairMapArith R K]

theorem Lemmas.cxImMake {a : Expr S Γ .real} (x y : R) (ha : a.eval c ρ = y) :
    a.eval c ρ = RCOps.im (RCOps.make x y : K) := ha.trans (ComplexPairOps.im_make _ _).symm

theorem Lemmas.cxReAdd {a b : Expr S Γ .real} (z w : K) (ha : a.eval c ρ = RCOps.re z) (hb : b.eval c ρ = RCOps.re w) :
    (Expr.rbin .add a b).eval c ρ = RCOps.re (z + w) := (add ha hb).trans (ComplexPairArith.re_add z w).symm

theorem Lemmas.cxImAdd {a b : Expr S Γ .real} (z w : K) (ha : a.eval c ρ = RCOps.im z) (hb : b.eval c ρ = RCOps.im w) :
    (Expr.rbin .add a b).eval c ρ = RCOps.im (z + w) := (add ha hb).trans (ComplexPairArith.im_add z w).symm

theorem Lemmas.cxReSub {a b : Expr S Γ .real} (z w : K) (ha : a.eval c ρ = RCOps.re z) (hb : b.eval c ρ = RCOps.re w) :
    (Expr.rbin .sub a b).eval c ρ = RCOps.re (z - w) := (sub ha hb).trans (ComplexPairArith.re_sub z w).symm

theorem Lemmas.cxImSub {a b : Expr S Γ .real} (z w : K) (ha : a.eval c ρ = RCOps.im z) (hb : b.eval c ρ = RCOps.im w) :
    (Expr.rbin .sub a b).eval c ρ = RCOps.im (z - w) := (sub ha hb).trans (ComplexPairArith.im_sub z w).symm

omit [ComplexPairMapArith R K] in
theorem Lemmas.cxReExp [ComplexPairExpArith R K] {a b : Expr S Γ .real} (z : K) (ha : a.eval c ρ = RCOps.re z)
    (hb : b.eval c ρ = RCOps.im z) :
    (Expr.rbin .mul (Expr.runa .exp a) (Expr.runa .cos b)).eval c ρ = RCOps.re (RCOps.cexp z) :=
  (mul (exp ha) (cos hb)).trans (ComplexPairExpArith.re_cexp z).symm

omit [ComplexPairMapArith R K] in
theorem Lemmas.cxImExp [ComplexPairExpArith R K] {a b : Expr S Γ .real} (z : K) (ha : a.eval c ρ = RCOps.re z)
    (hb : b.eval c ρ = RCOps.im z) :
    (Expr.rbin .mul (Expr.runa .exp a) (Expr.runa .sin b)).eval c ρ = RCOps.im (RCOps.cexp z) :=
  (mul (exp ha) (sin hb)).trans (ComplexPairExpArith.im_cexp z).symm

theorem Lemmas.cxReNeg {a : Expr S Γ .real} (z : K) (ha : a.eval c ρ = RCOps.re z) :
    (Expr.runa .neg a).eval c ρ = RCOps.re (-z) := (neg ha).trans (ComplexPairMapArith.re_neg z).symm

theorem Lemmas.cxImNeg {a : Expr S Γ .real} (z : K) (ha : a.eval c ρ = RCOps.im z) :
    (Expr.runa .neg a).eval c ρ = RCOps.im (-z) := (neg ha).trans (ComplexPairMapArith.im_neg z).symm

theorem Lemmas.cxReStar {a : Expr S Γ .real} (z : K) (ha : a.eval c ρ = RCOps.re z) :
    a.eval c ρ = RCOps.re (star z) := ha.trans (ComplexPairArith.re_star z).symm

theorem Lemmas.cxImStar {a : Expr S Γ .real} (z : K) (ha : a.eval c ρ = RCOps.im z) :
    (Expr.runa .neg a).eval c ρ = RCOps.im (star z) := (neg ha).trans (ComplexPairArith.im_star z).symm

theorem Lemmas.cxReMul {a a' b b' : Expr S Γ .real} (z w : K) (ha : a.eval c ρ = RCOps.re z)
    (ha' : a'.eval c ρ = RCOps.im z) (hb : b.eval c ρ = RCOps.re w) (hb' : b'.eval c ρ = RCOps.im w) :
    (Expr.rbin .sub (.rbin .mul a b) (.rbin .mul a' b')).eval c ρ = RCOps.re (z * w) :=
  (sub (mul ha hb) (mul ha' hb')).trans (ComplexPairArith.re_mul z w).symm

theorem Lemmas.cxImMul {a a' b b' : Expr S Γ .real} (z w : K) (ha : a.eval c ρ = RCOps.re z)
    (ha' : a'.eval c ρ = RCOps.im z) (hb : b.eval c ρ = RCOps.re w) (hb' : b'.eval c ρ = RCOps.im w) :
    (Expr.rbin .add (.rbin .mul a b') (.rbin .mul a' b)).eval c ρ = RCOps.im (z * w) :=
  (add (mul ha hb') (mul ha' hb)).trans (ComplexPairArith.im_mul z w).symm

theorem Lemmas.cxReSMul {a b : Expr S Γ .real} (r : R) (z : K) (ha : a.eval c ρ = r) (hb : b.eval c ρ = RCOps.re z) :
    (Expr.rbin .mul a b).eval c ρ = RCOps.re (r • z) := (mul ha hb).trans (ComplexPairArith.re_smul r z).symm

theorem Lemmas.cxImSMul {a b : Expr S Γ .real} (r : R) (z : K) (ha : a.eval c ρ = r) (hb : b.eval c ρ = RCOps.im z) :
    (Expr.rbin .mul a b).eval c ρ = RCOps.im (r • z) := (mul ha hb).trans (ComplexPairArith.im_smul r z).symm

omit [RCOps R K] [ComplexPairMapArith R K] in
/-- A part (`f` is `RCOps.re` or `RCOps.im`) of a branch. -/
theorem Lemmas.cxIte (f : K → R) {p : Prop} [inst : Decidable p] {e : Expr S Γ .bool} {a b : Expr S Γ .real} {x y : K}
    (he : e.eval c ρ = @decide p inst) (ha : a.eval c ρ = f x) (hb : b.eval c ρ = f y) :
    (Expr.select e a b).eval c ρ = f (@_root_.ite _ p inst x y) := by
  rw [ite he ha hb]; cases inst <;> rfl

omit [RCOps R K] [ComplexPairMapArith R K] in
/-- A part of a branch that uses its hypothesis. -/
theorem Lemmas.cxDite (f : K → R) {p : Prop} [inst : Decidable p] {e : Expr S Γ .bool} {a b : Expr S Γ .real}
    {x : p → K} {y : ¬p → K} (he : e.eval c ρ = @decide p inst) (ha : ∀ h, a.eval c ρ = f (x h))
    (hb : ∀ h, b.eval c ρ = f (y h)) : (Expr.select e a b).eval c ρ = f (@_root_.dite _ p inst x y) := by
  rw [dite he ha hb]; cases inst <;> rfl

/-! ### Equations to rewrite with -/

/-- The quotient as a product with the inverse of the divisor, whose denominator is computed once. -/
theorem Lemmas.cxDiv (z w : K) :
    z / w = (let d : R := RCOps.re w * RCOps.re w + RCOps.im w * RCOps.im w
             let q : K := RCOps.make (RCOps.re w / d) (-RCOps.im w / d)
             z * q) := by
  show z / w = z * RCOps.make _ _
  rw [← RCOps.make_re_im (z / w), ← RCOps.make_re_im (z * RCOps.make _ _)]
  simp only [ComplexPairMapArith.re_div, ComplexPairMapArith.im_div, ComplexPairArith.re_mul, ComplexPairArith.im_mul,
    RCOps.re_make, ComplexPairOps.im_make]

/-- The modulus as the scaled hypot of the moduli of the parts, each computed once. -/
theorem Lemmas.cxAbs (z : K) :
    RCOps.cabs z = (let a : R := ROps.abs (RCOps.re z)
                    let b : R := ROps.abs (RCOps.im z)
                    CMap.absAB a b) := ComplexPairMapArith.cabs_eq z

omit [ComplexPairMapArith R K] in
/-- A fold of complex scalars as a fold of pairs. -/
theorem Lemmas.cxFoldl {n : Nat} (g : K → Fin n → K) (init : K) :
    Fin.foldl n g init
      = Cx.ofPair (Fin.foldl n (fun (p : SmallTensor R h(2)) i => Cx.toPair (g (Cx.ofPair p) i)) (Cx.toPair init)) := by
  induction n generalizing init with
  | zero => rw [Fin.foldl_zero, Fin.foldl_zero, Cx.Lemmas.ofPair_toPair]
  | succ n ih =>
    rw [Fin.foldl_succ, Fin.foldl_succ, ih, Cx.Lemmas.ofPair_toPair]

omit [ComplexPairMapArith R K] [ROps R] [RCOps R K] in
/-- The value of a statement that sets a variable, rewritten. -/
theorem Lemmas.stmtCast [ROps R] {τ : Ty} {v : Var Γ τ} {s : Stmt S Γ} {x y : τ.denote R}
    (hs : s.eval c ρ = Env.set v x ρ) (h : x = y) : s.eval c ρ = Env.set v y ρ := h ▸ hs

end Parts

/-! ### Conditions on booleans -/

section Bool

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {Γ : List Ty}
  {c : Ctx R S} {ρ : Env R Γ}

theorem Lemmas.boolIsNaN {a : Expr S Γ .real} {x : R} (ha : a.eval c ρ = x) :
    (CMap.isNaNPrim.call (a, PUnit.unit)).eval c ρ = ROps.isNaN x := by
  rw [Prim.Lemmas.eval_call]; subst ha; rfl

theorem Lemmas.boolIsInf {a : Expr S Γ .real} {x : R} (ha : a.eval c ρ = x) :
    (CMap.isInfPrim.call (a, PUnit.unit)).eval c ρ = ROps.isInf x := by
  rw [Prim.Lemmas.eval_call]; subst ha; rfl

theorem Lemmas.boolBeq {a b : Expr S Γ .real} {x y : R} (ha : a.eval c ρ = x) (hb : b.eval c ρ = y) :
    (Expr.rcmp .eq a b).eval c ρ = (x == y) := by subst ha hb; rfl

theorem Lemmas.boolOr {a b : Expr S Γ .bool} {x y : Bool} (ha : a.eval c ρ = x) (hb : b.eval c ρ = y) :
    (Expr.or a b).eval c ρ = (x || y) := by subst ha hb; rfl

theorem Lemmas.boolAnd {a b : Expr S Γ .bool} {x y : Bool} (ha : a.eval c ρ = x) (hb : b.eval c ρ = y) :
    (Expr.and a b).eval c ρ = (x && y) := by subst ha hb; rfl

theorem Lemmas.boolNot {a : Expr S Γ .bool} {x : Bool} (ha : a.eval c ρ = x) :
    (Expr.not a).eval c ρ = (!x) := by subst ha; rfl

/-- A boolean that the caller computes, a parameter: its `toNat`, compared with `1`. -/
theorem Lemmas.boolOfNat {a b : Expr S Γ .int} {x : Bool} (ha : a.eval c ρ = ((x.toNat : Nat) : Int))
    (hb : b.eval c ρ = ((1 : Nat) : Int)) : (Expr.icmp .eq a b).eval c ρ = x := by
  show (a.eval c ρ == b.eval c ρ) = _
  rw [ha, hb]; cases x <;> rfl

/-- The condition `b = true` of a boolean `b`. -/
theorem Lemmas.boolEqTrue {a : Expr S Γ .bool} {x : Bool} [inst : Decidable (x = true)] (ha : a.eval c ρ = x) :
    a.eval c ρ = @decide (x = true) inst := by
  rw [ha]; cases x <;> simp

end Bool

/-! ### Loads -/

section Load

variable {R K Rs Ks : Type} [ROps R] [RCOps R K] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt]
  [ArrayType Rs R] [ArrayType Ks K] [HasDefaultFlatRepr R Rs] [HasDefaultFlatRepr K Ks] [PairStorage R K Rs Ks]
  {S : Sig} {Γ : List Ty} {c : Ctx R S} {ρ : Env R Γ}

/-- A complex tensor over any index type as an input buffer: the flat storage of its parts (`Cx.flatPairs`), no copy on packed
buffers. A call and not inlined: the storage of the parts comes from a branch (`Internal.bufferToPairs`), which the compiler would
leave before the test of the size in `KernelOps.loopOr`, and a small map would pay for it. The call holds its tensor (it puts the
storage into the `AnyBuf`), so a launch in place finds the storage unshared. -/
@[reducible, specialize] def AnyBuf.ofComplex {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI]
    [TensorIndexType I nI q sh] (x : Tensor K I) : AnyBuf R .real :=
  AnyBuf.ofTensor (Cx.flatPairs (R := R) (flatT x))

/-- A load of the flat storage of a complex tensor: the scalar `2 * toFin t + k`. -/
theorem Lemmas.cxLoad {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI] [TensorIndexType I nI q sh]
    (b : Var S.bufs .real) (x : Tensor K I)
    (hb : c.bufs.get b = (AnyBuf.ofComplex (R := R) x).view) {e : Expr S Γ .int} {t : I}
    (he : e.eval c ρ = ((toFin t).val : Int)) (k : Nat) (hk : k < 2) :
    (Expr.load b (.ibin .add (.ibin .mul (.litInt 2) e) (.litInt (k : Int)))).eval c ρ
      = (Cx.flatPairs (R := R) (flatT x))[(⟨2 * (toFin t).val + k, by have := (toFin t).isLt; omega⟩ : Fin (nI * 2))] := by
  have hpos : 2 * (toFin t).val + k < nI * 2 := by have := (toFin t).isLt; omega
  show (c.bufs.get b).read ((2 : Int) * e.eval c ρ + (k : Int)) = _
  rw [hb, he]
  have hcast : ((2 : Int) * ((toFin t).val : Int) + (k : Int)) = ((2 * (toFin t).val + k : Nat) : Int) := by
    push_cast; rfl
  rw [hcast, BufView.Lemmas.read_natCast _ _ hpos]
  show (if h : 2 * (toFin t).val + k < nI * 2 then
      (Cx.flatPairs (R := R) (flatT x))[(⟨_, h⟩ : Fin (nI * 2))] else 0) = _
  simp only [hpos, ↓reduceDIte]

/-- **The real part of an entry of a captured complex tensor** `x[t]`. -/
theorem Lemmas.cxReLoad {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI] [TensorIndexType I nI q sh]
    (b : Var S.bufs .real) (x : Tensor K I)
    (hb : c.bufs.get b = (AnyBuf.ofComplex (R := R) x).view) {e : Expr S Γ .int} {t : I}
    (he : e.eval c ρ = ((toFin t).val : Int)) :
    (Expr.load b (.ibin .add (.ibin .mul (.litInt 2) e) (.litInt 0))).eval c ρ = RCOps.re x[t] :=
  (cxLoad b x hb he 0 (by decide)).trans (Cx.Lemmas.getElem_flatPairs_re (flatT x) (toFin t))

/-- **The imaginary part of an entry of a captured complex tensor** `x[t]`. -/
theorem Lemmas.cxImLoad {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI] [TensorIndexType I nI q sh]
    (b : Var S.bufs .real) (x : Tensor K I)
    (hb : c.bufs.get b = (AnyBuf.ofComplex (R := R) x).view) {e : Expr S Γ .int} {t : I}
    (he : e.eval c ρ = ((toFin t).val : Int)) :
    (Expr.load b (.ibin .add (.ibin .mul (.litInt 2) e) (.litInt 1))).eval c ρ = RCOps.im x[t] :=
  (cxLoad b x hb he 1 (by decide)).trans (Cx.Lemmas.getElem_flatPairs_im (flatT x) (toFin t))

end Load

end NumLean.KernelLang.Compile
