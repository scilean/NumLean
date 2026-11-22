module

public import NumLean.Kernel.Host.MapAuto
public import NumLean.Kernel.Host.Internal.MapRun
public import NumLean.Interface.Spec.LayoutMapLemmas

/-!
# The element-wise maps of `Float32` and `Float64`: the proofs

The theorems about `Host/MapAuto.lean`, listed in `Host/MapAutoLemmas.lean`:

* `Host.Lemmas.leaf_eval`, `mem_rangeNat_leaf`, `rangeNatInv_leaf`: a layout of one axis of stride `1` reads the
  entries `o, …, o + e - 1` in order;
* `Host.Lemmas.mapRange_eq_tensorMap`, `mapRange_eq_tensorZip`: the compiled steps of the node of a tree that
  computes `f` are the map (zip) of `f` through such a layout;
* `Host.Lemmas.tensorMapAuto_eq`, `tensorZipAuto_eq`: the dispatches are NumLean's loops;
* `Host.Lemmas.tensorKernelOpsAuto32_eq`, `…64_eq`: the structures are the instances.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.Lemmas

open NumLean.Tensor NumLean.KernelLang.Host.Ops NumLean.KernelLang.Host.MapRun NumLean.KernelLang.Host.MapRun.Lemmas

/-! ### Layouts of one axis -/

/-- The position of the index `i` in a layout of one axis. -/
theorem leaf_eval {e n : Nat} (l : Layout (.leaf e) h(n)) (i : Nat) :
    (l.eval (HTuple.leaf i)).toScalar = (Layout.offZ l).toNat + i * (stride1 l).toNat := by
  obtain ⟨⟨off, st⟩, hl⟩ := l
  cases off with | leaf o =>
  cases st with | leaf s =>
  cases s with | leaf s =>
  simp [FinHTupleMap.eval, HTupleMap.eval, Layout.offZ, stride1, HTuple.toScalar, HTuple.dot]
  rfl

/-- An index of one axis is a number below the extent. -/
theorem fin_leaf {e : Nat} (i : FinHTuple (h(e) : Shape .leaf)) : ∃ j, j < e ∧ i.val = HTuple.leaf j := by
  obtain ⟨v, hv⟩ := i
  cases v with
  | leaf j => exact ⟨j, by simpa using hv, rfl⟩

/-- **The positions of a layout of one axis of stride `1`**: `o, …, o + e - 1`. -/
theorem mem_rangeNat_leaf {e n : Nat} (l : Layout (.leaf e) h(n)) (hs : stride1 l = 1) (p : Nat) :
    p ∈ l.rangeNat ↔ (Layout.offZ l).toNat ≤ p ∧ p < (Layout.offZ l).toNat + e := by
  constructor
  · rintro ⟨i, rfl⟩
    obtain ⟨j, hj, he⟩ := fin_leaf i
    simp only
    rw [he, leaf_eval, hs]
    simp only [Int.toNat_one, Nat.mul_one]
    omega
  · intro h
    refine ⟨⟨HTuple.leaf (p - (Layout.offZ l).toNat), by simp; omega⟩, ?_⟩
    simp only
    rw [leaf_eval, hs]
    simp only [Int.toNat_one, Nat.mul_one]
    omega

/-- **The index of a position of a layout of one axis of stride `1`** is the position less the offset, and so is
read by another such layout at its offset plus that. -/
theorem rangeNatInv_leaf {e n m : Nat} (l : Layout (.leaf e) h(n)) (hs : stride1 l = 1) (l' : Layout (.leaf e) h(m))
    (hs' : stride1 l' = 1) (p : Nat) (hp : p ∈ l.rangeNat) :
    (l'.eval (l.rangeNatInv p hp).val).toScalar = (Layout.offZ l').toNat + (p - (Layout.offZ l).toNat) := by
  have hspec : (l.eval (l.rangeNatInv p hp).val).toScalar = p := Classical.choose_spec hp
  obtain ⟨j, _, he⟩ := fin_leaf (l.rangeNatInv p hp)
  rw [he, leaf_eval, hs] at hspec
  rw [he, leaf_eval, hs']
  simp only [Int.toNat_one, Nat.mul_one] at hspec ⊢
  omega

variable {R : Type} {nb : Nat} [ByteRepr R nb] [NeZero nb] [ROps R] [HasDefaultFlatRepr R (Buffer R)]
  {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [MapSteps R] [MapRunner R]

open Classical in
omit [ROps R] in
/-- An entry of `ArrayType.tensorMap`: `f` of the entry inside the layout. -/
theorem getElem_tensorMap {r : Rank} {n : Nat} {shape : Shape r} (f : R → R) (xs : R^[n])
    (xmap : Layout shape h(n)) (hx : xmap.Injective) (p : Fin n) :
    (ArrayType.tensorMap f xs xmap hx)[p] = if _h : p.val ∈ xmap.rangeNat then f xs[p] else xs[p] := by
  unfold ArrayType.tensorMap Vector.tensorMap
  rw [Tensor.Lemmas.getElem_ofVector]
  refine (Layout.Lemmas.getElem_map xmap _ _ hx p.val p.isLt).trans ?_
  split <;> (rw [Tensor.Lemmas.getElem_toVector]; rfl)

/-! ### The compiled steps of a tree -/

omit [MapRunner R] in
/-- **The compiled steps of the node of a tree that computes `f` are the map of `f`** through a layout of one axis
of stride `1`. -/
theorem mapRange_eq_tensorMap {np : Nat} (f : R → R) (k : MapExpr R 1 np) (params : Fin np → R)
    (hk : IsMap₁ k params f) (hnd : (compile k).rootOk = true) {e n : Nat} (xs : R^[n])
    (xmap : Layout (.leaf e) h(n)) (hx : xmap.Injective) (hs : stride1 xmap = 1) (C : Nat) :
    mapRange (Rt := Rt) params (compile k) xs noBuf (Layout.offZ xmap).toNat 0 e C
      = ArrayType.tensorMap f xs xmap hx := by
  ext p
  rw [← rd_of_lt _ p.val p.isLt, rd_mapRange params _ hnd xs noBuf _ 0 e C p.val p.isLt, getElem_tensorMap]
  unfold target
  split
  · next h =>
    rw [dite_eq_left ((mem_rangeNat_leaf xmap hs p.val).mpr h), compile_eval, rd_of_lt _ p.val p.isLt]
    refine Eq.trans ?_ (hk (fun _ => xs[p]))
    congr 1
    funext i
    rw [Subsingleton.elim i 0]
    rfl
  · next h =>
    rw [dite_eq_right (fun hm => h ((mem_rangeNat_leaf xmap hs p.val).mp hm))]
    exact rd_of_lt _ p.val p.isLt

open Classical in
omit [ROps R] in
/-- An entry of `ArrayType.tensorZip`: `f` of the two entries inside the layout. -/
theorem getElem_tensorZip {r : Rank} {m n : Nat} {shape : Shape r} (f : R → R → R) (xs : R^[n])
    (xmap : Layout shape h(n)) (hx : xmap.Injective) (ys : R^[m]) (ymap : Layout shape h(m)) (p : Fin n) :
    (ArrayType.tensorZip f xs xmap hx ys ymap)[p]
      = if h : p.val ∈ xmap.rangeNat then
          f xs[p] (ys.toVector[(ymap.eval (xmap.rangeNatInv p.val h).val).toScalar]'
            (FinHTupleMap.Lemmas.eval_toScalar_lt_fin ymap _))
        else xs[p] := by
  unfold ArrayType.tensorZip Vector.tensorZip
  rw [Tensor.Lemmas.getElem_ofVector]
  refine (Layout.Lemmas.getElem_map xmap _ _ hx p.val p.isLt).trans ?_
  split <;> (rw [Tensor.Lemmas.getElem_toVector xs]; rfl)

omit [MapRunner R] in
/-- **The compiled steps of the node of a tree that computes `f` are the zip of `f`** through two layouts of one
axis of stride `1`. -/
theorem mapRange_eq_tensorZip {np : Nat} (f : R → R → R) (k : MapExpr R 2 np) (params : Fin np → R)
    (hk : IsMap₂ k params f) (hnd : (compile k).rootOk = true) {e n m : Nat} (xs : R^[n])
    (xmap : Layout (.leaf e) h(n)) (hx : xmap.Injective) (hs : stride1 xmap = 1) (ys : R^[m])
    (ymap : Layout (.leaf e) h(m)) (hs' : stride1 ymap = 1) (C : Nat) :
    mapRange (Rt := Rt) params (compile k) xs ys (Layout.offZ xmap).toNat (Layout.offZ ymap).toNat e C
      = ArrayType.tensorZip f xs xmap hx ys ymap := by
  ext p
  rw [← rd_of_lt _ p.val p.isLt, rd_mapRange params _ hnd xs ys _ _ e C p.val p.isLt, getElem_tensorZip]
  unfold target
  split
  · next h =>
    have hm : p.val ∈ xmap.rangeNat := (mem_rangeNat_leaf xmap hs p.val).mpr h
    rw [dite_eq_left hm, compile_eval, rd_of_lt _ p.val p.isLt]
    have hy := rangeNatInv_leaf xmap hs ymap hs' p.val hm
    have hyl : (Layout.offZ ymap).toNat + (p.val - (Layout.offZ xmap).toNat) < m := by
      rw [← hy]; exact FinHTupleMap.Lemmas.eval_toScalar_lt_fin ymap _
    have hyi : ((Layout.offZ ymap).toNat : Int) + ((p.val : Int) - ((Layout.offZ xmap).toNat : Int))
        = (((Layout.offZ ymap).toNat + (p.val - (Layout.offZ xmap).toNat) : Nat) : Int) := by omega
    rw [hyi, rd_of_lt _ _ hyl]
    refine Eq.trans ?_ (hk ![xs[p], ys.toVector[(ymap.eval (xmap.rangeNatInv p.val hm).val).toScalar]'
      (FinHTupleMap.Lemmas.eval_toScalar_lt_fin ymap _)])
    congr 1
    funext i
    match i with
    | ⟨0, _⟩ => rfl
    | ⟨1, _⟩ =>
      simp only [Fin.isValue, Fin.mk_one, Matrix.cons_val_one, Matrix.cons_val_zero, Nat.one_ne_zero, ↓reduceIte]
      rw [Tensor.Lemmas.getElem_toVector]
      exact congrArg (fun q : Fin m => ys[q]) (Fin.ext hy.symm)
  · next h =>
    have hm : p.val ∉ xmap.rangeNat := fun hm => h ((mem_rangeNat_leaf xmap hs p.val).mp hm)
    rw [dite_eq_right hm]
    exact rd_of_lt _ p.val p.isLt

/-! ### The dispatches -/

omit [ROps R] in
/-- A node worth the compiled steps has a root that stores. -/
theorem rootOk_of_worth {nv np : Nat} {small big e : Nat} {nd : Node R nv np} (h : nd.worth small big e = true) :
    nd.rootOk = true := by
  unfold Node.worth at h
  simp only [Bool.and_eq_true] at h
  exact h.1.1

/-- **The dispatch of a map is NumLean's loop**: the same tensor. -/
theorem tensorMapAuto_eq (small big C : Nat) {np : Nat} (f : R → R) (k : MapExpr R 1 np) (params : Fin np → R)
    (hk : IsMap₁ k params f) {r : Rank} {n : Nat} {shape : Shape r} (xs : R^[n]) (xmap : Layout shape h(n))
    (hx : xmap.Injective) :
    tensorMapAuto (Rt := Rt) small big C f k params xs xmap hx = Buffer.tensorMap f xs xmap hx := by
  unfold tensorMapAuto
  split
  · split
    · next h =>
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
      rw [MapRunner.run_eq]
      exact mapRange_eq_tensorMap f k params hk (rootOk_of_worth h.2) xs _ _ h.1.2 C
    · rfl
  · rfl

/-- **The dispatch of a zip is NumLean's loop**: the same tensor. -/
theorem tensorZipAuto_eq (small big C : Nat) {np : Nat} (f : R → R → R) (k : MapExpr R 2 np) (params : Fin np → R)
    (hk : IsMap₂ k params f) {r : Rank} {m n : Nat} {shape : Shape r} (xs : R^[n]) (xmap : Layout shape h(n))
    (hx : xmap.Injective) (ys : R^[m]) (ymap : Layout shape h(m)) :
    tensorZipAuto (Rt := Rt) small big C f k params xs xmap hx ys ymap = Buffer.tensorZip f xs xmap hx ys ymap := by
  unfold tensorZipAuto
  split
  · split
    · next h =>
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
      rw [MapRunner.run_eq]
      exact mapRange_eq_tensorZip f k params hk (rootOk_of_worth h.2) xs _ _ h.1.1.2 ys _ h.1.2 C
    · rfl
  · rfl

end NumLean.KernelLang.Host.Lemmas

namespace NumLean.KernelLang.Host.Lemmas

/-- **The element-wise maps of `Float32` of the host are the instance of `Float32`.** -/
theorem tensorKernelOpsAuto32_eq : tensorKernelOpsAuto32 = instTensorKernelOpsBufferFloat32 := by
  unfold tensorKernelOpsAuto32 instTensorKernelOpsBufferFloat32 instTensorKernelOpsBuffer
    Internal.instTensorKernelOpsBuffer
  congr
  · funext np f k params hk r n shape xs xmap hx
    exact tensorMapAuto_eq _ _ _ f k params hk xs xmap hx
  · funext np f k params hk r m n shape xs xmap hx ys ymap
    exact tensorZipAuto_eq _ _ _ f k params hk xs xmap hx ys ymap

/-- **The element-wise maps of `Float64` of the host are the instance of `Float64`.** -/
theorem tensorKernelOpsAuto64_eq : tensorKernelOpsAuto64 = instTensorKernelOpsBufferFloat64 := by
  unfold tensorKernelOpsAuto64 instTensorKernelOpsBufferFloat64 instTensorKernelOpsBuffer
    Internal.instTensorKernelOpsBuffer
  congr
  · funext np f k params hk r n shape xs xmap hx
    exact tensorMapAuto_eq _ _ _ f k params hk xs xmap hx
  · funext np f k params hk r m n shape xs xmap hx ys ymap
    exact tensorZipAuto_eq _ _ _ f k params hk xs xmap hx ys ymap

end NumLean.KernelLang.Host.Lemmas
