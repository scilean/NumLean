/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.Buffers
public import NumLean.Kernel.IR.IntervalLemmas

/-!
# Lemmas about the inputs of a launch

`AnyBuf.Lemmas`: the view of a tensor reads its entries (`read_ofTensor`, `read_ofTensor_pair` for a matrix in
row-major order; `forall_read_ofTensor`: a fact about every entry and `0` is one about every read), the size and the extents of a view and of the buffer of a tensor over any index type (`size_ofTensor`,
`dims_ofTensor`), the
range of a buffer of integers is sound (`erange_sound`, `erange_withRange`, `view_ofInt32In?`). `Ins.Lemmas`: the
sizes, extents and ranges of the inputs of a signature, buffer by buffer.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

namespace AnyBuf

@[simp] theorem Lemmas.view_scalar_size {m : Nat} (d : List Nat) (x : Tensor R (Fin m)) :
    (AnyBuf.scalar d x).view.size = m := rfl

@[simp] theorem Lemmas.view_array_size {m : Nat} {r : Rank} {s : Shape r} (d : List Nat)
    (x : Tensor (SmallTensor R s) (Fin m)) : (AnyBuf.array d x).view.size = m := rfl

@[simp] theorem Lemmas.view_scalar_get {m : Nat} (d : List Nat) (x : Tensor R (Fin m)) (i : Fin m) :
    (AnyBuf.scalar d x).view.get i.val = x[i] := by
  simp [view]

@[simp] theorem Lemmas.view_array_get {m : Nat} {r : Rank} {s : Shape r} (d : List Nat)
    (x : Tensor (SmallTensor R s) (Fin m)) (i : Fin m) : (AnyBuf.array d x).view.get i.val = x[i] := by
  simp [view]

@[simp] theorem Lemmas.view_ofTensor_size {n : Nat} (x : Tensor R (Fin n)) : (AnyBuf.ofTensor x).view.size = n := rfl

omit [ROps R] in
/-- **The size of the buffer of a tensor over any index type** is the number of its entries: the size side condition
of an in-place launch, `(ins.get j).size = nI`, by `simp`. -/
@[simp] theorem Lemmas.size_ofTensor {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI]
    [TensorIndexType I nI q sh] (x : Tensor R I) : (AnyBuf.ofTensor x).size = nI := rfl

omit [ROps R] in
/-- The size of the buffer of a tensor of small arrays: the number of its entries (of elements, not scalars). -/
@[simp] theorem Lemmas.size_ofTensorArr {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI]
    [TensorIndexType I nI q sh] {r : Rank} {s : Shape r} (x : Tensor (SmallTensor R s) I) :
    (AnyBuf.ofTensorArr x).size = nI := rfl

omit [ROps R] in
/-- The extents of the buffer of a tensor: those of its index type. -/
@[simp] theorem Lemmas.dims_ofTensor {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI]
    [TensorIndexType I nI q sh] (x : Tensor R I) : (AnyBuf.ofTensor x).dims = sh.toList := rfl

omit [ROps R] in
/-- The extents of the buffer of a tensor of small arrays: those of its index type. -/
@[simp] theorem Lemmas.dims_ofTensorArr {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI]
    [TensorIndexType I nI q sh] {r : Rank} {s : Shape r} (x : Tensor (SmallTensor R s) I) :
    (AnyBuf.ofTensorArr x).dims = sh.toList := rfl

@[simp] theorem Lemmas.view_ofTensor_get {n : Nat} (x : Tensor R (Fin n)) (i : Fin n) :
    (AnyBuf.ofTensor x).view.get i.val = x[i] :=
  Lemmas.view_scalar_get _ _ i

/-- An entry of a tensor, read through its view at a position inside it. -/
theorem Lemmas.read_ofTensor {m : Nat} (y : Tensor R (Fin m)) (j : Fin m) :
    (AnyBuf.ofTensor y).view.read (j.val : Int) = y[j] := by
  rw [BufView.Lemmas.read_natCast _ _ j.isLt]
  exact Lemmas.view_ofTensor_get y j

/-- **An entry of a matrix, read through its view**: the row-major position `i * d + a` of its storage. -/
theorem Lemmas.read_ofTensor_pair {m d : Nat} (x : Tensor R (Fin m × Fin d)) (i : Fin m) (a : Fin d) :
    (AnyBuf.ofTensor x).view.read ((i.val * d + a.val : Nat) : Int) = x[i, a] := by
  have hlt : i.val * d + a.val < m * d := by
    have hi := i.isLt
    have ha := a.isLt
    calc i.val * d + a.val < i.val * d + d := by omega
      _ = (i.val + 1) * d := by rw [Nat.succ_mul]
      _ ≤ m * d := Nat.mul_le_mul_right _ hi
  rw [BufView.Lemmas.read_natCast _ _ hlt]
  have e : (⟨i.val * d + a.val, hlt⟩ : Fin (m * d)) = IndexType.toFin (i, a) := by
    apply Fin.ext
    show i.val * d + a.val = a.val + d * i.val
    rw [Nat.mul_comm, Nat.add_comm]
  exact (Lemmas.view_scalar_get _ (flatT x) ⟨_, hlt⟩).trans (by rw [e]; rfl)

/-- **A fact about every read of the view of a tensor**, from the fact about every entry and about `0` (what a
read outside the tensor gives): the form of the hypothesis of `Kernel.Lemmas.callsPre_of_preLoads` for a buffer
`AnyBuf.ofTensor x`. -/
theorem Lemmas.forall_read_ofTensor {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI]
    [TensorIndexType I nI q sh] (x : Tensor R I) {P : R → Prop} (h0 : P 0) (h : ∀ i : I, P x[i]) :
    ∀ j : Int, P ((AnyBuf.ofTensor x).view.read j) := by
  intro j
  unfold BufView.read
  split
  · rename_i hj
    have hk : j.toNat < nI := by
      have := hj.2
      have hs : (AnyBuf.ofTensor x).view.size = nI := rfl
      omega
    have e : (AnyBuf.ofTensor x).view.get j.toNat = (flatT x)[(⟨j.toNat, hk⟩ : Fin nI)] :=
      Lemmas.view_scalar_get _ (flatT x) ⟨j.toNat, hk⟩
    rw [e, flatT, NumLean.Tensor.Lemmas.getElem_reindex_to_fin]
    exact h _
  · exact h0

@[simp] theorem Lemmas.view_ofTensorArr_size {n : Nat} {r : Rank} {s : Shape r} (x : Tensor (SmallTensor R s) (Fin n)) :
    (AnyBuf.ofTensorArr x).view.size = n := rfl

@[simp] theorem Lemmas.view_ofTensorArr_get {n : Nat} {r : Rank} {s : Shape r} (x : Tensor (SmallTensor R s) (Fin n))
    (i : Fin n) : (AnyBuf.ofTensorArr x).view.get i.val = x[i] :=
  Lemmas.view_array_get _ _ i

end AnyBuf

end NumLean.KernelLang

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} {Rt : {r : Rank} → Shape r → Type} [ROps R] [SmallTensorOps R Rt]
  [HasDefaultFlatRepr R Rs] [ArrayType Rs R]

namespace AnyBuf

theorem Lemmas.view_size : ∀ {τ : Ty} (b : AnyBuf R τ), b.view.size = b.size
  | _, .scalar _ _ => rfl
  | _, .array _ _ => rfl
  | _, .ints .. => rfl
  | _, .u32s .. => rfl
  | _, .u64s .. => rfl

theorem Lemmas.view_dims : ∀ {τ : Ty} (b : AnyBuf R τ), b.view.dims = b.dims
  | _, .scalar _ _ => rfl
  | _, .array _ _ => rfl
  | _, .ints .. => rfl
  | _, .u32s .. => rfl
  | _, .u64s .. => rfl

/-- Every read of a buffer of integers, inside or outside, lies in its range. -/
theorem Lemmas.erange_sound (b : AnyBuf R .int) (j : Range.Itv) (h : b.erange = some j) (x : Int) :
    Range.Itv.Mem (b.view.read x : Int) j := by
  match b, h with
  | .ints st d r mem zero, h =>
    have hj : r = j := by simpa [erange] using h
    subst hj
    unfold BufView.read
    split
    · exact mem _
    · exact zero

/-- The range given with `withRange` is the range of the buffer (with zero). -/
theorem Lemmas.erange_withRange (b : AnyBuf R .int) (lo hi : Int) (h : ∀ j, lo ≤ b.view.get j ∧ b.view.get j ≤ hi) :
    (b.withRange lo hi h).erange = some ⟨min lo 0, max hi 0⟩ := by
  match b, h with
  | .ints .., _ => rfl

/-- Narrowing the range changes nothing a kernel reads. -/
theorem Lemmas.view_withRange (b : AnyBuf R .int) (lo hi : Int) (h : ∀ j, lo ≤ b.view.get j ∧ b.view.get j ≤ hi) :
    (b.withRange lo hi h).view = b.view := by
  match b, h with
  | .ints .., _ => rfl

/-- The entries of a host tensor of 32-bit integers. -/
theorem Lemmas.entry_ofInt32 {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI] [TensorIndexType I nI q sh]
    (x : Tensor Int32 I) (p : Nat) (hp : p < nI) :
    (AnyBuf.ofInt32 (R := R) x).entry p = ((flatT x)[(⟨p, hp⟩ : Fin nI)]).toInt := by
  have hs : x.data.size = nI * 1 := x.size_data
  have hp' : p < (AnyBuf.ofInt32 (R := R) x).view.size := by show p < x.data.size; omega
  rw [entry, BufView.Lemmas.read_natCast _ p hp']
  show (IntStore.host (.i32 x.data)).get p = _
  rw [IntStore.Lemmas.get_i32_tensor]
  simp only [hp, ↓reduceDIte]

/-- A buffer with a checked range reads what the tensor holds. -/
theorem Lemmas.view_ofInt32In? {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI] [TensorIndexType I nI q sh]
    {x : Tensor Int32 I} {lo hi : Int} {b : AnyBuf R .int} (h : AnyBuf.ofInt32In? x lo hi = some b) :
    b.view = (AnyBuf.ofInt32 (R := R) x).view := by
  unfold ofInt32In? at h
  split at h
  · rw [← Option.some.inj h, Lemmas.view_withRange]
  · nomatch h

/-- The entries of a buffer with a checked range: those of the tensor, and they are in the range. -/
theorem Lemmas.entry_ofInt32In? {I : Type} {nI : Nat} {q : Rank} {sh : Shape q} [IndexType I nI]
    [TensorIndexType I nI q sh] {x : Tensor Int32 I} {lo hi : Int} {b : AnyBuf R .int}
    (h : AnyBuf.ofInt32In? x lo hi = some b) (p : Nat) (hp : p < nI) :
    b.entry p = ((flatT x)[(⟨p, hp⟩ : Fin nI)]).toInt ∧ lo ≤ b.entry p ∧ b.entry p ≤ hi := by
  have e : b.entry p = ((flatT x)[(⟨p, hp⟩ : Fin nI)]).toInt := by
    rw [entry, Lemmas.view_ofInt32In? h]
    exact Lemmas.entry_ofInt32 x p hp
  refine ⟨e, ?_⟩
  rw [e]
  unfold ofInt32In? at h
  split at h
  · rename_i hall
    exact of_decide_eq_true (Lemmas.natAll_apply hall p hp)
  · nomatch h

end AnyBuf

namespace Ins

theorem Lemmas.sizes_getD : ∀ {Γ : List Ty} (ins : Ins R Γ) {τ : Ty} (b : Var Γ τ),
    (Ins.sizes Γ ins).toArray.getD b.idx 0 = ((Ins.views Γ ins).get b).size
  | _ :: _, ins, _, .here => by simp [Ins.sizes, Ins.views, Bufs.get, Var.idx, AnyBuf.Lemmas.view_size]
  | _ :: Γ, ins, _, .there v => by
    have := Lemmas.sizes_getD (Γ := Γ) ins.2 v
    simpa [Ins.sizes, Ins.views, Bufs.get, Var.idx] using this

theorem Lemmas.dimss_getD : ∀ {Γ : List Ty} (ins : Ins R Γ) {τ : Ty} (b : Var Γ τ),
    (Ins.dimss Γ ins).toArray.getD b.idx [] = ((Ins.views Γ ins).get b).dims
  | _ :: _, ins, _, .here => by simp [Ins.dimss, Ins.views, Bufs.get, Var.idx, AnyBuf.Lemmas.view_dims]
  | _ :: Γ, ins, _, .there v => by
    have := Lemmas.dimss_getD (Γ := Γ) ins.2 v
    simpa [Ins.dimss, Ins.views, Bufs.get, Var.idx] using this

theorem Lemmas.eranges_sound : ∀ {Γ : List Ty} (ins : Ins R Γ) (b : Var Γ .int) (j : Range.Itv),
    (Ins.eranges Γ ins).toArray.getD b.idx none = some j →
      ∀ x : Int, Range.Itv.Mem (((Ins.views Γ ins).get b).read x : Int) j
  | _ :: _, ins, .here, j, h => by
    have h' : ins.1.erange = some j := by simpa [Ins.eranges, Var.idx] using h
    exact AnyBuf.Lemmas.erange_sound ins.1 j h'
  | _ :: Γ, ins, .there v, j, h => by
    have h' : (Ins.eranges Γ ins.2).toArray.getD v.idx none = some j := by
      simpa [Ins.eranges, Var.idx] using h
    exact Lemmas.eranges_sound (Γ := Γ) ins.2 v j h'

end Ins

end NumLean.KernelLang
