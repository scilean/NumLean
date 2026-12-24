/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Map
public import NumLean.Tensor.OperationsLemmas

/-!
# The laws of the element-wise maps and of their reductions

The theorems about `Kernel/Map.lean`, in the namespace `NumLean.Tensor.Lemmas`, for every scalar and every instance of
`KernelOps`. They mention the function `f` only:

* `getElem_map`, `map_eq_ofFn`, `getElem_zipWith`, `zipWith_eq_ofFn`: the entries of the maps;
* `getElem_updateK`, `updateK_eq_ofFn`: the entries of an update;
* `mapSum_eq_foldl`, `mapSum_eq_foldl_fin`, `mapMax_eq_foldl`: the reductions are the left folds in the order of the entries.
-/

@[expose] public section

namespace NumLean.Tensor.Lemmas

open NumLean.KernelLang

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] {X : Type} {Ks K : Type} {nX : Nat} [HasDefaultFlatRepr X Ks] [ArrayType Ks K]
  [HasFlatRepr X Ks nX] [ke : KernelElem X R] {I : Type} {nI : Nat} [IndexType I nI]

/-- An entry of a map. -/
@[simp] theorem getElem_map (f : X → X) (x : Tensor X I) (c : ∀ x : Tensor X (Fin nI), MapKernel R (fun i : Fin nI => f x[i]) x)
    (i : I) : (x.map f c)[i] = f x[i] := by
  unfold Tensor.map
  dsimp only
  rw [KernelOps.Lemmas.loopOr_eq, getElem_reindex_of_fin, getElem_updateLoop]
  simp [flatT, getElem_reindex_to_fin]

/-- `map` is `Tensor.ofFn` of the function applied to the entries. -/
theorem map_eq_ofFn (f : X → X) (x : Tensor X I) (c : ∀ x : Tensor X (Fin nI), MapKernel R (fun i : Fin nI => f x[i]) x) :
    x.map f c = Tensor.ofFn fun i => f x[i] :=
  Tensor.Lemmas.ext fun i => by simp

/-- An entry of `zipWith`. -/
@[simp] theorem getElem_zipWith (f : X → X → X) (x y : Tensor X I)
    (c : ∀ x y : Tensor X (Fin nI), MapKernel R (fun i : Fin nI => f x[i] y[i]) x) (i : I) :
    (x.zipWith f y c)[i] = f x[i] y[i] := by
  unfold Tensor.zipWith
  dsimp only
  rw [KernelOps.Lemmas.loopOr_eq, getElem_reindex_of_fin, getElem_updateLoop]
  simp [flatT, getElem_reindex_to_fin]

/-- `zipWith` is `Tensor.ofFn` of the function applied to the entries. -/
theorem zipWith_eq_ofFn (f : X → X → X) (x y : Tensor X I)
    (c : ∀ x y : Tensor X (Fin nI), MapKernel R (fun i : Fin nI => f x[i] y[i]) x) :
    x.zipWith f y c = Tensor.ofFn fun i => f x[i] y[i] :=
  Tensor.Lemmas.ext fun i => by simp

/-- An entry of `updateK`. -/
@[simp] theorem getElem_updateK {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q}
    [TensorIndexType J nJ q sh] (u : Tensor X J) (f : J → X → X)
    (c : ∀ u : Tensor X J, MapKernel R (fun j => f j u[j]) u) (j : J) : (u.updateK f c)[j] = f j u[j] :=
  MapKernel.Lemmas.getElem_run (c u) j

/-- `updateK` is `Tensor.ofFn` of the update. -/
theorem updateK_eq_ofFn {J : Type} {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q}
    [TensorIndexType J nJ q sh] (u : Tensor X J) (f : J → X → X)
    (c : ∀ u : Tensor X J, MapKernel R (fun j => f j u[j]) u) : u.updateK f c = Tensor.ofFn fun j => f j u[j] :=
  Tensor.Lemmas.ext fun j => by simp

omit ke in
/-- `mapSum` is the left fold of `+` over `f` of the entries, from `0`, in the order of `IndexType.fromFin`. -/
theorem mapSum_eq_foldl (f : X → R) (x : Tensor X I)
    (c : ∀ x : Tensor X (Fin nI), ReduceKernel R (Fin.foldl nI (fun s i => s + f x[i]) 0)) :
    x.mapSum f c = Fin.foldl nI (fun s j => s + f x[(IndexType.fromFin j : I)]) 0 := by
  unfold Tensor.mapSum
  dsimp only
  rw [KernelOps.Lemmas.loopOr_eq, foldLoop_eq]
  simp [flatT, getElem_reindex_to_fin]

omit ke in
/-- `mapSum` over `Fin n` is the left fold of `+` over `f` of the entries, from `0`. -/
theorem mapSum_eq_foldl_fin (f : X → R) {n : Nat} (x : Tensor X (Fin n))
    (c : ∀ x : Tensor X (Fin n), ReduceKernel R (Fin.foldl n (fun s i => s + f x[i]) 0)) :
    x.mapSum f c = Fin.foldl n (fun s i => s + f x[i]) 0 :=
  mapSum_eq_foldl f x c

omit ke in
/-- `mapMax` is the left fold of `ROps.max` over `f` of the entries, starting at the first entry. -/
theorem mapMax_eq_foldl (f : X → R) {n : Nat} (x : Tensor X (Fin (n + 1)))
    (c : ∀ x : Tensor X (Fin (n + 1)),
      ReduceKernel R (Fin.foldl n (fun m i => ROps.max m (f x[i.succ])) (f x[(0 : Fin (n + 1))]))) :
    x.mapMax f c = Fin.foldl n (fun m i => ROps.max m (f x[i.succ])) (f x[(0 : Fin (n + 1))]) := by
  unfold Tensor.mapMax
  dsimp only
  rw [KernelOps.Lemmas.loopOr_eq, foldTailLoop_eq]

end NumLean.Tensor.Lemmas
