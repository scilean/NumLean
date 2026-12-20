/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Window
public import NumLean.Kernel.OfFnLemmas

/-!
# The entries of `Tensor.ofWindowK`

`Tensor.Lemmas.periodicIdx_eq`: the periodic neighbour is `i + d - r` in the arithmetic of `Fin n`;
`Tensor.Lemmas.getElem_ofWindowK`: the entry `(i, j)` of the stencil is `f i j` of the window at `(i, j)`, its neighbours stated
in that arithmetic.
-/

@[expose] public section

namespace NumLean.Tensor.Lemmas

open NumLean.KernelLang

/-- **The periodic neighbour is `i + d - r` in `Fin n`.** -/
theorem periodicIdx_eq {n : Nat} [NeZero n] (i : Fin n) (d r : Nat) :
    periodicIdx i d r = i + Fin.ofNat n d - Fin.ofNat n r := by
  have hadd (a b : Nat) : Fin.ofNat n (a + b) = Fin.ofNat n a + Fin.ofNat n b :=
    Fin.ext (by simp [Fin.ofNat, Fin.add_def, Nat.add_mod])
  unfold periodicIdx
  split_ifs with h₁ h₂
  · subst h₁; simp
  · obtain ⟨k, rfl⟩ : ∃ k, r = d + k := ⟨r - d, by omega⟩
    have e : (⟨(i.val + (n - (d + k - d) % n)) % n, Nat.mod_lt _ (Nat.pos_of_neZero n)⟩ : Fin n) = i - Fin.ofNat n k :=
      Fin.ext (by simp [Fin.sub_def, Fin.ofNat, Nat.add_comm])
    rw [e, hadd]
    abel
  · obtain ⟨k, rfl⟩ : ∃ k, d = r + k := ⟨d - r, by omega⟩
    have e : (⟨(i.val + (r + k - r)) % n, Nat.mod_lt _ (Nat.pos_of_neZero n)⟩ : Fin n) = i + Fin.ofNat n k :=
      Fin.ext (by simp [Fin.add_def, Fin.ofNat])
    rw [e, hadd]
    abel

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

/-- **An entry of the stencil**: `f i j` of the window at `(i, j)`, whose entry `c di dj` is that of `us c` at
`(i + di - r, j + dj - r)` on the periodic grid. -/
theorem getElem_ofWindowK {nx ny k : Nat} [NeZero nx] [NeZero ny] (r : Nat) (us : Fin k → Tensor R (Fin nx × Fin ny))
    (f : Fin nx → Fin ny → (Fin k → Fin (2 * r + 1) → Fin (2 * r + 1) → R) → R)
    (c : OfFnKernel R (fun ij : Fin nx × Fin ny => f ij.1 ij.2 (window r us ij.1 ij.2))) (i : Fin nx) (j : Fin ny) :
    (ofWindowK r us f c)[(i, j)] =
      f i j fun c di dj => (us c)[(i + Fin.ofNat nx di.val - Fin.ofNat nx r, j + Fin.ofNat ny dj.val - Fin.ofNat ny r)] := by
  unfold ofWindowK
  rw [getElem_ofFnK]
  exact congrArg (f i j) (funext fun c => funext fun di => funext fun dj => by
    show (us c)[(periodicIdx i di.val r, periodicIdx j dj.val r)] = _
    rw [periodicIdx_eq, periodicIdx_eq])

end NumLean.Tensor.Lemmas
