/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Index.Internal.LayoutInjective
public import NumLean.Index.FinHTuple.Permute

/-!
# Bijectivity of the layouts that permute or drop trivial axes

The selections of axes that a prefix sum (`Tensor.scan`, `NumLean/Kernel/Scan.lean`) reads a tensor through: the swap of
the two components of a product (`Layout.swap s t`, the transpose) and the projections of a product with the rank-zero
shape `h()` (a tensor read with no batch axis, or no axis behind it) are bijections. `grind ←` lemmas, next to those of
`Index/Internal/LayoutInjective.lean`:

* `FinHTupleMap.Lemmas.bijective_swap`, `bijective_sndMap_unit`, `bijective_fstMap_unit`;
* `FinHTupleMap.Lemmas.bijective_assoc`, `bijective_assocInv` (`Index/FinHTuple/Permute.lean`).

With `bijective_pair`, `bijective_comp` and `bijective_id`, every permutation of the axes built from these is a
bijection by `grind` or one term, as the middle axis of `Tests/Kernel/Scan.lean`.
-/

@[expose] public section

namespace NumLean

namespace FinHTupleMap

variable {p : HTuple.Profile}

/-- **The swap of the two components of a product is a bijection** (`Layout.swap s t`, the transpose). -/
@[grind ←]
theorem Lemmas.bijective_swap {r : HTuple.Profile} (s : HTuple Nat p) (t : HTuple Nat r) :
    ((sndMap s t).prod (fstMap s t)).Bijective := by
  constructor
  · intro ⟨.prod a b, ha⟩ ⟨.prod c d, hc⟩ h
    have h' := congrArg FinHTuple.val h
    simp [evalFin, Lemmas.eval_prod, Lemmas.eval_fst, Lemmas.eval_snd, Lemmas.id_eval] at h'
    apply FinHTuple.Lemmas.ext
    simp [h'.1, h'.2]
  · intro ⟨.prod b a, h⟩
    exact ⟨⟨.prod a b, ⟨h.2, h.1⟩⟩, by
      apply FinHTuple.Lemmas.ext; simp [evalFin, Lemmas.eval_prod, Lemmas.eval_fst, Lemmas.eval_snd, Lemmas.id_eval]⟩

/-- **The projection of `h().prod s` onto `s` is a bijection**: a shape read with no batch axis in front. -/
@[grind ←]
theorem Lemmas.bijective_sndMap_unit (s : HTuple Nat p) : (sndMap h() s).Bijective := by
  constructor
  · intro ⟨.prod .unit a, ha⟩ ⟨.prod .unit c, hc⟩ h
    have h' := congrArg FinHTuple.val h
    simp [evalFin, Lemmas.eval_snd, Lemmas.id_eval] at h'
    apply FinHTuple.Lemmas.ext
    simp [h']
  · intro ⟨a, h⟩
    exact ⟨⟨.prod .unit a, ⟨trivial, h⟩⟩, by
      apply FinHTuple.Lemmas.ext; simp [evalFin, Lemmas.eval_snd, Lemmas.id_eval]⟩

/-- **The projection of `s.prod h()` onto `s` is a bijection**: a shape read with no axis behind it. -/
@[grind ←]
theorem Lemmas.bijective_fstMap_unit (s : HTuple Nat p) : (fstMap s h()).Bijective := by
  constructor
  · intro ⟨.prod a .unit, ha⟩ ⟨.prod c .unit, hc⟩ h
    have h' := congrArg FinHTuple.val h
    simp [evalFin, Lemmas.eval_fst, Lemmas.id_eval] at h'
    apply FinHTuple.Lemmas.ext
    simp [h']
  · intro ⟨a, h⟩
    exact ⟨⟨.prod a .unit, ⟨h, trivial⟩⟩, by
      apply FinHTuple.Lemmas.ext; simp [evalFin, Lemmas.eval_fst, Lemmas.id_eval]⟩

/-- **The associator is a bijection.** -/
@[grind ←]
theorem Lemmas.bijective_assoc {q r : HTuple.Profile} (s : HTuple Nat p) (t : HTuple Nat q) (u : HTuple Nat r) :
    (assoc s t u).Bijective := by
  constructor
  · intro ⟨.prod (.prod a b) c, ha⟩ ⟨.prod (.prod a' b') c', ha'⟩ h
    have h' := congrArg FinHTuple.val h
    simp [assoc, evalFin, Lemmas.eval_prod, Lemmas.eval_fst, Lemmas.eval_snd, Lemmas.id_eval,
      Lemmas.eval_comp] at h'
    apply FinHTuple.Lemmas.ext
    simp [h'.1, h'.2.1, h'.2.2]
  · intro ⟨.prod a (.prod b c), h⟩
    exact ⟨⟨.prod (.prod a b) c, ⟨⟨h.1, h.2.1⟩, h.2.2⟩⟩, by
      apply FinHTuple.Lemmas.ext
      simp [assoc, evalFin, Lemmas.eval_prod, Lemmas.eval_fst, Lemmas.eval_snd, Lemmas.id_eval, Lemmas.eval_comp]⟩

/-- **The inverse associator is a bijection.** -/
@[grind ←]
theorem Lemmas.bijective_assocInv {q r : HTuple.Profile} (s : HTuple Nat p) (t : HTuple Nat q) (u : HTuple Nat r) :
    (assocInv s t u).Bijective := by
  constructor
  · intro ⟨.prod a (.prod b c), ha⟩ ⟨.prod a' (.prod b' c'), ha'⟩ h
    have h' := congrArg FinHTuple.val h
    simp [assocInv, evalFin, Lemmas.eval_prod, Lemmas.eval_fst, Lemmas.eval_snd, Lemmas.id_eval,
      Lemmas.eval_comp] at h'
    apply FinHTuple.Lemmas.ext
    simp [h'.1.1, h'.1.2, h'.2]
  · intro ⟨.prod (.prod a b) c, h⟩
    exact ⟨⟨.prod a (.prod b c), ⟨h.1.1, ⟨h.1.2, h.2⟩⟩⟩, by
      apply FinHTuple.Lemmas.ext
      simp [assocInv, evalFin, Lemmas.eval_prod, Lemmas.eval_fst, Lemmas.eval_snd, Lemmas.id_eval,
        Lemmas.eval_comp]⟩

end FinHTupleMap

end NumLean
