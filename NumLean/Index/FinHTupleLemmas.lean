/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Index.FinHTuple

/-!
# Lemmas on bounded hierarchical tuples

`val_injective`, the simp lemmas for `GetElem`/`SetElem` through `val` and `toFin`, `unitEquiv_apply`,
`equivFin_val_eq_linearIndex_zero`, and the lemmas on `toFin`, `toNat`, `ofFin`, `ofNatLt` and the
coercions at a leaf shape. It serves `NumLean/Index/FinHTuple.lean`.
-/

@[expose] public section

namespace NumLean

open HTuple

namespace FinHTuple

theorem Lemmas.val_injective {p : Profile} {ns : HTuple Nat p} :
    Function.Injective (FinHTuple.val : FinHTuple ns → HTuple Nat p) :=
  fun _ _ h => ext h

open NumLean.FinHTuple.Lemmas
@[simp]
theorem Lemmas.getElem_val {p : Profile} {ns : HTuple Nat p}
    {dom : cont → HTuple Nat p → Prop}
    [GetElem cont (HTuple Nat p) elem dom]
    (xs : cont) (i : FinHTuple ns) (h) :
    xs[i]'h = xs[i.val] := by
  rfl

@[simp]
theorem Lemmas.setElem_val {p : Profile} {ns : HTuple Nat p}
    {dom : cont → HTuple Nat p → Prop}
    [SetElem cont (HTuple Nat p) elem dom]
    (xs : cont) (i : FinHTuple ns) (x : elem) (h) :
    setElem xs i x h = setElem xs i.val x h := by
  rfl

@[simp]
theorem Lemmas.unitEquiv_apply (i : FinHTuple (h() : HTuple Nat .unit)) : unitEquiv i = 0 := rfl
theorem Lemmas.equivFin_val_eq_linearIndex_zero {p : Profile} (ns : HTuple Nat p)
    (i : FinHTuple ns) :
    (equivFin ns i).val = HTuple.Range.linearIndex 0 ns i.val := by
  induction ns with
  | unit =>
      cases i with
      | mk val h =>
        cases val
        rfl
  | leaf n =>
      cases i with
      | mk val h =>
        cases val with | leaf i =>
        rfl
  | prod ns ms hns hms =>
      cases i with
      | mk val h =>
        cases val with | prod i j =>
        let fi : FinHTuple ns := ⟨i, h.1⟩
        let fj : FinHTuple ms := ⟨j, h.2⟩
        set_option backward.isDefEq.respectTransparency false in
        simp [equivFin, prodEquiv, finProdFinEquiv, HTuple.Range.linearIndex, HTuple.numel]
        rw [hns (⟨i, h.1⟩ : FinHTuple ns),
          hms (⟨j, h.2⟩ : FinHTuple ms),
          HTuple.Range.numel_eq_range_card_zero ms]
        simp [HTuple.Range.linearIndex, HTuple.Range.card, HTuple.rowMajorIndex]

@[simp]
theorem Lemmas.toNat_eq_val_toScalar (i : FinHTuple h(n)) : i.toNat = i.val.toScalar := by
  cases i with
  | mk val h =>
      cases val
      rfl

@[simp]
theorem Lemmas.toFin_val_eq_val_toScalar (i : FinHTuple h(n)) :
    (i.toFin : Nat) = i.val.toScalar := by
  cases i with
  | mk val h =>
      cases val
      rfl

@[simp]
theorem Lemmas.toFin_ofFin {n} (i : Fin n) : (ofFin i).toFin = i := by
  rfl

@[simp]
theorem Lemmas.ofFin_toFin {n} (i : FinHTuple h(n)) : ofFin i.toFin = i := by
  simpa [ofFin, toFin] using (leafEquiv n).left_inv i

@[simp]
theorem Lemmas.ofNatLt_val_toScalar {n} (i : Nat) (hi : i < n) :
    (ofNatLt i hi : FinHTuple h(n)).val.toScalar = i := by
  rfl

@[simp]
theorem Lemmas.coe_eq_val_toScalar (i : FinHTuple h(n)) : (i : Nat) = i.val.toScalar := by
  cases i with
  | mk val h =>
      cases val
      rfl

variable {n} (i : FinHTuple h(n)) (j : Fin n)

@[simp]
theorem Lemmas.getElem_toFin [GetElem cont (Fin n) elem dom] (xs : cont) (i : FinHTuple (.leaf n)) (h) :
  xs[i]'h = xs[i.toFin] := by rfl

@[simp]
theorem Lemmas.setElem_toFin [SetElem cont (Fin n) elem dom]
    (xs : cont) (i : FinHTuple (.leaf n)) (x : elem) (h) :
    setElem xs i x h = setElem xs i.toFin x h := by
  rfl

end FinHTuple

end NumLean
