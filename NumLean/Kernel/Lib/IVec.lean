/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.KFun
public import NumLean.Kernel.IR.IntervalLemmas

/-!
# Small arrays of integers: `int[n]`

`Ty.iarr s` is NumLean's `SmallTensor Int s`: the components are the mathematical integers, as for `int`. The
integer analysis keeps **one range for all the components** of such a value, so a launch whose integer vectors
fit runs on machine integers.

Every operation is a **primitive** with a range rule and its proof (`Prim.range_sound`):

* `igetAt k`, `iget`: a component (at an index known when the kernel is built, or computed); `0` out of bounds;
* `isetAt k`, `iset`: the array with one component replaced (unchanged out of bounds);

these four also say which arguments their result is made of (`Prim.picks`), so that an array whose components are
bounded by a polynomial in the numbers of a launch, not by literals, keeps that bound (`Bound.callBound`);
* `iadd`, `isub`, `imul`: componentwise arithmetic.

The front end writes them: `ivec(a, b, c)`, `p[k]`, `p[k] := e`, `p + q`. An integer vector that is a parameter
or comes from a selection has no known range yet, and such a launch runs the semantics.

The theorems are in `Lib/IVecLemmas.lean`. Proof obligations kept here: `Lemmas.mem_icomp` and
`Lemmas.mem_isetc`, the range proofs of `Lib.iget` and `Lib.iset`.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor Range

/-- Proof obligation of `Lib.iget` and `Lib.igetAt` (their range): a component read with `icomp` is in the range of
the components, joined with `0` for a position out of bounds. -/
theorem Lemmas.mem_icomp {r : Rank} {s : Shape r} {v : SmallTensor Int s} {i : Itv}
    (h : ∀ k : Fin s.numel, Itv.Mem (v.getFlat k) i) (k : Int) : Itv.Mem (icomp v k) (i.join (.point 0)) := by
  unfold icomp
  split
  · exact Range.Lemmas.Itv.mem_join_left (h _)
  · exact Range.Lemmas.Itv.mem_join_right (Range.Lemmas.Itv.mem_point 0)

/-- Proof obligation of `Lib.iset` and `Lib.isetAt` (their range): after `isetc` every component is in the join of the
old range and the range of the new value. -/
theorem Lemmas.mem_isetc {r : Rank} {s : Shape r} {v : SmallTensor Int s} {x : Int} {i j : Itv}
    (h : ∀ k : Fin s.numel, Itv.Mem (v.getFlat k) i) (hx : Itv.Mem x j) (k : Int) (c : Fin s.numel) :
    Itv.Mem ((isetc v k x).getFlat c) (i.join j) := by
  unfold isetc
  split
  · rw [SmallTensor.Lemmas.getFlat_ofFlat]
    split
    · exact Range.Lemmas.Itv.mem_join_right hx
    · exact Range.Lemmas.Itv.mem_join_left (h c)
  · exact Range.Lemmas.Itv.mem_join_left (h c)

namespace Lib

variable {r : Rank} {s : Shape r}

/-- `v[k]` for an index `k` known when the kernel is built. -/
def igetAt (k : Nat) : Prim [.iarr s] .int where
  name := "igetAt"
  lib := some (.igetAt s k)
  spec xs := icomp xs.1 (k : Int)
  range rs := (rs ⟨0, by simp⟩).map fun i => i.join (.point 0)
  range_sound := by
    intro R _ Rt _ v rs h _
    have h0 := h ⟨0, by simp⟩
    rcases hr : rs ⟨0, by simp⟩ with _ | i
    · exact Range.Lemmas.InR.none _ _
    · rw [hr] at h0
      exact Lemmas.mem_icomp h0 _
  picks := some [⟨0, by simp⟩]
  picks_sound := by
    intro R _ Rt _ js hjs v _ y hy
    cases hjs
    change y = icomp (v ⟨0, by simp⟩) _ at hy
    unfold icomp at hy
    split at hy
    · exact Or.inr ⟨_, List.mem_singleton_self _, _, hy.symm⟩
    · exact Or.inl hy

/-- `v[k]` for a computed index `k`. -/
def iget : Prim [.iarr s, .int] .int where
  name := "iget"
  lib := some (.iget s)
  spec xs := icomp xs.1 xs.2.1
  range rs := (rs ⟨0, by simp⟩).map fun i => i.join (.point 0)
  range_sound := by
    intro R _ Rt _ v rs h _
    have h0 := h ⟨0, by simp⟩
    rcases hr : rs ⟨0, by simp⟩ with _ | i
    · exact Range.Lemmas.InR.none _ _
    · rw [hr] at h0
      exact Lemmas.mem_icomp h0 _
  picks := some [⟨0, by simp⟩]
  picks_sound := by
    intro R _ Rt _ js hjs v _ y hy
    cases hjs
    change y = icomp (v ⟨0, by simp⟩) _ at hy
    unfold icomp at hy
    split at hy
    · exact Or.inr ⟨_, List.mem_singleton_self _, _, hy.symm⟩
    · exact Or.inl hy

/-- `v` with the component `k` (known when the kernel is built) replaced. -/
def isetAt (k : Nat) : Prim [.iarr s, .int] (.iarr s) where
  name := "isetAt"
  lib := some (.isetAt s k)
  spec xs := isetc xs.1 (k : Int) xs.2.1
  range rs := lift2 Itv.join (rs ⟨0, by simp⟩) (rs ⟨1, by simp⟩)
  range_sound := by
    intro R _ Rt _ v rs h _
    have h0 := h ⟨0, by simp⟩
    have h1 := h ⟨1, by simp⟩
    rcases ha : rs ⟨0, by simp⟩ with _ | a <;> rcases hb : rs ⟨1, by simp⟩ with _ | b <;>
      simp only [lift2] <;> try exact Range.Lemmas.InR.none _ _
    rw [ha] at h0
    rw [hb] at h1
    exact fun c => Lemmas.mem_isetc h0 h1 _ c
  picks := some [⟨0, by simp⟩, ⟨1, by simp⟩]
  picks_sound := by
    intro R _ Rt _ js hjs v _ y ⟨c, hc⟩
    cases hjs
    change (isetc (v ⟨0, by simp⟩) _ _).getFlat c = y at hc
    unfold isetc at hc
    split at hc
    · rw [SmallTensor.Lemmas.getFlat_ofFlat] at hc
      split at hc
      · exact Or.inr ⟨⟨1, by simp⟩, by simp, hc.symm⟩
      · exact Or.inr ⟨⟨0, by simp⟩, by simp, c, hc⟩
    · exact Or.inr ⟨⟨0, by simp⟩, by simp, c, hc⟩

/-- `v` with the component at a computed index replaced. -/
def iset : Prim [.iarr s, .int, .int] (.iarr s) where
  name := "iset"
  lib := some (.iset s)
  spec xs := isetc xs.1 xs.2.1 xs.2.2.1
  range rs := lift2 Itv.join (rs ⟨0, by simp⟩) (rs ⟨2, by simp⟩)
  range_sound := by
    intro R _ Rt _ v rs h _
    have h0 := h ⟨0, by simp⟩
    have h2 := h ⟨2, by simp⟩
    rcases ha : rs ⟨0, by simp⟩ with _ | a <;> rcases hb : rs ⟨2, by simp⟩ with _ | b <;>
      simp only [lift2] <;> try exact Range.Lemmas.InR.none _ _
    rw [ha] at h0
    rw [hb] at h2
    exact fun c => Lemmas.mem_isetc h0 h2 _ c
  picks := some [⟨0, by simp⟩, ⟨2, by simp⟩]
  picks_sound := by
    intro R _ Rt _ js hjs v _ y ⟨c, hc⟩
    cases hjs
    change (isetc (v ⟨0, by simp⟩) _ _).getFlat c = y at hc
    unfold isetc at hc
    split at hc
    · rw [SmallTensor.Lemmas.getFlat_ofFlat] at hc
      split at hc
      · exact Or.inr ⟨⟨2, by simp⟩, by simp, hc.symm⟩
      · exact Or.inr ⟨⟨0, by simp⟩, by simp, c, hc⟩
    · exact Or.inr ⟨⟨0, by simp⟩, by simp, c, hc⟩

/-- A componentwise operation with its interval rule. -/
def ibinop (name : String) (op : IVBin) (g : Itv → Itv → Itv)
    (hg : ∀ {x y : Int} {a b : Itv}, Itv.Mem x a → Itv.Mem y b → Itv.Mem (op.eval x y) (g a b)) :
    Prim [.iarr s, .iarr s] (.iarr s) where
  name := name
  lib := some (.ibin op s)
  spec xs := SmallTensor.ofFlat fun k =>
    op.eval ((xs.1 : SmallTensor Int s).getFlat k) ((xs.2.1 : SmallTensor Int s).getFlat k)
  range rs := lift2 g (rs ⟨0, by simp⟩) (rs ⟨1, by simp⟩)
  range_sound := by
    intro R _ Rt _ v rs h _
    have h0 := h ⟨0, by simp⟩
    have h1 := h ⟨1, by simp⟩
    rcases ha : rs ⟨0, by simp⟩ with _ | a <;> rcases hb : rs ⟨1, by simp⟩ with _ | b <;>
      simp only [lift2] <;> try exact Range.Lemmas.InR.none _ _
    rw [ha] at h0
    rw [hb] at h1
    intro c
    show Itv.Mem (SmallTensor.getFlat (SmallTensor.ofFlat _) c) _
    rw [SmallTensor.Lemmas.getFlat_ofFlat]
    exact hg (h0 c) (h1 c)

/-- Componentwise `+`. -/
def iadd : Prim [.iarr s, .iarr s] (.iarr s) :=
  ibinop "iadd" .add Itv.add Range.Lemmas.Itv.mem_add
/-- Componentwise `-`. -/
def isub : Prim [.iarr s, .iarr s] (.iarr s) :=
  ibinop "isub" .sub Itv.sub Range.Lemmas.Itv.mem_sub
/-- Componentwise `*`. -/
def imul : Prim [.iarr s, .iarr s] (.iarr s) :=
  ibinop "imul" .mul Itv.mul Range.Lemmas.Itv.mem_mul

end Lib

end NumLean.KernelLang
