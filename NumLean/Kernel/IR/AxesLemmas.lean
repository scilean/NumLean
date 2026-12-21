/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.IR.Axes
public import NumLean.Kernel.IR.EvalLemmas
public import NumLean.Kernel.IR.Internal.Axes

/-!
# The indices of a work item along the axes of its launch

* `Axes.Lemmas.axisStride_eq`: the stride of the axis `k` is the product of the extents after it;
* `Axes.Lemmas.flat_append`, `flat_lt`: the row-major position splits along a split of the axes, and is below
  the number of positions;
* `Axes.Lemmas.axisIndex_flat`: **`axisIndex` recovers the indices from the row-major position**;
* `Axes.Lemmas.digits_flat`: so the indices of the work item at `flat dims ds` are `ds`;
* `Axes.Lemmas.digits_eq_dig`: the indices are the quotients and remainders by the strides of the axes;
* `Axes.Lemmas.norm_spec`: **the normalisation keeps the number of positions and the position of every work item
  in every layout**;
* `Axes.Lemmas.dot_rowStrides`: with the row-major strides, the position of indices is their row-major position;
* `Expr.Lemmas.eval_axisSum`: the expression `Expr.axisSum` is the offset plus `Axes.dot` of the indices of the
  work item with the values of the strides.

The long proofs (`norm_spec`, `posZ_layoutInts`, `posZ_axesInts`) and the proofs of the lemmas they need are in
`IR/Internal/Axes.lean`; such a theorem reads `:= Internal.<name> …` here.
-/

@[expose] public section

namespace NumLean.KernelLang

namespace Axes

/-- A product by a fold over consecutive positions. -/
theorem Lemmas.foldl_range'_mul (es : List Nat) : ∀ (g : Nat → Nat) (s a : Nat),
    (∀ j (h : j < es.length), g (s + j) = es[j]) →
    (List.range' s es.length).foldl (fun acc l => acc * g l) a = a * es.prod :=
  Internal.foldl_range'_mul es

/-- **The stride of an axis** is the product of the extents of the axes after it. -/
theorem Lemmas.axisStride_eq (dims : List Nat) (k : Nat) :
    axisStride dims dims.length k = (dims.drop (k + 1)).prod :=
  Internal.axisStride_eq dims k

/-- The row-major position splits along a split of the axes. -/
theorem Lemmas.flat_append : ∀ (a c b d : List Nat), a.length = c.length →
    flat (a ++ b) (c ++ d) = flat a c * b.prod + flat b d
  | [], [], b, d, _ => by simp [flat]
  | [], _ :: _, _, _, h => by simp at h
  | _ :: _, [], _, _, h => by simp at h
  | e :: a, x :: c, b, d, h => by
    show x * (a ++ b).prod + flat (a ++ b) (c ++ d) = (x * a.prod + flat a c) * b.prod + flat b d
    rw [flat_append a c b d (by simpa using h), List.prod_append]
    ring

/-- The row-major position is below the number of positions. -/
theorem Lemmas.flat_lt : ∀ (dims ds : List Nat), ds.length = dims.length →
    (∀ k (h : k < dims.length) (h' : k < ds.length), ds[k] < dims[k]) → flat dims ds < dims.prod
  | [], [], _, _ => by simp [flat]
  | [], _ :: _, h, _ => by simp at h
  | _ :: _, [], h, _ => by simp at h
  | e :: es, d :: ds, h, hb => by
    show d * es.prod + flat es ds < (e :: es).prod
    have h0 : d < e := hb 0 (by simp) (by simp)
    have ih := flat_lt es ds (by simpa using h) (fun k hk hk' => hb (k + 1) (by simpa using hk) (by simpa using hk'))
    rw [List.prod_cons]
    calc d * es.prod + flat es ds < d * es.prod + es.prod := by omega
      _ = (d + 1) * es.prod := by ring
      _ ≤ e * es.prod := Nat.mul_le_mul_right _ h0

/-- The position on the axes up to `k`: the position before it times the extent, plus the index. -/
theorem Lemmas.flat_take_succ (dims ds : List Nat) (k : Nat) (hk : k < dims.length) (hk' : k < ds.length) :
    flat (dims.take (k + 1)) (ds.take (k + 1)) = flat (dims.take k) (ds.take k) * dims[k] + ds[k] := by
  rw [List.take_succ_eq_append_getElem hk, List.take_succ_eq_append_getElem hk',
    flat_append _ _ _ _ (by simp; omega)]
  simp [flat]

/-- **`axisIndex` recovers the indices from the row-major position.** -/
theorem Lemmas.axisIndex_flat (dims ds : List Nat) (hl : ds.length = dims.length)
    (hb : ∀ k (h : k < dims.length) (h' : k < ds.length), ds[k] < dims[k]) (k : Nat) (hk : k < dims.length) :
    axisIndex dims (flat dims ds) dims.length k = ds[k]'(by omega) := by
  have hk' : k < ds.length := by omega
  -- the position, split after the axis `k`
  have hsplit : flat dims ds = flat (dims.take (k + 1)) (ds.take (k + 1)) * (dims.drop (k + 1)).prod
      + flat (dims.drop (k + 1)) (ds.drop (k + 1)) := by
    conv_lhs => rw [← List.take_append_drop (k + 1) dims, ← List.take_append_drop (k + 1) ds]
    exact flat_append _ _ _ _ (by simp; omega)
  have hlt : flat (dims.drop (k + 1)) (ds.drop (k + 1)) < (dims.drop (k + 1)).prod :=
    flat_lt _ _ (by simp; omega) (fun j hj hj' => by
      rw [List.getElem_drop, List.getElem_drop]
      exact hb _ (by simp at hj; omega) (by simp at hj'; omega))
  have hq : flat dims ds / (dims.drop (k + 1)).prod = flat (dims.take (k + 1)) (ds.take (k + 1)) := by
    rw [hsplit, Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hlt, Nat.zero_add]
  unfold axisIndex
  rw [axisStride_eq, hq, flat_take_succ dims ds k hk hk']
  by_cases h0 : k = 0
  · subst h0
    simp [flat]
  · rw [ite_eq_right h0, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk, Option.getD_some,
      Nat.mul_add_mod_of_lt (hb k hk hk')]

/-- **The indices of the work item at the position of `ds` are `ds`.** -/
theorem Lemmas.digits_flat (dims ds : List Nat) (hl : ds.length = dims.length)
    (hb : ∀ k (h : k < dims.length) (h' : k < ds.length), ds[k] < dims[k]) : digits dims (flat dims ds) = ds := by
  refine List.ext_getElem (by simp [digits, hl]) fun k h1 h2 => ?_
  simp only [digits, List.getElem_map, List.getElem_range]
  exact axisIndex_flat dims ds hl hb k (by simpa [digits] using h1)

/-- `Axes.dot` splits along a split of the axes. -/
theorem Lemmas.dot_append : ∀ (a : List Nat) (c : List Int) (b : List Nat) (d : List Int), a.length = c.length →
    dot (a ++ b) (c ++ d) = dot a c + dot b d
  | [], [], _, _, _ => by simp [dot]
  | [], _ :: _, _, _, h => by simp at h
  | _ :: _, [], _, _, h => by simp at h
  | x :: a, y :: c, b, d, h => by
    show (x : Int) * y + dot (a ++ b) (c ++ d) = ((x : Int) * y + dot a c) + dot b d
    rw [dot_append a c b d (by simpa using h)]
    ring

/-- The indices from the axis `k` on. -/
theorem Lemmas.digits_from (dims : List Nat) (gid r k n : Nat) :
    (List.range (n + 1)).map (fun j => axisIndex dims gid r (k + j))
      = axisIndex dims gid r k :: (List.range n).map (fun j => axisIndex dims gid r (k + 1 + j)) := by
  rw [List.range_succ_eq_map, List.map_cons, List.map_map]
  refine congrArg₂ _ rfl (List.map_congr_left fun j _ => ?_)
  show axisIndex dims gid r (k + (j + 1)) = _
  congr 1; omega

/-- The indices by division are as many as the axes. -/
theorem Lemmas.length_dig : ∀ (dims : List Nat) (i : Nat), (dig dims i).length = dims.length
  | [], _ => rfl
  | _ :: es, i => by simp [dig, length_dig es]

/-- The indices by division are inside the axes, for a position on the axes. -/
theorem Lemmas.dig_lt : ∀ (dims : List Nat) (i : Nat), i < dims.prod →
    ∀ k (h : k < dims.length) (h' : k < (dig dims i).length), (dig dims i)[k] < dims[k]
  | [], _, _, k, h, _ => by simp at h
  | e :: es, i, hi, k, h, h' => by
    rw [List.prod_cons] at hi
    have hP : 0 < es.prod := Nat.pos_of_ne_zero fun h0 => by rw [h0] at hi; omega
    cases k with
    | zero =>
      show i / es.prod < e
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)
    | succ k =>
      show (dig es (i % es.prod))[k]'(by simpa [dig] using h') < es[k]'(by simpa using h)
      exact dig_lt es _ (Nat.mod_lt _ hP) k _ _

/-- The row-major position of the indices by division is the position. -/
theorem Lemmas.flat_dig : ∀ (dims : List Nat) (i : Nat), i < dims.prod → flat dims (dig dims i) = i
  | [], i, hi => by simp at hi; simp [flat, hi]
  | e :: es, i, hi => by
    rw [List.prod_cons] at hi
    have hP : 0 < es.prod := Nat.pos_of_ne_zero fun h0 => by rw [h0] at hi; omega
    show i / es.prod * es.prod + flat es (dig es (i % es.prod)) = i
    rw [flat_dig es _ (Nat.mod_lt _ hP)]
    exact Nat.div_add_mod' i es.prod

/-- **`Axes.digits` is the indices by division**, for a position on the axes. -/
theorem Lemmas.digits_eq_dig (dims : List Nat) (i : Nat) (hi : i < dims.prod) : digits dims i = dig dims i := by
  conv_lhs => rw [← flat_dig dims i hi]
  exact digits_flat dims _ (length_dig dims i) (dig_lt dims i hi)

/-- **The first index on the axes `n :: es`** of the position `i * es.prod + q`, `q` a position on `es`: `i`. -/
theorem Lemmas.axisIndex_cons_zero (n : Nat) (es : List Nat) (i q : Nat) (hq : q < es.prod) :
    axisIndex (n :: es) (i * es.prod + q) (es.length + 1) 0 = i := by
  rw [axisIndex, ite_eq_left rfl, show es.length + 1 = (n :: es).length from rfl, axisStride_eq]
  simp only [List.drop_succ_cons, List.drop_zero]
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hq, Nat.zero_add]

/-- **The later indices on the axes `n :: es`** of the position `i * es.prod + q`: those of `q` on `es`. With
`axisIndex_cons_zero`: a launch over the elements `es` of the tiles `i < n` (`@[ib < nb, i[d] < e]`, `es` of length `d`). -/
theorem Lemmas.axisIndex_cons_succ (n : Nat) (es : List Nat) (i q k : Nat) (hq : q < es.prod) (hk : k < es.length) :
    axisIndex (n :: es) (i * es.prod + q) (es.length + 1) (k + 1) = axisIndex es q es.length k := by
  have hd : dig es q = digits es q := (digits_eq_dig es q hq).symm
  have hl : (dig es q).length = es.length := length_dig es q
  have hf : i * es.prod + q = flat ((i + 1) :: es) (i :: dig es q) := by simp [flat, flat_dig es q hq]
  have h := axisIndex_flat ((i + 1) :: es) (i :: dig es q) (by simp [hl]) (fun j h h' => by
    cases j with
    | zero => simp
    | succ j => simpa using dig_lt es q hq j (by simpa using h) (by simpa using h')) (k + 1) (by simpa using hk)
  rw [← hf] at h
  have hn : axisIndex (n :: es) (i * es.prod + q) (es.length + 1) (k + 1)
      = axisIndex ((i + 1) :: es) (i * es.prod + q) (es.length + 1) (k + 1) := by
    simp only [axisIndex, Nat.succ_ne_zero, ite_false, List.getD_cons_succ]
    rw [show es.length + 1 = (n :: es).length from rfl, axisStride_eq, List.length_cons,
      show es.length + 1 = ((i + 1) :: es).length from rfl, axisStride_eq]
    simp only [List.drop_succ_cons]
  rw [hn]
  refine h.trans ?_
  simp only [List.getElem_cons_succ, hd, digits, List.getElem_map, List.getElem_range]

/-- The stride of a merged axis: the entry of the strides of the inner axis times its extent. -/
theorem Lemmas.getD_map_mul (s : List Int) (e : Int) (l : Nat) : (s.map (· * e)).getD l 0 = s.getD l 0 * e :=
  Internal.getD_map_mul s e l

/-- **The normalisation keeps the number of positions and the position of every work item in every layout.** -/
theorem Lemmas.norm_spec : ∀ (axes : List (Nat × List Int)),
    ((norm axes).map (·.1)).prod = (axes.map (·.1)).prod ∧
    ∀ (l i : Nat), i < (axes.map (·.1)).prod → pos (norm axes) l i = pos axes l i :=
  Internal.norm_spec

/-- **With the row-major strides, the position of indices is their row-major position.** -/
theorem Lemmas.dot_rowStrides : ∀ (es ds : List Nat), dot ds (rowStrides es) = (flat es ds : Int)
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | _ :: es, d :: ds => by
    simp only [rowStrides, dot, flat, dot_rowStrides es ds]
    push_cast
    rfl

/-- The extents of the axes made from extents and strides. -/
theorem Lemmas.ofLayouts_dims (dims : List Nat) (strs : List (List Int)) :
    (ofLayouts dims strs).map (·.1) = dims := by
  unfold ofLayouts
  rw [List.map_map]
  refine List.ext_getElem (by simp) fun k h1 h2 => ?_
  simp

/-- The strides of a layout on the axes made from extents and strides. -/
theorem Lemmas.ofLayouts_strides (dims : List Nat) (strs : List (List Int)) (l : Nat) (hl : l < strs.length)
    (hs : strs[l].length = dims.length) : strides (ofLayouts dims strs) l = strs[l] := by
  unfold strides ofLayouts
  rw [List.map_map]
  refine List.ext_getElem (by simp [hs]) fun k h1 h2 => ?_
  simp only [List.getElem_map, Function.comp, List.getElem_zipIdx, Nat.zero_add]
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hl, Option.map_some, Option.getD_some,
    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2, Option.getD_some]

/-- **The normalised axes give every work item the position it has on the axes**, in every layout: for a
position on the axes, `Axes.dot` of its indices on the normalised axes with the normalised strides is `Axes.dot`
of its indices with the strides of the layout. -/
theorem Lemmas.dot_normOf (dims : List Nat) (strs : List (List Int)) (l : Nat) (hl : l < strs.length)
    (hs : strs[l].length = dims.length) (i : Nat) (hi : i < dims.prod) :
    dot (digits ((normOf dims strs).map (·.1)) i) (strides (normOf dims strs) l) = dot (digits dims i) strs[l] := by
  obtain ⟨hp, hq⟩ := norm_spec (ofLayouts dims strs)
  rw [ofLayouts_dims] at hp hq
  have h := hq l i hi
  unfold pos at h
  rw [ofLayouts_dims] at h
  rw [digits_eq_dig _ i (by unfold normOf; rw [hp]; exact hi), digits_eq_dig dims i hi]
  have e := ofLayouts_strides dims strs l hl hs
  unfold strides at e
  rw [e] at h
  exact h

/-- The normalised axes have the positions of the axes. -/
theorem Lemmas.prod_normOf (dims : List Nat) (strs : List (List Int)) :
    ((normOf dims strs).map (·.1)).prod = dims.prod := by
  have := (norm_spec (ofLayouts dims strs)).1
  rw [ofLayouts_dims] at this
  exact this

/-- `Axes.dot` of two lists given by position is the sum of the products. -/
theorem Lemmas.dot_map (a : Nat → Nat) (b : Nat → Int) : ∀ (l : List Nat),
    dot (l.map a) (l.map b) = (l.map fun k => (a k : Int) * b k).sum :=
  Internal.dot_map a b

/-- The stride of the last axis is `1`. -/
theorem Lemmas.axisStride_last (dims : List Nat) (k : Nat) (hk : k + 1 = dims.length) :
    axisStride dims dims.length k = 1 :=
  Internal.axisStride_last dims k hk

/-- **The index a kernel computes for an entry is its index along the axis**: when the integers hold the strides
and the extents of the axes `dims`. -/
theorem Lemmas.digitZ_eq (f : Nat → Int) (dims : List Nat) (D : Nat) (e k : Nat) (hk : k < dims.length)
    (hs : ∀ j, j < dims.length → f (D + j) = (axisStride dims dims.length j : Nat))
    (he : ∀ j (h : j < dims.length), f (D + dims.length + j) = (dims[j] : Nat)) :
    digitZ f dims.length D (e : Int) k = (axisIndex dims e dims.length k : Nat) :=
  Internal.digitZ_eq f dims D e k hk hs he

/-- **The position a kernel computes for an entry**: the offset plus `Axes.dot` of the indices of the entry with
the strides, when the integers hold the strides and the extents of the axes `dims`. -/
theorem Lemmas.posZ_eq (f : Nat → Int) (dims : List Nat) (D B : Nat) (e : Nat)
    (hs : ∀ j, j < dims.length → f (D + j) = (axisStride dims dims.length j : Nat))
    (he : ∀ j (h : j < dims.length), f (D + dims.length + j) = (dims[j] : Nat)) :
    posZ f dims.length D B (e : Int)
      = f B + dot (digits dims e) ((List.range dims.length).map fun j => f (B + 1 + j)) :=
  Internal.posZ_eq f dims D B e hs he

/-- **The position `Expr.posAt` computes for the entry at the row-major position `e`**: the offset plus `Axes.dot`
of the indices of the entry with the strides of the layout. -/
theorem Lemmas.posZ_layoutInts (dims : List Nat) (off : Int) (strs : List Int) (hs : strs.length = dims.length)
    (e : Nat) :
    Axes.posZ (layoutInts dims off strs) dims.length 0 (2 * dims.length) (e : Int)
      = off + Axes.dot (Axes.digits dims e) strs :=
  Internal.posZ_layoutInts dims off strs hs e

/-- **The position `Expr.posAt` computes with `Axes.axesInts`** for a layout whose offset and strides start at
the position `pre.length` of the tail: the offset plus `Axes.dot` of the indices of the entry with the strides. -/
theorem Lemmas.posZ_axesInts (dims : List Nat) (pre post : List Int) (off : Int) (strs : List Int)
    (hs : strs.length = dims.length) (e : Nat) :
    Axes.posZ (axesInts dims (pre ++ off :: strs ++ post)) dims.length 0 (2 * dims.length + pre.length) (e : Int)
      = off + Axes.dot (Axes.digits dims e) strs :=
  Internal.posZ_axesInts dims pre post off strs hs e

end Axes

section Eval

open NumLean.Tensor

variable {R : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] {S : Sig} {Γ : List Ty}

/-- **The value of `Expr.axisSum`**: `acc` plus `Axes.dot` of the indices of the work item along the axes
`k, k + 1, …` with the values of the strides. -/
theorem Expr.Lemmas.eval_axisSum (c : Ctx R S) (ρ : Env R Γ) (r : Nat) : ∀ (strs : List (Expr S Γ .int)) (k : Nat)
    (acc : Expr S Γ .int),
    (Expr.axisSum r strs k acc).eval c ρ
      = acc.eval c ρ + Axes.dot ((List.range strs.length).map fun j => axisIndex c.odims c.gid r (k + j))
          (strs.map fun s => s.eval c ρ)
  | [], _, acc => by simp [Expr.axisSum, Axes.dot]
  | s :: ss, k, acc => by
    rw [Expr.axisSum, eval_axisSum c ρ r ss (k + 1), List.length_cons, Axes.Lemmas.digits_from, List.map_cons]
    show (acc.eval c ρ + ((axisIndex c.odims c.gid r k : Nat) : Int) * s.eval c ρ) + _
      = acc.eval c ρ + (((axisIndex c.odims c.gid r k : Nat) : Int) * s.eval c ρ + _)
    ring

omit [ROps R] in
/-- The value of the parameter `k` of `N` integer parameters. -/
theorem Env.Lemmas.get_ints : ∀ (N k : Nat) (h : k < N) (f : Nat → Int),
    (Env.ints (R := R) f N).get (ivar N k h) = f k
  | _ + 1, 0, _, _ => rfl
  | N + 1, k + 1, h, f => get_ints N k (Nat.lt_of_succ_lt_succ h) (fun j => f (j + 1))

/-- **The value of `Expr.layoutPos`**: the offset plus `Axes.dot` of the indices of the work item with the
strides, when the integer parameters have the values `f`. -/
theorem Expr.Lemmas.eval_layoutPos (c : Ctx R S) (ρ : Env R Γ) (r N B : Nat) (h : B + r < N)
    (lift : Var (List.replicate N Ty.int) .int → Var S.params .int) (f : Nat → Int)
    (hf : ∀ k (hk : k < N), c.params.get (lift (ivar N k hk)) = f k) :
    (Expr.layoutPos (Γ := Γ) r N B h lift).eval c ρ
      = f B + Axes.dot ((List.range r).map fun j => axisIndex c.odims c.gid r j)
          ((List.range r).map fun j => f (B + 1 + j)) := by
  unfold Expr.layoutPos
  rw [Expr.Lemmas.eval_axisSum, List.length_ofFn]
  congr 1
  · exact hf B (by omega)
  · congr 1
    · exact List.map_congr_left fun j _ => by rw [Nat.zero_add]
    · refine List.ext_getElem (by simp) fun j h1 h2 => ?_
      simp only [List.getElem_map, List.getElem_ofFn, List.getElem_range]
      exact hf _ _

/-- The value of `Expr.linSum`. -/
theorem Expr.Lemmas.eval_linSum (c : Ctx R S) (ρ : Env R Γ) : ∀ (l : List (Expr S Γ .int × Expr S Γ .int))
    (acc : Expr S Γ .int),
    (Expr.linSum l acc).eval c ρ = acc.eval c ρ + (l.map fun ab => ab.1.eval c ρ * ab.2.eval c ρ).sum
  | [], acc => by simp [Expr.linSum]
  | (a, b) :: t, acc => by
    rw [Expr.linSum, eval_linSum c ρ t]
    show (acc.eval c ρ + a.eval c ρ * b.eval c ρ) + _ = _
    simp only [List.map_cons, List.sum_cons]
    ring

/-- The value of `Expr.digitAt`. -/
theorem Expr.Lemmas.eval_digitAt (c : Ctx R S) (ρ : Env R Γ) (r N D : Nat) (hD : D + 2 * r ≤ N)
    (lift : Var (List.replicate N Ty.int) .int → Var S.params .int) (f : Nat → Int)
    (hf : ∀ k (hk : k < N), c.params.get (lift (ivar N k hk)) = f k) (e : Expr S Γ .int) (k : Fin r) :
    (Expr.digitAt r N D hD lift e k).eval c ρ = Axes.digitZ f r D (e.eval c ρ) k.val := by
  unfold Expr.digitAt Axes.digitZ
  by_cases h1 : k.val + 1 = r <;> by_cases h0 : k.val = 0 <;>
    (simp only [h1, ↓reduceIte]; simp only [h0, ↓reduceIte, Expr.eval, IBin.eval, hf])

/-- **The value of `Expr.posAt`**: `Axes.posZ` of the value of the entry position, when the integer parameters
have the values `f`. -/
theorem Expr.Lemmas.eval_posAt (c : Ctx R S) (ρ : Env R Γ) (r N D B : Nat) (hD : D + 2 * r ≤ N) (hB : B + r < N)
    (lift : Var (List.replicate N Ty.int) .int → Var S.params .int) (f : Nat → Int)
    (hf : ∀ k (hk : k < N), c.params.get (lift (ivar N k hk)) = f k) (e : Expr S Γ .int) :
    (Expr.posAt r N D B hD hB lift e).eval c ρ = Axes.posZ f r D B (e.eval c ρ) := by
  unfold Expr.posAt Axes.posZ
  rw [Expr.Lemmas.eval_linSum, List.ofFn_eq_map, List.map_map]
  congr 1
  · exact hf B (by omega)
  · congr 1
    refine List.map_congr_left fun k _ => ?_
    show (Expr.digitAt r N D hD lift e k).eval c ρ * _ = _
    rw [Expr.Lemmas.eval_digitAt c ρ r N D hD lift f hf]
    congr 1
    exact hf _ _

end Eval

end NumLean.KernelLang
