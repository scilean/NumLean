module

public import NumLean.Kernel.Host.MapRun
public import NumLean.Kernel.Lib.MapStepLemmas
public import NumLean.Kernel.MapExpr.BasicLemmas

/-!
# Element-wise maps of any tree by the compiled steps: the proofs

The theorems about `Host/MapRun.lean`, listed in `Host/MapRunLemmas.lean`:

* `MapRun.Lemmas.compile_eval`: the node of a tree is the tree;
* `MapRun.Lemmas.read_step`: an entry after a step;
* `MapRun.Lemmas.evalOp_val`: the operand of a node at a chunk is the node at the entries of the chunk;
* `MapRun.Lemmas.read_runRoot`: the chunk of `xs` after the last operation;
* `MapRun.Lemmas.read_loop`, `read_mapRange`, `getElem_mapRange`: the entries of the result.
-/

@[expose] public section

namespace NumLean.KernelLang.Host.MapRun.Lemmas

open NumLean.Tensor NumLean.KernelLang.MapStep

variable {R : Type} [ROps R] {nv np : Nat}

/-! ### The node of a tree -/

/-- A tree without an input does not depend on the inputs. -/
theorem eval_closed : ∀ (t : MapExpr R nv np), closed t = true → ∀ (v v' : Fin nv → R) (params : Fin np → R),
    t.eval v params = t.eval v' params := by
  intro t
  induction t with
  | var i => intro h; simp [closed] at h
  | param i => intro _ _ _ _; rfl
  | lit c => intro _ _ _ _; rfl
  | add a b iha ihb | sub a b iha ihb | mul a b iha ihb | div a b iha ihb | min a b iha ihb | max a b iha ihb =>
    intro h v v' params
    simp only [closed, Bool.and_eq_true] at h
    simp only [MapExpr.eval, iha h.1 v v' params, ihb h.2 v v' params]
  | neg a ih | abs a ih | sqrt a ih | exp a ih | log a ih | sin a ih | cos a ih =>
    intro h v v' params
    simp only [closed] at h
    simp only [MapExpr.eval, ih h v v' params]

/-- **The node of a tree is the tree**: at the inputs `vx` (the input `0`) and `vy` (the others). -/
theorem compile_eval (params : Fin np → R) (vx vy : R) :
    ∀ t : MapExpr R nv np, (compile t).eval params vx vy = t.eval (fun i => if i.val = 0 then vx else vy) params := by
  intro t
  induction t with
  | var i =>
    simp only [compile, closed, Bool.false_eq_true, ↓reduceIte]
    split <;> simp_all [Node.eval, MapExpr.eval]
  | param i => simp [compile, Node.eval, MapExpr.eval]
  | lit c => simp [compile, Node.eval, MapExpr.eval]
  | add a b iha ihb | sub a b iha ihb | mul a b iha ihb | div a b iha ihb | min a b iha ihb | max a b iha ihb =>
    simp only [compile]
    split
    · next h => exact eval_closed _ h _ _ _
    · simp only [Node.eval, RBin.eval, iha, ihb, MapExpr.eval]
  | neg a ih | abs a ih | sqrt a ih | exp a ih | log a ih | sin a ih | cos a ih =>
    simp only [compile]
    split
    · next h => exact eval_closed _ h _ _ _
    · simp only [Node.eval, RUn.eval, ih, MapExpr.eval]

variable {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R]

/-! ### Reads -/

/-- A read inside the tensor is its entry. -/
theorem rd_of_lt {q : Nat} (X : R^[q]) (p : Nat) (hp : p < q) : rd X (p : Int) = X[(⟨p, hp⟩ : Fin q)] :=
  AnyBuf.Lemmas.read_ofTensor X ⟨p, hp⟩

/-- A read outside the tensor is zero. -/
theorem rd_of_not {q : Nat} (X : R^[q]) (p : Int) (hp : ¬ (0 ≤ p ∧ p.toNat < q)) : rd X p = 0 := by
  unfold rd BufView.read
  split
  · next h => exact absurd (by simpa using h) hp
  · rfl

/-- Two tensors with the same reads are equal. -/
theorem ext_rd {q : Nat} (X Y : R^[q]) (h : ∀ p : Nat, p < q → rd X p = rd Y p) : X = Y := by
  ext i
  rw [← rd_of_lt X i.val i.isLt, ← rd_of_lt Y i.val i.isLt]
  exact h i.val i.isLt

variable [MapSteps R]

/-- **An entry after a step**: the operation of its code where it stores, the entry of `D` elsewhere. -/
theorem read_step (i : Nat) (od oa ob : Int) (s : R) {m na nb : Nat} (D : R^[m]) (A : R^[na]) (B : R^[nb])
    (e : Nat) (p : Int) :
    rd (MapSteps.step (Rt := Rt) i od oa ob s D A B e) p
      = if od ≤ p ∧ p < od + e ∧ 0 ≤ p ∧ p < m then
          (MapStep.code i).eval (srcVal (AnyBuf.ofTensor D).view (AnyBuf.ofTensor A).view (AnyBuf.ofTensor B).view od oa ob s
            (p - od).toNat)
        else rd D p := by
  rw [MapSteps.step_eq]
  by_cases hp : 0 ≤ p ∧ p.toNat < m
  · have hpe : p = ((p.toNat : Nat) : Int) := by omega
    rw [hpe, rd_of_lt _ _ hp.2]
    refine (KernelLang.MapStep.Lemmas.getElem_evalTensorAt (MapStep.code i) od oa ob s D A B e ⟨p.toNat, hp.2⟩).trans ?_
    split_ifs with h1 h2 h2
    · rfl
    · exact absurd ⟨h1.1, h1.2, by omega, by omega⟩ h2
    · exact absurd ⟨h2.1, h2.2.1⟩ h1
    · rw [rd_of_lt D _ hp.2]
  · rw [rd_of_not _ _ hp, rd_of_not _ _ hp]
    split_ifs with h
    · exact absurd ⟨h.2.2.1, by omega⟩ hp
    · rfl

/-- The codes of the binary steps. -/
theorem code_bin (op : RBin) :
    MapStep.code (binIdx op * 8 + 0) = .bin op .d .a ∧ MapStep.code (binIdx op * 8 + 1) = .bin op .a .d ∧
    MapStep.code (binIdx op * 8 + 2) = .bin op .d .s ∧ MapStep.code (binIdx op * 8 + 3) = .bin op .s .d ∧
    MapStep.code (binIdx op * 8 + 4) = .bin op .a .b ∧ MapStep.code (binIdx op * 8 + 5) = .bin op .a .s ∧
    MapStep.code (binIdx op * 8 + 6) = .bin op .s .a ∧ MapStep.code (binIdx op * 8 + 7) = .bin op .d .d := by
  cases op <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- The codes of the unary steps. -/
theorem code_un (op : RUn) : MapStep.code (48 + unIdx op * 2 + 0) = .un op .d ∧ MapStep.code (48 + unIdx op * 2 + 1) = .un op .a := by
  cases op <;> exact ⟨rfl, rfl⟩

/-- An entry of the register after a binary step into it (at the offset `0`), inside the chunk. -/
theorem rd_binStep (op : RBin) (f : Nat) (oa ob : Int) (s : R) {C na nb : Nat} (T : R^[C])
    (A : R^[na]) (B : R^[nb]) (c g : Nat) (hg : g < c) (hc : c ≤ C) :
    rd (binStep (Rt := Rt) op f 0 oa ob s T A B c) g
      = (MapStep.code (binIdx op * 8 + f)).eval (srcVal (AnyBuf.ofTensor T).view (AnyBuf.ofTensor A).view
          (AnyBuf.ofTensor B).view 0 oa ob s g) := by
  unfold binStep
  rw [read_step]
  split_ifs with h
  · simp only [Int.sub_zero, Int.toNat_natCast]
  · exact absurd ⟨by omega, by omega, by omega, by omega⟩ h

/-- An entry of the register after a unary step into it (at the offset `0`), inside the chunk. -/
theorem rd_unStep (op : RUn) (f : Nat) (oa ob : Int) (s : R) {C na nb : Nat} (T : R^[C]) (A : R^[na])
    (B : R^[nb]) (c g : Nat) (hg : g < c) (hc : c ≤ C) :
    rd (unStep (Rt := Rt) op f 0 oa ob s T A B c) g
      = (MapStep.code (48 + unIdx op * 2 + f)).eval (srcVal (AnyBuf.ofTensor T).view (AnyBuf.ofTensor A).view
          (AnyBuf.ofTensor B).view 0 oa ob s g) := by
  unfold unStep
  rw [read_step]
  split_ifs with h
  · simp only [Int.sub_zero, Int.toNat_natCast]
  · exact absurd ⟨by omega, by omega, by omega, by omega⟩ h

/-! ### A node at a chunk -/

section Chunk

variable {n k C : Nat} (xs : R^[n]) (ys : R^[k]) (ox oy : Int) (c : Nat)

/-- **The operand of a unary operation** is the operation of the operand, inside the chunk. -/
theorem unOp_val (op : RUn) (a : Opnd R (R^[C])) (pool : List (R^[C])) (g : Nat) (hg : g < c) (hc : c ≤ C) :
    (unOp (Rt := Rt) xs ys ox oy c op a pool).1.val xs ys ox oy g = op.eval (a.val xs ys ox oy g) := by
  obtain ⟨h0, h1⟩ := code_un op
  cases a with
  | sc v => rfl
  | reg T =>
    simp only [unOp, Opnd.val]
    rw [rd_unStep op 0 _ _ _ T _ _ c g hg hc, h0]
    simp [Code.eval, srcVal, rd]
  | x =>
    simp only [unOp, Opnd.val]
    rw [rd_unStep op 1 _ _ _ _ _ _ c g hg hc, h1]
    simp [Code.eval, srcVal, rd]
  | y =>
    simp only [unOp, Opnd.val]
    rw [rd_unStep op 1 _ _ _ _ _ _ c g hg hc, h1]
    simp [Code.eval, srcVal, rd]

/-- **The operand of a binary operation** is the operation of the operands, inside the chunk. -/
theorem binOp_val (op : RBin) (l r : Opnd R (R^[C])) (pool : List (R^[C])) (g : Nat) (hg : g < c) (hc : c ≤ C) :
    (binOp (Rt := Rt) xs ys ox oy c op l r pool).1.val xs ys ox oy g
      = op.eval (l.val xs ys ox oy g) (r.val xs ys ox oy g) := by
  obtain ⟨h0, h1, h2, h3, h4, h5, h6, _⟩ := code_bin op
  cases l <;> cases r <;> simp only [binOp, Opnd.val] <;>
    first
    | (rw [rd_binStep op 0 _ _ _ _ _ _ c g hg hc, h0]; simp [Code.eval, srcVal, rd])
    | (rw [rd_binStep op 1 _ _ _ _ _ _ c g hg hc, h1]; simp [Code.eval, srcVal, rd])
    | (rw [rd_binStep op 2 _ _ _ _ _ _ c g hg hc, h2]; simp [Code.eval, srcVal, rd])
    | (rw [rd_binStep op 3 _ _ _ _ _ _ c g hg hc, h3]; simp [Code.eval, srcVal, rd])
    | (rw [rd_binStep op 4 _ _ _ _ _ _ c g hg hc, h4]; simp [Code.eval, srcVal, rd])
    | (rw [rd_binStep op 5 _ _ _ _ _ _ c g hg hc, h5]; simp [Code.eval, srcVal, rd])
    | (rw [rd_binStep op 6 _ _ _ _ _ _ c g hg hc, h6]; simp [Code.eval, srcVal, rd])

/-- **The operand of a node at a chunk is the node at the entries of the chunk.** -/
theorem evalOp_val (params : Fin np → R) (g : Nat) (hg : g < c) (hc : c ≤ C) :
    ∀ (nd : Node R nv np) (pool : List (R^[C])),
      (evalOp (Rt := Rt) xs ys ox oy c params nd pool).1.val xs ys ox oy g
        = nd.eval params (rd xs (ox + g)) (rd ys (oy + g)) := by
  intro nd
  induction nd with
  | x => intro _; rfl
  | y => intro _; rfl
  | sc t => intro _; rfl
  | un op a ih =>
    intro pool
    simp only [evalOp]
    rw [unOp_val xs ys ox oy c op _ _ g hg hc, ih]
    rfl
  | bin op a b iha ihb =>
    intro pool
    simp only [evalOp]
    rw [binOp_val xs ys ox oy c op _ _ _ g hg hc, iha, ihb]
    rfl

/-- The operand of a node that reads an input is not a scalar. -/
theorem evalOp_not_sc (params : Fin np → R) :
    ∀ (nd : Node R nv np), nd.hasIn = true → ∀ (pool : List (R^[C])) (v : R),
      (evalOp (Rt := Rt) xs ys ox oy c params nd pool).1 ≠ .sc v := by
  intro nd
  induction nd with
  | x => intro _ _ _ h; cases h
  | y => intro _ _ _ h; cases h
  | sc t => intro h; simp [Node.hasIn] at h
  | un op a ih =>
    intro h pool v
    simp only [Node.hasIn] at h
    simp only [evalOp]
    generalize hva : evalOp xs ys ox oy c params a pool = va
    obtain ⟨o, p⟩ := va
    have := ih h pool
    rw [hva] at this
    cases o with
    | sc w => exact absurd rfl (this w)
    | _ => simp [unOp]
  | bin op a b iha ihb =>
    intro h pool v
    simp only [Node.hasIn, Bool.or_eq_true] at h
    simp only [evalOp]
    generalize hva : evalOp xs ys ox oy c params a pool = va
    obtain ⟨o, p⟩ := va
    generalize hvb : evalOp xs ys ox oy c params b p = vb
    obtain ⟨o', p'⟩ := vb
    rcases h with h | h
    · have := iha h pool
      rw [hva] at this
      cases o with
      | sc w => exact absurd rfl (this w)
      | _ => cases o' <;> simp [binOp]
    · have := ihb h p
      rw [hvb] at this
      cases o' with
      | sc w => exact absurd rfl (this w)
      | _ => cases o <;> simp [binOp]

end Chunk

/-! ### The last operation -/

/-- An entry after a step into `D` at the offset `od ≥ 0`, inside `D`. -/
theorem rd_root (i : Nat) (od oa ob : Int) (s : R) {m na nb : Nat} (D : R^[m]) (A : R^[na]) (B : R^[nb])
    (e p : Nat) (hp : p < m) :
    rd (MapSteps.step (Rt := Rt) i od oa ob s D A B e) p
      = if od ≤ p ∧ (p : Int) < od + e then
          (MapStep.code i).eval (srcVal (AnyBuf.ofTensor D).view (AnyBuf.ofTensor A).view (AnyBuf.ofTensor B).view
            od oa ob s ((p : Int) - od).toNat)
        else rd D p := by
  rw [read_step]
  split_ifs with h1 h2 h2
  · rfl
  · exact absurd ⟨h1.1, h1.2.1⟩ h2
  · exact absurd ⟨h2.1, h2.2, by omega, by omega⟩ h1
  · rfl

section Root

variable {n k C : Nat} (xs : R^[n]) (ys : R^[k]) (ox oy : Int) (c : Nat)

/-- **The chunk after the last unary operation**: the operation of the operand there, `xs` elsewhere. -/
theorem rd_rootUn (op : RUn) (a : Opnd R (R^[C])) (ha : ∀ v, a ≠ .sc v) (pool : List (R^[C])) (p : Nat)
    (hp : p < n) :
    rd (rootUn (Rt := Rt) xs ys ox oy c op a pool).1 p
      = if ox ≤ p ∧ (p : Int) < ox + c then op.eval (a.val xs ys ox oy ((p : Int) - ox).toNat) else rd xs p := by
  obtain ⟨h0, h1⟩ := code_un op
  cases a with
  | sc v => exact absurd rfl (ha v)
  | x =>
    simp only [rootUn, unStep]
    rw [rd_root _ _ _ _ _ _ _ _ _ _ hp, h0]
    rfl
  | y =>
    simp only [rootUn, unStep]
    rw [rd_root _ _ _ _ _ _ _ _ _ _ hp, h1]
    rfl
  | reg T =>
    simp only [rootUn, unStep]
    rw [rd_root _ _ _ _ _ _ _ _ _ _ hp, h1]
    simp [Code.eval, srcVal, Opnd.val, rd]

/-- **The chunk after the last binary operation**: the operation of the operands there, `xs` elsewhere. -/
theorem rd_rootBin (op : RBin) (l r : Opnd R (R^[C])) (hlr : ¬ ((∃ v, l = .sc v) ∧ ∃ v, r = .sc v))
    (pool : List (R^[C])) (p : Nat) (hp : p < n) :
    rd (rootBin (Rt := Rt) xs ys ox oy c op l r pool).1 p
      = if ox ≤ p ∧ (p : Int) < ox + c then
          op.eval (l.val xs ys ox oy ((p : Int) - ox).toNat) (r.val xs ys ox oy ((p : Int) - ox).toNat)
        else rd xs p := by
  obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7⟩ := code_bin op
  cases l <;> cases r <;> simp only [rootBin, binStep]
  case sc.sc u v => exact absurd ⟨⟨u, rfl⟩, ⟨v, rfl⟩⟩ hlr
  all_goals
    rw [rd_root _ _ _ _ _ _ _ _ _ _ hp]
    first
    | rw [h0] | rw [h1] | rw [h2] | rw [h3] | rw [h4] | rw [h5] | rw [h6] | rw [h7]
  all_goals simp [Code.eval, srcVal, Opnd.val, rd]

/-- **The chunk of `xs` after the node**: the node at the entries of the chunk there, `xs` elsewhere. -/
theorem rd_runRoot (params : Fin np → R) (nd : Node R nv np) (hnd : nd.rootOk = true) (hc : c ≤ C)
    (pool : List (R^[C])) (p : Nat) (hp : p < n) :
    rd (runRoot (Rt := Rt) xs ys ox oy c params nd pool).1 p
      = if ox ≤ p ∧ (p : Int) < ox + c then nd.eval params (rd xs p) (rd ys (oy + ((p : Int) - ox)))
        else rd xs p := by
  have hg : ∀ (h : ox ≤ p ∧ (p : Int) < ox + c), ((p : Int) - ox).toNat < c := fun h => by omega
  have hx : ∀ (h : ox ≤ p ∧ (p : Int) < ox + c), ox + ((((p : Int) - ox).toNat : Nat) : Int) = p :=
    fun h => by omega
  have hy : ∀ (h : ox ≤ p ∧ (p : Int) < ox + c), oy + ((((p : Int) - ox).toNat : Nat) : Int) = oy + (p - ox) :=
    fun h => by omega
  cases nd with
  | x => simp only [runRoot]; split <;> rfl
  | y => simp [Node.rootOk] at hnd
  | sc t => simp [Node.rootOk] at hnd
  | un op a =>
    simp only [Node.rootOk] at hnd
    simp only [runRoot]
    rw [rd_rootUn xs ys ox oy c op _ (evalOp_not_sc xs ys ox oy c params a hnd pool) _ p hp]
    split
    · next h => rw [evalOp_val xs ys ox oy c params _ (hg h) hc, hx h, hy h]; rfl
    · rfl
  | bin op a b =>
    simp only [Node.rootOk] at hnd
    simp only [runRoot]
    rw [rd_rootBin xs ys ox oy c op _ _ ?_ _ p hp]
    · split
      · next h => rw [evalOp_val xs ys ox oy c params _ (hg h) hc, evalOp_val xs ys ox oy c params _ (hg h) hc,
          hx h, hy h]; rfl
      · rfl
    · rintro ⟨⟨u, hu⟩, ⟨v, hv⟩⟩
      rcases Bool.or_eq_true _ _ ▸ hnd with h | h
      · exact evalOp_not_sc xs ys ox oy c params a h pool u hu
      · exact evalOp_not_sc xs ys ox oy c params b h _ v hv

end Root

section Chunk

variable {n k C : Nat} (xs : R^[n]) (ys : R^[k]) (ox oy : Int) (c : Nat)

/-! ### The spine -/

omit [ROps R] in
/-- A node that is `x` is `x`. -/
theorem isX_eq {nd : Node R nv np} (h : nd.isX = true) : nd = .x := by
  cases nd <;> simp_all [Node.isX]

/-- A node that does not read `x` does not depend on it. -/
theorem eval_noX (params : Fin np → R) (vx vx' vy : R) :
    ∀ (nd : Node R nv np), nd.hasX = false → nd.eval params vx vy = nd.eval params vx' vy := by
  intro nd
  induction nd with
  | x => intro h; cases h
  | y => intro _; rfl
  | sc t => intro _; rfl
  | un op a ih => intro h; simp only [Node.hasX] at h; simp only [Node.eval, ih h]
  | bin op a b iha ihb =>
    intro h
    simp only [Node.hasX, Bool.or_eq_false_iff] at h
    simp only [Node.eval, iha h.1, ihb h.2]

/-- The operand of a node that does not read `x` is not the input `x`. -/
theorem evalOp_not_x (params : Fin np → R) :
    ∀ (nd : Node R nv np), nd.hasX = false → ∀ (pool : List (R^[C])),
      (evalOp (Rt := Rt) xs ys ox oy c params nd pool).1 ≠ .x := by
  intro nd
  induction nd with
  | x => intro h; cases h
  | y => intro _ _ h; cases h
  | sc t => intro _ _ h; cases h
  | un op a ih =>
    intro h pool
    simp only [Node.hasX] at h
    simp only [evalOp]
    generalize hva : evalOp xs ys ox oy c params a pool = va
    obtain ⟨o, q⟩ := va
    have := ih h pool
    rw [hva] at this
    cases o with
    | x => exact absurd rfl this
    | _ => simp [unOp]
  | bin op a b iha ihb =>
    intro h pool
    simp only [evalOp]
    generalize evalOp xs ys ox oy c params a pool = va
    obtain ⟨o, q⟩ := va
    generalize evalOp xs ys ox oy c params b q = vb
    obtain ⟨o', q'⟩ := vb
    cases o <;> cases o' <;> simp [binOp]

omit [MapSteps R] in
/-- The value of an operand other than `x` does not read `xs`. -/
theorem val_of_ne_x {xs' : R^[n]} (o : Opnd R (R^[C])) (ho : o ≠ .x) (g : Nat) :
    o.val xs' ys ox oy g = o.val xs ys ox oy g := by
  cases o with
  | x => exact absurd rfl ho
  | _ => rfl

end Chunk

section Spine

variable {n k C : Nat} (ys : R^[k]) (ox oy : Int) (c : Nat)

/-- **The chunk of `xs` after a spine**: the node at the entries of the chunk there, `xs` elsewhere. -/
theorem rd_runSpine (params : Fin np → R) (hc : c ≤ C) :
    ∀ (nd : Node R nv np), nd.spine = true → ∀ (xs : R^[n]) (pool : List (R^[C])) (p : Nat), p < n →
      rd (runSpine (Rt := Rt) ys ox oy c params nd xs pool).1 p
        = if ox ≤ p ∧ (p : Int) < ox + c then nd.eval params (rd xs p) (rd ys (oy + ((p : Int) - ox)))
          else rd xs p := by
  have hx : ∀ (p : Nat) (h : ox ≤ p ∧ (p : Int) < ox + c), ox + ((((p : Int) - ox).toNat : Nat) : Int) = p :=
    fun _ h => by omega
  have hg : ∀ (p : Nat) (h : ox ≤ p ∧ (p : Int) < ox + c), ((p : Int) - ox).toNat < c := fun _ h => by omega
  have hy : ∀ (p : Nat) (h : ox ≤ p ∧ (p : Int) < ox + c),
      oy + ((((p : Int) - ox).toNat : Nat) : Int) = oy + (p - ox) := fun _ h => by omega
  intro nd
  induction nd with
  | x => intro _ xs pool p _; simp only [runSpine]; split <;> rfl
  | y => intro h; simp [Node.spine] at h
  | sc t => intro h; simp [Node.spine] at h
  | un op a ih =>
    intro hs xs pool p hp
    simp only [Node.spine] at hs
    simp only [runSpine]
    rw [rd_rootUn _ ys ox oy c op .x (fun _ h => by cases h) _ p hp, ih hs xs pool p hp]
    split
    · next h =>
      simp only [Opnd.val]
      rw [hx p h, ih hs xs pool p hp, ite_eq_left h]
      rfl
    · rfl
  | bin op a b iha ihb =>
    intro hs xs pool p hp
    simp only [runSpine]
    split
    · next hxx =>
      simp only [Bool.and_eq_true] at hxx
      obtain rfl := isX_eq hxx.1
      obtain rfl := isX_eq hxx.2
      rw [rd_rootBin xs ys ox oy c op .x .x (fun h => by obtain ⟨⟨_, h⟩, _⟩ := h; cases h) _ p hp]
      split
      · next h => simp only [Opnd.val]; rw [hx p h]; rfl
      · rfl
    · next hxx =>
      split
      · next h1 =>
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at h1
        rw [rd_rootBin _ ys ox oy c op .x _ (fun h => by obtain ⟨⟨_, h⟩, _⟩ := h; cases h) _ p hp,
          iha h1.1 xs _ p hp]
        split
        · next h =>
          rw [val_of_ne_x xs ys ox oy _ (evalOp_not_x xs ys ox oy c params b h1.2 pool) _,
            evalOp_val xs ys ox oy c params _ (hg p h) hc]
          simp only [Opnd.val, hx p h, hy p h]
          rw [iha h1.1 xs _ p hp, ite_eq_left h]
          rfl
        · rfl
      · next h1 =>
        split
        · next h2 =>
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at h2
          rw [rd_rootBin _ ys ox oy c op _ .x (fun h => by obtain ⟨_, ⟨_, h⟩⟩ := h; cases h) _ p hp,
            ihb h2.2 xs _ p hp]
          split
          · next h =>
            rw [val_of_ne_x xs ys ox oy _ (evalOp_not_x xs ys ox oy c params a h2.1 pool) _,
              evalOp_val xs ys ox oy c params _ (hg p h) hc]
            simp only [Opnd.val, hx p h, hy p h]
            rw [ihb h2.2 xs _ p hp, ite_eq_left h]
            rfl
          · rfl
        · next h2 =>
          simp only [Node.spine] at hs
          simp_all

/-- **The chunk of `xs` after the node**, for a node that `runChunk` computes (`Node.runs`). -/
theorem rd_runChunk (xs : R^[n]) (params : Fin np → R) (nd : Node R nv np) (hnd : nd.runs = true) (hc : c ≤ C)
    (pool : List (R^[C])) (p : Nat) (hp : p < n) :
    rd (runChunk (Rt := Rt) xs ys ox oy c params nd pool).1 p
      = if ox ≤ p ∧ (p : Int) < ox + c then nd.eval params (rd xs p) (rd ys (oy + ((p : Int) - ox)))
        else rd xs p := by
  unfold runChunk
  split
  · next h => exact rd_runSpine ys ox oy c params hc nd h xs pool p hp
  · next h =>
    simp only [Node.runs, h, Bool.false_or] at hnd
    exact rd_runRoot xs ys ox oy c params nd hnd hc pool p hp

end Spine

/-! ### The chunks -/

section Loop

variable (params : Fin np → R) (nd : Node R nv np) {n k C : Nat} (ys : R^[k]) (x0 y0 N : Nat) (X0 : R^[n])

/-- The value the entry `p` of the result has, from the tensor `X0` before the map. -/
def target (p : Nat) : R := if x0 ≤ p ∧ p < x0 + N then nd.eval params (rd X0 p) (rd ys ((y0 : Int) + ((p : Int) - x0)))
  else rd X0 p

/-- **The chunks from `o` on**: the entries before `x0 + o` done, the others as in `X0`, give the result. -/
theorem rd_loop (hnd : nd.runs = true) (hC : 1 ≤ C) :
    ∀ (fuel o : Nat) (xs : R^[n]) (pool : List (R^[C])), N ≤ fuel * C + o →
      (∀ p, p < n → rd xs p = if x0 ≤ p ∧ p < x0 + min o N then target params nd ys x0 y0 N X0 p else rd X0 p) →
      ∀ p, p < n → rd (loop (Rt := Rt) params nd ys x0 y0 N fuel o xs pool) p = target params nd ys x0 y0 N X0 p := by
  intro fuel
  induction fuel with
  | zero =>
    intro o xs pool hN hxs p hp
    simp only [loop]
    rw [hxs p hp, Nat.min_eq_right (by omega)]
    unfold target
    split <;> simp_all
  | succ fuel ih =>
    intro o xs pool hN hxs p hp
    simp only [loop]
    split
    · next ho =>
      refine ih (o + C) _ _ (by rw [Nat.succ_mul] at hN; omega) (fun q hq => ?_) p hp
      rw [rd_runChunk ys _ _ _ xs params nd hnd (Nat.min_le_left _ _) pool q hq]
      split
      · next hin =>
        rw [ite_eq_left ⟨by omega, by omega⟩, hxs q hq, ite_eq_right (by omega)]
        unfold target
        rw [ite_eq_left ⟨by omega, by omega⟩]
        congr 2
        omega
      · next hin =>
        rw [hxs q hq]
        by_cases h1 : x0 ≤ q ∧ q < x0 + min o N
        · rw [ite_eq_left h1, ite_eq_left ⟨h1.1, by omega⟩]
        · rw [ite_eq_right h1, ite_eq_right (by omega)]
    · next ho =>
      rw [hxs p hp, Nat.min_eq_right (by omega)]
      unfold target
      split <;> simp_all

end Loop

/-- **The entries of `mapRange`**: the node at the entries `x0, …, x0 + N - 1` of `xs` (and at the entries
`y0, …` of `ys`), the entries of `xs` elsewhere. -/
theorem rd_mapRange (params : Fin np → R) (nd : Node R nv np) (hnd : nd.runs = true) {n k : Nat} (xs : R^[n])
    (ys : R^[k]) (x0 y0 N C : Nat) (p : Nat) (hp : p < n) :
    rd (mapRange (Rt := Rt) params nd xs ys x0 y0 N C) p = target params nd ys x0 y0 N xs p := by
  unfold mapRange
  have h1 : 1 ≤ max 1 (min C N) := Nat.le_max_left _ _
  refine rd_loop params nd ys x0 y0 N xs hnd h1 _ 0 xs [] ?_ (fun q _ => ?_) p hp
  · generalize max 1 (min C N) = C' at h1 ⊢
    have := Nat.div_add_mod (N + C' - 1) C'
    have := Nat.mod_lt (N + C' - 1) (by omega : 0 < C')
    rw [Nat.mul_comm]
    omega
  · rw [ite_eq_right (by omega)]

end NumLean.KernelLang.Host.MapRun.Lemmas
