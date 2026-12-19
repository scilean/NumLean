/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Run.ElemKernel
public import NumLean.Kernel.IR.ElemKernelLemmas
public import NumLean.Kernel.IR.OwnLoads
public import NumLean.Kernel.Run.Internal.ElemKernelInPlace

/-!
# The launch of a per-element kernel returns its elements

`ElemKernel.Lemmas.outStores_toKernel`: the launch of `k.toKernel` stores, for every work item `g`, the scalars of
its element at `w g, …, w g + w - 1`, so it stores to every scalar of its output (`ElemKernel.Lemmas.covers_toKernel`, `Run/ElemKernel.lean`).
`ElemKernel.Lemmas.getElem_runFlat`: in every model and on every backend, the scalar `w g + c` of the launch of a
per-element kernel is the scalar `c` of the element `k.evalAt … g` of the work item `g`. The specification of a
per-element kernel is therefore `ElemKernel.evalAt`: `ElemKernel.Lemmas.getElem_run` says so for the tensor over
an index type (`ElemKernel.Lemmas.getElem_runArr` for a kernel of small arrays), and a proof about one never looks at the work-group program
underneath.

**In place, elements of any width** (`ElemKernel.runFlatInPlace`): `ElemKernel.Lemmas.inPlaceW_of_ownLoads`:
a per-element kernel that loads the buffer `j` only at the scalars of its own element may store into it, by a check on the
syntax (`Body.ownLoads`, `IR/OwnLoads.lean`); `inPlaceW_of_ownLoadsAx`: the same with loads `x[i, j]` at the indices of
a launch with two axes, when the buffer has the extent of the second axis of the launch; `getElem_runFlatInPlace`: the
result holds the elements computed from the contents of the buffer before the launch.

**In place, reals** (`ElemKernel.runInPlace`): `ElemKernel.Lemmas.inPlace_of_own`: a per-element kernel of reals that
loads the buffer `j` at its own index only may store into it, for every launch (the hypothesis is about the
body alone, in any context, so it is proved once per kernel by unfolding the body); `inPlace_of_item` is the
same with the hypothesis for the work items of the launch only. `ElemKernel.Lemmas.getElem_runInPlace`: the
entry `i` of the result is the element `k.evalAt … i` computed from the contents of the buffer before the
launch.
-/

@[expose] public section

namespace NumLean.KernelLang

open NumLean.Tensor

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] {out : Ty}

/-- **What the launch of the kernel of a per-element kernel stores to its output**: for every work item `g`, the
scalars of its element at `w g, …, w g + w - 1`, `w` the width of the element type. -/
theorem ElemKernel.Lemmas.outStores_toKernel (k : ElemKernel out) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) :
    k.toKernel.outStores params bufs gdims 0
      = (List.range (axesSize gdims)).flatMap fun g => (List.range out.outWidth).map fun c =>
          (((out.outWidth * g + c : Nat) : Int), out.scalar (k.evalAt params bufs g gdims) c) :=
  ElemKernel.Internal.outStores_toKernel (k := k) (params := params) (bufs := bufs) (gdims := gdims)

/-- The scalar `c` of the work item `g` is inside the flat storage of the output. -/
theorem ElemKernel.Lemmas.scalar_lt {w G g c : Nat} (hg : g < G) (hc : c < w) : w * g + c < G * w :=
  calc w * g + c < w * g + w := Nat.add_lt_add_left hc _
    _ = w * (g + 1) := (Nat.mul_succ w g).symm
    _ ≤ w * G := Nat.mul_le_mul_left w hg
    _ = G * w := Nat.mul_comm w G

/-- **The launch of a per-element kernel returns the elements of its work items**: the scalar `c` of the work item
`g` is the scalar `c` of `k.evalAt params … g gdims`. -/
theorem ElemKernel.Lemmas.getElem_runFlat [KernelOps R] (k : ElemKernel out) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {K : Kernel} {hK : K = k.toKernel} (g c : Nat)
    (hg : g < axesSize gdims) (hc : c < out.outWidth) :
    (k.runFlat params ins gdims K hK)[(⟨out.outWidth * g + c, ElemKernel.Lemmas.scalar_lt hg hc⟩ :
        Fin (axesSize gdims * out.outWidth))]
      = out.scalar (k.evalAt params (Ins.views k.sig.bufs ins) g gdims) c := by
  unfold ElemKernel.runFlat
  refine Kernel.Lemmas.getElem_run_of_store k.toKernel params ins gdims _ _ _ _ _ ?_
  rw [ElemKernel.Lemmas.outStores_toKernel]
  exact List.mem_flatMap.mpr ⟨g, List.mem_range.mpr hg, List.mem_map.mpr ⟨c, List.mem_range.mpr hc, rfl⟩⟩

/-- The scalar of the work item `g` of a launch of a per-element kernel of reals is its element. -/
theorem ElemKernel.Lemmas.getElem_runFlat_real [KernelOps R] (k : ElemKernel .real) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) {K : Kernel} {hK : K = k.toKernel} (g : Nat)
    (hg : g < axesSize gdims) :
    (k.runFlat params ins gdims K hK)[g]'(by show g < axesSize gdims * 1; omega)
      = k.evalAt params (Ins.views k.sig.bufs ins) g gdims := by
  have h := ElemKernel.Lemmas.getElem_runFlat k params ins gdims (K := K) (hK := hK) g 0 hg Nat.one_pos
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat] at h
  exact (Tensor.Lemmas.getElem_nat_congr _ (show g = Ty.outWidth .real * g + 0 by simp [Ty.outWidth]) _ _).trans h

/-- **The launch of a per-element kernel of reals is the tensor of its elements**: the entry `j` is the element of
the work item at the row-major position of `j`, with the axes of `J` as the axes of the launch. In every model
and on every backend. -/
theorem ElemKernel.Lemmas.getElem_run [KernelOps R] (k : ElemKernel .real) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (J : Type) {nJ : Nat} [IndexType J nJ] {q : Rank} {sh : Shape q}
    [TensorIndexType J nJ q sh] {K : Kernel} {hK : K = k.toKernel} (j : J) :
    (k.run params ins J K hK)[j] = k.evalAt params (Ins.views k.sig.bufs ins) (IndexType.toFin j).val sh.toList := by
  unfold ElemKernel.run
  rw [Tensor.Lemmas.getElem_reindex, Tensor.Lemmas.getElem_fin_eq_getElem_nat]
  have hg : (IndexType.toFin j).val < axesSize sh.toList := by
    rw [Lemmas.axesSize_shape J]; exact (IndexType.toFin j).isLt
  simpa [IndexType.fromFin, IndexType.toFin] using
    ElemKernel.Lemmas.getElem_runFlat_real k params ins sh.toList (K := K) (hK := hK) (IndexType.toFin j).val hg

/-- **The launch of a per-element kernel of small arrays is the tensor of its elements**: the entry `j` is the
element of the work item at the row-major position of `j`, with the axes of `J` as the axes of the launch. -/
theorem ElemKernel.Lemmas.getElem_runArr [KernelOps R] {r : Rank} {s : Shape r} (k : ElemKernel (.arr s))
    (params : Env R k.sig.params) (ins : Ins R k.sig.bufs) (J : Type) {nJ : Nat} [IndexType J nJ] {q : Rank}
    {sh : Shape q} [TensorIndexType J nJ q sh] {K : Kernel} {hK : K = k.toKernel} (j : J) :
    (k.runArr params ins J K hK)[j] = k.evalAt params (Ins.views k.sig.bufs ins) (IndexType.toFin j).val sh.toList := by
  apply Lemmas.SmallTensor.ext_flat
  intro c
  have hg : (IndexType.toFin j).val < axesSize sh.toList := by
    rw [Lemmas.axesSize_shape J]; exact (IndexType.toFin j).isLt
  have h := ElemKernel.Lemmas.getElem_runFlat k params ins sh.toList (K := K) (hK := hK) (IndexType.toFin j).val
    c.val hg c.isLt
  rw [Tensor.Lemmas.getElem_fin_eq_getElem_nat] at h
  have hs : Ty.scalar (.arr s) (k.evalAt params (Ins.views k.sig.bufs ins) (IndexType.toFin j).val sh.toList) c.val
      = SmallTensor.getFlat (k.evalAt params (Ins.views k.sig.bufs ins) (IndexType.toFin j).val sh.toList) c := by
    simp [Ty.scalar]
  rw [← hs, ← h]
  show (k.runArr params ins J K hK)[j][SmallTensor.unflatten c] = _
  rw [SmallTensor.Lemmas.get_getElem_eq_array_get]
  have hlt : s.numel * (IndexType.toFin j).val + c.val
      < ArrayType.size (k.runFlat params ins sh.toList K hK).data := by
    rw [(k.runFlat params ins sh.toList K hK).size_data, Nat.mul_one]; exact ElemKernel.Lemmas.scalar_lt hg c.isLt
  refine (ArrayType.get_congr _ (by rw [Nat.mul_comm]) _ hlt).trans ?_
  rw [Tensor.Lemmas.get_data_eq_getElem_flat]
  rfl

/-! ### In place -/

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- **A per-element kernel whose work item `g` loads the buffer `j` at the index `g` only may store into it**:
the hypothesis for the work items of the launch over the axes `gdims`. -/
theorem ElemKernel.Lemmas.inPlace_of_item (k : ElemKernel .real) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (j m : Nat)
    (h : ∀ g, g < axesSize gdims →
      k.body.Loads (fun {_} b p => b.idx = j → p = (g : Int))
        { params := params, bufs := bufs, gid := g, odims := gdims } ()) :
    k.toKernel.InPlace params bufs gdims j m :=
  ElemKernel.Internal.inPlace_of_item k params bufs gdims j m h

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- **A per-element kernel that loads the buffer `j` only at its own index may store into it**, for every
launch: the case of an update `y[i] := f(y[i], …)`. The hypothesis is about the body alone, in any context, so
it is proved once per kernel, by unfolding its body. -/
theorem ElemKernel.Lemmas.inPlace_of_own (k : ElemKernel .real) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (j m : Nat)
    (h : ∀ c : Ctx R k.sig, k.body.Loads (fun {_} b p => b.idx = j → p = (c.gid : Int)) c ()) :
    k.toKernel.InPlace params bufs gdims j m :=
  ElemKernel.Internal.inPlace_of_item k params bufs gdims j m fun g _ =>
    h { params := params, bufs := bufs, gid := g, odims := gdims }

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- **A per-element kernel that loads the buffer `j` only at the scalars of its own element may store into it**, for every
launch, by a check on its syntax (`Body.ownLoads`, `rfl` for a kernel that is written out). -/
theorem ElemKernel.Lemmas.inPlaceW_of_ownLoads (k : ElemKernel out) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) {σ : Ty} (j : Var k.sig.bufs σ) (m : Nat)
    (h : k.body.ownLoads j.idx out.outWidth = true) : k.toKernel.InPlaceW params bufs gdims σ.outWidth j.idx m :=
  ElemKernel.Internal.inPlaceW_of_item k params bufs gdims σ.outWidth j.idx m fun g _ =>
    Body.Lemmas.loads_mono (fun {_} b _ hp hb c hc => by
      have e := Var.Lemmas.eq_of_idx b j hb
      cases e.1
      exact hp hb c hc) k.body _ (Body.Lemmas.loads_of_ownLoads k.body _ h)

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- **`inPlaceW_of_ownLoads` with loads on the axes of the launch**: the check also accepts `x[i, j]` at the indices
`@[i < m, j < n]` of a launch with two axes (`Expr.isOwnAxesIndex`), when the buffer has the extent of the second
axis of the launch (`hd`). -/
theorem ElemKernel.Lemmas.inPlaceW_of_ownLoadsAx (k : ElemKernel out) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) {σ : Ty} (j : Var k.sig.bufs σ) (m : Nat)
    (hd : (bufs.get j).dims.getD 1 1 = gdims.getD 1 1)
    (h : k.body.ownLoads j.idx out.outWidth true = true) : k.toKernel.InPlaceW params bufs gdims σ.outWidth j.idx m :=
  ElemKernel.Internal.inPlaceW_of_item k params bufs gdims σ.outWidth j.idx m fun g _ =>
    Body.Lemmas.loads_mono (fun {_} b _ hp hb c hc => by
      have e := Var.Lemmas.eq_of_idx b j hb
      cases e.1
      exact hp hb c hc) k.body _ (Body.Lemmas.loads_of_ownLoadsAx k.body (fun _ {_} b hb => by
        obtain ⟨rfl, e⟩ := Var.Lemmas.eq_of_idx b j hb
        subst e
        exact hd) _ h)

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- `inPlaceW_of_ownLoadsAx` for a buffer of reals, as `ElemKernel.runFlatInPlace` asks for it. -/
theorem ElemKernel.Lemmas.inPlace_of_ownLoadsAx (k : ElemKernel out) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (j : Var k.sig.bufs .real) (m : Nat)
    (hd : (bufs.get j).dims.getD 1 1 = gdims.getD 1 1)
    (h : k.body.ownLoads j.idx out.outWidth true = true) : k.toKernel.InPlace params bufs gdims j.idx m :=
  ElemKernel.Lemmas.inPlaceW_of_ownLoadsAx k params bufs gdims j m hd h

omit [HasDefaultFlatRepr R Rs] [ArrayType Rs R] in
/-- `inPlaceW_of_ownLoads` for a buffer of reals, as `ElemKernel.runFlatInPlace` asks for it. -/
theorem ElemKernel.Lemmas.inPlace_of_ownLoads (k : ElemKernel out) (params : Env R k.sig.params)
    (bufs : Bufs R k.sig.bufs) (gdims : List Nat) (j : Var k.sig.bufs .real) (m : Nat)
    (h : k.body.ownLoads j.idx out.outWidth = true) : k.toKernel.InPlace params bufs gdims j.idx m :=
  ElemKernel.Lemmas.inPlaceW_of_ownLoads k params bufs gdims j m h

/-- **A scalar of an element of a per-element kernel in place**: the scalar `c` of the element of the work item `g`,
computed from the contents of the buffers before the launch. -/
theorem ElemKernel.Lemmas.getElem_runFlatInPlace [KernelOps R] (k : ElemKernel out) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (j : Var k.sig.bufs .real)
    (h : k.toKernel.InPlace params (Ins.views k.sig.bufs ins) gdims j.idx (ins.get j).size)
    {K : Kernel} {hK : K = k.toKernel} (g c : Nat) (hg : g < axesSize gdims) (hc : c < out.outWidth)
    (hd : out.outWidth * g + c < (ins.get j).size) :
    (k.runFlatInPlace params ins gdims j h K hK)[(⟨out.outWidth * g + c, hd⟩ : Fin (ins.get j).size)]
      = out.scalar (k.evalAt params (Ins.views k.sig.bufs ins) g gdims) c := by
  unfold ElemKernel.runFlatInPlace
  refine Kernel.Lemmas.getElem_runInPlace_of_store k.toKernel params ins gdims j _ h _ _ hd ?_
  rw [ElemKernel.Lemmas.outStores_toKernel]
  exact List.mem_flatMap.mpr ⟨g, List.mem_range.mpr hg, List.mem_map.mpr ⟨c, List.mem_range.mpr hc, rfl⟩⟩

/-- **An entry of a per-element kernel in place**: the element of the work item `i`, computed from the contents
of the buffers before the launch (the buffer `j` among them), in a launch over one axis with one work item per
entry of the buffer. In every model and on every backend. -/
theorem ElemKernel.Lemmas.getElem_runInPlace [KernelOps R] (k : ElemKernel .real) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (j : Var k.sig.bufs .real)
    (h : k.toKernel.InPlace params (Ins.views k.sig.bufs ins) [(ins.get j).size] j.idx (ins.get j).size)
    {K : Kernel} {hK : K = k.toKernel} (i : Fin (ins.get j).size) :
    (k.runInPlace params ins j h K hK)[i]
      = k.evalAt params (Ins.views k.sig.bufs ins) i.val [(ins.get j).size] := by
  unfold ElemKernel.runInPlace ElemKernel.runFlatInPlace
  refine Kernel.Lemmas.getElem_runInPlace_of_store k.toKernel params ins [(ins.get j).size] j _ h i.val _ i.isLt ?_
  rw [ElemKernel.Lemmas.outStores_toKernel]
  refine List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt, List.mem_map.mpr ⟨0, ?_, ?_⟩⟩
  · exact List.mem_range.mpr Nat.one_pos
  · simp [Ty.outWidth, Ty.scalar]

end NumLean.KernelLang
