/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Ring.Internal.RoundingGemm
public import NumLean.Kernel.Ring.Internal.RoundingReduce

/-!
# The rounding errors of the kernel operations

The bounds of `LawfulRoundingTensorRingOps` (`NumLean/Rounding/Interface.lean`) for the operations of
`NumLean/Kernel/Ops/`, each with the statement of the field of the class, about the operation, in the namespace
`Ops.Lemmas`, for a real scalar with `LawfulRoundingROps` (the floats, and the exact models with `u = η = 0`). The
structures take their rounding laws field by field from here: the device structure `tensorRingOpsByLanes`
(`Ring/TensorRingOpsLemmas.lean`) and the specification structure of the host `Host.tensorRingOpsSpec`
(`Host/RingLemmas.lean`).

| field | theorems | the entry the kernel stores |
|---|---|---|
| `tensorScal_error_le` | `scal_error_le` | `a * x` |
| `tensorMul_error_le` | `mul_error_le` | `y * x` |
| `tensorAxpy_error_le` | `axpy_error_le` | `fma a x y` |
| `tensorAxpySelf_error_le` | `axpySelf_error_le` | `fma a x y` |
| `tensorGer_error_le` | `gerGathered_error_le`, `gerByEntry_error_le`, `gerByRows_error_le` | `fma (α * x) y A` |
| `tensorGemm_error_le` | `gemm_error_le` (the plain product), `gemmByBlocks_error_le` (by blocks) | `α * fmaSum` or `fma β c (α * fmaSum)` |
| `tensorGemmNew_error_le` | `gemmNew_error_le` (the plain product), `gemmNewByBlocks_error_le` (by blocks) | `α * fmaSum` |
| `tensorSum_error_le` | `sumByLanes_error_le` (every number of groups), `sumByChunks_error_le` | lanes `acc + x`, the halving tree |
| `tensorDot_error_le` | `dotByLanes_error_le` (every number of groups), `dotByChunks_error_le` | lanes `fma x y acc`, the halving tree |
| `tensorGemv_error_le` | `gemvByLanes_error_le`, `gemvByChunks_error_le` | `α * row` or `fma β y (α * row)`, `row` the tree of fused lanes |
| `tensorGemvNew_error_le` | `gemvNewByLanes_error_le`, `gemvNewByChunks_error_le` | `α * row` |

The bounds of `sumByChunksDense`, `dotByChunksDense` are in `Ring/ReduceDenseLemmas.lean`, those of the sum and the
dot product of the host (`sumByBlocksDense`, `dotByBlocksDense`) in `Ops/ReduceBlocksLemmas.lean`.

**Adding a zero is exact.** The reductions (the last eight theorems) also need the hypothesis `AddZeroExact`
(`NumLean/Rounding/Scalar.lean`): a finite sum with an operand of value `0` has the value of the other operand.
It holds for IEEE floats (`AddZeroExact.of_ieeeBinary`) and for the exact models
(`AddZeroExact.of_unitRoundoff_eq_zero`). The reductions add `2 ^ 8` lanes (by lanes) or `2 ^ 4` lanes (by chunks)
by a halving tree whatever the number of entries, so with few entries a value goes through more additions than
the `N - 1` that the bounds of the class count; the additions beyond are additions of a zero. In
`LawfulRoundingROps` only `0 + a` with the literal `0` is exact.

The proofs are in `Ring/Internal/`: the bounds of the updates and of the plain matrix product
(`Ring/Internal/RoundingUpdate.lean`, `Ring/Internal/RoundingGemm.lean`), carried to the strategies by their
equalities (`Ops/Internal/*.lean`); the bounds of a halving tree over `2 ^ lg` lanes, for every `lg`, and of the
matrix-vector product from any rows with the invariant of a fused sum (`Ring/Internal/RoundingReduce.lean`),
instantiated at `lg = 8` and `lg = 4`.
-/

@[expose] public section

namespace NumLean.KernelLang.Ops.Lemmas

open NumLean.Tensor

variable {q : Rank} {shape : Shape q}

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R] [ToReal R] [LawfulRoundingROps R]

/-! ### Updates -/

/-- **`scal`**: `|fl(a xᵢ) - a xᵢ| ≤ u |a xᵢ| + η` at the scaled entries. -/
theorem scal_error_le {n : Nat} (a : R) (xs : R^[n]) (xmap : Layout shape h(n)) (hx : xmap.Injective)
    (i : FinHTuple shape) :
    let u := unitRoundoff R
    let η := underflowBound R
    let out := (scal a xs xmap hx).atLayout xmap i
    let exact := toReal a * toReal (xs.atLayout xmap i)
    ROps.IsFinite out → |toReal out - exact| ≤ u * |exact| + η := by
  exact Internal.scal_error_le a xs xmap hx i

/-- **`mul`**: `|fl(yᵢ xᵢ) - yᵢ xᵢ| ≤ u |yᵢ xᵢ| + η` at the destination entries. -/
theorem mul_error_le {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) (i : FinHTuple shape) :
    let u := unitRoundoff R
    let η := underflowBound R
    let out := (mul xs xmap ys ymap hymap).atLayout ymap i
    let exact := toReal (ys.atLayout ymap i) * toReal (xs.atLayout xmap i)
    ROps.IsFinite out → |toReal out - exact| ≤ u * |exact| + η := by
  exact Internal.mul_error_le xs xmap ys ymap hymap i

/-- **`axpy`** (one fused multiply-add per entry):
`|fl(yᵢ + a xᵢ) - (yᵢ + a xᵢ)| ≤ γ₂ (|a xᵢ| + |yᵢ|) + (1 + u) η`. -/
theorem axpy_error_le {n m : Nat} (a : R) (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) (hymap : ymap.Injective) (i : FinHTuple shape) :
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (axpy a xs xmap ys ymap hymap).atLayout ymap i
    let ax := toReal a * toReal (xs.atLayout xmap i)
    let y := toReal (ys.atLayout ymap i)
    ROps.IsFinite out → Rounding.GammaValid u 2 →
    |toReal out - (y + ax)| ≤ γ 2 * (|ax| + |y|) + (1 + u) * η := by
  exact Internal.axpy_error_le a xs xmap ys ymap hymap i

/-- **`axpySelf`**: the bound of `axpy_error_le`, with `x` read at `srcMap i` and `y` at `dstMap i` of the same
tensor. -/
theorem axpySelf_error_le {n : Nat} (a : R) (data : R^[n]) (srcMap dstMap : Layout shape h(n))
    (hd : dstMap.Injective) (h : Disjoint srcMap.range dstMap.range) (i : FinHTuple shape) :
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (axpySelf a data srcMap dstMap hd h).atLayout dstMap i
    let ax := toReal a * toReal (data.atLayout srcMap i)
    let y := toReal (data.atLayout dstMap i)
    ROps.IsFinite out → Rounding.GammaValid u 2 →
    |toReal out - (y + ax)| ≤ γ 2 * (|ax| + |y|) + (1 + u) * η := by
  rw [Internal.axpySelf_eq]
  exact Internal.axpySelfRef_error_le a data srcMap dstMap hd i

section Ger

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

/-- **`gerGathered`** (the entry is `fma (α * xᵢ) yⱼ Aᵢⱼ`):
`|fl(Aᵢⱼ + α xᵢ yⱼ) - (Aᵢⱼ + α xᵢ yⱼ)| ≤ γ₃ (|α xᵢ yⱼ| + |Aᵢⱼ|) + (1 + u) ((1 + u) |yⱼ| + 1) η`. -/
theorem gerGathered_error_le {an xn yn : Nat} (alpha : R) (x : R^[xn]) (xmap : Layout rows h(xn)) (y : R^[yn])
    (ymap : Layout cols h(yn)) (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (ha : amap.Injective)
    (i : FinHTuple rows) (j : FinHTuple cols) :
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gerGathered alpha x xmap y ymap A amap ha).atLayout amap (i.prod j)
    let αxy := toReal alpha * toReal (x.atLayout xmap i) * toReal (y.atLayout ymap j)
    let a := toReal (A.atLayout amap (i.prod j))
    ROps.IsFinite out → Rounding.GammaValid u 3 →
    |toReal out - (a + αxy)| ≤
      γ 3 * (|αxy| + |a|) + (1 + u) * ((1 + u) * |toReal (y.atLayout ymap j)| + 1) * η :=
  Internal.gerGathered_error_le alpha x xmap y ymap A amap ha i j

/-- **`gerByEntry`**: the bound of `gerGathered_error_le` (the two store the same tensor, `gerByEntry_eq`). -/
theorem gerByEntry_error_le {an xn yn : Nat} (alpha : R) (x : R^[xn]) (xmap : Layout rows h(xn)) (y : R^[yn])
    (ymap : Layout cols h(yn)) (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (ha : amap.Injective)
    (i : FinHTuple rows) (j : FinHTuple cols) :
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gerByEntry alpha x xmap y ymap A amap ha).atLayout amap (i.prod j)
    let αxy := toReal alpha * toReal (x.atLayout xmap i) * toReal (y.atLayout ymap j)
    let a := toReal (A.atLayout amap (i.prod j))
    ROps.IsFinite out → Rounding.GammaValid u 3 →
    |toReal out - (a + αxy)| ≤
      γ 3 * (|αxy| + |a|) + (1 + u) * ((1 + u) * |toReal (y.atLayout ymap j)| + 1) * η := by
  rw [gerByEntry_eq]
  exact gerGathered_error_le alpha x xmap y ymap A amap ha i j

/-- **`gerByRows`**: the bound of `gerGathered_error_le` (the two store the same tensor, `gerByRows_eq`). -/
theorem gerByRows_error_le {an xn yn : Nat} (alpha : R) (x : R^[xn]) (xmap : Layout rows h(xn)) (y : R^[yn])
    (ymap : Layout cols h(yn)) (A : R^[an]) (amap : Layout (.prod rows cols) h(an)) (ha : amap.Injective)
    (i : FinHTuple rows) (j : FinHTuple cols) :
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gerByRows alpha x xmap y ymap A amap ha).atLayout amap (i.prod j)
    let αxy := toReal alpha * toReal (x.atLayout xmap i) * toReal (y.atLayout ymap j)
    let a := toReal (A.atLayout amap (i.prod j))
    ROps.IsFinite out → Rounding.GammaValid u 3 →
    |toReal out - (a + αxy)| ≤
      γ 3 * (|αxy| + |a|) + (1 + u) * ((1 + u) * |toReal (y.atLayout ymap j)| + 1) * η := by
  rw [gerByRows_eq]
  exact gerGathered_error_le alpha x xmap y ymap A amap ha i j

end Ger

/-! ### The matrix product: plain (`gemm`, `gemmNew`) and by blocks (`gemmByBlocks`, `gemmNewByBlocks`) -/

section Gemm

variable {rb ri rj rk : Rank} {bs : Shape rb} {is : Shape ri} {js : Shape rj} {ks : Shape rk}

/-- **`gemm`**: the bound of `LawfulRoundingTensorRingOps.tensorGemm_error_le` at the entry `(b, i, j)` of the
destination layout, with `N = ks.numel`; `beta = none` is the value `β = 0`. -/
theorem gemm_error_le {an bn cn : Nat} (alpha : R) (beta : Option R) (A : R^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : R^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hc : cmap.Injective)
    (b : FinHTuple bs) (i : FinHTuple is) (j : FinHTuple js) :
    let N := ks.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gemm alpha beta A amap B bmap C cmap hc).atLayout cmap (b.prod (i.prod j))
    let p := fun k : FinHTuple ks =>
      toReal (A.atLayout amap (b.prod (i.prod k))) * toReal (B.atLayout bmap (b.prod (k.prod j)))
    let β := (beta.map toReal).getD 0
    let βc := β * toReal (C.atLayout cmap (b.prod (i.prod j)))
    ROps.IsFinite out → Rounding.GammaValid u (N + 2) →
    |toReal out - (toReal alpha * ∑ k : FinHTuple ks, p k + βc)| ≤
      γ (N + 2) * (|toReal alpha| * ∑ k : FinHTuple ks, |p k| + |βc|) +
        Rounding.gemvUnderflow u η N |toReal alpha| :=
  Internal.gemm_error_le alpha beta A amap B bmap C cmap hc b i j

/-- **`gemmNew`**: the bound of `LawfulRoundingTensorRingOps.tensorGemmNew_error_le` at the row-major position of
the index `(b, i, j)`, with `N = ks.numel`. -/
theorem gemmNew_error_le {an bn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod bs (.prod is ks)) h(an))
    (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (b : FinHTuple bs) (i : FinHTuple is) (j : FinHTuple js) :
    let N := ks.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gemmNew alpha A amap B bmap)[IndexType.toFin (b.prod (i.prod j))]
    let p := fun k : FinHTuple ks =>
      toReal (A.atLayout amap (b.prod (i.prod k))) * toReal (B.atLayout bmap (b.prod (k.prod j)))
    ROps.IsFinite out → Rounding.GammaValid u (N + 2) →
    |toReal out - toReal alpha * ∑ k : FinHTuple ks, p k| ≤
      γ (N + 2) * (|toReal alpha| * ∑ k : FinHTuple ks, |p k|) +
        Rounding.gemvUnderflow u η N |toReal alpha| :=
  Internal.gemmNew_error_le alpha A amap B bmap b i j

/-- **`gemmByBlocks`**: the bound of `LawfulRoundingTensorRingOps.tensorGemm_error_le` at the entry `(b, i, j)` of the
destination layout, with `N = ks.numel`, for every device tuning; `beta = none` is the value `β = 0`. It is the
bound of `gemm_error_le` (`Ops.Lemmas.gemmByBlocks_eq_gemm`). -/
theorem gemmByBlocks_error_le {an bn cn : Nat} (alpha : R) (beta : Option R) (A : R^[an])
    (amap : Layout (.prod bs (.prod is ks)) h(an)) (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn))
    (C : R^[cn]) (cmap : Layout (.prod bs (.prod is js)) h(cn)) (hc : cmap.Injective) (tune : DeviceTune)
    (b : FinHTuple bs) (i : FinHTuple is) (j : FinHTuple js) :
    let N := ks.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gemmByBlocks alpha beta A amap B bmap C cmap hc tune).atLayout cmap (b.prod (i.prod j))
    let p := fun k : FinHTuple ks =>
      toReal (A.atLayout amap (b.prod (i.prod k))) * toReal (B.atLayout bmap (b.prod (k.prod j)))
    let β := (beta.map toReal).getD 0
    let βc := β * toReal (C.atLayout cmap (b.prod (i.prod j)))
    ROps.IsFinite out → Rounding.GammaValid u (N + 2) →
    |toReal out - (toReal alpha * ∑ k : FinHTuple ks, p k + βc)| ≤
      γ (N + 2) * (|toReal alpha| * ∑ k : FinHTuple ks, |p k| + |βc|) +
        Rounding.gemvUnderflow u η N |toReal alpha| := by
  rw [Internal.gemmByBlocks_eq_gemm alpha beta A amap B bmap C cmap hc tune]
  exact Internal.gemm_error_le alpha beta A amap B bmap C cmap hc b i j

/-- **`gemmNewByBlocks`**: the bound of `LawfulRoundingTensorRingOps.tensorGemmNew_error_le` at the row-major position of
the index `(b, i, j)`, with `N = ks.numel`, for every device tuning. It is the bound of `gemmNew_error_le`
(`Ops.Lemmas.gemmNewByBlocks_eq_gemmNew`). -/
theorem gemmNewByBlocks_error_le {an bn : Nat} (alpha : R) (A : R^[an]) (amap : Layout (.prod bs (.prod is ks)) h(an))
    (B : R^[bn]) (bmap : Layout (.prod bs (.prod ks js)) h(bn)) (tune : DeviceTune)
    (b : FinHTuple bs) (i : FinHTuple is) (j : FinHTuple js) :
    let N := ks.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gemmNewByBlocks alpha A amap B bmap tune)[IndexType.toFin (b.prod (i.prod j))]
    let p := fun k : FinHTuple ks =>
      toReal (A.atLayout amap (b.prod (i.prod k))) * toReal (B.atLayout bmap (b.prod (k.prod j)))
    ROps.IsFinite out → Rounding.GammaValid u (N + 2) →
    |toReal out - toReal alpha * ∑ k : FinHTuple ks, p k| ≤
      γ (N + 2) * (|toReal alpha| * ∑ k : FinHTuple ks, |p k|) +
        Rounding.gemvUnderflow u η N |toReal alpha| := by
  rw [Internal.gemmNewByBlocks_eq_gemmNew alpha A amap B bmap tune]
  exact Internal.gemmNew_error_le alpha A amap B bmap b i j

end Gemm

/-! ### The reductions -/

/-- **`sumByLanes`, for every number of groups**: `|fl(Σ xⱼ) - Σ xⱼ| ≤ γ (N - 1) Σ |xⱼ|`, `N` the number of
entries. One group is the halving tree over the `2 ^ 8` lanes of all the entries; more groups are two launches. -/
theorem sumByLanes_error_le (h0 : AddZeroExact R) (G : Nat) (hG : 0 < G) {n : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) :
    let N := shape.numel
    let u := unitRoundoff R
    let γ := Rounding.gamma u
    let s := (sumByLanes G xs xmap)[(0 : Fin 1)]
    let x := fun j : FinHTuple shape => toReal (xs.atLayout xmap j)
    ROps.IsFinite s → Rounding.GammaValid u (N - 1) →
    |toReal s - ∑ j : FinHTuple shape, x j| ≤ γ (N - 1) * ∑ j : FinHTuple shape, |x j| := by
  by_cases h1 : G = 1
  · subst h1
    exact Internal.lanesTree_sum_error_le h0 8 xs xmap (by
      rw [Internal.sumByLanes_one xs xmap (Tensor.replicate 0), Internal.getElem_sumPartialsRef_one]; push_cast; rfl)
  · rw [Internal.sumByLanes_eq_sumRef G h1 xs xmap (Tensor.replicate 0) (Tensor.replicate 0)]
    exact Internal.sumRef_error_le h0 G hG xs xmap _ _

/-- **`sumByChunks`**: `|fl(Σ xⱼ) - Σ xⱼ| ≤ γ (N - 1) Σ |xⱼ|`, `N` the number of entries: the halving tree over
the `2 ^ 4` lanes of all the entries. -/
theorem sumByChunks_error_le (h0 : AddZeroExact R) {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) :
    let N := shape.numel
    let u := unitRoundoff R
    let γ := Rounding.gamma u
    let s := (sumByChunks xs xmap)[(0 : Fin 1)]
    let x := fun j : FinHTuple shape => toReal (xs.atLayout xmap j)
    ROps.IsFinite s → Rounding.GammaValid u (N - 1) →
    |toReal s - ∑ j : FinHTuple shape, x j| ≤ γ (N - 1) * ∑ j : FinHTuple shape, |x j| :=
  Internal.lanesTree_sum_error_le h0 4 xs xmap (getElem_sumByChunks xs xmap)

/-- **`dotByLanes`, for every number of groups** (every product added by one fused multiply-add):
`|fl(Σ xⱼ yⱼ) - Σ xⱼ yⱼ| ≤ γ N Σ |xⱼ yⱼ| + loopUnderflow u η N`, `N` the number of entries. -/
theorem dotByLanes_error_le (h0 : AddZeroExact R) (G : Nat) (hG : 0 < G) {n m : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) (ys : R^[m]) (ymap : Layout shape h(m)) :
    let N := shape.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let s := (dotByLanes G xs xmap ys ymap)[(0 : Fin 1)]
    let p := fun j : FinHTuple shape => toReal (xs.atLayout xmap j) * toReal (ys.atLayout ymap j)
    ROps.IsFinite s → Rounding.GammaValid u N →
    |toReal s - ∑ j : FinHTuple shape, p j| ≤
      γ N * ∑ j : FinHTuple shape, |p j| + Rounding.loopUnderflow u η N := by
  by_cases h1 : G = 1
  · subst h1
    exact Internal.lanesTree_dot_error_le h0 8 xs xmap ys ymap (by
      rw [Internal.dotByLanes_one xs xmap ys ymap (Tensor.replicate 0), Internal.getElem_dotPartialsRef_one]
      push_cast; rfl)
  · rw [Internal.dotByLanes_eq_dotRef G h1 xs xmap ys ymap (Tensor.replicate 0) (Tensor.replicate 0)]
    exact Internal.dotRef_error_le h0 G hG xs xmap ys ymap _ _

/-- **`dotByChunks`** (every product added by one fused multiply-add):
`|fl(Σ xⱼ yⱼ) - Σ xⱼ yⱼ| ≤ γ N Σ |xⱼ yⱼ| + loopUnderflow u η N`, `N` the number of entries: the halving tree over
the `2 ^ 4` lanes of all the entries. -/
theorem dotByChunks_error_le (h0 : AddZeroExact R) {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) :
    let N := shape.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let s := (dotByChunks xs xmap ys ymap)[(0 : Fin 1)]
    let p := fun j : FinHTuple shape => toReal (xs.atLayout xmap j) * toReal (ys.atLayout ymap j)
    ROps.IsFinite s → Rounding.GammaValid u N →
    |toReal s - ∑ j : FinHTuple shape, p j| ≤
      γ N * ∑ j : FinHTuple shape, |p j| + Rounding.loopUnderflow u η N :=
  Internal.lanesTree_dot_error_le h0 4 xs xmap ys ymap (getElem_dotByChunks xs xmap ys ymap)

/-! ### The matrix-vector product -/

section Gemv

variable {rr rc : Rank} {rows : Shape rr} {cols : Shape rc}

/-- **`gemvNewByLanes`**: the bound of `LawfulRoundingTensorRingOps.tensorGemvNew_error_le` at the row-major
position of the index `i`, with `N = cols.numel`: a row is the halving tree over `2 ^ lg` lanes
(`Ops.gemvLanesD`). -/
theorem gemvNewByLanes_error_le (h0 : AddZeroExact R) {an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) (tune : DeviceTune)
    (i : FinHTuple rows) :
    let N := cols.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gemvNewByLanes alpha A amap x xmap tune)[IndexType.toFin i]
    let p := fun j : FinHTuple cols => toReal (A.atLayout amap (i.prod j)) * toReal (x.atLayout xmap j)
    ROps.IsFinite out → Rounding.GammaValid u (N + 2) →
    |toReal out - toReal alpha * ∑ j : FinHTuple cols, p j| ≤
      γ (N + 2) * (|toReal alpha| * ∑ j : FinHTuple cols, |p j|) +
        Rounding.gemvUnderflow u η N |toReal alpha| := by
  rw [Internal.gemvNewByLanes_eq alpha A amap x xmap tune (Tensor.replicate 0)]
  exact Internal.gemvNew_rows_error_le alpha A amap x xmap _ (Internal.gemvRowsRef_dotBound h0 _ A amap x xmap _) i

/-- **`gemvNewByChunks`**: the bound of `LawfulRoundingTensorRingOps.tensorGemvNew_error_le` at the row-major
position of the index `i`, with `N = cols.numel`: a row is the halving tree over `2 ^ 4` lanes, or one fused sum
for a matrix stored by columns. -/
theorem gemvNewByChunks_error_le (h0 : AddZeroExact R) {an xn : Nat} (alpha : R) (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) (i : FinHTuple rows) :
    let N := cols.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gemvNewByChunks alpha A amap x xmap)[IndexType.toFin i]
    let p := fun j : FinHTuple cols => toReal (A.atLayout amap (i.prod j)) * toReal (x.atLayout xmap j)
    ROps.IsFinite out → Rounding.GammaValid u (N + 2) →
    |toReal out - toReal alpha * ∑ j : FinHTuple cols, p j| ≤
      γ (N + 2) * (|toReal alpha| * ∑ j : FinHTuple cols, |p j|) +
        Rounding.gemvUnderflow u η N |toReal alpha| := by
  rw [Internal.gemvNewByChunks_eq]
  exact Internal.gemvNew_rows_error_le alpha A amap x xmap _
    (Internal.gemvRowsHost_dotBound h0 A amap x xmap _) i

/-- **`gemvByLanes`**: the bound of `LawfulRoundingTensorRingOps.tensorGemv_error_le` at the entry `i` of the
destination layout, with `N = cols.numel`; `beta = none` is the value `β = 0`. -/
theorem gemvByLanes_error_le (h0 : AddZeroExact R) {an xn yn : Nat} (alpha : R) (beta : Option R) (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) (y : R^[yn])
    (ymap : Layout rows h(yn)) (hy : ymap.Injective) (tune : DeviceTune) (i : FinHTuple rows) :
    let N := cols.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gemvByLanes alpha beta A amap x xmap y ymap hy tune).atLayout ymap i
    let p := fun j : FinHTuple cols => toReal (A.atLayout amap (i.prod j)) * toReal (x.atLayout xmap j)
    let β := (beta.map toReal).getD 0
    let βy := β * toReal (y.atLayout ymap i)
    ROps.IsFinite out → Rounding.GammaValid u (N + 2) →
    |toReal out - (toReal alpha * ∑ j : FinHTuple cols, p j + βy)| ≤
      γ (N + 2) * (|toReal alpha| * ∑ j : FinHTuple cols, |p j| + |βy|) +
        Rounding.gemvUnderflow u η N |toReal alpha| := by
  rw [Internal.gemvByLanes_eq alpha beta A amap x xmap y ymap hy tune (Tensor.replicate 0)]
  exact Internal.gemv_rows_error_le alpha beta A amap x xmap _ (Internal.gemvRowsRef_dotBound h0 _ A amap x xmap _)
    y ymap hy i

/-- **`gemvByChunks`**: the bound of `LawfulRoundingTensorRingOps.tensorGemv_error_le` at the entry `i` of the
destination layout, with `N = cols.numel`; `beta = none` is the value `β = 0`. -/
theorem gemvByChunks_error_le (h0 : AddZeroExact R) {an xn yn : Nat} (alpha : R) (beta : Option R) (A : R^[an])
    (amap : Layout (.prod rows cols) h(an)) (x : R^[xn]) (xmap : Layout cols h(xn)) (y : R^[yn])
    (ymap : Layout rows h(yn)) (hy : ymap.Injective) (i : FinHTuple rows) :
    let N := cols.numel
    let u := unitRoundoff R
    let η := underflowBound R
    let γ := Rounding.gamma u
    let out := (gemvByChunks alpha beta A amap x xmap y ymap hy).atLayout ymap i
    let p := fun j : FinHTuple cols => toReal (A.atLayout amap (i.prod j)) * toReal (x.atLayout xmap j)
    let β := (beta.map toReal).getD 0
    let βy := β * toReal (y.atLayout ymap i)
    ROps.IsFinite out → Rounding.GammaValid u (N + 2) →
    |toReal out - (toReal alpha * ∑ j : FinHTuple cols, p j + βy)| ≤
      γ (N + 2) * (|toReal alpha| * ∑ j : FinHTuple cols, |p j| + |βy|) +
        Rounding.gemvUnderflow u η N |toReal alpha| := by
  rw [Internal.gemvByChunks_eq]
  exact Internal.gemv_rows_error_le alpha beta A amap x xmap _
    (Internal.gemvRowsHost_dotBound h0 A amap x xmap _) y ymap hy i

end Gemv

end NumLean.KernelLang.Ops.Lemmas
