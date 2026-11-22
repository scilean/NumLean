module

public import NumLean.Kernel.Host.GemmFastLemmas
public import NumLean.Kernel.Host.OpsLemmas
public import NumLean.Kernel.Host.ReduceFast

/-!
# The reductions in the order of the host with compiled launches: they are the operations of `Ops/`

`Host.Lemmas.getD_axesIntsArr`: the integers read from the array are the integers.

`Host.Ops.Lemmas.sumByChunks_eq`, `dotByChunks_eq`: an operation of
`Host/ReduceFast.lean`, for any codes, is the operation of `Ops/Reduce.lean` it copies, through any instance
of `KernelOps R`. So the theorems of `Ops/ReduceLemmas.lean` (the entries in every model, the equality with
NumLean's `TensorRingOps` over the reals) and the rounding bounds of `Ring/RoundingLemmas.lean` hold for the
compiled operations.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

/-- **The integers read from the array are the integers**: the entry `j` of `Host.axesIntsArr` is
`Axes.axesInts` at `j`. -/
theorem Lemmas.getD_axesIntsArr (dims : List Nat) (tail : List Int) :
    (fun j => (axesIntsArr dims tail).getD j 0) = Axes.axesInts dims tail := by
  funext j
  simp [axesIntsArr, Axes.axesInts]

/-- The integers of one layout on its normalised axes (`Layout.ints1`), as `Axes.axesInts`. -/
theorem Lemmas.ints1_eq {q : NumLean.Tensor.Rank} {shape : NumLean.Tensor.Shape q} {m : Nat}
    (l : NumLean.Tensor.Layout shape h(m)) :
    Axes.axesInts ((Layout.axes1 l).map (·.1)) (Layout.offZ l :: Axes.strides (Layout.axes1 l) 0)
      = Layout.ints1 l := rfl

end NumLean.KernelLang.Host

namespace NumLean.KernelLang.Host.Ops

open NumLean.Tensor NumLean.KernelLang.Ops

variable {R Rs : Type} [ROps R] {Rt : {r : Rank} → Shape r → Type} [SmallTensorOps R Rt] [HasDefaultFlatRepr R Rs]
  [ArrayType Rs R] [KernelOps R]

section

variable {q : Rank} {shape : Shape q}

/-- The compiled launch of the sum is the launch of the kernel, for integers given by any equal function. -/
theorem Lemmas.sumRun_eq (C : ChunkCodes R) {n : Nat} (xs : R^[n]) (r N : Nat) (f g : Nat → Int) (hfg : f = g)
    (zero1 : R^[1]) :
    C.sumChunkN4.run r ((N : Int), Env.ints f _) (AnyBuf.ofTensor xs, ()) [1] zero1
        (Reduce.Lemmas.sumChunkN_independent 4 _ _ _ _ 1 1)
      = (sumChunkN4 r).run ((N : Int), Env.ints g _) (AnyBuf.ofTensor xs, ()) [1] zero1
        (Reduce.Lemmas.sumChunkN_independent 4 _ _ _ _ 1 1) := by
  subst hfg
  exact Family.Lemmas.run_eq_run _ _ _ _ _ _ _

/-- The compiled `sumByChunks` is `Ops.sumByChunks`. -/
theorem Lemmas.sumByChunks_eq (C : ChunkCodes R) {n : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) :
    sumByChunks C xs xmap = KernelLang.Ops.sumByChunks xs xmap :=
  Lemmas.sumRun_eq C xs _ _ _ _ ((Host.Lemmas.getD_axesIntsArr _ _).trans (Host.Lemmas.ints1_eq xmap)) _

/-- The compiled launch of the dot product is the launch of the kernel, for integers given by any equal
function. -/
theorem Lemmas.dotRun_eq (C : ChunkCodes R) {n m : Nat} (xs : R^[n]) (ys : R^[m]) (r N : Nat) (f g : Nat → Int)
    (hfg : f = g) (zero1 : R^[1]) :
    C.dotChunkN4.run r ((N : Int), Env.ints f _) (AnyBuf.ofTensor xs, (AnyBuf.ofTensor ys, ())) [1] zero1
        (Reduce.Lemmas.dotChunkN_independent 4 _ _ _ _ _ 1 1)
      = (dotChunkN4 r).run ((N : Int), Env.ints g _) (AnyBuf.ofTensor xs, (AnyBuf.ofTensor ys, ())) [1] zero1
        (Reduce.Lemmas.dotChunkN_independent 4 _ _ _ _ _ 1 1) := by
  subst hfg
  exact Family.Lemmas.run_eq_run _ _ _ _ _ _ _

/-- The compiled `dotByChunks` is `Ops.dotByChunks`. -/
theorem Lemmas.dotByChunks_eq (C : ChunkCodes R) {n m : Nat} (xs : R^[n]) (xmap : Layout shape h(n)) (ys : R^[m])
    (ymap : Layout shape h(m)) :
    dotByChunks C xs xmap ys ymap = KernelLang.Ops.dotByChunks xs xmap ys ymap :=
  Lemmas.dotRun_eq C xs ys _ _ _ _ (Host.Lemmas.getD_axesIntsArr _ _) _

end

/-- The compiled `sumByChunksDenseMat` is `Ops.sumByChunksDenseMat`. -/
theorem Lemmas.sumByChunksDenseMat_eq (C : ChunkCodes R) {shape : Shape (.prod .leaf .leaf)} {n : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) :
    sumByChunksDenseMat C xs xmap = KernelLang.Ops.sumByChunksDenseMat xs xmap := by
  match shape, xmap with
  | .prod (.leaf _) (.leaf _), xmap =>
    by_cases h : Layout.colDense xmap = true
    · simp only [sumByChunksDenseMat, KernelLang.Ops.sumByChunksDenseMat, h, dite_true, Lemmas.sumByChunks_eq]
    · simp only [sumByChunksDenseMat, KernelLang.Ops.sumByChunksDenseMat, h, Bool.false_eq_true, dite_false, Lemmas.sumByChunks_eq]

/-- The compiled `sumByChunksDense` is `Ops.sumByChunksDense`. -/
theorem Lemmas.sumByChunksDense_eq (C : ChunkCodes R) {q : Rank} {shape : Shape q} {n : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) :
    sumByChunksDense C xs xmap = KernelLang.Ops.sumByChunksDense xs xmap := by
  match q, shape, xmap with
  | .prod .leaf .leaf, _, xmap =>
    simp only [sumByChunksDense, KernelLang.Ops.sumByChunksDense]
    exact Lemmas.sumByChunksDenseMat_eq C xs _
  | .unit, _, xmap | .leaf, _, xmap | .prod .unit _, _, xmap | .prod (.prod _ _) _, _, xmap
  | .prod .leaf .unit, _, xmap | .prod .leaf (.prod _ _), _, xmap =>
    simp only [sumByChunksDense, KernelLang.Ops.sumByChunksDense]
    exact Lemmas.sumByChunks_eq C xs _

/-- The compiled `dotByChunksDenseMat` is `Ops.dotByChunksDenseMat`. -/
theorem Lemmas.dotByChunksDenseMat_eq (C : ChunkCodes R) {shape : Shape (.prod .leaf .leaf)} {n m : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) (ys : R^[m]) (ymap : Layout shape h(m)) :
    dotByChunksDenseMat C xs xmap ys ymap = KernelLang.Ops.dotByChunksDenseMat xs xmap ys ymap := by
  match shape, xmap, ymap with
  | .prod (.leaf _) (.leaf _), xmap, ymap =>
    by_cases h : Layout.colDense xmap = true ∧ Layout.colDense ymap = true
    · simp only [dotByChunksDenseMat, KernelLang.Ops.dotByChunksDenseMat, h, and_self, dite_true, Lemmas.dotByChunks_eq]
    · rw [show dotByChunksDenseMat C xs xmap ys ymap = dotByChunks C xs xmap ys ymap from dite_eq_right h,
        show KernelLang.Ops.dotByChunksDenseMat xs xmap ys ymap = KernelLang.Ops.dotByChunks xs xmap ys ymap
          from dite_eq_right h, Lemmas.dotByChunks_eq]

/-- The compiled `dotByChunksDense` is `Ops.dotByChunksDense`. -/
theorem Lemmas.dotByChunksDense_eq (C : ChunkCodes R) {q : Rank} {shape : Shape q} {n m : Nat} (xs : R^[n])
    (xmap : Layout shape h(n)) (ys : R^[m]) (ymap : Layout shape h(m)) :
    dotByChunksDense C xs xmap ys ymap = KernelLang.Ops.dotByChunksDense xs xmap ys ymap := by
  match q, shape, xmap, ymap with
  | .prod .leaf .leaf, _, xmap, ymap =>
    simp only [dotByChunksDense, KernelLang.Ops.dotByChunksDense]
    exact Lemmas.dotByChunksDenseMat_eq C xs _ ys _
  | .unit, _, xmap, ymap | .leaf, _, xmap, ymap | .prod .unit _, _, xmap, ymap | .prod (.prod _ _) _, _, xmap, ymap
  | .prod .leaf .unit, _, xmap, ymap | .prod .leaf (.prod _ _), _, xmap, ymap =>
    simp only [dotByChunksDense, KernelLang.Ops.dotByChunksDense]
    exact Lemmas.dotByChunks_eq C xs _ ys _

end NumLean.KernelLang.Host.Ops
