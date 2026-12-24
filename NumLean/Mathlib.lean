/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Mathlib.AdjointSpace
public import NumLean.Mathlib.Algebra.BigOperators.Blocks
public import NumLean.Mathlib.Algebra.Star.StarIf
public import NumLean.Mathlib.Analysis.Backward
public import NumLean.Mathlib.Analysis.Complex.ListSum
public import NumLean.Mathlib.Analysis.InnerProductSpace.ProdPi
public import NumLean.Mathlib.Analysis.LinearInterp
public import NumLean.Mathlib.Analysis.Normed.AbsBounds
public import NumLean.Mathlib.Analysis.SpecialFunctions.ExpLog
public import NumLean.Mathlib.Analysis.SpecialFunctions.Reference
public import NumLean.Mathlib.Analysis.SpecialFunctions.Sqrt
public import NumLean.Mathlib.Data.Fin.Foldl
public import NumLean.Mathlib.Data.Fintype.BigOperators
public import NumLean.Mathlib.Data.Fintype.Fin
public import NumLean.Mathlib.Data.Int.Abs
public import NumLean.Mathlib.Data.Int.Floor
public import NumLean.Mathlib.Data.List.Filter
public import NumLean.Mathlib.Data.List.Fold
public import NumLean.Mathlib.Data.List.Sum
public import NumLean.Mathlib.Data.Nat.All
public import NumLean.Mathlib.Data.Nat.Block
public import NumLean.Mathlib.Data.Nat.Chain
public import NumLean.Mathlib.Data.Nat.Log2
public import NumLean.Mathlib.Data.Real.Scientific
public import NumLean.Mathlib.Data.UInt
public import NumLean.Mathlib.Data.Vector.Algebra
public import NumLean.Mathlib.LinearAlgebra.Matrix.EntrywiseOrder
public import NumLean.Mathlib.LinearAlgebra.Matrix.Permanent
public import NumLean.Mathlib.Logic.Function.HasUncurry
public import NumLean.Mathlib.Logic.HEq
public import NumLean.Mathlib.Rounding

/-!
# Mathlib: results that Mathlib does not have

Lemmas and small structures that belong in Mathlib's namespaces, kept in the folders that mirror
Mathlib's (`Algebra/`, `Analysis/`, `Data/`, `LinearAlgebra/`, `Logic/`), none of them mentions a
NumLean type. Two folders are larger: `AdjointSpace/` (adjoints in inner product spaces and their
calculus) and `Rounding/` (the pure-`ℝ` toolkit of floating-point error analysis, see
`NumLean/Mathlib/Rounding.lean`). The rest are the real-number and list facts that the library uses:
`Analysis/SpecialFunctions/`, `Analysis/LinearInterp.lean`, `Data/Nat/`, `Data/Int/`, `Data/List/`,
`Data/Vector/Algebra.lean`, …

No file of this folder imports another part of NumLean: a tag such as `hierarchy_graph` on `AdjointSpace`
is added in the layer above (`attribute [hierarchy_graph algebra_lawful] AdjointSpace` in
`NumLean/Algebra/Normed.lean`). A fact that mentions no tensor and no buffer is stated here, not in the
storage or tensor files.
-/

@[expose] public section
