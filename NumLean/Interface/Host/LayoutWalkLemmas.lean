/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Interface.Host.Internal.LayoutWalk

/-!
# The count and the contiguity of a layout are the recursions on the profile

`Tensor.layoutCount` and `Tensor.layoutContiguous` (`Interface/Host/Internal/LayoutWalk.lean`) have one and two axes written out on numbers.
They are `layoutCountRec` and `layoutContiguousRec` for every rank.
-/

@[expose] public section

namespace NumLean.Tensor

/-- `layoutCount` is the product of the extents, by the recursion on the profile. -/
theorem Lemmas.layoutCount_eq_rec (p : Rank) (shape : Shape p) : layoutCount p shape = layoutCountRec p shape := by
  rcases p with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
    | rfl
    | cases shape; rfl
    | exact match shape with | .prod (.leaf _) (.leaf _) => rfl

/-- `layoutContiguous` is the walk over the axes from the last one, by the recursion on the profile. -/
theorem Lemmas.layoutContiguous_eq_rec (p : Rank) (shape : Shape p) (strides : HTuple (HTuple Nat .leaf) p) :
    layoutContiguous p shape strides = layoutContiguousRec p shape strides 1 := by
  rcases p with _ | _ | ⟨_ | _ | _, _ | _ | _⟩ <;> first
    | rfl
    | cases shape; cases strides; rfl
    | exact match shape, strides with | .prod (.leaf _) (.leaf _), .prod (.leaf _) (.leaf _) => rfl

end NumLean.Tensor
