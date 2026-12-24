/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Index.FinHTuple.Map

/-!
# The associators of the products of shapes: `FinHTupleMap.assoc`, `assocInv`

With the swap of a product (`Layout.swap s t`), the products of maps (`FinHTupleMap.pair`) and `comp`, the
associators give every permutation of the axes of a tensor as a layout, and each is a bijection by the lemmas of
its parts (`Index/Internal/LayoutPermute.lean`, `Index/Internal/LayoutInjective.lean`): a prefix sum over any axis
(`Tensor.scan`) needs no proof by hand. For example the middle axis `b` of `h(a, b, c)`, with the batch `(a, c)`:
`((id h(a)).pair (Layout.swap h(c) h(b))).comp (assoc h(a) h(c) h(b))`.

* `FinHTupleMap.assoc s t u : FinHTupleMap ((s.prod t).prod u) (s.prod (t.prod u))`: `((i, j), k) ↦ (i, (j, k))`;
* `FinHTupleMap.assocInv s t u`: its inverse, `(i, (j, k)) ↦ ((i, j), k)`.
-/

@[expose] public section

namespace NumLean

namespace FinHTupleMap

variable {p q r : HTuple.Profile}

/-- **The associator** `((i, j), k) ↦ (i, (j, k))`. -/
def assoc (s : HTuple Nat p) (t : HTuple Nat q) (u : HTuple Nat r) :
    FinHTupleMap ((s.prod t).prod u) (s.prod (t.prod u)) :=
  ((fstMap s t).comp (fstMap (s.prod t) u)).prod
    (((sndMap s t).comp (fstMap (s.prod t) u)).prod (sndMap (s.prod t) u))

/-- **The inverse associator** `(i, (j, k)) ↦ ((i, j), k)`. -/
def assocInv (s : HTuple Nat p) (t : HTuple Nat q) (u : HTuple Nat r) :
    FinHTupleMap (s.prod (t.prod u)) ((s.prod t).prod u) :=
  ((fstMap s (t.prod u)).prod ((fstMap t u).comp (sndMap s (t.prod u)))).prod
    ((sndMap t u).comp (sndMap s (t.prod u)))

end FinHTupleMap

end NumLean
