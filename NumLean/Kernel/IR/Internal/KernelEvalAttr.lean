/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public meta import Lean

/-!
# The `kernel_eval` simp set: registration

`@[kernel_eval]` is registered apart from its lemmas because an attribute declared by `initialize` is available
only to the modules that import the declaring one. The lemmas are tagged in `NumLean/Kernel/IR/KernelEvalLemmas.lean`,
and `kernel_fn` tags the specification equation of every kernel function it declares.
-/

public meta section

/-- `@[kernel_eval]`: the evaluation of the IR in a model, for the conditions `vcgen` leaves about a kernel. With
`simp only [kernel_eval]` an expression `Expr.eval c ρ e` over a tuple of locals becomes the value it denotes: the
locals by position, the parameters `c.params.…`, the loads `c.bufs.….read i`, the operations of the model
(`+`, `ROps.max`, `Int.tmod`, `min`, `if`), the kernel's vector operations as NumLean's (`x + y`, `a • y`), and the
call of a kernel function as its specification (`f.spec_apply`). -/
register_simp_attr kernel_eval
