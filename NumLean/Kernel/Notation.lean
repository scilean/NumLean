/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Notation.Delab
public import NumLean.Kernel.Notation.Internal.Elab
public import NumLean.Kernel.Notation.Internal.Expand
public import NumLean.Kernel.Notation.Internal.Fragment
public import NumLean.Kernel.Notation.Kernel
public meta import NumLean.Kernel.Notation.Kernel
public import NumLean.Kernel.Notation.Syntax

/-!
# Notation: `kernel%` and `kernel_fn`

The grammar and what it means are in `Notation/Syntax.lean`, the two entry points in `Notation/Kernel.lean`, the
front end that produces the IR in `Notation/Internal/`, and the printing of the IR in the notation in
`Notation/Delab.lean`. The `public meta import` is what lets the notation run
in a module that imports this one.
-/
