# The methods of an instance

**A field of an instance at a concrete scalar is a constant, never a body with a loop.**

## Why

A `@[specialize]` loop is fast where the compiler knows the scalar: it makes a copy of the loop for `Float64`, with the entries in
registers. **The compiler does not do this inside an instance-reducible definition** (every `instance` is one). Lean 4.37.0-rc2:
`Lean.Compiler.LCNF.Decl.isTemplateLike` (`Lean/Compiler/LCNF/Basic.lean`) holds for such a definition, and `specializeDecl`
(`Lean/Compiler/LCNF/Specialize.lean`) returns it as it is: the body is kept for callers that know the instance and inline it. The
methods are compiled all the same, with the loop in its general form: boxed scalars, a closure for every operation of the scalar.
The attributes `@[inline]` and `@[specialize]` on the instance change nothing: such definitions are skipped too. The loop needs no
attribute to have the fault: a function that takes an instance (`[Add α]`) is specialized by the compiler without one, and is left as
it is in the same places.

Who sees which code:

* code at the scalar itself (`x + y` for `x y : Float64^[n]`) inlines the method, and the loop is specialized in the caller;
* **code generic in the scalar** (`RealModelOps R Rs`) has the instance as a value and calls the compiled method.

The second is 5 to 250 times slower than the first when the body of the method has a loop. A small example, without NumLean:

```lean
class Reduce (α : Type) where
  total : Array α → α

@[specialize] def sumFrom {α : Type} [Add α] (xs : Array α) (i : Nat) (acc : α) : α :=
  if h : i < xs.size then sumFrom xs (i + 1) (acc + xs[i]) else acc

-- the compiled method calls `sumFrom._redArg`: boxed numbers, a closure for `+`
instance : Reduce UInt64 where
  total xs := sumFrom xs 0 0

-- the same body in a plain definition is specialized; an instance with `total := totalUInt64` is fast from everywhere
def totalUInt64 (xs : Array UInt64) : UInt64 := sumFrom xs 0 0
```

`lean -c` shows the two: `l_sumFrom___redArg` with a `lean_object*` accumulator, and `l_sumFrom___at___…totalUInt64_spec__0` with a
`uint64_t` one.

## What NumLean does

The loops of the tensor algebra at a float or complex scalar are definitions of the library, `Loops32.…`, `Loops64.…`
(`Interface/Host/ScalarLoops.lean`), `LoopsC32.…` and `LoopsC64.…` (`Interface/Host/ComplexLoops.lean`), and the instances
`Host.tensorRingOpsAuto32`, `…64`, `Host.Cx.tensorRingOpsAuto32`, `…64` call them below their thresholds. The copies, the gather of
blocks and the scatter-add are in the same namespaces (`Loops64.copySlice`, `Loops64.scatterAdd`, …,
`Interface/Host/MovementLoops.lean`), called by `Host.tensorTypeAuto64`, `Host.tensorScatterAddOpsAuto64` and their neighbours. The
commands `tensor_loops`, `copy_loops` and `scatter_loops` (`Interface/Host/Internal/`) write the definitions of one scalar.

**One definition per number of axes.** A method takes shapes of any rank, and a definition for all of them reads the rank at run
time. A plain definition of the whole method is specialized to the scalar but not to the rank, and takes a layout, which
its caller has to build: for a short vector that costs as much as the loop. So:

* `dot₁`, `dot₂`: one axis, two axes; `gemm₁`, `gemm₁B`: one pair of matrices, a batch of matrices along one axis;
* `dotAny`: every other shape. It looks at the rank at run time and lists the axes of the shape once per call
  (`Interface/Host/Internal/LayoutWalk.lean`); the loops are the same;
* `dot` is `@[inline]`: it reads the rank and calls one of them. At a call whose rank is known nothing of this is left.

Each case is a definition of its own because the compiler shares the code of the branches of a `match` that differ in the rank only,
and the shared code does not know the rank. The numbers of a layout are the arguments of these definitions, so that a call builds no
layout.

A caller at a known scalar calls the same definitions. Its own code no longer has a copy of the loops.

**One index for two operands.** Where both operands have the same offset and the same stride, the definitions for one axis call
the loop with the same numbers for both (`axpy₁`, `mul₁`, `scatterAdd₁`; `dot₁` where the strides agree), and the C compiler runs
one index instead of two. A caller that passes one layout twice had that when the loop was in its own code; without it a call
costs one instruction more per entry. The two branches are written out: through a function that takes the layout, the layout
becomes an object and the call goes the way of any rank.

What a caller at a known scalar pays, against a copy of the loop in its own code, in executed instructions of one call: 20 to 70
on one axis (a function call; a call of 3 to 16 entries has 450 to 650), nothing on two axes, and 40 to 480 on three axes and for a
matrix over two pairs of axes: the list of the axes, made once per call (a sum over `3x3x3` has 2400 without it, a copy 4700).
**The gate: no cost may grow with the operand.** A copy, swap or scatter-add over `8x8x3` or more is not slower than with the loop in the
caller. One case is left: `x · x` (the squared norm). In its own code the C compiler reads the vector once, and the definition, which gets two
vectors, reads it twice: 3 instructions more per entry at a complex scalar and 1 at a real one, up to the size from which a compiled
kernel runs.

A dispatch that falls back to the loop above its threshold (the scatter-add with an injective destination, which no kernel serves) must
call the loop of the scalar too and not the generic one: `loop` in `Host.Cx.scatterAddAuto`.

A caller compiles about as fast as with the loops in its code: five callers of `dot`, `axpy`, `gemv` and `gemm` took 5900 heartbeats
instead of 6500 and have 3 % less C. The loops were a small part of it; the layouts stay in the caller.

**Generic code against known code.** Most calls of generic code take 1.2 times as long as the same call at a known scalar. The goal was at
most 2, and a `gemm` over `3x3x3` that makes its layouts in the call misses it: 2.3 to 3.0 times. The loops are not the cause: with
ready layouts the generic call has 1846 instructions and the one at a known scalar 2437. Making the three layouts is 5450 instructions
more, the same at both sizes that were measured (`3x3x3`, `8x8x8`), because a layout of run-time extents is made of objects.

**Nothing changes in the values**: `Loops64.ops` is the generic structure (`Lemmas.loops64_eq`, `realLoops_eq`), so the instance is
`Host.tensorRingOpsAuto` at the decisions of the scalar (`Host.Lemmas.tensorRingOpsAuto64_eq_auto`), and the order of the additions,
and with it every bit, is that of the generic loops.

## How it is checked

* `Tests/IR/InstanceMethods.lean` goes over the compiled code of **every instance of the library** at concrete types and of the
  definitions that its methods call (`CodegenCheck.unspecializedInstances`), and fails when one calls a `@[specialize]` function that
  was not specialized, or a function of NumLean with an instance argument that reaches such a loop. Exceptions are listed there by name.
  A listed name without a finding fails too.
* The check does not see objects that a call allocates. `lake exe hostInstanceBench` measures every method from generic code and from
  code at the scalar, and compares the bits. Instruction counts of two libraries
  are comparable only with the same version of the benchmark: the closure of a row may cost 60 instructions more or less.

## The loops themselves

A definition for any rank is only as good as the walk over the axes (`Interface/Host/Internal/LayoutWalk.lean`) and the loops of the
matrix operations (`StridedTensorAlgebra.lean`). Three rules, each worth a factor of 2 to 10 for small operands:

* **A named argument has to be ground.** `@[specialize body]` specializes only for a `body` that captures no variable (`shouldSpecialize`
  in `Lean/Compiler/LCNF/Specialize.lean` asks `isGround` of an argument named by the user); a plain `@[specialize]` does for every
  function argument, with one exception: a function that is a specialized copy already is not specialized again for an argument that
  is only a parameter of its caller (`alreadySpecialized`, the same file). A loop whose `body` captures the storage needs the second. With the first it runs `body` as a closure, once per row
  with boxed offsets, wherever no other named argument is a literal.
* **Numbers, not `HTuple`s, go into a loop.** An extent handed to a loop as `HTuple.leaf n` is an object that the caller allocates, and
  the loop reads it again in every row. `WalkGroup` holds the numbers of a group of axes as `USize`, read once per call.
* **A test on a layout reads numbers too.** `layoutCount` and `layoutContiguous` have one and two axes written out. With the recursion over
  the `HTuple` alone, `copySlice₂`, which has the strides as numbers, made both layouts anew for the test: 1000 instructions per call.
* **Few cases in nested walks.** Where no rank is known every case of a walk is compiled, and in the product of batches four walks
  are nested. So `walkGroup2` and `walkGroup3` have two cases: one axis, and a list of axes that is made once per call.
* **No step of a walk per row.** The walk over a list of axes runs the last two axes as one loop; a call per row that reads the next axis
  from the list is 15 to 25 instructions per row.
