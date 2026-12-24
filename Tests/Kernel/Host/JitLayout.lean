/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import Tests.Kernel.Codegen.Kernels
public import Tests.Kernel.Run.MultiOut
public import Tests.Kernel.Host.JitCore

/-!
# What the entry of a kernel reads: the layout of Lean's objects, and launches of every kind of argument

The entry of a kernel (`NumLean/Kernel/Host/Jit/Entry.lean`) is C that reads the arguments of a launch from Lean's
objects, so it depends on the layout of these objects in the runtime and on the order of the fields of NumLean's types.
`run` (the group `KernelLang.Host.JitLayout.run`):

* `caseLayout`: **the layout, field by field**: the tuples, `List Nat`, the boxed scalars, the arrays of scalars, the
  constructors of `AnyBuf`, `IntStore`, `HostInts` and `Range.Itv`. A change of one of these types, or of the runtime,
  fails here by name and not as a wrong number in a launch;
* `caseKinds`: launches of kernels with every kind of parameter (`real`, `int`, `bool`, `u32`, `u64`, small arrays of
  reals and of integers) and every kind of buffer, through the host's `KernelOps`, bit for bit against the interpreter,
  with integers that are not small objects among them;
* `caseOutputs`: several fresh outputs, and an update in place of one output that keeps the storage;
* `caseRanges`: **the body on a range of groups** `[lo, hi)`, every one of them, on grids of one to four axes: it stores what
  the whole launch stores at the groups of the range, and nothing else (the team runs the body on such ranges).
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Host.JitLayout

open NumLean.KernelLang NumLean NumLean.Tensor
open NumLean.Tests.KernelLang.Codegen
open NumLean.Tests.KernelLang.Host.JitCore (vecF vecF32 bits64 bits32 same)

/-! ### The layout -/

/-- The word at the byte `off` of the object `o`. -/
@[extern c inline "(*(const size_t*)((const char*)#2 + #3))"]
unsafe opaque wordAt {α : Type} (o : @& α) (off : USize) : USize

/-- The tag of the object `o`. -/
@[extern c inline "((size_t)((const uint8_t*)#2)[7])"]
unsafe opaque tagOf {α : Type} (o : @& α) : USize

/-- Fails unless `b`. -/
def need (what : String) (b : Bool) : IO Unit := do
  unless b do throw <| IO.userError s!"jit layout: {what}"

/-- Fails unless the field `i` of the object `o` is the object (or the small scalar) `x`. -/
@[noinline] unsafe def fieldIs {α β : Type} (what : String) (o : α) (i : USize) (x : β) : IO Unit :=
  need s!"the field {i} of {what}" (wordAt o (8 + 8 * i) == ptrAddrUnsafe x)

/-- The value `x`, unknown to the compiler. -/
@[noinline] def hide {α : Type} (x : α) : α := x

/-- The layout, field by field. -/
unsafe def caseLayoutImpl : IO Unit := do
  let l : List Nat := hide [7, 9]
  fieldIs "a cons cell" l 0 (7 : Nat)
  fieldIs "a cons cell" l 1 (l.drop 1)
  need "the empty list is a small object" (ptrAddrUnsafe (hide ([] : List Nat)) == 1)
  need "the small number 7" (ptrAddrUnsafe (hide (7 : Nat)) == 15)
  need "the small integer -2" ((ptrAddrUnsafe (hide (-2 : Int))).toUInt64 &&& 0xFFFFFFFF == (2 * 0xFFFFFFFE + 1) &&& 0xFFFFFFFF)
  need "the largest small natural number" (ptrAddrUnsafe (hide (2 ^ 63 - 1 : Nat)) == 0xFFFFFFFFFFFFFFFF)
  need "a natural number that is not small" (ptrAddrUnsafe (hide (2 ^ 63 : Nat)) &&& 1 == 0)
  need "an integer that is not small" (ptrAddrUnsafe (hide (2 ^ 31 : Int)) &&& 1 == 0)
  let pr : List Nat × List Nat × Unit := hide (l, [1], ())
  fieldIs "a tuple" pr 0 l
  fieldIs "a tuple" pr 1 pr.2
  need "the unit is a small object" (ptrAddrUnsafe (hide ()) == 1)
  -- the scalars as the fields of a tuple
  let f : Float := hide 0.75
  need "a boxed Float" (wordAt (hide f) 8 == f.toBits.toUSize)
  let g : Float32 := hide 0.75
  need "a boxed Float32" (((wordAt (hide g) 8).toUInt64 &&& 0xFFFFFFFF) == g.toBits.toUInt64)
  let u : UInt64 := hide 0xFEDCBA9876543210
  need "a boxed UInt64" (wordAt (hide u) 8 == u.toUSize)
  need "a boxed UInt32" (ptrAddrUnsafe (hide (0xFEDCBA98 : UInt32)) == 2 * 0xFEDCBA98 + 1)
  need "a boxed Bool" (ptrAddrUnsafe (hide true) == 3)
  -- the arrays of scalars
  let x : Float^[3] := vecF 1
  need "the size of a buffer of Float64, in bytes" (wordAt x.data 8 == 24)
  need "the data of a buffer of Float64" (wordAt x.data 24 == x[(0 : Fin 3)].toBits.toUSize)
  let y : Float32^[3] := vecF32 1
  need "the size of a buffer of Float32, in bytes" (wordAt y.data 8 == 12)
  need "the data of a buffer of Float32" ((wordAt y.data 24).toUInt64 &&& 0xFFFFFFFF == y[(0 : Fin 3)].toBits.toUInt64)
  -- a tensor is its storage
  need "a tensor" (ptrAddrUnsafe x == ptrAddrUnsafe x.data)
  -- the buffers
  let b : AnyBuf Float .real := hide (.scalar l x)
  need "the tag of AnyBuf.scalar" (tagOf b == 0)
  fieldIs "AnyBuf.scalar (the size)" b 0 (3 : Nat)
  fieldIs "AnyBuf.scalar (the extents)" b 1 l
  fieldIs "AnyBuf.scalar (the storage)" b 2 x.data
  let xa : Tensor (SmallTensor Float h(2)) (Fin 5) := Tensor.ofFn fun i => SmallTensor.ofFn1 fun c =>
    Float.ofNat (2 * i.val + c.val)
  let b : AnyBuf Float (.vec 2) := hide (.array l xa)
  need "the tag of AnyBuf.array" (tagOf b == 1)
  fieldIs "AnyBuf.array (the size)" b 0 (5 : Nat)
  fieldIs "AnyBuf.array (the extents)" b 3 l
  fieldIs "AnyBuf.array (the storage)" b 4 xa.data
  let i32 : Tensor Int32 (Fin 4) := Tensor.ofFn fun i => Int32.ofNat (i.val + 40)
  let st : IntStore := hide (.host (.i32 i32.data))
  let b : AnyBuf Float .int := hide (AnyBuf.ofInt32 i32)
  match b with
  | .ints s d r _ _ => do
    fieldIs "AnyBuf.ints (the store)" b 0 s
    fieldIs "AnyBuf.ints (the extents)" b 1 d
    fieldIs "AnyBuf.ints (the range)" b 2 r
    fieldIs "Range.Itv (lo)" r 0 r.lo
    fieldIs "Range.Itv (hi)" r 1 r.hi
  need "the tag of IntStore.host" (tagOf st == 0)
  match st with
  | .host c => do
    fieldIs "IntStore.host" st 0 c
    fieldIs "HostInts.i32" c 0 i32.data
  | _ => need "an IntStore.host" false
  need "the size of a buffer of Int32, in bytes" (wordAt i32.data 8 == 16)
  let u32 : Tensor UInt32 (Fin 4) := Tensor.ofFn fun i => UInt32.ofNat (i.val + 40)
  let u64 : Tensor UInt64 (Fin 4) := Tensor.ofFn fun i => UInt64.ofNat (i.val + 40)
  let i64 : Tensor Int64 (Fin 4) := Tensor.ofFn fun i => Int64.ofNat (i.val + 40)
  for (c, t, n) in [(HostInts.i32 i32.data, (0 : USize), "i32"), (.i64 i64.data, 1, "i64"), (.u32 u32.data, 2, "u32"),
      (.u64 u64.data, 3, "u64"), (.elems 4 fun _ => 0, 4, "elems")] do
    need s!"the tag of HostInts.{n}" (tagOf c == t)
  let b : AnyBuf Float (.uint false) := hide (AnyBuf.ofUInt32 u32)
  match b with
  | .u32s s d _ => do fieldIs "AnyBuf.u32s (the store)" b 0 s; fieldIs "AnyBuf.u32s (the extents)" b 1 d
  let b : AnyBuf Float (.uint true) := hide (AnyBuf.ofUInt64 u64)
  match b with
  | .u64s s d _ => do fieldIs "AnyBuf.u64s (the store)" b 0 s; fieldIs "AnyBuf.u64s (the extents)" b 1 d
  IO.println "jit layout: every object is as the entry reads it"

@[implemented_by caseLayoutImpl] opaque caseLayout : IO Unit

/-! ### Every kind of argument -/

/-- A parameter of 64 unsigned bits and a buffer of them. -/
def mix64 : ElemKernel .real := kernel% (seed : u64) (s : u32) [t : u64] =>
  let h : u64 := (t[gid] ^^^ seed) * 6364136223846793005
  return ureal(narrow(h >>> 40)) + ureal(s)

/-- Two small arrays of reals among the parameters. -/
def smallParams : ElemKernel .real := kernel% (w : real[2]) (a : real) (m : int) (u : real[3]) [x] =>
  return u[gid % 3] * w[gid % 2] + a * x[m + gid]

/-- A small array of integers as a parameter. The analysis of the integers has no bound of its components
(`Kernel.bound`), so no launch of it runs compiled code. -/
def smallInts : ElemKernel .real := kernel% (p : int[3]) [x] => return real(p[gid % 3]) * x[gid]

/-- The least and the greatest integer parameter: what is read is the number and not its object. -/
def bigInts : ElemKernel .real := kernel% (m d : int) =>
  return real(min(m, d)) + real(gid)

section

variable {R Rs : Type} [RealModelOps R Rs]

/-- Whether the launch of `k` over `gdims` through the backend of generic code is the interpreter's; when
`coded` through compiled code (the prepared kernel of the object has an entry that accepts it), else the test refuses it. -/
@[noinline] def launchEq {out : Ty} (bits : R → UInt64) (what : String) (k : ElemKernel out) (params : Env R k.sig.params)
    (ins : Ins R k.sig.bufs) (gdims : List Nat) (coded : Bool := true) : IO Unit := do
  let y := k.runFlat params ins gdims
  let K := k.toKernel
  let z : Tensor R (Fin (axesSize gdims * out.outWidth)) := K.evalTensor params ins gdims (Tensor.replicate 0)
  for i in List.finRange (axesSize gdims * out.outWidth) do
    unless bits y[i] == bits z[i] do
      throw <| IO.userError s!"jit kinds: {what}, at {i}: {bits y[i]}, the interpreter {bits z[i]}"
  if let some hs := (HasHostScalar.hostScalar : Option (HostScalar R Rs)) then
    let v := JitCore.entryVerdict (Host.Jit.Prepared.ofKernelMemo K) hs params ins gdims (ms := [axesSize gdims * out.outWidth])
      (y, ()) false
    let w := JitCore.verdictWord (Host.verdict K params ins gdims [axesSize gdims * out.outWidth] false)
    unless v == w && (v != 0) == coded do
      throw <| IO.userError s!"jit kinds: {what}: the verdict of the entry is {v}, of the logic {w}"
  else throw <| IO.userError "jit kinds: no host scalar"

/-- The launches at one scalar. -/
def kindsAt (bits : R → UInt64) (of : Float → R) : IO Unit := do
  let n := 11
  let x : R^[n] := Tensor.ofFn fun i => of (Float.ofNat (i.val * 7 % 5) * 0.37 - 0.6)
  let y : R^[n] := Tensor.ofFn fun i => of (Float.ofNat (i.val * 3 % 7) * 0.21 + 0.1)
  let bx := AnyBuf.ofTensor x
  let by_ := AnyBuf.ofTensor y
  launchEq bits "zooReal" zooReal (of 0.3, (-2 : Int), ()) (bx, by_, ()) [n]
  launchEq bits "zooInt" zooInt ((5 : Int), (-1 : Int), ()) (bx, ()) [n]
  launchEq bits "mix" mix (of (-0.2), of 0.5, true, ()) (bx, ()) [n]
  launchEq bits "wangHash" wangHash ((4000000001 : UInt32), ()) () [n]
  -- its integers have no bound: the interpreter
  launchEq bits "ivecOps" ivecOps () () [n] (coded := false)
  launchEq bits "scramble" scramble () (bx, ()) [n]
  let p3 : Tensor (SmallTensor R h(3)) (Fin 5) := Tensor.ofFn fun i => SmallTensor.ofFn1 fun c =>
    of (Float.ofNat (i.val * 3 + c.val) * 0.25 - 1.0)
  launchEq bits "zooVec" zooVec (SmallTensor.ofFn1 fun c => of (Float.ofNat c.val + 0.5), (1 : Int), ())
    (AnyBuf.ofTensorArr p3, ()) [5]
  -- buffers of integers: the matrix `[[1, 0, 2], [0, 3, 0], [4, 5, 0]]` in rows
  let rp : Tensor Int32 (Fin 4) := Tensor.ofFn fun i => #[0, 2, 3, 5][i.val]!
  let col : Tensor Int32 (Fin 5) := Tensor.ofFn fun i => #[0, 2, 1, 0, 1][i.val]!
  let val : R^[5] := Tensor.ofFn fun i => of (Float.ofNat (i.val + 1))
  launchEq bits "spmv" spmv () (AnyBuf.ofInt32 rp, AnyBuf.ofInt32 col, AnyBuf.ofTensor val, bx, ()) [3]
  let pts : Tensor (SmallTensor R h(2)) (Fin 4) := Tensor.ofFn fun i => SmallTensor.ofFn1 fun c =>
    of (#[0.0, 0.0, 1.0, 0.1, 0.2, 1.0, 1.1, 1.3][2 * i.val + c.val]!)
  let tri : Tensor Int32 (Fin 2 × Fin 3) := Tensor.ofFn fun (i, c) => #[0, 1, 2, 1, 3, 2][3 * i.val + c.val]!
  launchEq bits "meshK" meshK () (AnyBuf.ofTensorArr pts, AnyBuf.ofInt32 tri, ()) [2]
  let u32 : Tensor UInt32 (Fin n) := Tensor.ofFn fun i => UInt32.ofNat (i.val * 400000007)
  let u64 : Tensor UInt64 (Fin n) := Tensor.ofFn fun i => UInt64.ofNat (i.val * 4000000000000000037)
  launchEq bits "hashed" hashed () (AnyBuf.ofUInt32 u32, ()) [n]
  launchEq bits "mix64" mix64 ((0xFEDCBA9876543210 : UInt64), (0xFEDCBA98 : UInt32), ()) (AnyBuf.ofUInt64 u64, ()) [n]
  launchEq bits "smallParams" smallParams
    (SmallTensor.ofFn1 fun c => of (Float.ofNat c.val + 0.5), of 0.7, (2 : Int),
      SmallTensor.ofFn1 fun c => of (0.3 - Float.ofNat c.val), ()) (bx, ()) [n]
  launchEq bits "smallInts" smallInts (SmallTensor.ofFn1 fun c => #[(-5 : Int), 2, 2 ^ 40][c.val]!, ()) (bx, ()) [n]
    (coded := false)
  -- integers that are not small objects, of either sign, and those next to them
  for m in [(2 ^ 31 - 1 : Int), 2 ^ 31, 2 ^ 40, -(2 ^ 31), -(2 ^ 31) - 1, -(2 ^ 45), 2 ^ 62 - 12] do
    for d in [(0 : Int), -3, 2 ^ 33, -(2 ^ 33)] do
      launchEq bits s!"bigInts {m} {d}" bigInts (m, d, ()) () [n]
  launchEq bits "mixedAxes" mixedAxes () (bx, ()) [2, 3, 2]

end

/-- Launches with every kind of argument at the two host scalars. -/
def caseKinds : IO Unit := do
  kindsAt (R := Float) (·.toBits) id
  kindsAt (R := Float32) (·.toBits.toUInt64) (·.toFloat32)
  IO.println "jit kinds: every launch is the interpreter's, by compiled code"

/-! ### Several outputs, and outputs in place -/

/-- The run-time body of `addr`. -/
unsafe def addrImpl {α : Type} (x : @& α) : USize := ptrAddrUnsafe x

/-- The address of an object (a value of the runtime). -/
@[implemented_by addrImpl] opaque addr {α : Type} (x : @& α) : USize

/-- `x := a x` in place. -/
def scaleSelf : ElemKernel .real := kernel% (a : real) [x] => return a * x[gid]

section

variable {R Rs : Type} [RealModelOps R Rs]

/-- `scaleSelf` loads its buffer at its own index. -/
theorem scaleSelf_inPlace (a : R) {n : Nat} (x : R^[n]) :
    scaleSelf.toKernel.InPlace (R := R) (a, ()) (Ins.views scaleSelf.sig.bufs (AnyBuf.ofTensor x, ())) [n] 0 n :=
  ElemKernel.Lemmas.inPlace_of_own scaleSelf _ _ _ 0 n fun c => by
    simp [scaleSelf, Body.Loads, Expr.Loads, Expr.loadN, Expr.eval]

/-- The update in place, through the backend of generic code. -/
@[noinline] def scaleInPlace (a : R) {n : Nat} (x : R^[n]) : R^[n] :=
  scaleSelf.runInPlace (a, ()) (AnyBuf.ofTensor x, ()) .here (scaleSelf_inPlace a x)

end

-- the operands are constants: the results of launches extracted as closed terms would be shared constants, which an
-- update in place copies
set_option compiler.extract_closed false in
/-- Several outputs, and an update in place. -/
def caseOutputs : IO Unit := do
  -- more than `semanticsSmall` work items, where the interpreter stops the program: the launches run compiled code. The
  -- counts of the JIT do not say it: the test program has this kernel registered (`JitRegister/Kernels.lean`)
  let groups := 20000
  need "a size that the interpreter refuses" (semanticsSmall < groups * MultiOut.pair.groupSize)
  let n4 := 4 * groups
  let m := n4 + 5
  let x : Float^[n4] := vecF 5
  let (u, v, ()) := MultiOut.pair.runAllNew () (AnyBuf.ofTensor x, ()) [groups] [n4, m]
    (MultiOut.pair_independentAll _ groups n4 m)
  for i in List.finRange n4 do
    need s!"the first output at {i}" (u[i].toBits == (x[i] * 2.0).toBits)
  for i in List.finRange m do
    need s!"the second output at {i}" (v[i].toBits == (if h : i.val < n4 then x[(⟨i.val, h⟩ : Fin n4)] + 1.0 else 0.0).toBits)
  -- from initial contents: the positions without a store keep them
  let (_, w, ()) := MultiOut.pair.runAll () (AnyBuf.ofTensor x, ()) [groups]
    (ms := [n4, m]) (Tensor.replicate 3.0, Tensor.replicate 4.0, ()) (MultiOut.pair_independentAll _ groups n4 m)
  need "the contents of an output where nothing is stored" (w[(⟨n4, by omega⟩ : Fin m)] == 4.0)
  -- in place: the storage is kept when nobody else holds it, and a value that is still used keeps its entries
  let z : Float^[1000] := vecF 7
  let want : Float^[1000] := Tensor.ofFn fun i => 1.5 * z[i]
  let z' := scaleInPlace 1.5 z
  same "in place, a shared operand" (bits64 z') (bits64 want)
  same "in place, the operand after the launch" (bits64 z) (bits64 (vecF 7 : Float^[1000]))
  let a0 := addr z'
  let z'' := scaleInPlace 2.0 z'
  need "an update in place keeps the storage" (addr z'' == a0)
  same "in place, the only reference" (bits64 z'') (bits64 (Tensor.ofFn fun i => 2.0 * want[i] : Float^[1000]))
  IO.println "jit outputs: several outputs, and in place without a copy"

/-! ### The body on a range of groups -/

/-- A kernel of `r` axes whose element is a number of the position on every axis. -/
def axesK (r : Nat) : ElemKernel .real where
  sig := { params := [], bufs := [] }
  body := .ret (.toReal ((List.range r).foldl (init := .gid) fun e a =>
    .ibin .add (.ibin .mul e (.litInt 11)) (.gaxis r a)))

/-- Runs the body of the entry of the context `ctx` on the groups `[lo, hi)`, with the outputs `outs`; the arguments of the launch
are the words of `ctx` from `head` on (`Host.Jit.Entry.ctxHead`). -/
@[extern c inline "({ uint64_t* hk_x = (uint64_t*)lean_sarray_cptr(#2); lean_object* hk_o = #3; uint64_t hk_a[3] = {(size_t)hk_x, (size_t)hk_o, (size_t)lean_box(0)}; uint8_t (*hk_b)(size_t, size_t, size_t) = (uint8_t (*)(size_t, size_t, size_t))((size_t (*)(size_t, size_t, size_t))hk_x[2])((size_t)hk_a, 1, 0); hk_b((size_t)(hk_x + #6), #4, #5); hk_o; })"]
unsafe def runRange {γ : Type} (_ctx : @& ByteArray) (outs : γ) (_lo _hi _head : USize) : γ := outs

/-- The run-time body of `rangeOf`. -/
unsafe def rangeOfImpl (k : Kernel) (params : Env Float k.sig.params) (ins : Ins Float k.sig.bufs) (gdims : List Nat)
    (m lo hi : Nat) (init : Float) : Option (Float^[m]) :=
  let c := Host.Jit.Prepared.ofKernelMemo k
  let outs : Outs Float [m] := (Tensor.ofFn fun _ => hide init, ())
  let ctx := c.begin_ hostScalar64 (unsafeCast params) (unsafeCast ins) gdims outs false
  if Host.Jit.ctxWord ctx 1 == 0 then none else some (runRange ctx outs lo.toUSize hi.toUSize Host.Jit.Entry.ctxHead.toUSize).1

/-- The output of `m` scalars, `init` everywhere, after the groups `[lo, hi)` of the body of `k`. -/
@[implemented_by rangeOfImpl]
opaque rangeOf (k : Kernel) (params : Env Float k.sig.params) (ins : Ins Float k.sig.bufs) (gdims : List Nat)
    (m lo hi : Nat) (init : Float) : Option (Float^[m])

/-- Every range of the groups of `k`, whose group `g` stores at `[w g, w g + w)`: the number of ranges. -/
def rangesOf (what : String) (k : Kernel) (params : Env Float k.sig.params) (ins : Ins Float k.sig.bufs)
    (gdims : List Nat) (w : Nat) : IO Nat := do
  let ng := axesSize gdims
  let whole : Float^[ng * w] := k.evalTensor params ins gdims (Tensor.replicate (-7.0))
  let mut n := 0
  for lo in [0:ng + 1] do
    for hi in [lo:ng + 1] do
      let some y := rangeOf k params ins gdims (ng * w) lo hi (-7.0)
        | throw <| IO.userError s!"jit ranges: {what} {gdims}: refused"
      for i in List.finRange (ng * w) do
        let want := if lo * w ≤ i.val && i.val < hi * w then whole[i] else -7.0
        unless y[i].toBits == want.toBits do
          throw <| IO.userError s!"jit ranges: {what} {gdims}, groups [{lo}, {hi}), at {i}: {y[i]}, expected {want}"
      n := n + 1
  pure n

/-- Every range of the groups of small grids of one to four axes. -/
def caseRanges : IO Unit := do
  let mut n := 0
  for (r, gs) in [(1, [[1], [7]]), (2, [[2, 3], [3, 1], [1, 4], [5], [4, 4]]),
      (3, [[2, 3, 2], [1, 1, 3], [3, 2, 1], [2, 4]]), (4, [[2, 2, 3, 2], [1, 3, 1, 2], [3, 1, 2, 2], [2, 3, 2]])] do
    let k := (axesK r).toKernel
    for g in gs do n := n + (← rangesOf s!"axesK {r}" k () () g 1)
  -- a kernel whose loops are over the groups alone, and one with a work-group and a shared array
  n := n + (← rangesOf "scaleSelf" scaleSelf.toKernel (1.25, ()) (AnyBuf.ofTensor (vecF 3 : Float^[9]), ()) [9] 1)
  n := n + (← rangesOf "twoSteps" twoSteps ((3 : Int), (2 : Int), ()) (AnyBuf.ofTensor (vecF 3 : Float^[36]), ()) [3, 2] 6)
  IO.println s!"jit ranges: {n} ranges of groups, each stores its part of the launch"

/-! ### A test of many words -/

open NumLean.KernelLang.Bound in
/-- The numbers of a launch that the test of a plan reads, each once. -/
def planAtoms (p : Host.Plan) : List Atom :=
  let ofTerms (ts : List (Mono × Nat)) : List Atom := ts.flatMap (·.1)
  let ofCond : InBounds.Cond → List Atom
    | .any alts => alts.flatMap fun s => ofTerms s.neg.terms ++ ofTerms s.pos.terms
    | .param j => [.param j]
    | .elems b => [.erange b]
  (((p.bound.map (ofTerms ·.terms)).getD []) ++ (p.conds.getD []).flatten.flatMap ofCond).eraseDups

/-- The offset `0` and the strides of 32 axes, twice (`updN`): the axes 0, 16 and 31 are those of `2 × 2 × 3` entries. -/
def manyInts (j : Nat) : Int :=
  match j % 33 with
  | 1 => 6
  | 17 => 3
  | 32 => 1
  | _ => 0

/-- **The test of a launch has no limit on its size**: `updN .axpy 32` tests more than 64 conditions on more than 64
numbers, and its launch runs the compiled code without bounds tests, with the bits of the interpreter. -/
def caseManyWords : IO Unit := do
  let k := (updN .axpy 32).toKernel
  let p := Host.Plan.of k
  let atoms := (planAtoms p).length
  let conds := (p.conds.getD []).flatten.length
  need s!"the test of `updN .axpy 32` has {atoms} numbers and {conds} conditions, expected more than 64" (atoms > 64 && conds > 64)
  let x : Float^[12] := vecF 3
  let y : Float^[12] := vecF 4
  let params : Env Float k.sig.params := ((0.75 : Float), Env.ints manyInts _)
  let ins : Ins Float k.sig.bufs := (AnyBuf.ofTensor y, (AnyBuf.ofTensor x, ()))
  let gdims : List Nat := (List.range 32).map fun a => if a == 0 || a == 16 then 2 else if a == 31 then 3 else 1
  let c := Host.Jit.Prepared.ofKernel k "updN .axpy 32"
  let v := JitCore.entryVerdict c hostScalar64 params ins gdims (ms := [12]) (y, ()) false
  need s!"the verdict of the entry of `updN .axpy 32` is {v}, expected 2" (v == 2)
  let got := bits64 (JitCore.runBy c hostScalar64 params ins gdims y)
  same "updN .axpy 32" got (bits64 (k.evalTensorAt params ins gdims 0 y))
  same "updN .axpy 32 against the loop" got (bits64 (Tensor.ofFn fun i => ROps.fma 0.75 x[i] y[i] : Float^[12]))
  IO.println s!"jit words: a test of {atoms} numbers and {conds} conditions runs the compiled code"

/-- **The group.** -/
def run : IO Unit := do
  caseManyWords
  caseLayout
  caseKinds
  caseOutputs
  caseRanges

end NumLean.Tests.KernelLang.Host.JitLayout
