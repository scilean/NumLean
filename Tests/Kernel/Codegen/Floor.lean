/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import NumLean.Kernel.Codegen.Print
public meta import NumLean.Kernel.Codegen.Print
public import NumLean.Kernel.Host.Test
public meta import NumLean.Kernel.Host.Test

/-!
# `floorIn`: the text of a call, the bounds of its result

Checks of `Lib.floorIn` (`NumLean/Kernel/Lib/Floor.lean`) and the sugar `floorIn[lo, hi](x)`:

* **the text** (host C and OpenCL C) of `floorIn[0, 16]` (`LibOp.truncI32`) and `floorIn[-1024, 1024]`
  (`LibOp.floorI32`), on an atomic argument (a local) and on a non-atomic one (`xs[gid] * s`): one conversion
  `(int)` per call, no clamp (`k_min`/`k_max`/`k_imin`/`k_imax`, `?:`) around it; the lines with the conversion
  are pinned. The conversion of `floorI32` occurs twice in its text and is computed once (a temporary,
  `C.share`), as its non-atomic argument;
* **sharing stays inside guards and loop bodies**: a call under a statement `if` and in the body of a loop that may
  run zero times is computed there, not before (the precondition is only proved where the call is evaluated);
* **the bounds**: `out[gid] := tile[floorIn[0, B](xs[gid] * s)]` has `Kernel.bound ≠ none`, `Kernel.boundsWhen`
  asks only `B ≤ size tile` of `tile` (and `groups ≤ size xs` of `xs`), and the test of its launch, with the
  precondition proved, chooses the code without bounds tests (`.i64In`); without the proof it gives `.semantics`.
-/

@[expose] public section

namespace NumLean.Tests.KernelLang.Codegen.Floor

open NumLean NumLean.KernelLang NumLean.Tensor

/-! ## The kernels -/

/-- `floorIn[0, 16]` on a local (an atomic argument). -/
def truncAtom : ElemKernel .real := kernel% [xs] =>
  let x := xs[gid]
  return real(floorIn[0, 16](x))

/-- `floorIn[0, 16]` on `xs[gid] * s` (a non-atomic argument). -/
def truncExpr : ElemKernel .real := kernel% (s : real) [xs] =>
  return real(floorIn[0, 16](xs[gid] * s))

/-- `floorIn[-1024, 1024]` on a local. -/
def floorAtom : ElemKernel .real := kernel% [xs] =>
  let x := xs[gid]
  return real(floorIn[-1024, 1024](x))

/-- `floorIn[-1024, 1024]` on `xs[gid] * s`. -/
def floorExpr : ElemKernel .real := kernel% (s : real) [xs] =>
  return real(floorIn[-1024, 1024](xs[gid] * s))

/-- A call under a statement `if` and in the body of a loop over `[0, n)` (`n` may be `0`). -/
def guarded : ElemKernel .real := kernel% (s : real) (n : int) [xs] =>
  let mut acc := 0.0
  if xs[gid] >= 0.0 then
    acc := real(floorIn[-1024, 1024](xs[gid] * s))
  for i in [0:n] do
    acc := acc + real(floorIn[-1024, 1024](xs[i] * s))
  return acc

/-- **A cell lookup**: the entry of `tile` at the cell `⌊xs[gid] * s⌋ ∈ [0, B)`. -/
def tileK (B : Int) : ElemKernel .real := kernel% (s : real) [xs, tile] =>
  return tile[floorIn[0, ↑(B)](xs[gid] * s)]

/-! ## The text -/

/-- The host C of a kernel (`double`, 64-bit integers). -/
def hostText (k : Kernel) : String := k.toHostCFn .f64 .i64

/-- The OpenCL C of a kernel (`float`, 32-bit integers), without the prelude. -/
def clText (k : Kernel) : String := k.lowerSpmd.printFn { d := .openCL, prec := .f32, w := .i32 }

/-- The number of occurrences of `pat` in `s`. -/
def count (s pat : String) : Nat := (s.splitOn pat).length - 1

/-- The lines of a text with a conversion to `int` or the correction of `floorI32` (`< (T)t`), without their
indentation, and the declarations of the real temporaries. -/
def convLines (s : String) : String :=
  "\n".intercalate (((s.splitOn "\n").filter fun l => count l "(int)" + count l "< (T)t" + count l "const T t" > 0).map
    fun l => String.ofList (l.toList.dropWhile (· == ' ')))

/-- The copy of the body without bounds tests: the text before `} else {`. -/
def fastPart (s : String) : String := (s.splitOn "} else {").headD ""

/-- No clamp: no `min`/`max` of either dialect, no conditional. -/
def noClamp (s : String) : Bool :=
  ["rmin", "rmax", "imin", "imax", "k_min", "k_max", "fmin", "fmax", "?"].all fun p => count s p == 0

/-- The kernels of the text checks. -/
def textKernels : List Kernel :=
  [truncAtom.toKernel, truncExpr.toKernel, floorAtom.toKernel, floorExpr.toKernel]

-- the lowering computes them as the semantics does (no unprinted primitive)
#guard textKernels.all (·.codegenIssues.isEmpty) && guarded.toKernel.codegenIssues.isEmpty &&
  (tileK 16).toKernel.codegenIssues.isEmpty
-- one conversion per copy of the body (with and without bounds tests), in both dialects
#guard textKernels.all fun k => count (hostText k) "(int)" == 2 && count (clText k) "(int)" == 2
-- no clamp in the copy without bounds tests (the other copy has the tests of its loads)
#guard textKernels.all fun k => noClamp (fastPart (hostText k)) && noClamp (fastPart (clText k))

/-! `floorIn[0, 16]`: the conversion. -/

/-- info: w0[gid] = (T)((I)(int)(v0));
w0[gid] = (T)((I)(int)(v0)); -/
#guard_msgs in #eval IO.println (convLines (hostText truncAtom.toKernel))

/-- info: w0[gid] = (T)((I)(int)((b0[gid] * q0)));
w0[gid] = (T)((I)(int)((({ const I i_ = gid; (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; }) * q0))); -/
#guard_msgs in #eval IO.println (convLines (hostText truncExpr.toKernel))

/-- info: w0[gid] = (T)((I)(int)((b0[gid] * q0)));
w0[gid] = (T)((I)(int)((k_load(b0, n0, gid) * q0))); -/
#guard_msgs in #eval IO.println (convLines (clText truncExpr.toKernel))

/-! `floorIn[-1024, 1024]`: the conversion once (a temporary), then the correction; a non-atomic argument is a
temporary too. -/

/-- info: const I t0 = ((I)(int)(v0));
w0[gid] = (T)(t0 - (I)((v0) < (T)t0));
const I t0 = ((I)(int)(v0));
w0[gid] = (T)(t0 - (I)((v0) < (T)t0)); -/
#guard_msgs in #eval IO.println (convLines (hostText floorAtom.toKernel))

/-- info: const T t0 = b0[gid] * q0;
const I t1 = ((I)(int)(t0));
w0[gid] = (T)(t1 - (I)((t0) < (T)t1));
const T t0 = ({ const I i_ = gid; (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; });
const T t1 = t0 * q0;
const I t2 = ((I)(int)(t1));
w0[gid] = (T)(t2 - (I)((t1) < (T)t2)); -/
#guard_msgs in #eval IO.println (convLines (hostText floorExpr.toKernel))

/-- info: const T t0 = b0[gid] * q0;
const I t1 = ((I)(int)(t0));
w0[gid] = (T)(t1 - (I)((t0) < (T)t1));
const T t0 = k_load(b0, n0, gid);
const T t1 = t0 * q0;
const I t2 = ((I)(int)(t1));
w0[gid] = (T)(t2 - (I)((t1) < (T)t2)); -/
#guard_msgs in #eval IO.println (convLines (clText floorExpr.toKernel))

/-! Under a statement `if` and in a loop body: each call is computed where it is evaluated (the temporaries are
declared inside the `if` and inside the loop), the condition of the `if` is not converted. -/

/-- info: __kernel void kmain(__global const T* b0, __global T* w0, I n0, I wn0, I ng, T q0, I q1, int all_in) {
    const I gid = (I)get_global_id(0);
    if (ng <= gid) {
        return;
    }
    if (all_in != 0) {
        {
            T v0 = 0x0p+0f;
            if (0x0p+0f <= b0[gid]) {
                {
                    const T t0 = b0[gid] * q0;
                    const I t1 = ((I)(int)(t0));
                    v0 = (T)(t1 - (I)((t0) < (T)t1));
                }
            }
            {
                const I lo1 = (I)0;
                const I hi1 = q1;
                for (I c1 = lo1; c1 < hi1; c1++) {
                    I v1 = c1;
                    {
                        const T t2 = b0[v1] * q0;
                        const I t3 = ((I)(int)(t2));
                        v0 = v0 + (T)(t3 - (I)((t2) < (T)t3));
                    }
                }
            }
            w0[gid] = v0;
        } -/
#guard_msgs in #eval IO.println (fastPart (clText guarded.toKernel))

/-! ## The bounds of `tileK` -/

-- the integer bound exists (the range of the call is `[0, B - 1]`)
#guard (tileK 16).toKernel.bound.isSome

-- the conditions of the code without bounds tests: `groups ≤ size xs`, `16 ≤ size tile`, `groups ≤ size out`
/-- info: some [[NumLean.KernelLang.InBounds.Cond.any
    [{ pos := { terms := [([NumLean.KernelLang.Bound.Atom.size 0], 1)] },
       neg := { terms := [([NumLean.KernelLang.Bound.Atom.groups], 1)] } }],
  NumLean.KernelLang.InBounds.Cond.any
    [{ pos := { terms := [([NumLean.KernelLang.Bound.Atom.size 1], 1)] }, neg := { terms := [([], 16)] } }],
  NumLean.KernelLang.InBounds.Cond.any
    [{ pos := { terms := [([NumLean.KernelLang.Bound.Atom.osize 0], 1)] },
       neg := { terms := [([NumLean.KernelLang.Bound.Atom.groups], 1)] } }]]] -/
#guard_msgs in #eval IO.println (repr ((tileK 16).toKernel.boundsWhen true))

/-- The inputs of a launch of `tileK 16` over `n` points: `xs` and a tile of `16` entries. -/
def tileIns (n : Nat) : Ins Float [.real, .real] :=
  (AnyBuf.ofTensor (Tensor.ofFn fun i : Fin n => (i.val.toFloat / 4 : Float)),
    (AnyBuf.ofTensor (Tensor.ofFn fun i : Fin 16 => (i.val.toFloat : Float)), ()))

-- the test of the launch with the precondition proved: no bounds tests
#guard Host.verdict (tileK 16).toKernel ((0.25 : Float), ()) (tileIns 64) [64] [64] true == .i64In
-- without the proof of `Kernel.CallsPre`: the semantics
#guard Host.verdict (tileK 16).toKernel ((0.25 : Float), ()) (tileIns 64) [64] [64] false == .semantics

end NumLean.Tests.KernelLang.Codegen.Floor
