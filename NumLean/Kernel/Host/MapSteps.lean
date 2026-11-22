module

public import NumLean.Kernel.Host.Lib.MapStep

/-!
# The compiled steps of an element-wise map, on their operands

`Host.MapSteps R`: **the launch in place of the step `i`** (`mapStepN i`, `Lib/MapStep.lean`) on its operands, at
the scalar `R`, with the law that it is the reference semantics of the kernel. The instances at `Float32` and
`Float64` are the launches `mapStepN.m<i>.launchIn32`, `…launchIn64` that `@[kernel_extern]` wrote
(`Host/Lib/MapStep.lean`), and their laws the equations the attribute proved; a member beyond the compiled ones
(none is launched) is the reference semantics itself.

A class, so that `Host.mapRange` (`Host/MapRun.lean`) is written once and compiled per scalar.

There are no theorems.
-/

@[expose] public section

namespace NumLean.KernelLang.Host

open NumLean.Tensor

/-- **The launches of the steps of a map on their operands** at the scalar `R` (see the module documentation). -/
class MapSteps (R : Type) {Rs : Type} {Rt : {r : Rank} → Shape r → Type} [ROps R] [SmallTensorOps R Rt]
    [HasDefaultFlatRepr R Rs] [ArrayType Rs R] where
  /-- `D[od + g] := op(…)` for `g < e`, the step `mapStepN i` with the offsets `od`, `oa`, `ob` and the scalar
  `s`, in place on `D`. -/
  step : Nat → Int → Int → Int → R → {m n k : Nat} → R^[m] → R^[n] → R^[k] → Nat → R^[m]
  /-- `step i` is the reference semantics of `mapStepN i`. -/
  step_eq : ∀ (i : Nat) (od oa ob : Int) (s : R) {m n k : Nat} (D : R^[m]) (A : R^[n]) (B : R^[k]) (e : Nat),
    step i od oa ob s D A B e
      = (mapStepN i).toKernel.evalTensorAt (od, (oa, (ob, (s, ()))))
          (AnyBuf.ofTensor D, (AnyBuf.ofTensor A, (AnyBuf.ofTensor B, ()))) [e] 0 D

/-- **The step `i` at `Float32`**: the launch in place of the member `i` of `mapStepN` on its operands
(`mapStepN.m<i>.launchIn32`), the reference semantics beyond the compiled members. One function, not
inlined: the steps of a map call it, and its cases are the launches. -/
@[noinline] def mapStep32 (i : Nat) (od oa ob : Int) (s : Float32) {m n k : Nat} (D : Float32^[m]) (A : Float32^[n])
    (B : Float32^[k]) (e : Nat) : Float32^[m] :=
  match i with
  | 0 => mapStepN.m0.launchIn32 od oa ob s D A B e
  | 1 => mapStepN.m1.launchIn32 od oa ob s D A B e
  | 2 => mapStepN.m2.launchIn32 od oa ob s D A B e
  | 3 => mapStepN.m3.launchIn32 od oa ob s D A B e
  | 4 => mapStepN.m4.launchIn32 od oa ob s D A B e
  | 5 => mapStepN.m5.launchIn32 od oa ob s D A B e
  | 6 => mapStepN.m6.launchIn32 od oa ob s D A B e
  | 7 => mapStepN.m7.launchIn32 od oa ob s D A B e
  | 8 => mapStepN.m8.launchIn32 od oa ob s D A B e
  | 9 => mapStepN.m9.launchIn32 od oa ob s D A B e
  | 10 => mapStepN.m10.launchIn32 od oa ob s D A B e
  | 11 => mapStepN.m11.launchIn32 od oa ob s D A B e
  | 12 => mapStepN.m12.launchIn32 od oa ob s D A B e
  | 13 => mapStepN.m13.launchIn32 od oa ob s D A B e
  | 14 => mapStepN.m14.launchIn32 od oa ob s D A B e
  | 15 => mapStepN.m15.launchIn32 od oa ob s D A B e
  | 16 => mapStepN.m16.launchIn32 od oa ob s D A B e
  | 17 => mapStepN.m17.launchIn32 od oa ob s D A B e
  | 18 => mapStepN.m18.launchIn32 od oa ob s D A B e
  | 19 => mapStepN.m19.launchIn32 od oa ob s D A B e
  | 20 => mapStepN.m20.launchIn32 od oa ob s D A B e
  | 21 => mapStepN.m21.launchIn32 od oa ob s D A B e
  | 22 => mapStepN.m22.launchIn32 od oa ob s D A B e
  | 23 => mapStepN.m23.launchIn32 od oa ob s D A B e
  | 24 => mapStepN.m24.launchIn32 od oa ob s D A B e
  | 25 => mapStepN.m25.launchIn32 od oa ob s D A B e
  | 26 => mapStepN.m26.launchIn32 od oa ob s D A B e
  | 27 => mapStepN.m27.launchIn32 od oa ob s D A B e
  | 28 => mapStepN.m28.launchIn32 od oa ob s D A B e
  | 29 => mapStepN.m29.launchIn32 od oa ob s D A B e
  | 30 => mapStepN.m30.launchIn32 od oa ob s D A B e
  | 31 => mapStepN.m31.launchIn32 od oa ob s D A B e
  | 32 => mapStepN.m32.launchIn32 od oa ob s D A B e
  | 33 => mapStepN.m33.launchIn32 od oa ob s D A B e
  | 34 => mapStepN.m34.launchIn32 od oa ob s D A B e
  | 35 => mapStepN.m35.launchIn32 od oa ob s D A B e
  | 36 => mapStepN.m36.launchIn32 od oa ob s D A B e
  | 37 => mapStepN.m37.launchIn32 od oa ob s D A B e
  | 38 => mapStepN.m38.launchIn32 od oa ob s D A B e
  | 39 => mapStepN.m39.launchIn32 od oa ob s D A B e
  | 40 => mapStepN.m40.launchIn32 od oa ob s D A B e
  | 41 => mapStepN.m41.launchIn32 od oa ob s D A B e
  | 42 => mapStepN.m42.launchIn32 od oa ob s D A B e
  | 43 => mapStepN.m43.launchIn32 od oa ob s D A B e
  | 44 => mapStepN.m44.launchIn32 od oa ob s D A B e
  | 45 => mapStepN.m45.launchIn32 od oa ob s D A B e
  | 46 => mapStepN.m46.launchIn32 od oa ob s D A B e
  | 47 => mapStepN.m47.launchIn32 od oa ob s D A B e
  | 48 => mapStepN.m48.launchIn32 od oa ob s D A B e
  | 49 => mapStepN.m49.launchIn32 od oa ob s D A B e
  | 50 => mapStepN.m50.launchIn32 od oa ob s D A B e
  | 51 => mapStepN.m51.launchIn32 od oa ob s D A B e
  | 52 => mapStepN.m52.launchIn32 od oa ob s D A B e
  | 53 => mapStepN.m53.launchIn32 od oa ob s D A B e
  | 54 => mapStepN.m54.launchIn32 od oa ob s D A B e
  | 55 => mapStepN.m55.launchIn32 od oa ob s D A B e
  | 56 => mapStepN.m56.launchIn32 od oa ob s D A B e
  | 57 => mapStepN.m57.launchIn32 od oa ob s D A B e
  | 58 => mapStepN.m58.launchIn32 od oa ob s D A B e
  | 59 => mapStepN.m59.launchIn32 od oa ob s D A B e
  | 60 => mapStepN.m60.launchIn32 od oa ob s D A B e
  | 61 => mapStepN.m61.launchIn32 od oa ob s D A B e
  | i => (mapStepN i).toKernel.evalTensorAt (od, (oa, (ob, (s, ()))))
    (AnyBuf.ofTensor D, (AnyBuf.ofTensor A, (AnyBuf.ofTensor B, ()))) [e] 0 D

/-- **The steps at `Float32`**: `mapStep32`. -/
instance instMapStepsFloat32 : MapSteps Float32 where
  step := mapStep32
  step_eq i od oa ob s {_ _ _} D A B e := by
    unfold mapStep32
    match i with
    | 0 => exact mapStepN.m0.launchIn32_eq od oa ob s D A B e
    | 1 => exact mapStepN.m1.launchIn32_eq od oa ob s D A B e
    | 2 => exact mapStepN.m2.launchIn32_eq od oa ob s D A B e
    | 3 => exact mapStepN.m3.launchIn32_eq od oa ob s D A B e
    | 4 => exact mapStepN.m4.launchIn32_eq od oa ob s D A B e
    | 5 => exact mapStepN.m5.launchIn32_eq od oa ob s D A B e
    | 6 => exact mapStepN.m6.launchIn32_eq od oa ob s D A B e
    | 7 => exact mapStepN.m7.launchIn32_eq od oa ob s D A B e
    | 8 => exact mapStepN.m8.launchIn32_eq od oa ob s D A B e
    | 9 => exact mapStepN.m9.launchIn32_eq od oa ob s D A B e
    | 10 => exact mapStepN.m10.launchIn32_eq od oa ob s D A B e
    | 11 => exact mapStepN.m11.launchIn32_eq od oa ob s D A B e
    | 12 => exact mapStepN.m12.launchIn32_eq od oa ob s D A B e
    | 13 => exact mapStepN.m13.launchIn32_eq od oa ob s D A B e
    | 14 => exact mapStepN.m14.launchIn32_eq od oa ob s D A B e
    | 15 => exact mapStepN.m15.launchIn32_eq od oa ob s D A B e
    | 16 => exact mapStepN.m16.launchIn32_eq od oa ob s D A B e
    | 17 => exact mapStepN.m17.launchIn32_eq od oa ob s D A B e
    | 18 => exact mapStepN.m18.launchIn32_eq od oa ob s D A B e
    | 19 => exact mapStepN.m19.launchIn32_eq od oa ob s D A B e
    | 20 => exact mapStepN.m20.launchIn32_eq od oa ob s D A B e
    | 21 => exact mapStepN.m21.launchIn32_eq od oa ob s D A B e
    | 22 => exact mapStepN.m22.launchIn32_eq od oa ob s D A B e
    | 23 => exact mapStepN.m23.launchIn32_eq od oa ob s D A B e
    | 24 => exact mapStepN.m24.launchIn32_eq od oa ob s D A B e
    | 25 => exact mapStepN.m25.launchIn32_eq od oa ob s D A B e
    | 26 => exact mapStepN.m26.launchIn32_eq od oa ob s D A B e
    | 27 => exact mapStepN.m27.launchIn32_eq od oa ob s D A B e
    | 28 => exact mapStepN.m28.launchIn32_eq od oa ob s D A B e
    | 29 => exact mapStepN.m29.launchIn32_eq od oa ob s D A B e
    | 30 => exact mapStepN.m30.launchIn32_eq od oa ob s D A B e
    | 31 => exact mapStepN.m31.launchIn32_eq od oa ob s D A B e
    | 32 => exact mapStepN.m32.launchIn32_eq od oa ob s D A B e
    | 33 => exact mapStepN.m33.launchIn32_eq od oa ob s D A B e
    | 34 => exact mapStepN.m34.launchIn32_eq od oa ob s D A B e
    | 35 => exact mapStepN.m35.launchIn32_eq od oa ob s D A B e
    | 36 => exact mapStepN.m36.launchIn32_eq od oa ob s D A B e
    | 37 => exact mapStepN.m37.launchIn32_eq od oa ob s D A B e
    | 38 => exact mapStepN.m38.launchIn32_eq od oa ob s D A B e
    | 39 => exact mapStepN.m39.launchIn32_eq od oa ob s D A B e
    | 40 => exact mapStepN.m40.launchIn32_eq od oa ob s D A B e
    | 41 => exact mapStepN.m41.launchIn32_eq od oa ob s D A B e
    | 42 => exact mapStepN.m42.launchIn32_eq od oa ob s D A B e
    | 43 => exact mapStepN.m43.launchIn32_eq od oa ob s D A B e
    | 44 => exact mapStepN.m44.launchIn32_eq od oa ob s D A B e
    | 45 => exact mapStepN.m45.launchIn32_eq od oa ob s D A B e
    | 46 => exact mapStepN.m46.launchIn32_eq od oa ob s D A B e
    | 47 => exact mapStepN.m47.launchIn32_eq od oa ob s D A B e
    | 48 => exact mapStepN.m48.launchIn32_eq od oa ob s D A B e
    | 49 => exact mapStepN.m49.launchIn32_eq od oa ob s D A B e
    | 50 => exact mapStepN.m50.launchIn32_eq od oa ob s D A B e
    | 51 => exact mapStepN.m51.launchIn32_eq od oa ob s D A B e
    | 52 => exact mapStepN.m52.launchIn32_eq od oa ob s D A B e
    | 53 => exact mapStepN.m53.launchIn32_eq od oa ob s D A B e
    | 54 => exact mapStepN.m54.launchIn32_eq od oa ob s D A B e
    | 55 => exact mapStepN.m55.launchIn32_eq od oa ob s D A B e
    | 56 => exact mapStepN.m56.launchIn32_eq od oa ob s D A B e
    | 57 => exact mapStepN.m57.launchIn32_eq od oa ob s D A B e
    | 58 => exact mapStepN.m58.launchIn32_eq od oa ob s D A B e
    | 59 => exact mapStepN.m59.launchIn32_eq od oa ob s D A B e
    | 60 => exact mapStepN.m60.launchIn32_eq od oa ob s D A B e
    | 61 => exact mapStepN.m61.launchIn32_eq od oa ob s D A B e
    | _ + 62 => rfl

/-- **The step `i` at `Float64`**: the launch in place of the member `i` of `mapStepN` on its operands
(`mapStepN.m<i>.launchIn64`), the reference semantics beyond the compiled members. One function, not
inlined: the steps of a map call it, and its cases are the launches. -/
@[noinline] def mapStep64 (i : Nat) (od oa ob : Int) (s : Float64) {m n k : Nat} (D : Float64^[m]) (A : Float64^[n])
    (B : Float64^[k]) (e : Nat) : Float64^[m] :=
  match i with
  | 0 => mapStepN.m0.launchIn64 od oa ob s D A B e
  | 1 => mapStepN.m1.launchIn64 od oa ob s D A B e
  | 2 => mapStepN.m2.launchIn64 od oa ob s D A B e
  | 3 => mapStepN.m3.launchIn64 od oa ob s D A B e
  | 4 => mapStepN.m4.launchIn64 od oa ob s D A B e
  | 5 => mapStepN.m5.launchIn64 od oa ob s D A B e
  | 6 => mapStepN.m6.launchIn64 od oa ob s D A B e
  | 7 => mapStepN.m7.launchIn64 od oa ob s D A B e
  | 8 => mapStepN.m8.launchIn64 od oa ob s D A B e
  | 9 => mapStepN.m9.launchIn64 od oa ob s D A B e
  | 10 => mapStepN.m10.launchIn64 od oa ob s D A B e
  | 11 => mapStepN.m11.launchIn64 od oa ob s D A B e
  | 12 => mapStepN.m12.launchIn64 od oa ob s D A B e
  | 13 => mapStepN.m13.launchIn64 od oa ob s D A B e
  | 14 => mapStepN.m14.launchIn64 od oa ob s D A B e
  | 15 => mapStepN.m15.launchIn64 od oa ob s D A B e
  | 16 => mapStepN.m16.launchIn64 od oa ob s D A B e
  | 17 => mapStepN.m17.launchIn64 od oa ob s D A B e
  | 18 => mapStepN.m18.launchIn64 od oa ob s D A B e
  | 19 => mapStepN.m19.launchIn64 od oa ob s D A B e
  | 20 => mapStepN.m20.launchIn64 od oa ob s D A B e
  | 21 => mapStepN.m21.launchIn64 od oa ob s D A B e
  | 22 => mapStepN.m22.launchIn64 od oa ob s D A B e
  | 23 => mapStepN.m23.launchIn64 od oa ob s D A B e
  | 24 => mapStepN.m24.launchIn64 od oa ob s D A B e
  | 25 => mapStepN.m25.launchIn64 od oa ob s D A B e
  | 26 => mapStepN.m26.launchIn64 od oa ob s D A B e
  | 27 => mapStepN.m27.launchIn64 od oa ob s D A B e
  | 28 => mapStepN.m28.launchIn64 od oa ob s D A B e
  | 29 => mapStepN.m29.launchIn64 od oa ob s D A B e
  | 30 => mapStepN.m30.launchIn64 od oa ob s D A B e
  | 31 => mapStepN.m31.launchIn64 od oa ob s D A B e
  | 32 => mapStepN.m32.launchIn64 od oa ob s D A B e
  | 33 => mapStepN.m33.launchIn64 od oa ob s D A B e
  | 34 => mapStepN.m34.launchIn64 od oa ob s D A B e
  | 35 => mapStepN.m35.launchIn64 od oa ob s D A B e
  | 36 => mapStepN.m36.launchIn64 od oa ob s D A B e
  | 37 => mapStepN.m37.launchIn64 od oa ob s D A B e
  | 38 => mapStepN.m38.launchIn64 od oa ob s D A B e
  | 39 => mapStepN.m39.launchIn64 od oa ob s D A B e
  | 40 => mapStepN.m40.launchIn64 od oa ob s D A B e
  | 41 => mapStepN.m41.launchIn64 od oa ob s D A B e
  | 42 => mapStepN.m42.launchIn64 od oa ob s D A B e
  | 43 => mapStepN.m43.launchIn64 od oa ob s D A B e
  | 44 => mapStepN.m44.launchIn64 od oa ob s D A B e
  | 45 => mapStepN.m45.launchIn64 od oa ob s D A B e
  | 46 => mapStepN.m46.launchIn64 od oa ob s D A B e
  | 47 => mapStepN.m47.launchIn64 od oa ob s D A B e
  | 48 => mapStepN.m48.launchIn64 od oa ob s D A B e
  | 49 => mapStepN.m49.launchIn64 od oa ob s D A B e
  | 50 => mapStepN.m50.launchIn64 od oa ob s D A B e
  | 51 => mapStepN.m51.launchIn64 od oa ob s D A B e
  | 52 => mapStepN.m52.launchIn64 od oa ob s D A B e
  | 53 => mapStepN.m53.launchIn64 od oa ob s D A B e
  | 54 => mapStepN.m54.launchIn64 od oa ob s D A B e
  | 55 => mapStepN.m55.launchIn64 od oa ob s D A B e
  | 56 => mapStepN.m56.launchIn64 od oa ob s D A B e
  | 57 => mapStepN.m57.launchIn64 od oa ob s D A B e
  | 58 => mapStepN.m58.launchIn64 od oa ob s D A B e
  | 59 => mapStepN.m59.launchIn64 od oa ob s D A B e
  | 60 => mapStepN.m60.launchIn64 od oa ob s D A B e
  | 61 => mapStepN.m61.launchIn64 od oa ob s D A B e
  | i => (mapStepN i).toKernel.evalTensorAt (od, (oa, (ob, (s, ()))))
    (AnyBuf.ofTensor D, (AnyBuf.ofTensor A, (AnyBuf.ofTensor B, ()))) [e] 0 D

/-- **The steps at `Float64`**: `mapStep64`. -/
instance instMapStepsFloat64 : MapSteps Float64 where
  step := mapStep64
  step_eq i od oa ob s {_ _ _} D A B e := by
    unfold mapStep64
    match i with
    | 0 => exact mapStepN.m0.launchIn64_eq od oa ob s D A B e
    | 1 => exact mapStepN.m1.launchIn64_eq od oa ob s D A B e
    | 2 => exact mapStepN.m2.launchIn64_eq od oa ob s D A B e
    | 3 => exact mapStepN.m3.launchIn64_eq od oa ob s D A B e
    | 4 => exact mapStepN.m4.launchIn64_eq od oa ob s D A B e
    | 5 => exact mapStepN.m5.launchIn64_eq od oa ob s D A B e
    | 6 => exact mapStepN.m6.launchIn64_eq od oa ob s D A B e
    | 7 => exact mapStepN.m7.launchIn64_eq od oa ob s D A B e
    | 8 => exact mapStepN.m8.launchIn64_eq od oa ob s D A B e
    | 9 => exact mapStepN.m9.launchIn64_eq od oa ob s D A B e
    | 10 => exact mapStepN.m10.launchIn64_eq od oa ob s D A B e
    | 11 => exact mapStepN.m11.launchIn64_eq od oa ob s D A B e
    | 12 => exact mapStepN.m12.launchIn64_eq od oa ob s D A B e
    | 13 => exact mapStepN.m13.launchIn64_eq od oa ob s D A B e
    | 14 => exact mapStepN.m14.launchIn64_eq od oa ob s D A B e
    | 15 => exact mapStepN.m15.launchIn64_eq od oa ob s D A B e
    | 16 => exact mapStepN.m16.launchIn64_eq od oa ob s D A B e
    | 17 => exact mapStepN.m17.launchIn64_eq od oa ob s D A B e
    | 18 => exact mapStepN.m18.launchIn64_eq od oa ob s D A B e
    | 19 => exact mapStepN.m19.launchIn64_eq od oa ob s D A B e
    | 20 => exact mapStepN.m20.launchIn64_eq od oa ob s D A B e
    | 21 => exact mapStepN.m21.launchIn64_eq od oa ob s D A B e
    | 22 => exact mapStepN.m22.launchIn64_eq od oa ob s D A B e
    | 23 => exact mapStepN.m23.launchIn64_eq od oa ob s D A B e
    | 24 => exact mapStepN.m24.launchIn64_eq od oa ob s D A B e
    | 25 => exact mapStepN.m25.launchIn64_eq od oa ob s D A B e
    | 26 => exact mapStepN.m26.launchIn64_eq od oa ob s D A B e
    | 27 => exact mapStepN.m27.launchIn64_eq od oa ob s D A B e
    | 28 => exact mapStepN.m28.launchIn64_eq od oa ob s D A B e
    | 29 => exact mapStepN.m29.launchIn64_eq od oa ob s D A B e
    | 30 => exact mapStepN.m30.launchIn64_eq od oa ob s D A B e
    | 31 => exact mapStepN.m31.launchIn64_eq od oa ob s D A B e
    | 32 => exact mapStepN.m32.launchIn64_eq od oa ob s D A B e
    | 33 => exact mapStepN.m33.launchIn64_eq od oa ob s D A B e
    | 34 => exact mapStepN.m34.launchIn64_eq od oa ob s D A B e
    | 35 => exact mapStepN.m35.launchIn64_eq od oa ob s D A B e
    | 36 => exact mapStepN.m36.launchIn64_eq od oa ob s D A B e
    | 37 => exact mapStepN.m37.launchIn64_eq od oa ob s D A B e
    | 38 => exact mapStepN.m38.launchIn64_eq od oa ob s D A B e
    | 39 => exact mapStepN.m39.launchIn64_eq od oa ob s D A B e
    | 40 => exact mapStepN.m40.launchIn64_eq od oa ob s D A B e
    | 41 => exact mapStepN.m41.launchIn64_eq od oa ob s D A B e
    | 42 => exact mapStepN.m42.launchIn64_eq od oa ob s D A B e
    | 43 => exact mapStepN.m43.launchIn64_eq od oa ob s D A B e
    | 44 => exact mapStepN.m44.launchIn64_eq od oa ob s D A B e
    | 45 => exact mapStepN.m45.launchIn64_eq od oa ob s D A B e
    | 46 => exact mapStepN.m46.launchIn64_eq od oa ob s D A B e
    | 47 => exact mapStepN.m47.launchIn64_eq od oa ob s D A B e
    | 48 => exact mapStepN.m48.launchIn64_eq od oa ob s D A B e
    | 49 => exact mapStepN.m49.launchIn64_eq od oa ob s D A B e
    | 50 => exact mapStepN.m50.launchIn64_eq od oa ob s D A B e
    | 51 => exact mapStepN.m51.launchIn64_eq od oa ob s D A B e
    | 52 => exact mapStepN.m52.launchIn64_eq od oa ob s D A B e
    | 53 => exact mapStepN.m53.launchIn64_eq od oa ob s D A B e
    | 54 => exact mapStepN.m54.launchIn64_eq od oa ob s D A B e
    | 55 => exact mapStepN.m55.launchIn64_eq od oa ob s D A B e
    | 56 => exact mapStepN.m56.launchIn64_eq od oa ob s D A B e
    | 57 => exact mapStepN.m57.launchIn64_eq od oa ob s D A B e
    | 58 => exact mapStepN.m58.launchIn64_eq od oa ob s D A B e
    | 59 => exact mapStepN.m59.launchIn64_eq od oa ob s D A B e
    | 60 => exact mapStepN.m60.launchIn64_eq od oa ob s D A B e
    | 61 => exact mapStepN.m61.launchIn64_eq od oa ob s D A B e
    | _ + 62 => rfl

end NumLean.KernelLang.Host
