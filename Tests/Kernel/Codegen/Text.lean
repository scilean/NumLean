/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean
public meta import NumLean
public import NumLean.Kernel.Codegen.Print
public meta import NumLean.Kernel.Codegen.Print
public import Tests.Kernel.Lib.Examples.Blas
public meta import Tests.Kernel.Lib.Examples.Blas
public import Tests.Kernel.Lib.Examples.Update
public meta import Tests.Kernel.Lib.Examples.Update
public import Tests.Kernel.Lib.Examples.Gemm
public meta import Tests.Kernel.Lib.Examples.Gemm
public import Tests.Kernel.Codegen.Kernels
public meta import Tests.Kernel.Codegen.Kernels

/-!
# The text of the code generator, pinned

The text of both dialects (`Dialect.hostC`, `Dialect.openCL`) for a per-element kernel (`axpyK` and, over two
axes, `outerK`), a store kernel (`axpyS`), a reduction (`sumLanes`) and the register-blocked matrix product
(`gemmReg`) at a small size, and the argument lists of their launches (`Kernel.launchSig`). The OpenCL text of the
two kernels with shared arrays (`sumLanes`, `gemmReg`) is two kernels, `kmain` and `kmain_in`.

Changes of 2026-11-23, pinned here: the host's copy without bounds tests computes its integers by plain
signed arithmetic at the index type `P` (`ptrdiff_t`) instead of the wrap through `U`; the host body starts with
the pragmas that keep the floating-point meaning under `-ffast-math`; the OpenCL prelude defines `k_opq` (the
argument of an elementary function that reads no memory, so that the device compiler does not fold the call);
conditions decided by their literals are not printed.

A change of the printed text shows up here; whether the text *computes the semantics* is the business of
`Tests/Kernel/Codegen/HostCheck.lean`, which compiles it.
-/

namespace NumLean.Tests.KernelLang.Codegen.Text

open NumLean NumLean.KernelLang
open NumLean.Tests.KernelLang.Examples

/-! ## The arguments of a launch -/

/-- The names of the arguments of the generated code of a kernel, in order. -/
def argNames (k : Kernel) : List String := (k.launchSig).args.map (·.name)

/-- The kernels of the OpenCL text of a kernel (`Kernel.lowerDevice`) at `float` with 32-bit integers, without
the prelude: what `Kernel.toOpenCL` prints after it. -/
def deviceText (k : Kernel) : String :=
  "\n".intercalate (k.lowerDevice.map (·.printFn { d := .openCL, prec := .f32, w := .i32 }))

#guard argNames axpyK.toKernel == ["b0", "b1", "w0", "n0", "n1", "wn0", "ng", "q0", "all_in"]
#guard argNames outerK.toKernel == ["b0", "b1", "w0", "n0", "n1", "wn0", "ng", "gd0", "gd1", "all_in"]
#guard argNames axpyS.toKernel == ["b0", "b1", "w0", "n0", "n1", "wn0", "ng", "q0", "q1", "q2", "q3", "q4", "all_in"]
#guard argNames (sumLanes 1) == ["b0", "w0", "n0", "wn0", "ng", "gd0", "q0", "q1", "all_in"]
#guard argNames (gemmReg 1 2 1 1 1 2) ==
  ["b0", "b1", "w0", "n0", "n1", "wn0", "ng", "gd0", "gd1", "q0", "q1", "q2", "all_in"]

-- the grid: one loop on the host and one device dimension, or the axes the kernel reads its position on
#guard (axpyK.toKernel.launchSig.hostGrid, axpyK.toKernel.launchSig.deviceRank, axpyK.toKernel.launchSig.deviceGrid,
  axpyK.toKernel.launchSig.wgSize) == (none, 1, false, [])
#guard (outerK.toKernel.launchSig.hostGrid, outerK.toKernel.launchSig.deviceRank, outerK.toKernel.launchSig.deviceGrid,
  outerK.toKernel.launchSig.wgSize) == (some 2, 2, true, [])
#guard ((sumLanes 3).launchSig.hostGrid, (sumLanes 3).launchSig.deviceRank, (sumLanes 3).launchSig.deviceGrid,
  (sumLanes 3).launchSig.wgSize) == (none, 1, false, [8])
#guard ((gemmReg 2 4 1 1 1 2).launchSig.hostGrid, (gemmReg 2 4 1 1 1 2).launchSig.deviceRank,
  (gemmReg 2 4 1 1 1 2).launchSig.deviceGrid, (gemmReg 2 4 1 1 1 2).launchSig.wgSize) == (some 2, 2, true, [2, 4])

-- the entry points of the device text: one kernel that reads the flag, or (a kernel with shared arrays, whose
-- code has barriers) two kernels with the same arguments, chosen by the flag
#guard axpyK.toKernel.launchSig.deviceNameIn == none && axpyS.toKernel.launchSig.deviceNameIn == none &&
  outerK.toKernel.launchSig.deviceNameIn == none
#guard (axpyK.toKernel.launchSig.deviceEntry false, axpyK.toKernel.launchSig.deviceEntry true) == ("kmain", "kmain")
#guard (sumLanes 1).launchSig.deviceNameIn == some "kmain_in" &&
  (gemmReg 1 2 1 1 1 2).launchSig.deviceNameIn == some "kmain_in"
#guard ((sumLanes 1).launchSig.deviceEntry false, (sumLanes 1).launchSig.deviceEntry true) == ("kmain", "kmain_in")
#guard axpyK.toKernel.lowerDevice.map (·.name) == ["kmain"] &&
  (sumLanes 1).lowerDevice.map (·.name) == ["kmain", "kmain_in"]
-- the one kernel of a text without barriers is `Kernel.lowerSpmd`; the whole text is the prelude and the kernels
#guard axpyK.toKernel.toOpenCL .f32 .i32 == axpyK.toKernel.lowerSpmd.print .openCL .f32 .i32
#guard (sumLanes 1).toOpenCL .f32 .i32 == Dialect.openCL.prelude .f32 .i32 ++ deviceText (sumLanes 1)

-- the declarations of the arguments in a dialect; a buffer of integers by its storage
#guard axpyK.toKernel.launchSig.proto .hostC .f32 .i64 ==
  ["const float* b0", "const float* b1", "float* w0", "__INT64_TYPE__ n0", "__INT64_TYPE__ n1", "__INT64_TYPE__ wn0",
   "__INT64_TYPE__ ng", "float q0", "int all_in"]
#guard axpyK.toKernel.launchSig.proto .openCL .f32 .i64 ==
  ["__global const T* b0", "__global const T* b1", "__global T* w0", "I n0", "I n1", "I wn0", "I ng", "T q0",
   "int all_in"]

-- nothing that the lowering does not compute as the semantics does
#guard axpyK.toKernel.codegenIssues.isEmpty && axpyS.toKernel.codegenIssues.isEmpty &&
  (sumLanes 2).codegenIssues.isEmpty && (gemmReg 1 2 1 1 1 2).codegenIssues true == []

/-! ## The prelude of OpenCL C

The pragma, the type names and the helper functions that every kernel is printed after. -/

/--
info: #pragma OPENCL FP_CONTRACT OFF
typedef float T;
typedef int I;
typedef uint U;
static T k_opq(T x) { volatile T v = x; return v; }
static T k_max(T a, T b) { return isnan(b) ? b : (a < b ? b : a); }
static T k_min(T a, T b) { return isnan(b) ? b : (b < a ? b : a); }
static I k_imax(I a, I b) { return a < b ? b : a; }
static I k_imin(I a, I b) { return b < a ? b : a; }
static I k_idiv(I a, I b) { return b == 0 ? (I)0 : (b == -1 ? (I)((U)0 - (U)a) : a / b); }
static I k_imod(I a, I b) { return b == 0 ? a : (b == -1 ? (I)0 : a % b); }
static T k_load(__global const T* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (T)0; }
static T k_loadv(__global const T* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (T)0; }
static int k_ld_i32(__global const int* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (int)0; }
static int k_ldv_i32(__global const int* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (int)0; }
static long k_ld_i64(__global const long* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (long)0; }
static long k_ldv_i64(__global const long* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (long)0; }
static uint k_ld_u32(__global const uint* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (uint)0; }
static uint k_ldv_u32(__global const uint* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (uint)0; }
static ulong k_ld_u64(__global const ulong* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (ulong)0; }
static ulong k_ldv_u64(__global const ulong* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (ulong)0; }
static I k_ld_int(__global const I* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (I)0; }
static I k_ldv_int(__global const I* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (I)0; }
static T k_loadl(__local const T* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (T)0; }
static T k_loadvl(__local const T* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (T)0; }
static int k_ldl_i32(__local const int* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (int)0; }
static int k_ldvl_i32(__local const int* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (int)0; }
static long k_ldl_i64(__local const long* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (long)0; }
static long k_ldvl_i64(__local const long* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (long)0; }
static uint k_ldl_u32(__local const uint* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (uint)0; }
static uint k_ldvl_u32(__local const uint* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (uint)0; }
static ulong k_ldl_u64(__local const ulong* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (ulong)0; }
static ulong k_ldvl_u64(__local const ulong* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (ulong)0; }
static I k_ldl_int(__local const I* b, I n, I i) { return (i >= 0 && i < n) ? b[i] : (I)0; }
static I k_ldvl_int(__local const I* b, I n, I i, I dim, I c) { return (i >= 0 && i < n) ? b[i * dim + c] : (I)0; }
-/
#guard_msgs in
#eval IO.print (Dialect.openCL.prelude .f32 .i32)

/-! ## `axpyK`: a per-element kernel

On the host a plain loop, twice: without and with the bounds tests. -/

/--
info: static void kmain(const double* b0, const double* b1, double* w0, __INT64_TYPE__ n0, __INT64_TYPE__ n1, __INT64_TYPE__ wn0, __INT64_TYPE__ ng, double q0, int all_in) {
    _Pragma("float_control(precise, on)")
    _Pragma("clang fp contract(off)")
    _Pragma("clang fp reassociate(off)")
    typedef double T __attribute__((unused));
    typedef __INT64_TYPE__ I __attribute__((unused));
    typedef __UINT64_TYPE__ U __attribute__((unused));
    typedef __PTRDIFF_TYPE__ P __attribute__((unused));
    typedef __UINT32_TYPE__ uint __attribute__((unused));
    typedef __UINT64_TYPE__ ulong __attribute__((unused));
    %:if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ || __FLT_EVAL_METHOD__ != 0
    %:error "NumLean: the C of a kernel is compiled with -ffast-math or -ffinite-math-only (or with excess precision), which change what its floating-point operations compute; compile it with NumLean's flags, -mfma -ffp-contract=off, and without these"
    %:endif
    static int hk_ieee = 0;
    if (__builtin_expect(__atomic_load_n(&hk_ieee, __ATOMIC_RELAXED) == 0, 0)) {
      static const volatile double hk_d[8] = { 0x1.0000002p0, -0x1.0000004p0, __builtin_nan(""), __builtin_inf(), -0.0, 0x1p53, 0x1p-1074, 3.0 };
      static const volatile float hk_f[8] = { 0x1.001p0f, -0x1.002p0f, __builtin_nanf(""), __builtin_inff(), -0.0f, 0x1p24f, 0x1p-149f, 9.0f };
      double a = hk_d[0], c = hk_d[1], n = hk_d[2], i = hk_d[3], z = hk_d[4], b = hk_d[5], s = hk_d[6], t = hk_d[7];
      float af = hk_f[0], cf = hk_f[1], nf = hk_f[2], jf = hk_f[3], zf = hk_f[4], bf = hk_f[5], sf = hk_f[6], tf = hk_f[7];
      double p = z + 0.0; float pf = zf + 0.0f; __asm__("" : "+x"(p), "+x"(pf));
      __UINT64_TYPE__ q; __UINT32_TYPE__ qf; __builtin_memcpy(&q, &p, 8); __builtin_memcpy(&qf, &pf, 4);
      if (!(a * a + c == 0.0 && n != n && (i - i) != (i - i) && q == 0 && (1.0 + b) - b == 0.0 &&
            t / 10.0 != t * 0.1 && s + s != 0.0 && af * af + cf == 0.0f && nf != nf && (jf - jf) != (jf - jf) &&
            qf == 0 && (1.0f + bf) - bf == 0.0f && tf / 10.0f != tf * 0.1f && sf + sf != 0.0f))
        lean_internal_panic("NumLean: the C of a kernel does not compute IEEE 754 arithmetic as it is written: it was compiled with flags that change it (-ffp-contract=fast, which is GCC's default, -funsafe-math-optimizations, -fassociative-math, -freciprocal-math, -fno-signed-zeros, -fno-honor-nans) or runs with subnormals flushed to zero (a program linked with -ffast-math); compile it with NumLean's flags, -mfma -ffp-contract=off");
      __atomic_store_n(&hk_ieee, 1, __ATOMIC_RELAXED);
    }
    if (all_in != 0) {
        for (I gid = (I)0; gid < ng; gid++) {
            w0[gid] = (q0 * b0[gid]) + b1[gid];
        }
    } else {
        for (I gid = (I)0; gid < ng; gid++) {
            if (((I)0 <= gid) && (gid < wn0)) {
                w0[gid] = (q0 * ({ const I i_ = gid; (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; })) + ({ const I i_ = gid; (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; });
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print (axpyK.toKernel.toHostCFn .f64 .i64)

/-! The same with `restrict` outputs, 32-bit integers and `float`: only the head and the type names change. -/

/--
info: static void kmain(const float* b0, const float* b1, float* restrict w0, __INT32_TYPE__ n0, __INT32_TYPE__ n1, __INT32_TYPE__ wn0, __INT32_TYPE__ ng, float q0, int all_in) {
    _Pragma("float_control(precise, on)")
    _Pragma("clang fp contract(off)")
    _Pragma("clang fp reassociate(off)")
    typedef float T __attribute__((unused));
    typedef __INT32_TYPE__ I __attribute__((unused));
    typedef __UINT32_TYPE__ U __attribute__((unused));
    typedef __PTRDIFF_TYPE__ P __attribute__((unused));
    typedef __UINT32_TYPE__ uint __attribute__((unused));
    typedef __UINT64_TYPE__ ulong __attribute__((unused));
    %:if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ || __FLT_EVAL_METHOD__ != 0
    %:error "NumLean: the C of a kernel is compiled with -ffast-math or -ffinite-math-only (or with excess precision), which change what its floating-point operations compute; compile it with NumLean's flags, -mfma -ffp-contract=off, and without these"
    %:endif
    static int hk_ieee = 0;
    if (__builtin_expect(__atomic_load_n(&hk_ieee, __ATOMIC_RELAXED) == 0, 0)) {
      static const volatile double hk_d[8] = { 0x1.0000002p0, -0x1.0000004p0, __builtin_nan(""), __builtin_inf(), -0.0, 0x1p53, 0x1p-1074, 3.0 };
      static const volatile float hk_f[8] = { 0x1.001p0f, -0x1.002p0f, __builtin_nanf(""), __builtin_inff(), -0.0f, 0x1p24f, 0x1p-149f, 9.0f };
      double a = hk_d[0], c = hk_d[1], n = hk_d[2], i = hk_d[3], z = hk_d[4], b = hk_d[5], s = hk_d[6], t = hk_d[7];
      float af = hk_f[0], cf = hk_f[1], nf = hk_f[2], jf = hk_f[3], zf = hk_f[4], bf = hk_f[5], sf = hk_f[6], tf = hk_f[7];
      double p = z + 0.0; float pf = zf + 0.0f; __asm__("" : "+x"(p), "+x"(pf));
      __UINT64_TYPE__ q; __UINT32_TYPE__ qf; __builtin_memcpy(&q, &p, 8); __builtin_memcpy(&qf, &pf, 4);
      if (!(a * a + c == 0.0 && n != n && (i - i) != (i - i) && q == 0 && (1.0 + b) - b == 0.0 &&
            t / 10.0 != t * 0.1 && s + s != 0.0 && af * af + cf == 0.0f && nf != nf && (jf - jf) != (jf - jf) &&
            qf == 0 && (1.0f + bf) - bf == 0.0f && tf / 10.0f != tf * 0.1f && sf + sf != 0.0f))
        lean_internal_panic("NumLean: the C of a kernel does not compute IEEE 754 arithmetic as it is written: it was compiled with flags that change it (-ffp-contract=fast, which is GCC's default, -funsafe-math-optimizations, -fassociative-math, -freciprocal-math, -fno-signed-zeros, -fno-honor-nans) or runs with subnormals flushed to zero (a program linked with -ffast-math); compile it with NumLean's flags, -mfma -ffp-contract=off");
      __atomic_store_n(&hk_ieee, 1, __ATOMIC_RELAXED);
    }
    if (all_in != 0) {
        for (I gid = (I)0; gid < ng; gid++) {
            w0[gid] = (q0 * b0[gid]) + b1[gid];
        }
    } else {
        for (I gid = (I)0; gid < ng; gid++) {
            if (((I)0 <= gid) && (gid < wn0)) {
                w0[gid] = (q0 * ({ const I i_ = gid; (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; })) + ({ const I i_ = gid; (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; });
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print (axpyK.toKernel.toHostCFn .f32 .i32 [] true)

/-! In OpenCL C: one work item per element, the work items beyond the launch do nothing. -/

/--
info: __kernel void kmain(__global const T* b0, __global const T* b1, __global T* w0, I n0, I n1, I wn0, I ng, T q0, int all_in) {
    const I gid = (I)get_global_id(0);
    if (ng <= gid) {
        return;
    }
    if (all_in != 0) {
        w0[gid] = (q0 * b0[gid]) + b1[gid];
    } else {
        if (((I)0 <= gid) && (gid < wn0)) {
            w0[gid] = (q0 * k_load(b0, n0, gid)) + k_load(b1, n1, gid);
        }
    }
}
-/
#guard_msgs in
#eval IO.print (axpyK.toKernel.lowerSpmd.printFn { d := .openCL, prec := .f32, w := .i32 })

/-! ## `swapPairs`: an element of two scalars

Both components are loaded before the first store: the output may be the storage of the input. -/

/--
info: __kernel void kmain(__global const T* b0, __global T* w0, I n0, I wn0, I ng, int all_in) {
    const I gid = (I)get_global_id(0);
    if (ng <= gid) {
        return;
    }
    if (all_in != 0) {
        const T t0 = b0[(I)((U)(I)((U)(I)2 * (U)gid) + (U)(I)1)];
        const T t1 = b0[(I)((U)(I)((U)(I)2 * (U)gid) + (U)(I)0)];
        w0[(gid * 2) + 0] = t0;
        w0[(gid * 2) + 1] = t1;
    } else {
        if ((I)0 <= gid) {
            const T t0 = k_load(b0, n0, (I)((U)(I)((U)(I)2 * (U)gid) + (U)(I)1));
            const T t1 = k_load(b0, n0, (I)((U)(I)((U)(I)2 * (U)gid) + (U)(I)0));
            if (((I)0 <= (I)((U)(I)((U)gid * (U)(I)2) + (U)(I)0)) && ((I)((U)(I)((U)gid * (U)(I)2) + (U)(I)0) < wn0)) {
                w0[(I)((U)(I)((U)gid * (U)(I)2) + (U)(I)0)] = t0;
            }
            if (((I)0 <= (I)((U)(I)((U)gid * (U)(I)2) + (U)(I)1)) && ((I)((U)(I)((U)gid * (U)(I)2) + (U)(I)1) < wn0)) {
                w0[(I)((U)(I)((U)gid * (U)(I)2) + (U)(I)1)] = t1;
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print (deviceText swapPairs.toKernel)

/-! ## `outerK`: a launch over two axes

Nested loops on the host, a launch over two dimensions on the device. -/

/--
info: {
    _Pragma("float_control(precise, on)")
    _Pragma("clang fp contract(off)")
    _Pragma("clang fp reassociate(off)")
    typedef double T __attribute__((unused));
    typedef __INT64_TYPE__ I __attribute__((unused));
    typedef __UINT64_TYPE__ U __attribute__((unused));
    typedef __PTRDIFF_TYPE__ P __attribute__((unused));
    typedef __UINT32_TYPE__ uint __attribute__((unused));
    typedef __UINT64_TYPE__ ulong __attribute__((unused));
    %:if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ || __FLT_EVAL_METHOD__ != 0
    %:error "NumLean: the C of a kernel is compiled with -ffast-math or -ffinite-math-only (or with excess precision), which change what its floating-point operations compute; compile it with NumLean's flags, -mfma -ffp-contract=off, and without these"
    %:endif
    static int hk_ieee = 0;
    if (__builtin_expect(__atomic_load_n(&hk_ieee, __ATOMIC_RELAXED) == 0, 0)) {
      static const volatile double hk_d[8] = { 0x1.0000002p0, -0x1.0000004p0, __builtin_nan(""), __builtin_inf(), -0.0, 0x1p53, 0x1p-1074, 3.0 };
      static const volatile float hk_f[8] = { 0x1.001p0f, -0x1.002p0f, __builtin_nanf(""), __builtin_inff(), -0.0f, 0x1p24f, 0x1p-149f, 9.0f };
      double a = hk_d[0], c = hk_d[1], n = hk_d[2], i = hk_d[3], z = hk_d[4], b = hk_d[5], s = hk_d[6], t = hk_d[7];
      float af = hk_f[0], cf = hk_f[1], nf = hk_f[2], jf = hk_f[3], zf = hk_f[4], bf = hk_f[5], sf = hk_f[6], tf = hk_f[7];
      double p = z + 0.0; float pf = zf + 0.0f; __asm__("" : "+x"(p), "+x"(pf));
      __UINT64_TYPE__ q; __UINT32_TYPE__ qf; __builtin_memcpy(&q, &p, 8); __builtin_memcpy(&qf, &pf, 4);
      if (!(a * a + c == 0.0 && n != n && (i - i) != (i - i) && q == 0 && (1.0 + b) - b == 0.0 &&
            t / 10.0 != t * 0.1 && s + s != 0.0 && af * af + cf == 0.0f && nf != nf && (jf - jf) != (jf - jf) &&
            qf == 0 && (1.0f + bf) - bf == 0.0f && tf / 10.0f != tf * 0.1f && sf + sf != 0.0f))
        lean_internal_panic("NumLean: the C of a kernel does not compute IEEE 754 arithmetic as it is written: it was compiled with flags that change it (-ffp-contract=fast, which is GCC's default, -funsafe-math-optimizations, -fassociative-math, -freciprocal-math, -fno-signed-zeros, -fno-honor-nans) or runs with subnormals flushed to zero (a program linked with -ffast-math); compile it with NumLean's flags, -mfma -ffp-contract=off");
      __atomic_store_n(&hk_ieee, 1, __ATOMIC_RELAXED);
    }
    if (all_in != 0) {
        for (I g0 = (I)0; g0 < gd0; g0++) {
            for (I g1 = (I)0; g1 < gd1; g1++) {
                const I gid = (g0 * gd1) + g1;
                {
                    I v0 = g0;
                    {
                        I v1 = g1;
                        w0[gid] = b0[v0] * b1[v1];
                    }
                }
            }
        }
    } else {
        for (I g0 = (I)0; g0 < gd0; g0++) {
            for (I g1 = (I)0; g1 < gd1; g1++) {
                const I gid = (g0 * gd1) + g1;
                {
                    I v0 = g0;
                    {
                        I v1 = g1;
                        if (((I)0 <= gid) && (gid < wn0)) {
                            w0[gid] = ({ const I i_ = v0; (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; }) * ({ const I i_ = v1; (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; });
                        }
                    }
                }
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print (outerK.toKernel.toHostC .f64 .i64)

/--
info: __kernel void kmain(__global const T* b0, __global const T* b1, __global T* w0, I n0, I n1, I wn0, I ng, I gd0, I gd1, int all_in) {
    const I g0 = (I)get_global_id(1);
    const I g1 = (I)get_global_id(0);
    if ((gd0 <= g0) || (gd1 <= g1)) {
        return;
    }
    const I gid = (g0 * gd1) + g1;
    if (all_in != 0) {
        {
            I v0 = g0;
            {
                I v1 = g1;
                w0[gid] = b0[v0] * b1[v1];
            }
        }
    } else {
        {
            I v0 = g0;
            {
                I v1 = g1;
                if (((I)0 <= gid) && (gid < wn0)) {
                    w0[gid] = k_load(b0, n0, v0) * k_load(b1, n1, v1);
                }
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print (outerK.toKernel.lowerSpmd.printFn { d := .openCL, prec := .f32, w := .i32 })

/-! ## `axpyS`: a store kernel

The block for an inline `extern` (`Kernel.toHostC`): the count, the destination and the value of the one slot, the
fused multiply-add as the compiler's built-in. -/

/--
info: {
    _Pragma("float_control(precise, on)")
    _Pragma("clang fp contract(off)")
    _Pragma("clang fp reassociate(off)")
    typedef float T __attribute__((unused));
    typedef __INT32_TYPE__ I __attribute__((unused));
    typedef __UINT32_TYPE__ U __attribute__((unused));
    typedef __PTRDIFF_TYPE__ P __attribute__((unused));
    typedef __UINT32_TYPE__ uint __attribute__((unused));
    typedef __UINT64_TYPE__ ulong __attribute__((unused));
    %:if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ || __FLT_EVAL_METHOD__ != 0
    %:error "NumLean: the C of a kernel is compiled with -ffast-math or -ffinite-math-only (or with excess precision), which change what its floating-point operations compute; compile it with NumLean's flags, -mfma -ffp-contract=off, and without these"
    %:endif
    static int hk_ieee = 0;
    if (__builtin_expect(__atomic_load_n(&hk_ieee, __ATOMIC_RELAXED) == 0, 0)) {
      static const volatile double hk_d[8] = { 0x1.0000002p0, -0x1.0000004p0, __builtin_nan(""), __builtin_inf(), -0.0, 0x1p53, 0x1p-1074, 3.0 };
      static const volatile float hk_f[8] = { 0x1.001p0f, -0x1.002p0f, __builtin_nanf(""), __builtin_inff(), -0.0f, 0x1p24f, 0x1p-149f, 9.0f };
      double a = hk_d[0], c = hk_d[1], n = hk_d[2], i = hk_d[3], z = hk_d[4], b = hk_d[5], s = hk_d[6], t = hk_d[7];
      float af = hk_f[0], cf = hk_f[1], nf = hk_f[2], jf = hk_f[3], zf = hk_f[4], bf = hk_f[5], sf = hk_f[6], tf = hk_f[7];
      double p = z + 0.0; float pf = zf + 0.0f; __asm__("" : "+x"(p), "+x"(pf));
      __UINT64_TYPE__ q; __UINT32_TYPE__ qf; __builtin_memcpy(&q, &p, 8); __builtin_memcpy(&qf, &pf, 4);
      if (!(a * a + c == 0.0 && n != n && (i - i) != (i - i) && q == 0 && (1.0 + b) - b == 0.0 &&
            t / 10.0 != t * 0.1 && s + s != 0.0 && af * af + cf == 0.0f && nf != nf && (jf - jf) != (jf - jf) &&
            qf == 0 && (1.0f + bf) - bf == 0.0f && tf / 10.0f != tf * 0.1f && sf + sf != 0.0f))
        lean_internal_panic("NumLean: the C of a kernel does not compute IEEE 754 arithmetic as it is written: it was compiled with flags that change it (-ffp-contract=fast, which is GCC's default, -funsafe-math-optimizations, -fassociative-math, -freciprocal-math, -fno-signed-zeros, -fno-honor-nans) or runs with subnormals flushed to zero (a program linked with -ffast-math); compile it with NumLean's flags, -mfma -ffp-contract=off");
      __atomic_store_n(&hk_ieee, 1, __ATOMIC_RELAXED);
    }
    if (all_in != 0) {
        for (I gid = (I)0; gid < ng; gid++) {
            {
                I v0 = (I)0;
                v0 = (I)1;
                {
                    const I lo1 = (I)0;
                    const I hi1 = v0;
                    for (I c1 = lo1; c1 < hi1; c1++) {
                        I v1 = c1;
                        {
                            I v2 = (I)0;
                            v2 = (P)q3 + ((P)gid * (P)q4);
                            {
                                T v3 = 0x0p+0f;
                                v3 = __builtin_fmaf(q0, b1[(P)q1 + ((P)gid * (P)q2)], b0[v2]);
                                w0[v2] = v3;
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (I gid = (I)0; gid < ng; gid++) {
            {
                I v0 = (I)0;
                v0 = (I)1;
                {
                    const I lo1 = (I)0;
                    const I hi1 = v0;
                    for (I c1 = lo1; c1 < hi1; c1++) {
                        I v1 = c1;
                        {
                            I v2 = (I)0;
                            v2 = (I)((U)q3 + (U)(I)((U)gid * (U)q4));
                            {
                                T v3 = 0x0p+0f;
                                v3 = __builtin_fmaf(q0, ({ const I i_ = (I)((U)q1 + (U)(I)((U)gid * (U)q2)); (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; }), ({ const I i_ = v2; (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; }));
                                if (((I)0 <= v2) && (v2 < wn0)) {
                                    w0[v2] = v3;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print (axpyS.toKernel.toHostC .f32 .i32)

/--
info: __kernel void kmain(__global const T* b0, __global const T* b1, __global T* w0, I n0, I n1, I wn0, I ng, T q0, I q1, I q2, I q3, I q4, int all_in) {
    const I gid = (I)get_global_id(0);
    if (ng <= gid) {
        return;
    }
    if (all_in != 0) {
        {
            I v0 = (I)0;
            v0 = (I)1;
            {
                const I lo1 = (I)0;
                const I hi1 = v0;
                for (I c1 = lo1; c1 < hi1; c1++) {
                    I v1 = c1;
                    {
                        I v2 = (I)0;
                        v2 = (I)((U)q3 + (U)(I)((U)gid * (U)q4));
                        {
                            T v3 = 0x0p+0f;
                            v3 = fma(q0, b1[(I)((U)q1 + (U)(I)((U)gid * (U)q2))], b0[v2]);
                            w0[v2] = v3;
                        }
                    }
                }
            }
        }
    } else {
        {
            I v0 = (I)0;
            v0 = (I)1;
            {
                const I lo1 = (I)0;
                const I hi1 = v0;
                for (I c1 = lo1; c1 < hi1; c1++) {
                    I v1 = c1;
                    {
                        I v2 = (I)0;
                        v2 = (I)((U)q3 + (U)(I)((U)gid * (U)q4));
                        {
                            T v3 = 0x0p+0f;
                            v3 = fma(q0, k_load(b1, n1, (I)((U)q1 + (U)(I)((U)gid * (U)q2))), k_load(b0, n0, v2));
                            if (((I)0 <= v2) && (v2 < wn0)) {
                                w0[v2] = v3;
                            }
                        }
                    }
                }
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print (axpyS.toKernel.lowerSpmd.printFn { d := .openCL, prec := .f32, w := .i32 })

/-! ## `sumLanes 1`: a reduction

On the host: a loop over the groups; the shared array is a local array, the private variables are arrays indexed
by the work item `p`, and every step is a loop over the work items. -/

/--
info: static void kmain(const double* b0, double* w0, __INT64_TYPE__ n0, __INT64_TYPE__ wn0, __INT64_TYPE__ ng, __INT64_TYPE__ gd0, __INT64_TYPE__ q0, __INT64_TYPE__ q1, int all_in) {
    _Pragma("float_control(precise, on)")
    _Pragma("clang fp contract(off)")
    _Pragma("clang fp reassociate(off)")
    typedef double T __attribute__((unused));
    typedef __INT64_TYPE__ I __attribute__((unused));
    typedef __UINT64_TYPE__ U __attribute__((unused));
    typedef __PTRDIFF_TYPE__ P __attribute__((unused));
    typedef __UINT32_TYPE__ uint __attribute__((unused));
    typedef __UINT64_TYPE__ ulong __attribute__((unused));
    %:if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ || __FLT_EVAL_METHOD__ != 0
    %:error "NumLean: the C of a kernel is compiled with -ffast-math or -ffinite-math-only (or with excess precision), which change what its floating-point operations compute; compile it with NumLean's flags, -mfma -ffp-contract=off, and without these"
    %:endif
    static int hk_ieee = 0;
    if (__builtin_expect(__atomic_load_n(&hk_ieee, __ATOMIC_RELAXED) == 0, 0)) {
      static const volatile double hk_d[8] = { 0x1.0000002p0, -0x1.0000004p0, __builtin_nan(""), __builtin_inf(), -0.0, 0x1p53, 0x1p-1074, 3.0 };
      static const volatile float hk_f[8] = { 0x1.001p0f, -0x1.002p0f, __builtin_nanf(""), __builtin_inff(), -0.0f, 0x1p24f, 0x1p-149f, 9.0f };
      double a = hk_d[0], c = hk_d[1], n = hk_d[2], i = hk_d[3], z = hk_d[4], b = hk_d[5], s = hk_d[6], t = hk_d[7];
      float af = hk_f[0], cf = hk_f[1], nf = hk_f[2], jf = hk_f[3], zf = hk_f[4], bf = hk_f[5], sf = hk_f[6], tf = hk_f[7];
      double p = z + 0.0; float pf = zf + 0.0f; __asm__("" : "+x"(p), "+x"(pf));
      __UINT64_TYPE__ q; __UINT32_TYPE__ qf; __builtin_memcpy(&q, &p, 8); __builtin_memcpy(&qf, &pf, 4);
      if (!(a * a + c == 0.0 && n != n && (i - i) != (i - i) && q == 0 && (1.0 + b) - b == 0.0 &&
            t / 10.0 != t * 0.1 && s + s != 0.0 && af * af + cf == 0.0f && nf != nf && (jf - jf) != (jf - jf) &&
            qf == 0 && (1.0f + bf) - bf == 0.0f && tf / 10.0f != tf * 0.1f && sf + sf != 0.0f))
        lean_internal_panic("NumLean: the C of a kernel does not compute IEEE 754 arithmetic as it is written: it was compiled with flags that change it (-ffp-contract=fast, which is GCC's default, -funsafe-math-optimizations, -fassociative-math, -freciprocal-math, -fno-signed-zeros, -fno-honor-nans) or runs with subnormals flushed to zero (a program linked with -ffast-math); compile it with NumLean's flags, -mfma -ffp-contract=off");
      __atomic_store_n(&hk_ieee, 1, __ATOMIC_RELAXED);
    }
    if (all_in != 0) {
        for (I gid = (I)0; gid < ng; gid++) {
            T s0[2] = { 0 };
            I v0[2];
            for (I p = (I)0; p < (I)2; p++) {
                v0[p] = (p / (I)1) % (I)2;
            }
            {
                I v1[2];
                for (I p = (I)0; p < (I)2; p++) {
                    v1[p] = (I)0;
                }
                {
                    T v2[2];
                    for (I p = (I)0; p < (I)2; p++) {
                        v2[p] = 0x0p+0;
                    }
                    for (I p = (I)0; p < (I)2; p++) {
                        v1[p] = ((P)gid * (P)2) + (P)v0[p];
                        v2[p] = 0x0p+0;
                        {
                            const I lo3 = (I)0;
                            const I hi3 = ({ const I a_ = (((P)q0 - (P)v1[p]) + (P)q1) - (P)1; const I b_ = q1; b_ == 0 ? (I)0 : (b_ == -1 ? (I)((U)0 - (U)a_) : a_ / b_); });
                            for (I c3 = lo3; c3 < hi3; c3++) {
                                I v3 = c3;
                                v2[p] = v2[p] + b0[(P)v1[p] + ((P)v3 * (P)q1)];
                            }
                        }
                        {
                            const I t0 = v0[p];
                            s0[t0] = v2[p];
                        }
                    }
                    for (I p = (I)0; p < (I)2; p++) {
                        if (v0[p] < (I)1) {
                            v2[p] = v2[p] + s0[(P)v0[p] + (P)1];
                        }
                    }
                    for (I p = (I)0; p < (I)2; p++) {
                        if (v0[p] < (I)1) {
                            {
                                const I t1 = v0[p];
                                s0[t1] = v2[p];
                            }
                        }
                    }
                    for (I p = (I)0; p < (I)2; p++) {
                        if (v0[p] < (I)1) {
                            w0[gid] = v2[p];
                        }
                    }
                }
            }
        }
    } else {
        for (I gid = (I)0; gid < ng; gid++) {
            T s0[2] = { 0 };
            I v0[2];
            for (I p = (I)0; p < (I)2; p++) {
                v0[p] = (p / (I)1) % (I)2;
            }
            {
                I v1[2];
                for (I p = (I)0; p < (I)2; p++) {
                    v1[p] = (I)0;
                }
                {
                    T v2[2];
                    for (I p = (I)0; p < (I)2; p++) {
                        v2[p] = 0x0p+0;
                    }
                    for (I p = (I)0; p < (I)2; p++) {
                        v1[p] = (I)((U)(I)((U)gid * (U)(I)2) + (U)v0[p]);
                        v2[p] = 0x0p+0;
                        {
                            const I lo3 = (I)0;
                            const I hi3 = ({ const I a_ = (I)((U)(I)((U)(I)((U)q0 - (U)v1[p]) + (U)q1) - (U)(I)1); const I b_ = q1; b_ == 0 ? (I)0 : (b_ == -1 ? (I)((U)0 - (U)a_) : a_ / b_); });
                            for (I c3 = lo3; c3 < hi3; c3++) {
                                I v3 = c3;
                                v2[p] = v2[p] + ({ const I i_ = (I)((U)v1[p] + (U)(I)((U)v3 * (U)q1)); (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; });
                            }
                        }
                        {
                            const I t0 = v0[p];
                            if (((I)0 <= t0) && (t0 < (I)2)) {
                                s0[t0] = v2[p];
                            }
                        }
                    }
                    for (I p = (I)0; p < (I)2; p++) {
                        if (v0[p] < (I)1) {
                            v2[p] = v2[p] + ({ const I i_ = (I)((U)v0[p] + (U)(I)1); (i_ >= 0 && i_ < (I)2) ? s0[i_] : (T)0; });
                        }
                    }
                    for (I p = (I)0; p < (I)2; p++) {
                        if (v0[p] < (I)1) {
                            {
                                const I t1 = v0[p];
                                if (((I)0 <= t1) && (t1 < (I)2)) {
                                    s0[t1] = v2[p];
                                }
                            }
                        }
                    }
                    for (I p = (I)0; p < (I)2; p++) {
                        if (v0[p] < (I)1) {
                            if (((I)0 <= gid) && (gid < wn0)) {
                                w0[gid] = v2[p];
                            }
                        }
                    }
                }
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print ((sumLanes 1).toHostCFn .f64 .i64)

/-! In OpenCL C: the shared array is `__local`, zeroed by the work items in turn; a barrier where a step reads what
an earlier step stored, or stores what an earlier step read. **Two kernels**, because the code has barriers:
`kmain` with a bounds test at every load and store, and `kmain_in` without; neither reads `all_in`
(`LaunchSig.deviceEntry`). -/

/--
info: __kernel __attribute__((reqd_work_group_size(2, 1, 1))) void kmain(__global const T* b0, __global T* w0, I n0, I wn0, I ng, I gd0, I q0, I q1, int all_in) {
    const I lid = (I)min(get_local_id(0), (size_t)1);
    const I gid = (I)get_group_id(0);
    I v0 = (I)min(get_local_id(0), (size_t)1);
    __local T s0[2] __attribute__((aligned(128)));
    for (I z = lid; z < (I)2; z += 2) {
        s0[z] = (T)0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        I v1 = (I)0;
        {
            T v2 = 0x0p+0f;
            v1 = (I)((U)(I)((U)gid * (U)(I)2) + (U)v0);
            v2 = 0x0p+0f;
            {
                const I lo3 = (I)0;
                const I hi3 = k_idiv((I)((U)(I)((U)(I)((U)q0 - (U)v1) + (U)q1) - (U)(I)1), q1);
                for (I c3 = lo3; c3 < hi3; c3++) {
                    I v3 = c3;
                    v2 = v2 + k_load(b0, n0, (I)((U)v1 + (U)(I)((U)v3 * (U)q1)));
                }
            }
            if (((I)0 <= v0) && (v0 < (I)2)) {
                s0[v0] = v2;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (v0 < (I)1) {
                v2 = v2 + k_loadl(s0, (I)2, (I)((U)v0 + (U)(I)1));
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (v0 < (I)1) {
                if (((I)0 <= v0) && (v0 < (I)2)) {
                    s0[v0] = v2;
                }
            }
            if (v0 < (I)1) {
                if (((I)0 <= gid) && (gid < wn0)) {
                    w0[gid] = v2;
                }
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(2, 1, 1))) void kmain_in(__global const T* b0, __global T* w0, I n0, I wn0, I ng, I gd0, I q0, I q1, int all_in) {
    const I lid = (I)min(get_local_id(0), (size_t)1);
    const I gid = (I)get_group_id(0);
    I v0 = (I)min(get_local_id(0), (size_t)1);
    __local T s0[2] __attribute__((aligned(128)));
    for (I z = lid; z < (I)2; z += 2) {
        s0[z] = (T)0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        I v1 = (I)0;
        {
            T v2 = 0x0p+0f;
            v1 = (I)((U)(I)((U)gid * (U)(I)2) + (U)v0);
            v2 = 0x0p+0f;
            {
                const I lo3 = (I)0;
                const I hi3 = k_idiv((I)((U)(I)((U)(I)((U)q0 - (U)v1) + (U)q1) - (U)(I)1), q1);
                for (I c3 = lo3; c3 < hi3; c3++) {
                    I v3 = c3;
                    v2 = v2 + b0[(I)((U)v1 + (U)(I)((U)v3 * (U)q1))];
                }
            }
            s0[v0] = v2;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (v0 < (I)1) {
                v2 = v2 + s0[(I)((U)v0 + (U)(I)1)];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (v0 < (I)1) {
                s0[v0] = v2;
            }
            if (v0 < (I)1) {
                w0[gid] = v2;
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print (deviceText (sumLanes 1))

/-! ## `gemmReg 1 2 1 1 1 2`: the register-blocked product, two work items, vectors of two

On the host: nested loops over the grid of groups; vector loads are scalar loads. -/

/--
info: {
    _Pragma("float_control(precise, on)")
    _Pragma("clang fp contract(off)")
    _Pragma("clang fp reassociate(off)")
    typedef double T __attribute__((unused));
    typedef __INT64_TYPE__ I __attribute__((unused));
    typedef __UINT64_TYPE__ U __attribute__((unused));
    typedef __PTRDIFF_TYPE__ P __attribute__((unused));
    typedef __UINT32_TYPE__ uint __attribute__((unused));
    typedef __UINT64_TYPE__ ulong __attribute__((unused));
    %:if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ || __FLT_EVAL_METHOD__ != 0
    %:error "NumLean: the C of a kernel is compiled with -ffast-math or -ffinite-math-only (or with excess precision), which change what its floating-point operations compute; compile it with NumLean's flags, -mfma -ffp-contract=off, and without these"
    %:endif
    static int hk_ieee = 0;
    if (__builtin_expect(__atomic_load_n(&hk_ieee, __ATOMIC_RELAXED) == 0, 0)) {
      static const volatile double hk_d[8] = { 0x1.0000002p0, -0x1.0000004p0, __builtin_nan(""), __builtin_inf(), -0.0, 0x1p53, 0x1p-1074, 3.0 };
      static const volatile float hk_f[8] = { 0x1.001p0f, -0x1.002p0f, __builtin_nanf(""), __builtin_inff(), -0.0f, 0x1p24f, 0x1p-149f, 9.0f };
      double a = hk_d[0], c = hk_d[1], n = hk_d[2], i = hk_d[3], z = hk_d[4], b = hk_d[5], s = hk_d[6], t = hk_d[7];
      float af = hk_f[0], cf = hk_f[1], nf = hk_f[2], jf = hk_f[3], zf = hk_f[4], bf = hk_f[5], sf = hk_f[6], tf = hk_f[7];
      double p = z + 0.0; float pf = zf + 0.0f; __asm__("" : "+x"(p), "+x"(pf));
      __UINT64_TYPE__ q; __UINT32_TYPE__ qf; __builtin_memcpy(&q, &p, 8); __builtin_memcpy(&qf, &pf, 4);
      if (!(a * a + c == 0.0 && n != n && (i - i) != (i - i) && q == 0 && (1.0 + b) - b == 0.0 &&
            t / 10.0 != t * 0.1 && s + s != 0.0 && af * af + cf == 0.0f && nf != nf && (jf - jf) != (jf - jf) &&
            qf == 0 && (1.0f + bf) - bf == 0.0f && tf / 10.0f != tf * 0.1f && sf + sf != 0.0f))
        lean_internal_panic("NumLean: the C of a kernel does not compute IEEE 754 arithmetic as it is written: it was compiled with flags that change it (-ffp-contract=fast, which is GCC's default, -funsafe-math-optimizations, -fassociative-math, -freciprocal-math, -fno-signed-zeros, -fno-honor-nans) or runs with subnormals flushed to zero (a program linked with -ffast-math); compile it with NumLean's flags, -mfma -ffp-contract=off");
      __atomic_store_n(&hk_ieee, 1, __ATOMIC_RELAXED);
    }
    if (all_in != 0) {
        for (I g0 = (I)0; g0 < gd0; g0++) {
            for (I g1 = (I)0; g1 < gd1; g1++) {
                const I gid = (g0 * gd1) + g1;
                T s0[4] = { 0 };
                T s1[8] = { 0 };
                I v0[2];
                for (I p = (I)0; p < (I)2; p++) {
                    v0[p] = (p / (I)1) % (I)2;
                }
                I v1[2];
                for (I p = (I)0; p < (I)2; p++) {
                    v1[p] = (p / (I)2) % (I)1;
                }
                {
                    I v2[2];
                    for (I p = (I)0; p < (I)2; p++) {
                        v2[p] = (I)0;
                    }
                    {
                        I v3[2];
                        for (I p = (I)0; p < (I)2; p++) {
                            v3[p] = (I)0;
                        }
                        {
                            T v4[2][4];
                            for (I p = (I)0; p < (I)2; p++) {
                                v4[p][0] = 0x0p+0;
                                v4[p][1] = 0x0p+0;
                                v4[p][2] = 0x0p+0;
                                v4[p][3] = 0x0p+0;
                            }
                            for (I p = (I)0; p < (I)2; p++) {
                                v2[p] = (P)g0 * (P)2;
                                v3[p] = (P)g1 * (P)4;
                                {
                                    v4[p][0] = 0x0p+0;
                                    v4[p][1] = 0x0p+0;
                                    v4[p][2] = 0x0p+0;
                                    v4[p][3] = 0x0p+0;
                                }
                            }
                            {
                                const I ulo0 = (I)0;
                                const I uhi0 = (((P)q2 + (P)2) - (P)1) / (I)2;
                                for (I u0 = ulo0; u0 < uhi0; u0++) {
                                    for (I p = (I)0; p < (I)2; p++) {
                                        {
                                            I v5 = (P)p + (P)0;
                                            if (v5 < (I)2) {
                                                {
                                                    I v6 = v5 / (I)1;
                                                    {
                                                        I v7 = ((P)u0 * (P)2) + ((P)(v5 % (I)1) * (P)2);
                                                        {
                                                            const _Bool t0 = ((P)v2[p] + (P)v6) < q0;
                                                            const _Bool t1 = ((P)v7 + (P)1) < q2;
                                                            const _Bool t2 = (q2 % (I)2) == (I)0;
                                                            const _Bool t3 = t1 && t2;
                                                            const _Bool t4 = t0 && t3;
                                                            const P t5 = ((P)v2[p] + (P)v6) * (P)(q2 / (I)2);
                                                            const P t6 = t5 + (P)(v7 / (I)2);
                                                            const I t7 = (I)2 * t6;
                                                            const P t8 = ((P)v2[p] + (P)v6) * (P)q2;
                                                            T v8[2] = { t4 ? b0[t7 + 0] : ((t0 && (((P)v7 + (P)0) < q2)) ? b0[t8 + ((P)v7 + (P)0)] : 0x0p+0), t4 ? b0[t7 + 1] : ((t0 && t1) ? b0[t8 + ((P)v7 + (P)1)] : 0x0p+0) };
                                                            {
                                                                const P t9 = ((((P)(v5 % (I)1) * (P)2) + (P)0) * (P)2) + (P)v6;
                                                                s0[t9] = v8[0];
                                                            }
                                                            {
                                                                const P t10 = ((((P)(v5 % (I)1) * (P)2) + (P)1) * (P)2) + (P)v6;
                                                                s0[t10] = v8[1];
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        {
                                            I v5 = (P)p + (P)0;
                                            if (v5 < (I)4) {
                                                {
                                                    I v6 = ((P)u0 * (P)2) + (P)(v5 / (I)2);
                                                    {
                                                        I v7 = (P)v3[p] + ((P)(v5 % (I)2) * (P)2);
                                                        {
                                                            const _Bool t11 = ((P)v7 + (P)1) < q1;
                                                            const _Bool t12 = (q1 % (I)2) == (I)0;
                                                            const _Bool t13 = t11 && t12;
                                                            const _Bool t14 = (v6 < q2) && t13;
                                                            const P t15 = (P)v6 * (P)(q1 / (I)2);
                                                            const P t16 = t15 + (P)(v7 / (I)2);
                                                            const I t17 = (I)2 * t16;
                                                            T v8[2] = { t14 ? b1[t17 + 0] : (((v6 < q2) && (((P)v7 + (P)0) < q1)) ? b1[((P)v6 * (P)q1) + ((P)v7 + (P)0)] : 0x0p+0), t14 ? b1[t17 + 1] : (((v6 < q2) && t11) ? b1[((P)v6 * (P)q1) + ((P)v7 + (P)1)] : 0x0p+0) };
                                                            {
                                                                const P t18 = ((P)v5 * (P)2) + (P)0;
                                                                s1[t18] = v8[0];
                                                            }
                                                            {
                                                                const P t19 = ((P)v5 * (P)2) + (P)1;
                                                                s1[t19] = v8[1];
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        {
                                            I v5 = (P)p + (P)2;
                                            if (v5 < (I)4) {
                                                {
                                                    I v6 = ((P)u0 * (P)2) + (P)(v5 / (I)2);
                                                    {
                                                        I v7 = (P)v3[p] + ((P)(v5 % (I)2) * (P)2);
                                                        {
                                                            const _Bool t20 = ((P)v7 + (P)1) < q1;
                                                            const _Bool t21 = (q1 % (I)2) == (I)0;
                                                            const _Bool t22 = t20 && t21;
                                                            const _Bool t23 = (v6 < q2) && t22;
                                                            const P t24 = (P)v6 * (P)(q1 / (I)2);
                                                            const P t25 = t24 + (P)(v7 / (I)2);
                                                            const I t26 = (I)2 * t25;
                                                            T v8[2] = { t23 ? b1[t26 + 0] : (((v6 < q2) && (((P)v7 + (P)0) < q1)) ? b1[((P)v6 * (P)q1) + ((P)v7 + (P)0)] : 0x0p+0), t23 ? b1[t26 + 1] : (((v6 < q2) && t20) ? b1[((P)v6 * (P)q1) + ((P)v7 + (P)1)] : 0x0p+0) };
                                                            {
                                                                const P t27 = ((P)v5 * (P)2) + (P)0;
                                                                s1[t27] = v8[0];
                                                            }
                                                            {
                                                                const P t28 = ((P)v5 * (P)2) + (P)1;
                                                                s1[t28] = v8[1];
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    for (I p = (I)0; p < (I)2; p++) {
                                        if ((I)2 <= ((P)q2 - ((P)u0 * (P)2))) {
                                            {
                                                const P t29 = ((P)0 + (P)v1[p]) + (P)0;
                                                const I t30 = (I)2 * t29;
                                                T v5[2] = { s0[t30 + 0], s0[t30 + 1] };
                                                {
                                                    const P t31 = ((P)0 + (P)v0[p]) + (P)0;
                                                    const I t32 = (I)2 * t31;
                                                    T v6[2] = { s1[t32 + 0], s1[t32 + 1] };
                                                    {
                                                        v4[p][0] = __builtin_fma(v5[0], v6[0], v4[p][0]);
                                                        v4[p][1] = __builtin_fma(v5[0], v6[1], v4[p][1]);
                                                        v4[p][2] = __builtin_fma(v5[1], v6[0], v4[p][2]);
                                                        v4[p][3] = __builtin_fma(v5[1], v6[1], v4[p][3]);
                                                    }
                                                }
                                            }
                                            {
                                                const P t33 = ((P)1 + (P)v1[p]) + (P)0;
                                                const I t34 = (I)2 * t33;
                                                T v5[2] = { s0[t34 + 0], s0[t34 + 1] };
                                                {
                                                    const P t35 = ((P)2 + (P)v0[p]) + (P)0;
                                                    const I t36 = (I)2 * t35;
                                                    T v6[2] = { s1[t36 + 0], s1[t36 + 1] };
                                                    {
                                                        v4[p][0] = __builtin_fma(v5[0], v6[0], v4[p][0]);
                                                        v4[p][1] = __builtin_fma(v5[0], v6[1], v4[p][1]);
                                                        v4[p][2] = __builtin_fma(v5[1], v6[0], v4[p][2]);
                                                        v4[p][3] = __builtin_fma(v5[1], v6[1], v4[p][3]);
                                                    }
                                                }
                                            }
                                        } else {
                                            {
                                                const I lo5 = (I)0;
                                                const I hi5 = (P)q2 - ((P)u0 * (P)2);
                                                for (I c5 = lo5; c5 < hi5; c5++) {
                                                    I v5 = c5;
                                                    {
                                                        const P t37 = ((P)v5 * (P)2) + ((P)v1[p] * (P)2);
                                                        T v6[2] = { s0[t37 + (P)0], s0[t37 + (P)1] };
                                                        {
                                                            const P t38 = ((P)v5 * (P)4) + ((P)v0[p] * (P)2);
                                                            T v7[2] = { s1[t38 + (P)0], s1[t38 + (P)1] };
                                                            {
                                                                v4[p][0] = __builtin_fma(v6[0], v7[0], v4[p][0]);
                                                                v4[p][1] = __builtin_fma(v6[0], v7[1], v4[p][1]);
                                                                v4[p][2] = __builtin_fma(v6[1], v7[0], v4[p][2]);
                                                                v4[p][3] = __builtin_fma(v6[1], v7[1], v4[p][3]);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for (I p = (I)0; p < (I)2; p++) {
                                if (((((P)v2[p] + ((P)v1[p] * (P)2)) + (P)0) < q0) && ((((P)v3[p] + ((P)v0[p] * (P)2)) + (P)0) < q1)) {
                                    {
                                        const P t39 = ((((P)v2[p] + ((P)v1[p] * (P)2)) + (P)0) * (P)q1) + (((P)v3[p] + ((P)v0[p] * (P)2)) + (P)0);
                                        w0[t39] = v4[p][0];
                                    }
                                }
                                if (((((P)v2[p] + ((P)v1[p] * (P)2)) + (P)0) < q0) && ((((P)v3[p] + ((P)v0[p] * (P)2)) + (P)1) < q1)) {
                                    {
                                        const P t40 = ((((P)v2[p] + ((P)v1[p] * (P)2)) + (P)0) * (P)q1) + (((P)v3[p] + ((P)v0[p] * (P)2)) + (P)1);
                                        w0[t40] = v4[p][1];
                                    }
                                }
                                if (((((P)v2[p] + ((P)v1[p] * (P)2)) + (P)1) < q0) && ((((P)v3[p] + ((P)v0[p] * (P)2)) + (P)0) < q1)) {
                                    {
                                        const P t41 = ((((P)v2[p] + ((P)v1[p] * (P)2)) + (P)1) * (P)q1) + (((P)v3[p] + ((P)v0[p] * (P)2)) + (P)0);
                                        w0[t41] = v4[p][2];
                                    }
                                }
                                if (((((P)v2[p] + ((P)v1[p] * (P)2)) + (P)1) < q0) && ((((P)v3[p] + ((P)v0[p] * (P)2)) + (P)1) < q1)) {
                                    {
                                        const P t42 = ((((P)v2[p] + ((P)v1[p] * (P)2)) + (P)1) * (P)q1) + (((P)v3[p] + ((P)v0[p] * (P)2)) + (P)1);
                                        w0[t42] = v4[p][3];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (I g0 = (I)0; g0 < gd0; g0++) {
            for (I g1 = (I)0; g1 < gd1; g1++) {
                const I gid = (g0 * gd1) + g1;
                T s0[4] = { 0 };
                T s1[8] = { 0 };
                I v0[2];
                for (I p = (I)0; p < (I)2; p++) {
                    v0[p] = (p / (I)1) % (I)2;
                }
                I v1[2];
                for (I p = (I)0; p < (I)2; p++) {
                    v1[p] = (p / (I)2) % (I)1;
                }
                {
                    I v2[2];
                    for (I p = (I)0; p < (I)2; p++) {
                        v2[p] = (I)0;
                    }
                    {
                        I v3[2];
                        for (I p = (I)0; p < (I)2; p++) {
                            v3[p] = (I)0;
                        }
                        {
                            T v4[2][4];
                            for (I p = (I)0; p < (I)2; p++) {
                                v4[p][0] = 0x0p+0;
                                v4[p][1] = 0x0p+0;
                                v4[p][2] = 0x0p+0;
                                v4[p][3] = 0x0p+0;
                            }
                            for (I p = (I)0; p < (I)2; p++) {
                                v2[p] = (I)((U)g0 * (U)(I)2);
                                v3[p] = (I)((U)g1 * (U)(I)4);
                                {
                                    v4[p][0] = 0x0p+0;
                                    v4[p][1] = 0x0p+0;
                                    v4[p][2] = 0x0p+0;
                                    v4[p][3] = 0x0p+0;
                                }
                            }
                            {
                                const I ulo0 = (I)0;
                                const I uhi0 = (I)((U)(I)((U)q2 + (U)(I)2) - (U)(I)1) / (I)2;
                                for (I u0 = ulo0; u0 < uhi0; u0++) {
                                    for (I p = (I)0; p < (I)2; p++) {
                                        {
                                            I v5 = (I)((U)p + (U)(I)0);
                                            if (v5 < (I)2) {
                                                {
                                                    I v6 = v5 / (I)1;
                                                    {
                                                        I v7 = (I)((U)(I)((U)u0 * (U)(I)2) + (U)(I)((U)(v5 % (I)1) * (U)(I)2));
                                                        {
                                                            const _Bool t0 = (I)((U)v2[p] + (U)v6) < q0;
                                                            const _Bool t1 = (I)((U)v7 + (U)(I)1) < q2;
                                                            const _Bool t2 = (q2 % (I)2) == (I)0;
                                                            const _Bool t3 = t1 && t2;
                                                            const _Bool t4 = t0 && t3;
                                                            const I t5 = (I)((U)(I)((U)v2[p] + (U)v6) * (U)(q2 / (I)2));
                                                            const I t6 = (I)((U)t5 + (U)(v7 / (I)2));
                                                            const I t7 = (I)((U)(I)2 * (U)t6);
                                                            const I t8 = (I)((U)(I)((U)v2[p] + (U)v6) * (U)q2);
                                                            T v8[2] = { t4 ? ({ const I i_ = (I)((U)t7 + (U)(I)0); (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; }) : ((t0 && ((I)((U)v7 + (U)(I)0) < q2)) ? ({ const I i_ = (I)((U)t8 + (U)(I)((U)v7 + (U)(I)0)); (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; }) : 0x0p+0), t4 ? ({ const I i_ = (I)((U)t7 + (U)(I)1); (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; }) : ((t0 && t1) ? ({ const I i_ = (I)((U)t8 + (U)(I)((U)v7 + (U)(I)1)); (i_ >= 0 && i_ < n0) ? b0[i_] : (T)0; }) : 0x0p+0) };
                                                            {
                                                                const I t9 = (I)((U)(I)((U)(I)((U)(I)((U)(v5 % (I)1) * (U)(I)2) + (U)(I)0) * (U)(I)2) + (U)v6);
                                                                if (((I)0 <= t9) && (t9 < (I)4)) {
                                                                    s0[t9] = v8[0];
                                                                }
                                                            }
                                                            {
                                                                const I t10 = (I)((U)(I)((U)(I)((U)(I)((U)(v5 % (I)1) * (U)(I)2) + (U)(I)1) * (U)(I)2) + (U)v6);
                                                                if (((I)0 <= t10) && (t10 < (I)4)) {
                                                                    s0[t10] = v8[1];
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        {
                                            I v5 = (I)((U)p + (U)(I)0);
                                            if (v5 < (I)4) {
                                                {
                                                    I v6 = (I)((U)(I)((U)u0 * (U)(I)2) + (U)(v5 / (I)2));
                                                    {
                                                        I v7 = (I)((U)v3[p] + (U)(I)((U)(v5 % (I)2) * (U)(I)2));
                                                        {
                                                            const _Bool t11 = (I)((U)v7 + (U)(I)1) < q1;
                                                            const _Bool t12 = (q1 % (I)2) == (I)0;
                                                            const _Bool t13 = t11 && t12;
                                                            const _Bool t14 = (v6 < q2) && t13;
                                                            const I t15 = (I)((U)v6 * (U)(q1 / (I)2));
                                                            const I t16 = (I)((U)t15 + (U)(v7 / (I)2));
                                                            const I t17 = (I)((U)(I)2 * (U)t16);
                                                            T v8[2] = { t14 ? ({ const I i_ = (I)((U)t17 + (U)(I)0); (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; }) : (((v6 < q2) && ((I)((U)v7 + (U)(I)0) < q1)) ? ({ const I i_ = (I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)0)); (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; }) : 0x0p+0), t14 ? ({ const I i_ = (I)((U)t17 + (U)(I)1); (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; }) : (((v6 < q2) && t11) ? ({ const I i_ = (I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)1)); (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; }) : 0x0p+0) };
                                                            {
                                                                const I t18 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)0);
                                                                if (((I)0 <= t18) && (t18 < (I)8)) {
                                                                    s1[t18] = v8[0];
                                                                }
                                                            }
                                                            {
                                                                const I t19 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)1);
                                                                if (((I)0 <= t19) && (t19 < (I)8)) {
                                                                    s1[t19] = v8[1];
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        {
                                            I v5 = (I)((U)p + (U)(I)2);
                                            if (v5 < (I)4) {
                                                {
                                                    I v6 = (I)((U)(I)((U)u0 * (U)(I)2) + (U)(v5 / (I)2));
                                                    {
                                                        I v7 = (I)((U)v3[p] + (U)(I)((U)(v5 % (I)2) * (U)(I)2));
                                                        {
                                                            const _Bool t20 = (I)((U)v7 + (U)(I)1) < q1;
                                                            const _Bool t21 = (q1 % (I)2) == (I)0;
                                                            const _Bool t22 = t20 && t21;
                                                            const _Bool t23 = (v6 < q2) && t22;
                                                            const I t24 = (I)((U)v6 * (U)(q1 / (I)2));
                                                            const I t25 = (I)((U)t24 + (U)(v7 / (I)2));
                                                            const I t26 = (I)((U)(I)2 * (U)t25);
                                                            T v8[2] = { t23 ? ({ const I i_ = (I)((U)t26 + (U)(I)0); (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; }) : (((v6 < q2) && ((I)((U)v7 + (U)(I)0) < q1)) ? ({ const I i_ = (I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)0)); (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; }) : 0x0p+0), t23 ? ({ const I i_ = (I)((U)t26 + (U)(I)1); (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; }) : (((v6 < q2) && t20) ? ({ const I i_ = (I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)1)); (i_ >= 0 && i_ < n1) ? b1[i_] : (T)0; }) : 0x0p+0) };
                                                            {
                                                                const I t27 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)0);
                                                                if (((I)0 <= t27) && (t27 < (I)8)) {
                                                                    s1[t27] = v8[0];
                                                                }
                                                            }
                                                            {
                                                                const I t28 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)1);
                                                                if (((I)0 <= t28) && (t28 < (I)8)) {
                                                                    s1[t28] = v8[1];
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    for (I p = (I)0; p < (I)2; p++) {
                                        if ((I)2 <= (I)((U)q2 - (U)(I)((U)u0 * (U)(I)2))) {
                                            {
                                                const I t29 = (I)((U)(I)((U)(I)0 + (U)v1[p]) + (U)(I)0);
                                                const I t30 = (I)((U)(I)2 * (U)t29);
                                                T v5[2] = { ({ const I i_ = (I)((U)t30 + (U)(I)0); (i_ >= 0 && i_ < (I)4) ? s0[i_] : (T)0; }), ({ const I i_ = (I)((U)t30 + (U)(I)1); (i_ >= 0 && i_ < (I)4) ? s0[i_] : (T)0; }) };
                                                {
                                                    const I t31 = (I)((U)(I)((U)(I)0 + (U)v0[p]) + (U)(I)0);
                                                    const I t32 = (I)((U)(I)2 * (U)t31);
                                                    T v6[2] = { ({ const I i_ = (I)((U)t32 + (U)(I)0); (i_ >= 0 && i_ < (I)8) ? s1[i_] : (T)0; }), ({ const I i_ = (I)((U)t32 + (U)(I)1); (i_ >= 0 && i_ < (I)8) ? s1[i_] : (T)0; }) };
                                                    {
                                                        v4[p][0] = __builtin_fma(v5[0], v6[0], v4[p][0]);
                                                        v4[p][1] = __builtin_fma(v5[0], v6[1], v4[p][1]);
                                                        v4[p][2] = __builtin_fma(v5[1], v6[0], v4[p][2]);
                                                        v4[p][3] = __builtin_fma(v5[1], v6[1], v4[p][3]);
                                                    }
                                                }
                                            }
                                            {
                                                const I t33 = (I)((U)(I)((U)(I)1 + (U)v1[p]) + (U)(I)0);
                                                const I t34 = (I)((U)(I)2 * (U)t33);
                                                T v5[2] = { ({ const I i_ = (I)((U)t34 + (U)(I)0); (i_ >= 0 && i_ < (I)4) ? s0[i_] : (T)0; }), ({ const I i_ = (I)((U)t34 + (U)(I)1); (i_ >= 0 && i_ < (I)4) ? s0[i_] : (T)0; }) };
                                                {
                                                    const I t35 = (I)((U)(I)((U)(I)2 + (U)v0[p]) + (U)(I)0);
                                                    const I t36 = (I)((U)(I)2 * (U)t35);
                                                    T v6[2] = { ({ const I i_ = (I)((U)t36 + (U)(I)0); (i_ >= 0 && i_ < (I)8) ? s1[i_] : (T)0; }), ({ const I i_ = (I)((U)t36 + (U)(I)1); (i_ >= 0 && i_ < (I)8) ? s1[i_] : (T)0; }) };
                                                    {
                                                        v4[p][0] = __builtin_fma(v5[0], v6[0], v4[p][0]);
                                                        v4[p][1] = __builtin_fma(v5[0], v6[1], v4[p][1]);
                                                        v4[p][2] = __builtin_fma(v5[1], v6[0], v4[p][2]);
                                                        v4[p][3] = __builtin_fma(v5[1], v6[1], v4[p][3]);
                                                    }
                                                }
                                            }
                                        } else {
                                            {
                                                const I lo5 = (I)0;
                                                const I hi5 = (I)((U)q2 - (U)(I)((U)u0 * (U)(I)2));
                                                for (I c5 = lo5; c5 < hi5; c5++) {
                                                    I v5 = c5;
                                                    {
                                                        const I t37 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)((U)v1[p] * (U)(I)2));
                                                        T v6[2] = { ({ const I i_ = (I)((U)t37 + (U)(I)0); (i_ >= 0 && i_ < (I)4) ? s0[i_] : (T)0; }), ({ const I i_ = (I)((U)t37 + (U)(I)1); (i_ >= 0 && i_ < (I)4) ? s0[i_] : (T)0; }) };
                                                        {
                                                            const I t38 = (I)((U)(I)((U)v5 * (U)(I)4) + (U)(I)((U)v0[p] * (U)(I)2));
                                                            T v7[2] = { ({ const I i_ = (I)((U)t38 + (U)(I)0); (i_ >= 0 && i_ < (I)8) ? s1[i_] : (T)0; }), ({ const I i_ = (I)((U)t38 + (U)(I)1); (i_ >= 0 && i_ < (I)8) ? s1[i_] : (T)0; }) };
                                                            {
                                                                v4[p][0] = __builtin_fma(v6[0], v7[0], v4[p][0]);
                                                                v4[p][1] = __builtin_fma(v6[0], v7[1], v4[p][1]);
                                                                v4[p][2] = __builtin_fma(v6[1], v7[0], v4[p][2]);
                                                                v4[p][3] = __builtin_fma(v6[1], v7[1], v4[p][3]);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for (I p = (I)0; p < (I)2; p++) {
                                if (((I)((U)(I)((U)v2[p] + (U)(I)((U)v1[p] * (U)(I)2)) + (U)(I)0) < q0) && ((I)((U)(I)((U)v3[p] + (U)(I)((U)v0[p] * (U)(I)2)) + (U)(I)0) < q1)) {
                                    {
                                        const I t39 = (I)((U)(I)((U)(I)((U)(I)((U)v2[p] + (U)(I)((U)v1[p] * (U)(I)2)) + (U)(I)0) * (U)q1) + (U)(I)((U)(I)((U)v3[p] + (U)(I)((U)v0[p] * (U)(I)2)) + (U)(I)0));
                                        if (((I)0 <= t39) && (t39 < wn0)) {
                                            w0[t39] = v4[p][0];
                                        }
                                    }
                                }
                                if (((I)((U)(I)((U)v2[p] + (U)(I)((U)v1[p] * (U)(I)2)) + (U)(I)0) < q0) && ((I)((U)(I)((U)v3[p] + (U)(I)((U)v0[p] * (U)(I)2)) + (U)(I)1) < q1)) {
                                    {
                                        const I t40 = (I)((U)(I)((U)(I)((U)(I)((U)v2[p] + (U)(I)((U)v1[p] * (U)(I)2)) + (U)(I)0) * (U)q1) + (U)(I)((U)(I)((U)v3[p] + (U)(I)((U)v0[p] * (U)(I)2)) + (U)(I)1));
                                        if (((I)0 <= t40) && (t40 < wn0)) {
                                            w0[t40] = v4[p][1];
                                        }
                                    }
                                }
                                if (((I)((U)(I)((U)v2[p] + (U)(I)((U)v1[p] * (U)(I)2)) + (U)(I)1) < q0) && ((I)((U)(I)((U)v3[p] + (U)(I)((U)v0[p] * (U)(I)2)) + (U)(I)0) < q1)) {
                                    {
                                        const I t41 = (I)((U)(I)((U)(I)((U)(I)((U)v2[p] + (U)(I)((U)v1[p] * (U)(I)2)) + (U)(I)1) * (U)q1) + (U)(I)((U)(I)((U)v3[p] + (U)(I)((U)v0[p] * (U)(I)2)) + (U)(I)0));
                                        if (((I)0 <= t41) && (t41 < wn0)) {
                                            w0[t41] = v4[p][2];
                                        }
                                    }
                                }
                                if (((I)((U)(I)((U)v2[p] + (U)(I)((U)v1[p] * (U)(I)2)) + (U)(I)1) < q0) && ((I)((U)(I)((U)v3[p] + (U)(I)((U)v0[p] * (U)(I)2)) + (U)(I)1) < q1)) {
                                    {
                                        const I t42 = (I)((U)(I)((U)(I)((U)(I)((U)v2[p] + (U)(I)((U)v1[p] * (U)(I)2)) + (U)(I)1) * (U)q1) + (U)(I)((U)(I)((U)v3[p] + (U)(I)((U)v0[p] * (U)(I)2)) + (U)(I)1));
                                        if (((I)0 <= t42) && (t42 < wn0)) {
                                            w0[t42] = v4[p][3];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print ((gemmReg 1 2 1 1 1 2).toHostC .f64 .i64)

/-! In OpenCL C: a vector load without a test is one load of a `float2`; the load of a guarded tile is a temporary
under its guard (`t ? (*(…)) : (float2)0`). -/

/--
info: __kernel __attribute__((reqd_work_group_size(2, 1, 1))) void kmain(__global const T* b0, __global const T* b1, __global T* w0, I n0, I n1, I wn0, I ng, I gd0, I gd1, I q0, I q1, I q2, int all_in) {
    const I lid = ((I)min(get_local_id(1), (size_t)0) * (I)2) + (I)min(get_local_id(0), (size_t)1);
    const I gid = ((I)get_group_id(1) * (I)get_num_groups(0)) + (I)get_group_id(0);
    const I g0 = (I)get_group_id(1);
    const I g1 = (I)get_group_id(0);
    I v0 = (I)min(get_local_id(0), (size_t)1);
    I v1 = (I)min(get_local_id(1), (size_t)0);
    __local T s0[4] __attribute__((aligned(128)));
    for (I z = lid; z < (I)4; z += 2) {
        s0[z] = (T)0;
    }
    __local T s1[8] __attribute__((aligned(128)));
    for (I z = lid; z < (I)8; z += 2) {
        s1[z] = (T)0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        I v2 = (I)0;
        {
            I v3 = (I)0;
            {
                T v4[4] = { 0x0p+0f, 0x0p+0f, 0x0p+0f, 0x0p+0f };
                v2 = (I)((U)g0 * (U)(I)2);
                v3 = (I)((U)g1 * (U)(I)4);
                {
                    v4[0] = 0x0p+0f;
                    v4[1] = 0x0p+0f;
                    v4[2] = 0x0p+0f;
                    v4[3] = 0x0p+0f;
                }
                {
                    const I ulo0 = (I)0;
                    const I uhi0 = (I)((U)(I)((U)q2 + (U)(I)2) - (U)(I)1) / (I)2;
                    for (I u0 = ulo0; u0 < uhi0; u0++) {
                        barrier(CLK_LOCAL_MEM_FENCE);
                        {
                            I v5 = (I)((U)lid + (U)(I)0);
                            if (v5 < (I)2) {
                                {
                                    I v6 = v5 / (I)1;
                                    {
                                        I v7 = (I)((U)(I)((U)u0 * (U)(I)2) + (U)(I)((U)(v5 % (I)1) * (U)(I)2));
                                        {
                                            const bool t0 = (I)((U)v2 + (U)v6) < q0;
                                            const bool t1 = (I)((U)v7 + (U)(I)1) < q2;
                                            const bool t2 = (q2 % (I)2) == (I)0;
                                            const bool t3 = t1 && t2;
                                            const bool t4 = t0 && t3;
                                            const I t5 = (I)((U)(I)((U)v2 + (U)v6) * (U)(q2 / (I)2));
                                            const I t6 = (I)((U)t5 + (U)(v7 / (I)2));
                                            const I t7 = (I)((U)(I)2 * (U)t6);
                                            const I t8 = (I)((U)(I)((U)v2 + (U)v6) * (U)q2);
                                            T v8[2] = { t4 ? k_load(b0, n0, (I)((U)t7 + (U)(I)0)) : ((t0 && ((I)((U)v7 + (U)(I)0) < q2)) ? k_load(b0, n0, (I)((U)t8 + (U)(I)((U)v7 + (U)(I)0))) : 0x0p+0f), t4 ? k_load(b0, n0, (I)((U)t7 + (U)(I)1)) : ((t0 && t1) ? k_load(b0, n0, (I)((U)t8 + (U)(I)((U)v7 + (U)(I)1))) : 0x0p+0f) };
                                            {
                                                const I t9 = (I)((U)(I)((U)(I)((U)(I)((U)(v5 % (I)1) * (U)(I)2) + (U)(I)0) * (U)(I)2) + (U)v6);
                                                if (((I)0 <= t9) && (t9 < (I)4)) {
                                                    s0[t9] = v8[0];
                                                }
                                            }
                                            {
                                                const I t10 = (I)((U)(I)((U)(I)((U)(I)((U)(v5 % (I)1) * (U)(I)2) + (U)(I)1) * (U)(I)2) + (U)v6);
                                                if (((I)0 <= t10) && (t10 < (I)4)) {
                                                    s0[t10] = v8[1];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        {
                            I v5 = (I)((U)lid + (U)(I)0);
                            if (v5 < (I)4) {
                                {
                                    I v6 = (I)((U)(I)((U)u0 * (U)(I)2) + (U)(v5 / (I)2));
                                    {
                                        I v7 = (I)((U)v3 + (U)(I)((U)(v5 % (I)2) * (U)(I)2));
                                        {
                                            const bool t11 = (I)((U)v7 + (U)(I)1) < q1;
                                            const bool t12 = (q1 % (I)2) == (I)0;
                                            const bool t13 = t11 && t12;
                                            const bool t14 = (v6 < q2) && t13;
                                            const I t15 = (I)((U)v6 * (U)(q1 / (I)2));
                                            const I t16 = (I)((U)t15 + (U)(v7 / (I)2));
                                            const I t17 = (I)((U)(I)2 * (U)t16);
                                            T v8[2] = { t14 ? k_load(b1, n1, (I)((U)t17 + (U)(I)0)) : (((v6 < q2) && ((I)((U)v7 + (U)(I)0) < q1)) ? k_load(b1, n1, (I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)0))) : 0x0p+0f), t14 ? k_load(b1, n1, (I)((U)t17 + (U)(I)1)) : (((v6 < q2) && t11) ? k_load(b1, n1, (I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)1))) : 0x0p+0f) };
                                            {
                                                const I t18 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)0);
                                                if (((I)0 <= t18) && (t18 < (I)8)) {
                                                    s1[t18] = v8[0];
                                                }
                                            }
                                            {
                                                const I t19 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)1);
                                                if (((I)0 <= t19) && (t19 < (I)8)) {
                                                    s1[t19] = v8[1];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        {
                            I v5 = (I)((U)lid + (U)(I)2);
                            if (v5 < (I)4) {
                                {
                                    I v6 = (I)((U)(I)((U)u0 * (U)(I)2) + (U)(v5 / (I)2));
                                    {
                                        I v7 = (I)((U)v3 + (U)(I)((U)(v5 % (I)2) * (U)(I)2));
                                        {
                                            const bool t20 = (I)((U)v7 + (U)(I)1) < q1;
                                            const bool t21 = (q1 % (I)2) == (I)0;
                                            const bool t22 = t20 && t21;
                                            const bool t23 = (v6 < q2) && t22;
                                            const I t24 = (I)((U)v6 * (U)(q1 / (I)2));
                                            const I t25 = (I)((U)t24 + (U)(v7 / (I)2));
                                            const I t26 = (I)((U)(I)2 * (U)t25);
                                            T v8[2] = { t23 ? k_load(b1, n1, (I)((U)t26 + (U)(I)0)) : (((v6 < q2) && ((I)((U)v7 + (U)(I)0) < q1)) ? k_load(b1, n1, (I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)0))) : 0x0p+0f), t23 ? k_load(b1, n1, (I)((U)t26 + (U)(I)1)) : (((v6 < q2) && t20) ? k_load(b1, n1, (I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)1))) : 0x0p+0f) };
                                            {
                                                const I t27 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)0);
                                                if (((I)0 <= t27) && (t27 < (I)8)) {
                                                    s1[t27] = v8[0];
                                                }
                                            }
                                            {
                                                const I t28 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)1);
                                                if (((I)0 <= t28) && (t28 < (I)8)) {
                                                    s1[t28] = v8[1];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        barrier(CLK_LOCAL_MEM_FENCE);
                        if ((I)2 <= (I)((U)q2 - (U)(I)((U)u0 * (U)(I)2))) {
                            {
                                const I t29 = (I)((U)(I)((U)(I)0 + (U)v1) + (U)(I)0);
                                const I t30 = (I)((U)(I)2 * (U)t29);
                                T v5[2] = { k_loadl(s0, (I)4, (I)((U)t30 + (U)(I)0)), k_loadl(s0, (I)4, (I)((U)t30 + (U)(I)1)) };
                                {
                                    const I t31 = (I)((U)(I)((U)(I)0 + (U)v0) + (U)(I)0);
                                    const I t32 = (I)((U)(I)2 * (U)t31);
                                    T v6[2] = { k_loadl(s1, (I)8, (I)((U)t32 + (U)(I)0)), k_loadl(s1, (I)8, (I)((U)t32 + (U)(I)1)) };
                                    {
                                        v4[0] = fma(v5[0], v6[0], v4[0]);
                                        v4[1] = fma(v5[0], v6[1], v4[1]);
                                        v4[2] = fma(v5[1], v6[0], v4[2]);
                                        v4[3] = fma(v5[1], v6[1], v4[3]);
                                    }
                                }
                            }
                            {
                                const I t33 = (I)((U)(I)((U)(I)1 + (U)v1) + (U)(I)0);
                                const I t34 = (I)((U)(I)2 * (U)t33);
                                T v5[2] = { k_loadl(s0, (I)4, (I)((U)t34 + (U)(I)0)), k_loadl(s0, (I)4, (I)((U)t34 + (U)(I)1)) };
                                {
                                    const I t35 = (I)((U)(I)((U)(I)2 + (U)v0) + (U)(I)0);
                                    const I t36 = (I)((U)(I)2 * (U)t35);
                                    T v6[2] = { k_loadl(s1, (I)8, (I)((U)t36 + (U)(I)0)), k_loadl(s1, (I)8, (I)((U)t36 + (U)(I)1)) };
                                    {
                                        v4[0] = fma(v5[0], v6[0], v4[0]);
                                        v4[1] = fma(v5[0], v6[1], v4[1]);
                                        v4[2] = fma(v5[1], v6[0], v4[2]);
                                        v4[3] = fma(v5[1], v6[1], v4[3]);
                                    }
                                }
                            }
                        } else {
                            {
                                const I lo5 = (I)0;
                                const I hi5 = (I)((U)q2 - (U)(I)((U)u0 * (U)(I)2));
                                for (I c5 = lo5; c5 < hi5; c5++) {
                                    I v5 = c5;
                                    {
                                        const I t37 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)((U)v1 * (U)(I)2));
                                        T v6[2] = { k_loadl(s0, (I)4, (I)((U)t37 + (U)(I)0)), k_loadl(s0, (I)4, (I)((U)t37 + (U)(I)1)) };
                                        {
                                            const I t38 = (I)((U)(I)((U)v5 * (U)(I)4) + (U)(I)((U)v0 * (U)(I)2));
                                            T v7[2] = { k_loadl(s1, (I)8, (I)((U)t38 + (U)(I)0)), k_loadl(s1, (I)8, (I)((U)t38 + (U)(I)1)) };
                                            {
                                                v4[0] = fma(v6[0], v7[0], v4[0]);
                                                v4[1] = fma(v6[0], v7[1], v4[1]);
                                                v4[2] = fma(v6[1], v7[0], v4[2]);
                                                v4[3] = fma(v6[1], v7[1], v4[3]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (((I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)0) < q0) && ((I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)0) < q1)) {
                    {
                        const I t39 = (I)((U)(I)((U)(I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)0) * (U)q1) + (U)(I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)0));
                        if (((I)0 <= t39) && (t39 < wn0)) {
                            w0[t39] = v4[0];
                        }
                    }
                }
                if (((I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)0) < q0) && ((I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)1) < q1)) {
                    {
                        const I t40 = (I)((U)(I)((U)(I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)0) * (U)q1) + (U)(I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)1));
                        if (((I)0 <= t40) && (t40 < wn0)) {
                            w0[t40] = v4[1];
                        }
                    }
                }
                if (((I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)1) < q0) && ((I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)0) < q1)) {
                    {
                        const I t41 = (I)((U)(I)((U)(I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)1) * (U)q1) + (U)(I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)0));
                        if (((I)0 <= t41) && (t41 < wn0)) {
                            w0[t41] = v4[2];
                        }
                    }
                }
                if (((I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)1) < q0) && ((I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)1) < q1)) {
                    {
                        const I t42 = (I)((U)(I)((U)(I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)1) * (U)q1) + (U)(I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)1));
                        if (((I)0 <= t42) && (t42 < wn0)) {
                            w0[t42] = v4[3];
                        }
                    }
                }
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(2, 1, 1))) void kmain_in(__global const T* b0, __global const T* b1, __global T* w0, I n0, I n1, I wn0, I ng, I gd0, I gd1, I q0, I q1, I q2, int all_in) {
    const I lid = ((I)min(get_local_id(1), (size_t)0) * (I)2) + (I)min(get_local_id(0), (size_t)1);
    const I gid = ((I)get_group_id(1) * (I)get_num_groups(0)) + (I)get_group_id(0);
    const I g0 = (I)get_group_id(1);
    const I g1 = (I)get_group_id(0);
    I v0 = (I)min(get_local_id(0), (size_t)1);
    I v1 = (I)min(get_local_id(1), (size_t)0);
    __local T s0[4] __attribute__((aligned(128)));
    for (I z = lid; z < (I)4; z += 2) {
        s0[z] = (T)0;
    }
    __local T s1[8] __attribute__((aligned(128)));
    for (I z = lid; z < (I)8; z += 2) {
        s1[z] = (T)0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        I v2 = (I)0;
        {
            I v3 = (I)0;
            {
                T v4[4] = { 0x0p+0f, 0x0p+0f, 0x0p+0f, 0x0p+0f };
                v2 = (I)((U)g0 * (U)(I)2);
                v3 = (I)((U)g1 * (U)(I)4);
                {
                    v4[0] = 0x0p+0f;
                    v4[1] = 0x0p+0f;
                    v4[2] = 0x0p+0f;
                    v4[3] = 0x0p+0f;
                }
                {
                    const I ulo0 = (I)0;
                    const I uhi0 = (I)((U)(I)((U)q2 + (U)(I)2) - (U)(I)1) / (I)2;
                    for (I u0 = ulo0; u0 < uhi0; u0++) {
                        barrier(CLK_LOCAL_MEM_FENCE);
                        {
                            I v5 = (I)((U)lid + (U)(I)0);
                            if (v5 < (I)2) {
                                {
                                    I v6 = v5 / (I)1;
                                    {
                                        I v7 = (I)((U)(I)((U)u0 * (U)(I)2) + (U)(I)((U)(v5 % (I)1) * (U)(I)2));
                                        {
                                            const bool t0 = (I)((U)v2 + (U)v6) < q0;
                                            const bool t1 = (I)((U)v7 + (U)(I)1) < q2;
                                            const bool t2 = (q2 % (I)2) == (I)0;
                                            const bool t3 = t1 && t2;
                                            const bool t4 = t0 && t3;
                                            const I t5 = (I)((U)(I)((U)v2 + (U)v6) * (U)(q2 / (I)2));
                                            const I t6 = (I)((U)t5 + (U)(v7 / (I)2));
                                            const I t7 = (I)2 * t6;
                                            const float2 t8 = t4 ? (*(__global const float2*)(b0 + t7)) : (float2)0;
                                            const I t9 = (I)((U)(I)((U)v2 + (U)v6) * (U)q2);
                                            T v8[2] = { t4 ? t8.s0 : ((t0 && ((I)((U)v7 + (U)(I)0) < q2)) ? b0[(I)((U)t9 + (U)(I)((U)v7 + (U)(I)0))] : 0x0p+0f), t4 ? t8.s1 : ((t0 && t1) ? b0[(I)((U)t9 + (U)(I)((U)v7 + (U)(I)1))] : 0x0p+0f) };
                                            {
                                                const I t10 = (I)((U)(I)((U)(I)((U)(I)((U)(v5 % (I)1) * (U)(I)2) + (U)(I)0) * (U)(I)2) + (U)v6);
                                                s0[t10] = v8[0];
                                            }
                                            {
                                                const I t11 = (I)((U)(I)((U)(I)((U)(I)((U)(v5 % (I)1) * (U)(I)2) + (U)(I)1) * (U)(I)2) + (U)v6);
                                                s0[t11] = v8[1];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        {
                            I v5 = (I)((U)lid + (U)(I)0);
                            if (v5 < (I)4) {
                                {
                                    I v6 = (I)((U)(I)((U)u0 * (U)(I)2) + (U)(v5 / (I)2));
                                    {
                                        I v7 = (I)((U)v3 + (U)(I)((U)(v5 % (I)2) * (U)(I)2));
                                        {
                                            const bool t12 = (I)((U)v7 + (U)(I)1) < q1;
                                            const bool t13 = (q1 % (I)2) == (I)0;
                                            const bool t14 = t12 && t13;
                                            const bool t15 = (v6 < q2) && t14;
                                            const I t16 = (I)((U)v6 * (U)(q1 / (I)2));
                                            const I t17 = (I)((U)t16 + (U)(v7 / (I)2));
                                            const I t18 = (I)2 * t17;
                                            const float2 t19 = t15 ? (*(__global const float2*)(b1 + t18)) : (float2)0;
                                            T v8[2] = { t15 ? t19.s0 : (((v6 < q2) && ((I)((U)v7 + (U)(I)0) < q1)) ? b1[(I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)0))] : 0x0p+0f), t15 ? t19.s1 : (((v6 < q2) && t12) ? b1[(I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)1))] : 0x0p+0f) };
                                            {
                                                const I t20 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)0);
                                                s1[t20] = v8[0];
                                            }
                                            {
                                                const I t21 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)1);
                                                s1[t21] = v8[1];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        {
                            I v5 = (I)((U)lid + (U)(I)2);
                            if (v5 < (I)4) {
                                {
                                    I v6 = (I)((U)(I)((U)u0 * (U)(I)2) + (U)(v5 / (I)2));
                                    {
                                        I v7 = (I)((U)v3 + (U)(I)((U)(v5 % (I)2) * (U)(I)2));
                                        {
                                            const bool t22 = (I)((U)v7 + (U)(I)1) < q1;
                                            const bool t23 = (q1 % (I)2) == (I)0;
                                            const bool t24 = t22 && t23;
                                            const bool t25 = (v6 < q2) && t24;
                                            const I t26 = (I)((U)v6 * (U)(q1 / (I)2));
                                            const I t27 = (I)((U)t26 + (U)(v7 / (I)2));
                                            const I t28 = (I)2 * t27;
                                            const float2 t29 = t25 ? (*(__global const float2*)(b1 + t28)) : (float2)0;
                                            T v8[2] = { t25 ? t29.s0 : (((v6 < q2) && ((I)((U)v7 + (U)(I)0) < q1)) ? b1[(I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)0))] : 0x0p+0f), t25 ? t29.s1 : (((v6 < q2) && t22) ? b1[(I)((U)(I)((U)v6 * (U)q1) + (U)(I)((U)v7 + (U)(I)1))] : 0x0p+0f) };
                                            {
                                                const I t30 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)0);
                                                s1[t30] = v8[0];
                                            }
                                            {
                                                const I t31 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)1);
                                                s1[t31] = v8[1];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        barrier(CLK_LOCAL_MEM_FENCE);
                        if ((I)2 <= (I)((U)q2 - (U)(I)((U)u0 * (U)(I)2))) {
                            {
                                const I t32 = (I)((U)(I)((U)(I)0 + (U)v1) + (U)(I)0);
                                const I t33 = (I)2 * t32;
                                const float2 t34 = (*(__local const float2*)(s0 + t33));
                                T v5[2] = { t34.s0, t34.s1 };
                                {
                                    const I t35 = (I)((U)(I)((U)(I)0 + (U)v0) + (U)(I)0);
                                    const I t36 = (I)2 * t35;
                                    const float2 t37 = (*(__local const float2*)(s1 + t36));
                                    T v6[2] = { t37.s0, t37.s1 };
                                    {
                                        v4[0] = fma(v5[0], v6[0], v4[0]);
                                        v4[1] = fma(v5[0], v6[1], v4[1]);
                                        v4[2] = fma(v5[1], v6[0], v4[2]);
                                        v4[3] = fma(v5[1], v6[1], v4[3]);
                                    }
                                }
                            }
                            {
                                const I t38 = (I)((U)(I)((U)(I)1 + (U)v1) + (U)(I)0);
                                const I t39 = (I)2 * t38;
                                const float2 t40 = (*(__local const float2*)(s0 + t39));
                                T v5[2] = { t40.s0, t40.s1 };
                                {
                                    const I t41 = (I)((U)(I)((U)(I)2 + (U)v0) + (U)(I)0);
                                    const I t42 = (I)2 * t41;
                                    const float2 t43 = (*(__local const float2*)(s1 + t42));
                                    T v6[2] = { t43.s0, t43.s1 };
                                    {
                                        v4[0] = fma(v5[0], v6[0], v4[0]);
                                        v4[1] = fma(v5[0], v6[1], v4[1]);
                                        v4[2] = fma(v5[1], v6[0], v4[2]);
                                        v4[3] = fma(v5[1], v6[1], v4[3]);
                                    }
                                }
                            }
                        } else {
                            {
                                const I lo5 = (I)0;
                                const I hi5 = (I)((U)q2 - (U)(I)((U)u0 * (U)(I)2));
                                for (I c5 = lo5; c5 < hi5; c5++) {
                                    I v5 = c5;
                                    {
                                        const I t44 = (I)((U)(I)((U)v5 * (U)(I)2) + (U)(I)((U)v1 * (U)(I)2));
                                        T v6[2] = { s0[(I)((U)t44 + (U)(I)0)], s0[(I)((U)t44 + (U)(I)1)] };
                                        {
                                            const I t45 = (I)((U)(I)((U)v5 * (U)(I)4) + (U)(I)((U)v0 * (U)(I)2));
                                            T v7[2] = { s1[(I)((U)t45 + (U)(I)0)], s1[(I)((U)t45 + (U)(I)1)] };
                                            {
                                                v4[0] = fma(v6[0], v7[0], v4[0]);
                                                v4[1] = fma(v6[0], v7[1], v4[1]);
                                                v4[2] = fma(v6[1], v7[0], v4[2]);
                                                v4[3] = fma(v6[1], v7[1], v4[3]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (((I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)0) < q0) && ((I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)0) < q1)) {
                    {
                        const I t46 = (I)((U)(I)((U)(I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)0) * (U)q1) + (U)(I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)0));
                        w0[t46] = v4[0];
                    }
                }
                if (((I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)0) < q0) && ((I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)1) < q1)) {
                    {
                        const I t47 = (I)((U)(I)((U)(I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)0) * (U)q1) + (U)(I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)1));
                        w0[t47] = v4[1];
                    }
                }
                if (((I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)1) < q0) && ((I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)0) < q1)) {
                    {
                        const I t48 = (I)((U)(I)((U)(I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)1) * (U)q1) + (U)(I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)0));
                        w0[t48] = v4[2];
                    }
                }
                if (((I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)1) < q0) && ((I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)1) < q1)) {
                    {
                        const I t49 = (I)((U)(I)((U)(I)((U)(I)((U)v2 + (U)(I)((U)v1 * (U)(I)2)) + (U)(I)1) * (U)q1) + (U)(I)((U)(I)((U)v3 + (U)(I)((U)v0 * (U)(I)2)) + (U)(I)1));
                        w0[t49] = v4[3];
                    }
                }
            }
        }
    }
}
-/
#guard_msgs in
#eval IO.print (deviceText (gemmReg 1 2 1 1 1 2))

/-! ## The copy of the host code for outputs that no input shares

`all_in = 2` (`Codegen.flagOwn`): a third copy when it differs (`Codegen.ownCopy`). `swapPairs` has it: its components load
what, in place, the others are stored to, so the copy for `all_in = 1` loads them first and this one does not. `axpyK`, of
scalars, and `rows3`, of scalars on two axes, do not. -/

#guard Codegen.ownCopy NumLean.Tests.KernelLang.Codegen.swapPairs.toKernel []
#guard Codegen.ownCopy NumLean.Tests.KernelLang.Codegen.rotateTriples.toKernel []
#guard !Codegen.ownCopy axpyK.toKernel []
#guard !Codegen.ownCopy NumLean.Tests.KernelLang.Codegen.rows3.toKernel []

/-! ## A residue by a parameter that the conditions make positive

`prevRow` reads `x[(i + (n - 1)) % n, c]`: its bounds ask `n ≥ 0` and `n ≥ 1` (`Kernel.positiveParams`), which the host tests
before it runs the copy without bounds tests, so that copy prints the residue as C's `%`, which a compiler moves out of
the inner loop. Its quotient `c / d` keeps the guards for `0` and `-1` in both copies (no condition is about `d`), and so
does the residue in the copy with tests. -/

/-- The number of times `pat` occurs in `s`. -/
def occurrences (s pat : String) : Nat := (s.splitOn pat).length - 1

#guard NumLean.Tests.KernelLang.Codegen.prevRow.toKernel.positiveParams == [0]
#guard NumLean.Tests.KernelLang.Codegen.zooInt.toKernel.positiveParams == []
-- the guards of the residue (copy with tests) and of the quotient (both copies)
#guard occurrences (NumLean.Tests.KernelLang.Codegen.prevRow.toKernel.toHostC .f64 .i64) "b_ == -1" == 3
#guard occurrences (NumLean.Tests.KernelLang.Codegen.prevRow.toKernel.toHostC .f64 .i64) " % q0)" == 1
#guard occurrences (NumLean.Tests.KernelLang.Codegen.prevRow.toKernel.toHostCRange .f64 .i64) " % q0)" ≥ 1
-- on a device the guards stay (`Cfg.posParam` is the host's)
#guard occurrences (deviceText NumLean.Tests.KernelLang.Codegen.prevRow.toKernel) " % q0)" == 0

end NumLean.Tests.KernelLang.Codegen.Text
