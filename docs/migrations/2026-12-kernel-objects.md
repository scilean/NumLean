# The kernel object of a launch is a constant (December 2026, for downstream packages)

`compile_ofFn` declares two constants for a site of the definition `d`: the per-element kernel `d.ofFnK_<i>`, as before, and its
kernel object `d.ofFnK_<i>.object : Kernel`. `OfFnKernel` carries both, so a launch in a generic definition (a function that is
the field of a structure, a kernel handed to a library) hands the runtime a constant, which it finds by address. Before, such a
launch built the object each time and compared it with the ones seen. The reasons are in `docs/design/kernels.md`, "The launch
object of a site".

## What does not change

Code that calls `Tensor.ofFnK`, `updateK`, `ofWindowK`, `map`, `zipWith`, `mapSum`, `mapMax`, or takes a kernel as
`(c : OfFnKernel R f := by compile_ofFn)`. Results are the same bit for bit.

## What to change

| Before | Now |
|---|---|
| `OfFnKernel` written by hand, `{ kernel := k, params := …, ins := …, sound := … }` | also `object := k.toKernel, object_eq := rfl`; for an object found by address name a definition of the type `Kernel` |
| an instance of `KernelElem` | `run` and `runOn` take `(K : Kernel) (hK : K = k.toKernel)` after their other arguments; hand them to `ElemKernel.run` as `(K := K) (hK := hK)` |
| `KernelElem.run k params ins J`, `getElem_run … j` | `KernelElem.run k params ins J K hK`, `getElem_run … K hK j`; `K := k.toKernel`, `hK := rfl` is the launch of before |
| a function with an argument `c : OfFnKernel (R^⟦2⟧) f` for `Tensor.ofFnK₂ f c` (`ofFnK₃`) | `c : SplitKernel R 2 f` (`R 3`), with the same default `by compile_ofFn` |
| a program that reads the arguments of `OfFnKernel.mk` from the end (`NumLeanADKernel/Site/Lift.lean`) | two more arguments at the end: `kernel`, `params`, `ins` are at `n - 6`, `n - 5`, `n - 4` |

An argument `(c := by compile_ofFn)` that a library added only so that the launch object is a constant is no longer needed.

## When the fast path is not taken

A launch whose kernel object is made for the launch (`k.toKernel` of a kernel computed at run time) works as before and costs a
hash and a comparison of the kernel. It is no longer silent: `Host.Jit.rebuiltLaunches` counts such launches per kernel, and
`NUMLEAN_JIT=warn` prints one line per kernel, at the second.

## The law `intCast_natCast`

`RealModelOps` has the law `intCast_natCast (n : ℕ) : ((n : ℤ) : R) = (n : R)`, a field with a default proof (`rfl`, then `simp`), and
the `simp` lemma `RealModelOps.Lemmas.intCast_natCast`. An instance whose integer cast is not definitionally the natural one at
`Int.ofNat n` has to give the field.
