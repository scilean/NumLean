module

public import NumLean.Kernel.Host.Args
public import NumLean.Kernel.Host.Attr
public import NumLean.Kernel.Host.Auto
public import NumLean.Kernel.Host.AutoLemmas
public import NumLean.Kernel.Host.AxpySelf
public import NumLean.Kernel.Host.AxpySelfLemmas
public import NumLean.Kernel.Host.Compiled
public import NumLean.Kernel.Host.CompiledLemmas
public import NumLean.Kernel.Host.ComplexAuto
public import NumLean.Kernel.Host.ComplexAutoLemmas
public import NumLean.Kernel.Host.ComplexOps
public import NumLean.Kernel.Host.ComplexOpsLemmas
public import NumLean.Kernel.Host.ComplexRing
public import NumLean.Kernel.Host.ComplexRingLemmas
public import NumLean.Kernel.Host.ComplexScatterAdd
public import NumLean.Kernel.Host.ComplexScatterAddLemmas
public import NumLean.Kernel.Host.Copy
public import NumLean.Kernel.Host.CopyAuto
public import NumLean.Kernel.Host.CopyCode
public import NumLean.Kernel.Host.CopyLemmas
public import NumLean.Kernel.Host.Direct
public import NumLean.Kernel.Host.DirectLemmas
public import NumLean.Kernel.Host.Family
public import NumLean.Kernel.Host.FamilyLemmas
public import NumLean.Kernel.Host.Front
public import NumLean.Kernel.Host.FrontLemmas
public import NumLean.Kernel.Host.FrontP
public import NumLean.Kernel.Host.FrontPLemmas
public import NumLean.Kernel.Host.GemmFast
public import NumLean.Kernel.Host.GemmFastLemmas
public import NumLean.Kernel.Host.GemvMat
public import NumLean.Kernel.Host.GemvMatLemmas
public import NumLean.Kernel.Host.GerRows
public import NumLean.Kernel.Host.GerRowsLemmas
public import NumLean.Kernel.Host.Internal.Auto
public import NumLean.Kernel.Host.Internal.ComplexRing
public import NumLean.Kernel.Host.Internal.ComplexScatterAdd
public import NumLean.Kernel.Host.Internal.GemmFast
public import NumLean.Kernel.Host.Internal.MapAuto
public import NumLean.Kernel.Host.Internal.MapRun
public import NumLean.Kernel.Host.Internal.Ring
public import NumLean.Kernel.Host.Internal.Test
public import NumLean.Kernel.Host.Lib
public import NumLean.Kernel.Host.Lib.AxpySelf
public import NumLean.Kernel.Host.Lib.Complex
public import NumLean.Kernel.Host.Lib.ComplexStrip
public import NumLean.Kernel.Host.Lib.Copy
public import NumLean.Kernel.Host.Lib.Direct
public import NumLean.Kernel.Host.Lib.Gemm
public import NumLean.Kernel.Host.Lib.GemmTile
public import NumLean.Kernel.Host.Lib.GemvMat
public import NumLean.Kernel.Host.Lib.GerRows
public import NumLean.Kernel.Host.Lib.MapStep
public import NumLean.Kernel.Host.Lib.Reduce
public import NumLean.Kernel.Host.Lib.ReduceChunk
public import NumLean.Kernel.Host.Lib.ScatterRed
public import NumLean.Kernel.Host.Lib.Update
public import NumLean.Kernel.Host.Map
public import NumLean.Kernel.Host.MapAuto
public import NumLean.Kernel.Host.MapAutoLemmas
public import NumLean.Kernel.Host.MapCode
public import NumLean.Kernel.Host.MapLemmas
public import NumLean.Kernel.Host.MapRun
public import NumLean.Kernel.Host.MapRunLemmas
public import NumLean.Kernel.Host.MapSteps
public import NumLean.Kernel.Host.Ops
public import NumLean.Kernel.Host.OpsLemmas
public import NumLean.Kernel.Host.ReduceFast
public import NumLean.Kernel.Host.ReduceFastLemmas
public import NumLean.Kernel.Host.Ring
public import NumLean.Kernel.Host.RingLemmas
public import NumLean.Kernel.Host.ScatterAdd
public import NumLean.Kernel.Host.ScatterAddCode
public import NumLean.Kernel.Host.ScatterAddLemmas
public import NumLean.Kernel.Host.Test
public import NumLean.Kernel.Host.TestLemmas
public import NumLean.Kernel.Host.TestText
public import NumLean.Kernel.Host.Text

/-!
# Host: kernels compiled to C on the host

`@[kernel_extern]` (`Attr`) compiles a kernel constant, or the members of a family of kernels, into the C that
Lean generates for the module: the text of the inline `extern` (`Text`, around `Kernel.toHostC` of
`Kernel/Codegen/`), the arguments read from a launch (`Args`), the test that decides whether the C may run, with
which integers and without bounds tests (`Test`), and the launches of a compiled kernel, each logically the
reference semantics (`Compiled`: `Host.Compiled`, with the trusted statement `Host.Compiled.store`; `Family`:
`Host.Code`, `Host.Family`; `Front`: store kernels and per-element kernels). `Lib`: the kernels of the library
compiled at `Float32` and `Float64`; `Ops`: operations of `Kernel/Ops/` with compiled launches.
-/
