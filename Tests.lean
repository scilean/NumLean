/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import Tests.Mathlib.AdjointSpace
public import Tests.Meta.AlgebraDeriving
public import Tests.Audit
public import Tests.ReadmeExample
public import Tests.Interface.ArrayType
public import Tests.Tensor.Axpy
public import Tests.BatteriesCompat
public import Tests.Tensor.Bucket
public import Tests.Tensor.HasFlatReprLemmas
public import Tests.Storage.ByteRepr
public import Tests.Tensor.BucketScatter
public import Tests.Storage.Buffer
public import Tests.Storage.CompiledAgreement
public import Tests.Storage.BufferPushAt
public import Tests.SmallTensor.Basic
public import Tests.SmallTensor.Convert
public import Tests.IR.CodegenCheck
public import Tests.IR.PowIR
public import Tests.SmallTensor.Cross
public import Tests.SmallTensor.Det
public import Tests.SmallTensor.Family
public import Tests.SmallTensor.FlatRepr
public import Tests.SmallTensor.LinAlg
public import Tests.SmallTensor.LinAlgExit
public import Tests.SmallTensor.Elementwise
public import Tests.SmallTensor.Equiv
public import Tests.SmallTensor.Exact
public import Tests.SmallTensor.Notation
public import Tests.SmallTensor.Exit
public import Tests.SmallTensor.Ops
public import Tests.SmallTensor.Perm
public import Tests.SmallTensor.Packed
public import Tests.SmallTensor.Real
public import Tests.SmallTensor.Axioms
public import Tests.SmallTensor.FmmMigration
public import Tests.SmallTensor.Set
public import Tests.SmallTensor.SimpNF
public import Tests.SmallTensor.RowsGeneric
public import Tests.SmallTensor.Sum
public import Tests.Scalar.ComplexFunctions
public import Tests.Tensor.ComplexTensorMapEval
public import Tests.Tensor.ComplexTensorMap
public import Tests.Storage.Complex64Buffer
public import Tests.Tensor.Complex32Tensor
public import Tests.Scalar.ComplexPow
public import Tests.Interface.Complex64TensorAlgebraEval
public import Tests.Interface.Complex64Kernels
public import Tests.Interface.Complex64RealActionKernels
public import Tests.Interface.GemmBatchConj
public import Tests.Tensor.BatchConjMatMul
public import Tests.Interface.CopySliceContiguous
public import Tests.Rounding.CodyWaite
public import Tests.Index.ElementwiseOrderPreorder
public import Tests.Scalar.AdaptiveFloat
public import Tests.Scalar.AdaptiveFloatDet
public import Tests.IR.AdaptiveFloatIR
public import Tests.Scalar.DoubleDouble
public import Tests.Scalar.ExactFloor
public import Tests.Rounding.ExactnessAxioms
public import Tests.Tensor.TensorEquivAxioms
public import Tests.Scalar.Fma
public import Tests.Rounding.ConstantsIrreducible
public import Tests.Rounding.IEEEErrorFree
public import Tests.Rounding.IEEEExact
public import Tests.Storage.Float32BufferEval
public import Tests.Interface.Float64TensorAlgebraEval
public import Tests.Interface.Float64TensorAlgebraFailures
public import Tests.Scalar.ElementaryCalls
public import Tests.Scalar.FastLiterals
public import Tests.Scalar.FloatLiterals
public import Tests.Storage.FlatLength
public import Tests.Index.LayoutCast
public import Tests.Index.Idx
public import Tests.Index.IdxTrial
public import Tests.Index.RawIndex
public import Tests.Index.Triangular
public import Tests.Tensor.FloatTensor
public import Tests.Loop.FoldEmbedding
public import Tests.Loop.FoldFin
public import Tests.Loop.ForAllNotation
public import Tests.Loop.ForAllLemmas
public import Tests.Loop.IdxForAll
public import Tests.Tensor.Gather
public import Tests.Index.HTupleCoercions
public import Tests.Tactic.HTupleGetElemTactic
public import Tests.Index.HTupleProfileRefines
public import Tests.Loop.HTupleRangeIterators
public import Tests.Storage.CopyInto
public import Tests.Storage.HasFlatReprDeriving
public import Tests.Storage.HasFlatReprOfFlatFn
public import Tests.Meta.HierarchyGraph
public import Tests.Algebra.InstanceSearchBoundary
public import Tests.Tensor.IntegerTensors
public import Tests.Index.OrderInstances
public import Tests.Tensor.NDArray
public import Tests.Tensor.NestedTensorElaboration
public import Tests.Scalar.InverseTrig
public import Tests.Kernel.OfFn.Compile
public import Tests.Kernel.OfFn.Pow
public import Tests.Kernel.OfFn.LetInLet
public import Tests.Kernel.OfFn.PairLet
public import Tests.Kernel.OfFn.ScalarCapture
public import Tests.Kernel.OfFn.FrontEnd
public import Tests.Kernel.IR.Examples
public import Tests.Kernel.IR.PublicImports
public import Tests.Kernel.IR.SubstAt
public import Tests.Kernel.IR.SubstAtOf
public import Tests.Kernel.IR.KProc
public import Tests.Kernel.IR.Vcgen
public import Tests.Kernel.IR.VcgenEuler
public import Tests.Kernel.IR.VcgenEulerFns
public import Tests.Kernel.Notation.AxisGroups
public import Tests.Kernel.Notation.Delab
public import Tests.Kernel.Notation.EditorInfo
public import Tests.Kernel.Notation.Errors
public import Tests.Kernel.Notation.EulerStage
public import Tests.Kernel.Notation.FnArgNames
public import Tests.Kernel.Notation.Fragments
public import Tests.Kernel.Notation.LeanBuiltIR
public import Tests.Kernel.Notation.ModelSpecs
public import Tests.Kernel.Notation.Procs
public import Tests.Kernel.Notation.Programs
public import Tests.Kernel.Notation.StagedCalls
public import Tests.Kernel.Notation.StagedIf
public import Tests.Kernel.Notation.Powers
public import Tests.Kernel.Notation.PosShapes
public import Tests.Kernel.Notation.StagedShadow
public import Tests.Kernel.Notation.VecLocals
public import Tests.Kernel.Notation.StaticFns
public import Tests.Kernel.Notation.Tokens
public import Tests.Kernel.Notation.VecTerms
public import Tests.Kernel.Notation.WorkgroupCalls
public import Tests.Kernel.Util
public import Tests.Kernel.IR.Vectors
public import Tests.Kernel.IR.Matrices
public import Tests.Kernel.Lib.TensorFns
public import Tests.Kernel.Lib.Functions
public import Tests.Kernel.Lib.IntVectors
public import Tests.Kernel.Lib.Unsigned
public import Tests.Kernel.Run.PDE
public import Tests.Kernel.Run.PDETheorems
public import Tests.Kernel.Run.WorkGroups
public import Tests.Kernel.Run.ElemInPlace
public import Tests.Kernel.Run.InPlaceAxes
public import Tests.Kernel.Run.InPlace
public import Tests.Kernel.Run.LaunchLemmas
public import Tests.Kernel.Run.MultiOut
public import Tests.Kernel.Run.GroupStage
public import Tests.Kernel.Run.ElemSplit
public import Tests.Kernel.Run.Fresh
public import Tests.Kernel.Run.Built
public import Tests.Kernel.Run.StoreArr
public import Tests.Kernel.Run.OutWidth
public import Tests.Kernel.Run.IntBuffers
public import Tests.Kernel.Run.Solver
public import Tests.Kernel.Relation.AccessPatterns
public import Tests.Kernel.Relation.FlatPatterns
public import Tests.Kernel.Relation.Relations
public import Tests.Kernel.Relation.RelationTheorems
public import Tests.Kernel.Lib.GemmTheorems
public import Tests.Kernel.Relation.GridTheorems
public import Tests.Kernel.Relation.TableTheorems
public import Tests.Kernel.Lib.GemvTheorems
public import Tests.Kernel.Lib.BlasTheorems
public import Tests.Kernel.Lib.ReduceTheorems
public import Tests.Kernel.Run.Device
public import Tests.Kernel.Run.Stores
public import Tests.Kernel.Run.StoreAxioms
public import Tests.Kernel.Lib.Reduce
public import Tests.Kernel.Lib.Update
public import Tests.Kernel.Lib.UpdateTheorems
public import Tests.Kernel.Lib.UpdateLayout
public import Tests.Kernel.Ops.UpdateRank
public import Tests.Kernel.Ops.OpsRank
public import Tests.Kernel.Ops.GerRank
public import Tests.Kernel.Ops.GemmRank
public import Tests.Kernel.Ops.GemvRank
public import Tests.Kernel.Ops.ReduceRank
public import Tests.Kernel.Machine.Bound
public import Tests.Kernel.Machine.InBounds
public import Tests.Kernel.Machine.InBoundsOps
public import Tests.Kernel.Machine.Neighbours
public import Tests.Kernel.Machine.IntRange
public import Tests.Kernel.Machine.Util
public import Tests.Kernel.Codegen.Floor
public import Tests.Kernel.Codegen.Kernels
public import Tests.Kernel.Codegen.Text
public import Tests.Kernel.Ring.TensorRingOps
public import Tests.Kernel.Complex.Util
public import Tests.Kernel.Complex.Update
public import Tests.Kernel.Complex.Products
public import Tests.Kernel.Complex.TensorRingOps
public import Tests.Kernel.Complex.Lanes
public import Tests.Kernel.Complex.GemmTiled
public import Tests.Kernel.Complex.GemmFused
public import Tests.Kernel.Host.Par
public import Tests.Kernel.Host.Util
public import Tests.Kernel.Host.Kernels
public import Tests.Kernel.Host.Launch
public import Tests.Kernel.Host.LaunchCode
public import Tests.Kernel.Host.OpsRun
public import Tests.Kernel.Host.Errors
public import Tests.Kernel.Host.Forged
public import Tests.Kernel.Host.MapCompile
public import Tests.Kernel.OfFn.MapChain
public import Tests.Kernel.Host.ComplexMapCompile
public import Tests.Kernel.Host.Concurrent
public import Tests.Kernel.Host.Digest
public import Tests.Kernel.Host.HaloFill
public import Tests.Kernel.Host.JitCore
public import Tests.Kernel.Host.JitGeneric
public import Tests.Kernel.Host.JitLayout
public import Tests.Kernel.Host.JitOne
public import Tests.Kernel.Host.JitOperands
public import Tests.Kernel.Host.JitRegister
public import Tests.Kernel.Host.JitPrecompile
public import Tests.Kernel.Host.JitPrecompile.KFunCall
public import Tests.Kernel.Host.JitOff
public import Tests.Kernel.Host.JitAttacks
public import Tests.Kernel.Host.StoreOrder
public import Tests.Kernel.Host.Axioms
public import Tests.Kernel.Host.AxpySelfGerUtil
public import Tests.Kernel.Host.AxpySelfGer
public import Tests.Kernel.Host.ScatterAdd
public import Tests.Kernel.Host.Copy
public import Tests.Kernel.Host.GemvMatRun
public import Tests.Kernel.Host.Tuning
public import Tests.Kernel.Host.SemanticsStop
public import Tests.Kernel.Host.Fallbacks
public import Tests.Kernel.Host.OutputOffsets
public import Tests.Kernel.Host.Floor
public import Tests.Kernel.Host.CallerIR
public import Tests.Kernel.Host.EvalCompiled
public import Tests.Kernel.Host.ComplexRun
public import Tests.Kernel.Host.GemmTile
public import Tests.Kernel.Host.ReduceChunk
public import Tests.Kernel.Host.RingRun
public import Tests.Kernel.Lib.GemmTile
public import Tests.Kernel.Machine.BoundAt
public import Tests.Kernel.Machine.ReduceChunk
public import Tests.Kernel.Machine.Ends
public import Tests.Kernel.Machine.CallsPre
public import Tests.Kernel.Ring.ReduceChunk
public import Tests.Scalar.FloatTensorRingOpsDiamonds
public import Tests.Scalar.HostScalar
public import Tests.Scalar.ModelKernelOps
public import Tests.Scalar.FloatTensorScatterDiamonds
public import Tests.Scalar.FloatTensorTypeDiamonds
public import Tests.Tensor.LawfulRNorm
public import Tests.Interface.LayoutWalkKernels
public import Tests.Interface.SliceRangeOps
public import Tests.Scalar.ScalarOf
public import Tests.Tensor.LogSumExp
public import Tests.Tensor.LinearInterp
public import Tests.Tensor.Lookup
public import Tests.Scalar.MachinePrec
public import Tests.Rounding.MatrixRounding
public import Tests.Interface.RankZeroKernels
public import Tests.Tensor.RankZeroTensor
public import Tests.Scalar.RealFunctions
public import Tests.Scalar.RealModel
public import Tests.Scalar.ComplexModel
public import Tests.Scalar.ComplexModelDiamonds
public import Tests.Scalar.Platform
public import Tests.Tensor.Ragged
public import Tests.Tensor.RaggedProducts
public import Tests.Algebra.BridgeRoundTrip
public import Tests.Algebra.RNormBridge
public import Tests.Algebra.RNormSq
public import Tests.IR.AxpyCompiler
public import Tests.IR.ScalarCompareCompiler
public import Tests.Rounding.ScalarRoundingEval
public import Tests.Tactic.TBounds
public import Tests.Scalar.ToReal
public import Tests.Tensor.TensorAlgebraLemmas
public import Tests.IR.MapIR
public import Tests.IR.IdxIR
public import Tests.IR.TriangularIR
public import Tests.Tensor.TensorMap
public import Tests.Tensor.TensorMapEval
public import Tests.Tensor.TensorMapImport
public import Tests.Tensor.TensorNormedInstances
public import Tests.Tensor.TensorNotation
public import Tests.Tensor.TensorSliceFallback
public import Tests.Tensor.TensorAccess
public import Tests.Tensor.TensorOuterTranspose
public import Tests.Tensor.TransposeBlocks
public import Tests.Tensor.TensorReductions
public import Tests.Tensor.TensorReshape
public import Tests.Index.TupleOrderNotation
public import Tests.Algebra.TypeclassPerformance
public import Tests.Loop.HTupleRangeRank3
public import Tests.Scalar.RealOnComplexEval
public import Tests.Scalar.ComplexOf
public import Tests.Rounding.Instances
public import Tests.Rounding.TensorRounding
public import Tests.Algebra.VectorSpaceDiamonds
public import Tests.Tensor.MatMulNoFill
public import Tests.Tensor.ViewMatMul
public import Tests.Tensor.ViewEntries
public import Tests.Meta.Visualize
public import Tests.Scalar.ComplexRepr
public import Tests.Util
public import Tests.Storage.IndexArray
public import Tests.IR.DispatchCheck
public import Tests.IR.IndexArrayIR
public import Tests.IR.InstanceMethods
public import Tests.Sparse.SparseVector
public import Tests.IR.SparseVectorIR
public import Tests.IR.GatherIR
public import Tests.IR.LookupMapIR
public import Tests.IR.ScatterAddIR
public import Tests.Sparse.CooTensor
public import Tests.IR.BucketIR
public import Tests.IR.CooTensorIR
public import Tests.Sparse.SparseMatrix
public import Tests.Sparse.Product
public import Tests.IR.CompressedIR
public import Tests.Tensor.OffsetsWalk
public import Tests.IR.SparseProductIR
public import Tests.IR.SparseDiagonalIR
public import Tests.IR.SparseSymmetryIR
public import Tests.Sparse.Submatrix
public import Tests.IR.SparseSubmatrixIR
public import Tests.IR.SparseAccessIR
public import Tests.Sparse.Bridge
public import Tests.IR.BlockProductIR
public import Tests.IR.PlatformIR
public import Tests.SmallTensor.BlockLayout
public import Tests.SmallTensor.RaggedBlock
public import Tests.Sparse.BlockProduct
public import Tests.Storage.UnsafeStorage
public import Tests.Storage.IndexArrayRun
public import Tests.Storage.IndexArrayKernelsRun
public import Tests.Storage.IndexArrayPredicatesRun
public import Tests.Storage.IndexArraySearchRun
public import Tests.Sparse.SparseVectorRun
public import Tests.Sparse.SparseVectorOpsRun
public import Tests.Tensor.GatherRun
public import Tests.Tensor.ScatterAdd
public import Tests.Sparse.SparseVectorAddRun
public import Tests.Storage.IndexIntegerRun
public import Tests.Sparse.CooTensorRun
public import Tests.Tensor.RadixSortRun
public import Tests.Sparse.CooTensorCompressRun
public import Tests.Tensor.CompressedPatternRun
public import Tests.Sparse.SparseMatrixRun
public import Tests.Sparse.CompressedOpsRun
public import Tests.Sparse.CompressedRawRun
public import Tests.Sparse.CompressedConversionRun
public import Tests.Tensor.CompressedKernelsRun
public import Tests.Sparse.ProductRun
public import Tests.Sparse.ProductKernelsRun
public import Tests.SmallTensor.BlockLayoutRun
public import Tests.Sparse.BlockProductRun
public import Tests.Sparse.BlockProductKernelsRun
public import Tests.Sparse.DiagonalRun
public import Tests.Sparse.SymmetryRun
public import Tests.Sparse.SubmatrixRun
public import Tests.Kernel.Scan
public import Tests.Tensor.Counts

@[expose] public section

/-- **The groups of the test program**, by name: `NUMLEAN_TEST_GROUP=<name>` runs one of them alone. -/
def groups : List (String × IO Unit) := [
  ("KernelLang.Host.Forged.run", NumLean.Tests.KernelLang.Host.Forged.run),
  ("MapCompile.run", NumLean.Tests.MapCompile.run),
  ("MapCompile.runInPlace", unsafe NumLean.Tests.MapCompile.runInPlace),
  ("ComplexMapCompile.run", NumLean.Tests.ComplexMapCompile.run),
  ("Concurrent.run", NumLean.Tests.Concurrent.run),
  ("Scalar.ElementaryCalls.run", NumLean.Tests.ElementaryCalls.run),
  ("KernelLang.Host.Digest.run", NumLean.Tests.KernelLang.Host.Digest.run),
  ("KernelLang.AxisGroups.run", NumLean.Tests.KernelLang.AxisGroups.run),
  ("KernelLang.Host.HaloFill.run", NumLean.Tests.KernelLang.Host.HaloFill.run),
  ("KernelLang.Host.JitCore.run", NumLean.Tests.KernelLang.Host.JitCore.run),
  ("KernelLang.Host.JitLayout.run", NumLean.Tests.KernelLang.Host.JitLayout.run),
  ("KernelLang.Host.JitOne.run", NumLean.Tests.KernelLang.Host.JitOne.run),
  ("KernelLang.Host.JitOperands.run", NumLean.Tests.KernelLang.Host.JitOperands.run),
  ("PlatformIR.run", NumLean.Tests.PlatformIR.run),
  ("KernelLang.Host.JitRegister.run", NumLean.Tests.KernelLang.Host.JitRegister.run),
  ("KernelLang.Host.JitPrecompile.run", NumLean.Tests.KernelLang.Host.JitPrecompile.run),
  ("KernelLang.Host.JitPrecompile.KFunCall.run", NumLean.Tests.KernelLang.Host.JitPrecompile.KFunCall.run),
  ("KernelLang.NotationProcs.run", NumLean.Tests.KernelLang.NotationProcs.run),
  ("KernelLang.NotationStaticFns.run", NumLean.Tests.KernelLang.NotationStaticFns.run),
  ("KernelLang.NotationFragments.run", NumLean.Tests.KernelLang.NotationFragments.run),
  ("KernelLang.NotationLeanBuiltIR.run", NumLean.Tests.KernelLang.NotationLeanBuiltIR.run),
  ("KernelLang.EulerStage.run", NumLean.Tests.KernelLang.EulerStage.run),
  ("KernelLang.NotationModelSpecs.run", NumLean.Tests.KernelLang.NotationModelSpecs.run),
  ("KernelLang.InPlaceAxes.run", NumLean.Tests.KernelLang.InPlaceAxes.run),
  ("KernelLang.GroupStage.run", NumLean.Tests.KernelLang.GroupStage.run),
  ("KernelLang.ElemSplit.run", NumLean.Tests.KernelLang.ElemSplit.run),
  ("KernelLang.Host.JitGeneric.run", NumLean.Tests.KernelLang.Host.JitGeneric.run),
  ("Scalar.HostScalar.run", NumLean.Tests.Scalar.HostScalar.run),
  ("Scalar.ModelKernelOps.run", NumLean.Tests.Scalar.ModelKernelOps.run),
  ("KernelLang.Host.JitOff.run", NumLean.Tests.KernelLang.Host.JitOff.run),
  ("KernelLang.Host.JitAttacks.run", NumLean.Tests.KernelLang.Host.JitAttacks.run),
  ("KernelLang.Host.StoreOrder.run", NumLean.Tests.KernelLang.Host.StoreOrder.run),
  ("KernelLang.Host.Par.run", NumLean.Tests.KernelLang.Host.Par.run),
  ("KernelLang.Host.TuningTest.run", NumLean.Tests.KernelLang.Host.TuningTest.run),
  ("Complex64Buffer.run", NumLean.Tests.Complex64Buffer.run),
  ("Complex64TensorAlgebraEval.run", NumLean.Tests.Complex64TensorAlgebraEval.run),
  ("Complex64Kernels.run", NumLean.Tests.Complex64Kernels.run),
  ("Complex64RealActionKernels.run", NumLean.Tests.Complex64RealActionKernels.run),
  ("GemmBatchConj.run", NumLean.Tests.GemmBatchConj.run),
  ("BatchConjMatMul.run", NumLean.Tests.BatchConjMatMul.run),
  ("RankZeroKernels.run", NumLean.Tests.RankZeroKernels.run),
  ("LayoutWalkKernels.run", unsafe NumLean.Tests.LayoutWalkKernels.run),
  ("SliceRangeOps.run", NumLean.Tests.SliceRangeOps.run),
  ("CopySliceContiguous.run", NumLean.Tests.CopySliceContiguous.run),
  ("Float64TensorAlgebraEval.run", NumLean.Tests.Float64TensorAlgebraEval.run),
  ("MatMulNoFill.run", NumLean.Tests.MatMulNoFill.run),
  ("ViewMatMul.run", NumLean.Tests.ViewMatMul.run),
  ("Axpy.run", NumLean.Tests.Axpy.run),
  ("IntegerTensors.run", NumLean.Tests.IntegerTensors.run),
  ("Complex32Tensor.run", NumLean.Tests.Complex32Tensor.run),
  ("RealOnComplexEval.run", NumLean.Tests.RealOnComplexEval.run),
  ("FloatLiterals.run", NumLean.Tests.FloatLiterals.run),
  ("InverseTrig.run", NumLean.Tests.InverseTrig.run),
  ("RealFunctions.run", NumLean.Tests.RealFunctions.run),
  ("ComplexFunctions.run", NumLean.Tests.ComplexFunctions.run),
  ("ComplexPow.run", NumLean.Tests.ComplexPow.run),
  ("OfFnPow.run", NumLean.Tests.KernelLang.OfFnPow.run),
  ("OfFnScalarCapture.run", NumLean.Tests.KernelLang.OfFnScalarCapture.run),
  ("OfFnFrontEnd.run", NumLean.Tests.KernelLang.OfFnFrontEnd.run),
  ("OfFnFrontEnd.runInPlace", unsafe NumLean.Tests.KernelLang.OfFnFrontEnd.runInPlace),
  ("MachinePrec.run", NumLean.Tests.MachinePrec.run),
  ("ScalarRoundingEval.run", NumLean.Tests.ScalarRoundingEval.run),
  ("Lookup.run", NumLean.Tests.Lookup.run),
  ("Bucket.run", NumLean.Tests.Bucket.run),
  ("BucketScatter.run", NumLean.Tests.BucketScatter.run),
  ("Buffer.run", NumLean.Tests.Buffer.run),
  ("CompiledAgreement.run", NumLean.Tests.CompiledAgreement.run),
  ("IndexArray.run", NumLean.Tests.IndexArray.run),
  ("IndexArrayKernels.run", NumLean.Tests.IndexArrayKernels.run),
  ("IndexArrayPredicates.run", NumLean.Tests.IndexArrayPredicates.run),
  ("IndexArraySearch.run", NumLean.Tests.IndexArraySearch.run),
  ("SparseVector.run", NumLean.Tests.SparseVector.run),
  ("SparseVectorOps.run", NumLean.Tests.SparseVectorOps.run),
  ("Gather.run", unsafe NumLean.Tests.Gather.run),
  ("ScatterAdd.run", unsafe NumLean.Tests.ScatterAdd.run),
  ("SparseVectorAdd.run", NumLean.Tests.SparseVectorAdd.run),
  ("CooTensor.run", NumLean.Tests.CooTensor.run),
  ("CooTensorCompress.run", NumLean.Tests.CooTensorCompress.run),
  ("CooTensorCompress.runKernelApplies", unsafe NumLean.Tests.CooTensorCompress.runKernelApplies),
  ("CompressedPattern.run", NumLean.Tests.CompressedPattern.run),
  ("SparseMatrix.run", NumLean.Tests.SparseMatrix.run),
  ("CompressedOps.run", NumLean.Tests.CompressedOps.run),
  ("CompressedRaw.run", NumLean.Tests.CompressedRaw.run),
  ("CompressedConversion.run", NumLean.Tests.CompressedConversion.run),
  ("Product.run", NumLean.Tests.Product.run),
  ("IndexInteger.run", unsafe NumLean.Tests.IndexInteger.run),
  ("RadixSort.run", unsafe NumLean.Tests.RadixSort.run),
  ("CompressedKernels.run", unsafe NumLean.Tests.CompressedKernels.run),
  ("ProductKernels.run", unsafe NumLean.Tests.ProductKernels.run),
  ("BlockLayout.run", unsafe NumLean.Tests.BlockLayout.run),
  ("BlockProduct.run", unsafe NumLean.Tests.BlockProduct.run),
  ("BlockProductKernels.run", unsafe NumLean.Tests.BlockProductKernels.run),
  ("Diagonal.run", NumLean.Tests.Diagonal.run),
  ("Symmetry.run", NumLean.Tests.Symmetry.run),
  ("Submatrix.run", NumLean.Tests.Submatrix.run),
  ("Triangular.run", NumLean.Tests.Triangular.run),
  ("KernelLang.Host.EvalCompiled.runEvalCompiled", NumLean.Tests.KernelLang.Host.EvalCompiled.runEvalCompiled),
  ("KernelLang.Host.run", NumLean.Tests.KernelLang.Host.run),
  ("KernelLang.Host.runOps", NumLean.Tests.KernelLang.Host.runOps),
  ("KernelLang.Host.runInPlace", unsafe NumLean.Tests.KernelLang.Host.runInPlace),
  ("KernelLang.Host.runRing", NumLean.Tests.KernelLang.Host.runRing),
  ("KernelLang.Host.runGemmTile", NumLean.Tests.KernelLang.Host.runGemmTile),
  ("KernelLang.Host.runChunk", NumLean.Tests.KernelLang.Host.runChunk),
  ("KernelLang.Host.runGemvMat", NumLean.Tests.KernelLang.Host.runGemvMat),
  ("KernelLang.Host.runSelfGer", NumLean.Tests.KernelLang.Host.runSelfGer),
  ("KernelLang.Host.runSelfInPlace", unsafe NumLean.Tests.KernelLang.Host.runSelfInPlace),
  ("KernelLang.Host.runComplex", NumLean.Tests.KernelLang.Host.runComplex),
  ("KernelLang.Host.runComplexAuto", NumLean.Tests.KernelLang.Host.runComplexAuto),
  ("KernelLang.Host.runComplexInPlace", unsafe NumLean.Tests.KernelLang.Host.runComplexInPlace),
  ("KernelLang.Host.ScatterAdd.run", NumLean.Tests.KernelLang.Host.ScatterAdd.run),
  ("KernelLang.Host.Copy.run", NumLean.Tests.KernelLang.Host.Copy.run),
  ("KernelLang.Host.SemanticsStop.run", NumLean.Tests.KernelLang.Host.SemanticsStop.run),
  ("KernelLang.Host.Floor.run", NumLean.Tests.KernelLang.Host.Floor.run),
  ("KernelLang.Host.Fallbacks.run", NumLean.Tests.KernelLang.Host.Fallbacks.run),
  ("KernelLang.Host.OutputOffsets.run", unsafe NumLean.Tests.KernelLang.Host.OutputOffsets.run),
  ("Scan.run", NumLean.Tests.KernelLang.Scan.run),
  ("Counts.run", NumLean.Tests.Counts.run)]

/-- **The groups that run the reference semantics on purpose** (a launch without compiled code, which stops a
program unless `NUMLEAN_ALLOW_SEMANTICS=1`, `NumLean/Kernel/Run/Semantics.lean`): each runs in a child process with
the opt-in, its output forwarded. -/
def semanticsGroups : List String :=
  ["KernelLang.Host.Forged.run", "KernelLang.Host.run", "KernelLang.Host.runOps", "KernelLang.Host.runChunk",
    "KernelLang.Host.runComplex"]

/-- Runs the group `name` in a child process (this program, `NUMLEAN_TEST_GROUP=name`) with the opt-in. -/
def runChild (name : String) : IO Unit := do
  let app ← IO.appPath
  let env := #[("NUMLEAN_TEST_GROUP", some name), ("NUMLEAN_ALLOW_SEMANTICS", some "1")]
  let out ← IO.Process.output { cmd := app.toString, env := env }
  IO.print out.stdout
  IO.eprint out.stderr
  unless out.exitCode == 0 do
    throw <| IO.userError s!"the test group {name} (in a child process with NUMLEAN_ALLOW_SEMANTICS=1) exited with {out.exitCode}"

def main : IO UInt32 := do
  -- a case of `SemanticsStop` in a child process
  if let some c ← IO.getEnv "NUMLEAN_TEST_STOP_CASE" then
    NumLean.Tests.KernelLang.Host.SemanticsStop.child c
    return 0
  -- a child process of the parallel matrix product (`Tests/Kernel/Host/Par.lean`)
  if let some m ← IO.getEnv "NUMLEAN_TEST_PAR_CHILD" then
    NumLean.Tests.KernelLang.Host.Par.child m
    return 0
  -- a case of the host JIT in a child process (`Tests/Kernel/Host/JitCore.lean`)
  if let some c ← IO.getEnv "NUMLEAN_TEST_JIT_CHILD" then
    if c == "generic" then NumLean.Tests.KernelLang.Host.JitGeneric.caseGeneric
    else NumLean.Tests.KernelLang.Host.JitCore.child c
    return 0
  -- a case of the kernels compiled with a module (`Tests/Kernel/Host/JitRegister.lean`)
  if let some c ← IO.getEnv "NUMLEAN_TEST_JITREG_CHILD" then
    NumLean.Tests.KernelLang.Host.JitRegister.child c
    return 0
  -- a case of `@[jit_precompile]` (`Tests/Kernel/Host/JitPrecompile.lean`)
  if let some c ← IO.getEnv "NUMLEAN_TEST_JITPRE_CHILD" then
    NumLean.Tests.KernelLang.Host.JitPrecompile.child c
    return 0
  -- a case of the reported fall-backs (`Tests/Kernel/Host/Fallbacks.lean`)
  if let some c ← IO.getEnv "NUMLEAN_TEST_FALLBACK_CHILD" then
    NumLean.Tests.KernelLang.Host.Fallbacks.child c
    return 0
  -- a child of the group without the JIT (`Tests/Kernel/Host/JitOff.lean`)
  if let some c ← IO.getEnv "NUMLEAN_TEST_JITOFF_CHILD" then
    NumLean.Tests.KernelLang.Host.JitOff.child c
    return 0
  -- a child of the thread test of the prefix sums (`Tests/Kernel/Scan.lean`)
  if let some c ← IO.getEnv "NUMLEAN_TEST_SCAN_CHILD" then
    NumLean.Tests.KernelLang.Scan.child c
    return 0
  if let some g ← IO.getEnv "NUMLEAN_TEST_GROUP" then
    match groups.lookup g with
    | some act => act; return 0
    | none => IO.eprintln s!"no test group {g}"; return 2
  for (name, act) in groups do
    if semanticsGroups.contains name then runChild name else act
  IO.println "tests done!"
  return 0
