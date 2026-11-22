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
public import Tests.Storage.BufferPushAt
public import Tests.SmallTensor.Basic
public import Tests.SmallTensor.Convert
public import Tests.IR.CodegenCheck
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
public import Tests.SmallTensor.Sum
public import Tests.Scalar.ComplexFunctions
public import Tests.Kernel.ComplexMapExpr
public import Tests.Interface.ComplexTensorKernelCoherence
public import Tests.IR.ComplexTensorKernelIR
public import Tests.Tensor.ComplexTensorMapEval
public import Tests.Tensor.ComplexTensorMap
public import Tests.Interface.ComplexTensorKernelLayouts
public import Tests.Storage.Complex64Buffer
public import Tests.Tensor.Complex32Tensor
public import Tests.Scalar.ComplexPow
public import Tests.Interface.Complex64TensorAlgebraEval
public import Tests.Interface.Complex64NativeKernels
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
public import Tests.Kernel.MapCompileImport
public import Tests.Kernel.MapExpr
public import Tests.Kernel.IR.Examples
public import Tests.Kernel.IR.PublicImports
public import Tests.Kernel.IR.SubstAt
public import Tests.Kernel.IR.SubstAtOf
public import Tests.Kernel.IR.Vcgen
public import Tests.Kernel.Notation.EditorInfo
public import Tests.Kernel.Notation.Errors
public import Tests.Kernel.Notation.Programs
public import Tests.Kernel.Notation.Tokens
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
public import Tests.Kernel.Run.InPlace
public import Tests.Kernel.Run.MultiOut
public import Tests.Kernel.Run.Fresh
public import Tests.Kernel.Run.Built
public import Tests.Kernel.Run.StoreArr
public import Tests.Kernel.Run.OutWidth
public import Tests.Kernel.Run.IntBuffers
public import Tests.Kernel.Run.Solver
public import Tests.Kernel.Scatter.AccessPatterns
public import Tests.Kernel.Scatter.FlatPatterns
public import Tests.Kernel.Scatter.Relations
public import Tests.Kernel.Scatter.RelationTheorems
public import Tests.Kernel.Lib.GemmTheorems
public import Tests.Kernel.Scatter.GridTheorems
public import Tests.Kernel.Scatter.TableTheorems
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
public import Tests.Kernel.Machine.IntRange
public import Tests.Kernel.Codegen.Kernels
public import Tests.Kernel.Codegen.Text
public import Tests.Kernel.Ring.TensorRingOps
public import Tests.Kernel.Complex.Util
public import Tests.Kernel.Complex.Update
public import Tests.Kernel.Complex.Products
public import Tests.Kernel.Complex.Instance
public import Tests.Kernel.Complex.Lanes
public import Tests.Kernel.Complex.LanesGemm
public import Tests.Kernel.Host.Util
public import Tests.Kernel.Host.Kernels
public import Tests.Kernel.Host.Launch
public import Tests.Kernel.Host.OpsRun
public import Tests.Kernel.Host.IR
public import Tests.Kernel.Host.Errors
public import Tests.Kernel.Host.Axioms
public import Tests.Kernel.Host.AxpySelfGerUtil
public import Tests.Kernel.Host.AxpySelfGer
public import Tests.Kernel.Host.ScatterAdd
public import Tests.Kernel.Host.Map
public import Tests.Kernel.Host.MapUser
public import Tests.Kernel.Host.Copy
public import Tests.Kernel.Host.GemvMatRun
public import Tests.Kernel.Host.DirectIR
public import Tests.Kernel.Host.EvalCompiled
public import Tests.Kernel.Host.ComplexAxioms
public import Tests.Kernel.Host.ComplexIR
public import Tests.Kernel.Host.ComplexRun
public import Tests.Kernel.Host.GemmTileAxioms
public import Tests.Kernel.Host.GemmTile
public import Tests.Kernel.Host.ReduceChunk
public import Tests.Kernel.Host.RingRun
public import Tests.Kernel.Host.TableLayouts
public import Tests.Kernel.Lib.GemmTile
public import Tests.Kernel.Machine.BoundAt
public import Tests.Kernel.Machine.ReduceChunk
public import Tests.Kernel.Ring.ReduceChunk
public import Tests.Scalar.FloatTensorRingOpsDiamonds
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
public import Tests.Tensor.Ragged
public import Tests.Algebra.BridgeRoundTrip
public import Tests.Algebra.RNormBridge
public import Tests.IR.AxpyCompiler
public import Tests.IR.ScalarCompareCompiler
public import Tests.Rounding.ScalarRoundingEval
public import Tests.Tactic.TBounds
public import Tests.Scalar.ToReal
public import Tests.Interface.TensorKernelBuffer
public import Tests.Tensor.TensorAlgebraLemmas
public import Tests.Interface.TensorKernelCoherence
public import Tests.IR.TensorKernelIR
public import Tests.IR.IdxIR
public import Tests.IR.TriangularIR
public import Tests.Interface.TensorKernelLayouts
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
public import Tests.Sparse.SparseVector
public import Tests.IR.SparseVectorIR
public import Tests.IR.GatherIR
public import Tests.Sparse.CooTensor
public import Tests.IR.CooTensorIR
public import Tests.Sparse.CsrMatrix
public import Tests.Sparse.CscMatrix
public import Tests.Sparse.Product
public import Tests.IR.CompressedIR
public import Tests.Tensor.CompressedSegmentLoop
public import Tests.IR.SparseProductIR
public import Tests.IR.SparseDiagonalIR
public import Tests.IR.SparseSymmetryIR
public import Tests.Sparse.Submatrix
public import Tests.IR.SparseSubmatrixIR
public import Tests.IR.SparseAccessIR
public import Tests.Sparse.Bridge
public import Tests.IR.BlockProductIR
public import Tests.SmallTensor.BlockLayout
public import Tests.Sparse.BlockProduct
public import Tests.Storage.UnsafeStorage
public import Tests.Storage.IndexArrayRun
public import Tests.Storage.IndexArrayKernelsRun
public import Tests.Storage.IndexArrayPredicatesRun
public import Tests.Storage.IndexArraySearchRun
public import Tests.Sparse.SparseVectorRun
public import Tests.Sparse.SparseVectorOpsRun
public import Tests.Tensor.GatherRun
public import Tests.Sparse.SparseVectorAddRun
public import Tests.Storage.IndexIntegerRun
public import Tests.Sparse.CooTensorRun
public import Tests.Tensor.RadixSortRun
public import Tests.Sparse.CooTensorCompressRun
public import Tests.Tensor.CompressedPatternRun
public import Tests.Sparse.CsrMatrixRun
public import Tests.Sparse.CompressedOpsRun
public import Tests.Sparse.CompressedRawRun
public import Tests.Sparse.CscMatrixRun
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

@[expose] public section

def main : IO Unit := do
  NumLean.Tests.Complex64Buffer.run
  NumLean.Tests.Complex64TensorAlgebraEval.run
  NumLean.Tests.Complex64NativeKernels.run
  NumLean.Tests.GemmBatchConj.run
  NumLean.Tests.BatchConjMatMul.run
  NumLean.Tests.RankZeroKernels.run
  NumLean.Tests.LayoutWalkKernels.run
  NumLean.Tests.SliceRangeOps.run
  NumLean.Tests.CopySliceContiguous.run
  NumLean.Tests.Float64TensorAlgebraEval.run
  NumLean.Tests.MatMulNoFill.run
  NumLean.Tests.ViewMatMul.run
  NumLean.Tests.Axpy.run
  NumLean.Tests.IntegerTensors.run
  NumLean.Tests.Complex32Tensor.run
  NumLean.Tests.RealOnComplexEval.run
  NumLean.Tests.FloatLiterals.run
  NumLean.Tests.InverseTrig.run
  NumLean.Tests.RealFunctions.run
  NumLean.Tests.ComplexFunctions.run
  NumLean.Tests.ComplexPow.run
  NumLean.Tests.MachinePrec.run
  NumLean.Tests.ScalarRoundingEval.run
  NumLean.Tests.Lookup.run
  NumLean.Tests.Bucket.run
  NumLean.Tests.BucketScatter.run
  NumLean.Tests.Buffer.run
  NumLean.Tests.IndexArray.run
  NumLean.Tests.IndexArrayKernels.run
  NumLean.Tests.IndexArrayPredicates.run
  NumLean.Tests.IndexArraySearch.run
  NumLean.Tests.SparseVector.run
  NumLean.Tests.SparseVectorOps.run
  unsafe NumLean.Tests.Gather.run
  NumLean.Tests.SparseVectorAdd.run
  NumLean.Tests.CooTensor.run
  NumLean.Tests.CooTensorCompress.run
  unsafe NumLean.Tests.CooTensorCompress.runKernelApplies
  NumLean.Tests.CompressedPattern.run
  NumLean.Tests.CsrMatrix.run
  NumLean.Tests.CompressedOps.run
  NumLean.Tests.CompressedRaw.run
  NumLean.Tests.CscMatrix.run
  NumLean.Tests.CompressedConversion.run
  NumLean.Tests.Product.run
  unsafe NumLean.Tests.IndexInteger.run
  unsafe NumLean.Tests.RadixSort.run
  unsafe NumLean.Tests.CompressedKernels.run
  unsafe NumLean.Tests.ProductKernels.run
  unsafe NumLean.Tests.BlockLayout.run
  unsafe NumLean.Tests.BlockProduct.run
  unsafe NumLean.Tests.BlockProductKernels.run
  NumLean.Tests.Diagonal.run
  NumLean.Tests.Symmetry.run
  NumLean.Tests.Submatrix.run
  NumLean.Tests.Triangular.run
  NumLean.Tests.KernelLang.Host.EvalCompiled.runEvalCompiled
  NumLean.Tests.KernelLang.Host.run
  NumLean.Tests.KernelLang.Host.runOps
  unsafe NumLean.Tests.KernelLang.Host.runInPlace
  NumLean.Tests.KernelLang.Host.ScatterAdd.run
  NumLean.Tests.KernelLang.Host.MapK.run
  NumLean.Tests.KernelLang.Host.MapUser.run
  NumLean.Tests.KernelLang.Host.Copy.run
  IO.println "tests done!"
