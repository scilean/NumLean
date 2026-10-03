module

public import Tests.AlgebraDeriving
public import Tests.BTupleFold
public import Tests.Bucket
public import Tests.BucketScatter
public import Tests.CCompiler
public import Tests.CCompilerIRSemantics
public import Tests.Complex64Vector
public import Tests.Complex64TensorAlgebraEval
public import Tests.DyadicInterval
public import Tests.ExternIn
public import Tests.Float32ArrayEval
public import Tests.Float64TensorAlgebraEval
public import Tests.Float64TensorAlgebraFailures
public import Tests.FloatTensor
public import Tests.FoldEmbedding
public import Tests.FoldFin
public import Tests.ForAllNotation
public import Tests.Gather
public import Tests.GaussianPivotEval
public import Tests.GradBench.Common
public import Tests.GradBench.Hello
public import Tests.GradBench.Lse
public import Tests.GradBench.Llsq
public import Tests.GradBench.Det
public import Tests.GradBench.Ode
public import Tests.GradBench.KMeans
public import Tests.GradBench.Gmm
public import Tests.GradBench.Lstm
public import Tests.GradBench.Ba
public import Tests.GradBench.Ht
public import Tests.GradBench.Saddle
public import Tests.GradBench.Particle
public import Tests.HTupleCoercions
public import Tests.HTupleGetElemTactic
public import Tests.HTupleProfileRefines
public import Tests.HTupleRangeIterators
public import Tests.HVector
public import Tests.HasFlatReprDeriving
public import Tests.HierarchyGraph
public import Tests.OrderInstances
public import Tests.NDArray
public import Tests.Lookup
public import Tests.RankZeroTensor
public import Tests.Ragged
public import Tests.ScalarArrays
public import Tests.ScalarRoundingEval
public import Tests.TBounds
public import Tests.TensorNotation
public import Tests.TupleOrderNotation
public import Tests.TypeclassPerformance
public import Tests.VectorRangeIterators
public import Tests.Visualize

@[expose] public section

def main : IO Unit := do
  NumLean.Tests.Complex64Vector.run
  NumLean.Tests.Complex64TensorAlgebraEval.run
  NumLean.Tests.Float64TensorAlgebraEval.run
  NumLean.Tests.ScalarRoundingEval.run
  NumLean.Tests.ScalarArrays.run
  NumLean.Tests.Lookup.run
  NumLean.Tests.Bucket.run
  NumLean.Tests.BucketScatter.run
  NumLean.Tests.GradBench.Hello.run
  NumLean.Tests.GradBench.Lse.run
  NumLean.Tests.GradBench.Llsq.run
  NumLean.Tests.GradBench.Det.run
  NumLean.Tests.GradBench.Ode.run
  NumLean.Tests.GradBench.KMeans.run
  NumLean.Tests.GradBench.Gmm.run
  NumLean.Tests.GradBench.Lstm.run
  NumLean.Tests.GradBench.Ba.run
  NumLean.Tests.GradBench.Ht.run
  NumLean.Tests.GradBench.GradientDescent.run
  NumLean.Tests.GradBench.Saddle.run
  NumLean.Tests.GradBench.Particle.run
  IO.println "tests done!"
