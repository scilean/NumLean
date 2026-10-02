module

public import Tests.GradBench.Common

@[expose] public section

namespace NumLean.Tests.GradBench.Hello

def square {R : Type u} [RingOps R] (x : R) : R := x * x

def run : IO Unit := do
  -- Independent hand calculation: 3.5 * 3.5 = 12.25.
  checkApprox "square(3.5)" 1e-12 (square 3.5) 12.25

end NumLean.Tests.GradBench.Hello
