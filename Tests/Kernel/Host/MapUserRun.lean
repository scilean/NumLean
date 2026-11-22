module

public import Tests.Kernel.Host.MapUser

/-!
# The test program of the maps written as a user writes them

`Tests/Kernel/Host/run.sh Tests.Kernel.Host.MapUserRun` builds and runs it: the checks of
`Tests/Kernel/Host/MapUser.lean` in a compiled program. They are also run by the `main` of `Tests.lean`.
-/

public section

/-- The checks of the maps written as a user writes them. -/
def main : IO Unit := NumLean.Tests.KernelLang.Host.MapUser.run
