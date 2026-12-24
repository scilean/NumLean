# The conditions of a launch are alternatives (December 2026, for downstream packages)

`Kernel.boundsWhen` runs the bounds analysis up to four times and used to join the conditions of the runs into one
conjunction, which could have tens of thousands of conditions. It now returns the list of each run; a launch is in bounds
when all the conditions of one list hold (`docs/design/kernels.md`, "Alternatives, not one conjunction").

| Before | Now |
|---|---|
| `Kernel.boundsWhen k lz : Option (List InBounds.Cond)` | `Option (List (List InBounds.Cond))` |
| `Kernel.GuardedConds.conds`, `Host.Plan.conds : Option (List InBounds.Cond)` | `Option (List (List InBounds.Cond))` |
| `k.condsHold (cs : List InBounds.Cond) params …` | `k.condsHold (alts : List (List InBounds.Cond)) params …`: one of the lists holds |
| `(h : k.boundsWhen lz = some cs)` in `Kernel.Lemmas.…_of_boundsWhen`, `one_le_of_mem_positiveParams` | the same with `alts` in the place of `cs`, passed on to `condsHold` as before |
| `InBounds.Cond.or`, `InBounds.orConds`, `InBounds.orAll` and their lemmas | deleted; `InBounds.weakest` drops a list that implies another one |

Code that stores the result of `boundsWhen` and passes it to `condsHold` (the plan of a device launch) changes the type of
the field and nothing else. `Kernel.inBounds`, `Kernel.launchInBounds`, `Kernel.positiveParams`, `Host.verdict` and the
theorems about them keep their statements. The C of an entry differs for a kernel with several lists, so its registration is
made again with the module.
