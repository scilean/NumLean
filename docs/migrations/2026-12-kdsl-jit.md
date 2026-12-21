# Launches, registrations and axes (December 2026, for downstream packages)

What changes for code written against NumLean before this node (`docs/design/kernels.md`, "Finding compiled code" and "The language of
`kernel%`"). No value changes.

| Was | Is | What to do |
|---|---|---|
| a launch at a concrete scalar was inlined into its caller, with the interpreter | one call (`Host.Jit.launchNewImpl`, `launchImpl`), neither inlined nor specialised | `@[noinline, nospecialize]` on launching functions, put there for the compiler, can go; a check on the IR that looked for `launchOne` in a caller looks for `launchNewImpl` |
| a module with `@[jit_precompile]` held the C text of each kernel as a string | it holds the SHA-256 digest of the text | nothing; the module rebuilds, and the cache of the JIT compiles each kernel once more (the keys changed) |
| `Host.Jit.registerText key t text entry` | `Host.Jit.registerDigest key t entry`, `key` from `Host.Jit.textKey` | nothing, unless code called it: `kernel_precompile` and the attribute do |
| `Host.Jit.findAt body entry ts` | `Host.Jit.findAt body entry key ts` | the same |
| `let (u, v, ()) := k.runAllNew …` under `@[jit_precompile]`: "launches no kernel" | the kernel is found | projections written for the attribute can go |
| under `@[jit_precompile … (d := 1)]`, `if d = 1 then … else …` (also `bif`) had the kernels of both branches compiled | those of the branch taken, also when the condition is on a number computed from `d`, with `/`, `%` and functions too, or on the level of a state (`p.1 = 2`); so in a `match`, also when `d` is in one tuple or state with a launch. Both are still compiled where the condition or the pattern is not a number, a `Bool`, an enumeration or a constructor that is found, and where the number needs a recursion deeper than `maxRecDepth` or more than a hundredth of `maxHeartbeats` | nothing |
| in `for% a in [0:d] do let a := 1; … v[a]` the index was that of the loop, silently | it is the local; the name declared further inside is meant everywhere | a kernel with such names had the wrong component: check it |
| one budget of heartbeats for all choices of values of a `@[jit_precompile … (d := 1, 2, 3)]` | `maxHeartbeats` for each choice | attributes split for the limit can be one |
| `kernel%` had the axes written out | also `@[ib < nb, i[d] < e]`, `d` a Lean number | one kernel for every dimension, in the place of one per `d` or of divisions of `gid` |

The linter in a `lakefile.toml`: `[leanOptions]`, then `weak.linter.numlean.jitSites = true` **without quotes**. With
quotes the name has one component, and `weak.` hides that there is no such option.
