# Work-group values, tile independence, several outputs (December 2026, for downstream packages)

What a downstream proof can now take from NumLean instead of its own stand-ins (`docs/design/kernels.md`,
"Work-group programs that proofs read"). Everything is new; nothing that existed changes, except that the steps of
`derive_steps` unfold by `simp only [k.stepI]` also in the module that derives them (a `delta k.stepI` keeps
working).

| Stand-in (Lanyon, K5) | Library | Notes |
|---|---|---|
| the value of a work-group launch not proved (GAPS group-value) | `Prog.Lemmas.out_eval_share`, `get_sh_step_of_owner`, `Kernel.Lemmas.mem_outStores_of_group` with `getElem_runNew_of_store` | the shape *compute, share, use*; one lemma per step, statements about one work item (`Tests/Kernel/Run/GroupStage.lean`, `stageG_group`, `stageG_value`) |
| `Spec.independent_of_gKeys` (`Euler/Internal/Spec/StageGroup.lean`) | `Kernel.Lemmas.independent_of_tileKeys` with `Kernel.tileKeys L w n` | `L - 1` cells of `w` scalars per group of `L`; the keys from the group equation of the value proof (`stageG_independent`, 8 lines) |
| race-freedom keys by `simp` over the stored values | `Stmt.Lemmas.sharedKeysAll_writes`, `Prog.Lemmas.stepSafe_of_storeKeys` | `Write.sharedKeysAll (s.writes c ρ) = s.storeKeys c shared.length ρ`: the index expressions only |
| three outputs as a work-group program (`subCurlEMultiG`, ≈ 95 lines of proofs) | `ElemKernel.runSplit`, `runSplitInPlace` of a per-element kernel returning `real[m]` | independence free, in place by `decide` (`ElemKernel.Lemmas.inPlaceAll_split`), values `getElem_runSplit`, `getElem_runSplitInPlace` (`Tests/Kernel/Run/ElemSplit.lean`) |
| a constant group size so that a launch finds its compiled program (`subCurlEMultiK := subCurlEMultiG 256`) | `(Kernel.memo stageG L).runNew …` | one kernel object per process and `L`; logically `stageG L` (`rfl`) |
