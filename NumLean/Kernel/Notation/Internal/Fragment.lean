/-
Copyright (c) 2026 NumLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
module

public import NumLean.Kernel.Notation.Internal.Elab
public meta import NumLean.Kernel.Notation.Internal.Elab
public meta import Lean

/-!
# Fragments of the kernel notation: their table and the splice

A fragment (`kernel_frag`, `Notation/Syntax.lean`) is syntax: the names of its header and its statements, kept in
the environment extension `Elab.fragmentExt` under the name of a marker constant `f : Unit` (so that a splice finds
it as Lean finds a constant, through namespaces and `open`). `Elab.spliceAll` replaces each `splice% f(a, b)` of a
sequence of statements by the statements of `f`, the names of the header renamed to `a`, `b`, and the positions
moved to the splice. The elaborators of `kernel%` and `kernel_fn` run it before anything else.
-/

public meta section

namespace NumLean.KernelLang.Elab

open Lean Elab

/-- A fragment: the names of its header (parameters, then buffers) and its statements (a `kseq`). -/
structure Fragment where
  names : Array Name
  body : Syntax
deriving Inhabited

/-- The fragments, by the name of their marker constant. -/
initialize fragmentExt : SimplePersistentEnvExtension (Name × Fragment) (NameMap Fragment) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := fun m (n, f) => m.insert n f
    addImportedFn := fun ess => ess.foldl (fun m es => es.foldl (fun m (n, f) => m.insert n f) m) {} }

/-- The fragment of the marker constant `n`. -/
def findFragment? (env : Environment) (n : Name) : Option Fragment :=
  (fragmentExt.getState env).find? n

/-- `s` with the identifiers of `m` replaced (by the syntax given there, which keeps its own position) and every
other position moved to `ref` (synthetic, so that an error in a spliced statement is reported at the splice). -/
partial def substIdents (m : NameMap Syntax) (ref : Syntax) : Syntax → Syntax
  | .ident _ raw n pre =>
    match m.find? n with
    | some a => a
    | none => .ident (SourceInfo.fromRef ref) raw n pre
  | .atom _ v => .atom (SourceInfo.fromRef ref) v
  | .node _ k args => .node .none k (args.map (substIdents m ref))
  | .missing => .missing

/-- The atoms that open a form binding names: the statements `let`, `let mut`, `let (…)` and the loops, and the
expressions `sum%`, `vec%`, `mat%`. -/
def binderHeads : List String := ["let", "for", "for%", "sum%", "vec%", "mat%"]

/-- The names that `s` binds: the identifiers among the children of a form of `binderHeads` (also in a list of
names, `(i, j)`), except the one after `in`, which is the array a loop runs over (`for (i, x) in A[e]`). -/
partial def boundNames (s : Syntax) : Array Name := Id.run do
  let mut out : Array Name := #[]
  if let .node _ _ args := s then
    if let some (Syntax.atom _ v) := args[0]? then
      if binderHeads.contains v then
        let mut afterIn := false
        for a in args do
          match a with
          | .ident _ _ n _ => unless afterIn do out := out.push n
          | .node _ k xs =>
            if k == nullKind then
              for x in xs do
                if let .ident _ _ n _ := x then out := out.push n
          | _ => pure ()
          afterIn := match a with | .atom _ "in" => true | _ => false
    for a in args do out := out ++ boundNames a
  return out

/-- `stx` with every `splice% f(a, …)` in a sequence of statements replaced by the statements of the fragment `f`
(module documentation), also in the spliced statements. -/
partial def spliceAll (stx : Syntax) : Term.TermElabM Syntax := do
  if stx.getKind == ``kseq then
    let mut out : Array (TSyntax `kstmt) := #[]
    for it in seqItems ⟨stx⟩ do
      match it with
      | `(kstmt| splice% $f:ident($as,*)) =>
        let n ← try realizeGlobalConstNoOverloadWithInfo f
          catch _ => throwErrorAt f "unknown kernel fragment '{f.getId}' (declared with 'kernel_frag')"
        let some frag := findFragment? (← getEnv) n
          | throwErrorAt f "'{n}' is not a kernel fragment (declared with 'kernel_frag')"
        let as := as.getElems
        unless as.size == frag.names.size do
          throwErrorAt it m!"the fragment '{f.getId}' takes {frag.names.size} name(s) ({frag.names.toList}), \
            this gives {as.size}"
        -- a name given for the header must not be a local of the fragment: the fragment's own `let t` would take
        -- the place of the caller's `t` (the names are replaced without hygiene)
        let locals := (boundNames (← spliceAll frag.body)).filter (!frag.names.contains ·)
        for a in as do
          if locals.contains a.getId then
            throwErrorAt a m!"'{a.getId}' is a local of the fragment '{f.getId}': give it another name"
        let sub : NameMap Syntax := (frag.names.zip as).foldl (fun m (x, a) => m.insert x a.raw) {}
        let body ← spliceAll (substIdents sub it frag.body)
        out := out ++ seqItems ⟨body⟩
      | _ => out := out.push ⟨← spliceAll it.raw⟩
    return (← `(kseq| $[$out]*)).raw
  match stx with
  | .node info k args => return .node info k (← args.mapM spliceAll)
  | s => return s

end NumLean.KernelLang.Elab
