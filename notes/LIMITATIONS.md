# Known limitations

## L1 — Leaf type names are unrenameable builtins (open, revisit in Phase 2)

`OpaqueNames` removes the naming signal at the **block** level (`Thing`, `z`,
`z.0`) but cannot remove it at the **leaf** level: `nn.LayerNorm` and
`nn.Linear` are torch builtins and their `type(m).__name__` is fixed. Both
`Block` and `Thing` therefore expose the identical leaf sequence
`LayerNorm, Linear, Linear`.

Consequence: a discovery method that ignores block names and instead
pattern-matches the leaf sequence would score identically on `ToyTransformer`
and `OpaqueNames` and appear robust to naming, when it has in fact just found a
different naming signal one level down.

Does NOT affect Phase 1, which groups by `(parent_path, type_name)` and never
inspects leaf sequences. Becomes live in Phase 2 (activation_shape), which may
be tempted to use leaf structure as a tiebreak.

Fix when it matters: a fifth model whose leaves are custom `nn.Module`s wrapping
raw `F.linear` / `F.layer_norm`. Deliberately NOT built now.

## L2 — Zoo has no shape irregularity

All four models are `(B, S, D)` with constant `D=32`, no per-layer width change,
no `(S, B, D)` transposed convention, no attention. Shape-based discovery will
look more reliable against this zoo than it is in reality.

## L3 — torch.compile cannot execute in this environment

`torch.compile(...)(x)` fails with `InductorError: Compiler: cl is not found`
(no MSVC on PATH). Graph *capture* (`torch.export`, `fx.symbolic_trace`,
`dynamo.export`) all work, so Phase 3 is unaffected. Only end-to-end probing of
a compiled model is blocked.

## L4 — Hooks are assumed to fire exactly once per forward

Nothing in the zoo shares weights or loops a layer, so "one probe per layer in
layer order" is unambiguous here. Weight-tied or recurrent stacks would fire one
hook multiple times per forward and break the index contract.

## L5 - allclose assumes a single-tensor output  [CLOSED by equivalence.py]

Resolved: equivalence.flatten()/diff() handle tensors, tuples, dicts and
HF-style ModelOutput bundles, returning inf on mismatch rather than raising.
Phase 5 must route all output comparison through equivalence.diff. Original
text below.

## L5 (original) - allclose assumes a single-tensor output (Phase 1)

`module_tree.discover` compares `torch.allclose(baseline, probed)`. Any model
returning a tuple or a dataclass output raises. That is every HF checkpoint,
so this blocks the Phase 7 real-checkpoint tests (gpt2, bert-base-uncased,
Qwen2-0.5B). Fix before Phase 7; Phase 5 validation step (c) has the same shape.

## L6 - largest-group-wins is a heuristic (Phase 1)

A model with 12 attention heads as siblings and 4 layers picks the heads.
Nothing in the zoo tests this. Rank order is (size, depth, n_params).

## L7 - confidence formula's `expected` term is degenerate (Phase 1)

The spec says "start at group_size/expected" without defining `expected`.
Implemented as an optional `expected_layers=` caller hint, defaulting to the
found size (ratio 1.0). With no hint the term contributes nothing.

## L8 - the nesting rule is Phase 2's single load-bearing assumption

`activation.py` drops any candidate partition entirely nested inside another,
so `Block` beats `layers.0.fc2`. Measured: with the rule disabled, `fc2` ties
`Block` at 0.9 and sorts first, i.e. Phase 2 probes the MLP output instead of
the residual stream. The rule assumes the residual stream is readable at the
outermost module of the repeating unit. See notes/PHASE2_NOTES.md FP1.

## L9 - Phase 2 borrows the repeated-module count from the module tree

The count-match term (+0.25) uses `_groups()` from Phase 1. On a model where the
module tree finds no repeated structure, that term silently contributes 0 and
the decision margin narrows. Phase 2 is supposed to be the fallback for exactly
those models. Untested - no zoo model exercises it.

## L10 - attention rejection only catches square (B,H,S,S)

Cross-attention or KV-cached attention where the two trailing dims differ is not
rejected as an attention-score tensor.

## L11 - the fx fallback tier is never exercised (Phase 3)

torch.export succeeded on every zoo model that symbolic_trace could handle, plus
one it could not (ShapeBranch). No model reaches tier 2, so that code path is
implemented and ordering-tested but never actually run. Effectively untested.

## L12 - the first add in a stack can fall out of its own pattern group (Phase 3)

The window hash includes preceding ops; the first add has fewer, so it can hash
differently and be dropped. Visible on HiddenInForward (3 of 4 adds grouped).
Would silently drop layer 0 on a model that otherwise succeeds. Needs a targeted
test before trusting Phase 3 on real checkpoints.

## L13 - fx probes the module that OWNS the residual add, not the add (Phase 3)

Hooking layers.0 reads layers.0's output, which equals the add's output only
because Block.forward returns it directly. A block doing anything after the add
makes these different tensors, with no warning.

## L14 - residual add detection is string matching (Phase 3)

`"add" in str(node.target)` also matches addmm, add_, baddbmm. The shape and
arity checks filter them today, but this is not op identity.

## L15 - make_fx can report success and return a WRONG graph

Measured on CustomPyOp: make_fx returned a graph with the traced values baked in
as constants. It reproduces the traced input exactly and ignores every other
one. No error is raised. Any capture tier must be gated behind
equivalence.check() at level 2 or above. See notes/EQUIVALENCE_NOTES.md.

## L16 - equivalence sampling is not proof

Level 2 uses three randn*3 resamples; jvp/vjp use one random direction; vjp uses
.sum() as the loss. A capture wrong only on a narrow input region, or in a
direction orthogonal to the probe, would pass. Tolerance is fixed at
rtol=1e-4/atol=1e-5 and is wrong for fp16/bf16 (Phase 7 G4).

## L17 - torch.export defaults to strict=False, the weaker mode  [FIXED, patch 3.1]

Measured: inspect shows strict defaults to False. CustomPyOp fails on the
default and captures cleanly with strict=True. Phase 3 originally called only
the default and wrongly reported the model as uncapturable. Now all three tiers
are tried, strongest first, each gated by equivalence.check.

## L18 - perturbation validates ORDER, not IDENTITY

Writing at probe point i and observing which other points change gives a clean
triangular causality pattern, proving the points are causally chained in the
claimed order. But measured on AmbiguousShapes, the real stream and the side
branch produce IDENTICAL triangles - both are sequential chains. Perturbation
cannot say which chain is the residual stream. Do not sell it as the final
verifier.

## L19 - random inputs are not a test of input-dependence (Phase 4)

The dispatch stability check compared op positions on a random second input. A
model branching on x.sum() > 0 agrees with the original about half the time, so
the result was random. Fixed by always including -x as an alternate, which flips
any sign branch deterministically. Applies to any input-sensitivity check here,
including equivalence level 2.

## L20 - graph probes do not run on your model (Phase 4)

The make_fx tier probes a rewritten GraphModule; the original nn.Module is never
hooked. Anything depending on the original object - its own hooks, accelerate's
device_map hooks, module identity - will not see these probes. This is the
architectural cost of supporting module-less models.

## L21 - make_fx graphs are shape-specialised (Phase 4)

shape_general is False for every capture. Probes are valid only at the traced
shape; a different batch or sequence length requires re-capture. Phase 6 must
include the shape in the cache fingerprint.

## L22 - module_tree succeeds on AmbiguousShapes, and only a tiebreak keeps it right

CORRECTION. The Phase 2-4 notes, the README and the published architecture page
all stated module_tree FAILS on AmbiguousShapes. It does not - it returns ok=True
at 0.90. The model has two sibling groups of size 4 at the same depth:

    4x Block under 'layers'  params=33664
    4x Side  under 'side'    params=4224

Both are contiguous and parameterised, so both survive filtering. The tie is
broken by the third ranking key, parameter count, which happens to favour Block.
That is arithmetic, not evidence: a side branch with more parameters than the
real stack would be selected instead, at 0.90, and the chain would stop there and
never reach fx, which separates them on actual residual-add structure.

The 0.05 tie penalty is the only signal that anything was ambiguous. Options, in
order of preference: (1) refuse on an unbroken size tie the way activation_shape
does, (2) drop confidence far enough that the chain continues to fx.

Logged rather than silently patched, because changing it moves AmbiguousShapes
from module_tree to fx and rewrites Phase 5's chain table.

## L23 - the fingerprint sees structure, not behaviour (Phase 6)

Two models with identical module trees but different forward() bodies produce
the same fingerprint. Editing forward() without touching any module would serve
a stale cached config. Catching it needs a graph hash, which only exists for
capturable models.

## L24 - MIDDLEWARE_VERSION is manual (Phase 6)

Nothing derives it from the code. A behaviour change that should invalidate
every cached config will not, unless someone remembers to bump the constant.

## L25 - validation cannot detect a HALF answer (Phase 7)

NestedStack: module_tree returned 2 of 4 layers at 0.90 and all four Phase 5
validation checks passed - both probes fired, shapes agreed, output unchanged,
no residue. Validation verifies the probe points you found; it can say nothing
about the ones you missed. Fixed for this shape by requiring the winning group
to account for every module of its type, but the general weakness stands.

## L26 - a confidently wrong cheap method is never overruled (Phase 7)

The chain stops at the first validated success, so activation_shape, fx and
graph_probe all held the correct NestedStack answer and none of them ran.
AmbiguousShapes still shows the weak form: module_tree wins at 0.90 on a
parameter-count tiebreak (L22).

## L27 - encoder/decoder models are now refused by module_tree (Phase 7)

Side effect of the L25 fix. A model with enc(4) + dec(4) Blocks previously
picked enc at 0.90 - half the layers. It now refuses and the chain returns all
eight in execution order via activation_shape. Right for a sequential
enc->dec; a judgement call for true cross-attention encoder-decoders.

## L28 - hook registration order decides what a probe reads (Phase 7)

Measured: a foreign forward hook registered BEFORE ours runs first and can
rewrite the output; our probe then reads the rewritten value. That is exactly
what an accelerate device-move hook does under device_map="auto". Documented
fact, not an assumption - but the sharded-model half of G3 is still untested.
