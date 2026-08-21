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

## L5 - allclose assumes a single-tensor output (Phase 1, BLOCKER for Phase 7)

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
