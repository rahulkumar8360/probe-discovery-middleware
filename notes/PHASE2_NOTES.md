# Phase 2 — Activation Shape Fingerprinting

## What it does

One forward pass with hooks on every module (reusing Phase 1's `capture_shapes`,
which records **shape metadata only, never tensors**), then finds the recurring
`(B, S, D)` tensor that is the residual stream.

## Two stages, and why

Finding `(B, S, D)` tensors is easy. Deciding **which module** to probe is the
hard part: in `ToyTransformer` the signature `(rank 3, D 32)` occurs **13 times**
— every `LayerNorm`, every `fc2`, every `Block`, and `final_norm`. "Most
frequent" would return 13 probe points, not 4.

**Stage 1 — pick the signature** `(rank, D)`. Rejects rank-4 square trailing
pairs (attention scores) and penalises any `D` that is `4x` a more frequent
candidate (MLP intermediate).

**Stage 2 — pick which modules within it.** Partition the occurrences by type,
then drop any partition **entirely nested inside another**. `layers.0.fc2` sits
inside `layers.0`, so the `fc2` partition is dropped in favour of `Block`.

## Scoring

| term | weight |
|---|---|
| rank == 3 | +0.30 |
| occurrences evenly spread through call order | +0.20 × evenness |
| count matches the repeated-module count (or 2×) | +0.25 |
| D matches a frequently-recurring `nn.Linear` in/out width | +0.15 |
| D is 4× a more frequent candidate (MLP intermediate) | **−0.50** |

Rejected outright: fewer than 3 occurrences; rank-4 with a square trailing pair;
any partition nested inside another.

**The top candidate must beat the runner-up by `MARGIN = 0.15` or the method
returns `ok=False`.** Ceiling 0.80.

## False positives produced — all four, measured

The spec says document every one. These are real outputs, not hypotheticals.

### FP1 — `fc2` (Linear), the MLP output. **Would have been chosen.**

Measured with the nesting rule disabled:

```
Linear     sig=(3, 32) n=4 even=1.0 score=0.9    <- sorts FIRST
Block      sig=(3, 32) n=4 even=1.0 score=0.9
```

`fc2` emits the same shape, the same count, and the same perfect spacing as
`Block`, and scores **identically**. It is a *different tensor* — the MLP output
**before** the residual add. Every shape-based signal is blind to the difference.

Killed by the nesting rule, not by scoring. Without it Phase 2 either probes the
wrong tensor or refuses `ToyTransformer` as ambiguous. **This is the single load-
bearing rule in the phase**, and it rests on an assumption: that the residual
stream is readable at the outermost module of the repeating unit. A model whose
block returns something other than the residual stream would break it silently.
Test: `test_picks_outer_module_not_inner`.

### FP2 — `LayerNorm`, n=5, perfectly even. Survives, ranked second.

```
LayerNorm  sig=(3, 32) n=5 even=1.0 match=False score=0.65
```

Not nested (because `final_norm` sits at the root, so the partition is not
*entirely* inside `layers.*`) and perfectly evenly spaced. Only the
count-match term separates it from `Block` — 5 occurrences vs a repeated-module
count of 4. **The margin here is 0.25, and 0.25 is one term.** If a model had no
trailing norm, `LayerNorm` would be n=4 and tie with `Block`, and Phase 2 would
correctly refuse rather than guess.

### FP3 — `fc1` (Linear, D=128), the MLP intermediate. Correctly penalised.

```
Linear     sig=(3, 128) n=4 even=1.0 match=True mlp=True score=0.4
```

Rank 3, 4 occurrences, perfectly even, count matches — it looks like a layer
stack on every criterion except width. Only the `4×D` penalty (−0.50) demotes
it. Note it still scores 0.4, i.e. above zero: with a `MARGIN` check disabled and
no better candidate, this would pass.

### FP4 — `Side` vs `Block` in `AmbiguousShapes`. **Unresolvable, correctly refused.**

```
Block x4 scored 0.9, Side x4 scored 0.9 -> ok=False
```

Two parallel streams with identical shape, count, spacing, and depth. Shape
alone genuinely cannot separate them. This is not a near miss — the scores are
**exactly equal**, asserted by `test_margin_is_what_blocks_the_ambiguous_model`
so that any threshold tweak fails loudly rather than converting a refusal into a
coin flip.

## Result on the zoo

| model | Phase 1 | Phase 2 | note |
|---|---|---|---|
| ToyTransformer | 0.95 | 0.80 | both work; chain stops at Phase 1 |
| OpaqueNames | 0.95 | 0.80 | names irrelevant to both |
| **AttrStack** | **False** | **0.80** | **Phase 2 recovers what Phase 1 refused** |
| AmbiguousShapes | **0.90** | False | module_tree picks a stream by param-count tiebreak; activation refuses |
| HiddenInForward | False | False | no module fires at all |

`AttrStack` is why this phase exists. Phase 1 rejects it because its children are
named `block_a…block_d` instead of `0…3`; Phase 2 ignores names entirely and
recovers all four blocks **in call order**.

## Invariance sweep

B ∈ {1, 4} × S ∈ {8, 16} × D ∈ {32, 64} — 8 combinations, **one identical
answer**. `D` is read from the trailing dim, so it is invariant to batch and
sequence by construction; the test asserts it rather than assuming it.

## Limitations

- **L-P2.1 — the nesting rule is load-bearing and assumption-based.** See FP1.
  It assumes the residual stream is readable at the outermost module of the
  repeating unit. True for every standard transformer block; not guaranteed.
- **L-P2.2 — `LayerNorm` is separated by one term only.** See FP2. A model
  without a trailing norm makes this a tie.
- **L-P2.3 — `n_repeated` comes from `_groups`, i.e. from the module tree.**
  Phase 2 is meant to work when the module tree fails. On a model where
  `_groups` finds nothing, the count-match term silently contributes 0 and the
  margin narrows. Not tested — no zoo model exercises it.
- **L-P2.4 — evenness is measured in call-order index, not wall-clock or graph
  position.** A model with a variable number of sub-calls per block would look
  uneven and lose 0.20 for no real reason.
- **L-P2.5 — one forward pass, one input.** Same limitation as Phase 1: control
  flow that depends on input values is invisible here.
- **L-P2.6 — rank-4 rejection only catches square trailing pairs** `(B,H,S,S)`.
  Attention with `S != S` (cross-attention, KV cache) is not caught.
