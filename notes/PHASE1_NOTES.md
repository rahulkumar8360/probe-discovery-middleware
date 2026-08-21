# Phase 1 — Module Tree Discovery

## What it does

Walks `model.named_modules()`, groups siblings by `(parent_path, type_name)`,
filters to groups that look like a layer stack, ranks the survivors, then
*verifies* the winner by attaching real hooks and confirming the model output is
unchanged.

Grouping is by `(parent_path, type_name)`, **not by depth**. `encoder.layers.0`
and `decoder.layers.0` share a depth and a type but are different stacks; keying
on the parent path keeps them apart.

## Filter (step 3) — all three must hold

| gate | rejects |
|---|---|
| `>= 2` members | one-off modules |
| child names are contiguous integers `0..n-1` | `AttrStack` (`block_a`…`block_d`), `ModuleDict`, holes like `{0,1,3}` |
| members have parameters | activation/dropout stacks |

The contiguity gate is strict: `sorted(idx) == range(n)`. A `ModuleDict` keyed
`{"0","1","3"}` parses as ints but has a hole, and treating it as a 3-layer stack
would silently mislabel layer 3 as index 2.

## Ranking (step 4)

`(size, depth, n_params)` descending. Size first because a layer stack is the
largest repeated structure in almost every transformer; depth second because
nested stacks are more specific than shallow ones; parameters last as a
tiebreak. **A remaining size tie is reported as a warning and costs 0.05** — it
is suspicious, not fatal. See `test_ranking_prefers_deeper_on_a_size_tie`.

## Verification

1. One clean forward pass -> baseline output + call-order records.
2. Every candidate must appear in the records (**fired**), exactly **once**
   (no weight sharing / loops, or `index` is meaningless).
3. Every output must be rank-3 with a **constant trailing dim**.
4. `torch.allclose(baseline, probed)` — hooks must not change the output.
5. `assert_no_hooks(model)` after every pass.

Hooks are removed in a `finally`, so a mid-verification exception cannot leave
the model instrumented. Verified across all four models, including both failure
paths, by `test_no_leaked_hooks`.

## Confidence

`min(group_size / expected, 0.95) - 0.05 * len(warnings)`.

`expected` defaults to the found group size (ratio 1.0 -> ceiling 0.95). An
optional `expected_layers=` argument lets a caller who knows the layer count
express disagreement: `ToyTransformer` with `expected_layers=8` returns 0.45,
below threshold, `ok=False`. **This reading of "group_size/expected" is an
interpretation** — the spec did not define `expected`, and with no hint the
formula is degenerate. Flagged for review.

## Result on the zoo

| model | ok | conf | reason |
|---|---|---|---|
| ToyTransformer | True | 0.95 | `4x Block under 'layers'` |
| OpaqueNames | True | **0.95** | `4x Thing under 'z'` |
| AttrStack | False | 0.00 | closest candidate rejected: names not contiguous |
| HiddenInForward | False | 0.00 | no submodule fired; all inline in `forward()` |

**`OpaqueNames` scoring identically to `ToyTransformer` is the headline finding.**
`module_tree` does not read names — it reads structure. Names appear in the
output as evidence, never as input to the decision. The zoo was built to make
this falsifiable: the two models are isomorphic except for identifier strings.

## Known limitations

- **L-P1.1 (the spec's own):** the module tree only exposes registered
  `nn.Module` objects. It cannot see tensor ops written directly inside
  `forward()`. `HiddenInForward` is unreachable by this method by construction —
  that is Phase 2/3/4's job, not a bug here.
- **L-P1.2:** largest-group-wins is a heuristic. A model with 12 attention heads
  as siblings and 4 layers would pick the heads. Nothing in the zoo tests this.
- **L-P1.3:** "fired exactly once" is checked on a *single* forward pass with
  *one* input. A model whose control flow depends on input values could pass
  here and break later.
- **L-P1.4:** `torch.allclose(baseline, probed)` assumes the output is a single
  tensor. Any model returning a tuple or a dataclass output — i.e. every HF
  checkpoint — raises here. **Blocker for the Phase 7 real-checkpoint tests
  (`gpt2`, `bert-base-uncased`, `Qwen2-0.5B`); must be fixed before then.**
- **L-P1.5:** the `expected` term in the confidence formula is degenerate
  without a caller hint (see above).

## Shared helpers exported for Phase 2

Phase 2 is instructed to reuse these rather than write new ones:

- `capture_shapes(model, example_inputs, modules=None)` -> `(output, records)`.
  Hooks every module by default. Records **shape metadata only**, never the
  tensors, so nothing retains activation memory after the pass. Records carry
  `order`, `name`, `type_name`, `shape`, `rank`, `D`.
- `remove_hooks(handles)` — idempotent.
- `assert_no_hooks(model)` — post-condition check.
