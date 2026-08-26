# Phase 7 — Robustness and failure analysis

Phase 7 is the phase that is supposed to find bugs, and it did — **two, on the
first run, both silent, both passing every existing validation check.**

## Four models added to complete the ten kinds

| # | kind | model |
|---|---|---|
| 1 | standard transformer | `ToyTransformer` |
| 2 | custom transformer | `AttrStack` |
| 3 | unusual module names | `OpaqueNames` |
| 4 | **nested ModuleList** | **`NestedStack`** (new) |
| 5 | **nn.Sequential** | **`SequentialStack`** (new) |
| 6 | **shared / weight-tied** | **`WeightTied`** (new) |
| 7 | hidden in forward() | `HiddenInForward` |
| 8 | ambiguous shapes | `AmbiguousShapes` |
| 9 | FX graph break | `DataDependentBranch` |
| 10 | **all must fail** | **`NothingToFind`** (new) |

Plus three extras: `ShapeBranch`, `CustomPyOp`, `OpaqueDynamic`. Thirteen total.

## Bug A — a fragment of a nested stack, returned as the whole stack

`NestedStack` holds `blocks.0.0`, `blocks.0.1`, `blocks.1.0`, `blocks.1.1` —
four layers, two levels deep. `module_tree` groups by `(parent, type)`, so it
found `2x Block under 'blocks.0'`, ranked it first, and returned:

```
module_tree      ok=True  conf=0.90  ['blocks.0.0', 'blocks.0.1']
```

**Two of four layers, at 0.90, and the chain stopped there.** Meanwhile:

```
activation_shape ok=True  0.80  all four
fx               ok=True  0.70  all four
graph_probe      ok=True  0.55  all four
```

Three methods had the right answer and none of them ran.

Every Phase 5 validation check passed: both probes fired, their shapes agreed,
the output was unchanged, and no hooks leaked. **Validation cannot detect a
half-answer** — it verifies the probes you found, never the ones you missed.

**Fix:** the winning group must account for every module of its type.

```python
same_type = sum(1 for _, mod in model.named_modules()
                if type(mod).__name__ == best["type_name"])
if same_type > best["size"]:
    return finalize(... "this group is a fragment of a nested or split stack")
```

Not a threshold tweak — a missing correctness condition.

### Side effect: encoder/decoder models are now refused by module_tree

A model with `enc` (4 Blocks) and `dec` (4 Blocks) previously reported a size tie
and picked `enc` at 0.90 — again, half the layers. It now refuses, and the chain
returns **all eight in execution order** via `activation_shape`:

```
['enc.0','enc.1','enc.2','enc.3','dec.0','dec.1','dec.2','dec.3']
```

For a sequential encoder→decoder that is right. For a true cross-attention
encoder-decoder, "all eight in one list" is a judgement call, not obviously
correct. Recorded rather than resolved.

## Bug B — one module holding two layer indices

`WeightTied` has three `Block` modules and applies four layers: `layers[0]` runs
twice. `activation_shape` counts *occurrences*, not modules, so it returned:

```
['layers.0', 'layers.1', 'layers.2', 'layers.0']
```

Index 0 and index 3 both hook `layers.0`. They would read the same tensor — the
last firing — and index 0's value would be silently overwritten.

`module_tree` already refuses this via its "fired more than once" check;
`activation_shape` had no equivalent. **Fix:** three lines, mirroring the rule
that already existed one module away.

```python
if len(set(paths[tname])) != len(paths[tname]):
    continue    # a module firing twice cannot occupy two layer indices
```

Now `module_tree`, `activation_shape` and `fx` all refuse, and `graph_probe`
handles it at 0.55 with four **distinct** graph nodes — correct, because each
application is a separate `add` node even when the weights are shared.

## The invariant both bugs violated

Added as a zoo-wide assertion:

```python
keys = [(p.name, p.meta.get("op_index")) for p in r.probe_points]
assert len(set(keys)) == len(keys)                     # no duplicates
assert [p.index for p in r.probe_points] == list(range(len(keys)))
```

Neither bug would have survived this test. It did not exist until Phase 7.

## Model 10 — the mandatory case

```
NothingToFind: all 4 methods refuse, chain says
               'No reliable probe points found.'
```

A single `nn.Linear`. No repetition, no residual add. `run_all=True` confirms
every method independently returns `ok=False` with empty probe points — a
candidate existing is not grounds to attach a probe.

## Sweeps

| axis | values | result |
|---|---|---|
| batch | 1, 4, 8 | same answer, `output_shape[0]` tracks batch |
| sequence | 8, 16, 128 | same answer, `output_shape[1]` tracks seq |
| hidden dim | 32, 64, 256 | same answer, `D` tracks the dim |
| dtype | bfloat16, float16 | discovery unaffected |
| attach/detach | 20 cycles x 2 models | 0 hooks before, 0 after |

## G3, the half that runs on CPU

`device_map="auto"` makes `accelerate` install **its own forward hooks** on the
same modules we probe. Two properties of that collision are testable without a
GPU, and both are now asserted:

**Detach removes only our handles.** 4 foreign + 4 ours = 8; after
`detach_probes` exactly the 4 foreign remain, and they still fire.

**Registration order decides what we read.** A foreign hook registered *first*
runs first and can rewrite the output; our probe then reads the rewritten value.
Asserted with a foreign hook that forces the output to 7.0 — our probe reads 7.0.

That is exactly the semantics of an `accelerate` device-move hook: **if it moves
the tensor before our probe runs, we see the post-move tensor.** Whether that is
desirable depends on what you are measuring, and it is now a documented fact
rather than an assumption.

The other half — a genuinely sharded model with a forced shard boundary — still
needs the GPU box.

## GPU section

G1 (device parity), G2 (VRAM leak, asserted not printed), G4 (fp16/bf16) and G5
(discovery cost vs one forward pass) are written and `skipif`-gated. On CPU:
`21 passed, 5 skipped`. Nothing hardcodes a device; every helper takes
`device="cpu"`.

## What was deliberately not done

The spec's real-checkpoint tests (`gpt2`, `bert-base-uncased`, `Qwen2-0.5B`)
were **dropped at the user's direction** — the target is opaque models, not
standard checkpoints. That leaves the zoo self-authored, which is the single
largest caveat on every result here and is stated first in `FINAL_REPORT.md`.
