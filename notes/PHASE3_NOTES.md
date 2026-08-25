# Phase 3 — FX / Export Graph Discovery

## What it does

Capture the computation graph, find the repeated **residual-add** pattern, and
map those nodes back to hookable modules via `node.meta["nn_module_stack"]`.

This is the first method that looks at what the model *computes* rather than how
it is *organised*, which is why it separates cases the first two cannot.

## Capture: three tiers, each verified (updated by patch 3.1)

| tier | when it wins |
|---|---|
| `torch.export.export(strict=True)` | strongest; the only tier that captures `CustomPyOp` |
| `torch.export.export(strict=False)` | the library default, and the *weaker* mode |
| `torch.fx.symbolic_trace` | fallback |

**`torch.export.export` defaults to `strict=False`.** Verified:

```
inspect.signature(torch.export.export).parameters["strict"].default is False
```

The original Phase 3 only ever called the default, and so reported `CustomPyOp`
as uncapturable. It is not - `strict=True` captures it cleanly and it now yields
4 probe points. That was a bug in this phase, not a limit of the tool.

**Every tier is gated by `equivalence.check(..., deep=False)`.** A capture that
succeeds is not a capture that is correct; a tier that reproduces only the
traced input is rejected and we fall through. Which tier won is recorded in
`warnings[0]` and every probe point's `meta["captured_by"]`.

**Measured: tiers 2 and 3 never fire.** `export(strict=True)` captures every zoo
model that is capturable at all. No model is capturable by `strict=False` or
`symbolic_trace` but not by `strict=True`. Both lower tiers are implemented and
ordering-tested, but never actually used — see L-P3.4.

## The bridge back to a hook

`torch.export` decomposes everything to aten ops, so there are **no
`call_module` nodes at all** — the graph is 21 `call_function` nodes and 27
placeholders. The only link from a graph node to something hookable is
`nn_module_stack`:

```
aten.add.Tensor   (2,7,32)   ->  nn_module_stack  ->  layers.0
```

The last entry of that stack is the innermost owning module. If it is absent or
empty, **the method refuses** rather than guessing an owner. That is the whole
of `HiddenInForward`'s failure and it is the correct outcome.

## Residual add detection

An `add` node counts only if **both** inputs are non-constant tensor nodes of
the **same shape**. That excludes bias adds (one side constant) and broadcast
adds. Then a window of the `WINDOW=4` preceding op targets plus the add itself
is hashed; the largest group of adds sharing a hash is the layer pattern, and
its stride regularity is checked.

The window hash is what excludes `AmbiguousShapes`' final `x + aux` add — it is
a genuine two-tensor same-shape add, but its surrounding ops differ from the
four in-block adds, so it lands in a different hash group.

## Result on the zoo

| model | module_tree | activation | **fx** | note |
|---|---|---|---|---|
| ToyTransformer | 0.95 | 0.80 | 0.70 | all three agree on names |
| OpaqueNames | 0.95 | 0.80 | 0.70 | |
| AttrStack | False | 0.80 | 0.70 | |
| **AmbiguousShapes** | **0.90** | **False** | **0.70** | mt succeeds on a tiebreak; fx separates it on evidence |
| **ShapeBranch** | 0.95 | 0.80 | **0.70** | symbolic_trace would fail |
| HiddenInForward | False | False | **False** | captured, not attributable |
| **CustomPyOp** | 0.95 | 0.80 | **0.70** | **needs strict=True** |
| DataDependentBranch | 0.95 | 0.80 | **False** | all three tiers fail |

### AmbiguousShapes is the headline

Phase 2 refused it: `Block` and `Side` scored **exactly equal** on every
shape-based signal. Phase 3 resolves it, because only the real residual stream
contains a **residual add** — `Side` is `tanh(linear(x))`, no add. Shape cannot
see this; the graph can.

```
picked ['layers.0','layers.1','layers.2','layers.3'], not side.*
```

This is the concrete argument for having four levels rather than two.

### Capture succeeded ≠ layers identified

The spec demands these be reported separately. `HiddenInForward`:

```
captured 26 nodes {'placeholder': 9, 'call_function': 16, 'output': 1},
3 repeated residual adds found, but 3 have no nn_module_stack entry -
the adds are not owned by any submodule, so they cannot be hooked
```

Capture worked perfectly. The residual adds were even *found*. There is simply
no module to hang a hook on, because the arithmetic is inline in `forward()`.
`warnings` carries the capture success; `reason` carries the identification
failure. Asserted by `test_capture_and_identification_reported_separately`.

Note it reports **3** repeated adds, not 4: the first add's preceding-op window
differs (nothing precedes it), so it falls into a different hash group. Harmless
here since the method fails anyway, but see L-P3.3.

## Limitations

- **L-P3.1 — `nn_module_stack` is the only bridge, and it is optional metadata.**
  Nothing guarantees it is populated. When absent we refuse; the spec explicitly
  forbids inventing a mapping, and we don't.
- **L-P3.2 — the probe point is the module that *owns* the add, not the add.**
  Hooking `layers.0` reads `layers.0`'s output, which happens to equal the
  residual add's output because `Block.forward` returns it. A block that did
  anything after the add would make these two different tensors, silently.
- **L-P3.3 — the first add in a stack can fall out of its own pattern group**,
  because it has fewer preceding ops to hash. Visible on `HiddenInForward`
  (3 of 4). On a model where identification otherwise succeeds this would silently
  drop layer 0. Not currently triggered by any passing model; needs a targeted
  test before this is trusted on real checkpoints.
- **L-P3.4 — tiers 2 and 3 are never exercised, and the equivalence gate never
  fires.** `export(strict=True)` captures everything capturable, so `strict=False`
  and `symbolic_trace` are implemented and ordering-tested but never used. Every
  tier that captures also passes equivalence, so the gate has never rejected
  anything *in this phase*. It matters in Phase 4, where `make_fx` is measured to
  produce confidently-wrong graphs.
- **L-P3.5 — `_residual_adds` matches on `"add" in str(target)`.** That also
  matches `addmm`, `add_`, `baddbmm`. Currently harmless because the shape and
  arity checks filter them, but it is string matching, not op identity.
- **L-P3.6 — `DataDependentBranch` is handled trivially by Phases 1 and 2**
  (0.95 and 0.80), so in the real fallback chain it never reaches Phase 3. It
  exists to test *this* phase's failure path, not to represent a model the
  middleware cannot handle. (`CustomPyOp` was in this category until patch 3.1;
  it now succeeds here at 0.70.)
- **L-P3.7 — the only genuinely unhandled zoo model is `HiddenInForward`.** All
  three methods fail it, and correctly: its arithmetic is inline in `forward()`
  so no module exists to hook. Solving it requires probing graph nodes rather
  than modules — Phase 4.
