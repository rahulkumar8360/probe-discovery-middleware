# Phase 4 — Graph-node probes for module-less models

## Why this phase exists

`HiddenInForward` writes its arithmetic inline in `forward()`:

```python
for w1, w2 in zip(self.w_in, self.w_out):
    x = x + torch.relu(x @ w1) @ w2
```

Four layers, no layer objects. Phase 1 finds nothing to hook, Phase 2 sees no
module fire, and Phase 3 *finds the residual adds* but they belong to no module.
All three are correct to refuse: a forward hook needs a module, and there is
none.

Phase 4 changes what a probe point is. Instead of hooking a module, it probes
the **graph node**.

## Two tiers

| tier | mechanism | probe name | works when |
|---|---|---|---|
| `make_fx` | graph surgery on a `GraphModule` | `add_2` — stable, cacheable | the model can be traced |
| `TorchDispatchMode` | runtime op interception | `""` + op index | the model merely *runs* |

`make_fx` is preferred: it yields a connected graph and stable node names.
Dispatch is the true last resort — it sees everything, but op position is the
only identity it can offer, and that is not a module path.

## Result on the zoo

| model | mt | act | fx | **graph_probe** | via |
|---|---|---|---|---|---|
| ToyTransformer | 0.95 | 0.80 | 0.70 | 0.55 | make_fx |
| OpaqueNames | 0.95 | 0.80 | 0.70 | 0.55 | make_fx |
| AttrStack | fail | 0.80 | 0.70 | 0.55 | make_fx |
| AmbiguousShapes | 0.90 | fail | 0.70 | 0.55 | make_fx |
| ShapeBranch | 0.95 | 0.80 | 0.70 | 0.55 | make_fx |
| **HiddenInForward** | fail | fail | fail | **0.55** | **make_fx** |
| CustomPyOp | 0.95 | 0.80 | 0.70 | 0.55 | dispatch |
| DataDependentBranch | 0.95 | 0.80 | fail | 0.50 | dispatch |
| **OpaqueDynamic** | fail | fail | fail | **0.50** | **dispatch** |

**Every model in the zoo now gets probe points.** The two nothing else reaches —
`HiddenInForward` and `OpaqueDynamic` — are handled here.

(The `AmbiguousShapes` module_tree entry reads 0.90, not a failure — see L22 in
LIMITATIONS.md. Earlier drafts of this table wrongly showed it as failing.)

## The equivalence gate finally fires

Through Phases 1–3 the gate never rejected anything. Here it does:

```
CustomPyOp:
  tier rejected: make_fx: make_fx captured but failed equivalence at
                 multi_input (outputs differ on a new input)
  -> fell through to dispatch, still ok
```

`make_fx` returned a graph with no error and the traced values baked in as
constants. Without the gate, Phase 4 would have inserted probes into a graph
that ignores its input and reported success at 0.55.

## Three bugs found while building this

### 1. The window hash was keyed on per-layer parameter names

Every `make_fx` capture failed with *"no repeated op-window pattern"*:

```
window: ['aten.t.default', 'get_attr:_param_constant5',  'aten.addmm', ..., 'add']
window: ['aten.t.default', 'get_attr:_param_constant11', 'aten.addmm', ..., 'add']
```

`_param_constant5` vs `_param_constant11` — unique per layer, so no two windows
ever matched. Fixed by `_window_key`: only `call_function`/`call_method` targets
are meaningful, everything else hashes as its op kind. Phase 3 was unaffected
because `export` lifts parameters to placeholders rather than `get_attr`.

### 2. The stability check recorded its own input generation

```python
with tr2:
    model(*tuple(torch.randn_like(t) for t in example_inputs))
```

`randn_like` is itself a dispatched op, so it landed in the trace and shifted
every op position by one — reporting **every** model as position-unstable.
Alternates are now built outside the mode.

### 3. The stability check was flaky by design

With random alternates, a model branching on `x.sum() > 0` agrees with the
original about half the time, so `DataDependentBranch` reported stable or
unstable at random. Fixed by always including **`-x`** as an alternate, which
flips any sign branch deterministically.

That third one matters beyond this phase: **random inputs are not a test of
input-dependence.** An adversarial input is.

## What `position_stable` means

```
DataDependentBranch  False    branches on x.sum() > 0
CustomPyOp           True
OpaqueDynamic        False    branches on x.sum() > 0
```

When false, the op index is not a usable identity — the same probe point lands
somewhere else on the next input, so **the config cannot be cached**. Phase 6
must refuse to cache these. Costs 0.05 confidence.

## `insert_probes(..., store=)`

Discovery calls it with `store="shape"` so a discovery pass records metadata only
and can never retain activation memory. Phase 5's `attach_probes` calls it with
`store="tensor"`, because reading the activation is the entire point of a live
probe. The distinction is deliberate: the metadata-only rule applies to
discovery, not to attached probes.

## Limitations

- **L-P4.1 — probes run on a rewritten copy, not your model.** The `make_fx`
  tier returns a `GraphModule`; the original `nn.Module` is never hooked
  (asserted by `test_original_model_is_left_clean`). Anything relying on the
  original object's identity, its own hooks, or `device_map` placement will not
  see these probes.
- **L-P4.2 — `make_fx` graphs are shape-specialised.** `shape_general` is
  `False` for every capture. Probes are valid only at the traced shape; a
  different batch or sequence length needs a re-capture.
- **L-P4.3 — dispatch probes have no name.** `name=""`, identity is the op
  index. Not cacheable when `position_stable` is false, and even when true it is
  a position, not a path.
- **L-P4.4 — dispatch taxes every op.** `_Trace` intercepts all ~44 ops to find
  4 adds. Fine on toy models; on a real model this is thousands of Python calls
  per forward pass. Not measured.
- **L-P4.5 — `insert_probes` cannot use a lambda.** FX raises
  `RuntimeError: Unable to represent lambda` during `recompile()`. The nested
  `def record` is required, not a style choice.
- **L-P4.6 — the graph-vs-hook cross-check compares shapes, not values.**
  `test_graph_probes_read_the_same_tensor_as_module_hooks` asserts the shapes
  agree. Values agree in practice but are not asserted; a stronger check would
  compare tensors element-wise.
