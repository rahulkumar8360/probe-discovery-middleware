# Equivalence checking

## Why this exists

A capture that "succeeds" is not a capture that is correct.

`make_fx` returned a graph for `CustomPyOp` with no error. The graph runs,
returns the right shape, and **ignores its input** - the numpy round-trip broke
the proxy chain, so the traced values were baked in as constants. Nothing in the
capture API reports this.

That is the failure mode this module exists to catch, and it is exactly the kind
that reaches production: no crash, plausible numbers, silently wrong.

## The four levels

| level | what it compares | catches |
|---|---|---|
| 1 `forward` | same input -> same output | an outright wrong candidate |
| 2 `multi_input` | **new values**, same shapes | **baked-in constants** |
| 3 `jvp` | local response to a perturbation | forward-identical impostors |
| 4 `vjp` | backward / gradient behaviour | wrong gradient path |

**Level 2 is the gate.** `ok` is `level >= 2` - activation equivalence is
mandatory. Levels 3 and 4 raise confidence, they do not gate, because a probe
that only reads forward activations does not need derivative equivalence. If
probes are ever used for attribution or steering, raise the gate to 4.

## Measured: why each level is needed

### Level 1 alone is not sufficient

```
CustomPyOp:  diff(model(x), graph(x)) == 0.0     <- level 1 PASSES
             caught at multi_input, max 27.5
```

Of course level 1 passes - `make_fx` traced on that exact input, so it
reproduces it perfectly. Testing the input you traced on proves nothing.

### Level 3 catches what no amount of forward testing can

A `detach()` produces a candidate that is forward-perfect and derivative-dead:

```python
class Detached(nn.Module):
    def forward(self, x):
        return m(x).detach() + 0 * x
```

```
passed=['forward','multi_input']   max_diff = 0.0    <- EXACT on every input
failed at jvp: local derivatives differ (max 3.53)
```

Forward output is bit-identical on every input tested. Only the derivative
reveals it. This is the concrete argument for JVP being the high-confidence
tier rather than a nice-to-have.

## Correctness vs capability

The original advice said to vary "prompts/shapes" at level 2. Varying **shape**
is not a correctness test - a traced graph is *legitimately* shape-specialised.
Failing a capture for that would reject every good `make_fx` graph.

So the two are split:

- **new values, same shape** -> level 2, a hard gate
- **new shape** -> `shape_general`, recorded and never fatal

```
ToyTransformer: level 4, but shape_general=False
```

That graph is a correct capture of the model *at that shape*. Both facts are
true and both are reported.

## Side effect: L5 is closed

`flatten()` handles a tensor, tuple, list, dict, or HF-style `ModelOutput`
bundle. `diff()` returns `inf` on a shape or arity mismatch rather than raising.

This closes limitation **L5** - Phase 1 and Phase 3 compared outputs with a bare
`torch.allclose`, which crashes on any model that returns a bundle. Phase 5
should route all output comparison through `equivalence.diff`.

## Limitations

- **L-EQ.1 - level 2 samples randomly.** Three resampled inputs at `randn * 3`.
  A capture wrong only on a narrow input region would pass. Sampling is not
  proof.
- **L-EQ.2 - jvp/vjp use one random direction.** A difference orthogonal to that
  direction is invisible. Cheap to repeat with more directions if it matters.
- **L-EQ.3 - tolerance is fixed** at `rtol=1e-4, atol=1e-5`. Wrong for fp16/bf16,
  which Phase 7's G4 explicitly tests. Needs a dtype-aware default.
- **L-EQ.4 - vjp uses `.sum()` as the scalar loss.** A candidate whose gradient
  error cancels under summation would pass.
- **L-EQ.5 - `ok` is `level >= 2`.** The detached-copy impostor is therefore
  reported `ok=True`. Correct for forward-only probes, wrong if probes are ever
  used for gradient work.
