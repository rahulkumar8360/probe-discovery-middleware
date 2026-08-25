"""Phase 4: probes for models with no modules to hook.

When a model writes its arithmetic inline in forward(), there is no submodule to
attach a forward hook to. The residual adds still exist - they just belong to
nobody. This phase probes the graph node itself.

Two tiers:
  1. make_fx  -> a connected GraphModule; probes are inserted by graph surgery
                 and carry stable node names ('add_2') that can be cached.
  2. dispatch -> TorchDispatchMode; a flat runtime trace with no stable names,
                 but it survives control flow that no tracer can capture.

Both are gated by equivalence.check: make_fx is measured to return graphs that
reproduce only the input they were traced on.
"""

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._python_dispatch import TorchDispatchMode

from .contract import MAX_CONFIDENCE, ProbePoint, finalize
from .equivalence import check as equiv_check
from .equivalence import diff as equiv_diff
from .graph_fx import _repeated, _residual_adds, _shape

METHOD = "graph_probe"
CEILING = MAX_CONFIDENCE[METHOD]
DISPATCH_PENALTY = 0.05      # runtime probes have no stable name


def insert_probes(gm, nodes, sink, store="shape"):
    """Insert a recording call after each node. Returns the rewritten module.

    store="shape" records metadata only - used during discovery, so a discovery
    pass can never retain activation memory. store="tensor" records the detached
    activation, which is what a live probe is for.
    """
    keep = (lambda t: t.detach()) if store == "tensor" else (lambda t: tuple(t.shape))
    for i, node in enumerate(nodes):
        def record(t, i=i):
            sink[i] = keep(t)
            return t
        with gm.graph.inserting_after(node):
            probe = gm.graph.call_function(record, (node,))
        node.replace_all_uses_with(probe)
        probe.args = (node,)          # replace_all_uses_with also hit our own arg
    gm.graph.lint()
    gm.recompile()
    return gm


class _Trace(TorchDispatchMode):
    """Records every 3-D residual-add-shaped op. Metadata only, never tensors."""

    def __init__(self):
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if torch.is_tensor(out):
            self.ops.append((str(func), tuple(out.shape)))
        return out


def _tier_make_fx(model, example_inputs):
    """Graph surgery probes. Returns (points, warnings) or (None, reason)."""
    try:
        with torch.no_grad():
            gm = make_fx(model)(*example_inputs)
    except Exception as e:
        return None, f"make_fx capture failed: {type(e).__name__}"

    eq = equiv_check(model, gm, example_inputs, deep=False)
    if not eq.ok:
        return None, (f"make_fx captured but failed equivalence at {eq.failed} "
                      f"({eq.detail})")

    compute = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
    adds = _residual_adds(compute)
    if len(adds) < 2:
        return None, f"make_fx graph has {len(adds)} residual adds; no layer pattern"

    group, regular = _repeated(compute, adds)
    if len(group) < 2:
        return None, "no repeated op-window pattern among the residual adds"

    seen = {}
    insert_probes(gm, group, seen)
    with torch.no_grad():
        probed = gm(*example_inputs)
        baseline = model(*example_inputs)
    if len(seen) != len(group):
        return None, f"only {len(seen)} of {len(group)} inserted probes fired"
    d = equiv_diff(baseline, probed)
    if d > 1e-5:
        return None, f"inserting probes changed the output (max {d:.3g})"

    shape = _shape(group[0])
    warnings = [f"probes inserted into a make_fx graph (equivalence level "
                f"{eq.level} verified)"]
    if not regular:
        warnings.append("residual adds are not at a regular stride")
    if eq.shape_general is False:
        warnings.append("graph is shape-specialised; probes are valid only at "
                        f"{shape}")
    points = [
        ProbePoint(name=n.name, kind="graph_node", type_name=str(n.target), index=i,
                   meta={"mechanism": "fx_graph", "output_shape": seen[i],
                         "D": seen[i][-1], "node_target": str(n.target),
                         "captured_by": "make_fx"})
        for i, n in enumerate(group)
    ]
    return (points, warnings), None


def _tier_dispatch(model, example_inputs):
    """Runtime observation. Works on anything that runs; names are not stable."""
    tr = _Trace()
    with torch.no_grad():
        baseline = model(*example_inputs)
        with tr:
            probed = model(*example_inputs)

    d = equiv_diff(baseline, probed)
    if d > 1e-5:
        return None, f"running under TorchDispatchMode changed the output ({d:.3g})"

    adds = [(i, t, s) for i, (t, s) in enumerate(tr.ops)
            if "add" in t and len(s) == 3]
    if len(adds) < 2:
        return None, f"dispatch trace has {len(adds)} 3-D adds; no layer pattern"

    dims = {s[-1] for _, _, s in adds}
    if len(dims) != 1:
        return None, f"3-D adds do not share a trailing dim: {sorted(dims)}"

    # Op position is only a usable name if it is stable across inputs. Probing
    # with random inputs alone is flaky: a branch on sign agrees with the
    # original about half the time. Negating the input flips any such branch
    # deterministically, so it is always one of the alternates.
    #
    # Build alternates OUTSIDE the mode - randn_like is itself a dispatched op
    # and would be recorded, shifting every position by one.
    alts = [tuple(torch.randn_like(t) for t in example_inputs),
            tuple(-t for t in example_inputs)]
    stable = True
    for alt in alts:
        tr2 = _Trace()
        with torch.no_grad(), tr2:
            model(*alt)
        adds2 = [i for i, (t, s) in enumerate(tr2.ops) if "add" in t and len(s) == 3]
        stable = stable and [i for i, _, _ in adds] == adds2

    warnings = ["probes are runtime observations via TorchDispatchMode; "
                "op position is the only identity and it is not a module path"]
    if not stable:
        warnings.append("op positions changed on a second input - these probe "
                        "points cannot be cached")
    points = [
        ProbePoint(name="", kind="graph_node", type_name=t, index=k,
                   meta={"mechanism": "torch_dispatch", "op_index": i,
                         "output_shape": s, "D": s[-1], "node_target": t,
                         "position_stable": stable})
        for k, (i, t, s) in enumerate(adds)
    ]
    return (points, warnings), None


def discover(model, example_inputs, expected_layers=None):
    model.eval()
    failures = []

    for tier, fn, penalty in (("make_fx", _tier_make_fx, 0.0),
                              ("dispatch", _tier_dispatch, DISPATCH_PENALTY)):
        got, why = fn(model, example_inputs)
        if got is None:
            failures.append(f"{tier}: {why}")
            continue
        points, warnings = got
        if expected_layers and len(points) != expected_layers:
            warnings.append(f"found {len(points)}, caller expected {expected_layers}")
        # a rejected tier is provenance, not a defect: it must not cost confidence
        conf = CEILING - penalty - 0.05 * max(0, len(warnings) - 1)
        warnings = [f"tier rejected: {f}" for f in failures] + warnings
        return finalize(METHOD, points, conf,
                        f"{len(points)} residual-add probe points via {tier}, "
                        f"shape {points[0].meta['output_shape']}, output unchanged "
                        "with probes attached", warnings)

    return finalize(METHOD, [], 0.0,
                    "no tier produced verified probe points; " + "; ".join(failures),
                    [f"tier rejected: {f}" for f in failures])
