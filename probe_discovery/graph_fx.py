"""Phase 3: discovery from the computation graph.

Capture in three tiers - export(strict=True), export(strict=False),
symbolic_trace - each one VERIFIED against the model by equivalence.check before
it is accepted. Then locate the repeated residual-add pattern and map those
nodes back to hookable modules via node.meta["nn_module_stack"].

Graph capture succeeding is NOT layer identification succeeding. The two are
reported separately: capture always lands in warnings, identification in reason.
"""

import torch

from .contract import MAX_CONFIDENCE, ProbePoint, finalize
from .equivalence import check as equiv_check
from .equivalence import diff as equiv_diff
from .module_tree import assert_no_hooks, capture_shapes

METHOD = "fx"
CEILING = MAX_CONFIDENCE[METHOD]
WINDOW = 4          # ops before each add included in the pattern hash


def _tiers(model, example_inputs):
    """Capture tiers, strongest first. Each yields (graph, runnable_module).

    torch.export defaults to strict=False, which is the WEAKER mode: it fails on
    models strict=True captures cleanly. Both are tried, strict first.
    """
    def exported(strict):
        ep = torch.export.export(model, example_inputs, strict=strict)
        return ep.graph_module.graph, ep.module()

    def traced():
        gm = torch.fx.symbolic_trace(model)
        return gm.graph, gm

    return [
        ("torch.export.export(strict=True)", lambda: exported(True)),
        ("torch.export.export(strict=False)", lambda: exported(False)),
        ("torch.fx.symbolic_trace", traced),
    ]


def _capture(model, example_inputs):
    """Capture, gated by equivalence. Returns (how, graph, errors).

    A capture that "succeeds" is not a capture that is correct - so every tier
    is verified against the model before it is accepted. Activation equivalence
    (level 2) is mandatory; a tier that only reproduces the traced input is
    rejected and we fall through.
    """
    errors = []
    for how, fn in _tiers(model, example_inputs):
        try:
            graph, runnable = fn()
        except Exception as e:
            errors.append(f"{how}: {type(e).__name__}")
            continue
        eq = equiv_check(model, runnable, example_inputs, deep=False)
        if not eq.ok:
            errors.append(f"{how}: captured but failed equivalence at "
                          f"{eq.failed} ({eq.detail})")
            continue
        return how, graph, errors
    return None, None, errors


def _shape(node):
    val = node.meta.get("val")
    return tuple(val.shape) if hasattr(val, "shape") else None


def _module_path(node):
    """Last entry of nn_module_stack: the innermost owning module."""
    stack = node.meta.get("nn_module_stack")
    return list(stack.values())[-1][0] if stack else None


def _residual_adds(nodes):
    """add nodes whose BOTH inputs are non-constant tensors of the same shape."""
    out = []
    for n in nodes:
        if n.op not in ("call_function", "call_method") or "add" not in str(n.target):
            continue
        args = [a for a in n.args if isinstance(a, torch.fx.Node)]
        if len(args) != 2:
            continue                      # one side is a constant
        shapes = [_shape(a) for a in args]
        if shapes[0] is None or shapes[0] != shapes[1]:
            continue
        out.append(n)
    return out


def _window_key(node):
    """Identity of a node for pattern matching.

    Only call_function/call_method targets are meaningful. get_attr targets are
    per-layer parameter names (_param_constant5, _param_constant11, ...), so
    hashing them makes every window unique and no pattern ever repeats.
    """
    if node.op in ("call_function", "call_method"):
        return str(node.target)
    return node.op


def _repeated(compute, adds):
    """Largest group of adds sharing a window hash. Returns (group, regular)."""
    pos = {n: i for i, n in enumerate(compute)}
    groups = {}
    for n in adds:
        i = pos[n]
        key = tuple(_window_key(c) for c in compute[max(0, i - WINDOW):i + 1])
        groups.setdefault(key, []).append(n)
    best = max(groups.values(), key=len)
    idx = sorted(pos[n] for n in best)
    gaps = {b - a for a, b in zip(idx, idx[1:])}
    return best, len(gaps) <= 1


def discover(model, example_inputs, expected_layers=None):
    model.eval()
    how, graph, errors = _capture(model, example_inputs)
    if graph is None:
        return finalize(METHOD, [], 0.0,
                        f"no capture tier produced a verified graph ({len(errors)} "
                        "tried); " + "; ".join(errors),
                        [f"tier rejected: {e}" for e in errors])

    warnings = [f"captured via {how} (equivalence level 2 verified)"]
    warnings += [f"tier rejected: {e}" for e in errors]
    nodes = list(graph.nodes)
    kinds = {}
    for n in nodes:
        kinds[n.op] = kinds.get(n.op, 0) + 1
    compute = [n for n in nodes if n.op not in ("placeholder", "output")]
    captured = f"captured {len(nodes)} nodes {kinds}"

    adds = _residual_adds(compute)
    if len(adds) < 2:
        return finalize(METHOD, [], 0.0,
                        f"{captured}, but found {len(adds)} residual adds "
                        "(two same-shape tensor inputs); no layer pattern",
                        warnings)

    group, regular = _repeated(compute, adds)
    if len(group) < 2:
        return finalize(METHOD, [], 0.0,
                        f"{captured}, {len(adds)} residual adds, but no op-window "
                        "pattern repeats; layers not identified", warnings)

    paths = [_module_path(n) for n in group]
    if any(not p for p in paths):
        n_bad = sum(1 for p in paths if not p)
        return finalize(METHOD, [], 0.0,
                        f"{captured}, {len(group)} repeated residual adds found, but "
                        f"{n_bad} have no nn_module_stack entry - the adds are not "
                        "owned by any submodule, so they cannot be hooked",
                        warnings)

    owned = dict(model.named_modules())
    unresolved = [p for p in paths if p not in owned]
    if unresolved:
        return finalize(METHOD, [], 0.0,
                        f"{captured}, but nn_module_stack paths do not resolve to "
                        f"live modules: {unresolved[:3]}", warnings)

    # verify the paths are hookable and inert
    baseline, records = capture_shapes(model, example_inputs)
    probed, seen = capture_shapes(model, example_inputs,
                                  [(p, owned[p]) for p in paths])
    assert_no_hooks(model)
    if len(seen) != len(paths):
        return finalize(METHOD, [], 0.0,
                        f"{captured}, but {len(paths) - len(seen)} resolved modules "
                        "did not fire during a forward pass", warnings)
    d = equiv_diff(baseline, probed)
    if d > 1e-5:
        return finalize(METHOD, [], 0.0,
                        f"attaching hooks changed the model output (max {d:.3g})",
                        warnings)

    if not regular:
        warnings.append("residual adds are not at a regular stride")
    if expected_layers and len(paths) != expected_layers:
        warnings.append(f"found {len(paths)}, caller expected {expected_layers}")

    shape = _shape(group[0])
    points = [
        ProbePoint(name=p, kind="module", type_name=type(owned[p]).__name__, index=i,
                   meta={"output_shape": shape, "D": shape[-1] if shape else None,
                         "node_target": str(group[i].target), "captured_by": how})
        for i, p in enumerate(paths)
    ]
    return finalize(METHOD, points, CEILING - 0.05 * (len(warnings) - 1),
                    f"{captured}; {len(group)} repeated residual adds at "
                    f"{'regular' if regular else 'irregular'} stride, each owned by a "
                    f"module via nn_module_stack, shape {shape}", warnings)
