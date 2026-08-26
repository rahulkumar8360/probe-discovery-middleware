"""Phase 1: discovery by module-tree structure.

Walk model.named_modules() (NOT model.module - that is the DDP/DataParallel
unwrap attribute and does not exist on a plain model), group siblings by
(parent_path, type_name), keep only groups that look like a layer stack, then
verify by attaching real hooks and confirming the output is unchanged.

The hook helpers here are the shared ones; Phase 2 reuses them.
"""

import torch

from .contract import MAX_CONFIDENCE, ProbePoint, finalize

METHOD = "module_tree"
CEILING = MAX_CONFIDENCE[METHOD]


# --------------------------------------------------------------------------
# shared hook helpers (Phase 2 reuses these - do not write new ones)
# --------------------------------------------------------------------------

def capture_shapes(model, example_inputs, modules=None):
    """One forward pass with hooks recording SHAPE METADATA ONLY.

    Never retains the activation tensors themselves - only their shapes - so
    nothing here can hold memory after the pass. Returns (output, records)
    with records in call order.
    """
    if modules is None:
        modules = [(n, m) for n, m in model.named_modules() if n]
    records = []
    handles = []
    try:
        for name, mod in modules:
            def hook(m, _inp, out, name=name):
                t = out[0] if isinstance(out, tuple) and out else out
                shape = tuple(t.shape) if torch.is_tensor(t) else None
                records.append({
                    "order": len(records),
                    "name": name,
                    "type_name": type(m).__name__,
                    "shape": shape,
                    "rank": len(shape) if shape else None,
                    "D": shape[-1] if shape else None,
                })
            handles.append(mod.register_forward_hook(hook))
        with torch.no_grad():
            out = model(*example_inputs)
    finally:
        remove_hooks(handles)
    return out, records


def remove_hooks(handles):
    """Remove every handle. Safe to call twice."""
    for h in handles:
        h.remove()
    handles.clear()


def assert_no_hooks(model):
    """Step 8: assert no handles remain anywhere in the tree."""
    leaked = [n for n, m in model.named_modules() if m._forward_hooks]
    assert not leaked, f"hooks left attached on: {leaked}"


# --------------------------------------------------------------------------
# candidate search
# --------------------------------------------------------------------------

def _groups(model):
    """Sibling modules keyed by (parent_path, type_name). Steps 1 and 2."""
    out = {}
    for path, mod in model.named_modules():
        if not path:
            continue
        parent, _, child = path.rpartition(".")
        out.setdefault((parent, type(mod).__name__), []).append({
            "child": child,
            "path": path,
            "mod": mod,
            "depth": path.count("."),
            "n_params": sum(p.numel() for p in mod.parameters(recurse=True)),
        })
    return out


def _contiguous(children):
    """Child names are exactly 0..n-1. Returns the integer order, or None."""
    try:
        idx = [int(c) for c in children]
    except ValueError:
        return None
    return idx if sorted(idx) == list(range(len(idx))) else None


def _survivors(model):
    """Step 3 filter plus step 4 ranking. Returns (kept, rejected)."""
    kept, rejected = [], []
    for (parent, type_name), members in _groups(model).items():
        info = {
            "parent": parent,
            "type_name": type_name,
            "members": members,
            "size": len(members),
            "depth": members[0]["depth"],
            "n_params": sum(m["n_params"] for m in members),
        }
        if len(members) < 2:
            continue
        order = _contiguous([m["child"] for m in members])
        if order is None:
            names = ", ".join(sorted(m["child"] for m in members))
            info["why"] = f"child names are not contiguous integers ({names})"
            rejected.append(info)
            continue
        if info["n_params"] == 0:
            info["why"] = "members have no parameters"
            rejected.append(info)
            continue
        info["members"] = [
            members[i] for i in sorted(range(len(members)), key=lambda k: order[k])
        ]
        kept.append(info)
    kept.sort(key=lambda g: (g["size"], g["depth"], g["n_params"]), reverse=True)
    rejected.sort(key=lambda g: (g["size"], g["depth"]), reverse=True)
    return kept, rejected


def _describe(g):
    parent = g["parent"] or "<root>"
    return f"{g['size']}x {g['type_name']} under '{parent}'"


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------

def discover(model, example_inputs, expected_layers=None):
    model.eval()
    warnings = []

    # Does this model execute ANY submodule? Separates "no stack found" from
    # "nothing is hookable because forward() is all inline tensor ops".
    baseline, records = capture_shapes(model, example_inputs)
    assert_no_hooks(model)
    if not records:
        return finalize(METHOD, [], 0.0,
                        "no submodule fired during the forward pass; all "
                        "computation is inline in forward(), so the module tree "
                        "exposes nothing hookable")

    kept, rejected = _survivors(model)
    if not kept:
        if rejected:
            best = rejected[0]
            return finalize(METHOD, [], 0.0,
                            "no group survived filtering; closest candidate was "
                            f"{_describe(best)}, rejected because {best['why']}")
        return finalize(METHOD, [], 0.0,
                        "no sibling modules share a parent and a type; model "
                        "exposes no repeated structure")

    best = kept[0]

    # The winning group must account for EVERY module of its type. If more exist
    # elsewhere, this group is a fragment - a nested or split stack - and probing
    # it would silently return a subset of the layers.
    same_type = sum(1 for _, mod in model.named_modules()
                    if type(mod).__name__ == best["type_name"])
    if same_type > best["size"]:
        return finalize(METHOD, [], 0.0,
                        f"{_describe(best)} but the model holds {same_type} "
                        f"{best['type_name']} modules in total; this group is a "
                        "fragment of a nested or split stack, not the whole stack")

    if len(kept) > 1 and kept[1]["size"] == best["size"]:
        warnings.append(f"tie on size: also found {_describe(kept[1])}")

    fired = {}
    counts = {}
    for r in records:
        fired.setdefault(r["name"], r)
        counts[r["name"]] = counts.get(r["name"], 0) + 1

    paths = [m["path"] for m in best["members"]]
    missing = [p for p in paths if p not in fired]
    if missing:
        return finalize(METHOD, [], 0.0,
                        f"{len(missing)} of {len(paths)} {best['type_name']} "
                        "modules never fired; they are not on the forward path")

    refired = [p for p in paths if counts[p] > 1]
    if refired:
        return finalize(METHOD, [], 0.0,
                        f"{len(refired)} modules fired more than once per forward "
                        "(weight sharing or a loop); layer index is not well defined")

    shapes = [fired[p]["shape"] for p in paths]
    if any(s is None or len(s) != 3 for s in shapes):
        return finalize(METHOD, [], 0.0,
                        f"outputs are not rank-3 (B, S, D): {shapes[:3]}")

    dims = {s[-1] for s in shapes}
    if len(dims) != 1:
        return finalize(METHOD, [], 0.0,
                        f"hidden dim is not constant across layers: {sorted(dims)}")

    # Step 7: output must be unchanged with hooks attached.
    by_path = dict(model.named_modules())
    probed, _ = capture_shapes(model, example_inputs,
                               [(p, by_path[p]) for p in paths])
    assert_no_hooks(model)
    if not torch.allclose(baseline, probed):
        return finalize(METHOD, [], 0.0, "attaching hooks changed the model output")

    d = dims.pop()
    points = [
        ProbePoint(name=p, kind="module", type_name=best["type_name"], index=i,
                   meta={"output_shape": shapes[i], "D": d,
                         "parent": best["parent"], "depth": best["depth"]})
        for i, p in enumerate(paths)
    ]

    # Confidence: group_size / expected, capped at the ceiling.
    expected = expected_layers or best["size"]
    if expected_layers and best["size"] != expected_layers:
        warnings.append(
            f"found {best['size']} layers, caller expected {expected_layers}")
    confidence = min(best["size"] / expected, CEILING) - 0.05 * len(warnings)

    return finalize(METHOD, points, confidence,
                    f"{_describe(best)}, contiguous 0..{len(points) - 1}, each "
                    f"fired once, output (B, S, {d}), output unchanged with "
                    "hooks attached",
                    warnings)
