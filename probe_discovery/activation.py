"""Phase 2: discovery by activation shape fingerprinting.

One forward pass with hooks on every module, then find the recurring
residual-stream tensor: rank 3, constant trailing dim D, occurring at regular
intervals. Reuses Phase 1's capture_shapes - shape metadata only, never tensors.
"""

import torch.nn as nn

from .contract import MAX_CONFIDENCE, ProbePoint, finalize
from .module_tree import _groups, assert_no_hooks, capture_shapes

METHOD = "activation_shape"
CEILING = MAX_CONFIDENCE[METHOD]
MARGIN = 0.15          # top must beat runner-up by this much, or we refuse


def _evenness(orders):
    """1.0 when occurrences are perfectly evenly spread through call order."""
    if len(orders) < 2:
        return 0.0
    gaps = [b - a for a, b in zip(orders, orders[1:])]
    mean = sum(gaps) / len(gaps)
    if mean <= 0:
        return 0.0
    sd = (sum((g - mean) ** 2 for g in gaps) / len(gaps)) ** 0.5
    return max(0.0, 1.0 - sd / mean)


def _linear_dims(model):
    """Every in/out feature count of every nn.Linear, with frequency."""
    dims = {}
    for m in model.modules():
        if isinstance(m, nn.Linear):
            for d in (m.in_features, m.out_features):
                dims[d] = dims.get(d, 0) + 1
    return dims


def _nested_in(inner, outer):
    """True if every inner path sits strictly inside some outer path."""
    return all(any(i.startswith(o + ".") for o in outer) for i in inner)


def _candidates(model, records):
    """Signature -> best emission set. Returns scored candidates, best first."""
    n_repeated = max([len(v) for v in _groups(model).values()] + [0])
    lin = _linear_dims(model)
    sigs = {}
    for r in records:
        if r["shape"]:
            sigs.setdefault((r["rank"], r["D"]), []).append(r)

    # an MLP intermediate is ~4x the width of a more frequent candidate
    freq = {d: len(v) for (rank, d), v in sigs.items() if rank == 3}

    out = []
    for (rank, d), occs in sigs.items():
        # reject attention scores: rank 4 with a square trailing pair
        if rank == 4 and occs[0]["shape"][-1] == occs[0]["shape"][-2]:
            continue

        parts = {}
        for r in occs:
            parts.setdefault(r["type_name"], []).append(r)
        paths = {t: [r["name"] for r in rs] for t, rs in parts.items()}

        for tname, rs in parts.items():
            if len(rs) <= 2:                      # occurs once or twice -> reject
                continue
            others = [p for t, ps in paths.items() if t != tname for p in ps]
            if others and _nested_in(paths[tname], others):
                continue                          # inner module; a coarser one exists
            if len(set(paths[tname])) != len(paths[tname]):
                continue                          # a module firing twice cannot
                                                  # occupy two layer indices

            orders = sorted(r["order"] for r in rs)
            even = _evenness(orders)
            count_match = len(rs) in (n_repeated, 2 * n_repeated)
            mlp = any(d == 4 * o and freq[o] >= len(occs) for o in freq)

            score = (0.30 * (rank == 3)
                     + 0.20 * even
                     + 0.25 * count_match
                     + 0.15 * (lin.get(d, 0) >= 2)
                     - 0.50 * mlp)
            out.append({
                "sig": (rank, d), "type_name": tname, "D": d, "n": len(rs),
                "even": round(even, 3), "count_match": count_match, "mlp": mlp,
                "score": round(score, 4),
                "records": sorted(rs, key=lambda r: r["order"]),
            })

    out.sort(key=lambda c: c["score"], reverse=True)
    return out


def discover(model, example_inputs, expected_layers=None):
    model.eval()
    _, records = capture_shapes(model, example_inputs)
    assert_no_hooks(model)
    if not records:
        return finalize(METHOD, [], 0.0,
                        "no submodule fired; nothing to fingerprint")

    cands = _candidates(model, records)
    if not cands:
        return finalize(METHOD, [], 0.0,
                        "no shape signature recurs more than twice on a module "
                        "that is not nested inside another candidate")

    top = cands[0]
    if top["score"] <= 0:
        return finalize(METHOD, [], 0.0,
                        f"best candidate {top['type_name']} (rank {top['sig'][0]}, "
                        f"D={top['D']}) scored {top['score']}; no positive evidence")

    runner = cands[1] if len(cands) > 1 else None
    if runner and top["score"] - runner["score"] < MARGIN:
        return finalize(METHOD, [], 0.0,
                        f"ambiguous: {top['type_name']} x{top['n']} scored "
                        f"{top['score']} but {runner['type_name']} x{runner['n']} "
                        f"scored {runner['score']}; shape alone cannot separate "
                        "them, refusing to guess")

    warnings = []
    if not top["count_match"]:
        warnings.append(
            f"{top['n']} occurrences does not match the repeated-module count")
    if top["even"] < 0.9:
        warnings.append(f"occurrences unevenly spread (evenness {top['even']})")
    if expected_layers and top["n"] != expected_layers:
        warnings.append(f"found {top['n']}, caller expected {expected_layers}")

    points = [
        ProbePoint(name=r["name"], kind="module", type_name=r["type_name"],
                   index=i, meta={"output_shape": r["shape"], "D": top["D"],
                                  "call_order": r["order"],
                                  "evenness": top["even"]})
        for i, r in enumerate(top["records"])
    ]
    confidence = min(top["score"], CEILING) - 0.05 * len(warnings)
    return finalize(METHOD, points, confidence,
                    f"{top['n']}x {top['type_name']} emitting rank-{top['sig'][0]} "
                    f"D={top['D']}, evenness {top['even']}, beat runner-up "
                    f"({runner['type_name']} {runner['score']})" if runner else
                    f"{top['n']}x {top['type_name']}, sole candidate",
                    warnings)
