"""Equivalence checking: is a captured graph really the same function?

A capture that "succeeds" is not a capture that is correct. make_fx will happily
return a graph with traced values baked in as constants - it reproduces the
input it was traced on and ignores every other one.

Four levels, weakest first. Level 1 is mandatory and NOT sufficient; level 2 is
the one that catches baked constants; levels 3-4 compare local derivatives and
are the highest-confidence evidence that two callables are the same function.
"""

from dataclasses import dataclass, field

import torch

LEVELS = ["forward", "multi_input", "jvp", "vjp"]


@dataclass
class Equivalence:
    level: int                       # highest level passed; 0 = failed level 1
    passed: list[str] = field(default_factory=list)
    failed: str = ""
    detail: str = ""
    max_diff: float = 0.0
    shape_general: bool = None       # informational: survives a shape change?

    @property
    def ok(self):
        return self.level >= 2       # activation equivalence is mandatory


def flatten(out):
    """Model outputs may be a tensor, tuple, or dataclass-like bundle."""
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, (tuple, list)):
        return [t for o in out for t in flatten(o)]
    if hasattr(out, "to_tuple"):                       # HF ModelOutput
        return flatten(out.to_tuple())
    if isinstance(out, dict):
        return [t for v in out.values() for t in flatten(v)]
    return []


def diff(a, b):
    """Max absolute difference between two outputs. inf if incomparable."""
    fa, fb = flatten(a), flatten(b)
    if len(fa) != len(fb) or not fa:
        return float("inf")
    worst = 0.0
    for x, y in zip(fa, fb):
        if x.shape != y.shape:
            return float("inf")
        worst = max(worst, (x - y).abs().max().item())
    return worst


def _varied_values(example_inputs, n=3):
    """Same shapes, new values. Correctness: a real capture MUST match here."""
    return [tuple(torch.randn_like(t) * 3 if torch.is_tensor(t) else t
                  for t in example_inputs) for _ in range(n)]


def _varied_shapes(model):
    """Different shapes. Capability, not correctness - a traced graph is
    legitimately shape-specialised, so this is recorded, never a failure."""
    out = []
    for batch, seq in ((1, 8), (4, 16)):
        try:
            out.append(model.example_inputs(batch=batch, seq=seq))
        except TypeError:
            break
    return out


def check(model, candidate, example_inputs, rtol=1e-4, atol=1e-5, deep=True):
    """Compare `candidate` against `model`. Returns an Equivalence report."""
    tol = lambda d: d <= atol + rtol

    # L1 - forward equivalence on the traced input (mandatory, insufficient)
    with torch.no_grad():
        d = diff(model(*example_inputs), candidate(*example_inputs))
    if not tol(d):
        return Equivalence(0, [], "forward",
                           f"outputs differ on the traced input (max {d:.3g})", d)

    # L2 - multi-input equivalence: this is what catches baked-in constants
    worst = d
    for args in _varied_values(example_inputs):
        try:
            with torch.no_grad():
                dd = diff(model(*args), candidate(*args))
        except Exception as e:
            return Equivalence(1, ["forward"], "multi_input",
                               f"candidate raised on a new input: "
                               f"{type(e).__name__}", worst)
        worst = max(worst, dd)
        if not tol(dd):
            return Equivalence(1, ["forward"], "multi_input",
                               f"outputs differ on a new input (max {dd:.3g}) - "
                               "the capture is input-independent", worst)

    rep = Equivalence(2, ["forward", "multi_input"], "", "", worst)

    # shape generality: recorded, never fatal - traced graphs are specialised
    for args in _varied_shapes(model):
        try:
            with torch.no_grad():
                ok = tol(diff(model(*args), candidate(*args)))
        except Exception:
            ok = False
        rep.shape_general = ok if rep.shape_general is None else (rep.shape_general and ok)

    if not deep:
        rep.detail = f"forward + multi-input match (max {worst:.3g})"
        return rep

    x = example_inputs[0]
    rest = example_inputs[1:]
    v = torch.randn_like(x)

    # L3 - JVP: same local response to a perturbation
    try:
        _, j1 = torch.func.jvp(lambda t: model(t, *rest), (x,), (v,))
        _, j2 = torch.func.jvp(lambda t: candidate(t, *rest), (x,), (v,))
        dj = diff(j1, j2)
    except Exception as e:
        rep.failed, rep.detail = "jvp", f"jvp unavailable: {type(e).__name__}"
        return rep
    if not tol(dj):
        rep.failed = "jvp"
        rep.detail = f"local derivatives differ (max {dj:.3g})"
        return rep
    rep.level, rep.passed = 3, rep.passed + ["jvp"]
    rep.max_diff = max(rep.max_diff, dj)

    # L4 - VJP: same backward behaviour
    try:
        xg = x.clone().requires_grad_(True)
        g1 = torch.autograd.grad(model(xg, *rest).sum(), xg)[0]
        xg2 = x.clone().requires_grad_(True)
        g2 = torch.autograd.grad(candidate(xg2, *rest).sum(), xg2)[0]
        dv = diff(g1, g2)
    except Exception as e:
        rep.failed, rep.detail = "vjp", f"vjp unavailable: {type(e).__name__}"
        return rep
    if not tol(dv):
        rep.failed = "vjp"
        rep.detail = f"gradients differ (max {dv:.3g})"
        return rep

    rep.level, rep.passed = 4, rep.passed + ["vjp"]
    rep.max_diff = max(rep.max_diff, dv)
    rep.detail = f"all four levels match (max {rep.max_diff:.3g})"
    return rep
