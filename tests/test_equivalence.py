"""Equivalence hierarchy: forward -> multi-input -> jvp -> vjp."""

import warnings as _w

import torch
import torch.nn as nn
from torch.fx.experimental.proxy_tensor import make_fx

from probe_discovery.equivalence import check, diff, flatten
from probe_discovery.test_models import ZOO

_w.filterwarnings("ignore")


def captured(name):
    m = ZOO[name]().eval()
    a = m.example_inputs()
    with torch.no_grad():
        return m, make_fx(m)(*a), a


def test_good_capture_reaches_level_4():
    for name in ("ToyTransformer", "HiddenInForward", "AttrStack", "AmbiguousShapes"):
        m, gm, a = captured(name)
        r = check(m, gm, a)
        assert r.level == 4, (name, r.level, r.failed, r.detail)
        assert r.passed == ["forward", "multi_input", "jvp", "vjp"]
        assert r.max_diff == 0.0
        print(f"  {name:18s} level 4, max diff {r.max_diff}")


def test_level_1_passes_on_a_broken_capture():
    """The whole reason level 1 is mandatory but NOT sufficient."""
    m, gm, a = captured("CustomPyOp")
    with torch.no_grad():
        assert diff(m(*a), gm(*a)) == 0.0        # level 1 would pass
    r = check(m, gm, a)
    assert r.level == 1 and r.ok is False
    assert r.failed == "multi_input"
    assert "input-independent" in r.detail
    print(f"  CustomPyOp: forward matches exactly, caught at multi_input\n"
          f"      {r.detail}")


def test_jvp_catches_a_forward_identical_impostor():
    """detach() gives a candidate that is forward-perfect and derivative-dead."""
    m = ZOO["ToyTransformer"]().eval()
    a = m.example_inputs()

    class Detached(nn.Module):
        def forward(self, x):
            return m(x).detach() + 0 * x

    r = check(m, Detached(), a)
    assert r.passed == ["forward", "multi_input"], r.passed
    assert r.failed == "jvp", r.failed
    assert r.max_diff == 0.0        # forward was EXACT on every input
    print(f"  detached copy: forward exact (diff {r.max_diff}), {r.detail}")


def test_outright_wrong_candidate_fails_level_1():
    m = ZOO["ToyTransformer"]().eval()
    a = m.example_inputs()
    r = check(m, lambda x: x * 2, a)
    assert r.level == 0 and r.failed == "forward" and r.ok is False
    print(f"  wrong candidate: {r.detail}")


def test_shape_change_is_recorded_not_failed():
    """A traced graph is legitimately shape-specialised. Capability, not a bug."""
    m, gm, a = captured("ToyTransformer")
    r = check(m, gm, a)
    assert r.ok is True and r.level == 4
    assert r.shape_general is False        # recorded, did not fail the check
    print(f"  traced graph: level 4 but shape_general={r.shape_general}")


def test_flatten_handles_bundled_outputs():
    """Closes L5: real checkpoints return tuples/dataclasses, not one tensor."""
    t = torch.randn(2, 3)
    assert len(flatten(t)) == 1
    assert len(flatten((t, t))) == 2
    assert len(flatten({"logits": t, "hidden": (t, t)})) == 3

    class Bundle:
        def to_tuple(self):
            return (t, t)

    assert len(flatten(Bundle())) == 2
    assert diff((t, t), (t, t)) == 0.0
    assert diff(t, (t, t)) == float("inf")      # incomparable, not a crash
    print("  flatten: tensor, tuple, dict, and HF-style bundles")


def test_diff_is_inf_on_shape_mismatch():
    assert diff(torch.randn(2, 3), torch.randn(2, 4)) == float("inf")
    print("  shape mismatch -> inf, never a false pass")


if __name__ == "__main__":
    test_good_capture_reaches_level_4()
    test_level_1_passes_on_a_broken_capture()
    test_jvp_catches_a_forward_identical_impostor()
    test_outright_wrong_candidate_fails_level_1()
    test_shape_change_is_recorded_not_failed()
    test_flatten_handles_bundled_outputs()
    test_diff_is_inf_on_shape_mismatch()
    print("EQUIVALENCE OK")
