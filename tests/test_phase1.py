"""Phase 1: module_tree must succeed on both containers, fail loudly otherwise."""

import torch

from probe_discovery.contract import CONFIDENCE_THRESHOLD, MAX_CONFIDENCE
from probe_discovery.module_tree import discover
from probe_discovery.test_models import ZOO

EXPECTED = {           # name -> (ok, n_points)
    "ToyTransformer": (True, 4),
    "OpaqueNames": (True, 4),
    "AttrStack": (False, 0),
    "HiddenInForward": (False, 0),
}


def run(name):
    m = ZOO[name]().eval()
    return discover(m, m.example_inputs())


def test_expected_outcomes():
    for name, (ok, n) in EXPECTED.items():
        r = run(name)
        assert r.ok is ok, f"{name}: ok={r.ok} expected {ok} - {r.reason}"
        assert len(r.probe_points) == n, f"{name}: {len(r.probe_points)} points"
        assert r.method == "module_tree"
        assert r.confidence <= MAX_CONFIDENCE["module_tree"]
        assert r.ok == (r.confidence >= CONFIDENCE_THRESHOLD)
        print(f"  {name:16s} ok={r.ok!s:5s} conf={r.confidence:.2f} "
              f"n={len(r.probe_points)}\n      {r.reason}")


def test_naming_does_not_matter():
    """The whole point of OpaqueNames: same confidence as the readable model."""
    a, b = run("ToyTransformer"), run("OpaqueNames")
    assert a.confidence == b.confidence == MAX_CONFIDENCE["module_tree"]
    assert [p.index for p in a.probe_points] == [p.index for p in b.probe_points]
    assert [p.name for p in a.probe_points] == ["layers.%d" % i for i in range(4)]
    assert [p.name for p in b.probe_points] == ["z.%d" % i for i in range(4)]
    print("  naming: no effect on confidence (0.95 both) - module_tree reads structure")


def test_failure_reasons_are_actionable():
    r = run("AttrStack")
    assert "contiguous" in r.reason and "Block" in r.reason, r.reason
    # HiddenInForward must NOT be explained by the contiguity gate - the real
    # reason is that nothing is hookable at all.
    r2 = run("HiddenInForward")
    assert "inline in forward()" in r2.reason, r2.reason
    assert "contiguous" not in r2.reason, r2.reason
    print("  failure reasons name the true cause, not the nearest gate")


def test_ranking_prefers_deeper_on_a_size_tie():
    """Step 4 tiebreak: same size -> deeper wins."""
    import torch.nn as nn
    from probe_discovery.test_models import Block, D

    class TwoStacks(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.ModuleList([Block(D) for _ in range(4)])
            self.dec = nn.ModuleList([Block(D) for _ in range(4)])

        def forward(self, x):
            for b in self.enc:
                x = b(x)
            for b in self.dec:
                x = b(x)
            return x

        def example_inputs(self):
            return (torch.randn(2, 7, D),)

    m = TwoStacks().eval()
    args = m.example_inputs()
    r = discover(m, args)
    # 8 Blocks exist but the best group holds 4: probing it would return half
    # the layers. Refuse, and let the chain find the whole thing.
    assert r.ok is False, r.reason
    assert "fragment of a nested or split stack" in r.reason
    assert "holds 8 Block modules in total" in r.reason

    from probe_discovery.orchestrator import discover as chain
    whole = chain(m, args)
    assert whole.ok and len(whole.probe_points) == 8
    assert [p.name for p in whole.probe_points] == (
        [f"enc.{i}" for i in range(4)] + [f"dec.{i}" for i in range(4)])
    print(f"  split stack refused by module_tree -> {whole.method} finds all 8")


def test_expected_layers_hint():
    m = ZOO["ToyTransformer"]().eval()
    r = discover(m, m.example_inputs(), expected_layers=8)
    assert r.confidence < MAX_CONFIDENCE["module_tree"]
    assert any("expected 8" in w for w in r.warnings), r.warnings
    print(f"  expected_layers=8 vs 4 found -> conf={r.confidence:.2f}, warned")


def test_hooks_are_attachable_and_inert():
    """Re-attach from the returned names alone and prove output is unchanged."""
    for name in ("ToyTransformer", "OpaqueNames"):
        m = ZOO[name]().eval()
        r = discover(m, m.example_inputs())
        args = m.example_inputs()
        with torch.no_grad():
            base = m(*args)
        by_path = dict(m.named_modules())
        got, handles = [], []
        try:
            for p in r.probe_points:
                handles.append(by_path[p.name].register_forward_hook(
                    lambda _m, _i, o, p=p: got.append((p.index, tuple(o.shape)))))
            with torch.no_grad():
                out = m(*args)
        finally:
            for h in handles:
                h.remove()
        assert torch.equal(base, out), f"{name}: hooks changed output"
        assert [i for i, _ in sorted(got)] == [0, 1, 2, 3]
        assert all(s == (2, 7, 32) for _, s in got), got
    print("  re-attach from names: 4 hooks, (2, 7, 32), output bit-identical")


def test_no_leaked_hooks():
    for name in ZOO:
        m = ZOO[name]().eval()
        discover(m, m.example_inputs())
        leaked = [n for n, mod in m.named_modules() if mod._forward_hooks]
        assert not leaked, f"{name} leaked hooks on {leaked}"
    print("  no hooks left attached after discovery")


if __name__ == "__main__":
    test_expected_outcomes()
    test_naming_does_not_matter()
    test_failure_reasons_are_actionable()
    test_ranking_prefers_deeper_on_a_size_tie()
    test_expected_layers_hint()
    test_hooks_are_attachable_and_inert()
    test_no_leaked_hooks()
    print("PHASE 1 OK")
