"""Phase 2: activation shape fingerprinting."""

import itertools

import pytest
import torch

from probe_discovery.activation import MARGIN, discover
from probe_discovery.contract import MAX_CONFIDENCE
from probe_discovery.module_tree import assert_no_hooks
from probe_discovery.test_models import ZOO

CEILING = MAX_CONFIDENCE["activation_shape"]

EXPECTED = {                     # name -> (ok, n_points)
    "ToyTransformer": (True, 4),
    "OpaqueNames": (True, 4),
    "AttrStack": (True, 4),      # Phase 1 refused this one; Phase 2 recovers it
    "AmbiguousShapes": (False, 0),
    "HiddenInForward": (False, 0),
}


def run(name, **kw):
    m = ZOO[name]().eval()
    return m, discover(m, m.example_inputs(**kw))


def test_expected_outcomes():
    for name, (ok, n) in EXPECTED.items():
        m, r = run(name)
        assert r.ok is ok, f"{name}: ok={r.ok} expected {ok} - {r.reason}"
        assert len(r.probe_points) == n, f"{name}: {len(r.probe_points)} points"
        assert r.method == "activation_shape"
        assert r.confidence <= CEILING
        print(f"  {name:16s} ok={r.ok!s:5s} conf={r.confidence:.2f} "
              f"n={len(r.probe_points)}\n      {r.reason}")


def test_recovers_what_module_tree_refused():
    """The whole point of the fallback chain."""
    from probe_discovery.module_tree import discover as mt

    m = ZOO["AttrStack"]().eval()
    assert mt(m, m.example_inputs()).ok is False
    r = discover(m, m.example_inputs())
    assert r.ok is True
    assert [p.name for p in r.probe_points] == [
        "block_a", "block_b", "block_c", "block_d"]
    print("  AttrStack: module_tree=False -> activation_shape=True, call order kept")


def test_ambiguous_refuses_rather_than_guesses():
    """Two streams, same shape, same count, same spacing. Must refuse."""
    m, r = run("AmbiguousShapes")
    assert r.ok is False and r.probe_points == []
    assert "ambiguous" in r.reason and "refusing to guess" in r.reason
    print(f"  AmbiguousShapes refused: {r.reason}")


def test_picks_outer_module_not_inner():
    """fc2 emits the same (B,S,D) shape as Block but is a different tensor."""
    m, r = run("ToyTransformer")
    names = [p.name for p in r.probe_points]
    assert names == ["layers.%d" % i for i in range(4)], names
    assert not any("fc" in n or "norm" in n for n in names), names
    print(f"  chose outer Block, not inner fc2/norm: {names}")


@pytest.mark.parametrize("batch,seq", list(itertools.product([1, 4], [8, 16])))
def test_D_detection_invariant_to_batch_and_seq(batch, seq):
    for name in ("ToyTransformer", "AttrStack"):
        m, r = run(name, batch=batch, seq=seq)
        assert r.ok, f"{name} B={batch} S={seq}: {r.reason}"
        assert {p.meta["D"] for p in r.probe_points} == {32}
        assert {p.meta["output_shape"] for p in r.probe_points} == {(batch, seq, 32)}
        assert len(r.probe_points) == 4


@pytest.mark.parametrize("d", [32, 64])
def test_hidden_dim_detected(d):
    m = ZOO["ToyTransformer"](d=d).eval()
    r = discover(m, m.example_inputs())
    assert r.ok and {p.meta["D"] for p in r.probe_points} == {d}
    assert f"D={d}" in r.reason


def test_same_answer_across_the_whole_sweep():
    """Probe point names must not depend on B, S, or D."""
    seen = set()
    for batch, seq in itertools.product([1, 4], [8, 16]):
        for d in (32, 64):
            m = ZOO["ToyTransformer"](d=d).eval()
            r = discover(m, m.example_inputs(batch=batch, seq=seq))
            seen.add(tuple(p.name for p in r.probe_points))
    assert len(seen) == 1, seen
    print(f"  8 B/S/D combinations -> one answer: {seen.pop()}")


def test_margin_is_what_blocks_the_ambiguous_model():
    """Documents the exact mechanism, so a threshold tweak fails loudly."""
    from probe_discovery.activation import _candidates
    from probe_discovery.module_tree import capture_shapes

    m = ZOO["AmbiguousShapes"]().eval()
    _, recs = capture_shapes(m, m.example_inputs())
    c = _candidates(m, recs)
    top, runner = c[0], c[1]
    assert top["score"] == runner["score"], (top["score"], runner["score"])
    assert {top["type_name"], runner["type_name"]} == {"Block", "Side"}
    assert top["score"] - runner["score"] < MARGIN
    print(f"  Block and Side both score {top['score']} - tie, not a near miss")


def test_no_leaked_hooks():
    for name in ZOO:
        m, _ = run(name)
        assert_no_hooks(m)
    print("  no hooks left attached after discovery")


def test_output_unchanged_when_probes_attached():
    for name in ("ToyTransformer", "AttrStack"):
        m, r = run(name)
        args = m.example_inputs()
        with torch.no_grad():
            base = m(*args)
        by_path = dict(m.named_modules())
        got, handles = [], []
        try:
            for p in r.probe_points:
                handles.append(by_path[p.name].register_forward_hook(
                    lambda _m, _i, o, p=p: got.append(p.index)))
            with torch.no_grad():
                out = m(*args)
        finally:
            for h in handles:
                h.remove()
        assert torch.equal(base, out), f"{name}: hooks changed output"
        assert sorted(got) == [0, 1, 2, 3]
    print("  re-attach from names: output bit-identical, all 4 fire")


if __name__ == "__main__":
    test_expected_outcomes()
    test_recovers_what_module_tree_refused()
    test_ambiguous_refuses_rather_than_guesses()
    test_picks_outer_module_not_inner()
    test_same_answer_across_the_whole_sweep()
    test_margin_is_what_blocks_the_ambiguous_model()
    test_no_leaked_hooks()
    test_output_unchanged_when_probes_attached()
    print("PHASE 2 OK")
