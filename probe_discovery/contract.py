"""Phase 0: the shared contract every discovery method must speak.

No discovery logic lives here. This module only defines the vocabulary.
"""

from dataclasses import dataclass, field


# Per-method confidence ceiling. A method may never report above its own
# ceiling, which is what makes the fallback chain monotone and lets a single
# global threshold mean the same thing for every method.
MAX_CONFIDENCE = {
    "module_tree": 0.95,
    "activation_shape": 0.80,
    "fx": 0.70,
    "graph_probe": 0.60,     # module-less models: probes live in the graph
    "autograd": 0.40,        # observation only - can never clear the threshold
}

# Below this, ok must be False. Note autograd's ceiling (0.40) sits under it:
# autograd discovery is never self-sufficient by construction.
CONFIDENCE_THRESHOLD = 0.5


@dataclass
class ProbePoint:
    """One point where a residual-stream tensor (B, S, D) can be read."""

    name: str        # dotted module path from named_modules(); "" if not module-backed
    kind: str        # "module" | "graph_node" | "autograd_node"
    type_name: str
    index: int       # layer order, 0-based
    meta: dict = field(default_factory=dict)


@dataclass
class DiscoveryResult:
    """The one and only return type of a discovery method.

    Construct via finalize(); direct construction is validated, not blocked,
    so a hand-built result that breaks the invariant fails loudly here.
    """

    ok: bool
    method: str      # "module_tree" | "activation_shape" | "fx" | "autograd"
    probe_points: list[ProbePoint]
    confidence: float   # 0.0-1.0
    reason: str         # failure reason, or evidence summary on success
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.method not in MAX_CONFIDENCE:
            raise ValueError(f"unknown method {self.method!r}")
        ceiling = MAX_CONFIDENCE[self.method]
        if not 0.0 <= self.confidence <= ceiling:
            raise ValueError(
                f"{self.method} confidence {self.confidence} outside [0.0, {ceiling}]"
            )
        if self.ok != (self.confidence >= CONFIDENCE_THRESHOLD):
            raise ValueError(
                f"ok={self.ok} contradicts confidence={self.confidence} "
                f"vs threshold {CONFIDENCE_THRESHOLD}"
            )



def finalize(method, points, confidence, reason, warnings=None):
    """The only sanctioned way to build a DiscoveryResult.

    Clamps confidence to the method's ceiling and derives ok from the global
    threshold, so no method can over-report and the fallback chain stays
    monotone. A clamp is recorded as a warning rather than silently applied.
    """
    ceiling = MAX_CONFIDENCE[method]
    warnings = list(warnings or [])
    # round before clamping: float arithmetic in the callers (0.95 - 0.05)
    # produces 0.8999999999999999, which breaks threshold comparisons
    # and serialises badly in Phase 6.
    clamped = round(min(max(float(confidence), 0.0), ceiling), 4)
    if clamped != round(float(confidence), 4):
        warnings.append(
            f"confidence {confidence} clamped to {method} ceiling {ceiling}"
        )
    return DiscoveryResult(
        ok=clamped >= CONFIDENCE_THRESHOLD,
        method=method,
        probe_points=list(points),
        confidence=clamped,
        reason=reason,
        warnings=warnings,
    )
