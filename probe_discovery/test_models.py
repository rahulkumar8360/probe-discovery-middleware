"""Phase 0 zoo. CPU only, hidden dim 32, 4 layers per stack.

Four models, each isolating ONE variable:

  ToyTransformer  - baseline. ModuleList container, readable names.
  OpaqueNames     - ModuleList container, MEANINGLESS names.  [naming variable]
  AttrStack       - NO container (named attributes), readable names. [container variable]
  HiddenInForward - no hookable submodules at all.

ToyTransformer vs OpaqueNames: fully isomorphic, only identifier strings differ.
ToyTransformer vs AttrStack:   same leaf sequence and parameter count, container differs.

example_inputs() returns a TUPLE, called as model(*example_inputs()).
"""

import torch
import torch.nn as nn

D = 32
B, S = 2, 7
N_LAYERS = 4


# --- readable naming ---------------------------------------------------------

class Block(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(self.norm(x))))


class ToyTransformer(nn.Module):
    """Baseline: layers.0 .. layers.3 of type Block, then final_norm."""

    def __init__(self, n_layers=N_LAYERS, d=D):
        super().__init__()
        self.d = d
        self.layers = nn.ModuleList([Block(d) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.final_norm(x)

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


# --- naming variable: same structure, meaningless identifiers ----------------

class Thing(nn.Module):
    """Same math and same leaf types as Block. Meaningless names."""

    def __init__(self, d=D):
        super().__init__()
        self.p = nn.LayerNorm(d)
        self.q = nn.Linear(d, 4 * d)
        self.r = nn.Linear(4 * d, d)

    def forward(self, x):
        return x + self.r(torch.relu(self.q(self.p(x))))


class OpaqueNames(nn.Module):
    """Isomorphic to ToyTransformer. ONLY the identifier strings differ."""

    def __init__(self, n_layers=N_LAYERS, d=D):
        super().__init__()
        self.d = d
        self.z = nn.ModuleList([Thing(d) for _ in range(n_layers)])
        self.n = nn.LayerNorm(d)

    def forward(self, x):
        for t in self.z:
            x = t(x)
        return self.n(x)

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


# --- container variable: readable names, no ModuleList ----------------------

class AttrStack(nn.Module):
    """Blocks as plain attributes. Child names are not contiguous integers."""

    def __init__(self, d=D):
        super().__init__()
        self.d = d
        self.block_a = Block(d)
        self.block_b = Block(d)
        self.block_c = Block(d)
        self.block_d = Block(d)
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x):
        x = self.block_d(self.block_c(self.block_b(self.block_a(x))))
        return self.final_norm(x)

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


# --- nothing to hook ---------------------------------------------------------

class HiddenInForward(nn.Module):
    """Matmuls written straight into forward(). No hookable submodules."""

    def __init__(self, n_layers=N_LAYERS, d=D):
        super().__init__()
        self.d = d
        self.w_in = nn.ParameterList(
            [nn.Parameter(torch.randn(d, 4 * d) * 0.02) for _ in range(n_layers)]
        )
        self.w_out = nn.ParameterList(
            [nn.Parameter(torch.randn(4 * d, d) * 0.02) for _ in range(n_layers)]
        )

    def forward(self, x):
        for w1, w2 in zip(self.w_in, self.w_out):
            x = x + torch.relu(x @ w1) @ w2
        return x

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


# --- ambiguous shapes: a side branch with the SAME (B, S, D) shape ----------

class Side(nn.Module):
    """Produces a DIFFERENT tensor with the SAME shape as the residual stream."""

    def __init__(self, d=D):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        return torch.tanh(self.lin(x))


class AmbiguousShapes(nn.Module):
    """Two parallel streams, same shape, same count, same spacing.

    Shape alone CANNOT tell the residual stream from the side branch. The
    correct Phase 2 answer is ok=False, not a coin flip.
    """

    def __init__(self, n_layers=N_LAYERS, d=D):
        super().__init__()
        self.d = d
        self.layers = nn.ModuleList([Block(d) for _ in range(n_layers)])
        self.side = nn.ModuleList([Side(d) for _ in range(n_layers)])

    def forward(self, x):
        aux = x
        for blk, sd in zip(self.layers, self.side):
            x = blk(x)
            aux = sd(aux)
        return x + aux

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


# --- graph-capture failure modes (Phase 3) ----------------------------------

class ShapeBranch(nn.Module):
    """Python branch on x.shape: export handles it, symbolic_trace cannot."""

    def __init__(self, n_layers=N_LAYERS, d=D):
        super().__init__()
        self.d = d
        self.layers = nn.ModuleList([Block(d) for _ in range(n_layers)])

    def forward(self, x):
        if x.shape[1] > 4:
            x = x * 1.0
        for b in self.layers:
            x = b(x)
        return x

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


class DataDependentBranch(nn.Module):
    """Branch on tensor VALUES. Untraceable by both tiers - a real graph break."""

    def __init__(self, n_layers=N_LAYERS, d=D):
        super().__init__()
        self.d = d
        self.layers = nn.ModuleList([Block(d) for _ in range(n_layers)])

    def forward(self, x):
        if x.sum() > 0:
            x = x * 2
        for b in self.layers:
            x = b(x)
        return x

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


class CustomPyOp(nn.Module):
    """A non-torch (numpy) op in forward. Neither tier can trace through it."""

    def __init__(self, n_layers=N_LAYERS, d=D):
        super().__init__()
        self.d = d
        self.layers = nn.ModuleList([Block(d) for _ in range(n_layers)])

    def forward(self, x):
        x = torch.from_numpy(x.detach().numpy() * 2.0)
        for b in self.layers:
            x = b(x)
        return x

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


class OpaqueDynamic(nn.Module):
    """The worst case: inline math AND data-dependent control flow.

    No submodules to hook, and no capture tier can trace it. Only a runtime
    observer (TorchDispatchMode) can see anything at all.
    """

    def __init__(self, n_layers=N_LAYERS, d=D):
        super().__init__()
        self.d = d
        self.w_in = nn.ParameterList(
            [nn.Parameter(torch.randn(d, 4 * d) * 0.02) for _ in range(n_layers)]
        )
        self.w_out = nn.ParameterList(
            [nn.Parameter(torch.randn(4 * d, d) * 0.02) for _ in range(n_layers)]
        )

    def forward(self, x):
        if x.sum() > 0:
            x = x * 1.0
        for w1, w2 in zip(self.w_in, self.w_out):
            x = x + torch.relu(x @ w1) @ w2
        return x

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


# --- structural variants (Phase 7) ------------------------------------------

class NestedStack(nn.Module):
    """Blocks two levels deep: blocks.0.0 .. blocks.1.1. Four layers total."""

    def __init__(self, d=D):
        super().__init__()
        self.d = d
        self.blocks = nn.ModuleList(
            [nn.ModuleList([Block(d) for _ in range(2)]) for _ in range(2)]
        )

    def forward(self, x):
        for pair in self.blocks:
            for b in pair:
                x = b(x)
        return x

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


class SequentialStack(nn.Module):
    """nn.Sequential. Children are 0..3, same as a ModuleList."""

    def __init__(self, n_layers=N_LAYERS, d=D):
        super().__init__()
        self.d = d
        self.seq = nn.Sequential(*[Block(d) for _ in range(n_layers)])

    def forward(self, x):
        return self.seq(x)

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


class WeightTied(nn.Module):
    """Three blocks, four layer applications: layers.0 runs twice."""

    def __init__(self, d=D):
        super().__init__()
        self.d = d
        self.layers = nn.ModuleList([Block(d) for _ in range(3)])

    def forward(self, x):
        for b in self.layers:
            x = b(x)
        return self.layers[0](x)

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


class NothingToFind(nn.Module):
    """One linear. No repetition, no residual add. EVERY method must fail."""

    def __init__(self, d=D):
        super().__init__()
        self.d = d
        self.only = nn.Linear(d, d)

    def forward(self, x):
        return self.only(x)

    def example_inputs(self, batch=B, seq=S):
        return (torch.randn(batch, seq, self.d),)


ZOO = {
    "ToyTransformer": ToyTransformer,
    "OpaqueNames": OpaqueNames,
    "AttrStack": AttrStack,
    "AmbiguousShapes": AmbiguousShapes,
    "HiddenInForward": HiddenInForward,
    "ShapeBranch": ShapeBranch,
    "DataDependentBranch": DataDependentBranch,
    "CustomPyOp": CustomPyOp,
    "OpaqueDynamic": OpaqueDynamic,
    "NestedStack": NestedStack,
    "SequentialStack": SequentialStack,
    "WeightTied": WeightTied,
    "NothingToFind": NothingToFind,
}
