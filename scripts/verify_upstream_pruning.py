"""Verify upstream FFN channel copying on a small synthetic PyTorch model."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

UPSTREAM = Path(__file__).resolve().parents[1] / "vendor" / "Persona-Pruner"
sys.path.insert(0, str(UPSTREAM))
from persona_pruner.pruning import prune_llama_ffn


def main():
    torch.manual_seed(0)
    model = nn.Module()
    model.config = SimpleNamespace(intermediate_size=4)
    model.layers = nn.ModuleList()
    originals = []
    for _ in range(2):
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.intermediate_size = 4
        layer.mlp.up_proj = nn.Linear(3, 4, bias=True)
        layer.mlp.gate_proj = nn.Linear(3, 4, bias=True)
        layer.mlp.down_proj = nn.Linear(4, 3, bias=True)
        model.layers.append(layer)
        originals.append((layer.mlp.up_proj, layer.mlp.gate_proj, layer.mlp.down_proj))

    keep = torch.tensor([[3, 1], [2, 0]])
    inputs = torch.randn(2, 3)
    assert prune_llama_ffn(model, keep) == 2
    assert model.config.intermediate_size == 2
    for layer, old_projections, row in zip(model.layers, originals, keep):
        indices = row.sort().values
        assert len(indices.unique()) == 2 and indices.min() >= 0 and indices.max() < 4
        mlp = layer.mlp
        assert mlp.intermediate_size == 2
        old_up, old_gate, old_down = old_projections
        for new, old in [(mlp.up_proj, old_up), (mlp.gate_proj, old_gate)]:
            assert new.weight.shape == (2, 3)
            assert torch.equal(new.weight, old.weight[indices])
            assert torch.equal(new.bias, old.bias[indices])
        assert mlp.down_proj.weight.shape == (3, 2)
        assert torch.equal(mlp.down_proj.weight, old_down.weight[:, indices])
        assert torch.equal(mlp.down_proj.bias, old_down.bias)
        dense_activations = nn.functional.silu(old_gate(inputs)) * old_up(inputs)
        mask = torch.zeros(4)
        mask[indices] = 1
        expected = old_down(dense_activations * mask)
        actual = mlp.down_proj(nn.functional.silu(mlp.gate_proj(inputs)) * mlp.up_proj(inputs))
        torch.testing.assert_close(actual, expected)
    print(f"VERIFIED with torch {torch.__version__}: synthetic FFN slicing and masked-forward parity.")


if __name__ == "__main__":
    main()
