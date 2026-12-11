#!/usr/bin/env python
"""A PEFT model's cached ``parameters()`` and ``train()`` against ``nn.Module``'s own walks: the same parameters in the
same order, a tree that changes after the first walk, a parameter swapped in place, the modes ``train()`` leaves, and
the class whose ``train()`` keeps the walk out."""

import copy
from unittest import mock

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn

from halo.models import module_walks
from halo.models.module_walks import patch_peft_model_module_walks

_DIM = 8


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(_DIM, _DIM)
        self.act = nn.ReLU()
        self.down = nn.Linear(_DIM, _DIM)

    def forward(self, hidden):
        return self.down(self.act(self.up(hidden)))


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, _DIM)
        self.layers = nn.ModuleList(_Block() for _ in range(3))
        self.head = nn.Linear(_DIM, 16, bias=False)
        self.head.weight = self.embed.weight  # A tied pair: one parameter under two modules.

    def forward(self, ids):
        hidden = self.embed(ids)
        for layer in self.layers[: len(self.layers)]:
            hidden = layer(hidden)
        return self.head(hidden)


class _ResetOnTrain(nn.Module):
    """A ``train()`` with a side effect even when the mode does not change."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def train(self, mode: bool = True):
        self.calls += 1
        return super().train(mode)


@pytest.fixture(autouse=True)
def _patched(monkeypatch):
    monkeypatch.setenv("HALO_CACHED_MODULE_WALKS", "1")
    patch_peft_model_module_walks()


def _model() -> PeftModel:
    torch.manual_seed(0)
    return get_peft_model(_Net(), LoraConfig(r=2, lora_alpha=4, lora_dropout=0.1, target_modules=["up", "down"]))


def _stock(model: nn.Module) -> list[int]:
    return [id(p) for p in nn.Module.parameters(model)]


def _cached(model: nn.Module) -> list[int]:
    return [id(p) for p in model.parameters()]


def test_parameters_match_the_stock_walk():
    model = _model()
    assert _cached(model) == _stock(model)
    assert len(_cached(model)) == len(set(_cached(model))), "the tied weight came twice"
    assert [id(p) for p in model.parameters(recurse=False)] == [id(p) for p in nn.Module.parameters(model, False)]


def test_parameters_follow_a_changed_tree():
    model = _model()
    _cached(model)  # Fills the cache.
    model.add_adapter("second", LoraConfig(r=2, target_modules=["up"]))
    assert _cached(model) == _stock(model), "a registered adapter is missing"
    layer = model.base_model.model.layers[0].up
    del layer.lora_A["second"]
    assert _cached(model) == _stock(model), "a deleted module's parameters remain"
    model.base_model.model.layers[1].act.register_parameter("added", nn.Parameter(torch.zeros(_DIM)))
    assert _cached(model) == _stock(model), "a parameter registered on a parameterless module is missing"
    replacement = nn.Parameter(torch.zeros(_DIM, _DIM))
    layer.base_layer._parameters["weight"] = replacement  # As FSDP2 swaps a parameter, past every hook.
    assert id(replacement) in _cached(model)
    assert _cached(model) == _stock(model)


def test_zero_grad_clears_every_gradient():
    model = _model()
    model(torch.randint(0, 16, (2, 5))).sum().backward()
    assert any(p.grad is not None for p in nn.Module.parameters(model))
    model.zero_grad()
    assert all(p.grad is None for p in nn.Module.parameters(model))


def test_train_sets_every_mode_and_skips_a_settled_tree():
    model = _model()
    model.eval()
    model.train()
    assert all(m.training for m in model.modules())
    model.base_model.model.layers[1].eval()
    model.train()
    assert all(m.training for m in model.modules()), "a module left in eval stayed there"
    with mock.patch.object(nn.Module, "train", autospec=True, wraps=nn.Module.train) as stock:
        assert model.train() is model
        assert stock.call_count == 0, "a tree already in train mode was walked again"
        model.train(False)
        assert stock.call_count > 0
    assert not any(m.training for m in model.modules())


def test_a_train_with_side_effects_keeps_the_stock_walk():
    model = _model()
    model.base_model.model.extra = _ResetOnTrain()
    model.train()
    calls = model.base_model.model.extra.calls
    model.train()
    assert model.base_model.model.extra.calls == calls + 1, "the override's train() was skipped"


def test_switch_off_runs_the_stock_walks(monkeypatch):
    model = _model()
    monkeypatch.setenv("HALO_CACHED_MODULE_WALKS", "0")
    with mock.patch.object(module_walks, "_walk", side_effect=AssertionError("walked the cache")):
        model.train()
        assert _cached(model) == _stock(model)


def test_a_deep_copy_walks_its_own_modules():
    model = _model()
    _cached(model)
    clone = copy.deepcopy(model)
    assert set(_cached(clone)).isdisjoint(_cached(model))
    assert _cached(clone) == _stock(clone)


def test_transient_modulelist_slice_does_not_invalidate_the_cache():
    """Slicing ``self.layers[:n]`` during forward builds a temporary ``ModuleList`` that fires the global registration
    hook; that must not force a full ``modules()`` rebuild on every step."""
    model = _model()
    _cached(model)
    with mock.patch.object(nn.Module, "modules", wraps=nn.Module.modules) as stock_modules:
        model(torch.randint(0, 16, (2, 5)))
        assert _cached(model) == _stock(model)
        assert stock_modules.call_count == 0, "a transient ModuleList slice invalidated the cached walk"


def test_patch_refuses_a_peft_override(monkeypatch):
    monkeypatch.setattr(PeftModel, "parameters", lambda self, recurse=True: iter(()))
    with pytest.raises(RuntimeError, match="overrides nn.Module.parameters"):
        patch_peft_model_module_walks()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
