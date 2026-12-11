"""A PEFT model's ``parameters()`` and ``train()`` over a cached flat list of its modules, behind
``HALO_CACHED_MODULE_WALKS``. A LoRA wrap adds about ten modules per adapted linear, and HF's trainer walks the tree
recursively three times a step while the GPU idles: ``model.train()``, then ``clip_grad_norm_`` and ``zero_grad`` over
``model.parameters()``. Each call reads the parameters fresh from the modules, so FSDP2's swaps show; the list is
rebuilt after a module or parameter registers on one of its modules, or any module's child count changes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from peft import PeftModel
from torch import nn
from torch.nn.modules.module import (
    register_module_module_registration_hook,
    register_module_parameter_registration_hook,
)
from transformers import PreTrainedModel

from halo.env import env_flag

_PATCHED_ATTR = "_halo_cached_module_walks"
_CACHE_ATTR = "_halo_module_walk"
# Marks a module of a cached tree, so a registration on it, and only on it, invalidates the cache.
_TRACKED_ATTR = "_halo_module_walk_tracked"
# ``train()`` of these classes does nothing to a module already in the requested mode.
_IDEMPOTENT_TRAINS = (nn.Module.train, PreTrainedModel.train)

_registrations = 0


def _count_registration(module: nn.Module, name: str, value: nn.Module | nn.Parameter | None) -> None:
    """A module or parameter registered on a module of a cached tree can change it; transient containers (such as the
    ``ModuleList`` that ``self.layers[:n]`` builds during a forward) are ignored."""
    global _registrations
    if _TRACKED_ATTR in module.__dict__:
        _registrations += 1


@dataclass
class _ModuleWalk:
    registrations: int
    children: int
    modules: list[nn.Module]
    param_modules: list[nn.Module]
    idempotent_train: bool


def uses_cached_module_walks() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_CACHED_MODULE_WALKS", True)


def _children(modules: list[nn.Module]) -> int:
    return sum(len(module._modules) for module in modules)


def _walk(root: nn.Module) -> _ModuleWalk:
    """``root``'s modules in ``modules()`` order, rebuilt where a registration or a removal may have changed them."""
    walk = root.__dict__.get(_CACHE_ATTR)
    if walk is None or walk.registrations != _registrations or walk.children != _children(walk.modules):
        modules = list(nn.Module.modules(root))
        for module in modules:
            module.__dict__[_TRACKED_ATTR] = True
        param_modules = [module for module in modules if module._parameters]
        idempotent = all(type(module).train in (*_IDEMPOTENT_TRAINS, _train) for module in modules)
        walk = _ModuleWalk(_registrations, _children(modules), modules, param_modules, idempotent)
        # The module's own dict, past ``nn.Module.__setattr__``: the cache is no attribute a state dict or repr sees.
        root.__dict__[_CACHE_ATTR] = walk
    return walk


def _parameters(self: nn.Module, recurse: bool = True) -> Iterator[nn.Parameter]:
    if not recurse or not uses_cached_module_walks():
        yield from nn.Module.parameters(self, recurse)
        return
    seen = set()
    for module in _walk(self).param_modules:
        for param in module._parameters.values():
            if param is not None and param not in seen:
                seen.add(param)
                yield param


def _train(self: nn.Module, mode: bool = True) -> nn.Module:
    if uses_cached_module_walks() and isinstance(mode, bool):
        walk = _walk(self)
        if walk.idempotent_train and all(module.training == mode for module in walk.modules):
            return self
    return nn.Module.train(self, mode)


def patch_peft_model_module_walks() -> None:
    """Idempotent. Give ``PeftModel`` the cached ``parameters()`` and ``train()``, which ``zero_grad`` and
    ``clip_grad_norm_`` reach through ``parameters()``. Raises where PEFT overrides either method itself."""
    if getattr(PeftModel.parameters, _PATCHED_ATTR, False):
        return
    for name in ("parameters", "train"):
        if getattr(PeftModel, name) is not getattr(nn.Module, name):
            raise RuntimeError(
                f"PeftModel.{name} overrides nn.Module.{name}, so the cached module walk would drop its behaviour. "
                "Set HALO_CACHED_MODULE_WALKS=0 and review patch_peft_model_module_walks against the installed PEFT."
            )
    register_module_module_registration_hook(_count_registration)
    register_module_parameter_registration_hook(_count_registration)
    for function in (_parameters, _train):
        setattr(function, _PATCHED_ATTR, True)
    PeftModel.parameters = _parameters
    PeftModel.train = _train
