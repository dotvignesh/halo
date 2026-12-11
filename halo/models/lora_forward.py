"""PEFT's LoRA linear as one autograd function, behind ``HALO_LORA_FUSED_LINEAR``: the frozen GEMM adds the scaled
adapter output in its epilogue, forward and backward, and the dropout draws PEFT's masks. Anything but one vanilla,
unmerged, active adapter over a plain, frozen, bias-free linear, with a plain dropout and one dtype that any autocast
keeps, runs PEFT's forward."""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
from peft.tuners.lora import layer as lora_layer
from torch import nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_FORWARD_ATTR = "_halo_lora_fused_linear"


def uses_lora_fused_linear() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_LORA_FUSED_LINEAR", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks or module._backward_hooks)


def _plain_linear(module: nn.Module) -> bool:
    # A DTensor (tensor parallelism) or quantized weight is a subclass of Tensor, so ``Parameter`` exactly rules both out.
    return (
        type(module) is nn.Linear
        and module.bias is None
        and not _has_hooks(module)
        and type(module.weight) is nn.Parameter
    )


def _dropout_p(module: nn.Module) -> float | None:
    """The probability the fused path drops at, 0 for none, or ``None`` where it cannot reproduce the module."""
    if _has_hooks(module):
        return None
    if type(module) is nn.Identity:
        return 0.0
    if type(module) is not nn.Dropout:
        return None
    if not module.training or module.p == 0:
        return 0.0
    # ``F.dropout`` runs ``native_dropout`` only for 0 < p < 1.
    return module.p if module.p < 1 else None


class _FusedCall(NamedTuple):
    adapter: str
    p: float
    weight: torch.Tensor
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    scaling: float


def _fused_adapter(layer: lora_layer.Linear, x: torch.Tensor) -> _FusedCall | None:
    """The one adapter the fused path serves for ``x`` with the tensors the function takes, or ``None`` where PEFT's
    forward runs."""
    if not uses_lora_fused_linear() or layer.disable_adapters or layer.merged or layer.fan_in_fan_out:
        return None
    if not x.is_cuda or x.numel() == 0:
        return None
    # Autocast to the tensors' own dtype casts nothing, so the function computes what PEFT's forward would.
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    active = [name for name in layer.active_adapters if name in layer.lora_A]
    if len(active) != 1:
        return None
    adapter = active[0]
    if adapter in layer.lora_variant or layer.lora_bias[adapter]:
        return None
    base, lora_a, lora_b = layer.get_base_layer(), layer.lora_A[adapter], layer.lora_B[adapter]
    if not (_plain_linear(base) and _plain_linear(lora_a) and _plain_linear(lora_b)) or base.weight.requires_grad:
        return None
    if not x.dtype == base.weight.dtype == lora_a.weight.dtype == lora_b.weight.dtype:
        return None
    p = _dropout_p(layer.lora_dropout[adapter])
    if p is None:
        return None
    return _FusedCall(adapter, p, base.weight, lora_a.weight, lora_b.weight, layer.scaling[adapter])


class _LoraLinear(torch.autograd.Function):
    """``x @ weight.T + scaling * dropout(x) @ lora_a.T @ lora_b.T`` with ``weight`` frozen."""

    @staticmethod
    def forward(ctx, x, weight, lora_a, lora_b, scaling, p):
        # The mask comes from ``x`` in its own layout, as ``F.dropout`` draws it.
        dropped, mask = torch.native_dropout(x, p, True) if p else (x, None)
        rows = x.reshape(-1, x.shape[-1])
        dropped = dropped.reshape(rows.shape)
        hidden = torch.mm(dropped, lora_a.t())
        out = torch.mm(hidden, lora_b.t()).addmm_(rows, weight.t(), beta=scaling)
        ctx.save_for_backward(weight, lora_a, lora_b, dropped, mask, hidden)
        ctx.scaling, ctx.p, ctx.x_shape = scaling, p, x.shape
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        weight, lora_a, lora_b, dropped, mask, hidden = ctx.saved_tensors
        grad_rows = grad_out.reshape(-1, grad_out.shape[-1])
        # The scaling rides the GEMM's alpha: one rounding and no separate multiply kernel (exact for a power of two).
        grad_hidden = hidden.new_empty(hidden.shape).addmm_(grad_rows, lora_b, beta=0, alpha=ctx.scaling)
        grad_a = torch.mm(grad_hidden.t(), dropped) if ctx.needs_input_grad[2] else None
        grad_b = None
        if ctx.needs_input_grad[3]:
            grad_b = lora_b.new_empty(lora_b.shape).addmm_(grad_rows.t(), hidden, beta=0, alpha=ctx.scaling)
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.mm(grad_hidden, lora_a)
            if mask is not None:
                grad_x = torch.ops.aten.native_dropout_backward(
                    grad_x, mask.reshape(grad_x.shape), 1.0 / (1.0 - ctx.p)
                )
            grad_x = grad_x.addmm_(grad_rows, weight).view(ctx.x_shape)
        return grad_x, None, grad_a, grad_b, None, None


def _build_forward(original):
    @functools.wraps(original)
    def forward(self, x, *args, **kwargs):
        call = None if args or kwargs else _fused_adapter(self, x)
        if call is None:
            return original(self, x, *args, **kwargs)
        return _LoraLinear.apply(x, call.weight, call.lora_a, call.lora_b, call.scaling, call.p)

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def patch_lora_linear_forward() -> None:
    """Idempotent. Replace PEFT's ``lora.Linear.forward`` with the fused forward that falls back to PEFT's; a moved
    upstream signature raises."""
    linear = lora_layer.Linear
    if getattr(linear.forward, _FORWARD_ATTR, False):
        return
    verify_upstream_parameters(linear.forward, ("self", "x", "args", "kwargs"), "patch_lora_linear_forward")
    linear.forward = _build_forward(linear.forward)
