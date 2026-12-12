"""PEFT's LoRA linear as one autograd function, behind ``HALO_LORA_FUSED_LINEAR``: the frozen GEMM adds the scaled
adapter output in its epilogue, forward and backward, and the dropout draws PEFT's masks. Linears reading one input run
as one function that sums its gradient in place (``HALO_LORA_SHARED_INPUT``). Anything but one vanilla, unmerged, active
adapter over a plain, frozen, bias-free linear, with a plain dropout and one dtype any autocast keeps, runs PEFT's."""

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


def uses_lora_shared_input() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_LORA_SHARED_INPUT", True)


class SharedInputLinearsFunction(torch.autograd.Function):
    """Frozen linears reading one ``x``, each ``x @ weight.T`` plus, where it holds an adapter, ``scaling * dropout(x)
    @ lora_a.T @ lora_b.T``, with ``x``'s gradient accumulated in one buffer. ``plan`` holds ``(adapted, scaling, p)``
    per linear and ``tensors`` its ``weight`` and, where adapted, ``lora_a`` and ``lora_b``."""

    @staticmethod
    def forward(ctx, x, plan, *tensors):
        rows = x.reshape(-1, x.shape[-1])
        outputs, activations, cursor = [], [], 0
        for adapted, scaling, p in plan:
            weight = tensors[cursor]
            if adapted:
                lora_a, lora_b = tensors[cursor + 1], tensors[cursor + 2]
                # Drawn in the group's order, as the linears called one after another draw them.
                dropped, mask = torch.native_dropout(x, p, True) if p else (x, None)
                dropped = dropped.reshape(rows.shape)
                hidden = torch.mm(dropped, lora_a.t())
                out = torch.mm(hidden, lora_b.t()).addmm_(rows, weight.t(), beta=scaling)
                activations += [dropped, mask, hidden]
            else:
                out = torch.mm(rows, weight.t())
            cursor += 3 if adapted else 1
            outputs.append(out.view(*x.shape[:-1], out.shape[-1]))
        ctx.save_for_backward(*tensors, *activations)
        ctx.plan, ctx.x_shape, ctx.count = plan, x.shape, len(tensors)
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        # Read once: a non-reentrant checkpoint unpacks each saved tensor a single time.
        saved = ctx.saved_tensors
        tensors, activations = saved[: ctx.count], saved[ctx.count :]
        grads: list[torch.Tensor | None] = [None] * ctx.count
        grad_x = None
        cursor = 0
        for (adapted, scaling, p), grad_out in zip(ctx.plan, grad_outputs, strict=True):
            weight = tensors[cursor]
            grad_rows = grad_out.reshape(-1, grad_out.shape[-1])
            if adapted:
                lora_a, lora_b = tensors[cursor + 1], tensors[cursor + 2]
                dropped, mask, hidden = activations[:3]
                activations = activations[3:]
                grad_hidden = hidden.new_empty(hidden.shape).addmm_(grad_rows, lora_b, beta=0, alpha=scaling)
                if ctx.needs_input_grad[2 + cursor + 1]:
                    grads[cursor + 1] = torch.mm(grad_hidden.t(), dropped)
                if ctx.needs_input_grad[2 + cursor + 2]:
                    grads[cursor + 2] = lora_b.new_empty(lora_b.shape).addmm_(
                        grad_rows.t(), hidden, beta=0, alpha=scaling
                    )
                if ctx.needs_input_grad[0]:
                    through = torch.mm(grad_hidden, lora_a)
                    if mask is not None:
                        mask = mask.reshape(through.shape)
                    # The first adapter's masked gradient starts the buffer; each later one lands in it in one pass.
                    if grad_x is None:
                        grad_x = (
                            through
                            if mask is None
                            else torch.ops.aten.native_dropout_backward(through, mask, 1 / (1 - p))
                        )
                    elif mask is None:
                        grad_x.add_(through)
                    else:
                        grad_x.addcmul_(through, mask, value=1 / (1 - p))
                    grad_x.addmm_(grad_rows, weight)
            elif ctx.needs_input_grad[0]:
                grad_x = torch.mm(grad_rows, weight) if grad_x is None else grad_x.addmm_(grad_rows, weight)
            cursor += 3 if adapted else 1
        return None if grad_x is None else grad_x.view(ctx.x_shape), None, *grads


def _shared_input_member(module: nn.Module, x: torch.Tensor) -> tuple | None:
    """``(adapted, scaling, p)`` and the tensors one linear adds to a shared-input group, or ``None`` where the group
    cannot reproduce its forward: a LoRA layer the fused path takes, hook-free, or a plain frozen linear."""
    if isinstance(module, lora_layer.Linear):
        call = None if _has_hooks(module) else _fused_adapter(module, x)
        if call is None:
            return None
        return (True, call.scaling, call.p), (call.weight, call.lora_a, call.lora_b)
    if _plain_linear(module) and not module.weight.requires_grad and module.weight.dtype == x.dtype:
        return (False, 1.0, 0.0), (module.weight,)
    return None


class SharedInputPlan(NamedTuple):
    """What :class:`SharedInputLinearsFunction` takes after ``x``: ``(adapted, scaling, p)`` per linear, and each
    linear's ``weight`` and, where adapted, ``lora_a`` and ``lora_b``."""

    plan: tuple[tuple[bool, float, float], ...]
    tensors: tuple[torch.Tensor, ...]


def resolve_shared_input_plan(x: torch.Tensor, linears: tuple[nn.Module, ...]) -> SharedInputPlan | None:
    """The plan that runs ``linears`` on ``x`` as one function, behind ``HALO_LORA_SHARED_INPUT``, or ``None`` unless
    every linear is a LoRA layer the fused path takes or a plain frozen linear."""
    if not uses_lora_shared_input() or not x.is_cuda or x.numel() == 0:
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype:
        return None
    plan, tensors = [], []
    for module in linears:
        member = _shared_input_member(module, x)
        if member is None:
            return None
        plan.append(member[0])
        tensors += member[1]
    return SharedInputPlan(tuple(plan), tuple(tensors))


def shared_input_linears(x: torch.Tensor, linears: tuple[nn.Module, ...]) -> tuple[torch.Tensor, ...] | None:
    """Each of ``linears`` applied to ``x`` in order, as one autograd function whose backward sums ``x``'s gradient in
    place instead of in autograd's separate adds. ``None`` where :func:`resolve_shared_input_plan` refuses; the caller
    then calls each linear."""
    resolved = resolve_shared_input_plan(x, linears)
    if resolved is None:
        return None
    return SharedInputLinearsFunction.apply(x, resolved.plan, *resolved.tensors)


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
