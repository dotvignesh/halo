"""Muse Glimmer's decoder layer as three autograd functions around the attention kernel and the MLP's GLU: the
pre-norm, q/k/v/gate projections and q/k norm-rotary; the output gate, ``o_proj``, the sandwich boundary norms and the
MLP's gate/up; and ``down_proj`` with the last norm. Each runs the kernels' own functions with an inner context, so the
math is theirs and a checkpoint still drops and recomputes every activation."""

from __future__ import annotations

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from halo.kernels.qk_norm_rope import QKNormRopeFunction
from halo.kernels.sandwich_norm import CenteredRMSNormFunction, NormAddFunction
from halo.kernels.sigmoid_gate import SigmoidGateFunction
from halo.models.lora_forward import SharedInputLinearsFunction, SharedInputPlan


class _InnerContext:
    """The part of ``ctx`` an autograd function's static ``forward`` and ``backward`` use, for one run inside another
    function."""

    def __init__(self, *needs_input_grad: bool):
        self.needs_input_grad = needs_input_grad
        self.saved_tensors: tuple = ()

    def save_for_backward(self, *tensors) -> None:
        self.saved_tensors = tensors


def _linears_context(resolved: SharedInputPlan) -> _InnerContext:
    return _InnerContext(True, False, *(tensor.requires_grad for tensor in resolved.tensors))


def _save_inner(ctx, inner: tuple[_InnerContext, ...]) -> None:
    """Activations go through ``ctx.save_for_backward``, so a checkpoint drops and recomputes them; parameters stay on
    ``ctx`` by reference, as the model holds them anyway."""
    activations, parameters, layout = [], [], []
    for context in inner:
        slots = []
        for tensor in context.saved_tensors:
            if isinstance(tensor, nn.Parameter):
                slots.append((True, len(parameters)))
                parameters.append(tensor)
            else:
                slots.append((False, len(activations)))
                activations.append(tensor)
        layout.append(slots)
        context.saved_tensors = ()
    ctx.save_for_backward(*activations)
    ctx.inner, ctx.parameters, ctx.layout = inner, parameters, layout


def _restore_inner(ctx) -> tuple[_InnerContext, ...]:
    activations = ctx.saved_tensors
    for context, slots in zip(ctx.inner, ctx.layout, strict=True):
        context.saved_tensors = tuple(
            ctx.parameters[i] if is_parameter else activations[i] for is_parameter, i in slots
        )
    return ctx.inner


def _release_inner(ctx) -> None:
    """Called at the end of a backward: a tensor left on ``ctx`` lives until autograd frees the whole graph, which would
    keep every layer's recomputed activations to the end of the backward."""
    for context in ctx.inner:
        context.saved_tensors = ()


class AttentionInputsFunction(torch.autograd.Function):
    """``x`` to the attention's query, key and value and its gate's projection: the centered pre-norm, the q/k/v/gate
    linears on one input and the q/k norm-rotary. ``spec`` is ``(norm_weight, norm_eps, linears, qk_eps, q_scale, cos,
    sin, head_shape)`` and ``tensors`` the linears' tensors."""

    @staticmethod
    def forward(ctx, x, spec, *tensors):
        norm_weight, norm_eps, linears, qk_eps, q_scale, cos, sin, head_shape = spec
        norm = _InnerContext(True, False, False)
        normed = CenteredRMSNormFunction.forward(norm, x, norm_weight, norm_eps)
        projections_ctx = _linears_context(linears)
        projections = SharedInputLinearsFunction.forward(projections_ctx, normed, linears.plan, *tensors)
        query_ctx, key_ctx = (
            _InnerContext(True, False, False, False, False),
            _InnerContext(True, False, False, False, False),
        )
        query = QKNormRopeFunction.forward(query_ctx, projections[0].view(head_shape), qk_eps, q_scale, cos, sin)
        key = QKNormRopeFunction.forward(key_ctx, projections[1].view(head_shape), qk_eps, None, cos, sin)
        _save_inner(ctx, (norm, projections_ctx, query_ctx, key_ctx))
        ctx.shapes = tuple(projection.shape for projection in projections)
        return query, key, projections[2].view(head_shape), *projections[3:]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_query, grad_key, grad_value, *grad_rest):
        norm, projections_ctx, query_ctx, key_ctx = _restore_inner(ctx)
        grad_query = QKNormRopeFunction.backward(query_ctx, grad_query)[0]
        grad_key = QKNormRopeFunction.backward(key_ctx, grad_key)[0]
        grads = (grad_query, grad_key, grad_value, *grad_rest)
        grad_normed, _, *grad_tensors = SharedInputLinearsFunction.backward(
            projections_ctx, *(grad.reshape(shape) for grad, shape in zip(grads, ctx.shapes, strict=True))
        )
        grad_x = CenteredRMSNormFunction.backward(norm, grad_normed)[0] if ctx.needs_input_grad[0] else None
        _release_inner(ctx)
        return grad_x, None, *grad_tensors


class AttentionOutputFunction(torch.autograd.Function):
    """The attention's output to the MLP's gate and up projections: the sigmoid output gate, ``o_proj``, the post-norm
    and residual add with the next pre-norm, and the gate/up linears on that input. Returns ``(residual, gate, up)``.
    ``spec`` is ``(o_proj, post_weight, post_eps, pre_weight, pre_eps, mlp_linears)`` and ``tensors`` the two groups'
    tensors in that order."""

    @staticmethod
    def forward(ctx, attn_output, gate, residual, spec, *tensors):
        o_proj, post_weight, post_eps, pre_weight, pre_eps, mlp_linears = spec
        split = len(o_proj.tensors)
        gate_ctx = _InnerContext(True, True)
        gated = SigmoidGateFunction.forward(gate_ctx, attn_output.reshape(gate.shape), gate)
        o_ctx = _linears_context(o_proj)
        (projected,) = SharedInputLinearsFunction.forward(o_ctx, gated, o_proj.plan, *tensors[:split])
        boundary = _InnerContext(True, True, False, False, False, False)
        total, mlp_input = NormAddFunction.forward(
            boundary, projected, residual, post_weight, post_eps, pre_weight, pre_eps
        )
        mlp_ctx = _linears_context(mlp_linears)
        mlp_gate, mlp_up = SharedInputLinearsFunction.forward(mlp_ctx, mlp_input, mlp_linears.plan, *tensors[split:])
        _save_inner(ctx, (gate_ctx, o_ctx, boundary, mlp_ctx))
        ctx.attn_shape = attn_output.shape
        return total, mlp_gate, mlp_up

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_total, grad_mlp_gate, grad_mlp_up):
        gate_ctx, o_ctx, boundary, mlp_ctx = _restore_inner(ctx)
        grad_mlp_input, _, *grad_mlp = SharedInputLinearsFunction.backward(mlp_ctx, grad_mlp_gate, grad_mlp_up)
        grad_projected, grad_residual, *_ = NormAddFunction.backward(boundary, grad_total, grad_mlp_input)
        grad_gated, _, *grad_o = SharedInputLinearsFunction.backward(o_ctx, grad_projected)
        grad_attn, grad_gate = SigmoidGateFunction.backward(gate_ctx, grad_gated)
        _release_inner(ctx)
        return grad_attn.reshape(ctx.attn_shape), grad_gate, grad_residual, None, *grad_o, *grad_mlp


class MlpOutputFunction(torch.autograd.Function):
    """``down_proj`` of the GLU's output, its post-norm and the residual add. ``spec`` is ``(down_proj, weight,
    eps)``."""

    @staticmethod
    def forward(ctx, hidden, residual, spec, *tensors):
        down_proj, weight, eps = spec
        down_ctx = _linears_context(down_proj)
        (projected,) = SharedInputLinearsFunction.forward(down_ctx, hidden, down_proj.plan, *tensors)
        norm = _InnerContext(True, True, False, False, False, False)
        out = NormAddFunction.forward(norm, projected, residual, weight, eps, None, None)
        _save_inner(ctx, (down_ctx, norm))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        down_ctx, norm = _restore_inner(ctx)
        grad_projected, grad_residual, *_ = NormAddFunction.backward(norm, grad_out)
        grad_hidden, _, *grad_tensors = SharedInputLinearsFunction.backward(down_ctx, grad_projected)
        _release_inner(ctx)
        return grad_hidden, grad_residual, None, *grad_tensors
