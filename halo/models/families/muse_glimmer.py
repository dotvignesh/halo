"""Muse Glimmer's sandwich norms on the Triton kernels of ``halo/kernels/sandwich_norm.py``, behind
``HALO_GLIMMER_NORM_KERNELS``: a decoder layer runs its input norm, its attention-to-MLP boundary (post-norm, residual
add, pre-norm) and its closing post-norm and add as three kernels a direction, where the eager form launches some forty.
Upstream's forward is the reference and the fallback wherever the kernels cannot run, so the knob off runs its
arithmetic."""

from __future__ import annotations

import functools
import logging

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.sandwich_norm import centered_rms_norm, norm_residual, norm_residual_norm, warm_sandwich_norm_kernels
from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FORWARD_ATTR = "_halo_sandwich_norm_kernels"
_NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
# The reason of a call off CUDA or with no rows: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA or empty input"
_warned_fallbacks: set[str] = set()


def uses_glimmer_norm_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_GLIMMER_NORM_KERNELS", True)


def _unfusable_reason(layer: nn.Module, hidden_states: torch.Tensor) -> str | None:
    """Why the kernels cannot run this call, or ``None``: the layer's norms first, then the call's tensor."""
    norms = [getattr(layer, name) for name in _NORMS]
    if any(type(norm) is not modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm for norm in norms):
        return "a norm that is not upstream's centered RMS norm"
    if any(n._forward_hooks or n._forward_pre_hooks or n._backward_hooks or n._backward_pre_hooks for n in norms):
        return "a forward or backward hook on a norm"
    # A DTensor parameter is a subclass of Tensor, which this layer cannot import to test for.
    if any(type(norm.weight) is not nn.Parameter for norm in norms):
        return "norm weights that are not plain tensors, as sharded DTensors are"
    if not hidden_states.is_cuda or hidden_states.numel() == 0:
        return _EXPECTED_FALLBACK
    if hidden_states.dtype not in _SUPPORTED_DTYPES:
        return f"hidden states in {hidden_states.dtype} (bf16, fp16 or fp32)"
    device_type = hidden_states.device.type
    if torch.is_autocast_enabled(device_type) and hidden_states.dtype != torch.get_autocast_dtype(device_type):
        return f"hidden states in {hidden_states.dtype} under {torch.get_autocast_dtype(device_type)} autocast"
    return None


def is_sandwich_norm_fusable(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether ``layer`` runs its norms on the kernels for ``hidden_states``: the knob is on, the hidden states are CUDA
    bf16, fp16 or fp32 (the active autocast's dtype under autocast), and the four norms are upstream's, hook-free, with
    plain weights. Frozen and trained weights both run on the kernels. A layer the knob would take but that cannot run
    logs its reason once on rank 0."""
    if not uses_glimmer_norm_kernels():
        return False
    reason = _unfusable_reason(layer, hidden_states)
    if reason is None:
        return True
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Muse Glimmer's decoder layer runs upstream's norms where it has %s.",
            reason,
        )
    return False


def _build_forward(original):
    @functools.wraps(original)
    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
    ):
        if not is_sandwich_norm_fusable(self, hidden_states):
            return original(self, hidden_states, position_embeddings, attention_mask, position_ids, cache, **kwargs)
        norm = self.input_layernorm
        attention_input = centered_rms_norm(hidden_states, norm.weight, norm.eps)
        attention_output, _ = self.self_attn(
            hidden_states=attention_input,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        post, pre = self.post_attention_layernorm, self.pre_feedforward_layernorm
        residual, mlp_input = norm_residual_norm(
            attention_output, hidden_states, post.weight, post.eps, pre.weight, pre.eps
        )
        norm = self.post_feedforward_layernorm
        return norm_residual(self.mlp(mlp_input), residual, norm.weight, norm.eps)

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def patch_muse_glimmer_decoder_layer() -> None:
    """Idempotent. Replace ``MuseGlimmerTextDecoderLayer.forward`` with the kernel forward that falls back to
    upstream's; a moved upstream signature raises."""
    layer_cls = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    if getattr(layer_cls.forward, _FORWARD_ATTR, False):
        return
    verify_upstream_parameters(
        layer_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "patch_muse_glimmer_decoder_layer",
    )
    patch_layer_forward(layer_cls, _build_forward(layer_cls.forward))


def warm_glimmer_norms(model: nn.Module) -> None:
    """Compile the norm kernels each CUDA decoder layer of ``model`` runs, at its width and in its norm weights' dtype,
    which the loaders give the hidden states too, so no step compiles one. Rank-local, no collective; a no-op with the
    knob off."""
    if not uses_glimmer_norm_kernels() or not torch.cuda.is_available():
        return
    layouts = {
        (layer.input_layernorm.weight.device, layer.input_layernorm.weight.dtype, layer.hidden_size)
        for layer in model.modules()
        if isinstance(layer, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)
    }
    for device, dtype, hidden in sorted(layouts, key=str):
        if device.type == "cuda" and dtype in _SUPPORTED_DTYPES:
            warm_sandwich_norm_kernels(device, dtype, dtype, hidden)


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    patch_muse_glimmer_decoder_layer()
    register_kernel_warmup(warm_glimmer_norms)
