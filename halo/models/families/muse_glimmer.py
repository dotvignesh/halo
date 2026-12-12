"""Muse Glimmer's decoder on Halo's kernels: the sandwich norms, q/k norm-rotary and output gate
(``HALO_GLIMMER_NORM_KERNELS``), one-document attention on FA4's dense kernel (``HALO_GLIMMER_DENSE_FA4``), the MLP
on the fused GLU, each layer as three autograd functions (``HALO_GLIMMER_LAYER_FUNCTIONS``) and the training head on a
chunked fused cross-entropy (``HALO_GLIMMER_FUSED_HEAD``). Upstream's forwards are the reference and the fallback."""

from __future__ import annotations

import functools
import logging
from typing import NamedTuple

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, resolve_fused_glu_mul
from halo.kernels.fused_head_ce import fused_head_ce, warm_fused_head_ce_kernels
from halo.kernels.qk_norm_rope import qk_norm_rope, warm_qk_norm_rope_kernels
from halo.kernels.sandwich_norm import centered_rms_norm, norm_residual, norm_residual_norm, warm_sandwich_norm_kernels
from halo.kernels.sigmoid_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from halo.log import warn_once
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.families.muse_glimmer_layer import AttentionInputsFunction, AttentionOutputFunction, MlpOutputFunction
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.lora_forward import SharedInputPlan, resolve_shared_input_plan, shared_input_linears
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FORWARD_ATTR = "_halo_glimmer_norm_kernels"
# The MLP's fused combine, probed from its activation once per module.
_GLU_ATTR = "_halo_glu_combine"
_NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
# The reason of a call off CUDA or with no rows: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA or empty input"
_warned_fallbacks: set[str] = set()


def uses_glimmer_norm_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_GLIMMER_NORM_KERNELS", True)


def uses_glimmer_fused_head() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_GLIMMER_FUSED_HEAD", True)


def uses_glimmer_dense_fa4() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_GLIMMER_DENSE_FA4", True)


def uses_glimmer_layer_functions() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_GLIMMER_LAYER_FUNCTIONS", True)


def _has_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks or module._backward_hooks)


def _tensor_reason(hidden_states: torch.Tensor) -> str | None:
    if not hidden_states.is_cuda or hidden_states.numel() == 0:
        return _EXPECTED_FALLBACK
    if hidden_states.dtype not in _SUPPORTED_DTYPES:
        return f"hidden states in {hidden_states.dtype} (bf16, fp16 or fp32)"
    device_type = hidden_states.device.type
    if torch.is_autocast_enabled(device_type) and hidden_states.dtype != torch.get_autocast_dtype(device_type):
        return f"hidden states in {hidden_states.dtype} under {torch.get_autocast_dtype(device_type)} autocast"
    return None


def _layer_reason(layer: nn.Module, hidden_states: torch.Tensor) -> str | None:
    """Why the sandwich-norm kernels cannot run this call, or ``None``: the layer's norms first, then the tensor."""
    norms = [getattr(layer, name) for name in _NORMS]
    if any(type(norm) is not modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm for norm in norms):
        return "a norm that is not upstream's centered RMS norm"
    if any(_has_hooks(norm) for norm in norms):
        return "a forward or backward hook on a norm"
    # A DTensor parameter is a subclass of Tensor, which this layer cannot import to test for.
    if any(type(norm.weight) is not nn.Parameter for norm in norms):
        return "norm weights that are not plain tensors, as sharded DTensors are"
    return _tensor_reason(hidden_states)


def _attention_reason(attention: nn.Module, hidden_states: torch.Tensor, cache) -> str | None:
    """Why the q/k kernel cannot run this call, or ``None``: the attention's norm and projections, then the tensor."""
    norm = attention.qk_norm
    if type(norm) is not modeling_muse_glimmer.MuseGlimmerRMSNorm or norm.with_scale or _has_hooks(norm):
        return "a q/k norm that is not upstream's weightless RMS norm, or one with a hook"
    if cache is not None:
        return "a KV cache"
    if attention.head_dim & (attention.head_dim - 1):
        return f"head_dim {attention.head_dim}, not a power of two"
    # Tensor parallelism shards the projections into DTensors, which the kernel does not take.
    if any(type(proj.weight) is not nn.Parameter for proj in (attention.q_proj, attention.k_proj)):
        return "q or k projection weights that are not plain tensors, as sharded DTensors are"
    return _tensor_reason(hidden_states)


def _fusable(reason: str | None, where: str) -> bool:
    """Whether a call runs the kernels: the knob is on and ``reason`` is ``None``. A reason other than an expected one
    logs once on rank 0."""
    if not uses_glimmer_norm_kernels():
        return False
    if reason is None:
        return True
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(
            logger,
            _warned_fallbacks,
            reason,
            "Muse Glimmer's %s runs upstream's forward where it has %s.",
            where,
            reason,
        )
    return False


def is_sandwich_norm_fusable(layer: nn.Module, hidden_states: torch.Tensor) -> bool:
    """Whether ``layer`` runs its norms on the kernels for ``hidden_states``: the knob is on, the hidden states are CUDA
    bf16, fp16 or fp32 (the active autocast's dtype under autocast), and the four norms are upstream's, hook-free, with
    plain weights. Frozen and trained weights both run on the kernels."""
    return _fusable(_layer_reason(layer, hidden_states), "decoder layer")


def is_qk_norm_fusable(attention: nn.Module, hidden_states: torch.Tensor, cache=None) -> bool:
    """Whether ``attention`` runs its q/k norm, query scale and rotary on the kernel: the knob is on, no KV cache, a
    power-of-two head_dim, upstream's hook-free weightless norm, unsharded q and k projections and hidden states as
    :func:`is_sandwich_norm_fusable` takes them."""
    return _fusable(_attention_reason(attention, hidden_states, cache), "attention")


def _try_direct_fa4(
    attention: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor | None:
    """Direct FA4 dense call for unpadded, unpacked batches (including one-document batches carrying a single-segment
    ``[0, S]`` ``cu_seq_lens``), bypassing transformers' transpose-back, kwargs builder and slower varlen kernel."""
    if (
        not uses_glimmer_dense_fa4()
        or attention.config._attn_implementation != "flash_attention_4"
        or attention_mask is not None
        or not attention.is_causal
        or query.dtype not in (torch.bfloat16, torch.float16)
        or (attention.training and attention.attention_dropout > 0)
        or kwargs.get("output_attentions")
        or kwargs.get("block_table") is not None
        or kwargs.get("s_aux") is not None
    ):
        return None
    batch, seq_len = query.shape[0], query.shape[1]
    cu_q, cu_k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
    max_q, max_k = kwargs.get("max_length_q"), kwargs.get("max_length_k")
    if cu_q is not None or cu_k is not None:
        # One-document varlen set from DataCollator: [0, S] on a [1, S] batch is mathematically dense attention.
        if not (
            batch == 1
            and cu_q is not None
            and cu_k is not None
            and cu_q.numel() == 2
            and cu_k.numel() == 2
            and max_q == seq_len
            and max_k == seq_len
        ):
            return None
    elif kwargs.get("position_ids") is not None and batch == 1:
        # Without cu_seq_lens, batch=1 could be a packed multi-document row; stay on transformers' path.
        # (Multi-row batches with attention_mask=None are never packed in transformers' _is_packed_sequence.)
        return None
    dense_fn = flash_kernel("flash_attention_4", varlen=False)
    window = attention.sliding_window
    window_size = (window - 1, window - 1) if window is not None and seq_len > window else (None, None)
    out = dense_fn(
        query,
        key,
        value,
        softmax_scale=attention.scaling,
        causal=True,
        window_size=window_size,
        deterministic=flash_attention_deterministic(),
    )
    return out[0] if isinstance(out, tuple) else out


def _attend(attention: nn.Module, query, key, value, attention_mask, kwargs: dict) -> tuple:
    """``(output, weights)`` of the attention over ``[batch, tokens, heads, head_dim]`` query, key and value, on FA4's
    dense kernel where :func:`_try_direct_fa4` serves the call, else on the configured interface."""
    attn_output = _try_direct_fa4(attention, query, key, value, attention_mask, kwargs)
    if attn_output is not None:
        return attn_output, None
    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        attention.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    return attention_interface(
        attention,
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attention_mask,
        dropout=attention.attention_dropout if attention.training else 0.0,
        scaling=attention.scaling,
        sliding_window=attention.sliding_window,
        **kwargs,
    )


def _build_attention_forward(original):
    @functools.wraps(original)
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        if not is_qk_norm_fusable(self, hidden_states, cache):
            return original(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = (None, None) if position_embeddings is None else position_embeddings
        eps = self.qk_norm.eps
        # The gate joins q, k and v only where the attention between them draws no random numbers.
        linears = (self.q_proj, self.k_proj, self.v_proj)
        if not (self.training and self.attention_dropout > 0):
            linears += (self.gate_proj,)
        projections = shared_input_linears(hidden_states, linears)
        if projections is None:
            projections = tuple(linear(hidden_states) for linear in linears[:3])
        query = qk_norm_rope(projections[0].view(hidden_shape), eps, self.qk_scale_factor, cos, sin)
        key = qk_norm_rope(projections[1].view(hidden_shape), eps, None, cos, sin)
        value = projections[2].view(hidden_shape)
        attn_output, attn_weights = _attend(self, query, key, value, attention_mask, kwargs)
        attn_output = attn_output.reshape(*input_shape, -1)
        gate = projections[3] if len(projections) == 4 else self.gate_proj(hidden_states)
        attn_output = sigmoid_gate(attn_output, gate)
        return self.o_proj(attn_output), attn_weights

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def patch_muse_glimmer_attention() -> None:
    """Idempotent. Replace ``MuseGlimmerTextAttention.forward`` with the q/k kernel forward that falls back to
    upstream's; a moved upstream signature raises."""
    attention_cls = modeling_muse_glimmer.MuseGlimmerTextAttention
    if getattr(attention_cls.forward, _FORWARD_ATTR, False):
        return
    verify_upstream_parameters(
        attention_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "patch_muse_glimmer_attention",
    )
    patch_layer_forward(attention_cls, _build_attention_forward(attention_cls.forward))


def _glu_combine(mlp: nn.Module) -> GluCombine | None:
    if _GLU_ATTR not in mlp.__dict__:
        mlp.__dict__[_GLU_ATTR] = resolve_fused_glu_mul(mlp.act_fn)
    return mlp.__dict__[_GLU_ATTR]


def _build_mlp_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        combine = _glu_combine(self)
        if combine is None:
            return original(self, x)
        projections = shared_input_linears(x, (self.gate_proj, self.up_proj))
        gate, up = projections if projections is not None else (self.gate_proj(x), self.up_proj(x))
        return self.down_proj(combine(gate, up))

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def patch_muse_glimmer_mlp() -> None:
    """Idempotent. Replace ``MuseGlimmerTextMLP.forward`` with one whose ``act(gate) * up`` runs on the fused GLU
    combine where the activation is one the kernel computes exactly; a moved upstream signature raises."""
    mlp_cls = modeling_muse_glimmer.MuseGlimmerTextMLP
    if getattr(mlp_cls.forward, _FORWARD_ATTR, False):
        return
    verify_upstream_parameters(mlp_cls.forward, ("self", "x"), "patch_muse_glimmer_mlp")
    patch_layer_forward(mlp_cls, _build_mlp_forward(mlp_cls.forward))


class _LayerPlan(NamedTuple):
    attention_inputs: SharedInputPlan
    o_proj: SharedInputPlan
    mlp_inputs: SharedInputPlan
    down_proj: SharedInputPlan


def _layer_plan(layer: nn.Module, hidden_states: torch.Tensor, cache) -> _LayerPlan | None:
    """The linears' plans when the layer runs as :mod:`halo.models.families.muse_glimmer_layer`'s three functions, or
    ``None`` where a part of it cannot: a hooked attention or MLP, trainable norms, attention dropout, the q/k kernel or
    a fused GLU refusing, or a linear the shared-input path does not take. ``hidden_states`` stands in for every
    linear's input, which shares its dtype and device."""
    attention, mlp = layer.self_attn, layer.mlp
    if not uses_glimmer_layer_functions() or _has_hooks(attention) or _has_hooks(mlp):
        return None
    if any(getattr(layer, name).weight.requires_grad for name in _NORMS):
        return None
    if attention.training and attention.attention_dropout > 0:
        return None
    if not is_qk_norm_fusable(attention, hidden_states, cache) or _glu_combine(mlp) is None:
        return None
    plans = (
        resolve_shared_input_plan(
            hidden_states, (attention.q_proj, attention.k_proj, attention.v_proj, attention.gate_proj)
        ),
        resolve_shared_input_plan(hidden_states, (attention.o_proj,)),
        resolve_shared_input_plan(hidden_states, (mlp.gate_proj, mlp.up_proj)),
        resolve_shared_input_plan(hidden_states, (mlp.down_proj,)),
    )
    return None if any(plan is None for plan in plans) else _LayerPlan(*plans)


def _run_layer_functions(layer, plan: _LayerPlan, hidden_states, position_embeddings, attention_mask, kwargs):
    attention, mlp = layer.self_attn, layer.mlp
    input_shape = hidden_states.shape[:-1]
    cos, sin = (None, None) if position_embeddings is None else position_embeddings
    norm = layer.input_layernorm
    spec = (norm.weight, norm.eps, plan.attention_inputs, attention.qk_norm.eps, attention.qk_scale_factor, cos, sin,
            (*input_shape, -1, attention.head_dim))  # fmt: skip
    query, key, value, gate = AttentionInputsFunction.apply(hidden_states, spec, *plan.attention_inputs.tensors)
    attn_output, _ = _attend(attention, query, key, value, attention_mask, kwargs)
    post, pre = layer.post_attention_layernorm, layer.pre_feedforward_layernorm
    spec = (plan.o_proj, post.weight, post.eps, pre.weight, pre.eps, plan.mlp_inputs)
    residual, mlp_gate, mlp_up = AttentionOutputFunction.apply(
        attn_output, gate, hidden_states, spec, *plan.o_proj.tensors, *plan.mlp_inputs.tensors
    )
    norm = layer.post_feedforward_layernorm
    spec = (plan.down_proj, norm.weight, norm.eps)
    return MlpOutputFunction.apply(_glu_combine(mlp)(mlp_gate, mlp_up), residual, spec, *plan.down_proj.tensors)


def _build_forward(original):
    @functools.wraps(original)
    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
    ):
        if not is_sandwich_norm_fusable(self, hidden_states):
            return original(self, hidden_states, position_embeddings, attention_mask, position_ids, cache, **kwargs)
        plan = _layer_plan(self, hidden_states, cache)
        if plan is not None:
            kwargs = {"position_ids": position_ids, **kwargs}
            return _run_layer_functions(self, plan, hidden_states, position_embeddings, attention_mask, kwargs)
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


def _head_reason(model: nn.Module, labels, logits_to_keep, kwargs: dict) -> str | None:
    """Why the fused head cannot serve this forward, or ``None``; decided before the decoder runs, off the head."""
    if (
        not uses_glimmer_fused_head()
        or not model.training
        or labels is None
        or logits_to_keep != 0
        or kwargs.get("return_dict") is False
        or kwargs.get("skip_logits") is False
    ):
        return _EXPECTED_FALLBACK
    head = model.lm_head
    if type(head) is not nn.Linear or head.bias is not None or _has_hooks(head):
        return "an lm_head that is not a plain, bias-free, hook-free nn.Linear"
    if type(head.weight) is not nn.Parameter:
        return "an lm_head weight that is not a plain tensor, as sharded DTensors are"
    if getattr(model.loss_function, "__name__", None) != "ForCausalLMLoss":
        return "a custom loss_function"
    return _tensor_reason(head.weight)


def is_head_ce_fusable(model: nn.Module, labels, logits_to_keep, kwargs: dict) -> bool:
    """Whether ``MuseGlimmerForConditionalGeneration.forward`` runs its ``lm_head``, scale, softcap and cross-entropy on
    the chunked fused kernel over unmasked labels without materializing ``[tokens, vocab]`` logits."""
    return _fusable(_head_reason(model, labels, logits_to_keep, kwargs), "causal LM head")


def _build_conditional_generation_forward(original):
    @functools.wraps(original)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        inputs = {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "pixel_values_videos": pixel_values_videos,
            "video_grid_thw": video_grid_thw,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "cache": cache,
            "inputs_embeds": inputs_embeds,
            "use_cache": use_cache,
            "mm_encoder_outputs": mm_encoder_outputs,
        }
        if not is_head_ce_fusable(self, labels, logits_to_keep, kwargs):
            return original(self, **inputs, labels=labels, logits_to_keep=logits_to_keep, **kwargs)
        outputs = self.model(**inputs, **kwargs)
        hidden_states = outputs.last_hidden_state
        shift_labels = kwargs.get("shift_labels")
        if shift_labels is None:
            hidden_states, shift_labels = hidden_states[:, :-1, :], labels[:, 1:]
        text_config = self.config.text_config
        loss, token_accuracy = fused_head_ce(
            hidden_states,
            self.lm_head.weight,
            shift_labels,
            logit_scale=text_config.output_multiplier,
            softcap=text_config.final_logit_softcapping,
            ignore_index=kwargs.get("ignore_index", -100),
            num_items_in_batch=kwargs.get("num_items_in_batch"),
        )
        result = modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        # Where SFT's metric reads the accuracy when the forward returns no logits, as under Liger's fused loss.
        result["token_accuracy"] = token_accuracy
        return result

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def patch_muse_glimmer_conditional_generation() -> None:
    """Idempotent. Replace ``MuseGlimmerForConditionalGeneration.forward`` with the chunked fused head CE forward
    that falls back to upstream's whenever logits are needed or the head is not plain; a moved signature raises."""
    model_cls = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    if getattr(model_cls.forward, _FORWARD_ATTR, False):
        return
    verify_upstream_parameters(
        model_cls.forward,
        (
            "self",
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "mm_encoder_outputs",
            "kwargs",
        ),
        "patch_muse_glimmer_conditional_generation",
    )
    patch_layer_forward(model_cls, _build_conditional_generation_forward(model_cls.forward))


def _warm_glu(layers: list[nn.Module]) -> None:
    widths = {
        (layer.input_layernorm.weight.device, layer.input_layernorm.weight.dtype, layer.mlp.intermediate_size)
        for layer in layers
        if _glu_combine(layer.mlp) is not None
    }
    for device, dtype, width in sorted(widths, key=str):
        if device.type == "cuda":
            gate, up = (torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True) for _ in range(2))
            out = GluCombine.silu()(gate, up)
            torch.autograd.grad(out, (gate, up), torch.ones_like(out))


def warm_glimmer_kernels(model: nn.Module) -> None:
    """Compile the kernels each CUDA decoder layer of ``model`` runs, at its widths and in its norm weights' dtype,
    which the loaders give the hidden states too, so no step compiles one. Rank-local, no collective; each kernel's
    knob off skips its warm-up."""
    if not torch.cuda.is_available():
        return
    layers = [m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)]
    if fused_glu_enabled():
        _warm_glu(layers)
    if not uses_glimmer_norm_kernels():
        return
    layouts = {
        (layer.input_layernorm.weight.device, layer.input_layernorm.weight.dtype, layer.hidden_size)
        for layer in layers
    }
    for device, dtype, hidden in sorted(layouts, key=str):
        if device.type == "cuda" and dtype in _SUPPORTED_DTYPES:
            warm_sandwich_norm_kernels(device, dtype, dtype, hidden)
    heads = {
        (layer.input_layernorm.weight.device, layer.input_layernorm.weight.dtype, layer.self_attn.head_dim, count)
        for layer in layers
        for count in (layer.self_attn.config.num_attention_heads, layer.self_attn.config.num_key_value_heads)
    }
    for device, dtype, head_dim, count in sorted(heads, key=str):
        if device.type == "cuda" and dtype in _SUPPORTED_DTYPES and not head_dim & (head_dim - 1):
            warm_qk_norm_rope_kernels(device, dtype, (count,), head_dim)
    gate_widths = {
        (
            layer.input_layernorm.weight.device,
            layer.input_layernorm.weight.dtype,
            layer.self_attn.config.num_attention_heads * layer.self_attn.head_dim,
        )
        for layer in layers
    }
    for device, dtype, width in sorted(gate_widths, key=str):
        if device.type == "cuda" and dtype in _SUPPORTED_DTYPES:
            warm_sigmoid_gate_kernels(device, dtype, width)
    heads_ce = {
        (
            m.lm_head.weight.device,
            m.lm_head.weight.dtype,
            m.lm_head.weight.shape[0],
            m.config.text_config.output_multiplier is not None,
            m.config.text_config.final_logit_softcapping is not None,
        )
        for m in model.modules()
        if isinstance(m, modeling_muse_glimmer.MuseGlimmerForConditionalGeneration) and type(m.lm_head) is nn.Linear
    }
    for device, dtype, vocab, scaled, capped in sorted(heads_ce, key=str):
        if device.type == "cuda" and dtype in _SUPPORTED_DTYPES:
            warm_fused_head_ce_kernels(device, dtype, vocab, scaled=scaled, capped=capped)


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    patch_muse_glimmer_decoder_layer()
    patch_muse_glimmer_attention()
    patch_muse_glimmer_mlp()
    patch_muse_glimmer_conditional_generation()
    register_kernel_warmup(warm_glimmer_kernels)
