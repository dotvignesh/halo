"""Muse Glimmer's norms on Triton kernels, behind ``HALO_GLIMMER_NORM_KERNELS``: a decoder layer's four sandwich norms
and two residual adds as three kernels a direction (``halo/kernels/sandwich_norm.py``), and its attention's per-head
q/k norm, query scale and rotary as one kernel per projection (``halo/kernels/qk_norm_rope.py``). Upstream's forwards are
the reference and the fallback wherever the kernels cannot run, so the knob off runs their arithmetic. The MLP's
``act(gate) * up`` runs on the fused GLU kernel under ``HALO_FUSED_GLU``, as every other family's does."""

from __future__ import annotations

import functools
import logging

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
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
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


def uses_glimmer_dense_fa4() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_GLIMMER_DENSE_FA4", True)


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


def _build_attention_forward(original):
    @functools.wraps(original)
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        if not is_qk_norm_fusable(self, hidden_states, cache):
            return original(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = (None, None) if position_embeddings is None else position_embeddings
        eps = self.qk_norm.eps
        query = qk_norm_rope(self.q_proj(hidden_states).view(hidden_shape), eps, self.qk_scale_factor, cos, sin)
        key = qk_norm_rope(self.k_proj(hidden_states).view(hidden_shape), eps, None, cos, sin)
        value = self.v_proj(hidden_states).view(hidden_shape)
        attn_output = _try_direct_fa4(self, query, key, value, attention_mask, kwargs)
        if attn_output is not None:
            attn_weights = None
        else:
            attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                attention_mask,
                dropout=self.attention_dropout if self.training else 0.0,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
        attn_output = attn_output.reshape(*input_shape, -1)
        attn_output = sigmoid_gate(attn_output, self.gate_proj(hidden_states))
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
        return self.down_proj(combine(self.gate_proj(x), self.up_proj(x)))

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


def _head_reason(model: nn.Module, hidden_states: torch.Tensor, labels, logits_to_keep) -> str | None:
    """Why the fused head CE cannot run this forward, or ``None``."""
    if not model.training or labels is None or logits_to_keep != 0:
        return _EXPECTED_FALLBACK
    head = model.lm_head
    if type(head) is not nn.Linear or head.bias is not None or _has_hooks(head):
        return "an lm_head that is not a plain, bias-free, hook-free nn.Linear"
    if type(head.weight) is not nn.Parameter:
        return "an lm_head weight that is not a plain tensor, as sharded DTensors are"
    if (
        getattr(model, "loss_function", None)
        is not modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.loss_function
    ):
        # Bound method comparison via __func__ below; keep plain ForCausalLMLoss only.
        bound = getattr(model, "loss_function", None)
        if getattr(bound, "__name__", None) != "ForCausalLMLoss":
            return "a custom loss_function"
    return _tensor_reason(hidden_states)


def is_head_ce_fusable(model: nn.Module, hidden_states: torch.Tensor, labels, logits_to_keep) -> bool:
    """Whether ``MuseGlimmerForConditionalGeneration.forward`` runs its ``lm_head``, scale, softcap and cross-entropy on
    the chunked fused kernel over unmasked labels without materializing ``[tokens, vocab]`` logits."""
    return _fusable(_head_reason(model, hidden_states, labels, logits_to_keep), "causal LM head")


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
        if (
            labels is None
            or not self.training
            or logits_to_keep != 0
            or not uses_glimmer_norm_kernels()
            or kwargs.get("return_dict") is False
            or kwargs.get("skip_logits") is False
        ):
            return original(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        if not is_head_ce_fusable(self, hidden_states, labels, logits_to_keep):
            logits = self.lm_head(hidden_states)
            logits = logits * self.config.text_config.output_multiplier
            logits = logits / self.config.text_config.final_logit_softcapping
            logits = torch.tanh(logits)
            logits = logits * self.config.text_config.final_logit_softcapping
            loss = self.loss_function(logits, labels, self.config.text_config.vocab_size, **kwargs)
            return modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=outputs.image_outputs,
                video_outputs=outputs.video_outputs,
            )

        shift_labels = kwargs.get("shift_labels")
        if shift_labels is None:
            shift_hidden = hidden_states[:, :-1, :]
            shift_labels = labels[:, 1:]
        else:
            shift_hidden = hidden_states
        text_cfg = self.config.text_config
        loss, token_accuracy = fused_head_ce(
            shift_hidden,
            self.lm_head.weight,
            shift_labels,
            logit_scale=text_cfg.output_multiplier,
            softcap=text_cfg.final_logit_softcapping,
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
