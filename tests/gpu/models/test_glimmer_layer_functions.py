#!/usr/bin/env python
"""Muse Glimmer's decoder layer as three autograd functions against its modular path, on the tiny model with LoRA and
dropout, off and under both checkpointing modes: the same loss and gradients, every layer on the path, no more memory
held or peaked over a checkpointed step, the fallbacks, and a backward that loses the residual's gradient failing."""

import contextlib
import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.models.families import muse_glimmer_layer
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.lora_forward import patch_lora_linear_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

KNOB = "HALO_GLIMMER_LAYER_FUNCTIONS"
LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
# The layer runs the modular path's kernels in the same order; what differs is only autograd's bookkeeping.
TOLERANCES = {torch.float32: 1e-6, torch.bfloat16: 1e-3}
CONTROL_MARGIN = 10.0
# The checkpointed forward's memory may differ by the allocator's rounding, never by an activation.
MEMORY_SLACK_BYTES = 1 << 20


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _model(dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    model = TINY_MUSE_GLIMMER_FAMILY.build({}).cuda()
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.1, target_modules=LORA_TARGETS))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.02)
    # Cast after the wrap: PEFT keeps new adapters in fp32, which a bf16 base's fused path refuses.
    return model.to(dtype).train()


def _layers(model) -> list[torch.nn.Module]:
    return [m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)]


def _ids() -> torch.Tensor:
    return torch.randint(2, 1024, (2, 48), generator=torch.Generator().manual_seed(1)).cuda()


def _loss_and_grads(model, mode: str) -> tuple[torch.Tensor, dict, int]:
    model.zero_grad()
    apply = muse_glimmer_layer.AttentionInputsFunction.apply
    with (
        knob(mode),
        mock.patch.object(muse_glimmer_layer.AttentionInputsFunction, "apply", side_effect=apply) as calls,
    ):
        torch.manual_seed(5)  # The adapters' dropout draws the same masks on both paths.
        loss = model(input_ids=_ids(), labels=_ids(), use_cache=False).loss
        loss.backward()
    grads = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach().float(), grads, calls.call_count


def _worst(candidate, reference) -> float:
    loss, grads, _ = candidate
    ref_loss, ref_grads, _ = reference
    assert grads.keys() == ref_grads.keys(), "the paths trained different parameters"
    return max(
        [fro_rel_err(loss.reshape(1), ref_loss.reshape(1))]
        + [fro_rel_err(grads[n], g) for n, g in ref_grads.items() if g.norm() > 0]
    )


@contextlib.contextmanager
def _checkpointing(model, reentrant):
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        model.train()
    try:
        yield
    finally:
        if reentrant is not None:
            model.gradient_checkpointing_disable()
            model.train()


def test_matches_the_modular_path(model, dtype: torch.dtype, reentrant):
    with _checkpointing(model, reentrant):
        modular = _loss_and_grads(model, "0")
        layered = _loss_and_grads(model, "1")
    assert modular[2] == 0, "the modular run took the layer path"
    passes = 1 if reentrant is None else 2
    expected = len(_layers(model)) * passes
    assert layered[2] == expected, f"{layered[2]} of {expected} layer calls took the layer path"
    error = _worst(layered, modular)
    assert error <= TOLERANCES[dtype], f"{dtype} reentrant={reentrant}: {error:.2e}"


def _memory(model, mode: str) -> tuple[int, int]:
    """Bytes held after the forward, and the step's peak, over its start, under ``mode``."""
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with knob(mode):  # The recompute in backward must take the forward's path.
        torch.manual_seed(5)
        loss = model(input_ids=_ids(), labels=_ids(), use_cache=False).loss
        torch.cuda.synchronize()
        held = torch.cuda.memory_allocated() - before
        loss.backward()
    torch.cuda.synchronize()
    return held, torch.cuda.max_memory_allocated() - before


def test_a_checkpointed_step_holds_and_peaks_no_higher(model):
    """Under non-reentrant checkpointing every activation goes through the checkpoint, so a forward leaves what the
    modular path's does, and the backward frees each layer's recomputed activations after its layer, so the step peaks
    no higher."""
    with _checkpointing(model, False):
        for mode in ("0", "1"):
            _memory(model, mode)  # Warm the allocator's pools for both paths.
        (modular_held, modular_peak), (held, peak) = _memory(model, "0"), _memory(model, "1")
    assert held <= modular_held + MEMORY_SLACK_BYTES, f"the layer path held {held} bytes, the modular {modular_held}"
    assert peak <= modular_peak + MEMORY_SLACK_BYTES, f"the layer path peaked {peak} bytes, the modular {modular_peak}"
    # Kept to the end of the backward, every layer's recomputed activations raise the peak past the slack.
    with _checkpointing(model, False), mock.patch.object(muse_glimmer_layer, "_release_inner", lambda ctx: None):
        _, kept_peak = _memory(model, "1")
    assert kept_peak > modular_peak + MEMORY_SLACK_BYTES, (
        f"kept activations peaked {kept_peak}, the modular {modular_peak}"
    )


def test_unservable_layers_fall_back(model):
    layer = _layers(model)[0]
    handle = layer.self_attn.register_forward_hook(lambda *_: None)
    try:
        _, _, calls = _loss_and_grads(model, "1")
        assert calls == len(_layers(model)) - 1, f"{calls} layers took the path with one hooked attention"
    finally:
        handle.remove()
    layer.input_layernorm.weight.requires_grad_(True)
    try:
        _, _, calls = _loss_and_grads(model, "1")
        assert calls == len(_layers(model)) - 1, f"{calls} layers took the path with one trainable norm"
    finally:
        layer.input_layernorm.weight.requires_grad_(False)
        layer.input_layernorm.weight.grad = None


def test_a_lost_residual_gradient_fails(model):
    reference = _loss_and_grads(model, "0")
    backward = muse_glimmer_layer.AttentionOutputFunction.backward

    def lost_residual(ctx, *grads):
        grad_attn, grad_gate, grad_residual, *rest = backward(ctx, *grads)
        return grad_attn, grad_gate, torch.zeros_like(grad_residual), *rest

    with mock.patch.object(muse_glimmer_layer.AttentionOutputFunction, "backward", lost_residual):
        error = _worst(_loss_and_grads(model, "1"), reference)
    assert error > CONTROL_MARGIN * TOLERANCES[torch.bfloat16], f"a lost residual gradient scored {error:.2e}"


@gpu_test_main(exact_world_size=1, prefix="glimmer_layer_functions", partial_state=False)
def run(ctx) -> dict:
    patch_lora_linear_forward()
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    for dtype in TOLERANCES:
        model = _model(dtype)
        for reentrant in (None, True, False):
            record_check(
                checks,
                f"matches_modular[{dtype}, checkpointing={reentrant}]",
                lambda model=model, dtype=dtype, reentrant=reentrant: test_matches_the_modular_path(
                    model, dtype, reentrant
                ),
            )
    model = _model(torch.bfloat16)
    record_check(checks, "checkpoint_memory", lambda: test_a_checkpointed_step_holds_and_peaks_no_higher(model))
    record_check(checks, "fallbacks", lambda: test_unservable_layers_fall_back(model))
    record_check(checks, "negative_control", lambda: test_a_lost_residual_gradient_fails(model))
    return {"checks": checks}


if __name__ == "__main__":
    run()
