#!/usr/bin/env python
"""The sandwich-norm kernels against an fp64 copy of Muse Glimmer's centered RMS norm and upstream's own forward,
forward and backward, then the tiny Glimmer model with the kernels on and off through plain and padded rows, LoRA, both
checkpointing modes and FSDP2, and the kernels' compile count."""

import contextlib
import copy
import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels import fused_glu
from halo.kernels import sandwich_norm as kernels
from halo.kernels.sandwich_norm import centered_rms_norm, norm_residual, norm_residual_norm
from halo.model_loading.finalization import finalize_loaded_model
from halo.models import kernel_warmups
from halo.models.families import muse_glimmer as family
from halo.models.families.muse_glimmer import (
    patch_muse_glimmer_decoder_layer,
    patch_muse_glimmer_mlp,
    warm_glimmer_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

KNOB = "HALO_GLIMMER_NORM_KERNELS"
# The model checks count the modular forward's norm calls; the layer functions have their own test.
LAYER_KNOB = "HALO_GLIMMER_LAYER_FUNCTIONS"
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's form loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3, torch.float16: 5e-4}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed norm must miss the same bound by.
CONTROL_MARGIN = 10.0
# Hidden widths: one under the 1,024 tile, one off it, and the release's 6,656.
WIDTHS = (256, 1100, 6656)
# Rows, down to one.
ROWS = (1, 37, 513)
EPS, POST_EPS = 1e-6, 1e-8
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
_KERNEL_FUNCTIONS = (kernels._fwd_kernel, kernels._bwd_kernel)


@contextlib.contextmanager
def knob(value: str, name: str = KNOB):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name)
        else:
            os.environ[name] = previous


def _norm(hidden: int, eps: float, dtype: torch.dtype, seed: int, *, trained: bool = True):
    torch.manual_seed(seed)
    module = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(hidden, eps=eps).cuda()
    with torch.no_grad():
        module.weight.normal_(std=0.3)
    return module.to(dtype).requires_grad_(trained)


def _eager(kind: str, post, pre, x, residual):
    """Upstream's arithmetic: the layer's norms and adds as ``MuseGlimmerTextDecoderLayer.forward`` runs them."""
    if kind == "norm":
        return (post(x),)
    total = residual + post(x)
    return (total, pre(total)) if kind == "boundary" else (total,)


def _fused(kind: str, post, pre, x, residual):
    if kind == "norm":
        return (centered_rms_norm(x, post.weight, post.eps),)
    if kind == "boundary":
        return norm_residual_norm(x, residual, post.weight, post.eps, pre.weight, pre.eps)
    return (norm_residual(x, residual, post.weight, post.eps),)


def _vjp(kind: str, post, pre, x, residual, fused: bool):
    """Outputs, input gradients and norm weight gradients for fixed cotangents."""
    post, pre = copy.deepcopy(post), copy.deepcopy(pre)
    x, residual = x.detach().clone().requires_grad_(), residual.detach().clone().requires_grad_()
    outs = (_fused if fused else _eager)(kind, post, pre, x, residual)
    generator = torch.Generator(device="cuda").manual_seed(1)
    cotangents = [torch.randn(o.shape, generator=generator, device="cuda").to(o.dtype) for o in outs]
    torch.autograd.backward(outs, cotangents)
    grads = {"x": x.grad, "residual": residual.grad if kind != "norm" else None}
    grads |= {
        f"{name}.weight": m.weight.grad for name, m in (("post", post), ("pre", pre)) if m.weight.grad is not None
    }
    return [o.detach() for o in outs], {k: v for k, v in grads.items() if v is not None}


def _worst(candidate, reference) -> float:
    outs, grads = candidate
    ref_outs, ref_grads = reference
    assert grads.keys() == ref_grads.keys(), (grads.keys(), ref_grads.keys())
    pairs = [*zip(outs, ref_outs, strict=True), *((grads[k], ref_grads[k]) for k in grads)]
    return max(fro_rel_err(t, r) for t, r in pairs if r.norm() > 0)


def _inputs(hidden: int, rows: int, dtype: torch.dtype):
    generator = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(rows, hidden, generator=generator, device="cuda")
    x[0] = 0  # A row of zeros, whose norm is eps alone.
    residual = torch.randn(rows, hidden, generator=generator, device="cuda") * 4
    return x.to(dtype), residual.to(dtype)


def _compare(kind, hidden, rows, dtype, trained=True):
    post = _norm(hidden, POST_EPS, dtype, hidden, trained=trained)
    pre = _norm(hidden, EPS, dtype, hidden + 1, trained=trained)
    x, residual = _inputs(hidden, rows, dtype)
    reference = _vjp(kind, post.double(), pre.double(), x.double(), residual.double(), fused=False)
    stock = _vjp(kind, post, pre, x, residual, fused=False)
    fused = _vjp(kind, post, pre, x, residual, fused=True)
    return _worst(fused, reference), _worst(stock, reference), (post, pre, x, residual, reference)


def test_kernels_match_fp64_no_worse_than_upstream(dtype):
    for kind in ("norm", "add", "boundary"):
        for hidden in WIDTHS:
            for rows in ROWS:
                fused, stock, _ = _compare(kind, hidden, rows, dtype)
                bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
                assert fused <= bound, f"{kind} H={hidden} rows={rows} {dtype}: {fused:.2e} > {bound:.2e}"


def test_trained_and_frozen_weights():
    for trained in (True, False):
        for kind in ("norm", "add", "boundary"):
            post, pre = _norm(1100, POST_EPS, torch.bfloat16, 1, trained=trained), _norm(1100, EPS, torch.bfloat16, 2)
            pre.requires_grad_(trained)
            _, grads = _vjp(kind, post, pre, *_inputs(1100, 37, torch.bfloat16), fused=True)
            weights = {k: g for k, g in grads.items() if k.endswith(".weight")}
            assert bool(weights) == trained, f"{kind} trained={trained}: weight gradients {sorted(weights)}"
            assert all(g.abs().sum() > 0 for g in grads.values()), f"{kind}: a zero gradient"


def test_negative_controls_fail_the_comparison():
    fused, stock, (post, pre, x, residual, reference) = _compare("boundary", 1100, 37, torch.bfloat16)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    flipped = copy.deepcopy(pre)
    with torch.no_grad():
        flipped.weight.neg_()
    wrong = _worst(_vjp("boundary", post, flipped, x, residual, fused=True), reference)
    assert wrong > CONTROL_MARGIN * bound, f"a flipped pre-norm weight scored {wrong:.2e} against {bound:.2e}"

    def lost_gradients(ctx, grad_total, grad_out=None):
        _, weight, _, _, pre_weight, _ = ctx.saved_tensors
        zeros = torch.zeros_like(grad_total)
        return zeros, zeros, torch.zeros_like(weight), None, torch.zeros_like(pre_weight), None

    with mock.patch.object(kernels.NormAddFunction, "backward", lost_gradients):
        broken = _worst(_vjp("boundary", post, pre, x, residual, fused=True), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    post, pre = _norm(6656, POST_EPS, torch.bfloat16, 1), _norm(6656, EPS, torch.bfloat16, 2)
    x, residual = _inputs(6656, 513, torch.bfloat16)
    first = _vjp("boundary", post, pre, x, residual, fused=True)
    second = _vjp("boundary", post, pre, x, residual, fused=True)
    assert all(torch.equal(a, b) for a, b in zip(first[0], second[0], strict=True))
    assert all(torch.equal(first[1][k], second[1][k]) for k in first[1])


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _decoder_layers(hidden: int, dtype: torch.dtype) -> torch.nn.ModuleList:
    config = modeling_muse_glimmer.MuseGlimmerTextConfig(
        hidden_size=hidden, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=32, vocab_size=64,
    )  # fmt: skip
    return torch.nn.ModuleList([modeling_muse_glimmer.MuseGlimmerTextDecoderLayer(config, 0)]).cuda().to(dtype)


def test_no_compile_after_the_warm_up_for_any_row_count():
    # Triton keys an integer argument on its divisibility by 16, so 512 and 4096 rows are in beside odd counts.
    for dtype in (torch.bfloat16, torch.float32):
        for hidden in (1100, 6656):
            _clear_kernel_caches()
            with knob("1"):
                warm_glimmer_kernels(_decoder_layers(hidden, dtype))
            warm = _compiled_binaries()
            assert warm > 0, f"{dtype} H={hidden}: the warm-up compiled nothing"
            post, pre = _norm(hidden, POST_EPS, dtype, 1), _norm(hidden, EPS, dtype, 2)
            for rows in (1, 37, 512, 513, 4096):
                for kind in ("norm", "add", "boundary"):
                    _vjp(kind, post, pre, *_inputs(hidden, rows, dtype), fused=True)
            compiled = _compiled_binaries() - warm
            assert compiled == 0, f"{dtype} H={hidden}: {compiled} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    _clear_kernel_caches()
    post, pre = _norm(1100, POST_EPS, torch.bfloat16, 1), _norm(1100, EPS, torch.bfloat16, 2)
    _vjp("boundary", post, pre, *_inputs(1100, 37, torch.bfloat16), fused=True)
    assert _compiled_binaries() > 0


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    model = TINY_MUSE_GLIMMER_FAMILY.build({}).cuda().float()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
                module.weight.normal_(std=0.3)
    return model


def _batch(model, kind: str) -> dict:
    vocab = model.config.get_text_config().vocab_size
    ids = torch.randint(2, vocab, (2, 48), generator=torch.Generator().manual_seed(1)).cuda()
    if kind == "plain":
        return {"input_ids": ids, "labels": ids}
    mask = torch.ones_like(ids)
    mask[0, -15:] = 0
    mask[1, :9] = 0
    return {"input_ids": ids, "labels": ids.masked_fill(mask == 0, -100), "attention_mask": mask}


def _layer_count(model) -> int:
    return sum(isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer) for m in model.modules())


def _loss_and_grads(model, batch: dict, mode: str, *, recomputed: bool = False):
    """Loss and gradients of one step. In mode ``1`` every decoder layer must have run the kernels (again in its
    checkpoint's recompute when ``recomputed``), so a silent fallback cannot make the modes agree."""
    model.zero_grad()
    with (
        knob(mode),
        knob("0", LAYER_KNOB),
        mock.patch.object(family, "norm_residual_norm", wraps=norm_residual_norm) as boundary,
    ):
        loss = model(use_cache=False, **batch).loss
        loss.backward()
    if mode == "1":
        expected = _layer_count(model) * (2 if recomputed else 1)
        assert boundary.call_count == expected, f"{boundary.call_count} of {expected} layer runs used the kernels"
    else:
        assert boundary.call_count == 0
    grads = {n: p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad for n, p in model.named_parameters()}
    return loss.item(), {n: g.detach().clone() for n, g in grads.items() if g is not None}


def _assert_models_agree(model, batch: dict, label: str) -> None:
    stock_loss, stock = _loss_and_grads(model, batch, "0")
    loss, grads = _loss_and_grads(model, batch, "1")
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (label, loss, stock_loss)
    assert grads.keys() == stock.keys()
    worst = max(fro_rel_err(grads[n], g) for n, g in stock.items() if g.norm() > 0)
    assert worst < MODEL_FP32_GRAD_TOL, f"{label}: {worst:.2e}"


def test_model_matches_upstream(model, kind):
    _assert_models_agree(model, _batch(model, kind), kind)


def test_lora_gradients_flow_through_the_kernels(model):
    torch.manual_seed(3)
    peft_model = get_peft_model(copy.deepcopy(model), LoraConfig(r=4, target_modules=LORA_TARGETS))
    batch = _batch(peft_model, "plain")
    _, grads = _loss_and_grads(peft_model, batch, "1")
    adapters = {n: g for n, g in grads.items() if "lora_" in n}
    assert adapters and not any("layernorm" in n for n in grads), "LoRA trained a norm or no adapter"
    # PEFT starts B at zero, so A's first gradient is zero and B's carries the step.
    assert any(g.abs().sum() > 0 for n, g in adapters.items() if "lora_B" in n), "no adapter gradient"
    _assert_models_agree(peft_model, batch, "lora")


def test_checkpointing_matches_the_plain_backward(model, reentrant):
    batch = _batch(model, "plain")
    _, plain = _loss_and_grads(model, batch, "1")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    model.train()
    try:
        _, checkpointed = _loss_and_grads(model, batch, "1", recomputed=True)
    finally:
        model.gradient_checkpointing_disable()
    assert checkpointed.keys() == plain.keys()
    worst = max(fro_rel_err(checkpointed[n], g) for n, g in plain.items() if g.norm() > 0)
    assert worst < MODEL_FP32_GRAD_TOL, f"reentrant={reentrant}: {worst:.2e}"


def test_layers_the_kernels_cannot_serve_run_upstream(model):
    batch = _batch(model, "plain")
    hooked = copy.deepcopy(model)
    layer = next(m for m in hooked.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer))
    layer.post_attention_layernorm.register_forward_hook(lambda *_: None)
    with knob("1"), mock.patch.object(family, "norm_residual_norm", wraps=norm_residual_norm) as boundary:
        hooked(use_cache=False, **batch)
    assert boundary.call_count == _layer_count(hooked) - 1, "a hooked norm ran the kernels"
    with knob("1"), mock.patch.object(family, "norm_residual_norm", wraps=norm_residual_norm) as boundary:
        copy.deepcopy(model).cpu()(use_cache=False, **{k: v.cpu() for k, v in batch.items()})
    assert boundary.call_count == 0, "a CPU input ran the kernels"


def test_fsdp2_matches_a_plain_run(model):
    """The layer's pre-forward hook hands the norms plain parameters, so the kernels see no DTensor, and the gradients
    land on the shards FSDP2 syncs; a reshard between forward and backward refills what the graph saved."""
    batch = _batch(model, "plain")
    _, plain = _loss_and_grads(model, batch, "1")
    mesh = DeviceMesh("cuda", [0])
    for reshard in (False, True):
        sharded = copy.deepcopy(model)
        layers = [m for m in sharded.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)]
        for layer in layers:
            fully_shard(layer, mesh=mesh, reshard_after_forward=reshard)
        fully_shard(sharded, mesh=mesh, reshard_after_forward=reshard)
        assert isinstance(layers[0].input_layernorm.weight, DTensor)
        _, grads = _loss_and_grads(sharded, batch, "1")
        worst = max(fro_rel_err(grads[n], g) for n, g in plain.items() if g.norm() > 0)
        assert worst < MODEL_FP32_GRAD_TOL, f"reshard={reshard}: {worst:.2e}"


def test_finalizing_a_loaded_model_leaves_nothing_to_compile_in_a_step(model):
    kernel_warmups.register_kernel_warmup(warm_glimmer_kernels)
    _clear_kernel_caches()
    with knob("1"):
        finalize_loaded_model(model)
    warm = _compiled_binaries()
    assert warm > 0, "finalizing warmed no kernel"
    _loss_and_grads(model, _batch(model, "plain"), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after finalizing"


def test_mlp_runs_the_fused_glu_and_matches_upstream():
    """The MLP's ``silu(gate) * up`` on the fused GLU combine, against upstream's own forward, forward and backward."""
    config = modeling_muse_glimmer.MuseGlimmerTextConfig(hidden_size=256, intermediate_size=1100, vocab_size=64)
    torch.manual_seed(0)
    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP(config).cuda().float()
    x = torch.randn(2, 37, 256, device="cuda")
    results = []
    for forward in (modeling_muse_glimmer.MuseGlimmerTextMLP.forward.__wrapped__, None):
        module, inputs = copy.deepcopy(mlp), x.clone().requires_grad_()
        with mock.patch.object(fused_glu, "_FusedGLU", wraps=fused_glu._FusedGLU) as fused:
            out = forward(module, inputs) if forward is not None else module(inputs)
        out.backward(torch.ones_like(out))
        results.append((fused.apply.call_count, out.detach(), inputs.grad, module.down_proj.weight.grad))
    (stock_calls, *stock), (calls, *patched) = results
    assert stock_calls == 0 and calls == 1, f"the fused combine ran {calls} times, upstream's {stock_calls}"
    worst = max(fro_rel_err(a, b) for a, b in zip(patched, stock, strict=True))
    assert worst < 1e-5, f"{worst:.2e}"


@gpu_test_main(exact_world_size=1, prefix="sandwich_norm_kernels", partial_state=False)
def run(ctx) -> dict:
    patch_muse_glimmer_decoder_layer()
    patch_muse_glimmer_mlp()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_kernels_match_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "trained_and_frozen", test_trained_and_frozen_weights)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_row_count)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    record_check(checks, "mlp_fused_glu", test_mlp_runs_the_fused_glu_and_matches_upstream)
    model = _tiny_model()
    for kind in ("plain", "padded"):
        record_check(checks, f"model[{kind}]", lambda: test_model_matches_upstream(model, kind))
    record_check(checks, "lora", lambda: test_lora_gradients_flow_through_the_kernels(model))
    for reentrant in (True, False):
        record_check(
            checks,
            f"checkpointing[reentrant={reentrant}]",
            lambda: test_checkpointing_matches_the_plain_backward(model, reentrant),
        )
    record_check(checks, "unserved_layers", lambda: test_layers_the_kernels_cannot_serve_run_upstream(model))
    record_check(checks, "fsdp2", lambda: test_fsdp2_matches_a_plain_run(model))
    record_check(
        checks, "finalizing_warms", lambda: test_finalizing_a_loaded_model_leaves_nothing_to_compile_in_a_step(model)
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
