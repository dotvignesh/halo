#!/usr/bin/env python
"""The fused LoRA linear against an fp64 copy and PEFT's own forward, forward and backward, its dropout masks against
PEFT's, the adapters it hands back to PEFT's forward, and the tiny Muse Glimmer model with LoRA, dropout and both
checkpointing modes on and off the path."""

import contextlib
import copy
import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.models import lora_forward
from halo.models.lora_forward import patch_lora_linear_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

KNOB = "HALO_LORA_FUSED_LINEAR"
# An output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what PEFT's form loses at the same dtype
# against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
# (in, out, rank): the release's q and k projections, a down projection, and a width off a multiple of 8.
SHAPES = ((6656, 4096, 64), (6656, 256, 64), (19968, 6656, 64), (300, 1100, 16))
ROWS = ((1, 1), (2, 37), (1, 513))
# lora_alpha / r: the release's power of two, and one whose product rounds.
ALPHA_RATIOS = (2, 1.5)
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4
LORA_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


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


def _adapted(
    fan_in: int,
    fan_out: int,
    rank: int,
    dtype: torch.dtype,
    dropout: float = 0.0,
    alpha_ratio: float = 2,
    bias: bool = False,
    **config,
) -> torch.nn.Module:
    torch.manual_seed(fan_in + fan_out)
    base = torch.nn.Sequential(torch.nn.Linear(fan_in, fan_out, bias=bias))
    lora = LoraConfig(r=rank, lora_alpha=int(alpha_ratio * rank), lora_dropout=dropout, target_modules=["0"], **config)
    model = get_peft_model(base, lora)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.02)  # PEFT starts B at zero, which hides a wrong product.
    return model.cuda().to(dtype)


def _layer(model) -> torch.nn.Module:
    return model.base_model.model[0]


def _vjp(model, x: torch.Tensor, mode: str, seed: int = 7):
    model = copy.deepcopy(model)
    x = x.detach().clone().requires_grad_()
    torch.manual_seed(seed)
    with knob(mode):
        out = model(x)
        cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
        out.backward(cotangent.to(out.dtype))
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    return out.detach(), x.grad, grads


def _worst(candidate, reference) -> float:
    out, dx, grads = candidate
    ref_out, ref_dx, ref_grads = reference
    assert grads.keys() == ref_grads.keys()
    pairs = [(out, ref_out), (dx, ref_dx), *((grads[n], ref_grads[n]) for n in grads)]
    return max(fro_rel_err(t, r) for t, r in pairs if r.norm() > 0)


def _inputs(fan_in: int, rows: tuple[int, int], dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(*rows, fan_in, generator=torch.Generator(device="cuda").manual_seed(3), device="cuda").to(dtype)


def test_matches_fp64_no_worse_than_peft(dtype):
    for fan_in, fan_out, rank in SHAPES:
        for alpha_ratio in ALPHA_RATIOS:
            model = _adapted(fan_in, fan_out, rank, dtype, alpha_ratio=alpha_ratio)
            for rows in ROWS:
                x = _inputs(fan_in, rows, dtype)
                reference = _vjp(copy.deepcopy(model).double(), x.double(), "0")
                stock, fused = _vjp(model, x, "0"), _vjp(model, x, "1")
                bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * _worst(stock, reference))
                error = _worst(fused, reference)
                label = f"{fan_in}x{fan_out} r={rank} alpha/r={alpha_ratio} rows={rows} {dtype}"
                assert error <= bound, f"{label}: {error:.2e} > {bound:.2e}"


def test_dropout_draws_peft_masks():
    """A seed gives both paths the same masks, on a contiguous input and on a transposed one."""
    model = _adapted(6656, 4096, 64, torch.float32, dropout=0.05).train()
    x = _inputs(6656, (2, 37), torch.float32)
    for name, rows in (("contiguous", x), ("transposed", x.transpose(0, 1).contiguous().transpose(0, 1))):
        stock, fused = _vjp(model, rows, "0", seed=11), _vjp(model, rows, "1", seed=11)
        assert _worst(fused, stock) < 1e-5, f"{name}: {_worst(fused, stock):.2e}"
    other_seed = _vjp(model, x, "1", seed=12)
    assert _worst(other_seed, _vjp(model, x, "0", seed=11)) > 1e-3, "the dropout drew no mask"
    evaluated = copy.deepcopy(model).eval()
    assert _worst(_vjp(evaluated, x, "1"), _vjp(evaluated, x, "0", seed=12)) < 1e-5, "eval mode dropped"


def test_the_path_takes_only_one_vanilla_adapter():
    x = _inputs(300, (2, 37), torch.bfloat16)
    with knob("1"):
        assert lora_forward._fused_adapter(_layer(_adapted(300, 1100, 16, torch.bfloat16)), x)[:2] == ("default", 0.0)
        dropped = _adapted(300, 1100, 16, torch.bfloat16, dropout=0.1)
        assert lora_forward._fused_adapter(_layer(dropped), x)[:2] == ("default", 0.1)
        merged = _adapted(300, 1100, 16, torch.bfloat16)
        _layer(merged).merge()
        two = _adapted(300, 1100, 16, torch.bfloat16)
        two.add_adapter("second", LoraConfig(r=8, target_modules=["0"]))
        _layer(two).set_adapter(["default", "second"])
        hooked = _adapted(300, 1100, 16, torch.bfloat16)
        _layer(hooked).lora_B["default"].register_forward_hook(lambda *_: None)
        trained_base = _adapted(300, 1100, 16, torch.bfloat16)
        _layer(trained_base).base_layer.weight.requires_grad_(True)
        cases = {
            "dora": _adapted(300, 1100, 16, torch.bfloat16, use_dora=True),
            "lora_bias": _adapted(300, 1100, 16, torch.bfloat16, lora_bias=True),
            "base_bias": _adapted(300, 1100, 16, torch.bfloat16, bias=True),
            "merged": merged,
            "two_adapters": two,
            "hooked_b": hooked,
            "trained_base": trained_base,
        }
        for name, model in cases.items():
            assert lora_forward._fused_adapter(_layer(model), x) is None, f"{name} took the fused path"
        plain = _layer(_adapted(300, 1100, 16, torch.bfloat16))
        assert lora_forward._fused_adapter(plain, x.float()) is None, "a mismatched dtype took the fused path"
        assert lora_forward._fused_adapter(plain, x.cpu()) is None, "a CPU input took the fused path"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert lora_forward._fused_adapter(plain, x)[:2] == ("default", 0.0), "bf16 autocast over bf16 fell back"
            full = _layer(_adapted(300, 1100, 16, torch.float32))
            assert lora_forward._fused_adapter(full, x.float()) is None, "autocast to another dtype took the path"
    with knob("0"):
        assert lora_forward._fused_adapter(_layer(_adapted(300, 1100, 16, torch.bfloat16)), x) is None


def test_negative_controls_fail_the_comparison():
    model = _adapted(6656, 4096, 64, torch.bfloat16)
    x = _inputs(6656, (2, 37), torch.bfloat16)
    reference = _vjp(copy.deepcopy(model).double(), x.double(), "0")
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * _worst(_vjp(model, x, "0"), reference))
    halved = copy.deepcopy(model)
    _layer(halved).scaling["default"] /= 2
    wrong = _worst(_vjp(halved, x, "1"), reference)
    assert wrong > CONTROL_MARGIN * bound, f"a halved scaling scored {wrong:.2e} against {bound:.2e}"
    dropped = _adapted(6656, 4096, 64, torch.bfloat16, dropout=0.05).train()
    stock = _vjp(dropped, x, "0", seed=11)
    with mock.patch.object(torch.ops.aten, "native_dropout_backward", lambda grad, mask, scale: grad * scale):
        wrong = _worst(_vjp(dropped, x, "1", seed=11), stock)
    assert wrong > CONTROL_MARGIN * FLOORS[torch.bfloat16], f"a backward that drops no mask scored {wrong:.2e}"


def _tiny_lora_model() -> torch.nn.Module:
    torch.manual_seed(0)
    model = TINY_MUSE_GLIMMER_FAMILY.build({}).cuda().float()
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.1, target_modules=LORA_TARGETS))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.02)
    return model.train()


def _loss_and_grads(model, mode: str):
    model.zero_grad()
    ids = torch.randint(2, 1024, (2, 48), generator=torch.Generator().manual_seed(1)).cuda()
    calls = 0
    original = lora_forward._fused_adapter

    def counted(*args, **kwargs):
        nonlocal calls
        fused = original(*args, **kwargs)
        calls += fused is not None
        return fused

    lora_forward._fused_adapter = counted
    try:
        with knob(mode):
            torch.manual_seed(5)  # The adapters' dropout draws the same masks on both paths.
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            loss.backward()
    finally:
        lora_forward._fused_adapter = original
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads, calls


def test_model_matches_peft(model, reentrant):
    adapters = sum("lora_A.default" in n and n.endswith("weight") for n, _ in model.named_parameters())
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        model.train()
    try:
        stock_loss, stock, stock_calls = _loss_and_grads(model, "0")
        loss, grads, calls = _loss_and_grads(model, "1")
    finally:
        if reentrant is not None:
            model.gradient_checkpointing_disable()
    assert stock_calls == 0
    expected = adapters * (2 if reentrant is not None else 1)
    assert calls == expected, f"{calls} of {expected} adapter calls took the fused path"
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (loss, stock_loss)
    assert grads.keys() == stock.keys()
    worst = max(fro_rel_err(grads[n], g) for n, g in stock.items() if g.norm() > 0)
    assert worst < MODEL_FP32_GRAD_TOL, f"reentrant={reentrant}: {worst:.2e}"


@gpu_test_main(exact_world_size=1, prefix="lora_fused_linear", partial_state=False)
def run(ctx) -> dict:
    patch_lora_linear_forward()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_matches_fp64_no_worse_than_peft(dtype))
    record_check(checks, "dropout_masks", test_dropout_draws_peft_masks)
    record_check(checks, "one_vanilla_adapter", test_the_path_takes_only_one_vanilla_adapter)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    model = _tiny_lora_model()
    assert any(isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer) for m in model.modules())
    for reentrant in (None, True, False):
        record_check(checks, f"model[checkpointing={reentrant}]", lambda: test_model_matches_peft(model, reentrant))
    return {"checks": checks}


if __name__ == "__main__":
    run()
