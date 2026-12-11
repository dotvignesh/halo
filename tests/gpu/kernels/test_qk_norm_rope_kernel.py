#!/usr/bin/env python
"""The q/k norm-and-rotary kernel against an fp64 copy of Muse Glimmer's weightless norm, query scale and
``apply_rotary_pos_emb``, forward and backward, with and without the scale and the rotary, then the tiny Glimmer model
with the kernels on and off under both checkpointing modes, and the kernel's compile count."""

import contextlib
import copy
import os
from unittest import mock

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels import fused_head_ce as head_kernels
from halo.kernels import qk_norm_rope as kernels
from halo.kernels import sigmoid_gate as gate_kernels
from halo.kernels.fused_head_ce import fused_head_ce, warm_fused_head_ce_kernels
from halo.kernels.qk_norm_rope import qk_norm_rope, warm_qk_norm_rope_kernels
from halo.kernels.sigmoid_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from halo.models.families import muse_glimmer as family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

KNOB = "HALO_GLIMMER_NORM_KERNELS"
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3, torch.float16: 5e-4}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
SCALE = 3.87
EPS = 1e-6
# (heads, head_dim): the release's query and key heads, and a count off a power of two.
HEADS = ((32, 128), (2, 128), (5, 64))
TOKENS = ((1, 1), (2, 37), (1, 513))
MODEL_FP32_LOSS_TOL = 1e-5
MODEL_FP32_GRAD_TOL = 1e-4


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


def _eager(x, scale, cos, sin):
    """Upstream's arithmetic, on ``[batch, tokens, heads, head_dim]`` as the kernel takes it."""
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=EPS, with_scale=False)
    out = norm(x.transpose(1, 2))
    if scale is not None:
        out = out * scale
    if cos is not None:
        out, _ = modeling_muse_glimmer.apply_rotary_pos_emb(out, out, cos, sin)
    return out.transpose(1, 2)


def _rotary(batch: int, tokens: int, head_dim: int, dtype: torch.dtype):
    positions = torch.arange(tokens, device="cuda").expand(batch, tokens) + 7
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device="cuda").float() / head_dim))
    emb = torch.cat([positions[..., None] * inv_freq] * 2, dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _vjp(fn, x, scale, cos, sin):
    x = x.detach().clone().requires_grad_()
    out = fn(x, scale, cos, sin)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.to(out.dtype))
    return out.detach(), x.grad


def _fused(x, scale, cos, sin):
    return qk_norm_rope(x, EPS, scale, cos, sin)


def _worst(candidate, reference) -> float:
    return max(fro_rel_err(t, r) for t, r in zip(candidate, reference, strict=True) if r.norm() > 0)


def _case(heads, head_dim, tokens, dtype, scaled, rotary):
    generator = torch.Generator(device="cuda").manual_seed(heads * head_dim)
    x = (torch.randn(*tokens, heads, head_dim, generator=generator, device="cuda") * 3).to(dtype)
    x[0, 0, 0] = 0  # A head of zeros, whose norm is eps alone.
    # ``broadcast``: one cos and sin for every row, as transformers builds them without position ids.
    rotary_batch = 1 if rotary == "broadcast" else tokens[0]
    cos, sin = _rotary(rotary_batch, tokens[1], head_dim, dtype) if rotary else (None, None)
    scale = SCALE if scaled else None
    reference = _vjp(_eager, x.double(), scale, *(None if t is None else t.double() for t in (cos, sin)))
    stock = _vjp(_eager, x, scale, cos, sin)
    fused = _vjp(_fused, x, scale, cos, sin)
    return _worst(fused, reference), _worst(stock, reference), (x, scale, cos, sin, reference)


def test_kernel_matches_fp64_no_worse_than_upstream(dtype):
    for heads, head_dim in HEADS:
        for tokens in TOKENS:
            for scaled in (True, False):
                for rotary in (True, "broadcast", False):
                    fused, stock, _ = _case(heads, head_dim, tokens, dtype, scaled, rotary)
                    bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
                    label = f"H={heads} D={head_dim} tokens={tokens} scale={scaled} rope={rotary} {dtype}"
                    assert fused <= bound, f"{label}: {fused:.2e} > {bound:.2e}"


def test_negative_controls_fail_the_comparison():
    fused, stock, (x, scale, cos, sin, reference) = _case(32, 128, (2, 37), torch.bfloat16, True, True)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    swapped = _worst(_vjp(_fused, x, scale, sin, cos), reference)
    assert swapped > CONTROL_MARGIN * bound, f"swapped cos and sin scored {swapped:.2e} against {bound:.2e}"
    unscaled = _worst(_vjp(_fused, x, None, cos, sin), reference)
    assert unscaled > CONTROL_MARGIN * bound, f"a dropped scale scored {unscaled:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    _, _, (x, scale, cos, sin, _) = _case(32, 128, (1, 513), torch.bfloat16, True, True)
    first, second = _vjp(_fused, x, scale, cos, sin), _vjp(_fused, x, scale, cos, sin)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in (kernels._fwd_kernel, kernels._bwd_kernel))


def test_no_compile_after_the_warm_up_for_any_token_count():
    for fn in (kernels._fwd_kernel, kernels._bwd_kernel):
        fn.device_caches.clear()
    warm_qk_norm_rope_kernels(torch.device("cuda"), torch.bfloat16, (32, 2), 128)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for tokens in ((1, 1), (1, 512), (3, 513), (1, 4096)):
        for heads in (32, 2):
            for scaled in (True, False):
                for rotary in (True, "broadcast", False):
                    x = torch.randn(*tokens, heads, 128, device="cuda").bfloat16()
                    batch = 1 if rotary == "broadcast" else tokens[0]
                    cos, sin = _rotary(batch, tokens[1], 128, torch.bfloat16) if rotary else (None, None)
                    _vjp(_fused, x, SCALE if scaled else None, cos, sin)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


def _loss_and_grads(model, mode: str, *, recomputed: bool = False):
    model.zero_grad()
    ids = torch.randint(2, 1024, (2, 48), generator=torch.Generator().manual_seed(1)).cuda()
    with knob(mode), mock.patch.object(family, "qk_norm_rope", wraps=qk_norm_rope) as fused:
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()
    layers = sum(isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer) for m in model.modules())
    expected = 2 * layers * (2 if recomputed else 1) if mode == "1" else 0
    assert fused.call_count == expected, f"{fused.call_count} of {expected} q/k projections ran the kernel"
    return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def test_model_matches_upstream(model, reentrant):
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        model.train()
    try:
        stock_loss, stock = _loss_and_grads(model, "0")
        loss, grads = _loss_and_grads(model, "1", recomputed=reentrant is not None)
    finally:
        if reentrant is not None:
            model.gradient_checkpointing_disable()
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (loss, stock_loss)
    worst = max(fro_rel_err(grads[n], g) for n, g in stock.items() if g.norm() > 0)
    assert worst < MODEL_FP32_GRAD_TOL, f"reentrant={reentrant}: {worst:.2e}"


def test_sigmoid_gate_matches_fp64_and_warm_up():
    """The attention output gate ``x * sigmoid(gate)`` against fp64, with negative control and warm-up check."""
    for dtype in FLOORS:
        for width in (64, 1100, 4096):
            for rows in (1, 37, 513):
                gen = torch.Generator(device="cuda").manual_seed(width + rows)
                x = (torch.randn(rows, width, generator=gen, device="cuda") * 2).to(dtype)
                g = (torch.randn(rows, width, generator=gen, device="cuda") * 3).to(dtype)
                cot = torch.randn(rows, width, generator=gen, device="cuda")

                def _gate_vjp(fn, tx, tg):
                    tx, tg = tx.detach().clone().requires_grad_(), tg.detach().clone().requires_grad_()
                    out = fn(tx, tg)
                    out.backward(cot.to(out.dtype))
                    return out.detach(), tx.grad, tg.grad

                ref = _gate_vjp(lambda a, b: a * torch.sigmoid(b), x.double(), g.double())
                stock = _gate_vjp(lambda a, b: a * torch.sigmoid(b), x, g)
                fused = _gate_vjp(sigmoid_gate, x, g)
                bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * _worst(stock, ref))
                err = _worst(fused, ref)
                assert err <= bound, f"sigmoid_gate {rows}x{width} {dtype}: {err:.2e} > {bound:.2e}"
    # Negative control: negated gate must fail by CONTROL_MARGIN.
    x = torch.randn(37, 128, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(37, 128, device="cuda", dtype=torch.bfloat16) * 2
    ref_out = (x.double() * torch.sigmoid(g.double())).to(torch.bfloat16)
    wrong = fro_rel_err(sigmoid_gate(x, -g), ref_out)
    assert wrong > CONTROL_MARGIN * FLOORS[torch.bfloat16], f"negated gate scored {wrong:.2e}"
    # Warm-up leaves zero compiles across row counts.
    for fn in (gate_kernels._fwd_kernel, gate_kernels._bwd_kernel):
        fn.device_caches.clear()
    warm_sigmoid_gate_kernels(torch.device("cuda"), torch.bfloat16, 4096)
    device = torch.cuda.current_device()
    warm = sum(len(fn.device_caches[device][0]) for fn in (gate_kernels._fwd_kernel, gate_kernels._bwd_kernel))
    assert warm > 0
    for rows in (1, 37, 512, 4096):
        tx = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        tg = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        sigmoid_gate(tx, tg).sum().backward()
    now = sum(len(fn.device_caches[device][0]) for fn in (gate_kernels._fwd_kernel, gate_kernels._bwd_kernel))
    assert now == warm, f"{now - warm} sigmoid_gate binaries compiled after warm-up"


def test_fused_head_ce_matches_fp64_and_warm_up():
    """Chunked fused head CE + logit scale + softcap + token_accuracy against fp64, with negative control and warm-up."""
    for dtype in (torch.float32, torch.bfloat16):
        for vocab in (128, 4123):
            gen = torch.Generator(device="cuda").manual_seed(vocab)
            hidden = (torch.randn(2, 37, 256, generator=gen, device="cuda") * 0.5).to(dtype)
            weight = (torch.randn(vocab, 256, generator=gen, device="cuda") * 0.1).to(dtype)
            labels = torch.randint(0, vocab, (2, 37), generator=gen, device="cuda")
            labels[:, :12] = -100  # masked prefix tokens

            def _eager_head(h, w, lbl, scale, cap, num_items):
                h, w = h.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
                raw = torch.nn.functional.linear(h, w)
                logits = torch.tanh(raw * scale / cap) * cap
                loss_sum = torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, vocab), lbl.reshape(-1), ignore_index=-100, reduction="sum"
                )
                denom = (lbl != -100).sum() if num_items is None else num_items
                loss = loss_sum / denom
                loss.backward()
                mask = lbl != -100
                acc = ((logits.argmax(dim=-1) == lbl) & mask).sum().float() / mask.sum()
                return loss.detach(), acc.detach(), h.grad, w.grad

            def _fused_head(h, w, lbl, scale, cap, num_items):
                h, w = h.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
                loss, acc = fused_head_ce(h, w, lbl, logit_scale=scale, softcap=cap, num_items_in_batch=num_items)
                loss.backward()
                return loss.detach(), acc.detach(), h.grad, w.grad

            for num_items in (None, torch.tensor(100, device="cuda")):
                ref = _eager_head(hidden.double(), weight.double(), labels, 0.196, 20.0, num_items)
                stock = _eager_head(hidden, weight, labels, 0.196, 20.0, num_items)
                fused = _fused_head(hidden, weight, labels, 0.196, 20.0, num_items)
                bound = max(
                    FLOORS[dtype], STOCK_ERROR_RATIO * _worst((stock[0], stock[2], stock[3]), (ref[0], ref[2], ref[3]))
                )
                err = _worst((fused[0], fused[2], fused[3]), (ref[0], ref[2], ref[3]))
                assert err <= bound, f"fused_head_ce {dtype} V={vocab} N={num_items}: {err:.2e} > {bound:.2e}"
                assert abs(fused[1].item() - ref[1].item()) <= 1e-6, (fused[1], ref[1])
    # Negative control: dropping softcap must fail by CONTROL_MARGIN when raw logits are large.
    h = torch.randn(1, 32, 128, device="cuda", dtype=torch.bfloat16) * 10
    w = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    lbl = torch.randint(0, 256, (1, 32), device="cuda")
    ref_loss, _ = fused_head_ce(h, w, lbl, logit_scale=0.5, softcap=5.0)
    wrong_loss, _ = fused_head_ce(h, w, lbl, logit_scale=0.5, softcap=None)
    assert fro_rel_err(wrong_loss, ref_loss) > CONTROL_MARGIN * FLOORS[torch.bfloat16]
    # Warm-up leaves zero compiles across row/vocab counts.
    head_kernels._head_ce_fwd_bwd_kernel.device_caches.clear()
    warm_fused_head_ce_kernels(torch.device("cuda"), torch.bfloat16, 4096, scaled=True, capped=True)
    device = torch.cuda.current_device()
    warm = len(head_kernels._head_ce_fwd_bwd_kernel.device_caches[device][0])
    assert warm > 0
    for rows, vocab in ((1, 128), (37, 4123), (256, 1024)):
        th = torch.randn(1, rows, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        tw = torch.randn(vocab, 64, device="cuda", dtype=torch.bfloat16)
        tl = torch.randint(0, vocab, (1, rows), device="cuda")
        loss, _ = fused_head_ce(th, tw, tl, logit_scale=0.196, softcap=20.0)
        loss.backward()
    now = len(head_kernels._head_ce_fwd_bwd_kernel.device_caches[device][0])
    assert now == warm, f"{now - warm} fused_head_ce binaries compiled after warm-up"


@gpu_test_main(exact_world_size=1, prefix="qk_norm_rope_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_kernel_matches_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_token_count)
    record_check(checks, "sigmoid_gate", test_sigmoid_gate_matches_fp64_and_warm_up)
    record_check(checks, "fused_head_ce", test_fused_head_ce_matches_fp64_and_warm_up)
    torch.manual_seed(0)
    model = copy.deepcopy(TINY_MUSE_GLIMMER_FAMILY.build({})).cuda().float()
    for reentrant in (None, True, False):
        record_check(
            checks, f"model[checkpointing={reentrant}]", lambda: test_model_matches_upstream(model, reentrant)
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
