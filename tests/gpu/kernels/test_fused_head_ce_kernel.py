#!/usr/bin/env python
"""The chunked fused head (linear, logit scale, softcap, cross-entropy and token accuracy over unmasked labels) against
fp64, no worse than the eager form, with a dropped softcap as the negative control and its compile count after the
warm-up; then the tiny Muse Glimmer with the fused head on and off under both checkpointing modes."""

import contextlib
import copy
import os
from unittest import mock

import torch

from halo.kernels import fused_head_ce as head_kernels
from halo.kernels.fused_head_ce import fused_head_ce, warm_fused_head_ce_kernels
from halo.models.families import muse_glimmer as family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

KNOB = "HALO_GLIMMER_FUSED_HEAD"
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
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


def _worst(candidate, reference) -> float:
    return max(fro_rel_err(t, r) for t, r in zip(candidate, reference, strict=True) if r.norm() > 0)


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
    # A warm-up at the model's vocabulary leaves zero compiles across row counts and across vocabularies that share its
    # divisibility by 16, the one property of the vocabulary the kernel specializes on.
    device = torch.cuda.current_device()
    for warm_vocab, vocabs in ((4096, (128, 4112, 1024)), (4123, (4123, 1001))):
        head_kernels._head_ce_fwd_bwd_kernel.device_caches.clear()
        warm_fused_head_ce_kernels(torch.device("cuda"), torch.bfloat16, warm_vocab, scaled=True, capped=True)
        warm = len(head_kernels._head_ce_fwd_bwd_kernel.device_caches[device][0])
        assert warm > 0
        for rows, vocab in zip((1, 37, 256), vocabs, strict=False):
            th = torch.randn(1, rows, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            tw = torch.randn(vocab, 64, device="cuda", dtype=torch.bfloat16)
            tl = torch.randint(0, vocab, (1, rows), device="cuda")
            loss, _ = fused_head_ce(th, tw, tl, logit_scale=0.196, softcap=20.0)
            loss.backward()
        now = len(head_kernels._head_ce_fwd_bwd_kernel.device_caches[device][0])
        assert now == warm, f"{now - warm} fused_head_ce binaries compiled after a warm-up at vocab {warm_vocab}"


def _loss_and_grads(model, mode: str):
    model.zero_grad()
    ids = torch.randint(2, 1024, (2, 48), generator=torch.Generator().manual_seed(1)).cuda()
    labels = ids.clone()
    labels[:, :12] = -100  # A masked prompt, as completion-only rows carry.
    with knob(mode), mock.patch.object(family, "fused_head_ce", wraps=fused_head_ce) as fused:
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
    assert fused.call_count == (1 if mode == "1" else 0), f"the fused head ran {fused.call_count} times"
    return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def test_model_matches_upstream_head(model, reentrant):
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        model.train()
    try:
        stock_loss, stock = _loss_and_grads(model, "0")
        loss, grads = _loss_and_grads(model, "1")
    finally:
        if reentrant is not None:
            model.gradient_checkpointing_disable()
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (loss, stock_loss)
    assert grads.keys() == stock.keys()
    worst = max(fro_rel_err(grads[n], g) for n, g in stock.items() if g.norm() > 0)
    assert worst < MODEL_FP32_GRAD_TOL, f"reentrant={reentrant}: {worst:.2e}"


@gpu_test_main(exact_world_size=1, prefix="fused_head_ce_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "fused_head_ce", test_fused_head_ce_matches_fp64_and_warm_up)
    torch.manual_seed(0)
    model = copy.deepcopy(TINY_MUSE_GLIMMER_FAMILY.build({})).cuda().float().train()
    for reentrant in (None, True, False):
        record_check(
            checks, f"model[checkpointing={reentrant}]", lambda: test_model_matches_upstream_head(model, reentrant)
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
