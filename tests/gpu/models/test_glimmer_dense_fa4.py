#!/usr/bin/env python
"""Muse Glimmer's direct dense FA4 call for a one-document row against an fp32 eager copy, no worse than the stock varlen
path, past and inside the sliding window; a two-document row keeps the varlen kernel, and a window one token wider
fails the comparison."""

import contextlib
import copy
import functools
import os
from unittest.mock import patch

import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

KNOB = "HALO_GLIMMER_DENSE_FA4"
WINDOW = 8
# A row past the window, so the sliding layers mask, and one inside it, so they take the windowless kernel.
LENGTHS = (96, 6)
FLOOR = 2e-3
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 3.0
# FA4's head_dim-128 kernels; four layers give three sliding layers and one full one.
OVERRIDES = {
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "sliding_window": WINDOW,
}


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


def _counted(fn, calls: list, kind: str):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        calls.append(kind)
        return fn(*args, **kwargs)

    return wrapped


def _model(attn: str, dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    model = TINY_MUSE_GLIMMER_FAMILY.build(OVERRIDES).cuda().to(dtype).train()
    _set_attention(model, attn)
    return model


def _set_attention(model, attn: str) -> None:
    model.config._attn_implementation = attn
    model.config.text_config._attn_implementation = attn


def _ids(length: int) -> torch.Tensor:
    return torch.randint(2, 1024, (1, length), generator=torch.Generator().manual_seed(length)).cuda()


def _varlen(bounds: list[int]) -> dict:
    cu = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    longest = max(b - a for a, b in zip(bounds, bounds[1:], strict=False))
    return {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": longest, "max_length_k": longest}


def _loss_and_grads(model, ids: torch.Tensor, extra: dict) -> tuple:
    model.zero_grad()
    positions = torch.arange(ids.shape[1], device="cuda")[None]
    loss = model(input_ids=ids, labels=ids, position_ids=positions, use_cache=False, **extra).loss
    loss.backward()
    grads = [p.grad.detach().float().clone() for p in model.parameters() if p.grad is not None]
    return (loss.detach().float().reshape(1), *grads)


def _flash_calls(model, ids: torch.Tensor, extra: dict, mode: str) -> tuple[tuple, list]:
    import flash_attn.cute as cute  # noqa: PLC0415 - optional Blackwell-only dependency

    calls: list = []
    # transformers binds the entry points on its first flash call; unbinding makes it bind the counting ones.
    with (
        knob(mode),
        patch.object(cute, "flash_attn_func", _counted(cute.flash_attn_func, calls, "dense")),
        patch.object(cute, "flash_attn_varlen_func", _counted(cute.flash_attn_varlen_func, calls, "varlen")),
        patch.object(flash_utils, "_loaded_implementation", None),
    ):
        result = _loss_and_grads(model, ids, extra)
    return result, calls


def _worst(candidate: tuple, reference: tuple) -> float:
    return max(fro_rel_err(c, r) for c, r in zip(candidate, reference, strict=True) if r.norm() > 0)


def test_one_document_row_matches_eager_no_worse_than_varlen(model, reference, length: int):
    ids = _ids(length)
    one_document = _varlen([0, length])
    expected = _loss_and_grads(reference, ids, {})
    stock, stock_calls = _flash_calls(model, ids, one_document, "0")
    dense, dense_calls = _flash_calls(model, ids, one_document, "1")
    layers = OVERRIDES["num_hidden_layers"]
    assert set(stock_calls) == {"varlen"}, f"the stock path ran {sorted(set(stock_calls))}"
    assert dense_calls == ["dense"] * layers, f"{dense_calls.count('dense')} of {layers} layers ran the dense kernel"
    bound = max(FLOOR, STOCK_ERROR_RATIO * _worst(stock, expected))
    error = _worst(dense, expected)
    assert error <= bound, f"S={length}: dense {error:.2e} > {bound:.2e}"
    return bound, expected


def test_two_document_row_keeps_varlen(model):
    ids = _ids(LENGTHS[0])
    _, calls = _flash_calls(model, ids, _varlen([0, LENGTHS[0] // 2, LENGTHS[0]]), "1")
    assert set(calls) == {"varlen"}, f"a packed row reached {sorted(set(calls))}"


def test_a_wider_window_fails_the_comparison(model, bound: float, expected: tuple):
    ids = _ids(LENGTHS[0])
    sliding = [m.self_attn for m in model.model.language_model.layers if m.self_attn.sliding_window is not None]
    assert sliding, "the tiny model holds no sliding layer"
    for attention in sliding:
        attention.sliding_window += 1
    try:
        wrong, _ = _flash_calls(model, ids, _varlen([0, LENGTHS[0]]), "1")
    finally:
        for attention in sliding:
            attention.sliding_window -= 1
    error = _worst(wrong, expected)
    assert error > CONTROL_MARGIN * bound, f"a window one token wider scored {error:.2e} against {bound:.2e}"


@gpu_test_main(exact_world_size=1, prefix="glimmer_dense_fa4", partial_state=False)
def run(ctx) -> dict:
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    model = _model("flash_attention_4", torch.bfloat16)
    reference = copy.deepcopy(model).float()
    _set_attention(reference, "eager")
    results = {}
    for length in LENGTHS:
        record_check(
            checks,
            f"one_document[S={length}]",
            lambda length=length: results.__setitem__(
                length, test_one_document_row_matches_eager_no_worse_than_varlen(model, reference, length)
            ),
        )
    record_check(checks, "two_documents_keep_varlen", lambda: test_two_document_row_keeps_varlen(model))
    if LENGTHS[0] in results:
        record_check(
            checks, "wider_window_fails", lambda: test_a_wider_window_fails_the_comparison(model, *results[LENGTHS[0]])
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
