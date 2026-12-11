"""Triton fused head loss for causal LMs with optional logit scaling and tanh softcapping: projects only unmasked
target positions in chunks, fuses scale, softcap, online-softmax cross-entropy, argmax accuracy and the input-gradient
pass over each chunk in place, and writes the hidden gradient without ever materializing ``[tokens, vocab]`` logits."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# Positions projected at once: 2048 x 202k bf16 is ~0.8 GiB, keeping the GEMMs saturated without the full logits buffer.
_CHUNK_ROWS = 2048
# Vocabulary columns per tile of the fused softmax pass.
_BLOCK_V = 4096


# ``vocab`` stays specialized: its divisibility by 16 lets the masked column loads vectorize, 1.65x faster on a B300.
@triton.jit(do_not_specialize=["rows"])
def _head_ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    acc_ptr,
    dlogits_ptr,
    rows,
    vocab,
    logit_scale,
    softcap,
    inv_softcap,
    inv_denom,
    SCALED: tl.constexpr,
    CAPPED: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """One program per active row: online max + sumexp + argmax over ``vocab``, then writes ``loss``, ``correct`` and
    (when ``WRITE_GRAD``) in-place ``d_raw_logits`` scaled by ``inv_denom``."""
    row = tl.program_id(0).to(tl.int64)
    base = row * vocab
    target = tl.load(targets_ptr + row)
    dtype = logits_ptr.dtype.element_ty
    pre_scale = (logit_scale if SCALED else 1.0) * (inv_softcap if CAPPED else 1.0)
    scale_f = logit_scale if SCALED else 1.0

    # Pass 1: online logsumexp + argmax.
    m = -float("inf")
    s = 0.0
    best_val = -float("inf")
    best_idx = 0
    for v0 in range(0, vocab, BLOCK_V):
        cols = v0 + tl.arange(0, BLOCK_V)
        mask = cols < vocab
        raw = tl.load(logits_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        if CAPPED:
            val = tanh(raw * pre_scale) * softcap
        elif SCALED:
            val = raw * scale_f
        else:
            val = raw
        val = tl.where(mask, val, -float("inf"))
        bmax = tl.max(val, axis=0)
        new_m = tl.maximum(m, bmax)
        s = s * tl.exp(m - new_m) + tl.sum(tl.where(mask, tl.exp(val - new_m), 0.0), axis=0)
        m = new_m
        if bmax > best_val:
            best_val = bmax
            best_idx = v0 + tl.argmax(val, axis=0)

    lse = m + tl.log(s)
    t_raw = tl.load(logits_ptr + base + target).to(tl.float32)
    if CAPPED:
        t_val = tanh(t_raw * pre_scale) * softcap
    elif SCALED:
        t_val = t_raw * scale_f
    else:
        t_val = t_raw
    tl.store(loss_ptr + row, lse - t_val)
    tl.store(acc_ptr + row, (best_idx == target).to(tl.int32))

    if WRITE_GRAD:
        # Pass 2: d_raw_logits = ((softmax - onehot) * inv_denom) * d(val)/d(raw), overwritten into dlogits_ptr.
        for v0 in range(0, vocab, BLOCK_V):
            cols = v0 + tl.arange(0, BLOCK_V)
            mask = cols < vocab
            raw = tl.load(logits_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
            if CAPPED:
                t = tanh(raw * pre_scale)
                val = t * softcap
                chain = scale_f * (1.0 - t * t)
            elif SCALED:
                val = raw * scale_f
                chain = scale_f
            else:
                val = raw
                chain = 1.0
            p = tl.where(mask, tl.exp(val - lse), 0.0)
            dval = (p - tl.where(cols == target, 1.0, 0.0)) * inv_denom
            tl.store(dlogits_ptr + base + cols, (dval * chain).to(dtype), mask=mask)


class _FusedHeadCE(torch.autograd.Function):
    """Chunked ``lm_head`` + optional logit scale + optional tanh softcap + cross-entropy over active target rows,
    returning ``(loss, token_accuracy)``. Supports frozen or trainable ``weight``."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        shift_labels: torch.Tensor,
        logit_scale: float | None,
        softcap: float | None,
        ignore_index: int,
        num_items_in_batch: torch.Tensor | int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_size = weight.shape[1]
        vocab_size = weight.shape[0]
        flat_hidden = hidden.reshape(-1, hidden_size)
        flat_labels = shift_labels.reshape(-1)
        if flat_hidden.shape[0] != flat_labels.shape[0]:
            raise ValueError(f"fused head CE got {flat_hidden.shape[0]} hidden rows and {flat_labels.shape[0]} labels")
        need_h_grad = ctx.needs_input_grad[0]
        need_w_grad = ctx.needs_input_grad[1]
        need_grad = need_h_grad or need_w_grad
        active = torch.nonzero(flat_labels != ignore_index, as_tuple=False).squeeze(-1)
        n_active = active.numel()
        if n_active == 0:
            zero = hidden.new_zeros((), dtype=torch.float32)
            ctx.save_for_backward(
                hidden.new_zeros(hidden.shape) if need_h_grad else None,
                weight.new_zeros(weight.shape) if need_w_grad else None,
            )
            return zero, zero

        if num_items_in_batch is None:
            inv_denom = 1.0 / n_active
        elif torch.is_tensor(num_items_in_batch):
            inv_denom = 1.0 / float(num_items_in_batch.item())
        else:
            inv_denom = 1.0 / float(num_items_in_batch)

        h_active = flat_hidden.index_select(0, active).contiguous()
        l_active = flat_labels.index_select(0, active).contiguous()
        grad_active = torch.empty_like(h_active) if need_h_grad else None
        grad_weight = torch.zeros_like(weight) if need_w_grad else None
        loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        acc_sum = torch.zeros((), device=hidden.device, dtype=torch.int64)
        scaled = logit_scale is not None
        capped = softcap is not None
        scale_val = 1.0 if logit_scale is None else float(logit_scale)
        cap_val = 1.0 if softcap is None else float(softcap)
        inv_cap = 1.0 / cap_val

        for start in range(0, n_active, _CHUNK_ROWS):
            stop = min(start + _CHUNK_ROWS, n_active)
            rows = stop - start
            h_chunk = h_active[start:stop]
            raw = torch.mm(h_chunk, weight.t())
            losses = torch.empty(rows, device=hidden.device, dtype=torch.float32)
            accs = torch.empty(rows, device=hidden.device, dtype=torch.int32)
            _head_ce_fwd_bwd_kernel[(rows,)](
                raw,
                l_active[start:stop],
                losses,
                accs,
                raw,
                rows,
                vocab_size,
                scale_val,
                cap_val,
                inv_cap,
                inv_denom,
                SCALED=scaled,
                CAPPED=capped,
                WRITE_GRAD=need_grad,
                BLOCK_V=_BLOCK_V,
                num_warps=8,
            )
            loss_sum += losses.sum()
            acc_sum += accs.sum()
            if grad_active is not None:
                torch.mm(raw, weight, out=grad_active[start:stop])
            if grad_weight is not None:
                grad_weight.addmm_(raw.t(), h_chunk)

        grad_hidden = None
        if grad_active is not None:
            grad_hidden = torch.zeros_like(flat_hidden)
            grad_hidden.index_copy_(0, active, grad_active)
            grad_hidden = grad_hidden.view(hidden.shape)
        ctx.save_for_backward(grad_hidden, grad_weight)

        loss = loss_sum * inv_denom
        token_accuracy = acc_sum.to(torch.float32) / n_active
        return loss, token_accuracy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss: torch.Tensor, grad_accuracy: torch.Tensor | None):
        grad_hidden, grad_weight = ctx.saved_tensors
        if grad_hidden is not None:
            grad_hidden = grad_hidden * grad_loss.to(grad_hidden.dtype)
        if grad_weight is not None:
            grad_weight = grad_weight * grad_loss.to(grad_weight.dtype)
        return grad_hidden, grad_weight, None, None, None, None, None


def fused_head_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    shift_labels: torch.Tensor,
    *,
    logit_scale: float | None = None,
    softcap: float | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy loss and token accuracy over unmasked ``shift_labels`` straight from ``hidden`` and
    ``weight``, with optional ``logit_scale`` and ``softcap * tanh(x / softcap)`` fused in fp32."""
    return _FusedHeadCE.apply(hidden, weight, shift_labels, logit_scale, softcap, ignore_index, num_items_in_batch)


def warm_fused_head_ce_kernels(
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int,
    *,
    scaled: bool = True,
    capped: bool = True,
) -> None:
    """Compile the fused head CE kernel for ``dtype`` (grad and no-grad variants). Rank-local."""
    raw = torch.zeros(1, vocab_size, device=device, dtype=dtype)
    target = torch.zeros(1, device=device, dtype=torch.long)
    losses = torch.empty(1, device=device, dtype=torch.float32)
    accs = torch.empty(1, device=device, dtype=torch.int32)
    for write_grad in (True, False):
        _head_ce_fwd_bwd_kernel[(1,)](
            raw,
            target,
            losses,
            accs,
            raw,
            1,
            vocab_size,
            1.0,
            20.0,
            0.05,
            1.0,
            SCALED=scaled,
            CAPPED=capped,
            WRITE_GRAD=write_grad,
            BLOCK_V=_BLOCK_V,
            num_warps=8,
        )
