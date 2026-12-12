"""Triton kernels for a sandwich-norm decoder layer, each an autograd function: a centered RMS norm, ``x * rsqrt(mean(x^2)
+ eps) * (1 + w)``, alone, followed by the residual add, or followed by the add and the next sublayer's pre-norm. Every
norm computes in fp32 and rounds where the eager form rounds: the norm's output and the residual sum are stored in the
input's dtype before the next step reads them. Each row is one program's work with no atomic, so a run is repeatable,
and the hidden size is a runtime argument: one compile per dtype serves every row count."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One loop step's columns: a power of two as ``tl.arange`` takes. A row of 6,656 bf16 features takes seven.
_BLOCK = 1024
# Rows whose fp32 products a norm weight's gradient holds at once.
_WEIGHT_GRAD_ROWS = 4096


@triton.jit
def _sum_squares(ptr, base, hidden, BLOCK: tl.constexpr):
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(ptr + base + cols, mask=cols < hidden, other=0.0).to(tl.float32)
        squares += x * x
    return tl.sum(squares, axis=0)


@triton.jit
def _fwd_kernel(
    x_ptr, residual_ptr, w_ptr, w_pre_ptr, sum_ptr, out_ptr, rstd_ptr, rstd_pre_ptr,
    hidden, eps, eps_pre,
    ADD: tl.constexpr, PRE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # out = norm(x) alone; with ADD, sum = residual + norm(x); with PRE also, out = norm_pre(sum).
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    dtype = x_ptr.dtype.element_ty
    rstd = tl.rsqrt(_sum_squares(x_ptr, base, hidden, BLOCK) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        normed = (x * rstd * (1.0 + w)).to(dtype)
        if ADD:
            residual = tl.load(residual_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            total = (residual + normed.to(tl.float32)).to(dtype)
            tl.store(sum_ptr + base + cols, total, mask=in_col)
            if PRE:
                total32 = total.to(tl.float32)
                squares += total32 * total32
        else:
            tl.store(out_ptr + base + cols, normed, mask=in_col)
    if PRE:
        rstd_pre = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps_pre)
        tl.store(rstd_pre_ptr + row, rstd_pre)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            total = tl.load(sum_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            w_pre = tl.load(w_pre_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            tl.store(out_ptr + base + cols, (total * rstd_pre * (1.0 + w_pre)).to(dtype), mask=in_col)


@triton.jit
def _bwd_kernel(
    grad_ptr, grad_sum_ptr, x_ptr, total_ptr, w_ptr, w_pre_ptr, rstd_ptr, rstd_pre_ptr, dsum_ptr, dx_ptr,
    hidden,
    PRE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # With y = r * x * (1 + w) and r = rsqrt(mean(x^2) + eps): dx = r * dy * (1 + w) - x * r^3 * mean(dy * (1 + w) * x).
    # Under PRE the sum's gradient is its own plus norm_pre's input gradient, stored rounded (it is the residual's
    # gradient too) before it feeds the first norm's backward, as autograd's sum of the two would be.
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    dtype = dx_ptr.dtype.element_ty
    if PRE:
        rstd_pre = tl.load(rstd_pre_ptr + row)
        dot = tl.zeros((BLOCK,), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            total = tl.load(total_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            w_pre = tl.load(w_pre_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            dot += grad * (1.0 + w_pre) * total
        coefficient = rstd_pre * rstd_pre * rstd_pre * tl.sum(dot, axis=0) / hidden
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            total = tl.load(total_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            w_pre = tl.load(w_pre_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
            grad_sum = tl.load(grad_sum_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
            through_pre = (grad * (1.0 + w_pre) * rstd_pre - total * coefficient).to(dtype)
            tl.store(dsum_ptr + base + cols, (grad_sum + through_pre.to(tl.float32)).to(dtype), mask=in_col)
        grad_ptr = dsum_ptr
    rstd = tl.load(rstd_ptr + row)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        dot += grad * (1.0 + w) * x
    coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        tl.store(dx_ptr + base + cols, (grad * (1.0 + w) * rstd - x * coefficient).to(dtype), mask=in_col)


def _rows(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if weight.dim() != 1 or x.shape[-1] != weight.numel():
        raise ValueError(f"a norm over {weight.numel()} features got input of shape {tuple(x.shape)}")
    return x.reshape(-1, weight.numel()).contiguous()


def _weight_grad(grad: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``sum_rows(grad * x * rstd)``, the gradient of ``(1 + w)``'s ``w``, accumulated in fp32 a slice of rows at a
    time so the products never hold the whole input in fp32."""
    total = torch.zeros(weight.shape, device=x.device, dtype=torch.float32)
    for start in range(0, x.shape[0], _WEIGHT_GRAD_ROWS):
        stop = start + _WEIGHT_GRAD_ROWS
        total += (grad[start:stop].float() * x[start:stop].float() * rstd[start:stop, None]).sum(0)
    return total.to(weight.dtype)


class CenteredRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        rows = _rows(x, weight)
        out = torch.empty_like(rows)
        rstd = torch.empty(rows.shape[0], device=rows.device, dtype=torch.float32)
        _fwd_kernel[(rows.shape[0],)](
            rows, rows, weight, weight, rows, out, rstd, rstd, rows.shape[1], eps, eps,
            ADD=False, PRE=False, BLOCK=_BLOCK,
        )  # fmt: skip
        ctx.save_for_backward(rows, weight, rstd)
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        rows, weight, rstd = ctx.saved_tensors
        grad = grad_out.reshape(rows.shape).contiguous()
        dx = torch.empty_like(rows)
        _bwd_kernel[(rows.shape[0],)](
            grad, grad, rows, rows, weight, weight, rstd, rstd, dx, dx, rows.shape[1], PRE=False, BLOCK=_BLOCK
        )
        dweight = _weight_grad(grad, rows, rstd, weight) if ctx.needs_input_grad[1] else None
        return dx.view(grad_out.shape), dweight, None


class NormAddFunction(torch.autograd.Function):
    """``residual + norm(x)``, and with a pre-norm weight also ``norm_pre`` of that sum."""

    @staticmethod
    def forward(ctx, x, residual, weight, eps, pre_weight, pre_eps):
        if residual.dtype != x.dtype or residual.shape != x.shape:
            raise ValueError(
                f"the residual ({residual.dtype}, {tuple(residual.shape)}) and the normed branch "
                f"({x.dtype}, {tuple(x.shape)}) must share a dtype and shape"
            )
        rows = _rows(x, weight)
        residual_rows = _rows(residual, weight)
        pre = pre_weight is not None
        total = torch.empty_like(rows)
        out = torch.empty_like(rows) if pre else total
        rstd = torch.empty(rows.shape[0], device=rows.device, dtype=torch.float32)
        rstd_pre = torch.empty_like(rstd) if pre else rstd
        _fwd_kernel[(rows.shape[0],)](
            rows, residual_rows, weight, pre_weight if pre else weight, total, out, rstd, rstd_pre,
            rows.shape[1], eps, pre_eps if pre else eps,
            ADD=True, PRE=pre, BLOCK=_BLOCK,
        )  # fmt: skip
        ctx.pre = pre
        if pre:
            ctx.save_for_backward(rows, weight, rstd, total, pre_weight, rstd_pre)
            return total.view(x.shape), out.view(x.shape)
        ctx.save_for_backward(rows, weight, rstd)
        return total.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_total: torch.Tensor, grad_out: torch.Tensor | None = None):
        if ctx.pre:
            rows, weight, rstd, total, pre_weight, rstd_pre = ctx.saved_tensors
        else:
            rows, weight, rstd = ctx.saved_tensors
        shape = grad_total.shape
        grad_sum = grad_total.reshape(rows.shape).contiguous()
        dx = torch.empty_like(rows)
        if ctx.pre:
            grad = (
                torch.zeros_like(rows) if grad_out is None else grad_out.reshape(rows.shape).contiguous()
            )  # an unused pre-norm output gets no gradient
            dsum = torch.empty_like(rows)
            _bwd_kernel[(rows.shape[0],)](
                grad, grad_sum, rows, total, weight, pre_weight, rstd, rstd_pre, dsum, dx, rows.shape[1],
                PRE=True, BLOCK=_BLOCK,
            )  # fmt: skip
        else:
            grad, total, pre_weight, rstd_pre, dsum = None, None, None, None, grad_sum
            _bwd_kernel[(rows.shape[0],)](
                grad_sum, grad_sum, rows, rows, weight, weight, rstd, rstd, dx, dx, rows.shape[1],
                PRE=False, BLOCK=_BLOCK,
            )  # fmt: skip
        dweight = _weight_grad(dsum, rows, rstd, weight) if ctx.needs_input_grad[2] else None
        dpre = _weight_grad(grad, total, rstd_pre, pre_weight) if ctx.pre and ctx.needs_input_grad[4] else None
        return dx.view(shape), dsum.view(shape), dweight, None, dpre, None


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * (1 + weight)`` over the last dimension, computed in fp32 and stored in ``x``'s
    dtype."""
    return CenteredRMSNormFunction.apply(x, weight, eps)


def norm_residual(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """``residual + centered_rms_norm(x, weight, eps)``, the norm stored in ``x``'s dtype before the add as in the
    eager form."""
    return NormAddFunction.apply(x, residual, weight, eps, None, None)


def norm_residual_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, pre_weight: torch.Tensor, pre_eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(total, centered_rms_norm(total, pre_weight, pre_eps))`` for ``total = norm_residual(x, residual, weight,
    eps)``: the boundary of a sandwich-norm layer, where one sublayer's post-norm and the next one's pre-norm meet."""
    return NormAddFunction.apply(x, residual, weight, eps, pre_weight, pre_eps)


def warm_sandwich_norm_kernels(
    device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, hidden: int
) -> None:
    """Compile every kernel here, forward and backward, for one row of ``hidden`` features in ``dtype`` with
    ``weight_dtype`` norm weights. Triton keys an integer argument on its divisibility by 16, so the warm-up runs at the
    model's own width. Rank-local."""
    options = {"device": device, "requires_grad": True}
    x = torch.zeros(1, hidden, dtype=dtype, **options)
    residual = torch.zeros(1, hidden, dtype=dtype, **options)
    weight = torch.zeros(hidden, dtype=weight_dtype, **options)
    pre_weight = torch.zeros(hidden, dtype=weight_dtype, **options)
    total, out = norm_residual_norm(x, residual, weight, 1e-6, pre_weight, 1e-6)
    alone = centered_rms_norm(x, weight, 1e-6)
    added = norm_residual(x, residual, weight, 1e-6)
    loss = (total + out + alone + added).sum()
    torch.autograd.grad(loss, (x, residual, weight, pre_weight))
