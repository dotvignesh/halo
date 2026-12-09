"""A Triton kernel for a query or key projection's per-head RMS norm with no weight, an optional scale and an optional
rotary embedding over the whole head, as one autograd function. It rounds to the input's dtype where the eager form
does: after the norm, after the scale, and after each of ``x * cos``, ``rotate_half(x) * sin`` and their sum. One program
takes every head of one token, so the token's cos and sin load once."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _normed(x_ptr, rows, cols, rstd, in_head, D: tl.constexpr, scale, SCALED: tl.constexpr):
    dtype = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + rows * D + cols, mask=in_head, other=0.0).to(tl.float32)
    normed = (x * rstd[:, None]).to(dtype).to(tl.float32)
    if SCALED:
        normed = (normed * scale).to(dtype).to(tl.float32)
    return normed


# A batch's token count changes from step to step, so the kernels take it unspecialized and compile once.
@triton.jit(do_not_specialize=["tokens", "rotary_batch_stride"])
def _fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, rstd_ptr, heads, tokens, rotary_batch_stride, eps, scale,
    HEADS: tl.constexpr, D: tl.constexpr, SCALED: tl.constexpr, ROPE: tl.constexpr,
):  # fmt: skip
    token = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEADS)[:, None]
    col = tl.arange(0, D)[None, :]
    in_head = head < heads
    rows = token * heads + head
    dtype = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + rows * D + col, mask=in_head, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    tl.store(rstd_ptr + token * heads + tl.arange(0, HEADS), rstd, mask=tl.arange(0, HEADS) < heads)
    out = _normed(x_ptr, rows, col, rstd, in_head, D, scale, SCALED)
    if ROPE:
        partner = (col + D // 2) % D
        rotated = _normed(x_ptr, rows, partner, rstd, in_head, D, scale, SCALED)
        rotated = tl.where(col < D // 2, -rotated, rotated)
        rotary_row = (token // tokens) * rotary_batch_stride + token % tokens
        cos = tl.load(cos_ptr + rotary_row * D + col).to(tl.float32)
        sin = tl.load(sin_ptr + rotary_row * D + col).to(tl.float32)
        out = (out * cos).to(dtype).to(tl.float32) + (rotated * sin).to(dtype).to(tl.float32)
    tl.store(out_ptr + rows * D + col, out.to(dtype), mask=in_head)


@triton.jit(do_not_specialize=["tokens", "rotary_batch_stride"])
def _bwd_kernel(
    grad_ptr, x_ptr, cos_ptr, sin_ptr, rstd_ptr, dx_ptr, heads, tokens, rotary_batch_stride, scale,
    HEADS: tl.constexpr, D: tl.constexpr, SCALED: tl.constexpr, ROPE: tl.constexpr,
):  # fmt: skip
    # The rotary's transpose sends the gradient at column c + D/2 back to c with sign +, and at c - D/2 with sign -.
    # Then dx = r * dn - x * r^3 * mean(dn * x) for the weightless norm, dn the gradient at its output.
    token = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEADS)[:, None]
    col = tl.arange(0, D)[None, :]
    in_head = head < heads
    rows = token * heads + head
    grad = tl.load(grad_ptr + rows * D + col, mask=in_head, other=0.0).to(tl.float32)
    if ROPE:
        partner = (col + D // 2) % D
        grad_partner = tl.load(grad_ptr + rows * D + partner, mask=in_head, other=0.0).to(tl.float32)
        rotary_row = (token // tokens) * rotary_batch_stride + token % tokens
        cos = tl.load(cos_ptr + rotary_row * D + col).to(tl.float32)
        sin_partner = tl.load(sin_ptr + rotary_row * D + partner).to(tl.float32)
        through_sin = grad_partner * sin_partner
        grad = grad * cos + tl.where(col < D // 2, through_sin, -through_sin)
    if SCALED:
        grad = grad * scale
    x = tl.load(x_ptr + rows * D + col, mask=in_head, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + token * heads + tl.arange(0, HEADS), mask=tl.arange(0, HEADS) < heads, other=0.0)
    coefficient = rstd * rstd * rstd * tl.sum(grad * x, axis=1) / D
    dx = grad * rstd[:, None] - x * coefficient[:, None]
    tl.store(dx_ptr + rows * D + col, dx.to(dx_ptr.dtype.element_ty), mask=in_head)


def _launch_args(x: torch.Tensor, scale: float | None, cos: torch.Tensor | None) -> dict:
    """Shapes and switches of a launch. A cos of batch 1 serves every row of the batch: its batch stride is 0."""
    tokens, heads, dim = x.shape[1], x.shape[2], x.shape[3]
    rotary_batch_stride = 0 if cos is None or cos.shape[0] == 1 else tokens
    return {"heads": heads, "tokens": tokens, "rotary_batch_stride": rotary_batch_stride,
            "HEADS": triton.next_power_of_2(heads), "D": dim, "SCALED": scale is not None,
            "ROPE": cos is not None}  # fmt: skip


class _QKNormRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps, scale, cos, sin):
        if x.dim() != 4 or x.shape[-1] & (x.shape[-1] - 1) or x.shape[-1] % 2:
            raise ValueError(
                f"[batch, tokens, heads, head_dim] input with a power-of-two head_dim, got {tuple(x.shape)}"
            )
        rotary_shapes = ((x.shape[0], x.shape[1], x.shape[3]), (1, x.shape[1], x.shape[3]))
        if cos is not None and (tuple(cos.shape) not in rotary_shapes or sin.shape != cos.shape):
            raise ValueError(f"cos and sin of shape {rotary_shapes[0]} or {rotary_shapes[1]}, got {tuple(cos.shape)}")
        x = x.contiguous()
        cos, sin = (None, None) if cos is None else (cos.contiguous(), sin.contiguous())
        tokens = x.shape[0] * x.shape[1]
        out = torch.empty_like(x)
        rstd = torch.empty(tokens * x.shape[2], device=x.device, dtype=torch.float32)
        args = _launch_args(x, scale, cos)
        _fwd_kernel[(tokens,)](
            x, x if cos is None else cos, x if sin is None else sin, out, rstd, eps=eps,
            scale=1.0 if scale is None else scale, **args,
        )  # fmt: skip
        ctx.save_for_backward(x, rstd, *(() if cos is None else (cos, sin)))
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, rstd, *rotary = ctx.saved_tensors
        cos, sin = rotary if rotary else (None, None)
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(x)
        _bwd_kernel[(x.shape[0] * x.shape[1],)](
            grad_out, x, x if cos is None else cos, x if sin is None else sin, rstd, dx,
            scale=1.0 if ctx.scale is None else ctx.scale, **_launch_args(x, ctx.scale, cos),
        )  # fmt: skip
        return dx, None, None, None, None


def qk_norm_rope(
    x: torch.Tensor, eps: float, scale: float | None, cos: torch.Tensor | None, sin: torch.Tensor | None
) -> torch.Tensor:
    """For a ``[batch, tokens, heads, head_dim]`` projection: each head's ``x * rsqrt(mean(x^2) + eps)``, times
    ``scale`` unless it is ``None``, then ``x * cos + rotate_half(x) * sin`` with ``[batch or 1, tokens, head_dim]`` cos
    and sin unless they are ``None``. Computed in fp32, rounded to ``x``'s dtype where the eager form rounds."""
    return _QKNormRope.apply(x, eps, scale, cos, sin)


def warm_qk_norm_rope_kernels(device: torch.device, dtype: torch.dtype, heads: tuple[int, ...], head_dim: int) -> None:
    """Compile the kernel, forward and backward, for each head count in ``heads``, with and without the scale and the
    rotary. Rank-local."""
    for count in heads:
        x = torch.zeros(1, 1, count, head_dim, device=device, dtype=dtype, requires_grad=True)
        rotary = torch.zeros(1, 1, head_dim, device=device, dtype=dtype)
        for scale in (None, 1.0):
            for cos in (None, rotary):
                out = qk_norm_rope(x, 1e-6, scale, cos, cos)
                torch.autograd.grad(out, x, torch.ones_like(out))
