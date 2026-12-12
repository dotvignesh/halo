"""A Triton kernel for a query or key projection's per-head RMS norm with no weight, an optional scale and an optional
rotary embedding over the whole head, as one autograd function. It rounds to the input's dtype where the eager form
does: after the norm, after the scale, and after each of ``x * cos``, ``rotate_half(x) * sin`` and their sum. One program
takes every head of one token, so the token's cos and sin load once."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit(do_not_specialize=["tokens", "rotary_batch_stride"])
def _fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, rstd_ptr, heads, tokens, rotary_batch_stride, eps, scale,
    HEADS: tl.constexpr, HALF_D: tl.constexpr, SCALED: tl.constexpr, ROPE: tl.constexpr,
):  # fmt: skip
    token = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEADS)[:, None]
    c0 = tl.arange(0, HALF_D)[None, :]
    c1 = c0 + HALF_D
    in_head = head < heads
    rows = token * heads + head
    dim: tl.constexpr = 2 * HALF_D
    dtype = x_ptr.dtype.element_ty
    x0 = tl.load(x_ptr + rows * dim + c0, mask=in_head, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + rows * dim + c1, mask=in_head, other=0.0).to(tl.float32)
    rstd = tl.rsqrt((tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / dim + eps)
    tl.store(rstd_ptr + token * heads + tl.arange(0, HEADS), rstd, mask=tl.arange(0, HEADS) < heads)
    n0 = (x0 * rstd[:, None]).to(dtype).to(tl.float32)
    n1 = (x1 * rstd[:, None]).to(dtype).to(tl.float32)
    if SCALED:
        n0 = (n0 * scale).to(dtype).to(tl.float32)
        n1 = (n1 * scale).to(dtype).to(tl.float32)
    if ROPE:
        rotary_row = (token // tokens) * rotary_batch_stride + token % tokens
        cos0 = tl.load(cos_ptr + rotary_row * dim + c0).to(tl.float32)
        cos1 = tl.load(cos_ptr + rotary_row * dim + c1).to(tl.float32)
        sin0 = tl.load(sin_ptr + rotary_row * dim + c0).to(tl.float32)
        sin1 = tl.load(sin_ptr + rotary_row * dim + c1).to(tl.float32)
        o0 = (n0 * cos0).to(dtype).to(tl.float32) + ((-n1) * sin0).to(dtype).to(tl.float32)
        o1 = (n1 * cos1).to(dtype).to(tl.float32) + (n0 * sin1).to(dtype).to(tl.float32)
    else:
        o0, o1 = n0, n1
    tl.store(out_ptr + rows * dim + c0, o0.to(dtype), mask=in_head)
    tl.store(out_ptr + rows * dim + c1, o1.to(dtype), mask=in_head)


@triton.jit(do_not_specialize=["tokens", "rotary_batch_stride"])
def _bwd_kernel(
    grad_ptr, x_ptr, cos_ptr, sin_ptr, rstd_ptr, dx_ptr, heads, tokens, rotary_batch_stride, scale,
    HEADS: tl.constexpr, HALF_D: tl.constexpr, SCALED: tl.constexpr, ROPE: tl.constexpr,
):  # fmt: skip
    # The rotary's transpose sends the gradient at column c + D/2 back to c with sign +, and at c - D/2 with sign -.
    # Then dx = r * dn - x * r^3 * mean(dn * x) for the weightless norm, dn the gradient at its output.
    token = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEADS)[:, None]
    c0 = tl.arange(0, HALF_D)[None, :]
    c1 = c0 + HALF_D
    in_head = head < heads
    rows = token * heads + head
    dim: tl.constexpr = 2 * HALF_D
    g0 = tl.load(grad_ptr + rows * dim + c0, mask=in_head, other=0.0).to(tl.float32)
    g1 = tl.load(grad_ptr + rows * dim + c1, mask=in_head, other=0.0).to(tl.float32)
    if ROPE:
        rotary_row = (token // tokens) * rotary_batch_stride + token % tokens
        cos0 = tl.load(cos_ptr + rotary_row * dim + c0).to(tl.float32)
        cos1 = tl.load(cos_ptr + rotary_row * dim + c1).to(tl.float32)
        sin0 = tl.load(sin_ptr + rotary_row * dim + c0).to(tl.float32)
        sin1 = tl.load(sin_ptr + rotary_row * dim + c1).to(tl.float32)
        dn0 = g0 * cos0 + g1 * sin1
        dn1 = g1 * cos1 - g0 * sin0
    else:
        dn0, dn1 = g0, g1
    if SCALED:
        dn0 = dn0 * scale
        dn1 = dn1 * scale
    x0 = tl.load(x_ptr + rows * dim + c0, mask=in_head, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + rows * dim + c1, mask=in_head, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + token * heads + tl.arange(0, HEADS), mask=tl.arange(0, HEADS) < heads, other=0.0)
    coefficient = rstd * rstd * rstd * (tl.sum(dn0 * x0, axis=1) + tl.sum(dn1 * x1, axis=1)) / dim
    dtype = dx_ptr.dtype.element_ty
    tl.store(dx_ptr + rows * dim + c0, (dn0 * rstd[:, None] - x0 * coefficient[:, None]).to(dtype), mask=in_head)
    tl.store(dx_ptr + rows * dim + c1, (dn1 * rstd[:, None] - x1 * coefficient[:, None]).to(dtype), mask=in_head)


def _launch_args(x: torch.Tensor, scale: float | None, cos: torch.Tensor | None) -> dict:
    """Shapes and switches of a launch. A cos of batch 1 serves every row of the batch: its batch stride is 0. A few
    heads (a GQA key) fill one warp: more warps only idle, 20% slower on a B300."""
    tokens, heads, dim = x.shape[1], x.shape[2], x.shape[3]
    rotary_batch_stride = 0 if cos is None or cos.shape[0] == 1 else tokens
    padded = triton.next_power_of_2(heads)
    return {"heads": heads, "tokens": tokens, "rotary_batch_stride": rotary_batch_stride,
            "HEADS": padded, "HALF_D": dim // 2, "SCALED": scale is not None,
            "ROPE": cos is not None, "num_warps": 1 if padded <= 4 else 4}  # fmt: skip


class QKNormRopeFunction(torch.autograd.Function):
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
    return QKNormRopeFunction.apply(x, eps, scale, cos, sin)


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
