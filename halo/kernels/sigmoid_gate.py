"""Triton kernel for gated multiplication ``x * sigmoid(gate)``, forward and backward, as one autograd function.
Used for Muse Glimmer's attention output gate: computes sigmoid and its derivative in fp32 and stores ``x * sigmoid``
in the input's dtype, rounding sigmoid to the input's dtype first as eager ``x * torch.sigmoid(gate)`` does."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


def _launch(rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on width alone so the warm-up binary serves every row count."""
    block = min(4096, triton.next_power_of_2(width))
    return (rows, triton.cdiv(width, block)), {"BLOCK": block, "num_warps": 8 if block >= 1024 else 4}


@triton.jit(do_not_specialize=["rows"])
def _fwd_kernel(x_ptr, gate_ptr, out_ptr, rows, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (row < rows) & (cols < width)
    off = row * width + cols
    dtype = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + off, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate).to(dtype).to(tl.float32)
    tl.store(out_ptr + off, (x * sig).to(dtype), mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _bwd_kernel(x_ptr, gate_ptr, dout_ptr, dx_ptr, dgate_ptr, rows, width, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (row < rows) & (cols < width)
    off = row * width + cols
    dtype = x_ptr.dtype.element_ty
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + off, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    tl.store(dx_ptr + off, (dout * sig).to(dtype), mask=mask)
    tl.store(dgate_ptr + off, (dout * x * sig * (1.0 - sig)).to(dtype), mask=mask)


class SigmoidGateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if x.shape != gate.shape or x.dtype != gate.dtype:
            raise ValueError(
                f"sigmoid_gate inputs must match in shape and dtype, got {tuple(x.shape)} {x.dtype} and "
                f"{tuple(gate.shape)} {gate.dtype}"
            )
        width = x.shape[-1]
        x2d = x.reshape(-1, width).contiguous()
        g2d = gate.reshape(-1, width).contiguous()
        out = torch.empty_like(x2d)
        grid, kwargs = _launch(x2d.shape[0], width)
        _fwd_kernel[grid](x2d, g2d, out, x2d.shape[0], width, **kwargs)
        ctx.save_for_backward(x2d, g2d)
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x2d, g2d = ctx.saved_tensors
        width = x2d.shape[1]
        dout = grad_out.reshape(x2d.shape).contiguous()
        dx = torch.empty_like(x2d)
        dg = torch.empty_like(g2d)
        grid, kwargs = _launch(x2d.shape[0], width)
        _bwd_kernel[grid](x2d, g2d, dout, dx, dg, x2d.shape[0], width, **kwargs)
        return dx.view(grad_out.shape), dg.view(grad_out.shape)


def sigmoid_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``x * sigmoid(gate)`` in one Triton kernel per direction, rounding sigmoid to ``x``'s dtype in forward as eager
    ``x * torch.sigmoid(gate)`` does."""
    return SigmoidGateFunction.apply(x, gate)


def warm_sigmoid_gate_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward sigmoid-gate kernels for ``dtype`` and ``width``. Rank-local."""
    x = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
    gate = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
    out = sigmoid_gate(x, gate)
    torch.autograd.grad(out, (x, gate), torch.ones_like(out))
