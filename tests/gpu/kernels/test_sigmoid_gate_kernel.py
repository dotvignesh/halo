#!/usr/bin/env python
"""The attention output gate ``x * sigmoid(gate)`` kernel against fp64, no worse than the eager form, with a negated
gate as the negative control, and its compile count after the warm-up."""

import torch

from halo.kernels import sigmoid_gate as gate_kernels
from halo.kernels.sigmoid_gate import sigmoid_gate, warm_sigmoid_gate_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3, torch.float16: 5e-4}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0


def _worst(candidate, reference) -> float:
    return max(fro_rel_err(t, r) for t, r in zip(candidate, reference, strict=True) if r.norm() > 0)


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


@gpu_test_main(exact_world_size=1, prefix="sigmoid_gate_kernel", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "sigmoid_gate", test_sigmoid_gate_matches_fp64_and_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
