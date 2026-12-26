from __future__ import annotations

from .kernels import (
    SUPPORTED_DTYPES,
    is_triton_cuda_available,
    polyrelu_cuda_backward,
    polyrelu_cuda_forward,
)

__all__ = [
    "SUPPORTED_DTYPES",
    "is_available",
    "polyrelu_cuda_autograd",
    "polyrelu_cuda_backward",
    "polyrelu_cuda_forward",
]


def is_available() -> bool:
    """Return True when PyTorch CUDA and Triton kernels are ready."""
    return is_triton_cuda_available()


def polyrelu_cuda_autograd(x, a, b):
    """Autograd wrapper around the fused Triton CUDA forward/backward kernels."""
    import torch

    class _PolyReLUCudaFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x_t, a_t, b_t):
            ctx.save_for_backward(x_t, a_t, b_t)
            return polyrelu_cuda_forward(x_t, a_t, b_t)

        @staticmethod
        def backward(ctx, grad_out):
            x_t, a_t, b_t = ctx.saved_tensors
            dx, da, db = polyrelu_cuda_backward(
                grad_out,
                x_t,
                a_t,
                b_t,
                need_dx=ctx.needs_input_grad[0],
                need_da=ctx.needs_input_grad[1],
                need_db=ctx.needs_input_grad[2],
            )
            return dx, da, db

    return _PolyReLUCudaFn.apply(x, a, b)
