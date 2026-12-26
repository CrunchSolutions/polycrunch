from __future__ import annotations

from .numpy import polyrelu_np, polyrelu_np_backward

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "backend_status",
    "polyrelu",
    "polyrelu_np",
    "polyrelu_np_backward",
]


def backend_status() -> dict[str, bool]:
    torch_ok = False
    cuda_ok = False
    try:
        import torch  # noqa: F401

        torch_ok = True
        from .cuda import is_available

        cuda_ok = is_available()
    except ImportError:
        pass
    return {"numpy": True, "torch": torch_ok, "cuda": cuda_ok}


def polyrelu(x, a=0.0, b=0.0):
    try:
        import torch

        if isinstance(x, torch.Tensor):
            from .torch import polyrelu_torch

            a_t = (
                a
                if isinstance(a, torch.Tensor)
                else torch.as_tensor(a, dtype=x.dtype, device=x.device)
            )
            b_t = (
                b
                if isinstance(b, torch.Tensor)
                else torch.as_tensor(b, dtype=x.dtype, device=x.device)
            )
            return polyrelu_torch(x, a_t, b_t)
    except ImportError:
        pass
    return polyrelu_np(x, a, b)
