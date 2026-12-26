import pytest

torch = pytest.importorskip("torch")

from polycrunch.cuda import (
    is_available,
    polyrelu_cuda_autograd,
    polyrelu_cuda_backward,
    polyrelu_cuda_forward,
)
from polycrunch.torch.ops import polyrelu_torch

pytestmark = pytest.mark.skipif(
    not is_available(),
    reason="CUDA + Triton backend is not available",
)


@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [
        (torch.float32, 1e-4, 1e-4),
        (torch.bfloat16, 2e-2, 2e-2),
        (torch.float16, 1e-2, 1e-2),
    ],
)
def test_cuda_forward_backward_parity(dtype, rtol, atol):
    torch.manual_seed(10)
    shape = (32, 128)
    x_cuda = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    a_cuda = torch.tensor(0.3, device="cuda", dtype=torch.float32, requires_grad=True)
    b_cuda = torch.tensor(0.15, device="cuda", dtype=torch.float32, requires_grad=True)

    y_cuda = polyrelu_cuda_autograd(x_cuda, a_cuda, b_cuda)
    loss_cuda = y_cuda.float().pow(2).mean()
    loss_cuda.backward()

    x_ref = x_cuda.detach().clone().requires_grad_(True)
    a_ref = a_cuda.detach().clone().requires_grad_(True)
    b_ref = b_cuda.detach().clone().requires_grad_(True)

    y_ref = polyrelu_torch(x_ref, a_ref, b_ref, use_cuda_kernel=False)
    loss_ref = y_ref.float().pow(2).mean()
    loss_ref.backward()

    torch.testing.assert_close(y_cuda, y_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(x_cuda.grad, x_ref.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(a_cuda.grad, a_ref.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(b_cuda.grad, b_ref.grad, rtol=rtol, atol=atol)


def test_cuda_empty_and_non_contiguous_inputs():
    empty = torch.empty(0, device="cuda", dtype=torch.float32)
    a = torch.tensor(0.2, device="cuda")
    b = torch.tensor(0.1, device="cuda")
    out_empty = polyrelu_cuda_forward(empty, a, b)
    assert out_empty.shape == (0,)

    x = torch.randn(8, 16, device="cuda", dtype=torch.float32).t()
    assert not x.is_contiguous()
    g = torch.ones_like(x)
    dx, da, db = polyrelu_cuda_backward(g, x, a, b)
    assert dx.shape == x.shape
    assert da.shape == ()
    assert db.shape == ()
