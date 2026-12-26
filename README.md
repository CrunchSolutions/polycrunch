# polycrunch

Portable **PolyReLU** activation library with independent learnable `a` and `b` parameters, split into isolated `numpy`, `torch`, and `cuda` backends.

## Mathematical Contract

$$f(x) = \begin{cases} x, & x > 1 \\ x\bigl((1 + a) + x(-a x)\bigr), & -1 \le x \le 1 \\ b(x + 1) - 1, & x < -1 \end{cases}$$

- **Parameters:** `a` and `b`.
- **Middle branch:** Horner-nested in `x` without `x^2` notation.

## Installation

# Core NumPy-only environment
pip install -e .

# With PyTorch eager autograd + nn.Module
pip install -e ".[torch]"

# With CUDA Triton kernels (fp16 / bf16 / fp32)
pip install -e ".[cuda]"

# Development & test suite
pip install -e ".[dev]"
