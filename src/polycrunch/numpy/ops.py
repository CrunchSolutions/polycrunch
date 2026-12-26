from __future__ import annotations

import numpy as np


def _to_working_arrays(
    x: np.ndarray,
    a: float | np.ndarray,
    b: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype]:
    x_arr = np.asarray(x)
    dtype = (
        np.result_type(x_arr.dtype, np.float32)
        if np.issubdtype(x_arr.dtype, np.floating)
        else np.float64
    )
    x_f = x_arr.astype(dtype, copy=False)
    a_f = np.asarray(a, dtype=dtype)
    b_f = np.asarray(b, dtype=dtype)
    return x_f, a_f, b_f, dtype


def _reduce_to_shape(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    if grad.shape == target_shape:
        return grad
    if target_shape == ():
        return np.asarray(grad.sum(), dtype=grad.dtype)
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    axes = tuple(
        i for i, dim in enumerate(target_shape) if dim == 1 and grad.shape[i] != 1
    )
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return grad


def polyrelu_np(
    x: np.ndarray,
    a: float | np.ndarray = 0.0,
    b: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Vectorized NumPy PolyReLU forward pass using Horner nesting in x."""
    x_f, a_f, b_f, _ = _to_working_arrays(x, a, b)

    # Horner-nested cubic middle branch (no x^2 notation): x * ((1 + a) + x * (-a * x))
    mid = x_f * ((1.0 + a_f) + x_f * (-a_f * x_f))
    low = b_f * (x_f + 1.0) - 1.0

    return np.where(x_f > 1.0, x_f, np.where(x_f < -1.0, low, mid))


def polyrelu_np_backward(
    grad_out: np.ndarray,
    x: np.ndarray,
    a: float | np.ndarray = 0.0,
    b: float | np.ndarray = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytical NumPy backward pass returning (dx, da, db)."""
    x_f, a_f, b_f, dtype = _to_working_arrays(x, a, b)
    g = np.asarray(grad_out, dtype=dtype)

    is_high = x_f > 1.0
    is_low = x_f < -1.0
    is_mid = ~(is_high | is_low)

    x2 = x_f * x_f
    df_dx = np.where(
        is_high,
        1.0,
        np.where(is_low, b_f, (1.0 + a_f) - (3.0 * a_f) * x2),
    )
    dx = g * df_dx

    da_elem = np.where(is_mid, g * x_f * (1.0 - x2), 0.0)
    db_elem = np.where(is_low, g * (x_f + 1.0), 0.0)

    da = _reduce_to_shape(da_elem, a_f.shape)
    db = _reduce_to_shape(db_elem, b_f.shape)
    return dx, da, db
