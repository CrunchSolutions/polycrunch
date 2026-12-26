import numpy as np


def _reduce_to_shape(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    if grad.shape == target_shape:
        return grad
    if target_shape == ():
        return np.asarray(grad.sum(), dtype=grad.dtype)
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    axes = tuple(i for i, dim in enumerate(target_shape) if dim == 1 and grad.shape[i] != 1)
    if axes:
        grad = grad.sum(axis=axes, keepdims=True)
    return grad


def polyrelu_np(x, a=0.0, b=0.0) -> np.ndarray:
    x_arr = np.asarray(x)
    dtype = (
        np.result_type(x_arr.dtype, np.float32)
        if np.issubdtype(x_arr.dtype, np.floating)
        else np.float64
    )
    x_arr = x_arr.astype(dtype, copy=False)
    a_arr = np.asarray(a, dtype=dtype)
    b_arr = np.asarray(b, dtype=dtype)

    # Horner-nested middle branch, fuck x^2!
    mid = x_arr * ((1.0 + a_arr) + x_arr * (-a_arr * x_arr))
    low = b_arr * (x_arr + 1.0) - 1.0
    return np.where(x_arr > 1.0, x_arr, np.where(x_arr < -1.0, low, mid))


def polyrelu_np_backward(grad_out, x, a=0.0, b=0.0):
    x_arr = np.asarray(x)
    dtype = (
        np.result_type(x_arr.dtype, np.float32)
        if np.issubdtype(x_arr.dtype, np.floating)
        else np.float64
    )
    x_arr = x_arr.astype(dtype, copy=False)
    g = np.asarray(grad_out, dtype=dtype)
    a_arr = np.asarray(a, dtype=dtype)
    b_arr = np.asarray(b, dtype=dtype)

    is_high = x_arr > 1.0
    is_low = x_arr < -1.0
    is_mid = ~(is_high | is_low)

    x2 = x_arr * x_arr
    dx = g * np.where(is_high, 1.0, np.where(is_low, b_arr, (1.0 + a_arr) - (3.0 * a_arr) * x2))
    da = _reduce_to_shape(np.where(is_mid, g * x_arr * (1.0 - x2), 0.0), a_arr.shape)
    db = _reduce_to_shape(np.where(is_low, g * (x_arr + 1.0), 0.0), b_arr.shape)
    return dx, da, db
