import numpy as np


def compute_cost(x, y, w, b):
    """
    Compute the cost function for linear regression.

    Args:
        x (ndarray): Input feature array of shape (m,)
        y (ndarray): Target values of shape (m,)
        w (float): Weight parameter
        b (float): Bias parameter

    Returns:
        float: Total cost
    """
    m = x.shape[0]
    total_cost = 0.0

    for i in range(m):
        f_wb = w * x[i] + b
        total_cost += (f_wb - y[i]) ** 2

    total_cost = total_cost / (2 * m)
    return total_cost


def compute_gradient(x, y, w, b):
    """
    Compute the gradient for linear regression.

    Args:
        x (ndarray): Input feature array of shape (m,)
        y (ndarray): Target values of shape (m,)
        w (float): Weight parameter
        b (float): Bias parameter

    Returns:
        tuple: Gradient with respect to w and b
    """
    m = x.shape[0]
    dj_dw = 0.0
    dj_db = 0.0

    for i in range(m):
        f_wb = w * x[i] + b
        error = f_wb - y[i]
        dj_dw += error * x[i]
        dj_db += error

    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_dw, dj_db