"""Two-ray geometric helpers for the XA matching adapter."""
import numpy as np
from numpy.linalg import norm

def dot(a, b):
    return np.einsum('...i,...i->...', a, b)

def unit(x):
    return x / np.maximum(norm(x, axis=-1, keepdims=True), 1e-12)

def rays(P, p):
    inv = np.linalg.inv(P[:, :3])
    return (-inv @ P[:, 3], unit(p[:, :2] @ inv[:, :2].T + inv[:, 2]))

def pitch(P, x=None):
    f = norm(np.cross(P[0, :3], P[2, :3]))
    return (P[2, 3] if x is None else x @ P[2, :3] + P[2, 3]) / f

def nearest(P, Q, a, b):
    """Two signed parameters of closest approach, then the orthogonal midpoint."""
    c, u = rays(P, a)
    d, v = rays(Q, b)
    e = d - c
    f = dot(u, v)
    h = np.maximum(1.0 - f * f, 1e-10)
    r = (u @ e - f * (v @ e)) / h
    s = (f * (u @ e) - v @ e) / h
    x = c + r[:, None] * u
    y = d + s[:, None] * v
    return (0.5 * (x + y), x, y, norm(x - y, axis=1))
