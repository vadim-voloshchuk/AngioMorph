"""Pinhole cameras with zero-based pixel centres and positive depth."""
from itertools import combinations

import numpy as np
from numpy.linalg import norm

MIN_ANGLE_DEG = 5.


def _unit(a):
    return a / np.maximum(norm(a, axis=-1, keepdims=True), 1e-14)


def _hom(a):
    return np.column_stack((a, np.ones(len(a))))


def _matrix(P):
    P = np.asarray(P, dtype=float)
    if (P.shape != (3, 4) or not np.isfinite(P).all()
            or np.linalg.cond(P[:, :3]) > 1e10):
        raise ValueError("Invalid camera")
    return P / norm(P[2, :3])


def _differential(P, xyz):
    q = xyz @ P[:, :3].T + P[:, 3]
    z = q[:, 2]
    if np.any(np.abs(z) < 1e-10):
        raise ValueError("Projection on the source plane")
    uv = q[:, :2] / z[:, None]
    J = (P[None, :2, :3] - uv[:, :, None] * P[2, :3]) / z[:, None, None]
    return uv, z, J


def project(P, xyz):
    return _differential(_matrix(P), np.atleast_2d(xyz))[0]


def rays(P, uv):
    """Return one camera centre and unit rays directed away from the source."""
    P = _matrix(P)
    inv = np.linalg.inv(P[:, :3])
    return -inv @ P[:, 3], _unit(_hom(np.atleast_2d(uv)) @ inv.T)


def fundamental(P, Q):
    """F satisfying x_Q.T F x_P = 0, including an epipole at infinity."""
    P, Q = _matrix(P), _matrix(Q)
    C, _ = rays(P, [[0., 0.]])
    x, y, z = Q[:, :3] @ C + Q[:, 3]
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    F = skew @ Q[:, :3] @ np.linalg.inv(P[:, :3])
    if norm(F) < 1e-9:
        raise ValueError("Coincident sources")
    return F / norm(F)


def _triangulate(Ps, paths, iters=3):
    """Closest-point-to-rays initializer, Huber IRLS on pixel residuals."""
    centres, dirs = zip(*(rays(P, uv) for P, uv in zip(Ps, paths)))
    d = np.asarray(dirs)
    A = np.eye(3) - d[..., :, None] * d[..., None, :]
    b = np.einsum("mnij,mj->ni", A, centres)
    angles = np.max([norm(np.cross(a, b_), axis=1)
                     for a, b_ in combinations(d, 2)], axis=0)
    angles = np.rad2deg(np.arcsin(angles.clip(0, 1)))
    if np.min(angles) < MIN_ANGLE_DEG:
        raise ValueError("Малый параллакс")
    xyz = np.linalg.solve(A.sum(axis=0), b[..., None])[..., 0]
    for step in range(iters + 1):
        projs, z, jac = map(np.array, zip(*(_differential(P, xyz) for P in Ps)))
        if np.min(z) <= 0:
            raise ValueError("Неположительная глубина")
        delta = np.asarray(paths) - projs
        err = norm(delta, axis=2)
        w = np.minimum(1., 1.5 / np.maximum(err, 1e-9))
        normal = np.einsum("mniu,mniv,mn->nuv", jac, jac, w)
        if step < iters:
            rhs = np.einsum("mniu,mni,mn->nu", jac, delta, w)
            xyz += np.linalg.solve(normal, rhs[..., None])[..., 0]
    gap = norm(np.cross(d, xyz - np.asarray(centres)[:, None, :]), axis=2)
    sensitivity = np.linalg.eigvalsh(normal)[:, 0] ** -.5
    return xyz, angles, err, gap, sensitivity


def triangulate(Ps, paths):
    """XYZ, largest acute ray angle per sample, reprojection errors [px],
    ray misses [mm], worst principal linear sensitivity [mm per pixel]."""
    return _triangulate([_matrix(p) for p in Ps], np.asarray(paths, dtype=float))


def _epi(F, a, b):
    x, y = _hom(a), _hom(b)
    l, k = x @ F.T, y @ F
    distance = l @ y.T
    scale = np.sqrt(.5 * (1. / np.maximum(norm(l[:, :2], axis=1)[:, None], 1e-12)**2
                          + 1. / np.maximum(norm(k[:, :2], axis=1)[None, :], 1e-12)**2))
    return distance * scale
