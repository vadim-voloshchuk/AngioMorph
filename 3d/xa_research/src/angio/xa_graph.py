"""Ordered chains from binary masks."""
from itertools import product

import numpy as np
from skimage.morphology import skeletonize


def _trace(mask):
    """Collapse contiguous high-degree pixels only. Never bridge separated components."""
    pixels = {tuple(map(int, rc)) for rc in np.argwhere(skeletonize(mask))}
    adj = {}
    for r, c in pixels:
        adj[r, c] = sorted((r + dr, c + dc) for dr, dc in product((-1, 0, 1), repeat=2)
                           if (dr or dc) and (r + dr, c + dc) in pixels
                           and not (dr and dc and ((r + dr, c) in pixels or (r, c + dc) in pixels)))
    labels = {}
    centers = []
    for p in sorted(pixels):
        if p in labels or len(adj[p]) == 2:
            continue
        group = [p]
        labels[p] = len(centers)
        if len(adj[p]) > 2:
            for q in group:
                for other in adj[q]:
                    if len(adj[other]) > 2 and other not in labels:
                        labels[other] = labels[p]
                        group.append(other)
        centers.append(tuple(np.mean(group, axis=0)))
    edges = []
    used = set()
    for p, label in labels.items():
        for q in adj[p]:
            if (p, q) in used or label == labels.get(q):
                continue
            path = [centers[label]]
            a, b = p, q
            used.add((b, a))
            while b not in labels:
                path.append(b)
                a, b = b, next(x for x in adj[b] if x != a)
                used.add((b, a))
            path.append(centers[labels[b]])
            edges.append((label, labels[b], np.asarray(path)[:, ::-1]))
    untraced = len(pixels.difference(labels, {b for b, a in used}))
    return np.asarray(centers).reshape(-1, 2)[:, ::-1], edges, untraced
