"""Alignment measures. Features are clipped and normalized as in Huh et al. (2024)."""
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def load(path, device="cpu", q=0.95):
    """Clip at the q-th quantile of absolute values over all layers, then scale each row to unit length."""
    x, side = load_file(path)["feats"].float(), Path(str(path).replace(".safetensors", ".clip.json"))
    if side.exists():
        c = json.loads(side.read_text())["clip"]
    else:
        v = x.abs().flatten().numpy()
        i = int(q * v.size)
        c = float(np.partition(v, i)[i])
        side.write_text(json.dumps({"clip": c}))
    return F.normalize(x.to(device).clamp(-c, c), dim=-1).transpose(0, 1)          # layers x items x dims


def neighbors(x, k):
    """Indices of the k nearest other items for every layer: layers x items x k."""
    out = []
    for h in x:
        s = h @ h.T
        s.fill_diagonal_(-9)
        out.append(s.topk(k, dim=-1).indices.cpu())
    return torch.stack(out).numpy()


def edges(idx, order=None):
    """Neighbor lists as sparse rows, one per layer. With `order`, item i is replaced by item order[i]."""
    if order is not None:
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        idx = inv[idx[:, order]]
    layers, n, k = idx.shape
    cols = (np.arange(n)[None, :, None] * n + np.sort(idx, -1)).reshape(-1)
    return sp.csr_matrix((np.full(cols.size, 1 / (n * k) ** .5, dtype=np.float32), cols, np.arange(layers + 1) * n * k), shape=(layers, n * n))


def overlap(a, b):
    """Mean fraction of shared neighbors for every pair of layers."""
    return (a @ b.T).toarray()


def gram(x, unbiased=False):
    """Centered Gram matrices, flattened and scaled so that a dot product is linear CKA."""
    g = x @ x.transpose(-1, -2)
    n = g.shape[-1]
    if unbiased:
        g.diagonal(dim1=-2, dim2=-1).zero_()
        r = g.sum(-1, keepdim=True) / (n - 2)
        g = g - r - r.transpose(-1, -2) + g.sum((-1, -2), keepdim=True) / ((n - 1) * (n - 2))
        g.diagonal(dim1=-2, dim2=-1).zero_()
    else:
        g = g - g.mean(-1, keepdim=True) - g.mean(-2, keepdim=True) + g.mean((-1, -2), keepdim=True)
    g = g.flatten(1)
    return g / g.norm(dim=1, keepdim=True)
