"""How many neighbors should a group of models share if all of them encode one common structure and differ only by noise?

Every model is a similarity matrix with three parts: one common to all models, one common to its modality, and one of its own.
The weights are set so that pairs of simulated models overlap as much as the observed pairs do. No weight is fitted to larger groups,
so the observed groups can be compared with the simulated ones. The last column of the summary drops the common part and gives each
vision-language pair a part of its own; the similarities of a model can then share at most 1/sqrt(7 * 5) of their variance with each partner.
"""
import argparse, random
from pathlib import Path
import numpy as np, pandas as pd, torch

N, K, L, V = 1024, 10, 7, 5
KINDS = [("normal", 8), ("normal", 32), ("normal", 128), ("decaying", 256), ("clustered", 200)]


def kernel(kind, d, gen):
    """Standardized cosine similarities of random points: isotropic, with a decaying spectrum, or in d clusters."""
    z = torch.randn(N, d if kind != "clustered" else 64, generator=gen)
    if kind == "decaying":
        z = z * torch.arange(1, d + 1).float().pow(-.5)
    if kind == "clustered":
        z = torch.randn(d, 64, generator=gen)[torch.randint(0, d, (N,), generator=gen)] + .7 * z
    z = z / z.norm(dim=1, keepdim=True)
    s = z @ z.T
    off = s[~torch.eye(N, dtype=torch.bool)]
    return (s - off.mean()) / off.std()


def graph(s):
    s = s.clone().fill_diagonal_(-1e9)
    g = torch.zeros(N, N, dtype=torch.bool)
    g[torch.arange(N)[:, None], s.topk(K).indices] = True
    return g.numpy()


def pair(kind, d, share, gen, times=6):
    """Mean overlap of two models whose similarities have the fraction `share` of their variance in common."""
    out = []
    for _ in range(times):
        c, a, b = (kernel(kind, d, gen) for _ in range(3))
        out.append((graph(share ** .5 * c + (1 - share) ** .5 * a) & graph(share ** .5 * c + (1 - share) ** .5 * b)).sum() / (N * K))
    return float(np.mean(out))


def share_for(kind, d, target):
    lo, hi = 0., 1.
    for _ in range(9):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pair(kind, d, mid, torch.Generator().manual_seed(int(mid * 1e6))) < target else (lo, mid)
    return (lo + hi) / 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", default="results/core.csv", help="observed overlaps, as written by analyze core")
    p.add_argument("--out", default="results")
    p.add_argument("--runs", type=int, default=12)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    c = pd.read_csv(a.core)
    seen = dict(ll=c[c.pool == "Language"].mean_pair.mean(), vv=c[c.pool == "Vision"].mean_pair.mean(), lv=c[c.pool == "Mixed"].mean_cross.mean())
    print("observed pairs", {k: round(v, 4) for k, v in seen.items()}, flush=True)
    shared, recur, info = [], [], []
    for kind, d in KINDS:
        s = {k: share_for(kind, d, v) for k, v in seen.items()}
        info.append(dict(kind=kind, d=d, **s, own_pair=pair(kind, d, (L * V) ** -.5, torch.Generator().manual_seed(5))))
        for run in range(a.runs):
            g, rng = torch.Generator().manual_seed(1000 + run), random.Random(run)
            common, lang, vis = (kernel(kind, d, g) for _ in range(3))
            model = lambda r, own: graph(s["lv"] ** .5 * common + max(r - s["lv"], 0) ** .5 * own + (1 - r) ** .5 * kernel(kind, d, g))
            ls, vs = [model(s["ll"], lang) for _ in range(L)], [model(s["vv"], vis) for _ in range(V)]
            for size in range(2, L + V + 1):
                nl = min(L, max(size // 2, size - V))
                for _ in range(20):
                    shared.append(dict(kind=kind, d=d, run=run, size=size, all_models=np.logical_and.reduce(rng.sample(ls, nl) + rng.sample(vs, size - nl)).sum() / (N * K)))
            for source, target, pool, new in (("language", "language", ls, None), ("vision", "vision", vs, None), ("language", "vision", ls, vs)):
                for size in range(1, len(pool) + bool(new)):
                    for _ in range(20):
                        q = rng.sample(pool, size) + [rng.choice(new)] if new else rng.sample(pool, size + 1)
                        e = np.logical_and.reduce(q[:size])
                        recur.append(dict(kind=kind, d=d, run=run, source=source, target=target, size=size, shared=e.sum(), kept=(e & q[size]).sum()))
        print(info[-1], flush=True)
    out = Path(a.out)
    pd.DataFrame(info).round(4).to_csv(out / "simulated_shares.csv", index=False)
    runs = pd.DataFrame(shared).groupby(["kind", "d", "size", "run"], as_index=False).all_models.mean()
    runs.round(5).to_csv(out / "simulated_groups_runs.csv", index=False)
    runs.groupby(["kind", "d", "size"], as_index=False).all_models.agg(all_models="mean", sd_runs="std").round(5).to_csv(out / "simulated_groups.csv", index=False)
    q = pd.DataFrame(recur).groupby(["kind", "d", "source", "target", "size", "run"], as_index=False)[["shared", "kept"]].sum()
    q.assign(rate=(q.kept / q.shared).round(4)).to_csv(out / "simulated_recurrence_runs.csv", index=False)
    r = pd.DataFrame(recur).groupby(["kind", "d", "source", "target", "size"], as_index=False)[["shared", "kept"]].sum()
    r.assign(rate=(r.kept / r.shared).round(4)).to_csv(out / "simulated_recurrence.csv", index=False)


if __name__ == "__main__":
    main()
