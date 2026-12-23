"""All comparisons on the shared setting. Each command reads cached features and writes one CSV.

scores      best layer pair for every language-vision pair, raw and against shuffled pairings, trained and untrained
core        how much of the pairwise alignment is the same content for every model in a larger set
gallery     alignment as the gallery grows, with k fixed or growing with it
rewrites    alignment after words are shuffled or removed from the captions
mapping     whether the best-aligned layers also give the best linear map
recurrence  how often an edge shared by m models also occurs in a model from a further family
common_edges  where the edges shared by all families lie, and what else explains them
swaps       the linear map fitted on true or on shuffled pairs, for trained and untrained models
"""
import argparse, itertools, random, re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np, pandas as pd, torch
from .data import captions
from .metrics import edges, gram, load, neighbors, overlap
from .panel import LANGUAGE, VISION, short

K, REF, SEED0 = 10, "vit_giant_patch14_dinov2.lvd142m", "--untrained0"
LM = {short(n): (f, s) for n, f, s in LANGUAGE}
VM = dict(VISION)


def available(root, names, file):
    return [n for n in names if (Path(root) / n / file).exists()]


def path(a, model, subset, text="full"):
    return f"{a.features}/{model}/{subset}.{'image' if model.removesuffix(SEED0) in VM else text}.safetensors"


def nearest(a, model, subset, text="full", items=None, k=K):
    x = load(path(a, model, subset, text), a.device)
    return neighbors(x if items is None else x[:, items], k)


def shuffles(n, times, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.permutation(n) for _ in range(times)]


def null_knn(T, cut, times, idx):
    """Best layer pair under shuffled pairings, for one vision model and every language model."""
    return [[s[i:j].max() for i, j in zip(cut, cut[1:])] for s in (overlap(T, edges(idx, p)) for p in shuffles(idx.shape[1], times))]


def scores(a):
    """Shuffles use the same item permutation for all layers, so the null repeats the search over layers."""
    lang = available(a.features, [*LM, *(n + SEED0 for n in LM)], "wit_1024.full.safetensors")
    vis = available(a.features, [*VM, *(n + SEED0 for n in VM)], "wit_1024.image.safetensors")
    rows = []
    for m in a.measures:
        if m == "mknn":
            idx = {n: nearest(a, n, "wit_1024") for n in (*lang, *vis)}
            cut = np.cumsum([0] + [len(idx[n]) for n in lang])
            T = edges(np.concatenate([idx[n] for n in lang]))
            obs = {v: overlap(T, edges(idx[v])) for v in vis}
            with ProcessPoolExecutor(a.jobs) as ex:
                null = dict(zip(vis, ex.map(partial(null_knn, T, cut, a.shuffles), [idx[v] for v in vis])))
        else:
            # Gram matrices are symmetric, so half of each is enough. Trained and untrained models are compared separately.
            f, obs, null, cuts = partial(gram, unbiased=m == "cka_unbiased"), {}, {}, {}
            for group in (True, False):
                L, W = ([x for x in xs if x.endswith(SEED0) == group] for xs in (lang, vis))
                if not L or not W:
                    continue
                n = load(path(a, L[0], "wit_1024")).shape[1]
                r, c = torch.triu_indices(n, n, device=a.device)
                w = torch.where(r == c, 1.0, 2 ** .5)
                parts = [f(load(path(a, x, "wit_1024"), a.device)).view(-1, n, n)[:, r, c] * w for x in L]
                cut, T = np.cumsum([0] + [len(x) for x in parts]), torch.cat(parts)
                del parts
                for v in W:
                    sq = f(load(path(a, v, "wit_1024"), a.device)).view(-1, n, n)
                    obs[v], cuts[v], null[v] = (T @ (sq[:, r, c] * w).T).cpu().numpy(), (L, cut), []
                    for p in shuffles(n, a.shuffles):
                        p = torch.as_tensor(p, device=a.device)
                        s = T @ (sq[:, p[r], p[c]] * w).T
                        null[v].append([s[i:j].max().item() for i, j in zip(cut, cut[1:])])
                    print(m, v, flush=True)
        for v in obs:
            z = np.array(null[v])
            names, cut = (lang, cut) if m == "mknn" else cuts[v]
            for t, (i, j) in enumerate(zip(cut, cut[1:])):
                o = obs[v][i:j]
                lt, lv = divmod(int(o.argmax()), o.shape[1])
                rows.append(dict(measure=m, language=names[t], vision=v, raw=o.max(), text_layer=lt, text_layers=j - i, vision_layer=lv, vision_layers=o.shape[1], last=o[-1, -1],
                                 null_mean=z[:, t].mean(), null_q95=np.quantile(z[:, t], .95), p=(1 + (z[:, t] >= o.max()).sum()) / (1 + a.shuffles)))
        print(m, len(lang), "x", len(vis), flush=True)
    d = pd.DataFrame(rows)
    d["calibrated"] = ((d.raw - d.null_q95) / (1 - d.null_q95)).clip(lower=0)      # Groeger et al. (2026)
    return d


def core(a):
    """Layers are chosen on items outside the evaluated 1,024, so the choice cannot favor alignment on them."""
    known = set(captions("wit_1024"))
    held = np.flatnonzero([t not in known for t in captions("wit_4096")])[:2048]
    lang, vis = available(a.features, LM, "wit_4096.full.safetensors"), available(a.features, VM, "wit_4096.image.safetensors")
    ref = {n: edges(nearest(a, n, "wit_4096", items=held)) for n in (*lang, *vis)}
    G, layer = {}, {}
    for n in ref:
        layer[n] = int(sum(overlap(ref[n], ref[o]).max(1) for o in (lang if n in VM else vis)).argmax())
        idx = neighbors(load(path(a, n, "wit_1024"), a.device)[layer[n]][None], K)[0]
        G[n] = np.zeros((1024, 1024), bool)
        G[n][np.arange(1024)[:, None], idx] = True
    pd.Series(layer, name="layer").to_csv(Path(a.out).with_name("core_layers.csv"), index_label="model")
    G = {n: np.flatnonzero(g) for n, g in G.items()}
    fam = lambda n: VM.get(n) or LM[n][0]
    both = {(x, y): len(np.intersect1d(G[x], G[y], assume_unique=True)) for x, y in itertools.combinations(G, 2)}
    pair = lambda x, y: both.get((x, y)) or both.get((y, x)) or 0
    rng, rows = random.Random(0), []
    for name, pool in {"Vision": vis, "Language": lang, "Mixed": lang + vis}.items():
        lf, vf = sorted({fam(n) for n in pool if n in LM}), sorted({fam(n) for n in pool if n in VM})
        for size in range(2, len(lf) + len(vf) + 1):
            for draw in range(a.draws):
                if lf and vf:                                       # split a mixed set as evenly as the families allow
                    nl = min(len(lf), max(size // 2, size - len(vf)))
                    pick = rng.sample(lf, nl) + rng.sample(vf, size - nl)
                else:
                    pick = rng.sample(lf or vf, size)
                S = [rng.choice([n for n in pool if fam(n) == q]) for q in pick]
                inter = G[S[0]]
                for n in S[1:]:
                    inter = np.intersect1d(inter, G[n], assume_unique=True)
                pairs = [pair(x, y) for x, y in itertools.combinations(S, 2)]
                cross = [pair(x, y) for x, y in itertools.combinations(S, 2) if (x in LM) != (y in LM)]
                rows.append(dict(pool=name, size=size, draw=draw, all_models=len(inter) / (K * 1024), mean_pair=np.mean(pairs) / (K * 1024), min_pair=min(pairs) / (K * 1024),
                                 mean_cross=np.mean(cross) / (K * 1024) if cross else np.nan))
    return pd.DataFrame(rows)


def gallery(a):
    lang, vis = available(a.features, LM, "wit_4096.full.safetensors"), available(a.features, VM, "wit_4096.image.safetensors")
    lang, vis = [n for n in lang if not a.language or n in a.language], [v for v in vis if (v in a.vision if a.vision else VM[v] in a.vision_families)]
    order, rows, sizes = np.random.default_rng(0).permutation(4096), [], a.sizes
    X = {m: load(path(a, m, "wit_4096"), a.device)[:, order] for m in (*lang, *vis)}
    fam = lambda n: VM.get(n) or LM[n][0]
    for n in sizes:
        ks = {"fixed": 10, "scaled": max(1, round(n / 100))}
        idx = {m: neighbors(x[:, :n], max(ks.values())) for m, x in X.items()}
        for rule, k in ks.items():
            E = {m: edges(i[..., :k]) for m, i in idx.items()}
            for x, y in itertools.combinations(E, 2):
                kind = "Language-vision" if (x in LM) != (y in LM) else "Language-language" if x in LM else "Vision-vision"
                rows.append(dict(n=n, k=k, rule=rule, a=x, b=y, kind=kind, same_family=fam(x) == fam(y), score=overlap(E[x], E[y]).max(), chance=k / (n - 1)))
        print(n, flush=True)
    return pd.DataFrame(rows)


def rewrites(a):
    from .data import rewrite
    use = ["full", "shuffled", "nouns", "no_nouns", "function"]
    texts = rewrite(captions("wit_1024"))
    keep = np.flatnonzero([all(texts[v][i].strip() for v in use) for i in range(1024)])
    lang = available(a.features, [*LM, *(n + SEED0 for n in LM)], "wit_1024.function.safetensors")
    vis, rows = available(a.features, VM, "wit_1024.image.safetensors"), []
    V = {v: nearest(a, v, "wit_1024", items=keep) for v in vis}
    E = {v: edges(i) for v, i in V.items()}
    null = [edges(V[a.reference], p) for p in shuffles(len(keep), 20)] if a.reference in V else []
    for m in lang:
        for u in use:
            T = edges(nearest(a, m, "wit_1024", u, items=keep))
            chance = np.mean([overlap(T, z).max() for z in null]) if null else np.nan
            rows += [dict(language=m, vision=v, variant=u, n=len(keep), score=overlap(T, E[v]).max(), null=chance if v == a.reference else np.nan) for v in vis]
        print(m, flush=True)
    return pd.DataFrame(rows)


def mapping(a):
    """Ridge map from each text layer to each vision layer, fitted on ~3,070 pairs and tested on the shared 1,024."""
    known = set(captions("wit_1024"))
    train = np.flatnonzero([t not in known for t in captions("wit_4096")])
    lang, vis = available(a.features, LM, "wit_4096.full.safetensors"), available(a.features, VM, "wit_4096.image.safetensors")
    lang, vis = [n for n in lang if not a.language or n in a.language], [v for v in vis if (v in a.vision if a.vision else VM[v] in a.vision_families)]
    rows = []
    for v in vis:
        Vtr, Vte = (load(path(a, v, s), a.device) for s in ("wit_4096", "wit_1024"))
        Vtr = Vtr[:, train]
        gv = edges(neighbors(Vtr[:, :1024], K))
        mu = Vtr.mean(1, keepdim=True)
        Y, Yte = Vtr - mu, torch.nn.functional.normalize(Vte - mu, dim=-1)
        for m in lang:
            Ttr, Tte = (load(path(a, m, s), a.device) for s in ("wit_4096", "wit_1024"))
            Ttr = Ttr[:, train]
            align = overlap(edges(neighbors(Ttr[:, :1024], K)), gv)
            for l in range(len(Ttr)):
                c = Ttr[l].mean(0)
                X, Z = Ttr[l] - c, Tte[l] - c
                G = X @ X.T
                lam = a.ridge * G.diagonal().mean()
                A = torch.linalg.solve(G + lam * torch.eye(len(G), device=G.device), torch.cat(list(Y), 1))
                P = (Z @ X.T @ A).view(len(Z), len(Y), -1).transpose(0, 1)
                sim = torch.nn.functional.normalize(P, dim=-1) @ Yte.transpose(1, 2)
                rank = (sim > sim.diagonal(dim1=1, dim2=2).unsqueeze(-1)).sum(-1)
                for j in range(len(Y)):
                    rows.append(dict(language=m, vision=v, text_layer=l, vision_layer=j, align=align[l, j], r1=(rank[j] < 1).float().mean().item(), r10=(rank[j] < 10).float().mean().item()))
            print(v, m, flush=True)
    return pd.DataFrame(rows)


def recurrence(a):
    """How often an edge shared by m models also occurs in a model from a further family. Unlike the shared fraction, this rate need not fall as m grows."""
    layer = pd.read_csv(a.layers, index_col="model")["layer"]
    n, G = 1024, {}
    for m, l in layer.items():
        idx = neighbors(load(path(a, m, "wit_1024"), a.device)[int(l)][None], K)[0]
        G[m] = np.zeros((n, n), bool)
        G[m][np.arange(n)[:, None], idx] = True
    fam = {m: VM.get(m) or LM[m][0] for m in G}
    side = {"language": sorted({fam[m] for m in G if m in LM}), "vision": sorted({fam[m] for m in G if m in VM})}
    of = lambda f: [m for m in G if fam[m] == f]
    rng, rows = random.Random(0), []
    for source in ("language", "vision", "mixed"):
        for target in ("language", "vision"):
            for size in range(1, 12):
                for draw in range(a.draws):
                    ft = rng.choice(side[target])
                    pool = {s: [f for f in side[s] if f != ft] for s in side}
                    if source == "mixed":                                  # as even as the families allow
                        nl = min(len(pool["language"]), max(size // 2 + (size % 2 and rng.random() < .5), size - len(pool["vision"])))
                        if size < 2 or size > len(pool["language"]) + len(pool["vision"]):
                            break
                        pick = rng.sample(pool["language"], nl) + rng.sample(pool["vision"], size - nl)
                    else:
                        if size > len(pool[source]):
                            break
                        pick = rng.sample(pool[source], size)
                    held = G[rng.choice(of(ft))]
                    common = np.logical_and.reduce([G[rng.choice(of(f))] for f in pick])
                    rows.append(dict(source=source, target=target, size=size, new_family=ft, draws=1, shared=common.sum(), kept=(common & held).sum()))
    return pd.DataFrame(rows).groupby(["source", "target", "size", "new_family"], as_index=False).sum()


def common_edges(a):
    """Where the edges shared by one model of every family lie, and whether similar wording or untrained models already explain them."""
    layer, n = pd.read_csv(a.layers, index_col="model")["layer"], 1024
    def graph(m, l, keep=slice(None)):
        idx = neighbors(load(path(a, m, "wit_1024"), a.device)[int(l)][keep][None], K)[0]
        g = np.zeros((len(idx),) * 2, bool)
        g[np.arange(len(idx))[:, None], idx] = True
        return g
    fam = {m: VM.get(m) or LM[m][0] for m in layer.index}
    draw = lambda G, rng: np.logical_and.reduce([G[rng.choice([m for m in G if fam[m] == f])] for f in sorted(set(fam.values()))])
    docs = [Counter(re.findall(r"\w\w+", c.lower())) for c in captions("wit_1024")]
    vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
    T = np.zeros((n, len(vocab)), np.float32)
    for i, d in enumerate(docs):
        for w, c in d.items():
            T[i, vocab[w]] = 1 + np.log(c)
    T *= np.log((1 + n) / (1 + (T > 0).sum(0))) + 1
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    S = T @ T.T
    np.fill_diagonal(S, -1)
    words = np.zeros((n, n), bool)
    words[np.arange(n)[:, None], np.argsort(-S, 1)[:, :K]] = True
    G = {m: graph(m, l) for m, l in layer.items()}
    U = {m: graph(m + SEED0, l) for m, l in layer.items() if (Path(a.features) / (m + SEED0) / f"wit_1024.{'image' if m in VM else 'full'}.safetensors").exists()}
    keep = []                                                               # drop captions worded much like an earlier one
    for i in range(n):
        if not keep or S[i, keep].max() < .5:
            keep.append(i)
    D = {m: graph(m, l, keep) for m, l in layer.items()}
    rng, rows = random.Random(1), []
    for _ in range(a.draws):
        e = draw(G, rng)
        per = np.sort(e.sum(1))[::-1]
        rows.append(dict(shared=e.sum() / (n * K), samples_with_edge=(per > 0).mean(), edges_in_top_5pct=per[:n // 20].sum() / e.sum(), word_neighbors=(e & words).sum() / e.sum(),
                         untrained_language=np.mean([(e & g).sum() for m, g in U.items() if m in LM]) / e.sum(), untrained_vision=np.mean([(e & g).sum() for m, g in U.items() if m in VM]) / e.sum(),
                         shared_distinct_captions=draw(D, rng).sum() / (len(keep) * K)))
    one = np.mean([(g & words).sum() / g.sum() for g in G.values()])
    return pd.DataFrame(rows).assign(word_neighbors_one_model=one, distinct_captions=len(keep))


def swaps(a):
    """What a wrong pairing can and cannot show: the same map between trained and untrained models, fitted on true or on shuffled pairs."""
    known = set(captions("wit_1024"))
    train = np.flatnonzero([t not in known for t in captions("wit_4096")])
    wrong = np.random.default_rng(0).permutation(len(train))
    unit, rows = torch.nn.functional.normalize, []
    ready = lambda m, kind: all((Path(a.features) / m / f"{s}.{kind}.safetensors").exists() for s in ("wit_1024", "wit_4096"))
    for v, vu in itertools.product(a.vision, ("", SEED0)):
        if not ready(v + vu, "image"):
            continue
        Vtr, Vte = (load(path(a, v + vu, s), a.device) for s in ("wit_4096", "wit_1024"))
        Vtr = Vtr[:, train]
        gv = edges(neighbors(Vte, K))
        mu = Vtr.mean(1, keepdim=True)
        Y, Yte = Vtr - mu, unit(Vte - mu, dim=-1)
        for m, mu_ in itertools.product(a.language, ("", SEED0)):
            if not ready(m + mu_, "full"):
                continue
            Ttr, Tte = (load(path(a, m + mu_, s), a.device) for s in ("wit_4096", "wit_1024"))
            Ttr = Ttr[:, train]
            align = overlap(edges(neighbors(Tte, K)), gv)
            for l in range(len(Ttr)):
                c = Ttr[l].mean(0)
                X, Z = Ttr[l] - c, Tte[l] - c
                Gm = X @ X.T
                lam = a.ridge * Gm.diagonal().mean()
                B = torch.cat([torch.cat(list(Y), 1), torch.cat(list(Y[:, wrong]), 1)], 1)
                P = (Z @ X.T @ torch.linalg.solve(Gm + lam * torch.eye(len(Gm)), B)).view(len(Z), 2 * len(Y), -1).transpose(0, 1)
                sim = unit(P, dim=-1) @ torch.cat([Yte, Yte]).transpose(1, 2)
                r10 = ((sim > sim.diagonal(dim1=1, dim2=2).unsqueeze(-1)).sum(-1) < 10).float().mean(-1).view(2, -1)
                for j in range(len(Y)):
                    rows.append(dict(language=m, vision=v, language_trained=not mu_, vision_trained=not vu, text_layer=l, vision_layer=j, align=align[l, j], true=r10[0, j].item(), shuffled=r10[1, j].item()))
            print(v + vu, m + mu_, flush=True)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["scores", "core", "gallery", "rewrites", "mapping", "recurrence", "common_edges", "swaps"])
    p.add_argument("--features", default="features")
    p.add_argument("--out")
    p.add_argument("--layers", default="results/core_layers.csv", help="layer of each model, as written by core")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--measures", nargs="+", default=["mknn", "cka", "cka_unbiased"])
    p.add_argument("--vision-families", nargs="+", default=["DINOv2"])
    p.add_argument("--language", nargs="*", help="restrict gallery and mapping to these models")
    p.add_argument("--vision", nargs="*", help="restrict gallery and mapping to these models")
    p.add_argument("--sizes", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--reference", default=REF)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--shuffles", type=int, default=200)
    p.add_argument("--draws", type=int, default=500)
    p.add_argument("--ridge", type=float, default=.1)
    a = p.parse_args()
    a.out = a.out or f"results/{a.what}.csv"
    if a.threads:
        torch.set_num_threads(a.threads)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        globals()[a.what](a).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
