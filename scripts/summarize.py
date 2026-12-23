"""Compute the numbers quoted in the README from results/*.csv and write results/summary.json."""
import json, sys
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from prh_common.panel import LANGUAGE, VISION, short

SIZE = {short(n): z for n, _, z in LANGUAGE}
DINO = {n for n, f in VISION if f == "DINOv2"}
U = "--untrained0"
rank = lambda a, b: pd.Series(list(a)).rank().corr(pd.Series(list(b)).rank())
out = {}

d = pd.read_csv(R / "results/scores.csv")
lu, vu = d.language.str.endswith(U), d.vision.str.endswith(U)
base = d[lu].language.str.removesuffix(U).unique()
for m in ("mknn", "cka", "cka_unbiased"):
    t = d[~lu & ~vu & d.measure.eq(m)]
    same, un = t[t.language.isin(base)], d[lu & vu & d.measure.eq(m)]
    g = t.groupby("language")[["raw", "calibrated"]].mean()
    z = [SIZE[n] for n in g.index]
    out[m] = dict(trained=same.raw.mean(), untrained=un.raw.mean(), shuffled=same.null_mean.mean(),
                  size_raw=rank(z, g.raw), size_calibrated=rank(z, g.calibrated))
    big = [x >= 7 for x in z]
    out[m].update(n_from_7b=sum(big), size_raw_from_7b=rank([x for x in z if x >= 7], g.raw[big]))
out["n_language"], out["n_vision"] = d[~lu].language.nunique(), d[~vu].vision.nunique()

c = pd.read_csv(R / "results/core.csv")
c = c[c.pool.eq("Mixed")].groupby("size")[["all_models", "mean_cross"]].mean()
out["core"] = dict(pair=c.all_models[2], all=c.all_models.iloc[-1], size=int(c.index[-1]), cross=c.mean_cross.iloc[-1])

r = pd.read_csv(R / "results/recurrence.csv").groupby(["source", "target", "size"])[["shared", "kept"]].sum()
r = r.kept / r.shared
sim = pd.read_csv(R / "results/simulated_groups.csv").groupby("size").all_models.agg(["min", "max"]).iloc[-1]
out["groups"] = dict(sim_low=sim["min"], sim_high=sim["max"], one=r["language", "language"].iloc[0], many=r["language", "language"].iloc[-1],
                     cross_one=r["language", "vision"].iloc[0], cross_many=r["language", "vision"].iloc[-1])

s = pd.read_csv(R / "results/swaps.csv")
s = s[s.vision_trained]
s = s.loc[s.groupby(["language", "vision", "language_trained"]).true.idxmax()].groupby("language_trained")[["true", "shuffled"]].mean()
out["swaps"] = dict(trained=s.true[True], trained_wrong=s.shuffled[True], untrained=s.true[False], untrained_wrong=s.shuffled[False])

g = pd.read_csv(R / "results/gallery.csv")
g = g[~g.same_family & g.kind.eq("Language-vision")].groupby(["rule", "n"]).score.mean()
out["gallery"] = dict(small=g["fixed"][256], large=g["fixed"][4096], low=g["scaled"].min(), high=g["scaled"].max())

w = pd.read_csv(R / "results/rewrites.csv")
w = w[w.vision.isin(DINO)]
null = w["null"].mean()
s = w[~w.language.str.endswith(U)].groupby("variant").score.mean() - null
out["rewrites"] = {k: s[k] / s["full"] for k in ("nouns", "shuffled", "no_nouns", "function")}

p, rows = pd.read_csv(R / "results/mapping.csv"), []
for _, q in p.groupby(["language", "vision"]):
    last = q[q.text_layer.eq(q.text_layer.max()) & q.vision_layer.eq(q.vision_layer.max())].iloc[0]
    rows.append(dict(aligned=q.r10[q["align"].idxmax()], best=q.r10.max(), last=last.r10))
out["layers"] = pd.DataFrame(rows).mean().to_dict()

m = pd.read_csv(R / "results/multilingual.csv")
m = m[m.model.eq("group")].set_index(["dataset", "language"])
out["multilingual"] = dict(wit=m.overlap["wit", "en"], wit_all=m.all_twelve["wit", "en"], english_all=m.all_twelve["xm", "en"],
                           **{n: m.overlap["xm", c] for n, c in (("english", "en"), ("spanish", "es"), ("hindi", "hi"), ("swahili", "sw"))})

(R / "results/summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
print(json.dumps(out, indent=1, default=float))
