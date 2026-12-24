"""Draw the panels of the paper from data/ (published values) and results/ (our supplementary checks).
Usage: python scripts/make_figures.py OUT_DIR [--results DIR] [--format pdf] [--panels NAME ...]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from style import *
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prh_common.panel import LANGUAGE, VISION, short
PUBLISHED = ["calibration_measure", "calibration_family", "bench_levels", "bench_size", "bench_candidates", "content_coco", "use_transfer"]
CHECKS = ["groups_shared", "groups_recur", "swap_control", "content_wit", "use_retrieval", "metric_null", "metric_trend", "bench_gallery", "multilingual"]
PANELS = PUBLISHED + CHECKS
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out", type=Path); ap.add_argument("--results", type=Path, default=ROOT / "results")
ap.add_argument("--format", default="pdf", choices=["pdf", "png", "svg"]); ap.add_argument("--panels", nargs="+", default=PANELS, choices=PANELS, metavar="NAME")
args = ap.parse_args()
OUT, PUB, RES = args.out, ROOT / "data", args.results
OUT.mkdir(parents=True, exist_ok=True)
mk = lambda m, f, e, ls="": Line2D([], [], marker=m, ls=ls, ms=5, mfc=f, mec=e, mew=.8, color=e, lw=1)


def save(fig, name):
    fig.savefig(OUT / f"{name}.{args.format}", dpi=300); plt.close(fig); print("drew", name)


def bench_levels():
    d = pd.read_csv(PUB / "published_levels.csv")
    rows = []
    for lab, kind, c in (("Untrained", "Random weights", (GRAY, GRAY_E)), ("Independent", "Unaligned vision and language", (BLUE, BLUE_E)), ("Text JEPA", "Good-view text encoder", (GREEN, GREEN_E)),
                         ("Trained jointly", "Jointly trained", (PURPLE, PURPLE_E)), ("Within vision", "Within vision", (CORAL, CORAL_E))):
        s = d[d.kind == kind]; rows.append((lab, s.low.min(), s.high.max(), c))
    fig, ax = axes(2.06, 1.52, .88, .12, .38, .10)
    for i, (lab, lo, hi, c) in enumerate(rows):
        if hi - lo > .005:
            ax.barh(i, hi - lo, .5, left=lo, facecolor=c[0], edgecolor=c[1], lw=.8)
        else:
            ax.scatter(hi, i, s=30, facecolor=c[0], edgecolor=c[1], lw=.8, zorder=3)
        ax.annotate(f"{hi:.2f}", (hi, i), xytext=(4 if hi - lo > .005 else 6, 0), textcoords="offset points", va="center", fontsize=FS - 1)
    ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], ylim=(len(rows) - .45, -.55), xlim=(0, .66), xticks=[0, .2, .4, .6])
    ax.set_xlabel("Mutual 10-NN overlap", labelpad=2); ax.grid(axis="x", color=GRID, lw=.6); ax.tick_params(axis="y", length=0)
    save(fig, "bench_levels")


def calibration(study, name, xlim, ticks):
    """Raw and calibrated correlations as published, with both values printed at the right."""
    d = pd.read_csv(PUB / "published_calibration.csv"); d = d[d.study.str.startswith(study)]; y = np.arange(len(d)); h = .36
    fig, ax = axes(2.06, 1.52, .74, .70, .38, .24); num = lambda v: f"{v:.2f}".replace("-", "−")
    for off, col, c in ((-h / 2, "raw", (BLUE, BLUE_E)), (h / 2, "calibrated", (GREEN, GREEN_E))):
        ax.barh(y + off, d[col], h, facecolor=c[0], edgecolor=c[1], lw=.7)
    for yy, a, b in zip(y, d.raw, d.calibrated):
        ax.annotate(f"{num(a)} → {num(b)}", (1, yy), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points", va="center", fontsize=FS - 1.5, annotation_clip=False)
    ax.axvline(0, color=INK, lw=.6); ax.set(xlim=xlim, xticks=ticks, xticklabels=[f"{t:g}".replace("-", "−") for t in ticks], yticks=y, yticklabels=d.label, ylim=(len(d) - .45, -.55)); ax.set_xlabel("Correlation", labelpad=2)
    ax.grid(axis="x", color=GRID, lw=.6); ax.tick_params(axis="y", length=0)
    fig.legend([Patch(facecolor=c[0], edgecolor=c[1], lw=.7) for c in ((BLUE, BLUE_E), (GREEN, GREEN_E))], ["Raw", "Calibrated"], loc="upper center", bbox_to_anchor=(.6, 1.01), ncol=2, handlelength=1, columnspacing=.8, fontsize=FS - 1)
    save(fig, name)


def calibration_measure():
    calibration("Gröger", "calibration_measure", (0, 1), [0, .5, 1])


def calibration_family():
    calibration("Shi", "calibration_family", (-1, 1), [-1, 0, 1])


def bench_candidates():
    """Overlap as the gallery grows, for ten neighbors and for a neighborhood of 1% (Koepke et al., 2026)."""
    d = pd.read_csv(PUB / "published_candidates.csv")
    fig, ax = axes(2.06, 1.52, .42, .16, .38, .24)
    ax.set_xscale("log"); ax.grid(color=GRID, lw=.6)
    for name, c, k in (("WIT", (BLUE, BLUE_E), "o"), ("LAION", (GREEN, GREEN_E), "s")):
        t = d[d.collection == name]
        ax.plot(t.candidates, t.k10, color=c[1], lw=1, marker=k, ms=4.5, mfc=c[0], mec=c[1], mew=.8)
        ax.plot(t.candidates, t.k_1_percent, color=c[1], lw=1, ls=(0, (3, 2)), marker=k, ms=4.5, mfc="white", mec=c[1], mew=.8)
    ax.set_xticks([1e3, 1e5, 1e7], ["1K", "100K", "10M"]); ax.minorticks_off(); ax.set(ylim=(0, .17), yticks=[0, .05, .1, .15]); ax.set_xlabel("Gallery size", labelpad=2)
    fig.legend([mk("o", BLUE, BLUE_E), mk("s", GREEN, GREEN_E)], ["WIT", "LAION"], loc="upper center", bbox_to_anchor=(.54, 1.01), ncol=2, columnspacing=.8, handletextpad=.1, fontsize=FS - 1)
    save(fig, "bench_candidates")


def bench_size():
    t = pd.read_csv(PUB / "published_overlap_by_model.csv").rename(columns={"total_B": "nominal_B", "active_B": "active"}); t["moe"] = t["sparse"].astype(bool)
    v = t.dinov2_B; rho = lambda a, b: a.rank().corr(b.rank())
    fig, ax = axes(2.06, 1.52, .42, .16, .38, .10)
    ax.set_xscale("log"); ax.grid(color=GRID, lw=.6)
    for _, r in t[t.moe].iterrows():
        ax.plot([r.active, r.nominal_B], [r.dinov2_B] * 2, color=PURPLE_E, lw=.7, ls=(0, (3, 2)), zorder=2)
    ax.scatter(t.nominal_B[~t.moe], v[~t.moe], s=20, facecolor=BLUE, edgecolor=BLUE_E, lw=.8, zorder=4)
    ax.scatter(t.nominal_B[t.moe], v[t.moe], s=18, marker="D", facecolor="white", edgecolor=PURPLE_E, lw=.8, zorder=3)
    ax.scatter(t.active[t.moe], v[t.moe], s=18, marker="D", facecolor=PURPLE, edgecolor=PURPLE_E, lw=.8, zorder=5)
    ax.set(xlim=(.36, 420), ylim=(.06, .21), yticks=[.06, .1, .14, .18]); ax.set_xticks([1, 10, 100], ["1", "10", "100"]); ax.minorticks_off()
    ax.set_xlabel("Parameters (billions)", labelpad=2)
    print("rho total", rho(t.nominal_B, v), "active", rho(t.active, v), "dense", rho(t.nominal_B[~t.moe], v[~t.moe]))
    ax.legend([mk("o", BLUE, BLUE_E), mk("D", PURPLE, PURPLE_E), mk("D", "white", PURPLE_E)], ["Dense", "Sparse, active size", "Sparse, total size"],
              loc="upper left", fontsize=FS - 1.5, labelspacing=.12, handletextpad=.1, borderaxespad=0)
    save(fig, "bench_size")


NAMES = {"mknn": "Mutual 10-NN", "cka": "CKA", "cka_unbiased": "Debiased CKA"}
SEED0 = "--untrained0"


def panel_info():
    return {short(n): (f, z) for n, f, z in LANGUAGE}, dict(VISION)


def metric_null():
    """Mean best-layer score for shuffled pairs, untrained pairs, and trained pairs."""
    d = pd.read_csv(RES / "scores.csv"); lt, vt = d.language.str.endswith(SEED0), d.vision.str.endswith(SEED0)
    base = d[lt].language.str.removesuffix(SEED0).unique()
    tr = d[~lt & ~vt & d.language.isin(base)]
    fig, ax = axes(2.06, 1.52, .46, .04, .38, .24)
    for i, m in enumerate(NAMES):
        for j, (v, c) in enumerate(((tr[tr.measure == m].null_mean, (GRAY, GRAY_E)), (d[lt & vt & (d.measure == m)].raw, (CORAL, CORAL_E)), (tr[tr.measure == m].raw, (BLUE, BLUE_E)))):
            x = i + (j - 1) * .27
            ax.bar(x, v.mean(), .27, facecolor=c[0], edgecolor=c[1], lw=.7)
            ax.vlines(x, v.quantile(.1), v.quantile(.9), color=c[1], lw=1)
            print("metric_null", m, ("shuffled", "untrained", "trained")[j], len(v), round(v.mean(), 4))
    ax.set(xticks=range(3), xticklabels=["10-NN", "CKA", "Debiased\nCKA"]); ax.tick_params(axis="x", length=0); ax.set_ylabel("Raw score", labelpad=2)
    ax.grid(axis="y", color=GRID, lw=.6)
    fig.legend([Patch(facecolor=c[0], edgecolor=c[1], lw=.7) for c in ((GRAY, GRAY_E), (CORAL, CORAL_E), (BLUE, BLUE_E))], ["Shuffled", "Untrained", "Trained"],
               loc="upper center", bbox_to_anchor=(.54, 1.01), ncol=3, handlelength=.9, columnspacing=.7, fontsize=FS - 1)
    save(fig, "metric_null")


def metric_trend():
    L, V = panel_info()
    d = pd.read_csv(RES / "scores.csv"); d = d[d.language.isin(L) & d.vision.isin(V)]
    fig, ax = axes(2.06, 1.52, .46, .08, .38, .24)
    ax.set_xscale("log"); ax.grid(color=GRID, lw=.6)
    for m, c, k in (("cka", (CORAL, CORAL_E), "^"), ("mknn", (BLUE, BLUE_E), "o"), ("cka_unbiased", None, None)):
        t = d[d.measure == m].groupby("language")[["raw", "calibrated"]].mean(); size = t.index.map(lambda n: L[n][1]).to_numpy(float)
        rk = lambda z: pd.Series(np.asarray(z)).rank()
        print("metric_trend", m, "spearman size raw", round(rk(size).corr(rk(t.raw)), 3), "calibrated", round(rk(size).corr(rk(t.calibrated)), 3), "n", len(t))
        for f in sorted({v[0] for v in L.values()}):
            q = [n for n in t.index if L[n][0] == f]
            if len(q) > 2:
                z = [L[n][1] for n in q]; print("   ", f, len(q), "raw", round(rk(z).corr(rk(t.raw[q])), 2), "cal", round(rk(z).corr(rk(t.calibrated[q])), 2))
        if c is None: continue
        xs = np.digitize(size, [1.3, 2.5, 5, 10, 20]); gm = [np.exp(np.log(size[xs == i]).mean()) for i in np.unique(xs)]
        for col, fc, ls in (("raw", "white", (0, (3, 2))), ("calibrated", c[0], "-")):
            ax.plot(gm, [t[col][xs == i].mean() for i in np.unique(xs)], color=c[1], lw=.9, ls=ls, zorder=2)
            ax.scatter(size, t[col], s=15, marker=k, facecolor=fc, edgecolor=c[1], lw=.7, zorder=3)
    ax.set_xticks([1, 10], ["1", "10"]); ax.minorticks_off(); ax.set_xlabel("Parameters (billions)", labelpad=2); ax.set_ylabel("Score", labelpad=2); ax.set_ylim(0)
    fig.legend([mk("o", BLUE, BLUE_E), mk("^", CORAL, CORAL_E), mk("^", "white", CORAL_E)], ["10-NN", "CKA", "Raw CKA"], loc="upper center", bbox_to_anchor=(.54, 1.01), ncol=3, columnspacing=.5, handletextpad=0, fontsize=FS - 1)
    save(fig, "metric_trend")


def groups_shared():
    """Share of 10-NN edges common to every model of a set. The band spans simulations with one structure shared by all models."""
    d, sim = pd.read_csv(RES / "core.csv"), pd.read_csv(RES / "simulated_groups.csv").groupby("size").all_models.agg(["min", "max"])
    fig, ax = axes(3.03, 1.36, .58, .1, .38, .26)
    ax.set_yscale("log"); ax.grid(color=GRID, lw=.6)
    ax.fill_between(sim.index, sim["min"], sim["max"], color=BLUE, lw=0, alpha=.75, zorder=1)
    for name, c, k in (("Vision", (CORAL, CORAL_E), "^"), ("Language", (GREEN, GREEN_E), "s"), ("Mixed", (BLUE, BLUE_E), "o")):
        g = d[d.pool == name].groupby("size").all_models.mean()
        ax.plot(g.index, g, color=c[1], lw=1, marker=k, ms=4.5, mfc=c[0], mec=c[1], mew=.8, zorder=3); print("groups", name, g.round(4).to_dict())
    print("simulated", sim.round(4).to_dict("index"))
    ax.set_xticks(range(2, d["size"].max() + 1, 2)); ax.set_yticks([.01, .03, .1, .3], ["1%", "3%", "10%", "30%"]); ax.minorticks_off(); ax.set_ylim(.007, .75)
    ax.set_xlabel("Number of models", labelpad=2); ax.set_ylabel("Shared edges", labelpad=2)
    fig.legend([mk("^", CORAL, CORAL_E), mk("s", GREEN, GREEN_E), mk("o", BLUE, BLUE_E), Patch(facecolor=BLUE, alpha=.75, lw=0)], ["Vision", "Language", "Both", "Simulated"], loc="upper center", bbox_to_anchor=(.54, 1.01), ncol=4, columnspacing=.8, handletextpad=.2, handlelength=1.2, fontsize=FS - 1)
    save(fig, "groups_shared")


def multilingual():
    """Overlap on the same images with captions in six languages, next to English captions on WIT."""
    d = pd.read_csv(RES / "multilingual.csv"); d = d[d.model.ne("group")]
    fig, ax = axes(3.08, 1.5, .47, .02, .32, .24); ax.grid(axis="y", color=GRID, lw=.6)
    names = [("wit", "en", "English\n(WIT)")] + [("xm", c, n) for c, n in zip(("en", "es", "de", "zh", "hi", "sw"), ("English", "Spanish", "German", "Chinese", "Hindi", "Swahili"))]
    for i, (s, c, n) in enumerate(names):
        g = d[(d.dataset == s) & (d.language == c)].sort_values("overlap"); face, edge = (GRAY, GRAY_E) if s == "wit" else (BLUE, BLUE_E)
        ax.bar(i, g.overlap.mean(), width=.7, color=face, edgecolor=edge, lw=.8); print("multilingual", s, c, g.overlap.mean().round(3), g.shuffled.mean().round(3), g.set_index("model").overlap.round(3).to_dict())
        x, z = i + np.linspace(-.23, .23, len(g)), g.model.eq("bloomz-7b1").to_numpy()
        ax.plot(x[~z], g.overlap[~z], ls="", marker="o", ms=2.8, mfc="white", mec=edge, mew=.7, zorder=3)
        ax.plot(x[z], g.overlap[z], ls="", marker="D", ms=3.2, mfc=CORAL, mec=CORAL_E, mew=.7, zorder=4)
        ax.plot([i - .35, i + .35], [g.shuffled.mean()] * 2, color=INK, lw=1, ls=(0, (2, 1)), zorder=4)
    ax.set_xticks(range(len(names)), [n for *_, n in names], fontsize=FS - 2.4); ax.tick_params(axis="x", length=0); ax.set_xlim(-.5, len(names) - .5)
    ax.set_ylim(0, .2); ax.set_yticks([0, .05, .1, .15, .2], ["0", "0.05", "0.10", "0.15", "0.20"]); ax.set_ylabel("10-NN overlap", labelpad=1)
    fig.legend([mk("D", CORAL, CORAL_E), mk("o", "white", BLUE_E), Line2D([], [], color=INK, lw=1, ls=(0, (2, 1)))], ["BLOOMZ", "Other models", "Shuffled pairs"], loc="upper center", bbox_to_anchor=(.55, 1.01), ncol=3, columnspacing=.9, handletextpad=.3, handlelength=1.4, fontsize=FS - 1)
    save(fig, "multilingual")


def groups_recur():
    """How often an edge shared by several families also occurs in a model of a further family."""
    d = pd.read_csv(RES / "recurrence.csv").groupby(["source", "target", "size"])[["shared", "kept"]].sum(); d["rate"] = d.kept / d.shared
    sim = pd.read_csv(RES / "simulated_recurrence.csv")
    fig, ax = axes(3.03, 1.36, .58, .1, .38, .26); ax.grid(color=GRID, lw=.6)
    for (a, b), c, k in ((("vision", "vision"), (CORAL, CORAL_E), "^"), (("language", "language"), (GREEN, GREEN_E), "s"), (("language", "vision"), (BLUE, BLUE_E), "o")):
        g = d.loc[(a, b)].rate; print("recurrence", a, "->", b, g.round(3).to_dict())
        ax.plot(g.index, 100 * g, color=c[1], lw=1, marker=k, ms=4.5, mfc=c[0], mec=c[1], mew=.8, zorder=3)
        z = sim[(sim.source == a) & (sim.target == b)].groupby("size").rate.agg(["min", "max"]); print("  simulated", z.round(3).to_dict("index"))
        ax.fill_between(z.index, 100 * z["min"], 100 * z["max"], color=c[0], lw=0, alpha=.75, zorder=1)
    ax.set_xticks(range(1, 8)); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"]); ax.set_xlabel("Families that share the edge", labelpad=2); ax.set_ylabel("Recurrence", labelpad=2)
    fig.legend([mk("^", CORAL, CORAL_E), mk("s", GREEN, GREEN_E), mk("o", BLUE, BLUE_E)], ["Vision", "Language", "Language to vision"], loc="upper center", bbox_to_anchor=(.52, 1.01), ncol=3, columnspacing=.8, handletextpad=0, fontsize=FS - 1)
    save(fig, "groups_recur")


def swap_control():
    """Recall at 10 through a linear map fitted on true or on shuffled pairs, at the layers with the highest recall on true pairs."""
    d = pd.read_csv(RES / "swaps.csv"); d = d[d.vision_trained]; b = d.loc[d.groupby(["language", "vision", "language_trained"]).true.idxmax()]
    m = 100 * b.groupby("language_trained")[["true", "shuffled"]].mean(); print("swap", m.round(1).to_dict("index"), "pairs", len(b) // 2)
    bars([("Trained", m.true[True], None, None, (BLUE, BLUE_E)), ("Wrong pairs", m.shuffled[True], None, None, (GRAY, GRAY_E)), ("Untrained", m.true[False], None, None, (CORAL, CORAL_E)), ("Wrong pairs", m.shuffled[False], None, None, (GRAY, GRAY_E))],
         "swap_control", "Recall (%)", (0, 1.3 * m.true[True]), "{:.0f}", 1.36, .82, 1.53)


def bench_gallery():
    d = pd.read_csv(RES / "gallery.csv"); d = d[~d.same_family]
    fig, ax = axes(2.06, 1.52, .42, .16, .38, .24)
    ax.set_xscale("log", base=2); ax.grid(color=GRID, lw=.6)
    for kind, c, k in (("Vision-vision", (CORAL, CORAL_E), "^"), ("Language-language", (GREEN, GREEN_E), "s"), ("Language-vision", (BLUE, BLUE_E), "o")):
        for rule, ls in (("fixed", "-"), ("scaled", (0, (3, 2)))):
            g = d[(d.kind == kind) & (d.rule == rule)].groupby("n").score.mean()
            if len(g):
                ax.plot(g.index, g, color=c[1], lw=1, ls=ls, marker=k, ms=4.5, mfc=c[0] if rule == "fixed" else "white", mec=c[1], mew=.8); print("gallery", kind, rule, g.round(4).to_dict())
    ax.set_xticks([256, 1024, 4096], ["256", "1,024", "4,096"]); ax.minorticks_off(); ax.set_ylim(0); ax.set_xlabel("Gallery size", labelpad=2)
    fig.legend([mk("^", CORAL, CORAL_E), mk("s", GREEN, GREEN_E), mk("o", BLUE, BLUE_E)], ["Vision", "Language", "Both"], loc="upper center", bbox_to_anchor=(.54, 1.01), ncol=3, columnspacing=.5, handletextpad=0, fontsize=FS - 1)
    save(fig, "bench_gallery")


def bars(rows, name, xlabel, xlim, fmt, height=1.08, left=.74, width=1.49):
    """Short horizontal bars with the value printed at the end. Rows: label, value, low, high, colors."""
    fig, ax = axes(width, height, left, .05, .34, .04)
    for i, (lab, v, lo, hi, c) in enumerate(rows):
        ax.barh(i, v, .62, facecolor=c[0], edgecolor=c[1], lw=.7)
        if hi is not None: ax.hlines(i, lo, hi, color=c[1], lw=1)
        ax.annotate(fmt(v) if callable(fmt) else fmt.format(v), (max(v, hi or 0), i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=FS - 1)
    ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], ylim=(len(rows) - .5, -.5), xlim=xlim)
    ax.set_xlabel(xlabel, labelpad=2); ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=.6)
    save(fig, name)


def content_coco():
    """Contribution of each word class to the overlap on COCO (Kutlu, 2026b)."""
    d = pd.read_csv(PUB / "published_content.csv")
    bars([(r.label, r.contribution, None, None, (BLUE, BLUE_E) if r.label == "Object nouns" else (GRAY, GRAY_E)) for r in d.itertuples()], "content_coco", "Overlap", (0, .068), "{:.3f}", 1.22, .86, 3.03)


def content_wit():
    """Share of the overlap above chance that survives when captions are rewritten."""
    d = pd.read_csv(RES / "rewrites.csv"); V = dict(VISION); d = d[d.vision.map(V).eq("DINOv2") & ~d.language.str.endswith(SEED0)]
    per = d.groupby(["language", "variant"]).score.mean().unstack() - d.null.mean(); m = 100 * per.mean() / per["full"].mean(); print("kept", len(per), m.round(1).to_dict())
    rows = [("Original", "full"), ("Nouns only", "nouns"), ("Shuffled", "shuffled"), ("No nouns", "no_nouns"), ("Function", "function")]
    bars([(lab, m[k], None, None, (BLUE, BLUE_E) if k == "nouns" else (GRAY, GRAY_E)) for lab, k in rows], "content_wit", "Share kept (%)", (0, 130), "{:.0f}", 1.36, .74, 1.53)


def use_transfer():
    """Median transfer accuracy over 132 model pairs in percent (Cheng et al., 2026, Table 3). Layers chosen by CKA or mutual k-NN give 26.6 to 28.4, drawn at the midpoint."""
    bars([("Same model", 56.5, None, None, (GRAY, GRAY_E)), ("Best layer", 40.3, None, None, (BLUE, BLUE_E)), ("Fixed depth", 35.6, None, None, (GRAY, GRAY_E)), ("Most aligned", 27.5, None, None, (CORAL, CORAL_E))],
         "use_transfer", "Success (%)", (0, 92), {56.5: "57", 40.3: "40", 35.6: "36", 27.5: "27\u201328"}.get, 1.36, .82, 1.53)


def use_retrieval():
    """Recall at 10 through a fitted linear map, for the last layers, the layers with most overlap, and the best layers."""
    d = pd.read_csv(RES / "mapping.csv"); rows = []
    for (m, v), g in d.groupby(["language", "vision"]):
        a, b, e = g.loc[g["align"].idxmax()], g.loc[g.r10.idxmax()], g.loc[g.text_layer.eq(g.text_layer.max()) & g.vision_layer.eq(g.vision_layer.max())].iloc[0]
        rows.append(dict(language=m, vision=v, aligned=a.r10, best=b.r10, last=e.r10, rho=g["align"].rank().corr(g.r10.rank()), text_a=a.text_layer, text_b=b.text_layer, vis_a=a.vision_layer, vis_b=b.vision_layer))
    r = pd.DataFrame(rows); r.to_csv(RES / "layers_summary.csv", index=False); print(r[["aligned", "best", "last", "rho"]].agg(["mean", "min", "max"]).round(4).to_string())
    q = lambda k: (100 * r[k].mean(), 100 * r[k].quantile(.1), 100 * r[k].quantile(.9))
    bars([("Last layer", *q("last"), (GRAY, GRAY_E)), ("Best layer", *q("best"), (BLUE, BLUE_E)), ("Most aligned", *q("aligned"), (CORAL, CORAL_E))], "use_retrieval", "Recall (%)", (0, 130 * r.best.quantile(.9)), "{:.0f}", 1.36, .82, 1.53)


for name in args.panels:
    globals()[name]()
