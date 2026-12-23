"""Build README.md from data/papers.tsv and data/meta.json. Edit the table, not the README."""
import csv, json, re
from collections import OrderedDict
from pathlib import Path

R = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(R / "data/papers.tsv", encoding="utf-8"), delimiter="\t"))
meta = json.load(open(R / "data/meta.json", encoding="utf-8"))
INTRO = {
    "The hypothesis and its revisions": "The hypothesis makes two claims: models are becoming more alike, and they are approaching a model of reality. These papers state, test, or narrow these claims.",
    "Earlier evidence": "Word embeddings, vision models, and language models showed shared representational structure before 2024.",
    "Shared representational structure (RQ1)": "Models can share features, relations among samples, or distances. Alignment between every pair of models does not show that the whole group shares the same representational structure.",
    "Representational convergence: evidence and factors (RQ2)": "Evidence for convergence depends on the similarity measure, the models, and the data that are compared.",
    "Representational convergence: explanations (RQ2)": "Shared data, shared tasks, capacity, and training dynamics can each lead to alignment, under different assumptions.",
    "Representational convergence: other domains (RQ2)": "Life events, chess, brains, materials, medicine, and astronomy offer independent tests of the hypothesis.",
    "Interpretations of convergence (RQ3)": "Shared representational structure may come from the underlying reality, from human experience, from language, or from the environment and goals of the learner.",
    "Applications": "Shared representational structure can be used to match samples across models and to transfer interventions.",
    "Related surveys": "Reviews of representational alignment and similarity measures.",
    "Datasets": "Image and caption sources for the shared benchmark and for our checks.",
}
slug = lambda s: re.sub(r"[^a-z0-9 -]", "", s.lower()).replace(" ", "-")
esc = lambda s: s.replace("|", "\\|")


def badge(url, label):
    m = re.match(r"https://github\.com/([\w.-]+)/([\w.-]+)/?$", url)
    if m:
        return f'<a href="{url}"><img alt="{label}" src="https://img.shields.io/github/stars/{m[1]}/{m[2]}?style=flat-square&logo=github&label={label.lower()}&color=5B7FA3"></a>'
    return f'<a href="{url}"><img alt="{label}" src="https://img.shields.io/badge/{label.lower()}-link-5B7FA3?style=flat-square"></a>'


def entry(r):
    m = meta[r["key"]]
    links = " ".join(badge(r[c], l) for c, l in (("code", "Code"), ("project", "Page")) if r[c])
    return f'| **[{esc(m["title"])}]({m["url"]})**<br><sub>{esc(m["authors"])} · {esc(m["venue"])}</sub> | {esc(r["summary"])} | {links} |'


sections = OrderedDict()
for r in rows:
    sections.setdefault(r["section"], []).append(r)
toc, body = [], []
for i, (name, rs) in enumerate(sections.items(), 1):
    toc.append(f"| [{name}](#{slug(name)}) | {INTRO[name]} | {len(rs)} |")
    body += [f"### {name}", "", INTRO[name], "", "| Paper | In one sentence | Links |", "|:--|:--|:--|", *map(entry, rs), "", '<div align="right"><a href="#contents">Back to contents</a></div>', ""]
k = json.load(open(R / "results/summary.json"))
f2, pct, pc1 = "{:.2f}".format, "{:.0%}".format, "{:.1%}".format
bench = (R / "scripts/benchmark.template.md").read_text(encoding="utf-8").strip().format(
    **{r["key"]: meta[r["key"]]["url"] for r in rows}, n_language=k["n_language"], n_vision=k["n_vision"],
    cka_shuffled=f2(k["cka"]["shuffled"]), cka_trained=f2(k["cka"]["trained"]), mknn_shuffled=f2(k["mknn"]["shuffled"]), mknn_untrained=f2(k["mknn"]["untrained"]),
    cka_raw=f2(k["cka"]["size_raw"]), cka_cal=f2(k["cka"]["size_calibrated"]), mknn_cal=f2(k["mknn"]["size_calibrated"]), n_big=k["mknn"]["n_from_7b"], mknn_big="ρ = " + f2(k["mknn"]["size_raw_from_7b"]),
    pair=pc1(k["core"]["pair"]), all=pc1(k["core"]["all"]), size=k["core"]["size"], sim_low=pc1(k["groups"]["sim_low"]), sim_high=pc1(k["groups"]["sim_high"]), **{x: pct(k["groups"][x]) for x in ("one", "many", "cross_one", "cross_many")},
    swap_trained=pct(k["swaps"]["trained"]), swap_untrained=pct(k["swaps"]["untrained"]), swap_wrong=pct(k["swaps"]["trained_wrong"]), **{x: pct(v) for x, v in k["rewrites"].items()},
    **{x: f2(v) for x, v in k["gallery"].items()}, aligned=pct(k["layers"]["aligned"]), best=pct(k["layers"]["best"]),
    **{"ml_" + x: (pc1 if x.endswith("all") else f2)(v) for x, v in k["multilingual"].items()})
page = (R / "scripts/README.template.md").read_text(encoding="utf-8")
out = page.replace("{{N}}", str(len(rows))).replace("{{NCODE}}", str(sum(bool(r["code"]) for r in rows))).replace("{{TOC}}", "\n".join(toc)).replace("{{PAPERS}}", "\n".join(body)).replace("{{BENCHMARK}}", bench)
(R / "README.md").write_text(out, encoding="utf-8")
print(len(rows), "papers in", len(sections), "sections")
