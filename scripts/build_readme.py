"""Build README.md from data/papers.tsv and data/meta.json. Edit the table, not the README."""
import csv, json, re
from collections import OrderedDict
from pathlib import Path

R = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(R / "data/papers.tsv", encoding="utf-8"), delimiter="\t"))
meta = json.load(open(R / "data/meta.json", encoding="utf-8"))
INTRO = {
    "The proposal and its critics": "The hypothesis joins a direction of change to a candidate destination. These papers state it, test it, or replace it with a narrower claim.",
    "Before the hypothesis": "Similar regularities were documented in word embeddings, vision, and language before 2024.",
    "Why representations might converge": "Shared data, shared tasks, capacity, and training dynamics can each lead to alignment, under different assumptions.",
    "What structure models share": "Models can share features, nearest neighbors, or distances, and these are different kinds of alignment.",
    "When alignment increases": "A trend depends on what is counted, which models are compared, and which inputs are chosen.",
    "Evidence beyond captioned images": "Life events, chess, brains, materials, medicine, and astronomy offer other ways to ask what a model has recovered.",
    "What the shared structure represents": "The shared part may come from the world, from meaning, from language, or from the environment of the learner.",
    "What shared structure can do": "Applications test the hypothesis by asking what a second system can recover or change.",
    "Related surveys": "Reviews of representational alignment and similarity measures.",
    "Datasets behind the shared benchmark": "Image and caption sources for the shared benchmark.",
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
    pair=pc1(k["core"]["pair"]), all=pc1(k["core"]["all"]), size=k["core"]["size"], **{x: pct(v) for x, v in k["rewrites"].items()},
    **{x: f2(v) for x, v in k["gallery"].items()}, aligned=pct(k["layers"]["aligned"]), best=pct(k["layers"]["best"]))
page = (R / "scripts/README.template.md").read_text(encoding="utf-8")
out = page.replace("{{N}}", str(len(rows))).replace("{{NCODE}}", str(sum(bool(r["code"]) for r in rows))).replace("{{TOC}}", "\n".join(toc)).replace("{{PAPERS}}", "\n".join(body)).replace("{{BENCHMARK}}", bench)
(R / "README.md").write_text(out, encoding="utf-8")
print(len(rows), "papers in", len(sections), "sections")
