"""One further check on a second dataset: Crossmodal-3600 (Thapliyal et al., 2022), whose images have human captions in 36 languages.

extract   hidden states of the captions in each language and class tokens of the images
analyze   overlap, shared edges, and recurrence for one model per family, on this dataset and on WIT-1024

Annotators wrote the captions separately in each language, so the captions of an image are not translations of each other.
"""
import argparse, itertools, json, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from safetensors.torch import save_file
from .metrics import edges, load, neighbors, overlap

LANGUAGES = ["en", "es", "de", "zh", "hi", "sw"]
TEXT = {"bigscience/bloomz-7b1": "BLOOMZ", "openlm-research/open_llama_7b": "OpenLLaMA", "huggyllama/llama-7b": "LLaMA", "Qwen/Qwen2.5-7B": "Qwen2.5",
        "allenai/OLMo-2-1124-7B": "OLMo-2", "mistralai/Mistral-7B-v0.1": "Mistral", "NousResearch/Meta-Llama-3-8B": "Llama-3"}
IMAGE = {"vit_base_patch16_224.augreg_in21k": "ImageNet-21K", "vit_base_patch16_224.mae": "MAE", "vit_base_patch14_dinov2.lvd142m": "DINOv2",
         "vit_base_patch16_clip_224.laion2b": "CLIP", "vit_base_patch16_clip_224.laion2b_ft_in12k": "CLIP-FT"}
K, N = 10, 1024
short = lambda n: n.split("/")[-1]


def rows(root):
    """2,048 random images: the first 1,024 are evaluated, and the others are used only to choose layers."""
    r = [json.loads(l) for l in open(Path(root) / "captions.jsonl", encoding="utf-8")]
    r.sort(key=lambda x: x["image/key"])
    return [r[i] for i in np.random.default_rng(0).permutation(len(r))[:2 * N]]


def save(f, x):
    f.parent.mkdir(parents=True, exist_ok=True)
    save_file({"feats": x.half().contiguous()}, str(f) + ".part")
    os.replace(str(f) + ".part", f)


@torch.inference_mode()
def extract(a):
    from .extract_text import features, load as load_text
    torch.set_num_threads(a.threads)
    R, out = rows(a.data), Path(a.features)
    import timm
    from timm.data import create_transform, resolve_data_config
    for name in IMAGE:
        f = out / name / "xm_2048.image.safetensors"
        if f.exists():
            continue
        m = timm.create_model(name, pretrained=True).eval()
        tf, store, feats = create_transform(**resolve_data_config(m.pretrained_cfg, model=m)), [], []
        for b in m.blocks:
            b.register_forward_hook(lambda m, i, o: store.append(o[:, 0].float()))
        for i in range(0, len(R), 32):
            store.clear()
            m.forward_features(torch.stack([tf(Image.open(Path(a.images) / f"{r['image/key']}.jpg").convert("RGB")) for r in R[i:i + 32]]))
            feats.append(torch.stack(store, 1))
        save(f, torch.cat(feats))
        print("done", name, flush=True)
    for name in a.models or TEXT:
        todo = [l for l in LANGUAGES if not (out / short(name) / f"xm_2048.{l}.safetensors").exists()]
        if not todo:
            continue
        t0 = time.time()
        m, tok = load_text(name, "cpu", torch.bfloat16, False, 0)
        for l in todo:
            save(out / short(name) / f"xm_2048.{l}.safetensors", features(m, tok, [r[l]["caption"][0] for r in R], "cpu", a.budget))
            print("done", name, l, f"{time.time() - t0:.0f}s", flush=True)
        del m


def graphs(a, dataset, lang):
    """10-NN edges of every layer on the evaluated items (E) and on the items that choose the layers (H)."""
    E, H = {}, {}
    for n in [*map(short, TEXT), *IMAGE]:
        side = "image" if n in IMAGE else None
        if dataset == "wit":
            x = load(f"{a.features}/{n}/wit_1024.{side or 'full'}.safetensors")
            y = load(f"{a.features}/{n}/wit_4096.{side or 'full'}.safetensors")[:, a.held]
        else:
            z = load(f"{a.features}/{n}/xm_2048.{side or lang}.safetensors")
            x, y = z[:, :N], z[:, N:]
        E[n], H[n] = neighbors(x, K), edges(neighbors(y, K))
    return E, H


def analyze(a):
    from .data import captions
    known = set(captions("wit_1024"))
    a.held = np.flatnonzero([t not in known for t in captions("wit_4096")])[:N]
    text, image = [short(n) for n in TEXT], list(IMAGE)
    summary, rec, best = [], [], {}
    rng = np.random.default_rng(0)
    perms = [rng.permutation(N) for _ in range(a.shuffles)]
    for dataset, lang in [("wit", "en")] + [("xm", l) for l in LANGUAGES]:
        E, H = graphs(a, dataset, lang)
        S = {n: edges(x) for n, x in E.items()}
        layer = {n: int(sum(overlap(H[n], H[o]).max(1) for o in (text if n in image else image)).argmax()) for n in E}
        G = {n: np.zeros((N, N), bool) for n in E}
        for n in E:
            G[n][np.arange(N)[:, None], E[n][layer[n]]] = True
        best[dataset, lang] = {n: G[n] for n in text}
        top = {(t, v): overlap(S[t], S[v]).max() for t in text for v in image}
        null = {t: np.mean([[overlap(S[t], edges(E[v], p)).max() for v in image] for p in perms]) for t in text}
        frac = lambda s: np.logical_and.reduce([G[n] for n in s]).sum() / (K * N)
        mean = lambda pairs: float(np.mean([frac(p) for p in pairs]))
        for t in text:
            summary.append(dict(dataset=dataset, language=lang, model=t, layer=layer[t], overlap=np.mean([top[t, v] for v in image]), shuffled=null[t],
                                chosen=mean([(t, v) for v in image]), english=frac_between(best[dataset, "en"][t], G[t])))
        summary.append(dict(dataset=dataset, language=lang, model="group", overlap=np.mean(list(top.values())), shuffled=np.mean(list(null.values())),
                            chosen=mean(itertools.product(text, image)), within_language=mean(itertools.combinations(text, 2)),
                            within_vision=mean(itertools.combinations(image, 2)), all_language=frac(text), all_twelve=frac(text + image)))
        for target, pool in (("language", text), ("vision", image)):
            for new in pool:
                src = [t for t in text if t != new]
                for size in range(1, len(src) + 1):
                    c = [np.logical_and.reduce([G[n] for n in s]) for s in itertools.combinations(src, size)]
                    rec.append(dict(dataset=dataset, language=lang, target=target, size=size, new=new, shared=sum(x.sum() for x in c), kept=sum((x & G[new]).sum() for x in c)))
    out = Path(a.out)
    pd.DataFrame(summary).round(5).to_csv(out / "multilingual.csv", index=False)
    pd.DataFrame(rec).to_csv(out / "multilingual_recurrence.csv", index=False)


def frac_between(x, y):
    return (x & y).sum() / (K * N)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=["extract", "analyze"]); p.add_argument("--features", default="features"); p.add_argument("--out", default="results")
    p.add_argument("--data", default="data/xm3600", help="folder with captions.jsonl"); p.add_argument("--images", default="data/xm3600/images")
    p.add_argument("--models", nargs="*"); p.add_argument("--threads", type=int, default=32); p.add_argument("--budget", type=int, default=8192); p.add_argument("--shuffles", type=int, default=20)
    a = p.parse_args()
    dict(extract=extract, analyze=analyze)[a.task](a)
