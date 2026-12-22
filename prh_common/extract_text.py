"""Mean-pooled hidden states of every layer for a frozen language model. Finished files are never recomputed."""
import argparse, os, time
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from .data import VARIANTS, captions, rewrite
from .panel import short


def load(name, device, dtype, untrained, seed):
    if untrained:
        torch.manual_seed(seed)
        cfg = AutoConfig.from_pretrained(name)
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto" if device == "cuda" else None)
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    tok.padding_side = "left"
    return (model if hasattr(model, "hf_device_map") else model.to(device)).eval(), tok


@torch.inference_mode()
def features(model, tok, texts, device, budget):
    """Average each layer over real tokens. Captions are batched by length to avoid useless padding."""
    enc = [tok(t)["input_ids"] or [tok.eos_token_id] for t in texts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out, i = None, 0
    while i < len(order):
        n = 1
        while i + n < len(order) and (n + 1) * len(enc[order[i + n]]) <= budget:
            n += 1
        idx = order[i:i + n]
        batch = tok.pad({"input_ids": [enc[j] for j in idx]}, return_tensors="pt").to(device)
        hs = model.model if hasattr(model, "model") else model.transformer
        hidden = hs(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = torch.stack([((h.float() * mask.to(h.device)).sum(1) / mask.to(h.device).sum(1)).cpu() for h in hidden], 1)
        if out is None:
            out = torch.empty(len(texts), *pooled.shape[1:])
        out[idx] = pooled
        i += n
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--out", default="features")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--budget", type=int, default=16384, help="tokens per batch")
    p.add_argument("--jobs", nargs="+", default=["wit_1024:all", "wit_4096:full"], help="subset:variant, or subset:all")
    p.add_argument("--untrained", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    texts = {}
    for job in a.jobs:
        subset, v = job.split(":")
        t = captions(subset)
        texts.update({(subset, k): x for k, x in rewrite(t).items()} if v == "all" else {(subset, "full"): t})
    for name in a.models:
        d = Path(a.out) / (short(name) + (f"--untrained{a.seed}" if a.untrained else ""))
        todo = [k for k in texts if not (d / f"{k[0]}.{k[1]}.safetensors").exists()]
        if not todo:
            print("done already", name, flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        model, tok = load(name, a.device, torch.bfloat16, a.untrained, a.seed)
        t1 = time.time()
        for k in todo:
            f = d / f"{k[0]}.{k[1]}.safetensors"
            save_file({"feats": features(model, tok, texts[k], a.device, a.budget).half()}, str(f) + ".part")
            os.replace(str(f) + ".part", f)
        print(f"{name} untrained={a.untrained} load {t1 - t0:.0f}s extract {time.time() - t1:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
