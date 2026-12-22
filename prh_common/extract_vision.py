"""Class token after every block for a frozen vision transformer."""
import argparse, os, time
from pathlib import Path
import timm, torch
from safetensors.torch import save_file
from timm.data import create_transform, resolve_data_config
from .data import pairs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--out", default="features")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--subsets", nargs="+", default=["wit_1024", "wit_4096"])
    p.add_argument("--untrained", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    for name in a.models:
        d = Path(a.out) / (name + (f"--untrained{a.seed}" if a.untrained else ""))
        todo = [s for s in a.subsets if not (d / f"{s}.image.safetensors").exists()]
        if not todo:
            print("done already", name, flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        torch.manual_seed(a.seed)
        model = timm.create_model(name, pretrained=not a.untrained).to(a.device).eval()
        tf = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
        store = []
        for b in model.blocks:
            b.register_forward_hook(lambda m, i, o: store.append(o[:, 0].float().cpu()))
        for s in todo:
            ds = pairs(s).select_columns(["image"]).with_transform(lambda b: {"x": [tf(im.convert("RGB")) for im in b["image"]]})
            feats = []
            for batch in torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers):
                store.clear()
                with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
                    model.forward_features(batch["x"].to(a.device))
                feats.append(torch.stack(store, 1))
            f = d / f"{s}.image.safetensors"
            save_file({"feats": torch.cat(feats).half()}, str(f) + ".part")
            os.replace(str(f) + ".part", f)
        print(f"{name} untrained={a.untrained} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
