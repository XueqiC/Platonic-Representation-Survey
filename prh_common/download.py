"""Download the WIT image-caption pairs and the model weights once, before any GPU is used."""
import argparse
from huggingface_hub import HfApi, snapshot_download
from .panel import LANGUAGE, VISION


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["data", "vision", "language"])
    p.add_argument("--max-size", type=float, default=99)
    a = p.parse_args()
    if a.what == "data":
        for rev in ("wit_1024", "wit_4096"):
            print(rev, snapshot_download("minhuh/prh", repo_type="dataset", revision=rev), flush=True)
    elif a.what == "vision":
        import timm
        for name, _ in VISION:
            cfg = timm.get_pretrained_cfg(name)
            snapshot_download(cfg.hf_hub_id if "/" in cfg.hf_hub_id else f"timm/{name}", allow_patterns=["*.json", "*.safetensors"])
            print("ok", name, flush=True)
    else:
        api = HfApi()
        for name, _, size in sorted(LANGUAGE, key=lambda x: x[2]):
            if size > a.max_size:
                continue
            files = api.list_repo_files(name)
            weights = "*.safetensors" if any(f.endswith(".safetensors") for f in files) else "pytorch_model*.bin"
            snapshot_download(name, allow_patterns=["*.json", "*.model", "*.txt", weights], ignore_patterns=["*consolidated*"])
            print("ok", name, weights, flush=True)


if __name__ == "__main__":
    main()
