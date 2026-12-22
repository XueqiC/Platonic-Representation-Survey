"""The shared image-caption pairs and controlled rewrites of the captions."""
import random
from datasets import load_dataset

VARIANTS = ("full", "shuffled", "nouns", "no_nouns", "function", "proper", "common")
FUNCTION = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}


def pairs(subset="wit_1024"):
    """Huh et al. (2024) released this fixed sample. The first caption field is the one they use."""
    d = load_dataset("minhuh/prh", revision=subset, split="train")
    # Without network access, `datasets` can silently fall back to another cached revision.
    if len(d) != int(subset.split("_")[1]):
        raise RuntimeError(f"asked for {subset} but loaded {len(d)} pairs; run once with network access")
    return d


def captions(subset="wit_1024"):
    return [str(t[0]) for t in pairs(subset).select_columns(["text"])["text"]]


def rewrite(texts, seed=0):
    """Return {variant: captions}. Every rewrite keeps the image and only removes or reorders words."""
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    rng = random.Random(seed)
    out = {v: [] for v in VARIANTS}
    for text, doc in zip(texts, nlp.pipe(texts, batch_size=256)):
        toks = [t for t in doc if not t.is_space]
        words = [t.text for t in toks]
        mixed = words[:]
        rng.shuffle(mixed)
        keep = lambda f: " ".join(t.text for t in toks if f(t))
        out["full"].append(text)
        out["shuffled"].append(" ".join(mixed))
        out["nouns"].append(keep(lambda t: t.pos_ in ("NOUN", "PROPN")))
        out["no_nouns"].append(keep(lambda t: t.pos_ not in ("NOUN", "PROPN")))
        out["function"].append(keep(lambda t: t.pos_ in FUNCTION))
        out["proper"].append(keep(lambda t: t.pos_ == "PROPN"))
        out["common"].append(keep(lambda t: t.pos_ == "NOUN"))
    return out
