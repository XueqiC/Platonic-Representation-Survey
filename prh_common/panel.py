"""Models used in the unified comparison. `size` is the number of parameters in billions, as named by the authors."""

LANGUAGE = [
    # name, family, size
    ("bigscience/bloomz-560m", "BLOOMZ", 0.56),
    ("bigscience/bloomz-1b1", "BLOOMZ", 1.1),
    ("bigscience/bloomz-1b7", "BLOOMZ", 1.7),
    ("bigscience/bloomz-3b", "BLOOMZ", 3.0),
    ("bigscience/bloomz-7b1", "BLOOMZ", 7.1),
    ("openlm-research/open_llama_3b", "OpenLLaMA", 3.0),
    ("openlm-research/open_llama_7b", "OpenLLaMA", 7.0),
    ("openlm-research/open_llama_13b", "OpenLLaMA", 13.0),
    ("huggyllama/llama-7b", "LLaMA", 7.0),
    ("huggyllama/llama-13b", "LLaMA", 13.0),
    ("huggyllama/llama-30b", "LLaMA", 33.0),
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5", 0.5),
    ("Qwen/Qwen2.5-1.5B", "Qwen2.5", 1.5),
    ("Qwen/Qwen2.5-3B", "Qwen2.5", 3.0),
    ("Qwen/Qwen2.5-7B", "Qwen2.5", 7.0),
    ("Qwen/Qwen2.5-14B", "Qwen2.5", 14.0),
    ("Qwen/Qwen2.5-32B", "Qwen2.5", 32.0),
    ("allenai/OLMo-2-0425-1B", "OLMo-2", 1.0),
    ("allenai/OLMo-2-1124-7B", "OLMo-2", 7.0),
    ("allenai/OLMo-2-1124-13B", "OLMo-2", 13.0),
    ("allenai/OLMo-2-0325-32B", "OLMo-2", 32.0),
    ("mistralai/Mistral-7B-v0.1", "Mistral", 7.0),
    ("NousResearch/Meta-Llama-3-8B", "Llama-3", 8.0),
]

VISION = [
    ("vit_tiny_patch16_224.augreg_in21k", "ImageNet-21K"),
    ("vit_small_patch16_224.augreg_in21k", "ImageNet-21K"),
    ("vit_base_patch16_224.augreg_in21k", "ImageNet-21K"),
    ("vit_large_patch16_224.augreg_in21k", "ImageNet-21K"),
    ("vit_base_patch16_224.mae", "MAE"),
    ("vit_large_patch16_224.mae", "MAE"),
    ("vit_huge_patch14_224.mae", "MAE"),
    ("vit_small_patch14_dinov2.lvd142m", "DINOv2"),
    ("vit_base_patch14_dinov2.lvd142m", "DINOv2"),
    ("vit_large_patch14_dinov2.lvd142m", "DINOv2"),
    ("vit_giant_patch14_dinov2.lvd142m", "DINOv2"),
    ("vit_base_patch16_clip_224.laion2b", "CLIP"),
    ("vit_large_patch14_clip_224.laion2b", "CLIP"),
    ("vit_huge_patch14_clip_224.laion2b", "CLIP"),
    ("vit_base_patch16_clip_224.laion2b_ft_in12k", "CLIP-FT"),
    ("vit_large_patch14_clip_224.laion2b_ft_in12k", "CLIP-FT"),
    ("vit_huge_patch14_clip_224.laion2b_ft_in12k", "CLIP-FT"),
]

# Largest language model for which we also build a randomly initialized copy.
UNTRAINED_MAX_SIZE = 8.0


def short(name):
    return name.split("/")[-1]
