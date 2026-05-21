#!/usr/bin/env python3
"""
Download Dramabox models from HuggingFace.

Models are cached locally after first download.
Gemma is fetched from the backend-matched Hugging Face repo.
"""
import logging
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

logger = logging.getLogger(__name__)

DRAMABOX_REPO = "ResembleAI/Dramabox"
QUANTIZED_GEMMA_REPO = "unsloth/gemma-3-12b-it-bnb-4bit"
FULL_PRECISION_GEMMA_REPO = "unsloth/gemma-3-12b-it"
MLX_GEMMA_REPO = "mlx-community/gemma-3-12b-it-qat-4bit"

# Default cache directory
DEFAULT_CACHE = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~")), ".cache", "dramabox")

# Model files in the HF repo (flat structure)
MODEL_FILES = {
    "transformer": "dramabox-dit-v1.safetensors",
    "audio_components": "dramabox-audio-components.safetensors",
    "silence_latent": "assets/silence_latent_frame.pt",
}


def get_model_path(name: str, cache_dir: str = None) -> str:
    """Download a model file from HF and return local path.

    Args:
        name: One of 'transformer', 'audio_components', 'silence_latent'
        cache_dir: Local cache directory (default: ~/.cache/dramabox)

    Returns:
        Local file path
    """
    cache_dir = cache_dir or DEFAULT_CACHE

    if name not in MODEL_FILES:
        raise ValueError(f"Unknown model: {name}. Choose from: {list(MODEL_FILES.keys())}")

    repo_path = MODEL_FILES[name]
    logger.info(f"Fetching {name} from {DRAMABOX_REPO}/{repo_path}...")

    local_path = hf_hub_download(
        repo_id=DRAMABOX_REPO,
        filename=repo_path,
        cache_dir=cache_dir,
        token=os.environ.get("HF_TOKEN"),
    )
    logger.info(f"  -> {local_path}")
    return local_path


def resolve_gemma_repo(
    quantized: bool = True,
    repo_id: str | None = None,
    gemma_backend: str = "auto",
) -> str:
    if repo_id:
        return repo_id
    backend = os.environ.get("DRAMABOX_GEMMA_BACKEND", gemma_backend).lower()
    if backend not in {"auto", "torch", "mlx"}:
        raise ValueError(f"Unsupported Gemma backend '{backend}'. Choose from: auto, torch, mlx.")
    if backend == "mlx":
        return MLX_GEMMA_REPO
    if os.environ.get("DRAMABOX_GEMMA_REPO"):
        return os.environ["DRAMABOX_GEMMA_REPO"]
    return QUANTIZED_GEMMA_REPO if quantized else FULL_PRECISION_GEMMA_REPO


def get_gemma_path(
    cache_dir: str = None,
    *,
    quantized: bool = True,
    repo_id: str | None = None,
    gemma_backend: str = "auto",
) -> str:
    """Download Gemma 3 12B IT and return the snapshot directory."""
    cache_dir = cache_dir or DEFAULT_CACHE
    gemma_repo = resolve_gemma_repo(quantized=quantized, repo_id=repo_id, gemma_backend=gemma_backend)
    logger.info(f"Fetching Gemma from {gemma_repo}...")

    local_dir = snapshot_download(
        repo_id=gemma_repo,
        cache_dir=cache_dir,
        token=os.environ.get("HF_TOKEN"),
    )
    logger.info(f"  -> {local_dir}")
    return local_dir


def get_all_paths(
    cache_dir: str = None,
    *,
    quantized_gemma: bool = True,
    gemma_repo: str | None = None,
    gemma_backend: str = "auto",
) -> dict:
    """Download all required models and return paths dict.

    Returns:
        {
            'transformer': '/path/to/transformer.safetensors',
            'audio_components': '/path/to/audio-components.safetensors',
            'silence_latent': '/path/to/silence_latent_frame.pt',
            'gemma_root': '/path/to/gemma/',
        }
    """
    cache_dir = cache_dir or DEFAULT_CACHE
    paths = {}

    for name in MODEL_FILES:
        paths[name] = get_model_path(name, cache_dir)

    paths["gemma_root"] = get_gemma_path(
        cache_dir,
        quantized=quantized_gemma,
        repo_id=gemma_repo,
        gemma_backend=gemma_backend,
    )
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    paths = get_all_paths()
    print("\nAll models downloaded:")
    for k, v in paths.items():
        size = os.path.getsize(v) / 1e9 if os.path.isfile(v) else "dir"
        print(f"  {k}: {v} ({size:.2f}GB)" if isinstance(size, float) else f"  {k}: {v} (directory)")
