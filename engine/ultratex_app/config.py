"""Paths and settings for the Asset Texturing Studio engine."""
from __future__ import annotations

import os
import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

APP_DIR = Path(__file__).resolve().parents[2]          # application root
ENGINE_DIR = APP_DIR / "engine"
VENDOR_DIR = ENGINE_DIR / "vendor"
OUTPUT_DIR = Path(os.environ.get("ULTX_OUTPUT_DIR", APP_DIR / "output"))
INPUT_DIR = Path(os.environ.get("ULTX_INPUT_DIR", APP_DIR / "input"))
CACHE_DIR = Path(os.environ.get("ULTX_CACHE_DIR", APP_DIR / "cache"))
MODELS_DIR = Path(os.environ.get("ULTX_MODELS_DIR") or APP_DIR / "models")
COMFY_ROOT = Path(os.environ.get("ULTX_COMFY_ROOT") or APP_DIR / "ComfyUI")
GGUF_NODE_DIR = Path(os.environ.get(
    "ULTX_GGUF_NODE_DIR",
    COMFY_ROOT / "custom_nodes" / "ComfyUI-GGUF",
))

# Model files (relative to MODELS_DIR).
MODELS = {
    "unet_gguf": "diffusion_models/flux-2-klein-base-9b-Q4_0.gguf",
    "vae": "vae/flux2-vae.safetensors",
    "lora_albedo": "loras/ultratex_flux2.safetensors",
    "lora_mr": "loras/ultratex_flux2_mr.safetensors",
    "decoder": "ultratex/ultratex_flux2_decoder.pt",
    "upscaler": "upscale_models/realesr-general-x4v3.pth",
    "birefnet": "background_removal/birefnet.safetensors",
    "text_encoder_gguf": "text_encoders/Qwen3-8B-Q6_K.gguf",
    "empty_prompt_embedding": "embeddings/flux-2-klein-9b_empty_prompt.safetensors",
    # Reference generation from an untextured mesh: Z-Image Turbo + Fun ControlNet Union.
    "zimage_unet": "diffusion_models/z-image-turbo-fp8-e4m3fn.safetensors",
    "zimage_controlnet": "model_patches/Z-Image-Turbo-Fun-Controlnet-Union.safetensors",
    "zimage_clip": "text_encoders/qwen_3_4b_fp8_mixed.safetensors",
    "zimage_vae": "vae/ae.safetensors",
    # Local texture retouch: Qwen Image 2.1 Turbo (ComfyUI native nodes, inpainting).
    "qwen_unet": "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
    "qwen_clip": "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "qwen_vae": "vae/qwen_image_2.1_vae_bf16.safetensors",
}

# Pinned publisher files: relative path, URL, byte size, SHA-256.
MODEL_DOWNLOADS = {
    "unet_gguf": (
        "https://huggingface.co/leejet/FLUX.2-klein-base-9B-GGUF/resolve/9e611d052def535eacff9e13295c2e069e8653bd/flux-2-klein-base-9b-Q4_0.gguf",
        5616208032, "53aa0e4b079af15499243b12bf5505dca37cf08000cc84b2502e130a7e0a4807",
    ),
    "vae": (
        "https://huggingface.co/Comfy-Org/UltraTex/resolve/ffb64b394a968c1a9d07590af62c1a588700f2c8/vae/flux2-vae.safetensors",
        336213556, "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5",
    ),
    "lora_albedo": (
        "https://huggingface.co/Comfy-Org/UltraTex/resolve/aec5a71bb971c12622a877284cd65101fce831b4/loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors",
        478172752, "3b1915177a81bc2ab43f501355bf39113df0128e6cbc6fedf8b8621d5e06a01c",
    ),
    "lora_mr": (
        "https://huggingface.co/Comfy-Org/UltraTex/resolve/4348d2065ecdc2ebb21aa3dcc59229933cca4ecb/loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors",
        478172752, "13e94f5a30a789b1e3e76d8c96cbba5f52fb2f68411e56377f382e145da23fc1",
    ),
    "decoder": (
        "https://www.modelscope.ai/models/Yibo-Zhang/UltraTex/resolve/master/flux2/decoder.pt?view=false",
        99261764, "981dc4c52481687c6da4e6211617615a2b2bcc33456e1953ee6c5478aa00025b",
    ),
    "upscaler": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        4885111, "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    ),
    "birefnet": (
        "https://huggingface.co/Comfy-Org/BiRefNet/resolve/35767b272f2846752a3aee1259abdd4586f735c8/background_removal/birefnet.safetensors",
        444473596, "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154",
    ),
    "text_encoder_gguf": (
        "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/6a569868d07d3bd59e8b97fb001bf8c0b254bb20/Qwen3-8B-Q6_K.gguf",
        6725899040, "cb042ccd76795a8830d6be6bd4165245847cc68e41797b13bd61aed4c2cfbce6",
    ),
    "empty_prompt_embedding": (
        "https://huggingface.co/Comfy-Org/UltraTex/resolve/60eafb8651d0d2f64ad6ff04b55a6f3185abcfd5/embeddings/flux-2-klein-9b_empty_prompt.safetensors",
        25170136, "e669c60cb10b22a71b4fd5b7150595cc95090bd7958abe4a8e6917a482957de7",
    ),
    "zimage_unet": (
        "https://huggingface.co/T5B/Z-Image-Turbo-FP8/resolve/4f14d6555f5a8a685e3af548a9f5a40c8f27c20f/z-image-turbo-fp8-e4m3fn.safetensors",
        6154974440, "0825d3cd7588ef1ccc5bd60c427005e407a1e2316beb00f9d58dcae1e9492462",
    ),
    "zimage_controlnet": (
        "https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union/resolve/03658f4b24237991ffb648c6a7b6a0e6ca09c7b2/Z-Image-Turbo-Fun-Controlnet-Union.safetensors",
        3101572408, "86c085c0d7853f12ce5183499934b54d08371c60f549c5a6b20615cd23989388",
    ),
    "zimage_clip": (
        "https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/2f862278568d3f0a83167a16e5f11094da6dee72/split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
        5631994051, "72450b19758172c5a7273cf7de729d1c17e7f434a104a00167624cba94f68f15",
    ),
    "zimage_vae": (
        "https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/93fae7d7f6189cc408fdd7cec36c91447b8506a2/split_files/vae/ae.safetensors",
        335304388, "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
    ),
    "qwen_unet": (
        "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/72a49122613a4f9afbcc443426d6c765c0c383cf/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
        7256787829, "8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c",
    ),
    "qwen_clip": (
        "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/e83187db03c1bf47495c2e283582761e7c26bcf9/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        9350798360, "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
    ),
    "qwen_vae": (
        "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/8150226f50722886a275fa08e7b1fdf961732502/vae/qwen_image_2.1_vae_bf16.safetensors",
        675509688, "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9",
    ),
}

_MODEL_ALTERNATES = {
    "lora_albedo": ("loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors",),
    "lora_mr": ("loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors",),
    "decoder": ("vae/ultratex_flux2_decoder.pt", "flux2/decoder.pt"),
}
_DOWNLOAD_PROGRESS: Callable[[str, int, int], None] | None = None
_DOWNLOAD_CHECK: Callable[[], None] | None = None

CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_models_dir(path: str | Path) -> None:
    global MODELS_DIR
    MODELS_DIR = Path(path).expanduser().resolve()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def set_download_hooks(
    progress: Callable[[str, int, int], None] | None = None,
    check: Callable[[], None] | None = None,
) -> None:
    global _DOWNLOAD_PROGRESS, _DOWNLOAD_CHECK
    _DOWNLOAD_PROGRESS, _DOWNLOAD_CHECK = progress, check


def _download_model(name: str, target: Path) -> Path:
    if name not in MODEL_DOWNLOADS:
        raise FileNotFoundError(f"Model file not found for '{name}': {target}")
    url, expected_size, expected_sha = MODEL_DOWNLOADS[name]
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    offset = partial.stat().st_size if partial.is_file() else 0
    if expected_size and offset > expected_size:
        partial.unlink()
        offset = 0

    def open_request(start: int):
        headers = {"User-Agent": "Asset-Texturing-Studio/1.0"}
        if start:
            headers["Range"] = f"bytes={start}-"
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)

    try:
        response = None
        if not expected_size or offset < expected_size:
            try:
                response = open_request(offset)
            except urllib.error.HTTPError as error:
                if not offset or error.code != 416:
                    raise
                partial.unlink(missing_ok=True)
                offset = 0
                response = open_request(0)

        if response is not None:
            with response:
                status = getattr(response, "status", response.getcode())
                if offset and status != 206:
                    offset = 0
                mode = "ab" if offset else "wb"
                received = offset
                last_report = 0.0
                if _DOWNLOAD_PROGRESS:
                    _DOWNLOAD_PROGRESS(target.name, received, expected_size)
                with partial.open(mode) as output:
                    while True:
                        if _DOWNLOAD_CHECK:
                            _DOWNLOAD_CHECK()
                        chunk = response.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        received += len(chunk)
                        now = time.monotonic()
                        if _DOWNLOAD_PROGRESS and (now - last_report >= 0.5 or received == expected_size):
                            _DOWNLOAD_PROGRESS(target.name, received, expected_size)
                            last_report = now

        actual_size = partial.stat().st_size
        if expected_size and actual_size != expected_size:
            raise RuntimeError(
                f"Download incomplete for {target.name}: {actual_size:,} / {expected_size:,} bytes. "
                "The partial file was kept so the download can resume."
            )
        if expected_sha:
            digest = hashlib.sha256()
            with partial.open("rb") as model_file:
                for chunk in iter(lambda: model_file.read(8 * 1024 * 1024), b""):
                    if _DOWNLOAD_CHECK:
                        _DOWNLOAD_CHECK()
                    digest.update(chunk)
            if digest.hexdigest() != expected_sha:
                partial.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-256 check failed for downloaded model {target.name}")
        partial.replace(target)
        return target
    except InterruptedError:
        raise
    except Exception as error:
        raise RuntimeError(f"Could not download model {target.name} from {url}: {error}") from error


def model_path(name: str) -> Path:
    relative = Path(MODELS[name])
    path = MODELS_DIR / relative
    if path.is_file() and path.stat().st_size > 0:
        return path
    alternate_root = {
        "diffusion_models": "unet",
        "text_encoders": "clip",
        "model_patches": "controlnet",
    }.get(relative.parts[0]) if relative.parts else None
    alternatives = ([f"{alternate_root}/{relative.name}"] if alternate_root else [])
    alternatives.extend(_MODEL_ALTERNATES.get(name, ()))
    for alternative in alternatives:
        candidate = MODELS_DIR / alternative
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return _download_model(name, path)
