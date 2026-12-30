"""Model loaders that reproduce what the ComfyUI nodes load, without a server.

The heavy lifting stays in ComfyUI's library modules (comfy.sd, comfy.ldm.*)
and in the ComfyUI-GGUF custom node (quantized linear layers).  This module
only mirrors the few lines each loader node executes.
"""
from __future__ import annotations

import collections
import functools
import inspect
import json
import logging
import time
from pathlib import Path

import torch

from . import boot, config

log = logging.getLogger("ultratex.loaders")


def comfy_mods():
    """Return (model_management, sd, utils) from ComfyUI."""
    boot.boot()
    import comfy.model_management as mm
    import comfy.sd as sd
    import comfy.utils as utils

    return mm, sd, utils


@functools.lru_cache(maxsize=1)
def gguf_patcher_class():
    """ComfyUI-GGUF's GGUFModelPatcher (Apache-2.0, (c) City96), copied verbatim
    so that importing it does not pull ComfyUI's whole node registry."""
    boot.boot()
    import comfy.float
    import comfy.lora
    import comfy.model_management
    import comfy.model_patcher
    import comfy.utils
    from ultx_gguf.dequant import is_quantized, is_torch_compatible
    from ultx_gguf.ops import move_patch_to_device

    class GGUFModelPatcher(comfy.model_patcher.ModelPatcher):
        patch_on_device = False

        def patch_weight_to_device(self, key, device_to=None, inplace_update=False):
            if key not in self.patches:
                return
            weight = comfy.utils.get_attr(self.model, key)

            patches = self.patches[key]
            if is_quantized(weight):
                out_weight = weight.to(device_to)
                patches = move_patch_to_device(
                    patches, self.load_device if self.patch_on_device else self.offload_device
                )
                out_weight.patches = [(patches, key)]
            else:
                inplace_update = self.weight_inplace_update or inplace_update
                if key not in self.backup:
                    self.backup[key] = collections.namedtuple(
                        "Dimension", ["weight", "inplace_update"]
                    )(
                        weight.to(device=self.offload_device, copy=inplace_update),
                        inplace_update,
                    )
                if device_to is not None:
                    temp_weight = comfy.model_management.cast_to_device(
                        weight, device_to, torch.float32, copy=True
                    )
                else:
                    temp_weight = weight.to(torch.float32, copy=True)
                out_weight = comfy.lora.calculate_weight(patches, temp_weight, key)
                out_weight = comfy.float.stochastic_rounding(out_weight, weight.dtype)

            if inplace_update:
                comfy.utils.copy_to_param(self.model, key, out_weight)
            else:
                comfy.utils.set_attr_param(self.model, key, out_weight)

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            if unpatch_weights:
                for p in self.model.parameters():
                    if is_torch_compatible(p):
                        continue
                    patches = getattr(p, "patches", [])
                    if len(patches) > 0:
                        p.patches = []
            return super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)

        def pin_weight_to_device(self, key):
            op_key = key.rsplit(".", 1)[0]
            if not self.mmap_released and op_key in self.named_modules_to_munmap:
                self.named_modules_to_munmap[op_key].to(self.load_device).to(self.offload_device)
                del self.named_modules_to_munmap[op_key]
            super().pin_weight_to_device(key)

        mmap_released = False
        named_modules_to_munmap = {}

        def load(self, *args, force_patch_weights=False, **kwargs):
            if not self.mmap_released:
                self.named_modules_to_munmap = dict(self.model.named_modules())
            super().load(*args, force_patch_weights=True, **kwargs)
            if not self.mmap_released:
                linked = []
                if kwargs.get("lowvram_model_memory", 0) > 0:
                    for n, m in self.named_modules_to_munmap.items():
                        if hasattr(m, "weight"):
                            device = getattr(m.weight, "device", None)
                            if device == self.offload_device:
                                linked.append((n, m))
                                continue
                        if hasattr(m, "bias"):
                            device = getattr(m.bias, "device", None)
                            if device == self.offload_device:
                                linked.append((n, m))
                                continue
                if linked and self.load_device != self.offload_device:
                    logging.info(f"Attempting to release mmap ({len(linked)})")
                    for n, m in linked:
                        m.to(self.load_device).to(self.offload_device)
                self.mmap_released = True
                self.named_modules_to_munmap = {}

        def clone(self, *args, **kwargs):
            src_cls = self.__class__
            self.__class__ = GGUFModelPatcher
            n = super().clone(*args, **kwargs)
            n.__class__ = GGUFModelPatcher
            self.__class__ = src_cls
            n.patch_on_device = getattr(self, "patch_on_device", False)
            n.mmap_released = getattr(self, "mmap_released", False)
            if src_cls != GGUFModelPatcher:
                n.size = 0
            return n

    return GGUFModelPatcher


# --------------------------------------------------------------------------- #
# Diffusion model (FLUX.2 Klein base 9B, GGUF Q4_0)
# --------------------------------------------------------------------------- #
def load_gguf_unet(path: Path | str, dequant_dtype=None, patch_dtype=None, patch_on_device=None):
    """Mirror of ComfyUI-GGUF UnetLoaderGGUF.load_unet."""
    boot.boot()
    _, sd_mod, _ = comfy_mods()
    import comfy.sd
    from ultx_gguf.loader import gguf_sd_loader
    from ultx_gguf.ops import GGMLOps

    ops = GGMLOps()
    ops.Linear.dequant_dtype = getattr(torch, dequant_dtype) if dequant_dtype not in ("default", None, "target") else None
    ops.Linear.patch_dtype = getattr(torch, patch_dtype) if patch_dtype not in ("default", None, "target") else None

    t = time.perf_counter()
    sd, extra = gguf_sd_loader(str(path))
    log.info("GGUF state dict loaded in %.1fs (%d tensors)", time.perf_counter() - t, len(sd))

    kwargs = {}
    if "metadata" in inspect.signature(comfy.sd.load_diffusion_model_state_dict).parameters:
        kwargs["metadata"] = extra.get("metadata", {})
    model = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"custom_operations": ops}, **kwargs)
    if model is None:
        raise RuntimeError(f"Unsupported UNET: {path}")
    model = gguf_patcher_class().clone(model)
    model.patch_on_device = patch_on_device
    log.info("Diffusion model ready: %s in %.1fs", type(model.model).__name__, time.perf_counter() - t)
    return model


# --------------------------------------------------------------------------- #
# VAE (FLUX.2, 128 latent channels)
# --------------------------------------------------------------------------- #
def load_vae(path: Path | str):
    """Mirror of ComfyUI's VAELoader.load_vae for a safetensors VAE."""
    boot.boot()
    _, sd_mod, utils = comfy_mods()
    import comfy.sd

    sd, metadata = utils.load_torch_file(str(path), return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    return vae


# --------------------------------------------------------------------------- #
# Text conditioning: one cached empty-prompt embedding from Qwen3-8B (flux2)
# --------------------------------------------------------------------------- #
def empty_prompt_cache_path() -> Path:
    return config.CACHE_DIR / "flux2_empty_prompt.pt"


def prompt_cache_path(text: str) -> Path:
    """Cache file for a text prompt embedding (empty prompt keeps its legacy path)."""
    text = (text or "").strip()
    if not text:
        return empty_prompt_cache_path()
    import hashlib

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return config.CACHE_DIR / "prompts" / f"{digest}.pt"


def load_text_conditioning(text: str):
    """Return CONDITIONING for `text`, encoding/caching it with Qwen3-8B on demand."""
    text = (text or "").strip()
    if not text:
        return load_conditioning()
    path = prompt_cache_path(text)
    if not path.is_file():
        path = build_empty_prompt_cache(text=text, force=False)
    data = torch.load(path, map_location="cpu", weights_only=False)
    return [(data["tensor"], data.get("meta", {}))]


def build_empty_prompt_cache(text: str = "", force: bool = False) -> Path:
    """Run Qwen3-8B (GGUF, flux2) once on the empty prompt and store the tensor.

    All UltraTex views are image-guided; the text prompt is empty in the
    reference workflow, and so is the negative prompt (positive == negative,
    CFG is therefore inactive).  One cached tensor is all sampling needs.
    """
    boot.boot()
    cache = prompt_cache_path(text)
    if cache.is_file() and not force:
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    import folder_paths
    from ultx_gguf.loader import gguf_clip_loader
    from ultx_gguf.ops import GGMLOps

    mm, sd_mod, _ = comfy_mods()
    import comfy.sd

    t = time.perf_counter()
    state = gguf_clip_loader(str(config.model_path("text_encoder_gguf")))
    log.info("Qwen3 GGUF state dict loaded in %.1fs", time.perf_counter() - t)
    clip = sd_mod.load_text_encoder_state_dicts(
        clip_type=comfy.sd.CLIPType.FLUX2,
        state_dicts=[state],
        model_options={
            "custom_operations": GGMLOps,
            "initial_device": mm.text_encoder_offload_device(),
        },
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
    )
    clip.patcher = gguf_patcher_class().clone(clip.patcher)
    tokens = clip.tokenize(text)
    conditioned = clip.encode_from_tokens_scheduled(tokens)
    tensor, meta = conditioned[0]
    allowed = {"pooled_output", "guidance", "attention_mask"}
    meta = {k: v for k, v in (meta or {}).items() if k in allowed}
    tensor = tensor.detach().float().cpu().contiguous()
    log.info("Empty prompt embedding: shape=%s dtype=%s meta=%s (%.1fs)", tuple(tensor.shape), tensor.dtype, list(meta), time.perf_counter() - t)
    tmp = cache.with_suffix(".tmp")
    torch.save({"tensor": tensor, "meta": meta, "text": text}, tmp)
    tmp.replace(cache)
    del clip, state
    mm.unload_all_models()
    mm.soft_empty_cache()
    return cache


def load_conditioning(cache: Path | None = None):
    """Return ComfyUI-style CONDITIONING for the cached empty prompt."""
    boot.boot()
    path = cache or empty_prompt_cache_path()
    if path.is_file():
        data = torch.load(path, map_location="cpu", weights_only=False)
        return [(data["tensor"], data.get("meta", {}))]

    _, _, utils = comfy_mods()
    state, metadata = utils.load_torch_file(
        str(config.model_path("empty_prompt_embedding")),
        safe_load=True,
        return_metadata=True,
    )
    conditioning = state.pop("conditioning")
    options = json.loads((metadata or {}).get("conditioning_options", "{}"))
    lists = {}
    for key, value in state.items():
        name, _, index = key.rpartition(".")
        if index.isdigit():
            lists.setdefault(name, {})[int(index)] = value
        else:
            options[key] = value
    options.update({key: [items[i] for i in sorted(items)] for key, items in lists.items()})
    return [(conditioning, options)]


# --------------------------------------------------------------------------- #
# Background removal (BiRefNet via ComfyUI's native background_removal module)
# --------------------------------------------------------------------------- #
def load_bg_removal(path: Path | str):
    boot.boot()
    from comfy.bg_removal_model import load

    model = load(str(path))
    if model is None:
        raise RuntimeError(f"Invalid background removal model: {path}")
    return model


def load_upscale_model(path: Path | str):
    """Mirror of ComfyUI's UpscaleModelLoader.execute (spandrel + CoreModelPatcher)."""
    boot.boot()
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.storage
    import comfy.utils
    from spandrel import ImageModelDescriptor, ModelLoader

    sd = comfy.utils.load_torch_file(str(path), safe_load=True)
    if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
        sd = comfy.utils.state_dict_prefix_replace(sd, {"module.": ""})
    out = ModelLoader().load_from_state_dict(sd).eval()
    if not isinstance(out, ImageModelDescriptor):
        raise RuntimeError("Upscale model must be a single-image model.")
    out.patcher = comfy.model_patcher.CoreModelPatcher(
        out.model,
        load_device=mm.get_torch_device(),
        offload_device=mm.unet_offload_device(),
        fast_disk=comfy.storage.state_dict_fast_disk(sd),
    )
    return out


def remove_background(bg_model, image_bhwc, resolution: int | None = None):
    """Return a ComfyUI-style MASK (1, H, W) at the input image size.

    BiRefNet's sigmoid output is 1 = foreground/object, which is exactly what
    UltraTex expects with mask_polarity="foreground" (as in the workflow:
    RemoveBackground -> UTXPrepareTextureV25[foreground]).
    """
    with torch.inference_mode():
        mask = bg_model.encode_image(image_bhwc, image_size=resolution)[0].float().cpu()
    return mask.clamp(0.0, 1.0)[None]
