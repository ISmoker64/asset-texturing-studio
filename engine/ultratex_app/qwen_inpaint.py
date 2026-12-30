"""Local texture retouch with Qwen Image 2.1 Turbo (ComfyUI libraries, no server).

The user paints a mask on the textured model in the viewport.  The UI sends a
PNG of the current view and a PNG mask (white = repaint).  This module:

1. crops a square window around the painted area (with surrounding context),
2. runs Qwen Image 2.1 Turbo inpainting on the crop (reference image + noise
   mask; 8 steps, CFG 1, euler/simple, the settings from the user's ComfyUI
   workflow "Qwen Image 2.1 Turbo"),
3. stitches the edited crop back into the full view, keeping every pixel outside
   the selected area untouched.

The frontend projects the returned view back onto the model's UV atlas inside
the same mask, so Roughness/Metallic and geometry are never touched.
"""
from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from . import boot, config

log = logging.getLogger("ultratex.retouch")

# Fixed prompt suffix: Qwen should only modify the masked area.  Mirrors the
# AusBoss "Qwen Image 2.1 Inpaint" example workflow.
PROMPT_SUFFIX = " Keep everything else exactly the same."


@dataclass
class RetouchParams:
    prompt: str = ""
    negative_prompt: str = ""
    seed: int = 0
    steps: int = 8                  # turbo checkpoint: 8-step schedule
    cfg: float = 1.0                # turbo uses CFG 1 (no negative prompt)
    sampler: str = "euler"
    scheduler: str = "simple"
    size: int = 1024                # square crop resolution sent to Qwen
    context: float = 1.6            # crop window around the mask bounding box
    min_context: float = 0.34       # at least this share of the smaller view side
    reference: str | None = None    # optional reference image (Qwen <image2>)


def _as_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _as_float(value: Any, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(number):
        return default
    return max(low, min(high, number))


def params_from_request(msg: dict) -> RetouchParams:
    prompt = str(msg.get("prompt") or "").strip()
    reference = str(msg.get("reference") or "").strip() or None
    if not prompt and not reference:
        raise ValueError("Describe the selected area (retouch prompt is empty)")
    size = _as_int(msg.get("size"), 1024, 512, 1536)
    size = max(512, (size // 64) * 64)
    return RetouchParams(
        prompt=prompt[:1500],
        negative_prompt=str(msg.get("negative_prompt") or "").strip()[:2000],
        seed=_as_int(msg.get("seed"), 0, 0, 2**63 - 1),
        steps=_as_int(msg.get("steps"), 8, 1, 40),
        cfg=_as_float(msg.get("cfg"), 1.0, 0.0, 20.0),
        sampler=str(msg.get("sampler") or "euler"),
        scheduler=str(msg.get("scheduler") or "simple"),
        size=size,
        context=_as_float(msg.get("context"), 1.6, 1.05, 4.0),
        min_context=_as_float(msg.get("min_context"), 0.34, 0.1, 1.0),
        reference=reference,
    )


# --------------------------------------------------------------------------- #
# Progress / events
# --------------------------------------------------------------------------- #
class _Progress:
    def __init__(self, emit, request_id: str, started: float | None = None):
        self.emit = emit or (lambda _event: None)
        self.id = request_id
        self.t0 = started if started is not None else time.perf_counter()
        self.fraction = 0.0
        self.stage = ""
        self.message = ""
        self._last = 0.0

    def update(self, fraction: float | None = None, stage: str | None = None,
               message: str | None = None, force: bool = False) -> None:
        if fraction is not None:
            self.fraction = max(self.fraction, min(1.0, float(fraction)))
        if stage is not None:
            self.stage = stage
        if message is not None:
            self.message = message
        now = time.perf_counter()
        if not force and now - self._last < 0.2:
            return
        self._last = now
        self.emit({
            "type": "retouch_progress",
            "id": self.id,
            "fraction": round(self.fraction, 4),
            "stage": self.stage,
            "message": self.message,
            "elapsed": round(now - self.t0, 1),
        })


# --------------------------------------------------------------------------- #
# Qwen Image 2.1 Turbo models
# --------------------------------------------------------------------------- #
class QwenRetoucher:
    """Lazily loads Qwen Image 2.1 Turbo + Qwen3-VL text encoder + VAE."""

    def __init__(self):
        self._clip = None
        self._vae = None
        self._unet = None
        self._model = None  # UNet patched with QwenImage21Cache

    def _ensure_vae(self):
        if self._vae is None:
            from . import loaders

            self._vae = loaders.load_vae(config.model_path("qwen_vae"))
        return self._vae

    def _ensure_clip(self):
        if self._clip is None:
            boot.boot()
            import comfy.sd
            import folder_paths

            self._clip = comfy.sd.load_clip(
                ckpt_paths=[str(config.model_path("qwen_clip"))],
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
                clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
            )
        return self._clip

    def _ensure_unet(self):
        if self._model is None:
            boot.boot()
            import comfy.sd
            from comfy_extras.nodes_qwen import QwenImage21Cache

            if self._unet is None:
                self._unet = comfy.sd.load_diffusion_model(str(config.model_path("qwen_unet")))
            # Same reference-KV cache settings as the user's Qwen Image 2.1 Turbo workflow.
            self._model = QwenImage21Cache.execute(self._unet, "gpu", "int8")[0]
        return self._model

    def ensure_models(self, progress: _Progress | None = None, check: Callable[[], None] | None = None):
        step = (lambda: None) if check is None else check
        if progress is not None:
            progress.update(0.10, "Models", "Qwen Image 2.1 Turbo: VAE...", force=True)
        self._ensure_vae()
        step()
        if progress is not None:
            progress.update(0.15, "Models", "Qwen Image 2.1 Turbo: Qwen3-VL 8B text encoder...", force=True)
        self._ensure_clip()
        step()
        if progress is not None:
            progress.update(0.22, "Models", "Qwen Image 2.1 Turbo: UNet int8 + cache...", force=True)
        self._ensure_unet()
        step()

    def release(self) -> None:
        had = any(item is not None for item in (self._clip, self._vae, self._unet, self._model))
        self._clip = None
        self._vae = None
        self._unet = None
        self._model = None
        gc.collect()
        if had:
            if torch_cuda_available():
                try:
                    import comfy.model_management as mm

                    mm.unload_all_models()
                    mm.soft_empty_cache()
                except Exception:  # noqa: BLE001
                    try:
                        import torch

                        torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
            else:
                try:
                    import comfy.model_management as mm

                    mm.unload_all_models()
                except Exception:  # noqa: BLE001
                    pass
            gc.collect()
            log.info("Qwen retouch models released")


def torch_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


_RETOUCHER: QwenRetoucher | None = None


def retoucher() -> QwenRetoucher:
    global _RETOUCHER
    if _RETOUCHER is None:
        _RETOUCHER = QwenRetoucher()
    return _RETOUCHER


def release() -> None:
    global _RETOUCHER
    if _RETOUCHER is not None:
        _RETOUCHER.release()


# --------------------------------------------------------------------------- #
# Crop / stitch helpers (pure PIL+numpy, easy to unit test)
# --------------------------------------------------------------------------- #
def _next_prefix(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    highest = 0
    for path in root.glob("result_*.png"):
        name = path.name
        try:
            number = int(name[len("result_"):].split("_", 1)[0])
        except (ValueError, IndexError):
            continue
        highest = max(highest, number)
    return f"{highest + 1:05d}"


def plan_crop(mask: Image.Image, context: float, min_context: float) -> tuple[int, int, int, int] | None:
    """Square crop around the painted area, clamped to the image."""
    width, height = mask.size
    mask_np = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0
    active = mask_np > 0.06
    count = int(active.sum())
    if count < 8:
        return None
    ys, xs = np.where(active)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    short = min(width, height)
    desired = max(bw, bh) * context
    side = max(desired, short * min_context)
    side = min(side, short)
    side = max(32, (int(round(side)) // 8) * 8)
    side = min(side, short)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    left = max(0, min(width - side, left))
    top = max(0, min(height - side, top))
    return left, top, side, side


def _make_noise_mask(mask_crop: Image.Image, size: int) -> Image.Image:
    """Mask for the latent noise mask: grown and slightly feathered."""
    resized = mask_crop.resize((size, size), Image.Resampling.BICUBIC)
    grow = max(2, int(round(size * 0.010)))
    kernel = 2 * grow + 1
    # MaxFilter accepts odd kernels; huge kernels are slow, so clamp.
    kernel = max(3, min(31, kernel | 1))
    resized = resized.filter(ImageFilter.MaxFilter(kernel))
    resized = resized.filter(ImageFilter.GaussianBlur(radius=max(1.0, size * 0.004)))
    return resized


def _make_blend_alpha(mask_crop: Image.Image, side: int) -> Image.Image:
    """Soft alpha used to stitch the generated crop back (1 = generated)."""
    return mask_crop.filter(ImageFilter.GaussianBlur(radius=max(1.0, side * 0.006)))


def compose_view(view: Image.Image, generated_crop: Image.Image, mask_crop: Image.Image,
                 box: tuple[int, int, int, int]) -> Image.Image:
    """Paste generated crop back into the view only where mask_crop is set."""
    left, top, side, _ = box
    result = view.copy()
    alpha = np.asarray(_make_blend_alpha(mask_crop, side), dtype=np.float32) / 255.0
    result_crop = generated_crop.resize((side, side), Image.Resampling.LANCZOS)
    orig_np = np.asarray(view.crop((left, top, left + side, top + side)), dtype=np.float32)
    gen_np = np.asarray(result_crop, dtype=np.float32)
    a = alpha[..., None]
    blended = orig_np * (1.0 - a) + gen_np * a
    blended = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    result.paste(Image.fromarray(blended), (left, top))
    return result


def _prepare_reference(path: Path, max_side: int = 1024) -> Image.Image:
    """Load an optional reference image: EXIF-rotate, flatten alpha on white, RGB,
    downscale so the longest side is at most max_side (keeps Qwen fast and VRAM sane)."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            image = image.convert("RGB")
    width, height = image.size
    longest = max(width, height)
    if longest > max_side:
        scale = max_side / float(longest)
        new_w = max(32, int(round(width * scale / 32.0)) * 32)
        new_h = max(32, int(round(height * scale / 32.0)) * 32)
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return image


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def generate(view_path: Path | str, mask_path: Path | str, params: RetouchParams, emit=None,
             should_cancel: Callable[[], bool] | None = None, request_id: str = "",
             depth_path: Path | str | None = None) -> dict:
    """Inpaint the masked area of `view_path` on a crop with Qwen Image 2.1 Turbo.

    The crop is `image_1`, optional user reference `image_2`, and optional depth map `image_3`.
    """
    prompt = (params.prompt or "").strip()
    has_reference = bool(params.reference)
    if not prompt and not has_reference:
        raise ValueError("Describe the selected area (retouch prompt is empty)")
    if has_reference:
        if not prompt:
            prompt = "Replace the edited area with the content shown in <image2>, matching the surrounding style."
        if "<image2>" not in prompt.lower() and "<image 2>" not in prompt.lower():
            prompt = prompt.rstrip(" .") + ". Use <image2> as the reference for what should be in the edited area."
    full_prompt = prompt if "keep everything else exactly the same" in prompt.lower() else prompt + PROMPT_SUFFIX
    t0 = time.perf_counter()
    progress = _Progress(emit, request_id, t0)

    def check() -> None:
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Retouch cancelled")

    check()
    view_file = Path(view_path)
    mask_file = Path(mask_path)
    depth_file = Path(depth_path) if depth_path else None
    if not view_file.is_file():
        raise FileNotFoundError(f"View file not found: {view_file}")
    if not mask_file.is_file():
        raise FileNotFoundError(f"Mask file not found: {mask_file}")
    if depth_file is not None and not depth_file.is_file():
        raise FileNotFoundError(f"Depth map not found: {depth_file}")

    view = Image.open(view_file).convert("RGB")
    mask = Image.open(mask_file).convert("L")
    depth = Image.open(depth_file).convert("RGB") if depth_file else None
    if mask.size != view.size:
        mask = mask.resize(view.size, Image.Resampling.BILINEAR)
    if depth is not None and depth.size != view.size:
        depth = depth.resize(view.size, Image.Resampling.BILINEAR)
    width, height = view.size
    if min(width, height) < 64:
        raise ValueError("View is too small to retouch")

    reference_image = None
    if params.reference:
        ref_file = Path(params.reference)
        if not ref_file.is_file():
            raise FileNotFoundError(f"Reference file not found: {ref_file}")
        reference_image = _prepare_reference(ref_file)
        log.info("Retouch reference: %s -> %s", ref_file.name, reference_image.size)

    progress.update(0.02, "Preparation", "Locating mask area and cropping...", force=True)
    box = plan_crop(mask, params.context, params.min_context)
    if box is None:
        raise ValueError("Mask is empty — paint an area on the model and try again")
    left, top, side, _ = box
    mask_np = np.asarray(mask, dtype=np.float32) / 255.0
    coverage = float((mask_np > 0.06).mean())

    root = config.CACHE_DIR / "retouch"
    prefix = _next_prefix(root)
    crop_path = root / f"crop_{prefix}_.png"
    mask_preview_path = root / f"mask_{prefix}_.png"
    result_path = root / f"result_{prefix}_.png"

    crop_img = view.crop((left, top, left + side, top + side))
    crop_depth = depth.crop((left, top, left + side, top + side)) if depth is not None else None
    crop_mask = mask.crop((left, top, left + side, top + side))
    crop_for_model = crop_img.resize((params.size, params.size), Image.Resampling.LANCZOS)
    depth_for_model = crop_depth.resize((params.size, params.size), Image.Resampling.LANCZOS) if crop_depth is not None else None
    noise_mask = _make_noise_mask(crop_mask, params.size)
    crop_for_model.save(crop_path)
    noise_mask.save(mask_preview_path)
    if emit is not None:
        emit({"type": "retouch_preview", "id": request_id, "kind": "crop", "path": str(crop_path)})
        if depth_for_model is not None:
            depth_path_preview = root / f"depth_{prefix}_.png"
            depth_for_model.save(depth_path_preview)
            emit({"type": "retouch_preview", "id": request_id, "kind": "depth", "path": str(depth_path_preview)})
        emit({"type": "retouch_preview", "id": request_id, "kind": "mask", "path": str(mask_preview_path)})
    log.info("Retouch crop: view=%dx%d box=(%d,%d,%d) target=%d coverage=%.4f",
             width, height, left, top, side, params.size, coverage)

    # Transfer to numpy first so Pillow can release the source files.
    crop_rgb = np.asarray(crop_for_model, dtype=np.float32) / 255.0
    noise_np = np.asarray(noise_mask, dtype=np.float32) / 255.0

    import torch

    image_t = torch.from_numpy(np.ascontiguousarray(crop_rgb))[None, ...]
    mask_t = torch.from_numpy(np.ascontiguousarray(noise_np))[None, ...]
    del crop_rgb, noise_np

    ref_tensor = None
    if reference_image is not None:
        ref_np = np.asarray(reference_image, dtype=np.float32) / 255.0
        ref_tensor = torch.from_numpy(np.ascontiguousarray(ref_np))[None, ...]
        del ref_np

    progress.update(0.06, "Models", "Loading Qwen Image 2.1 Turbo...", force=True)
    gen = retoucher()
    gen.ensure_models(progress, check)
    check()

    import nodes
    import comfy.utils
    from comfy_extras.nodes_qwen import TextEncodeQwenImage21

    clip = gen._ensure_clip()
    vae = gen._ensure_vae()
    model = gen._ensure_unet()

    progress.update(0.32, "Prompt", "Encoding prompt and crop (Qwen3-VL)...", force=True)
    encoder_images: dict[str, Any] = {"image_1": image_t}
    if ref_tensor is not None:
        encoder_images["image_2"] = ref_tensor
    depth_np = None
    depth_t = None
    if depth_for_model is not None:
        depth_np = np.asarray(depth_for_model, dtype=np.float32) / 255.0
        depth_t = torch.from_numpy(np.ascontiguousarray(depth_np))[None, ...]
        encoder_images["image_3"] = depth_t
        if "<image3>" not in full_prompt.lower() and "<image 3>" not in full_prompt.lower():
            full_prompt += " Use <image3> as a depth map to preserve the shape and spatial structure."
    positive, negative, _empty = TextEncodeQwenImage21.execute(
        clip, full_prompt, params.negative_prompt, vae=vae, resolution=0, images=encoder_images
    )
    check()

    progress.update(0.42, "Preparation", "Encoding crop to latent (VAE)...", force=True)
    latent = nodes.VAEEncode().encode(vae, image_t)[0]
    masked = nodes.SetLatentNoiseMask().set_mask(latent, mask_t)[0]
    check()

    progress.update(0.46, "Generation",
                    f"Qwen Image 2.1 Turbo: {params.steps} steps, seed {params.seed}...", force=True)
    sampling = {"active": True}

    def on_comfy_progress(value, total, preview=None, node_id=None):
        if sampling["active"] and total:
            done = min(1.0, float(value) / float(total))
            progress.update(0.46 + 0.40 * done, None, f"Sampling: step {int(min(value + 1, total))} of {int(total)}")

    comfy.utils.set_progress_bar_global_hook(on_comfy_progress)
    t_sample = time.perf_counter()
    try:
        sampled = nodes.KSamplerAdvanced().sample(
            model, "enable", int(params.seed), int(params.steps), float(params.cfg),
            params.sampler, params.scheduler, positive, negative, masked,
            0, 10000, "disable",
        )[0]
    finally:
        sampling["active"] = False
    sample_seconds = time.perf_counter() - t_sample
    check()
    log.info("Retouch sampled %d steps in %.1fs", params.steps, sample_seconds)

    progress.update(0.92, "Result", "Decoding and projecting crop back onto the view...", force=True)
    decoded = nodes.VAEDecode().decode(vae, sampled)[0]
    raw = decoded[0].clamp(0.0, 1.0).detach().cpu().float().numpy()[..., :3] * 255.0
    gen_np = raw.astype(np.float32)
    del decoded, raw, sampled, latent, masked, positive, negative, image_t, mask_t, ref_tensor, depth_t, depth_np

    # Цветовая стабилизация: Qwen иногда сдвигает яркость/баланс всего фрагмента.
    # Сравниваем нетронутый контекст вне маски с исходным кропом и переносим
    # найденный сдвиг на весь результат (в пределах разумного, ±28 уровней).
    color_shift = [0.0, 0.0, 0.0]
    noise_l = np.asarray(noise_mask, dtype=np.float32)
    context = noise_l < 4.0
    if int(context.sum()) > int(params.size) * int(params.size) * 0.05:
        orig_np = np.asarray(crop_for_model, dtype=np.float32)
        delta = orig_np[context].mean(axis=0) - gen_np[context].mean(axis=0)
        delta = np.clip(delta, -28.0, 28.0)
        if float(np.abs(delta).max()) > 0.5:
            gen_np = np.clip(gen_np + delta, 0.0, 255.0)
            color_shift = [round(float(value), 2) for value in delta]
            log.info("Retouch colour match: shift=%s", color_shift)

    generated_crop = Image.fromarray((gen_np + 0.5).astype(np.uint8))
    del gen_np

    result = compose_view(view, generated_crop, crop_mask, box)
    result.save(result_path)
    check()
    progress.update(1.0, "Complete", "Area repainted", force=True)
    if emit is not None:
        emit({"type": "retouch_preview", "id": request_id, "kind": "result", "path": str(result_path)})

    seconds = round(time.perf_counter() - t0, 2)
    info = {
        "image": str(result_path),
        "crop": str(crop_path),
        "mask": str(mask_preview_path),
        "prompt": prompt,
        "full_prompt": full_prompt,
        "reference": params.reference,
        "seed": int(params.seed),
        "steps": int(params.steps),
        "size": int(params.size),
        "crop_box": [left, top, side, side],
        "view_size": [width, height],
        "mask_coverage": round(coverage, 4),
        "color_shift": color_shift,
        "seconds": seconds,
        "sample_seconds": round(sample_seconds, 2),
        "request_id": request_id,
    }
    log.info("Retouch done: %s (seed=%d, %d steps, %dpx crop, %.1fs, sample %.1fs)",
             result_path.name, params.seed, params.steps, params.size, seconds, sample_seconds)
    return info
