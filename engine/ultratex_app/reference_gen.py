"""Reference picture from an untextured mesh: depth map -> Z-Image Turbo or Qwen Image 2.1 Turbo.

Standalone port of the ComfyUI example workflow "Z-Image Turbo ControlNet"
(comfyui-blender): the selected camera view of the mesh is rendered to a depth map
with the same six-camera rig the texture pipeline uses, then either Z-Image Turbo
with Fun ControlNet Union (depth) or Qwen Image 2.1 Turbo with the depth map as an
image reference turns it into a picture for the user's prompt.

The generated PNG can then be used as the ordinary reference photo of the texture
pipeline (BiRefNet mask, per-view reference, ...).  Nothing here changes the
texture workflow itself.
"""
from __future__ import annotations

import gc
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

from . import boot, config, loaders

log = logging.getLogger("ultratex.reference")

# Same order as UltraTex's ViewPlan.names (contracts.py); the index matches the
# camera matrices of plan_views() and the "front" reference alignment.
REFERENCE_VIEWS: tuple[str, ...] = ("front", "left", "back", "right", "top", "bottom")


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class ReferenceGenParams:
    view: str = "front"
    prompt: str = ""
    seed: int = 0
    size: int = 1024          # square output (multiple of 64, 512..2048)
    steps: int = 9            # Z-Image Turbo is distilled for 8-9 steps
    cfg: float = 1.0          # Turbo runs without CFG (negative zeroed, like the workflow)
    strength: float = 0.75    # depth ControlNet strength
    shift: float = 3.0        # ModelSamplingAuraFlow shift
    sampler: str = "euler"
    scheduler: str = "simple"
    # Custom depth camera moved in the viewport (UltraTex-normalised mesh space,
    # centre at origin, model radius 0.5): (position xyz, quaternion xyzw in
    # three.js camera convention: camera looks down -Z, up +Y).  Replaces the
    # preset view when present.
    camera: tuple[tuple[float, float, float], tuple[float, float, float, float]] | None = None
    generator: str = "zimage"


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


def _camera_from_request(msg: dict):
    """Parse the optional custom depth camera (normalised mesh space)."""
    raw = msg.get("camera")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("Invalid depth camera")
    try:
        position = [float(v) for v in (raw.get("position") or ())]
        quaternion = [float(v) for v in (raw.get("quaternion") or ())]
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid depth camera") from error
    if len(position) != 3 or len(quaternion) != 4:
        raise ValueError("Depth camera requires position[3] and quaternion[4]")
    if not all(np.isfinite(position)) or not all(np.isfinite(quaternion)):
        raise ValueError("Depth camera contains non-numeric values")
    distance = float(np.linalg.norm(position))
    norm = float(np.linalg.norm(quaternion))
    if not (0.05 <= distance <= 50.0) or norm < 1e-6:
        raise ValueError("Depth camera has an invalid position or quaternion")
    return (
        (position[0], position[1], position[2]),
        tuple(v / norm for v in quaternion),
    )


def params_from_request(msg: dict) -> ReferenceGenParams:
    """Validate a runner `generate_reference` command."""
    generator = str(msg.get("generator") or "zimage").strip().lower()
    if generator not in ("zimage", "qwen"):
        raise ValueError(f"Unknown reference generator: {generator} (available: zimage, qwen)")
    camera = _camera_from_request(msg)
    raw_view = str(msg.get("view") or "front").strip().lower()
    if camera is not None:
        view = "custom"
    else:
        if raw_view == "custom":
            raise ValueError("Custom depth camera pose was not provided")
        if raw_view not in REFERENCE_VIEWS:
            raise ValueError(f"Unknown view: {raw_view} (available: {', '.join(REFERENCE_VIEWS)})")
        view = raw_view
    prompt = str(msg.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Prompt is empty: describe what should appear in the image")
    size = _as_int(msg.get("size"), 1024, 512, 2048)
    size = max(512, (size // 64) * 64)
    return ReferenceGenParams(
        generator=generator,
        view=view,
        prompt=prompt[:2000],
        seed=_as_int(msg.get("seed"), 0, 0, 2**63 - 1),
        size=size,
        steps=_as_int(
            msg.get("steps"), 8 if generator == "qwen" else 9,
            1, 40 if generator == "qwen" else 50,
        ),
        cfg=_as_float(msg.get("cfg"), 1.0, 0.0, 20.0),
        strength=_as_float(msg.get("strength"), 0.75, 0.0, 10.0),
        shift=_as_float(msg.get("shift"), 3.0, 0.0, 100.0),
        sampler=str(msg.get("sampler") or "euler"),
        scheduler=str(msg.get("scheduler") or "simple"),
        camera=camera,
    )


def view_index(view: str) -> int:
    view = (view or "front").strip().lower()
    if view not in REFERENCE_VIEWS:
        raise ValueError(f"Unknown view: {view}")
    return REFERENCE_VIEWS.index(view)


# --------------------------------------------------------------------------- #
# Progress / events
# --------------------------------------------------------------------------- #
class _Progress:
    def __init__(self, emit, started: float | None = None):
        self.emit = emit or (lambda _event: None)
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
            "type": "reference_progress",
            "fraction": round(self.fraction, 4),
            "stage": self.stage,
            "message": self.message,
            "elapsed": round(now - self.t0, 1),
        })


# --------------------------------------------------------------------------- #
# Depth map (the pipeline's calibrated six-camera rig, front = view 0)
# --------------------------------------------------------------------------- #
def _load_mesh_for_depth(path: Path):
    """Load a mesh into a native ComfyUI MESH without requiring UVs."""
    boot.boot()
    from comfy_api.latest import Types
    from vendor.ultra_tex import mesh_loader_v2 as ml

    src = ml._resolve_file(ml._CUSTOM, str(path))
    scene = ml._load_scene(src, "")
    v, f, _uv, n, _parts = ml._mesh_data(scene, False, src.suffix.lower())
    return Types.MESH(
        vertices=torch.from_numpy(v.copy()).unsqueeze(0),
        faces=torch.from_numpy(f.copy()).unsqueeze(0),
        uvs=None,
        normals=torch.from_numpy(n.copy()).unsqueeze(0),
    )


def _camera_view_matrix(camera) -> np.ndarray:
    """World-to-camera 4x4 for a three.js-style camera pose (normalised mesh space).

    `camera` = (position xyz, quaternion xyzw) with the camera looking down -Z and
    up +Y, exactly the pose the viewport shows for its virtual depth camera.
    """
    position, quaternion = camera
    x, y, z, w = (float(v) for v in quaternion)
    # Camera -> world rotation (same convention as three.js Quaternion / Matrix4).
    rotation = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)
    point = np.asarray(position, dtype=np.float64)
    view = np.eye(4, dtype=np.float64)
    view[:3, :3] = rotation.T
    view[:3, 3] = -(rotation.T @ point)
    return view.astype(np.float32)


def render_depth(mesh_path: Path | str, view: str, size: int, policy,
                 output_path: Path | None = None, camera=None) -> tuple[np.ndarray, dict]:
    """Render one calibrated view as a grayscale depth map (near = white, background = black).

    Uses the same `prepare_geometry` + `plan_views` + OpenGL `Renderer` as the
    texture pipeline's normal G-buffer, so the generated picture lines up with
    the camera the texture generator expects for that view.  When `camera` is
    given (custom virtual camera moved in the viewport, normalised mesh space),
    its pose replaces the preset view matrix instead.
    """
    from vendor.ultra_tex import simple as S
    from vendor.ultra_tex.core.geometry import prepare_geometry
    from vendor.ultra_tex.core.render import Renderer

    custom = camera is not None
    index = 0 if custom else view_index(view)
    label = "custom camera" if custom else f"view “{view}”"
    size = int(size)
    t = time.perf_counter()
    mesh = _load_mesh_for_depth(Path(mesh_path))
    # Same normal policy as the texture pipeline's mesh (authored / crease normals kept).
    context, _report = prepare_geometry(mesh, policy=policy, normal_mode="preserve")
    del mesh
    if custom:
        matrix = _camera_view_matrix(camera)
    else:
        plan = S._utx1_calibrated_plan(context, size, size, 0.0, "original", 0.0, 0)
        matrix = plan.matrices[index]
    with Renderer(context) as renderer:
        nd, _ = renderer.draw(size, size, matrix)
    del context
    depth = np.asarray(nd[..., 3], dtype=np.float32)  # view-space distance (0 = background)
    mask = depth > 0
    coverage = float(mask.mean())
    if not mask.any() or coverage < 0.0005:
        if custom:
            raise ValueError("The model is outside the depth camera view — aim it at the model or select Reset to Front")
        raise ValueError(f"The model is not visible from “{view}” — choose another view")
    values = depth[mask]
    near = float(np.percentile(values, 1.0))
    far = float(np.percentile(values, 99.9))
    normalized = np.clip((far - depth) / max(far - near, 1e-6), 0.0, 1.0)
    normalized[~mask] = 0.0
    gray = (normalized * 255.0 + 0.5).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(output_path)
    info = {
        "view": view,
        "view_index": index,
        "custom_camera": custom,
        "size": size,
        "coverage": round(coverage, 4),
        "seconds": round(time.perf_counter() - t, 2),
    }
    return rgb, info


# --------------------------------------------------------------------------- #
# Z-Image Turbo + Fun ControlNet models
# --------------------------------------------------------------------------- #
def _load_zimage_controlnet(path: Path | str):
    """Mirror of comfy_extras.nodes_model_patch.ModelPatchLoader for the Z-Image Fun ControlNet."""
    import comfy.ldm.lumina.controlnet
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.ops
    import comfy.storage
    import comfy.utils
    from comfy_extras.nodes_model_patch import z_image_convert

    sd, _metadata = comfy.utils.load_torch_file(str(path), safe_load=True, return_metadata=True)
    dtype = comfy.utils.weight_dtype(sd)
    if "control_all_x_embedder.2-1.weight" not in sd:
        raise ValueError(f"Unexpected ControlNet format: {path}")
    sd = z_image_convert(sd)
    cfg: dict[str, Any] = {}
    if "control_layers.4.adaLN_modulation.0.weight" not in sd:
        cfg.update(n_control_layers=3, additional_in_dim=17, refiner_control=True)
    if "control_layers.14.adaLN_modulation.0.weight" in sd:
        cfg.update(n_control_layers=15, additional_in_dim=17, refiner_control=True)
        ref_weight = sd.get("control_noise_refiner.0.after_proj.weight")
        if ref_weight is not None and torch.count_nonzero(ref_weight) == 0:
            cfg["broken"] = True
    model = comfy.ldm.lumina.controlnet.ZImage_Control(
        device=mm.unet_offload_device(), dtype=dtype, operations=comfy.ops.manual_cast, **cfg
    )
    patcher = comfy.model_patcher.CoreModelPatcher(
        model,
        load_device=mm.get_torch_device(),
        offload_device=mm.unet_offload_device(),
        fast_disk=comfy.storage.state_dict_fast_disk(sd),
    )
    model.load_state_dict(sd, assign=patcher.is_dynamic())
    return patcher


class ReferenceGenerator:
    """Lazily loads Z-Image Turbo + ControlNet for one generation request."""

    def __init__(self):
        self._clip = None
        self._vae = None
        self._unet = None
        self._controlnet = None
        self._cond_cache: "OrderedDict[str, Any]" = OrderedDict()

    # -- models ------------------------------------------------------------ #
    def _ensure_clip(self):
        if self._clip is None:
            boot.boot()
            import folder_paths
            import comfy.sd

            self._clip = comfy.sd.load_clip(
                ckpt_paths=[str(config.model_path("zimage_clip"))],
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
                clip_type=comfy.sd.CLIPType.LUMINA2,
            )
        return self._clip

    def _ensure_vae(self):
        if self._vae is None:
            self._vae = loaders.load_vae(config.model_path("zimage_vae"))
        return self._vae

    def _ensure_unet(self):
        if self._unet is None:
            boot.boot()
            import comfy.sd

            self._unet = comfy.sd.load_diffusion_model(str(config.model_path("zimage_unet")))
        return self._unet

    def _ensure_controlnet(self):
        if self._controlnet is None:
            self._controlnet = _load_zimage_controlnet(config.model_path("zimage_controlnet"))
        return self._controlnet

    def loaded(self) -> bool:
        return self._unet is not None

    def ensure_models(self, progress: _Progress | None = None, check: Callable[[], None] | None = None):
        step = (lambda: None) if check is None else check
        if progress is not None:
            progress.update(0.15, "Models", "Z-Image Turbo: Qwen3-4B text encoder...", force=True)
        self._ensure_clip()
        step()
        if progress is not None:
            progress.update(0.19, "Models", "Z-Image Turbo: VAE (Flux)...", force=True)
        self._ensure_vae()
        step()
        if progress is not None:
            progress.update(0.23, "Models", "Z-Image Turbo: UNet fp8...", force=True)
        self._ensure_unet()
        step()
        if progress is not None:
            progress.update(0.27, "Models", "Z-Image Turbo: ControlNet Union (depth)...", force=True)
        self._ensure_controlnet()
        step()

    # -- conditioning ------------------------------------------------------ #
    def encode_prompt(self, prompt: str):
        """CLIPTextEncode with the Z-Image tokenizer; cached for the last few prompts."""
        import nodes

        text = (prompt or "").strip()
        cached = self._cond_cache.get(text)
        if cached is not None:
            self._cond_cache.move_to_end(text)
            return cached
        cond = nodes.CLIPTextEncode().encode(self._ensure_clip(), text)[0]
        self._cond_cache[text] = cond
        while len(self._cond_cache) > 4:
            self._cond_cache.popitem(last=False)
        return cond

    def release(self) -> None:
        """Drop the cached Z-Image models and return their VRAM before a texture run."""
        had_models = any(
            item is not None for item in (self._clip, self._vae, self._unet, self._controlnet)
        )
        self._cond_cache.clear()
        self._clip = None
        self._vae = None
        self._unet = None
        self._controlnet = None
        gc.collect()
        if had_models:
            if torch.cuda.is_available():
                try:
                    import comfy.model_management as mm

                    mm.unload_all_models()
                    mm.soft_empty_cache()
                except Exception:  # noqa: BLE001
                    torch.cuda.empty_cache()
            else:
                try:
                    import comfy.model_management as mm

                    mm.unload_all_models()
                except Exception:  # noqa: BLE001
                    pass
            gc.collect()
            log.info("Z-Image reference models released")


_GENERATOR: ReferenceGenerator | None = None


def generator() -> ReferenceGenerator:
    global _GENERATOR
    if _GENERATOR is None:
        _GENERATOR = ReferenceGenerator()
    return _GENERATOR


def release() -> None:
    global _GENERATOR
    if _GENERATOR is not None:
        _GENERATOR.release()


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def _next_paths(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    highest = 0
    for path in root.glob("ref_*.png"):
        match = re.match(r"ref_(\d+)_\.png$", path.name)
        if match:
            highest = max(highest, int(match.group(1)))
    index = highest + 1
    return root / f"ref_{index:05d}_.png", root / f"depth_{index:05d}_.png"


def generate(mesh_path: Path | str, params: ReferenceGenParams, emit=None,
             should_cancel: Callable[[], bool] | None = None) -> dict:
    """Render a depth map and generate a reference with the selected model."""
    prompt = (params.prompt or "").strip()
    if not prompt:
        raise ValueError("Prompt is empty: describe what should appear in the image")
    custom = params.camera is not None
    if not custom:
        view_index(params.view)
    t0 = time.perf_counter()
    progress = _Progress(emit, t0)

    def check() -> None:
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Reference generation cancelled")

    check()
    root = config.CACHE_DIR / "refgen"
    image_path, depth_path = _next_paths(root)
    view_label = "custom camera (viewport)" if custom else f"view “{params.view}”"

    # 1. Depth map of the selected view (or of the custom viewport camera).
    progress.update(0.02, "Depth", f"Rendering depth map: {view_label}, {params.size}px...", force=True)
    boot.boot()
    from vendor.ultra_tex.core.contracts import RuntimePolicy

    spill = config.CACHE_DIR / "refgen_spill"
    spill.mkdir(parents=True, exist_ok=True)
    policy = RuntimePolicy(str(spill))
    depth_rgb, depth_info = render_depth(
        mesh_path, params.view, params.size, policy, depth_path, camera=params.camera
    )
    check()
    progress.update(0.12, "Depth", "Depth map ready", force=True)
    log.info("Depth map %s: %s%s coverage=%.3f in %.2fs",
             depth_path.name, view_label, " (custom camera)" if custom else "",
             depth_info["coverage"], depth_info["seconds"])
    if emit is not None:
        emit({"type": "reference_preview", "kind": "depth", "path": str(depth_path)})

    import nodes
    import comfy.model_management as mm
    import comfy.utils

    if params.generator == "qwen":
        from . import qwen_inpaint
        from comfy_extras.nodes_qwen import TextEncodeQwenImage21

        progress.update(0.12, "Models", "Loading Qwen Image 2.1 Turbo...", force=True)
        qwen = qwen_inpaint.retoucher()
        qwen.ensure_models(progress, check)
        clip = qwen._ensure_clip()
        vae = qwen._ensure_vae()
        model = qwen._ensure_unet()

        progress.update(0.32, "Prompt", "Encoding prompt and depth reference (Qwen3-VL)...", force=True)
        depth_tensor = torch.from_numpy(
            np.ascontiguousarray(depth_rgb, dtype=np.float32) / 255.0
        )[None, ...]
        qwen_prompt = (
            f"{prompt.rstrip(' .')}. Use the input image as a grayscale depth map and strict guide "
            "for the camera angle, silhouette, proportions, and object placement. Render a detailed "
            "full-color image instead of reproducing the gray map."
        )
        positive, negative, latent = TextEncodeQwenImage21.execute(
            clip, qwen_prompt, "", vae=vae, resolution=0, images={"image_1": depth_tensor}
        )
        del depth_tensor
        check()
        progress.update(0.5, "Depth Reference", "Depth map encoded as a Qwen image reference", force=True)
    else:
        # 2. Z-Image models (released by the runner after every request).
        gen = generator()
        gen.ensure_models(progress, check)
        from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
        from comfy_extras.nodes_model_patch import QwenImageDiffsynthControlnet

        # 3. Conditioning: positive prompt, negative zeroed (CFG stays off for Turbo).
        progress.update(0.32, "Prompt", "Encoding prompt (Qwen3-4B)...", force=True)
        positive = gen.encode_prompt(prompt)
        negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
        check()
        vae = gen._ensure_vae()

        # 4. Depth ControlNet + AuraFlow shift, exactly like the ComfyUI workflow.
        progress.update(0.5, "ControlNet", "Applying depth ControlNet...", force=True)
        depth_tensor = torch.from_numpy(np.ascontiguousarray(depth_rgb, dtype=np.float32) / 255.0)[None, ...]
        patched = QwenImageDiffsynthControlnet().diffsynth_controlnet(
            gen._ensure_unet(), gen._ensure_controlnet(), vae, depth_tensor, float(params.strength)
        )[0]
        model = ModelSamplingAuraFlow().patch_aura(patched, float(params.shift))[0]
        del patched, depth_tensor
        check()

        latent = {
            "samples": torch.zeros(
                [1, 16, params.size // 8, params.size // 8],
                device=mm.intermediate_device(),
                dtype=mm.intermediate_dtype(),
            ),
            "downscale_ratio_spacial": 8,
        }

    # 5. Sampling.
    progress.update(0.55, "Generation",
                    f"{'Qwen Image 2.1 Turbo' if params.generator == 'qwen' else 'Z-Image Turbo'}: "
                    f"{params.steps} steps, seed {params.seed}...", force=True)
    sampling = {"active": True}

    def on_comfy_progress(value, total, preview=None, node_id=None):
        if sampling["active"] and total:
            done = min(1.0, float(value) / float(total))
            progress.update(0.55 + 0.35 * done, None,
                            f"Sampling: step {int(min(value + 1, total))} of {int(total)}")

    comfy.utils.set_progress_bar_global_hook(on_comfy_progress)
    t_sample = time.perf_counter()
    try:
        sampled = nodes.KSampler().sample(
            model, int(params.seed), int(params.steps), float(params.cfg),
            params.sampler, params.scheduler, positive, negative, latent, denoise=1.0,
        )[0]
    finally:
        sampling["active"] = False
    sample_seconds = time.perf_counter() - t_sample
    check()
    del model, latent

    # 6. VAE decode and save.
    progress.update(0.92, "Decoding", "Decoding (VAE)...", force=True)
    images = nodes.VAEDecode().decode(vae, sampled)[0]
    array = (images[0].clamp(0.0, 1.0).detach().cpu().float().numpy() * 255.0 + 0.5).astype(np.uint8)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(image_path)
    del images, array, sampled
    progress.update(1.0, "Complete", "Reference generated", force=True)

    seconds = round(time.perf_counter() - t0, 2)
    info = {
        "type": "reference_preview", "kind": "result", "path": str(image_path),
    }
    if emit is not None:
        emit(info)
    result = {
        "image": str(image_path),
        "depth": str(depth_path),
        "view": params.view,
        "generator": params.generator,
        "custom_camera": bool(custom),
        "prompt": prompt,
        "seed": int(params.seed),
        "size": int(params.size),
        "seconds": seconds,
        "sample_seconds": round(sample_seconds, 2),
        "depth_seconds": depth_info["seconds"],
    }
    log.info("Reference generated: %s (generator=%s, view=%s%s, %dx%d, %.1fs, sample %.1fs)",
             image_path.name, params.generator, params.view, ", custom camera" if custom else "",
             params.size, params.size, seconds, sample_seconds)
    return result
