"""Standalone port of the ComfyUI UltraTex workflow (MostAadTech_UltraTex_8k_new).

Every stage mirrors the execute() body of the corresponding ComfyUI node, but
calls the vendored UltraTex core modules and the installed ComfyUI library
directly (no server, no prompt queue, no web UI).  Default parameters are the
widget values saved in the user's workflow.
"""
from __future__ import annotations

import gc
import json
import logging
import shutil
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from . import boot, config, loaders

log = logging.getLogger("ultratex.pipeline")

Event = Callable[[dict], None]

VIEW_REFERENCE_INDICES = {
    "back": 2,
    "character_left_side": 3,
    "character_right_side": 1,
    "top": 4,
    "bottom": 5,
}


def _noop(event: dict) -> None:
    return None


# (key, Russian label, weight in the overall progress bar)
STAGES: tuple[tuple[str, str, float], ...] = (
    ("load_mesh", "Loading model", 0.01),
    ("unwrap", "UV Unwrap (comfy_gpu)", 0.07),
    ("reference", "Reference and mask (BiRefNet)", 0.03),
    ("prepare", "Texture preparation (G-buffer 4096)", 0.05),
    ("gen_albedo", "Albedo generation (10 views)", 0.27),
    ("gen_mr", "Roughness/Metallic generation (6 views)", 0.17),
    ("enhance", "View enhancement (RealESR)", 0.15),
    ("bake", "4096 bake and GLB export", 0.25),
)


# --------------------------------------------------------------------------- #
# Parameters (workflow defaults)
# --------------------------------------------------------------------------- #
@dataclass
class PrepareParams:
    atlas_size: int = 4096
    uv_mode: str = "comfy_gpu"
    uv_padding: int = 16
    alignment: str = "center"
    mask_polarity: str = "foreground"
    normal_mode: str = "auto_smooth"
    normal_view_resolution: int = 4096
    camera_fit: str = "original"
    image_margin_percent: float = 0.0
    image_padding_pixels: int = 0
    reference_zoom: float = 1.0
    # ImageTransformKJ (2496x2496, lanczos, pad_edge/clamp, centred)
    reference_size: int = 2496


@dataclass
class GenerateParams:
    lora_name: str = "ultratex_flux2.safetensors"
    lora_strength: float = 1.0
    decoder_name: str = "ultratex_flux2_decoder.pt"
    task: str = "albedo"
    view_resolution: int = 2048
    view_count: int = 10
    seed: int = 0
    steps: int = 4
    guidance: float = 4.0
    denoise: float = 1.0
    sparse_retention: float = 0.20
    extra_angle_mode: str = "guided"
    extra_denoise: float = 1.0
    extra_steps: int = 4
    tiled_decode: bool = True
    refine_denoise: float = 0.0
    refine_steps: int = 1
    fast_decode: bool = True
    guide_atlas_resolution: str = "auto"


def default_mr_params() -> GenerateParams:
    return GenerateParams(
        lora_name="ultratex_flux2_mr.safetensors",
        task="mr",
        view_count=6,
    )


@dataclass
class EnhanceParams:
    enabled: bool = True
    crop: bool = True
    padding_percent: float = 0.0
    square_crop: bool = False
    mask_mode: str = "geometry"
    upscaler: str = "Comfy upscale model"
    target: str = "Native model scale"
    strength: float = 1.0
    vram_mode: str = "Adaptive"
    seed: int = 0
    debug_preview: bool = False
    upscale_model: str = "realesr-general-x4v3.pth"


@dataclass
class BakeParams:
    texture_size: int = 4096
    upscale_mode: str = "Quality"
    device: str = "auto"
    completion: str = "surface_fill"
    filename_prefix: str = "ultratex/textured"


@dataclass
class PipelineParams:
    prepare: PrepareParams = field(default_factory=PrepareParams)
    albedo: GenerateParams = field(default_factory=GenerateParams)
    mr: GenerateParams = field(default_factory=default_mr_params)
    enhance: EnhanceParams = field(default_factory=EnhanceParams)
    bake: BakeParams = field(default_factory=BakeParams)
    prompt: str = ""  # optional text prompt (workflow default: empty)
    generate_mr: bool = True  # False -> albedo-only pass/bake (no metallic/roughness maps)


# --------------------------------------------------------------------------- #
# Progress
# --------------------------------------------------------------------------- #
class Progress:
    """Maps stage-local progress to an overall fraction and emits events."""

    def __init__(self, emit: Event | None = None):
        self.emit = emit or _noop
        self.labels = {key: label for key, label, _ in STAGES}
        self.weights = [(key, weight) for key, _, weight in STAGES]
        self.stage: str | None = None
        self.stage_fraction = 0.0
        self.message = ""
        self.started = time.perf_counter()
        self._last_sent = 0.0

    def begin(self, stage: str, message: str = "") -> None:
        self.stage = stage
        self.stage_fraction = 0.0
        self.message = message
        self._emit(force=True)

    def update(self, fraction: float, message: str | None = None) -> None:
        self.stage_fraction = max(0.0, min(1.0, float(fraction)))
        if message is not None:
            self.message = message
        self._emit()

    def log(self, message: str) -> None:
        self.message = message
        self._emit(force=True)

    def overall(self) -> float:
        total = 0.0
        for key, weight in self.weights:
            if key == self.stage:
                return total + weight * self.stage_fraction
            total += weight
        return total

    def _emit(self, force: bool = False) -> None:
        now = time.perf_counter()
        overall = self.overall()
        if not force and now - self._last_sent < 0.2 and overall < 0.9999:
            return
        self._last_sent = now
        self.emit(
            {
                "type": "progress",
                "stage": self.stage,
                "label": self.labels.get(self.stage, ""),
                "fraction": round(overall, 5),
                "stage_fraction": round(self.stage_fraction, 5),
                "message": self.message,
                "elapsed": round(now - self.started, 2),
            }
        )


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def memory_clean() -> None:
    """ComfyUI-Memory-Cleaner's MemoryCleaner node (VRAM + RAM pass-through)."""
    try:
        import comfy.model_management as mm

        mm.unload_all_models()
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        try:
            import comfy.model_management as mm

            mm.soft_empty_cache()
        except Exception:  # noqa: BLE001
            torch.cuda.empty_cache()


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def save_image_tensor(image: torch.Tensor | np.ndarray, path: Path) -> str:
    """Save a BHWC [0,1] tensor / HWC numpy array as PNG."""
    from PIL import Image

    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().float().numpy()
    else:
        arr = np.asarray(image)
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    # A batch of frames (e.g. _preview_normals -> (N, H, W, 3)): tile into a grid.
    if arr.ndim == 4 and arr.shape[-1] in (1, 3, 4):
        count = int(arr.shape[0])
        if count > 1:
            columns = min(3, count)
            rows = (count + columns - 1) // columns
            h, w, c = arr.shape[1:]
            grid = np.zeros((rows * h, columns * w, c), dtype=arr.dtype)
            for index in range(count):
                y = (index // columns) * h
                x = (index % columns) * w
                grid[y:y + h, x:x + w] = arr[index]
            arr = grid
        else:
            arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] not in (1, 3, 4) and arr.shape[0] in (1, 3, 4):
        arr = np.moveaxis(arr, 0, -1)
    arr = np.clip(arr.astype(np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(arr)).save(path)
    return str(path)


# --------------------------------------------------------------------------- #
# Reference image (LoadImage -> ImageTransformKJ 2496x2496 pad_edge)
# --------------------------------------------------------------------------- #
def load_image_file(path: Path | str) -> torch.Tensor:
    """ComfyUI LoadImage's IMAGE output: one RGB float32 tensor in 0..1."""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(path))
    rgb = img.convert("RGB")
    arr = np.array(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None]


def load_view_reference(path: Path | str) -> torch.Tensor:
    """Load a single RGB/RGBA view reference, preserving real transparency."""
    from PIL import Image, ImageOps

    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened)
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        arr = np.asarray(image.convert("RGBA" if has_alpha else "RGB"), dtype=np.float32).copy() / 255.0
    return torch.from_numpy(arr)[None]


def resize_reference(image: torch.Tensor, size: int = 2496, method: str = "lanczos",
                     pad_x: float = 0.5, pad_y: float = 0.5) -> torch.Tensor:
    """ImageTransformKJ(target 2496x2496, lanczos, keep_proportion=pad_edge/clamp)."""
    import torch.nn.functional as F
    from comfy.utils import common_upscale

    _, h, w, _ = image.shape
    tw = th = int(size)
    ratio = min(tw / w, th / h)
    scale_w, scale_h = round(w * ratio), round(h * ratio)
    samples = common_upscale(image.movedim(-1, 1), scale_w, scale_h, method, "disabled")
    resized = samples.movedim(1, -1)
    pad_left = round((tw - scale_w) * pad_x)
    pad_top = round((th - scale_h) * pad_y)
    pad_right = tw - pad_left - scale_w
    pad_bottom = th - pad_top - scale_h
    # pad_edge with edge_mode="clamp" == edge replication (KJ _apply_padding)
    padded = F.pad(
        resized.movedim(-1, 1), (pad_left, pad_right, pad_top, pad_bottom), mode="replicate"
    ).movedim(1, -1)
    return padded.contiguous()


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class UltraTexEngine:
    """Holds pipeline state and lazily loaded models for one run."""

    def __init__(self, params: PipelineParams | None = None, emit: Event | None = None,
                 spill_dir: Path | str | None = None,
                 dump_dir: Path | str | None = None, keep_spill: bool = False):
        self.p = params or PipelineParams()
        self.progress = Progress(emit)
        self.emit = emit or _noop
        self.spill_dir = Path(spill_dir) if spill_dir else None
        self.dump_dir = Path(dump_dir) if dump_dir else None
        self.keep_spill = keep_spill

        self._runtime = None
        self._sub: tuple[float, float] | None = None
        self._sub_last = 0.0
        self._base_model = None
        self._vae = None
        self._decoder = None
        self._positive = None
        self._negative = None
        self._bg_model = None
        self._upscaler = None
        self._mask_coverage = None
        self._preserve_normals = False
        self._notices: list[str] = []  # user-facing notes (e.g. automatic view-resolution fallback)

    # -- infrastructure ---------------------------------------------------- #
    def _check_cancel(self) -> None:
        boot.boot()
        import comfy.model_management as mm

        mm.throw_exception_if_processing_interrupted()

    def comfy_progress(self, value: float, total: float) -> None:
        """Global ComfyUI ProgressBar hook (sampling steps, tiled upscale...).

        ComfyUI restarts value/total for every view/tile, so clamp to a monotonic floor.
        """
        if self._sub is not None and total:
            a, b = self._sub
            mapped = a + (b - a) * min(1.0, float(value) / float(total))
            self._sub_last = max(self._sub_last, mapped)
            self.progress.update(self._sub_last)

    def _runtime_policy(self):
        if self._runtime is not None:
            return self._runtime
        boot.boot()
        import folder_paths
        from vendor.ultra_tex.core.contracts import RuntimePolicy
        from vendor.ultra_tex.core.runtime import default_spill_directory, remove_stale_sessions

        output_dir = folder_paths.get_output_directory()
        remove_stale_sessions(output_dir)
        if self.spill_dir is not None:
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            self._runtime = RuntimePolicy(str(self.spill_dir.resolve()))
        else:
            self._runtime = RuntimePolicy(str(default_spill_directory(output_dir)))
        return self._runtime

    def _dump(self, name: str, value: Any) -> None:
        if self.dump_dir is not None:
            _json_dump(self.dump_dir / "reports" / f"{name}.json", value)

    # -- models ------------------------------------------------------------ #
    def _ensure_unet(self):
        if self._base_model is None:
            self.progress.log("Loading FLUX.2 Klein 9B (GGUF Q4_0)...")
            self._base_model = loaders.load_gguf_unet(config.model_path("unet_gguf"))
        return self._base_model

    def _ensure_vae(self):
        if self._vae is None:
            self.progress.log("Loading FLUX.2 VAE...")
            self._vae = loaders.load_vae(config.model_path("vae"))
        return self._vae

    def _ensure_conditioning(self):
        if self._positive is None:
            prompt = (getattr(self.p, "prompt", "") or "").strip()
            if prompt:
                self.progress.log("Encoding text prompt (Qwen3-8B)...")
                self._positive = loaders.load_text_conditioning(prompt)
                self._negative = loaders.load_text_conditioning("")
            else:
                self.progress.log("Loading conditioning (Qwen3-8B)...")
                self._positive = loaders.load_conditioning()
                self._negative = self._positive
        return self._positive, self._negative

    def _ensure_upscaler(self):
        if self._upscaler is None:
            name = self.p.enhance.upscale_model
            path = config.model_path("upscaler") if name == Path(config.MODELS["upscaler"]).name \
                else config.MODELS_DIR / "upscale_models" / name
            self._upscaler = loaders.load_upscale_model(path)
        return self._upscaler

    def unload_generation_models(self) -> None:
        """Free UNet / VAE / decoder / LoRA patches (MemoryCleaner nodes 82/84)."""
        self._decoder = None
        self._vae = None
        self._base_model = None
        self._bg_model = None
        self._positive = None
        self._negative = None
        memory_clean()

    def close(self) -> None:
        self._upscaler = None
        self.unload_generation_models()
        if self.spill_dir is not None and not self.keep_spill:
            shutil.rmtree(self.spill_dir, ignore_errors=True)
        self._runtime = None

    # -- stages ------------------------------------------------------------ #
    def load_mesh(self, path: Path | str):
        self.progress.begin("load_mesh", "Importing model...")
        boot.boot()
        from comfy_api.latest import Types
        from vendor.ultra_tex import mesh_loader_v2 as ml

        t = time.perf_counter()
        pp = self.p.prepare
        keep_uv = pp.uv_mode == "keep_existing"
        src = ml._resolve_file(ml._CUSTOM, str(path))
        scene = ml._load_scene(src, "")
        # Authored NORMAL data is kept verbatim; files without it get angle-based
        # smoothing-group normals in _mesh_data.  Either way the loader output is
        # already the final shading normal set, so prepare() must NOT run the
        # welding "auto_smooth" step: on low-poly hard-surface meshes it mixes
        # flat-cap normals with the cylinder side (pinwheel/over-smoothed look).
        authored_normals = ml.has_authored_normals(scene)
        self._preserve_normals = True
        # keep_existing needs the UVs from the file; otherwise UVs are rebuilt
        # by the unwrap stage (workflow node 53 copy_uvs=False).
        try:
            v, f, uv, n, parts = ml._mesh_data(scene, keep_uv, src.suffix.lower())
        except ValueError as error:
            if keep_uv:
                raise ValueError(
                    "No usable UV coordinates found. Choose “Repack (comfy_gpu)” "
                    "or export the model with UVs."
                ) from error
            raise
        mesh = Types.MESH(
            vertices=torch.from_numpy(v.copy()).unsqueeze(0),
            faces=torch.from_numpy(f.copy()).unsqueeze(0),
            uvs=torch.from_numpy(uv.copy()).unsqueeze(0) if uv is not None else None,
            normals=torch.from_numpy(n.copy()).unsqueeze(0),
        )
        log.info("Loaded mesh %s: %d verts, %d faces, %d part(s), authored normals=%s, uv=%s in %.2fs",
                 src.name, len(v), len(f), parts, authored_normals,
                 "from file" if keep_uv else "dropped for unwrap", time.perf_counter() - t)
        self.progress.update(1.0, f"Model: {len(v):,} vertices, {len(f):,} polygons")
        return mesh

    def unwrap(self, mesh):
        pp = self.p.prepare
        keep_uv = pp.uv_mode == "keep_existing"
        if keep_uv:
            self.progress.begin("unwrap", "UV: keeping original UVs from file...")
        else:
            self.progress.begin(
                "unwrap", f"UV unwrap ({pp.uv_mode}, {int(pp.atlas_size)} atlas)..."
            )
        from vendor.ultra_tex import simple as S

        self._check_cancel()
        t = time.perf_counter()
        mesh_uv = S._unwrap_mesh(mesh, pp.uv_mode, int(pp.atlas_size), int(pp.uv_padding))
        kept = keep_uv and mesh_uv.uvs is not None
        # Keeping the source UVs returns the mesh untouched (authored normals
        # intact).  Only the GPU unwrapper needs its collapsed normals repaired.
        if not kept:
            mesh_uv = self._repair_normals_after_unwrap(mesh_uv)
        elapsed = round(time.perf_counter() - t, 2)
        log.info("UV %s (%s) done in %.1fs", "kept from file" if kept else "unwrapped",
                 pp.uv_mode, elapsed)
        if self.dump_dir is not None:
            self._dump("unwrap", {
                "seconds": elapsed,
                "uv_mode": pp.uv_mode,
                "kept_original": bool(kept),
                "vertices": int(mesh_uv.vertices.shape[1]),
                "faces": int(mesh_uv.faces.shape[1]),
            })
        self.progress.update(1.0, "UVs from file kept" if kept else "UV unwrap complete")
        return mesh_uv

    @staticmethod
    def _repair_normals_after_unwrap(mesh_uv, angle_deg: float = 30.0):
        """Rebuild normals for the UV-unwrapped mesh from geometry smoothing groups.

        ComfyUI's GPU unwrapper welds coincident positions before charting and maps
        every output vertex back to one weld representative, so `normals[vmapping]`
        collapses split normals at a hard edge (flat cap vs cylinder side) onto the
        same value.  Recomputing area-weighted crease normals on the unwrapped mesh
        (cap/side groups separated at >30 deg edges) restores correct shading while
        keeping the unwrapped vertices and UVs unchanged.
        """
        from comfy_api.latest import Types
        from vendor.ultra_tex import mesh_loader_v2 as ml
        from vendor.ultra_tex.core.geometry import mesh_arrays

        v, f, uv, _old = mesh_arrays(mesh_uv)
        nv, nf, nuv, nn = ml._crease_split_mesh(v, f, uv, angle_deg)
        if uv is None:
            nuv = None
        return Types.MESH(
            vertices=torch.from_numpy(np.ascontiguousarray(nv, dtype=np.float32).copy()).unsqueeze(0),
            faces=torch.from_numpy(np.ascontiguousarray(nf, dtype=np.int32).copy()).unsqueeze(0),
            uvs=torch.from_numpy(np.ascontiguousarray(nuv, dtype=np.float32).copy()).unsqueeze(0) if nuv is not None else None,
            normals=torch.from_numpy(np.ascontiguousarray(nn, dtype=np.float32).copy()).unsqueeze(0),
        )

    def make_reference(self, path: Path | str):
        """LoadImage -> ImageTransformKJ -> BiRefNet RemoveBackground."""
        self.progress.begin("reference", "Preparing 2496×2496 reference and BiRefNet mask...")
        pp = self.p.prepare
        t = time.perf_counter()
        image = load_image_file(path)
        resized = resize_reference(image, pp.reference_size)
        if self.dump_dir is not None:
            path_ref = self.dump_dir / "previews" / "reference_2496.png"
            save_image_tensor(resized, path_ref)
            self.emit({"type": "preview", "kind": "reference_2496", "path": str(path_ref)})
        self.progress.update(0.3, "Reference resized; running BiRefNet...")
        self._check_cancel()
        if self._bg_model is None:
            self._bg_model = loaders.load_bg_removal(config.model_path("birefnet"))
        mask = loaders.remove_background(self._bg_model, resized)
        self._bg_model = None
        memory_clean()
        try:
            # Foreground share of the frame drives the token count of generation.
            self._mask_coverage = float((mask.detach().float().cpu() > 0.5).float().mean().item())
        except Exception:  # noqa: BLE001
            self._mask_coverage = None
        if self.dump_dir is not None:
            path_mask = self.dump_dir / "previews" / "reference_mask.png"
            save_image_tensor(mask[0], path_mask)
            self.emit({"type": "preview", "kind": "reference_mask", "path": str(path_mask)})
        log.info("Reference %s -> %s, mask %s in %.1fs",
                 Path(path).name, tuple(resized.shape), tuple(mask.shape), time.perf_counter() - t)
        self.progress.update(1.0, "Reference and mask ready")
        return resized, mask

    def prepare(self, mesh_uv, reference: torch.Tensor, mask: torch.Tensor,
                view_references: dict[str, str] | None = None):
        """UTXPrepareTextureV25.execute (without UI previews)."""
        self.progress.begin("prepare", "Preparing geometry and G-buffer 4096...")
        from vendor.ultra_tex import simple as S
        from vendor.ultra_tex.core.contracts import GBuffer
        from vendor.ultra_tex.core.render import render_gbuffers

        pp = self.p.prepare
        runtime = self._runtime_policy()
        t = time.perf_counter()
        normal_mode = "preserve" if self._preserve_normals else pp.normal_mode
        log.info("Prepare normals: mode=%s (authored or angle-based crease normals kept)", normal_mode)
        source = S.prepare_source(
            mesh_uv, reference, mask, pp.alignment, pp.mask_polarity, runtime, normal_mode
        )
        if view_references:
            unknown = set(view_references) - VIEW_REFERENCE_INDICES.keys()
            if unknown:
                raise ValueError(f"Unknown multiview reference(s): {', '.join(sorted(unknown))}")
            source = replace(source, view_references=tuple(
                (VIEW_REFERENCE_INDICES[name], load_view_reference(path), None)
                for name, path in view_references.items()
            ))
        log.info("prepare_source: %d verts, %d faces (%.1fs)",
                 len(source.context.vertices), len(source.context.faces), time.perf_counter() - t)
        self.progress.update(0.25, "Rendering G-buffer (6 views, 4096)...")
        self._check_cancel()
        size = int(pp.normal_view_resolution)
        plan = S._utx1_calibrated_plan(
            source.context, size, size, 0.0, pp.camera_fit,
            pp.image_margin_percent, pp.image_padding_pixels,
        )
        self._sub, self._sub_last = (0.25, 0.95), 0.25
        gb, render_report = render_gbuffers(source.context, plan, source.runtime)
        self._sub = None
        source = replace(
            source,
            normal_gbuffer=gb,
            normal_resolution=size,
            camera_fit=pp.camera_fit,
            image_margin_percent=float(pp.image_margin_percent),
            image_padding_pixels=int(pp.image_padding_pixels),
            reference_zoom=float(pp.reference_zoom),
        )
        if self.dump_dir is not None:
            normals = S._preview_normals(gb, 512)
            path_normals = self.dump_dir / "previews" / "normal_views.png"
            save_image_tensor(normals, path_normals)
            self.emit({"type": "preview", "kind": "normal_views", "path": str(path_normals)})
            self._dump("prepare", {
                "seconds": round(time.perf_counter() - t, 2),
                "vertices": len(source.context.vertices),
                "faces": len(source.context.faces),
                "render": render_report,
            })
        log.info("Prepare done in %.1fs; geometry_id=%s", time.perf_counter() - t, source.context.geometry_id[:12])
        self.progress.update(1.0, "G-buffer ready")
        return source

    # Token budget per GPU (empirical): 16 GB RTX 5080, total 16303 MB.
    #   6-view 2048px pass, reference 49% of frame: 48.8k target + 7.6k reference tokens -> works
    #     (sampling ~31 s/step, whole run ~9 min).
    #   Sphere/globe reference 74% of frame at 2048px: 76.8k + 11.5k tokens -> GPU memory overflows
    #     (14.6/16.3 GB), DynamicVRAM spills to shared memory, ~85 s/step (8.5 min for one pass).
    # The reference mask is packed into the token sequence at the same 16 px grid as the views,
    # for all six views plus the reference picture itself:
    #   tokens ~= 7 * (resolution / 16)^2 * mask_coverage.
    # Keep the total inside ~64k tokens on 16 GB so sampling stays on the GPU; linear in VRAM
    # above a fixed ~6.4 GB (Flux2 GGUF weights + VAE/decoder/LoRA + display/allocator).
    _AUTO_VIEW_RES_FIXED_MB = 6400.0
    _AUTO_VIEW_RES_TOKENS_PER_MB = 6.5

    def _estimated_total_tokens(self, resolution: int, coverage: float) -> int:
        grid = (int(resolution) // 16) ** 2
        return round(7 * grid * float(coverage)) + 512

    def _auto_view_resolution(self, task: str, requested: int) -> int:
        """Lower the view resolution when the reference fills the frame and would not fit VRAM.

        The generator packs the foreground mask of the reference into one token
        sequence: at 2048px six views give 98304 grid tokens, and a subject that
        fills half of the photo keeps ~49k of them (+ ~8k reference tokens).  On a
        16 GB card that still runs on the GPU, but a full-frame subject (~75% of
        the frame) needs ~88k tokens: the card runs out of VRAM, DynamicVRAM
        spills into shared memory and every sampling step becomes tens of times
        slower (measured: 85 s/step vs 31 s/step).  Peak extra memory is roughly
        0.32 MB per token, so pick the largest supported view resolution whose
        estimated token count stays inside the GPU budget.

        Enabled by default (`ULTX_AUTO_VIEW_RES=0` disables it and always uses
        the requested resolution).  The texture bake size is not affected.
        """
        import os

        if os.environ.get("ULTX_AUTO_VIEW_RES", "1").strip().lower() in ("0", "false", "off", "no"):
            return requested
        coverage = self._mask_coverage
        if coverage is None or coverage <= 0 or not torch.cuda.is_available():
            return requested
        try:
            total_mb = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**20
        except Exception:  # noqa: BLE001
            return requested
        budget_tokens = max(
            4096.0, (total_mb - self._AUTO_VIEW_RES_FIXED_MB) * self._AUTO_VIEW_RES_TOKENS_PER_MB
        )
        candidates = [int(requested)] + [res for res in (2048, 1024, 768, 512) if res < int(requested)]
        chosen = candidates[-1]
        for res in candidates:
            if res % 16 or res < 256:
                continue
            total_tokens = self._estimated_total_tokens(res, coverage)
            if total_tokens <= budget_tokens:
                chosen = res
                break
        if chosen != int(requested):
            log.warning(
                "[%s] reference covers %.0f%% of the frame; %dpx would need ~%d tokens "
                "(VRAM %.1f GB, budget ~%d): using %dpx",
                task, coverage * 100, int(requested),
                self._estimated_total_tokens(int(requested), coverage),
                total_mb / 1024, round(budget_tokens), chosen,
            )
        return chosen

    def _view_res_notice(self, task: str, requested: int, chosen: int) -> str:
        del task  # the notice is the same for Albedo and MR: one message per run
        coverage = self._mask_coverage or 0.0
        tokens = self._estimated_total_tokens(requested, coverage)
        return (
            f"Views: {chosen}px instead of {requested}px — reference covers "
            f"{coverage:.0%} of the frame, which would require ~{tokens / 1000:.0f}k tokens "
            f"at {requested}px and exceed available VRAM"
        )

    def generate(self, task: str, source):
        """UTXGenerateTextureViewsV23.execute for one task (albedo or mr)."""
        stage = "gen_albedo" if task == "albedo" else "gen_mr"
        self.progress.begin(stage, self.progress.labels[stage])
        boot.boot()
        import folder_paths  # noqa: F401  (used by vendored modules)
        from vendor.ultra_tex import simple as S
        from vendor.ultra_tex.core.bake import repair_atlas, bake_map, prepare_atlas
        from vendor.ultra_tex.core.conditions import (
            build_tokens, build_workset, encode_conditions, view_pictures_for, view_reference_init,
        )
        from vendor.ultra_tex.core.contracts import ViewCollection
        from vendor.ultra_tex.core.decode import decode_views
        from vendor.ultra_tex.core.guidance import guide_atlas_size, reproject_atlas
        from vendor.ultra_tex.core.models import apply_lora, foreground_decoder, validate_adapter_task
        from vendor.ultra_tex.core.sampling import sample_workset

        gp: GenerateParams = self.p.albedo if task == "albedo" else self.p.mr
        t0 = time.perf_counter()

        requested_res = int(gp.view_resolution)
        view_resolution = self._auto_view_resolution(task, requested_res)
        res_note = ""
        if self._mask_coverage is not None:
            res_note = f", reference {self._mask_coverage:.0%} of frame"
        if view_resolution != requested_res:
            notice = self._view_res_notice(task, requested_res, view_resolution)
            if notice not in self._notices:
                self._notices.append(notice)
                self.emit({"type": "notice", "message": notice})  # shown as a toast right away
            self.progress.update(0.01, f"Saving VRAM: {view_resolution}px views instead of {requested_res}px{res_note}...")
        else:
            self.progress.update(0.01, f"Cameras and G-buffer ({view_resolution}px{res_note})...")
        setup = S.setup_for_generation(source, view_resolution, int(gp.view_count))
        policy = setup.runtime
        self.progress.update(0.04, "Preparing models (LoRA, decoder)...")
        self._check_cancel()

        lora_key = "lora_mr" if task == "mr" else "lora_albedo"
        lora_path = config.model_path(lora_key) if gp.lora_name == Path(config.MODELS[lora_key]).name \
            else config.MODELS_DIR / "loras" / gp.lora_name
        validate_adapter_task(lora_path, task)
        decoder_path = config.model_path("decoder") if gp.decoder_name == Path(config.MODELS["decoder"]).name \
            else config.MODELS_DIR / "ultratex" / gp.decoder_name
        vae = self._ensure_vae()
        if self._decoder is None:
            self._decoder, dec_report = foreground_decoder(vae, decoder_path)
            self._dump(f"{task}_decoder", dec_report)
        decoder = self._decoder
        positive, negative = self._ensure_conditioning()
        if negative is positive:
            negative = positive  # workflow: same empty-prompt conditioning on both inputs -> CFG off
        base_model = self._ensure_unet()
        patched, _lora_info, lora_report = apply_lora(base_model, lora_path, task, float(gp.lora_strength))
        self._dump(f"{task}_lora", lora_report)
        self._check_cancel()

        # ---- first pass (0-degree rig: 6 tiles) --------------------------- #
        self.progress.update(0.08, "Encoding conditioning (VAE)...")
        first = setup.gbuffers[0]
        view_refs = view_pictures_for(setup, task)
        if view_refs:
            initial, keep_masks = view_reference_init(first, view_refs)
            conditions, enc_report = encode_conditions(
                vae, setup.reference, first, policy, init_images=initial, keep_masks=keep_masks
            )
            keep_steps = max(0, min(
                int(gp.steps), round(float(setup.view_reference_strength) * int(gp.steps))
            ))
            del initial, keep_masks
        else:
            conditions, enc_report = encode_conditions(vae, setup.reference, first, policy)
            keep_steps = -1
        self._dump(f"{task}_encode_first", enc_report)
        self._check_cancel()

        pack, tok_report = build_tokens(conditions, policy, keep_steps)
        self._dump(f"{task}_tokens_first", tok_report)
        workset = build_workset(pack, positive, negative, int(gp.seed), 1, task, policy)
        self.progress.update(0.14, f"Sampling: {int(gp.steps)} steps, {tok_report.get('target_tokens', '?')} tokens...")
        self._check_cancel()
        self._sub, self._sub_last = (0.14, 0.52), 0.14
        samples, sample_report = sample_workset(
            patched, workset, policy, int(gp.steps), float(gp.guidance), float(gp.denoise),
            "sparse", float(gp.sparse_retention),
        )
        self._sub = None
        self._dump(f"{task}_sample_first", sample_report)
        del workset, pack, conditions
        self._check_cancel()

        self.progress.update(0.53, "Decoding views (VAE)...")
        collection, decode_report = decode_views(
            decoder, samples, policy, bool(gp.tiled_decode), bool(gp.fast_decode)
        )
        self._dump(f"{task}_decode_first", decode_report)
        del samples

        # ---- second pass (45-degree rig, only for 10/12-view albedo) ------ #
        if len(setup.gbuffers) == 2:
            second = setup.gbuffers[1]
            guided = gp.extra_angle_mode == "guided" and task == "albedo"
            if guided:
                self.progress.update(0.62, "Building guide atlas for 45° pass...")
                temp_size = guide_atlas_size(first.plan.sample_size, gp.guide_atlas_resolution)
                log.info("[%s] Guided bridge atlas: %d (views remain %d)", task, temp_size, first.plan.sample_size)
                atlas, _ = prepare_atlas(setup.context, first, temp_size, policy)
                atlas_rgb, _, seen, conf, holes, _ = bake_map(
                    atlas, collection.sets[0], "base_color", policy,
                    gutter=0, blend_mode="detail_preserving",
                )
                guide_atlas, _, _ = repair_atlas(atlas_rgb, holes, atlas, "normal_aware_surface", 8)
                initial, protect = reproject_atlas(setup.context, second, guide_atlas, seen, conf)
                del guide_atlas, holes, atlas_rgb, seen, conf, atlas
                self._check_cancel()
                second_conditions, enc2 = encode_conditions(
                    vae, setup.reference, second, policy, init_images=initial, keep_masks=protect
                )
                del initial, protect
                actual_denoise = float(gp.extra_denoise)
                actual_steps = int(gp.extra_steps)
            else:
                second_conditions, enc2 = encode_conditions(vae, setup.reference, second, policy)
                actual_denoise = float(gp.denoise)
                actual_steps = int(gp.steps)
            self._dump(f"{task}_encode_second", enc2)
            self._check_cancel()

            second_pack, tok2 = build_tokens(second_conditions, policy)
            self._dump(f"{task}_tokens_second", tok2)
            second_workset = build_workset(
                second_pack, positive, negative, (int(gp.seed) + 1) % (2**63), 1, task, policy
            )
            self.progress.update(0.72, f"Sampling 45° pass: {actual_steps} steps...")
            self._check_cancel()
            self._sub, self._sub_last = (0.72, 0.86), 0.72
            second_samples, sample2 = sample_workset(
                patched, second_workset, policy, actual_steps, float(gp.guidance), actual_denoise,
                "sparse", float(gp.sparse_retention),
            )
            self._sub = None
            self._dump(f"{task}_sample_second", sample2)
            del second_workset, second_pack, second_conditions
            self._check_cancel()

            self.progress.update(0.87, "Decoding 45° views...")
            rotated, decode2 = decode_views(
                decoder, second_samples, policy, bool(gp.tiled_decode), bool(gp.fast_decode)
            )
            self._dump(f"{task}_decode_second", decode2)
            collection = ViewCollection(collection.sets + tuple(replace(vs, guided=guided) for vs in rotated.sets))
            del second_samples, rotated

        if float(gp.refine_denoise) > 0:
            log.warning("[%s] refine_denoise %.2f ignored: the refine pass is retired.", task, float(gp.refine_denoise))

        del patched
        gc.collect()
        if self.dump_dir is not None:
            self.dump_views_sheet(collection, self.dump_dir / "previews" / f"{task}_views.png")
            self._dump(f"{task}_generate", {
                "seconds": round(time.perf_counter() - t0, 2),
                "sets": len(collection.sets),
                "view_resolution": view_resolution,
                "view_resolution_requested": requested_res,
                "foreground_coverage": self._mask_coverage,
                "view_count": int(gp.view_count),
            })
        log.info("[%s] generation done in %.1fs (%d view sets)", task, time.perf_counter() - t0, len(collection.sets))
        self.progress.update(1.0, f"Complete: {task}")
        return collection, setup

    def dump_views_sheet(self, collection, path: Path) -> str:
        from vendor.ultra_tex.core.decode import contact_sheet, inspect_views

        batches, labels = [], []
        for i, vs in enumerate(collection.sets):
            active = getattr(vs.plan, "active_indices", tuple(range(6)))
            batches.append(inspect_views(collection, i, active, 512)[0])
            labels.extend(f"{'0' if i == 0 else '45'} deg - {vs.plan.names[vi]}" for vi in active)
        images = torch.cat(batches)
        sheet = contact_sheet(images, labels)
        save_image_tensor(sheet, path)
        self.emit({"type": "preview", "kind": path.stem, "path": str(path)})
        return str(path)

    def enhance(self, views, setup):
        """UTXIntelligentViewEnhancer.execute."""
        stage = "enhance"
        self.progress.begin(stage, self.progress.labels[stage])
        from vendor.ultra_tex import simple as S
        from vendor.ultra_tex.core.enhance import enhance_views

        ep = self.p.enhance
        S.validate_bake_branch(setup, views, "albedo")
        if not ep.enabled:
            self.progress.update(1.0, "Enhancement disabled")
            return views, {"stage": "intelligent_view_enhancer", "enabled": False}

        # MemoryCleaner node 82: unload diffusion models before the upscaler/bake.
        self.unload_generation_models()
        self._check_cancel()
        upscale_model = None
        if ep.upscaler == "Comfy upscale model":
            self.progress.update(0.03, "Loading RealESR model...")
            upscale_model = self._ensure_upscaler()
        self.progress.update(0.06, "Upscaling and cropping views...")
        t = time.perf_counter()
        self._sub, self._sub_last = (0.06, 0.96), 0.06
        try:
            enhanced, report = enhance_views(
                setup, views, ep.enabled, ep.crop, float(ep.padding_percent), ep.square_crop,
                ep.target, ep.upscaler, ep.mask_mode, None, float(ep.strength), ep.vram_mode,
                None, upscale_model, int(ep.seed), ep.debug_preview, bg_removal_model=None,
            )
        finally:
            self._sub = None
        if self.dump_dir is not None:
            self._dump("enhance", report)
            self.dump_views_sheet(enhanced, self.dump_dir / "previews" / "enhanced_views.png")
        log.info("[enhance] done in %.1fs (%d views, %d AI-upscaled)", time.perf_counter() - t,
                 report.get("processed_views", 0), report.get("ai_upscaled_views", 0))
        self.progress.update(1.0, "Views enhanced")
        return enhanced, report

    def bake(self, albedo_setup, albedo_views, mr_setup, mr_views, output_dir: Path | str | None = None):
        """UTXFastSurfaceTextureBaker.execute + SaveGLB (File3D branch)."""
        self.progress.begin("bake", self.progress.labels["bake"])
        from vendor.ultra_tex.fast_baker import run_fast_bake

        bp = self.p.bake
        self.progress.update(0.02, f"Baking surface ({bp.upscale_mode}, {bp.texture_size})...")
        t = time.perf_counter()
        mesh, glb, base_color, roughness, metallic, coverage, report_text = run_fast_bake(
            albedo_setup, albedo_views, texture_size=int(bp.texture_size), completion=bp.completion,
            upscale_mode=bp.upscale_mode, device=bp.device, mr_setup=mr_setup, mr_views=mr_views,
        )
        self.progress.update(0.9, "Saving GLB...")
        import folder_paths

        output_root = str(output_dir) if output_dir is not None else folder_paths.get_output_directory()
        folder, filename, counter, subfolder, prefix = folder_paths.get_save_image_path(bp.filename_prefix, output_root)
        ext = glb.format or "glb"
        out_path = Path(folder) / f"{filename}_{counter:05}_.{ext}"
        glb.save_to(str(out_path))

        try:
            report = json.loads(report_text)
        except Exception:  # noqa: BLE001
            report = {"raw": report_text}

        if self.dump_dir is not None:
            for name, tensor in (("base_color", base_color), ("roughness", roughness),
                                 ("metallic", metallic), ("coverage", coverage)):
                save_image_tensor(tensor, self.dump_dir / "bake" / f"{name}.png")
            self._dump("bake", report)
            self.emit({"type": "preview", "kind": "base_color",
                       "path": str(self.dump_dir / "bake" / "base_color.png")})
        log.info("[bake] %s saved (%.1f MB) in %.1fs", out_path, out_path.stat().st_size / 2**20,
                 time.perf_counter() - t)
        self.progress.update(1.0, "GLB saved")
        return {
            "output": str(out_path),
            "report": report,
            "seconds": round(time.perf_counter() - t, 2),
        }

    def run(self, mesh_path, reference_path, output_dir: Path | str | None = None,
            view_references: dict[str, str] | None = None) -> dict:
        t0 = time.perf_counter()
        timings: dict[str, float] = {}

        def timed(name, fn):
            t = time.perf_counter()
            out = fn()
            timings[name] = round(time.perf_counter() - t, 2)
            return out

        try:
            mesh = timed("load_mesh", lambda: self.load_mesh(mesh_path))
            mesh_uv = timed("unwrap", lambda: self.unwrap(mesh))
            reference, mask = timed("reference", lambda: self.make_reference(reference_path))
            source = timed("prepare", lambda: self.prepare(mesh_uv, reference, mask, view_references))
            del mesh, mesh_uv, reference, mask

            albedo_views, albedo_setup = self.generate("albedo", source)
            timings["gen_albedo"] = round(time.perf_counter() - t0, 2) - sum(timings.values())
            if self.p.generate_mr:
                mr_views, mr_setup = self.generate("mr", source)
                timings["gen_mr"] = round(time.perf_counter() - t0, 2) - sum(timings.values())
            else:
                mr_views = mr_setup = None
                timings["gen_mr"] = 0.0
                self.progress.begin("gen_mr", "Roughness/Metallic disabled")
                self.progress.update(1.0, "Roughness/Metallic disabled — Albedo only")
                log.info("[mr] generation skipped (generate_mr=False): albedo-only bake")

            t = time.perf_counter()
            enhanced_views, enhance_report = self.enhance(albedo_views, albedo_setup)
            timings["enhance"] = round(time.perf_counter() - t, 2)

            # MemoryCleaner node 84 sits between enhanced views and the baker.
            memory_clean()
            t = time.perf_counter()
            baked = self.bake(albedo_setup, enhanced_views, mr_setup, mr_views, output_dir)
            timings["bake"] = round(time.perf_counter() - t, 2)

            result = {
                "output": baked["output"],
                "report": baked["report"],
                "enhance": enhance_report,
                "generate_mr": bool(self.p.generate_mr),
                "timings": timings,
                "total_seconds": round(time.perf_counter() - t0, 2),
                "notices": list(dict.fromkeys(self._notices)),
            }
            if self.dump_dir is not None:
                self._dump("run", result)
            return result
        finally:
            self.close()
