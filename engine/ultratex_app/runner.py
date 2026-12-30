"""Long-running engine process for the Asset Texturing Studio desktop UI.

Protocol: one JSON object per line on stdin (commands) and on stdout (events).
Anything the libraries print goes to stderr, so stdout stays machine-readable.

Commands (stdin):
    {"cmd": "run", "mesh": "...", "reference": "...", "view_references": {...}, "params": {...},
     "output_dir": "...", "dump_dir": "..."}
    {"cmd": "generate_reference", "mesh": "...", "view": "front", "generator": "zimage|qwen",
     "prompt": "...", "seed": 0, "steps": 9, "strength": 0.75}
    {"cmd": "retouch", "id": "...", "view": "view_00001_.png", "mask": "mask_...png",
     "reference": "...png", "prompt": "...", "seed": 0, "steps": 8, "size": 1024, "context": 1.6}
    {"cmd": "export_retouch", "id": "...", "source_glb": "...", "atlas_png": "...",
     "output_dir": "..."}
    {"cmd": "cancel"}
    {"cmd": "ping"}
    {"cmd": "quit"}

Events (stdout):
    {"type": "ready", "app": "...", "output_dir": "..."}
    {"type": "started", ...}
    {"type": "progress", "stage": "...", "label": "...", "fraction": 0.42,
     "stage_fraction": 0.5, "message": "...", "elapsed": 12.3}
    {"type": "preview", "kind": "albedo_views", "path": "..."}
    {"type": "done", "output": "...", "timings": {...}, "total_seconds": 280.0,
     "report": {...}, "enhance": {...}}
    {"type": "reference_started", "generator": "zimage|qwen", "view": "front",
     "seed": 0, "prompt": "..."}
    {"type": "reference_progress", "fraction": 0.6, "stage": "...",
     "message": "...", "elapsed": 4.2}
    {"type": "reference_preview", "kind": "depth" | "result", "path": "..."}
    {"type": "reference_done", "image": "...", "depth": "...", "view": "...",
     "prompt": "...", "seed": 0, "seconds": 17.4, ...}
    {"type": "reference_cancelled"}
    {"type": "reference_error", "message": "...", "traceback": "..."}
    {"type": "retouch_started", "id": "...", "prompt": "...", "seed": 0, "steps": 8, "size": 1024}
    {"type": "retouch_progress", "id": "...", "fraction": 0.6, "stage": "...",
     "message": "...", "elapsed": 4.2}
    {"type": "retouch_preview", "id": "...", "kind": "crop" | "mask" | "result", "path": "..."}
    {"type": "retouch_done", "id": "...", "image": "...", "crop": "...", "crop_box": [...],
     "seed": 0, "steps": 8, "size": 1024, "seconds": 18.2, "sample_seconds": 12.4, ...}
    {"type": "retouch_cancelled", "id": "..."}
    {"type": "retouch_error", "id": "...", "message": "...", "traceback": "..."}
    {"type": "retouch_exported", "id": "...", "output": "...", "bytes": 123, "seconds": 1.2}
    {"type": "retouch_export_error", "id": "...", "message": "..."}
    {"type": "cancelled"}
    {"type": "error", "message": "...", "traceback": "..."}
    {"type": "pong"}
"""
from __future__ import annotations

import json
import logging
import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path

# --------------------------------------------------------------------------- #
# Protect the protocol channel: keep a private duplicate of the real stdout,
# then send fd 1 to stderr so C-level prints from torch/ComfyUI can't corrupt it.
# --------------------------------------------------------------------------- #
_PROTO_FD = os.dup(1)
os.dup2(2, 1)
try:
    sys.stdout.flush()
except Exception:  # noqa: BLE001
    pass
_PROTO = os.fdopen(_PROTO_FD, "w", encoding="utf-8", buffering=1, newline="\n")
sys.stdout = sys.stderr

_WRITE_LOCK = threading.Lock()


def emit(event: dict) -> None:
    line = json.dumps(event, ensure_ascii=False, default=str)
    with _WRITE_LOCK:
        try:
            _PROTO.write(line + "\n")
            _PROTO.flush()
        except Exception:  # noqa: BLE001  (UI closed the pipe)
            pass


ENGINE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = ENGINE_DIR.parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

_CANCEL = threading.Event()
_BUSY = threading.Event()   # set while a run is executing (main thread)


def _interrupt_comfy(value: bool) -> None:
    try:
        import comfy.model_management as mm

        mm.interrupt_current_processing(value)
    except Exception:  # noqa: BLE001
        pass


def _on_cancel() -> None:
    _CANCEL.set()
    _interrupt_comfy(True)
    emit({"type": "cancelling"})


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
def build_params(overrides: dict | None):
    from ultratex_app.pipeline import (
        BakeParams, EnhanceParams, GenerateParams, PipelineParams, PrepareParams,
    )

    types = {
        "prepare": PrepareParams,
        "albedo": GenerateParams,
        "mr": GenerateParams,
        "enhance": EnhanceParams,
        "bake": BakeParams,
    }
    params = PipelineParams()
    for section, cls in types.items():
        data = (overrides or {}).get(section) or {}
        if not isinstance(data, dict):
            continue
        current = getattr(params, section)
        kwargs = {}
        for key, value in data.items():
            if key not in cls.__dataclass_fields__ or value is None:
                continue
            cur = getattr(current, key)
            if isinstance(cur, bool):
                value = bool(value)
            elif isinstance(cur, int):
                value = int(value)
            elif isinstance(cur, float):
                value = float(value)
            else:
                value = str(value)
            kwargs[key] = value
        setattr(params, section, replace(current, **kwargs))
    prompt = (overrides or {}).get("prompt")
    if isinstance(prompt, str):
        params.prompt = prompt.strip()[:2000]
    if "generate_mr" in (overrides or {}):
        params.generate_mr = bool(overrides.get("generate_mr"))
    return params


def _clean_dir(path: Path) -> None:
    import shutil

    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def _set_model_download_progress(task: str, request_id: str | None = None) -> None:
    from ultratex_app import config

    def check() -> None:
        if _CANCEL.is_set():
            raise InterruptedError("Model download cancelled")

    config.set_download_hooks(
        lambda name, received, total: emit({
            "type": "model_download",
            "task": task,
            "id": request_id,
            "name": name,
            "received": received,
            "total": total,
        }),
        check,
    )


def run_job(msg: dict) -> None:
    logging.info("run_job: importing engine modules")
    from ultratex_app import boot, config

    boot.prepare_runtime()  # allocator/aimdo/attention flags must precede torch import
    from ultratex_app.pipeline import UltraTexEngine, VIEW_REFERENCE_INDICES

    logging.info("run_job: imports done (mesh=%s)", msg.get("mesh"))

    _CANCEL.clear()
    _interrupt_comfy(False)

    mesh = msg.get("mesh")
    reference = msg.get("reference")
    output_dir = msg.get("output_dir") or str(config.OUTPUT_DIR)
    dump_dir = Path(msg.get("dump_dir") or (config.CACHE_DIR / "ui"))
    spill_dir = Path(msg.get("spill_dir") or (config.CACHE_DIR / "ui_spill"))

    if not mesh or not Path(mesh).is_file():
        emit({"type": "error", "message": f"Model file not found: {mesh}"})
        return
    if not reference or not Path(reference).is_file():
        emit({"type": "error", "message": f"Reference file not found: {reference}"})
        return

    view_references = msg.get("view_references")
    if view_references is None:
        view_references = {}
    if not isinstance(view_references, dict):
        emit({"type": "error", "message": "Multiview references must be an object of angle names and image paths"})
        return
    unknown_views = set(view_references) - VIEW_REFERENCE_INDICES.keys()
    if unknown_views:
        emit({"type": "error", "message": f"Unknown multiview angle(s): {', '.join(sorted(map(str, unknown_views)))}"})
        return
    for view, path in view_references.items():
        if not isinstance(path, str) or not path or not Path(path).is_file():
            emit({"type": "error", "message": f"Multiview reference file not found for {view}: {path}"})
            return

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    # Fresh previews for every run; reports are overwritten by the engine itself.
    _clean_dir(dump_dir / "previews")
    _clean_dir(dump_dir / "bake")

    try:
        params = build_params(msg.get("params"))
    except Exception as error:  # noqa: BLE001
        emit({"type": "error", "message": f"Invalid parameters: {error}"})
        return

    t0 = time.perf_counter()
    # Free the Z-Image / Qwen retouch models (if used) before the texture
    # pipeline loads its own UNet / VAE / decoder into the same GPU.
    from ultratex_app import qwen_inpaint, reference_gen

    reference_gen.release()
    qwen_inpaint.release()
    engine = UltraTexEngine(
        params, emit=emit, spill_dir=spill_dir, dump_dir=dump_dir, keep_spill=False
    )
    try:
        boot.boot()
        import comfy.utils

        comfy.utils.set_progress_bar_global_hook(
            lambda value, total, preview=None, node_id=None: engine.comfy_progress(value, total)
        )
    except Exception:  # noqa: BLE001
        logging.exception("progress hook setup failed")

    emit({
        "type": "started",
        "mesh": str(mesh),
        "reference": str(reference),
        "output_dir": str(output_dir),
        "dump_dir": str(dump_dir),
    })
    _BUSY.set()
    try:
        _set_model_download_progress("texture")
        result = engine.run(mesh, reference, output_dir, view_references=view_references)
        result["var_output_dir"] = str(output_dir)
        emit({"type": "done", **result})
        logging.info("Run finished in %.1fs -> %s", time.perf_counter() - t0, result.get("output"))
    except BaseException as error:  # noqa: BLE001  (includes ComfyUI InterruptProcessingException)
        name = type(error).__name__
        if "Interrupt" in name or _CANCEL.is_set():
            logging.info("Run cancelled (%s)", name)
            emit({"type": "cancelled"})
        else:
            logging.error("Run failed: %s", error)
            traceback.print_exc()
            emit({
                "type": "error",
                "message": f"{name}: {error}",
                "traceback": traceback.format_exc()[-6000:],
            })
    finally:
        config.set_download_hooks()
        _BUSY.clear()
        try:
            engine.close()
        except Exception:  # noqa: BLE001
            pass
        _interrupt_comfy(False)
        _CANCEL.clear()


def run_retouch_job(msg: dict) -> None:
    """Local texture retouch: Qwen Image 2.1 Turbo inpaint of a painted view region."""
    rid = str(msg.get("id") or "")
    logging.info("retouch job: id=%s view=%s mask=%s seed=%s size=%s",
                 rid, msg.get("view"), msg.get("mask"), msg.get("seed"), msg.get("size"))
    from ultratex_app import boot, qwen_inpaint

    boot.prepare_runtime()  # allocator/aimdo/attention flags must precede torch import
    view = msg.get("view")
    mask = msg.get("mask")
    depth = msg.get("depth")
    if not view or not Path(view).is_file():
        emit({"type": "retouch_error", "id": rid, "message": f"View file not found: {view}"})
        return
    if not mask or not Path(mask).is_file():
        emit({"type": "retouch_error", "id": rid, "message": f"Mask file not found: {mask}"})
        return
    if depth and not Path(depth).is_file():
        emit({"type": "retouch_error", "id": rid, "message": f"Depth map not found: {depth}"})
        return
    reference = msg.get("reference")
    if reference and not Path(reference).is_file():
        emit({"type": "retouch_error", "id": rid, "message": f"Reference file not found: {reference}"})
        return
    try:
        params = qwen_inpaint.params_from_request(msg)
    except Exception as error:  # noqa: BLE001
        emit({"type": "retouch_error", "id": rid, "message": f"Invalid retouch parameters: {error}"})
        return

    _CANCEL.clear()
    _interrupt_comfy(False)
    _BUSY.set()
    t0 = time.perf_counter()
    emit({
        "type": "retouch_started",
        "id": rid,
        "prompt": params.prompt,
        "seed": params.seed,
        "steps": params.steps,
        "size": params.size,
    })
    try:
        _set_model_download_progress("retouch", rid)
        result = qwen_inpaint.generate(
            view, mask, params, emit=emit, should_cancel=_CANCEL.is_set,
            request_id=rid, depth_path=depth
        )
        result["seconds"] = round(time.perf_counter() - t0, 2)
        result["id"] = rid
        emit({"type": "retouch_done", **result})
        logging.info("Retouch finished in %.1fs -> %s", time.perf_counter() - t0, result.get("image"))
    except BaseException as error:  # noqa: BLE001  (includes ComfyUI InterruptProcessingException)
        name = type(error).__name__
        if isinstance(error, InterruptedError) or "Interrupt" in name or _CANCEL.is_set():
            logging.info("Retouch cancelled (%s)", name)
            emit({"type": "retouch_cancelled", "id": rid})
        else:
            logging.exception("Retouch failed")
            emit({
                "type": "retouch_error",
                "id": rid,
                "message": f"{name}: {error}",
                "traceback": traceback.format_exc()[-6000:],
            })
    finally:
        from ultratex_app import config

        config.set_download_hooks()
        _BUSY.clear()
        _interrupt_comfy(False)
        _CANCEL.clear()
        try:
            qwen_inpaint.release()
        except Exception:  # noqa: BLE001
            logging.exception("Qwen retouch model release failed")


def run_retouch_export_job(msg: dict) -> None:
    """Save the edited atlas into a new GLB (baseColor replaced, other maps kept)."""
    rid = str(msg.get("id") or "")
    from ultratex_app import config, glb_patch

    try:
        source = msg.get("source_glb")
        atlas = msg.get("atlas_png")
        if not source or not Path(source).is_file():
            raise FileNotFoundError(f"Source GLB not found: {source}")
        if not atlas or not Path(atlas).is_file():
            raise FileNotFoundError(f"Atlas PNG not found: {atlas}")
        output_root = msg.get("output_dir") or str(config.OUTPUT_DIR)
        out_path = glb_patch.next_output_path(output_root, "retouched")
        info = glb_patch.replace_base_color_texture(source, atlas, out_path)
        info["id"] = rid
        emit({"type": "retouch_exported", **info})
        logging.info("Retouch GLB saved: %s (%.1f MB) in %.1fs",
                     out_path, info["bytes"] / 2**20, info["seconds"])
    except Exception as error:  # noqa: BLE001
        logging.exception("Retouch export failed")
        emit({"type": "retouch_export_error", "id": rid, "message": f"{type(error).__name__}: {error}"})


def run_reference_job(msg: dict) -> None:
    """Generate a reference from mesh depth using Z-Image or Qwen Image 2.1 Turbo."""
    logging.info("reference job: generator=%s mesh=%s view=%s seed=%s",
                 msg.get("generator", "zimage"), msg.get("mesh"), msg.get("view"), msg.get("seed"))
    from ultratex_app import boot, qwen_inpaint, reference_gen

    try:
        qwen_inpaint.release()
    except Exception:  # noqa: BLE001
        pass
    boot.prepare_runtime()  # allocator/aimdo/attention flags must precede torch import
    boot.boot()

    mesh = msg.get("mesh")
    if not mesh or not Path(mesh).is_file():
        emit({"type": "reference_error", "message": f"Model file not found: {mesh}"})
        return
    try:
        params = reference_gen.params_from_request(msg)
    except Exception as error:  # noqa: BLE001
        emit({"type": "reference_error", "message": f"Invalid parameters: {error}"})
        return

    _CANCEL.clear()
    _interrupt_comfy(False)
    _BUSY.set()
    t0 = time.perf_counter()
    emit({
        "type": "reference_started",
        "generator": params.generator,
        "view": params.view,
        "seed": params.seed,
        "prompt": params.prompt,
    })
    try:
        _set_model_download_progress("reference")
        result = reference_gen.generate(
            mesh, params, emit=emit, should_cancel=_CANCEL.is_set
        )
        result["seconds"] = round(time.perf_counter() - t0, 2)
        emit({"type": "reference_done", **result})
        logging.info("Reference finished in %.1fs -> %s", time.perf_counter() - t0, result.get("image"))
    except BaseException as error:  # noqa: BLE001  (includes ComfyUI InterruptProcessingException)
        name = type(error).__name__
        if "Interrupt" in name or _CANCEL.is_set():
            logging.info("Reference cancelled (%s)", name)
            emit({"type": "reference_cancelled"})
        else:
            logging.error("Reference failed: %s", error)
            traceback.print_exc()
            emit({
                "type": "reference_error",
                "message": f"{name}: {error}",
                "traceback": traceback.format_exc()[-6000:],
            })
    finally:
        from ultratex_app import config

        config.set_download_hooks()
        _BUSY.clear()
        _interrupt_comfy(False)
        _CANCEL.clear()
        # Both generators share jobs with the Qwen retouch workflow; free their weights before returning.
        for release in (reference_gen.release, qwen_inpaint.release):
            try:
                release()
            except Exception:  # noqa: BLE001
                logging.exception("reference model release failed")


def _reader(jobs: "queue.Queue[dict]") -> None:
    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:  # noqa: BLE001
                logging.warning("bad command line: %.200s", line)
                continue
            cmd = msg.get("cmd")
            logging.info("stdin command: %s", cmd)
            if cmd == "run":
                if _BUSY.is_set():
                    # A run is active: interrupt it first, then queue the new one.
                    _on_cancel()
                jobs.put(msg)
            elif cmd == "generate_reference":
                if _BUSY.is_set():
                    emit({
                        "type": "reference_error",
                        "message": "Engine is busy with another task — wait for it to finish or cancel it",
                    })
                else:
                    jobs.put(msg)
            elif cmd == "retouch":
                if _BUSY.is_set():
                    emit({
                        "type": "retouch_error",
                        "id": str(msg.get("id") or ""),
                        "message": "Engine is busy with another task — wait for it to finish or cancel it",
                    })
                else:
                    jobs.put(msg)
            elif cmd == "export_retouch":
                if _BUSY.is_set():
                    emit({
                        "type": "retouch_export_error",
                        "id": str(msg.get("id") or ""),
                        "message": "Engine is busy with another task — wait for it to finish or cancel it",
                    })
                else:
                    jobs.put(msg)
            elif cmd == "set_models_dir":
                jobs.put(msg)
            elif cmd == "cancel":
                _on_cancel()
            elif cmd == "ping":
                emit({"type": "pong"})
            elif cmd == "quit":
                _on_cancel()
                jobs.put({"cmd": "quit"})
                return
    except Exception:  # noqa: BLE001
        pass
    jobs.put({"cmd": "quit"})


def main() -> int:
    from ultratex_app import config

    jobs: "queue.Queue[dict]" = queue.Queue()

    emit({
        "type": "ready",
        "app": "Asset Texturing Studio",
        "pid": os.getpid(),
        "output_dir": str(config.OUTPUT_DIR),
        "python": sys.version.split()[0],
    })

    # Warm up the heavy imports while the user is still choosing files, so the
    # first run starts immediately instead of spending ~15 s on torch/ComfyUI.
    #
    # IMPORTANT: the stdin reader thread must only be started AFTER this.  If a
    # thread is already blocked reading the stdin pipe while the main thread
    # loads numpy/OpenBLAS (and torch), the DLL load can stall until the next
    # byte arrives on stdin (observed on Windows when spawned from Electron).
    # Commands sent during warm-up simply wait in the pipe buffer.
    try:
        t_warm = time.perf_counter()
        from ultratex_app import boot

        boot.prepare_runtime()  # before torch import: cudaMallocAsync + aimdo + FlashAttention
        from ultratex_app.pipeline import UltraTexEngine  # noqa: F401

        boot.boot()
        logging.info("engine warm-up done in %.1fs", time.perf_counter() - t_warm)
        emit({"type": "warm", "seconds": round(time.perf_counter() - t_warm, 1)})
    except Exception:  # noqa: BLE001
        logging.exception("engine warm-up failed")

    threading.Thread(target=_reader, args=(jobs,), name="engine-stdin", daemon=True).start()

    while True:
        msg = jobs.get()
        if msg.get("cmd") == "quit":
            break
        if msg.get("cmd") == "run":
            run_job(msg)
        elif msg.get("cmd") == "generate_reference":
            run_reference_job(msg)
        elif msg.get("cmd") == "retouch":
            run_retouch_job(msg)
        elif msg.get("cmd") == "export_retouch":
            run_retouch_export_job(msg)
        elif msg.get("cmd") == "set_models_dir":
            try:
                from ultratex_app import boot, config

                models_dir = msg.get("path")
                if not isinstance(models_dir, str) or not Path(models_dir).is_absolute():
                    raise ValueError("Invalid models folder")
                if not Path(models_dir).is_dir():
                    raise FileNotFoundError(f"Models folder not found: {models_dir}")
                config.set_models_dir(models_dir)
                boot.register_models_dir()
                emit({"type": "models_dir_set", "path": str(config.MODELS_DIR)})
            except Exception as error:  # noqa: BLE001
                emit({"type": "models_dir_error", "message": str(error)})

    emit({"type": "exit"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
