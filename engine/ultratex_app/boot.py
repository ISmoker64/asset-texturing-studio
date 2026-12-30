"""Put the installed ComfyUI (and ComfyUI-GGUF) on sys.path and point its
folder_paths at this app's folders. No ComfyUI server, prompt queue or web UI
is started: only its model/inference library modules are imported.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path

from . import config

_BOOTED = False
_RUNTIME_READY = False


def prepare_runtime() -> None:
    """Run the parts of ComfyUI's main.py startup that affect model execution.

    Without them the standalone engine runs in a degraded fallback: PyTorch's
    native caching allocator instead of cudaMallocAsync, no DynamicVRAM/aimdo
    memory manager and plain PyTorch attention instead of FlashAttention.
    On 16 GB cards the fallback keeps cached VAE/UNet blocks in VRAM, so a
    2048 px generation of a large object spills into shared Windows memory and
    stalls for hours, while the same job in ComfyUI finishes normally.  Must be
    called before torch is imported/first used (cuda_malloc sets the allocator
    env var).
    """
    global _RUNTIME_READY
    if _RUNTIME_READY:
        return
    # comfy.cli_args parses sys.argv on import; hide our own arguments from it.
    sys.argv = [sys.argv[0]]
    for path in (str(config.COMFY_ROOT), str(config.ENGINE_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)

    from comfy.cli_args import args, enables_dynamic_vram

    # Mirror the user's ComfyUI launch (Start ComfyUI FlashAttention.bat).
    # Environment overrides allow matching another launcher configuration.
    if os.environ.get("ULTX_FLASH_ATTENTION", "1").strip().lower() not in ("0", "false", "off", "no"):
        args.use_flash_attention = True
    if args.reserve_vram is None:
        reserve_env = os.environ.get("ULTX_RESERVE_VRAM", "6").strip()
        try:
            args.reserve_vram = float(reserve_env) if reserve_env else None
        except ValueError:
            args.reserve_vram = None

    import cuda_malloc  # noqa: F401  (sets PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync)
    import comfy_aimdo.control

    if enables_dynamic_vram():
        simple_headroom = None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3)
        comfy_aimdo.control.init(
            simple_vram_headroom=simple_headroom, nvml_pressure=not args.disable_nvml_pressure
        )
    if os.name == "nt":
        os.environ["MIMALLOC_PURGE_DELAY"] = "0"

    # Same DynamicVRAM switch ComfyUI performs in main.py after importing
    # comfy.model_management: aimdo device registration + ModelPatcherDynamic.
    import logging

    import comfy.memory_management
    import comfy.model_management as mm
    import comfy.model_patcher

    try:
        if enables_dynamic_vram() and (mm.is_nvidia() or (mm.is_amd() and mm.rocm_version >= (7, 14))):
            if mm.torch_version_numeric >= (2, 8):
                try:
                    ok = comfy_aimdo.control.init_devices(
                        (d.index, int(args.vram_headroom * 1024 ** 3)) for d in mm.get_all_torch_devices()
                    )
                except TypeError:
                    ok = comfy_aimdo.control.init_devices(d.index for d in mm.get_all_torch_devices())
                if ok:
                    try:
                        comfy_aimdo.control.set_log_info()
                    except Exception:  # noqa: BLE001
                        pass
                    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
                    comfy.memory_management.aimdo_enabled = True
                    logging.info("DynamicVRAM support detected and enabled")
                else:
                    logging.warning("No working comfy-aimdo install detected; DynamicVRAM disabled")
    except Exception:  # noqa: BLE001
        logging.exception("DynamicVRAM initialization failed; using legacy ModelPatcher")
    _RUNTIME_READY = True


def _load_package(alias: str, package_dir: Path):
    """Import a package whose directory name is not a valid identifier."""
    if alias in sys.modules:
        return sys.modules[alias]
    init = package_dir / "__init__.py"
    if not init.is_file():
        raise FileNotFoundError(f"Package not found: {package_dir}")
    spec = importlib.util.spec_from_file_location(
        alias, init, submodule_search_locations=[str(package_dir)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def boot() -> None:
    global _BOOTED
    if _BOOTED:
        return
    prepare_runtime()

    import folder_paths  # noqa: F401  (ComfyUI's, uses its own models dir)

    folder_paths.set_output_directory(str(config.OUTPUT_DIR))
    folder_paths.set_input_directory(str(config.INPUT_DIR))
    folder_paths.add_model_folder_path("embeddings", str(config.MODELS_DIR / "embeddings"))
    temp_dir = config.CACHE_DIR / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    folder_paths.set_temp_directory(str(temp_dir))

    # GGUF ops/loader live in the ComfyUI-GGUF custom node; import as a package.
    _load_package("ultx_gguf", config.GGUF_NODE_DIR)

    _BOOTED = True


def register_models_dir() -> None:
    if not _BOOTED:
        return
    import folder_paths

    folder_paths.add_model_folder_path("embeddings", str(config.MODELS_DIR / "embeddings"))


def comfy(name: str):
    """Import a ComfyUI module after boot()."""
    boot()
    return importlib.import_module(name)
