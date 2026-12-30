# Asset Texturing Studio

**Local AI tools for 3D assets — texture generation, reference generation, and retouching.**

Asset Texturing Studio is a Windows desktop app for viewing 3D models and creating or editing PBR textures. Processing runs locally through a compatible ComfyUI Python environment; the app does not start the ComfyUI server.

## Download

[Get the latest Windows Setup.exe](https://github.com/ISmoker64/asset-texturing-studio/releases/latest/download/Asset-Texturing-Studio-Setup.exe)

Project site: [English / Русский](https://ismoker64.github.io/asset-texturing-studio/).

The web installer downloads the app. **ComfyUI/Python and model weights are not bundled.**

## Requirements

- Windows x64 and an NVIDIA GPU. VRAM needs depend on the selected tool and resolution; 16 GB is a practical target for the full workflow.
- A compatible ComfyUI installation with the **ComfyUI-GGUF** custom node.
- Python from that same ComfyUI environment. Python 3.12 is the tested baseline; the bundled Draco decoder for Draco-compressed models is CPython 3.12-specific.
- Internet access and disk space for model weights, which are downloaded only when a feature needs them.

## Setup

1. Install ComfyUI and ComfyUI-GGUF separately. The [official ComfyUI Windows guide](https://docs.comfy.org/installation/comfyui_portable_windows) covers the portable runtime.
2. Install and open Asset Texturing Studio.
3. In **Settings → ComfyUI Runtime**, choose the ComfyUI folder containing `folder_paths.py`, `comfy`, and `custom_nodes/ComfyUI-GGUF`, then choose that installation's `python.exe`. For ComfyUI Portable, Python is usually in the neighboring `python_embeded` folder.
4. Restart the app. Choose the model storage folder in Settings if the default is not suitable. Missing weights download on demand.

## Features

- Generate a textured GLB from a 3D model and image references.
- Generate an image reference from a model.
- Retouch a model's base-color atlas locally.
- Inspect models and PBR maps in the built-in viewer.

## License and model use

Original app code is licensed under [PolyForm Noncommercial 1.0.0](LICENSE); third-party components keep their own terms (see [notices](THIRD_PARTY_NOTICES.md)). Model files have separate publisher terms and are not included. In particular, FLUX.2 Klein is subject to a non-commercial license; review the [UltraTex model terms](https://huggingface.co/Comfy-Org/UltraTex) before using its weights.

## Документация на русском

Возможности: текстурирование GLB по референсам, генерация референса из модели,
локальная ретушь атласа Base Color и просмотр PBR-карт.

### Установка

Asset Texturing Studio — приложение для Windows x64 и видеокарт NVIDIA. Оно использует существующую среду ComfyUI как Python-библиотеки, но не запускает ComfyUI Server. **ComfyUI, Python и веса моделей в Setup.exe не входят.**

1. Отдельно установите совместимую ComfyUI и custom node **ComfyUI-GGUF**.
2. Установите приложение из [последнего Setup.exe](https://github.com/ISmoker64/asset-texturing-studio/releases/latest/download/Asset-Texturing-Studio-Setup.exe).
3. Откройте **Settings → ComfyUI Runtime**, выберите папку ComfyUI с `folder_paths.py`, каталогом `comfy` и `custom_nodes/ComfyUI-GGUF`, затем `python.exe` из той же среды. В ComfyUI Portable Python обычно лежит в соседней папке `python_embeded`.
4. Перезапустите приложение. При необходимости укажите папку моделей в Settings. Недостающие веса загружаются только при использовании соответствующей функции.

Проверенная базовая среда — Python 3.12; встроенный декодер Draco-сжатых моделей собран для CPython 3.12. Для полного workflow желательно иметь около 16 ГБ VRAM; требования зависят от инструмента и разрешения.

Исходный код приложения распространяется по [PolyForm Noncommercial 1.0.0](LICENSE); сторонние компоненты сохраняют собственные лицензии (см. [уведомления](THIRD_PARTY_NOTICES.md)). У весов отдельные условия. В частности, FLUX.2 Klein имеет ограничения non-commercial — проверьте [условия модели UltraTex](https://huggingface.co/Comfy-Org/UltraTex) до загрузки и использования весов.
