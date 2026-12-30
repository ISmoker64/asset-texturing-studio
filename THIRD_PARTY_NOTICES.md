# Third-party notices

The PolyForm Noncommercial license in `LICENSE` covers only original Asset Texturing Studio code and documentation. These components retain their own terms:

| Component | Used for | License / retained notice |
|---|---|---|
| Three.js | 3D viewer | MIT — `ui/node_modules/three/LICENSE` |
| Google Draco decoder | Draco-compressed web models | Apache-2.0 — `ui/vendor/draco/README.md` links the upstream license |
| DracoPy | Draco-compressed Python meshes | Apache-2.0 — `engine/vendor/draco/LICENSE-DracoPy.txt` |
| Microsoft Visual C++ runtime | Dependency of the bundled DracoPy extension (`engine/vendor/draco/msvcp140-*.dll`) | Microsoft redistribution terms — [Visual C++ file redistribution guidance](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files?view=msvc-170) |
| Vendored UltraTex-related source | Texture pipeline | MIT notice — `engine/vendor/ultra_tex/vendor/UPSTREAM_LICENSE` |
| Sparse-attention source | Vendored inference support | Apache-2.0 — `engine/vendor/ultra_tex/vendor/sparse_attention/LICENSE.txt` |
| VOSR2-related source | Vendored inference support | Apache-2.0 — `engine/vendor/ultra_tex/vendor/licenses/VOSR2-APACHE-2.0.txt` |
| Real-ESRGAN-related source | View enhancement support | BSD 3-Clause — `engine/vendor/ultra_tex/vendor/licenses/REALESRGAN-BSD-3-Clause.txt` |
| Electron and Chromium | Desktop shell and web runtime | Electron MIT license and Chromium notices are supplied with the packaged Electron runtime |

ComfyUI and ComfyUI-GGUF are not included; users provide their own compatible installation. Model weights are also not included and remain subject to their publishers' licenses.
