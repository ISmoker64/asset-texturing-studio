import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from ultratex_app import config, loaders


class _Response:
    def __init__(self, data: bytes, status: int = 200):
        self.data = data
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def getcode(self):
        return self.status

    def read(self, _size=-1):
        data, self.data = self.data, b""
        return data


class ModelManagerTests(unittest.TestCase):
    def test_missing_model_downloads_once_and_is_verified(self):
        payload = b"small test model"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with (
                patch.object(config, "MODELS_DIR", root),
                patch.dict(config.MODELS, {"test_model": "diffusion_models/test.bin"}),
                patch.dict(config.MODEL_DOWNLOADS, {
                    "test_model": ("https://example.test/test.bin", len(payload), expected)
                }),
                patch.object(config.urllib.request, "urlopen", return_value=_Response(payload)) as urlopen,
            ):
                path = config.model_path("test_model")
                self.assertEqual(path.read_bytes(), payload)
                self.assertEqual(config.model_path("test_model"), path)
                urlopen.assert_called_once()

    def test_existing_comfy_layout_is_found_without_download(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            alternate = root / "unet" / "flux-2-klein-base-9b-Q4_0.gguf"
            alternate.parent.mkdir(parents=True)
            alternate.write_bytes(b"existing")
            with (
                patch.object(config, "MODELS_DIR", root),
                patch.object(config.urllib.request, "urlopen") as urlopen,
            ):
                self.assertEqual(config.model_path("unet_gguf"), alternate)
                urlopen.assert_not_called()

    def test_published_lora_name_is_found_without_download(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            alternate = root / "loras" / "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors"
            alternate.parent.mkdir(parents=True)
            alternate.write_bytes(b"existing")
            with (
                patch.object(config, "MODELS_DIR", root),
                patch.object(config.urllib.request, "urlopen") as urlopen,
            ):
                self.assertEqual(config.model_path("lora_albedo"), alternate)
                urlopen.assert_not_called()

    def test_partial_download_resumes_from_existing_bytes(self):
        payload = b"resumable test model"
        prefix = payload[:7]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target = root / "models" / "test.bin"
            target.parent.mkdir()
            target.with_name("test.bin.part").write_bytes(prefix)
            with (
                patch.object(config, "MODELS_DIR", root),
                patch.dict(config.MODELS, {"test_model": "models/test.bin"}),
                patch.dict(config.MODEL_DOWNLOADS, {
                    "test_model": (
                        "https://example.test/test.bin",
                        len(payload),
                        hashlib.sha256(payload).hexdigest(),
                    )
                }),
                patch.object(config.urllib.request, "urlopen", return_value=_Response(payload[len(prefix):], 206)) as urlopen,
            ):
                self.assertEqual(config.model_path("test_model").read_bytes(), payload)
                self.assertEqual(urlopen.call_args.args[0].get_header("Range"), f"bytes={len(prefix)}-")

    def test_complete_partial_is_verified_without_redownloading(self):
        payload = b"complete test model"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            target = root / "models" / "test.bin"
            target.parent.mkdir()
            target.with_name("test.bin.part").write_bytes(payload)
            with (
                patch.object(config, "MODELS_DIR", root),
                patch.dict(config.MODELS, {"test_model": "models/test.bin"}),
                patch.dict(config.MODEL_DOWNLOADS, {
                    "test_model": (
                        "https://example.test/test.bin",
                        len(payload),
                        hashlib.sha256(payload).hexdigest(),
                    )
                }),
                patch.object(config.urllib.request, "urlopen") as urlopen,
            ):
                self.assertEqual(config.model_path("test_model").read_bytes(), payload)
                urlopen.assert_not_called()

    def test_published_empty_prompt_embedding_is_loaded_as_conditioning(self):
        conditioning, attention_mask, option_tensor = object(), object(), object()

        class _Utils:
            @staticmethod
            def load_torch_file(*_args, **_kwargs):
                return {
                    "conditioning": conditioning,
                    "attention_mask": attention_mask,
                    "extra.0": option_tensor,
                }, {"conditioning_options": '{"guidance": 3.0}'}

        with (
            patch.object(loaders.boot, "boot"),
            patch.object(loaders, "comfy_mods", return_value=(None, None, _Utils)),
            patch.object(loaders, "empty_prompt_cache_path", return_value=Path("missing-cache.pt")),
            patch.object(config, "model_path", return_value=Path("models/embedding.safetensors")),
        ):
            result = loaders.load_conditioning()

        self.assertIs(result[0][0], conditioning)
        self.assertEqual(result[0][1]["guidance"], 3.0)
        self.assertIs(result[0][1]["attention_mask"], attention_mask)
        self.assertEqual(result[0][1]["extra"], [option_tensor])

    def test_empty_text_uses_published_conditioning(self):
        conditioning = [(object(), {})]
        with patch.object(loaders, "load_conditioning", return_value=conditioning) as load:
            self.assertIs(loaders.load_text_conditioning("  "), conditioning)
        load.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
