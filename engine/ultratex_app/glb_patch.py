"""Replace the baseColor texture inside a GLB without touching geometry or other maps.

Used by local retouch: the UI's edited UV atlas (PNG) becomes the new
baseColorTexture of a *new* GLB; metallicRoughness/normal textures, mesh
attributes, nodes and metadata stay byte-for-byte identical.
"""
from __future__ import annotations

import json
import os
import re
import struct
import time
from pathlib import Path

_GLB_MAGIC = b"glTF"
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _pad4(data: bytes | bytearray, fill: bytes = b"\x00") -> bytes:
    pad = (-len(data)) % 4
    return bytes(data) + fill * pad


def read_glb(path: Path | str) -> tuple[dict, bytes]:
    raw = Path(path).read_bytes()
    if len(raw) < 20:
        raise ValueError("Corrupt GLB file: too short")
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    if magic != _GLB_MAGIC or version != 2:
        raise ValueError("Only binary glTF 2.0 (.glb) files are supported")
    if total > len(raw):
        raise ValueError("GLB file is truncated")
    offset = 12
    gltf = None
    bin_chunk = b""
    while offset + 8 <= total:
        length, kind = struct.unpack_from("<II", raw, offset)
        offset += 8
        data = raw[offset:offset + length]
        offset += length
        if kind == _CHUNK_JSON and gltf is None:
            gltf = json.loads(data.decode("utf-8"))
        elif kind == _CHUNK_BIN and not bin_chunk:
            bin_chunk = data
    if gltf is None:
        raise ValueError("GLB has no JSON chunk")
    return gltf, bin_chunk


def write_glb(path: Path | str, gltf: dict, bin_chunk: bytes) -> None:
    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), b" ")
    bin_bytes = _pad4(bin_chunk, b"\x00")
    total = 12 + 8 + len(json_bytes)
    if bin_bytes:
        total += 8 + len(bin_bytes)
    out = bytearray()
    out += struct.pack("<4sII", _GLB_MAGIC, 2, total)
    out += struct.pack("<II", len(json_bytes), _CHUNK_JSON)
    out += json_bytes
    if bin_bytes:
        out += struct.pack("<II", len(bin_bytes), _CHUNK_BIN)
        out += bin_bytes
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(out)
    os.replace(tmp, path)


def base_color_images(gltf: dict) -> list[int]:
    """Image indices referenced as baseColorTexture by any material."""
    images: list[int] = []
    textures = gltf.get("textures") or []
    for material in gltf.get("materials") or []:
        pbr = material.get("pbrMetallicRoughness") or {}
        ref = pbr.get("baseColorTexture")
        if not isinstance(ref, dict):
            continue
        tex_index = ref.get("index")
        if not isinstance(tex_index, int) or not (0 <= tex_index < len(textures)):
            continue
        source = textures[tex_index].get("source")
        if isinstance(source, int) and source not in images:
            images.append(source)
    return images


def replace_base_color_texture(source_glb: Path | str, atlas_png: Path | str, output_glb: Path | str) -> dict:
    """Write `output_glb`: clone of source_glb with baseColor texture = atlas_png bytes."""
    started = time.perf_counter()
    gltf, old_bin = read_glb(source_glb)
    atlas = Path(atlas_png).read_bytes()
    if not atlas.startswith(_PNG_MAGIC) or len(atlas) < 64:
        raise ValueError("New atlas is not a PNG file")

    buffers = gltf.get("buffers") or []
    if len(buffers) != 1 or buffers[0].get("uri"):
        raise ValueError("Only GLBs with a single embedded buffer are supported")
    image_indices = base_color_images(gltf)
    if not image_indices:
        raise ValueError("No Base Color texture found in GLB (pbrMetallicRoughness.baseColorTexture)")

    images = gltf.get("images") or []
    buffer_views = gltf.get("bufferViews") or []
    replace_views: set[int] = set()
    add_views: list[int] = []
    for image_index in image_indices:
        if not (0 <= image_index < len(images)):
            raise ValueError("GLB references a missing image")
        image = images[image_index]
        if "bufferView" in image:
            replace_views.add(int(image["bufferView"]))
        else:
            add_views.append(image_index)

    new_bin = bytearray()
    for view_index, view in enumerate(buffer_views):
        if int(view.get("buffer", 0)) != 0:
            raise ValueError("bufferView references an unsupported buffer")
        if view_index in replace_views:
            data = atlas
        else:
            offset = int(view.get("byteOffset", 0))
            length = int(view.get("byteLength", 0))
            data = old_bin[offset:offset + length]
            if len(data) != length:
                raise ValueError("bufferView is outside the BIN chunk")
        pad = (-len(new_bin)) % 4
        if pad:
            new_bin += b"\x00" * pad
        view["byteOffset"] = len(new_bin)
        view["byteLength"] = len(data)
        new_bin += data

    for image_index in add_views:
        pad = (-len(new_bin)) % 4
        if pad:
            new_bin += b"\x00" * pad
        buffer_views.append({"buffer": 0, "byteOffset": len(new_bin), "byteLength": len(atlas)})
        new_bin += atlas
        image = images[image_index]
        image["bufferView"] = len(buffer_views) - 1
        image.pop("uri", None)

    gltf["bufferViews"] = buffer_views
    for image_index in image_indices:
        images[image_index]["mimeType"] = "image/png"
        images[image_index].pop("uri", None)
    gltf["images"] = images

    new_bin += b"\x00" * ((-len(new_bin)) % 4)
    buffers[0]["byteLength"] = len(new_bin)
    buffers[0].pop("uri", None)
    write_glb(output_glb, gltf, bytes(new_bin))

    size = Path(output_glb).stat().st_size
    return {
        "output": str(output_glb),
        "bytes": size,
        "base_color_images": image_indices,
        "atlas_bytes": len(atlas),
        "seconds": round(time.perf_counter() - started, 2),
    }


def next_output_path(output_root: Path | str, prefix: str = "retouched") -> Path:
    """<output_root>/ultratex/retouched_00001_.glb with an incrementing counter."""
    folder = Path(output_root) / "ultratex"
    folder.mkdir(parents=True, exist_ok=True)
    highest = 0
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)_\.glb$")
    for path in folder.glob(f"{prefix}_*.glb"):
        match = pattern.match(path.name)
        if match:
            highest = max(highest, int(match.group(1)))
    return folder / f"{prefix}_{highest + 1:05d}_.glb"
