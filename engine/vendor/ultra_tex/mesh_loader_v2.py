"""UTX v2 optional local mesh importer. Does not alter the original UltraTex pipeline.

This node intentionally emits a native ComfyUI MESH, not trimesh, and does not
rewrite UVs or geometry unless source UV coordinates use OBJ's V-up convention.
FBX uses a separate locally installed Blender executable to convert to GLB.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from comfy_api.latest import Types, io

_MESH_EXTS = {".glb", ".gltf", ".obj", ".fbx", ".ply", ".stl", ".off", ".3mf", ".dae"}
_CUSTOM = "(enter a custom path)"


def _input_dir() -> Path:
    import folder_paths
    return Path(folder_paths.get_input_directory()).resolve()


def _available_files() -> list[str]:
    root = _input_dir()
    found = []
    if root.is_dir():
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in _MESH_EXTS:
                found.append(path.relative_to(root).as_posix())
                if len(found) >= 5000:
                    break
    return [_CUSTOM] + sorted(found, key=str.casefold)


def _resolve_file(choice: str, file_path: str) -> Path:
    entered = file_path.strip().strip('"')
    root = _input_dir()
    if entered:
        selected = Path(entered).expanduser()
        if not selected.is_absolute():
            selected = root / selected
    elif choice != _CUSTOM:
        selected = root / choice
        # Dropdown choices must remain inside input/; explicit absolute custom paths are allowed.
        try:
            selected.resolve().relative_to(root)
        except ValueError as exc:
            raise ValueError("Selected filename escapes the ComfyUI input folder") from exc
    else:
        raise ValueError("Select a mesh in ComfyUI/input or enter an absolute/relative file_path")
    selected = selected.resolve()
    if not selected.is_file():
        raise FileNotFoundError(f"Mesh file not found: {selected}")
    if selected.suffix.lower() not in _MESH_EXTS:
        raise ValueError(f"Unsupported file extension: {selected.suffix}. Supported: {', '.join(sorted(_MESH_EXTS))}")
    return selected


_BLENDER_FBX_CONVERT = r'''
import bpy,sys
argv=sys.argv[sys.argv.index('--')+1:]
source,dest=argv[0],argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    bpy.ops.import_scene.fbx(filepath=source)
except (AttributeError,RuntimeError):
    bpy.ops.wm.fbx_import(filepath=source)
bpy.ops.export_scene.gltf(filepath=dest,export_format='GLB',export_apply=True)
'''


def _gltf_buffers(path: Path, gltf: dict):
    """Return glTF buffer payloads (GLB BIN chunk or external/data URIs)."""
    import base64
    import json
    import struct
    import urllib.parse

    raw = path.read_bytes()
    binary = None
    if raw[:4] == b"glTF":
        offset = 12
        while offset + 8 <= len(raw):
            length, chunk_type = struct.unpack_from("<I4s", raw, offset)
            body = raw[offset + 8: offset + 8 + length]
            if chunk_type == b"JSON":
                gltf = json.loads(body.decode("utf-8"))
            elif chunk_type == b"BIN\x00":
                binary = body
            offset += 8 + length + ((4 - length % 4) % 4)
    result = []
    for index, buffer in enumerate(gltf.get("buffers", [])):
        uri = buffer.get("uri")
        if uri is None:
            result.append(binary if index == 0 else None)
        elif uri.startswith("data:"):
            result.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            try:
                result.append((path.parent / urllib.parse.unquote(uri)).read_bytes())
            except OSError:
                result.append(None)
    return gltf, result


def _gltf_texcoords(path: Path):
    """Read TEXCOORD_0 per glTF primitive, even when trimesh drops it (no material)."""
    import json

    raw = path.read_bytes()
    if raw[:4] == b"glTF":
        gltf = {}
    else:
        gltf = json.loads(raw.decode("utf-8"))
    gltf, buffers = _gltf_buffers(path, gltf)
    dtypes = {
        5126: (np.float32, 1.0),
        5123: (np.uint16, 65535.0),
        5121: (np.uint8, 255.0),
        5122: (np.int16, 32767.0),
        5120: (np.int8, 127.0),
    }
    result = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            acc_index = prim.get("attributes", {}).get("TEXCOORD_0")
            uv = None
            if acc_index is not None:
                acc = gltf.get("accessors", [])[acc_index]
                if acc.get("type") == "VEC2" and "sparse" not in acc and acc.get("bufferView") is not None:
                    bv = gltf["bufferViews"][acc["bufferView"]]
                    payload = buffers[bv.get("buffer", 0)]
                    dtype, norm = dtypes.get(acc["componentType"], (None, 0.0))
                    if payload is not None and dtype is not None:
                        count = int(acc["count"])
                        item_size = np.dtype(dtype).itemsize * 2
                        start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
                        stride = int(bv.get("byteStride") or item_size)
                        if stride == item_size:
                            arr = np.frombuffer(payload, dtype=dtype, count=count * 2, offset=start)
                            arr = arr.reshape(count, 2)
                        else:
                            view = np.frombuffer(payload, dtype=np.uint8, count=(count - 1) * stride + item_size, offset=start)
                            idx = (np.arange(count, dtype=np.int64)[:, None] * stride + np.arange(item_size)[None, :])
                            arr = np.frombuffer(view[idx].tobytes(), dtype=dtype).reshape(count, 2)
                        uv = arr.astype(np.float32)
                        if acc.get("normalized") or dtype in (np.uint16, np.uint8, np.int16, np.int8):
                            uv = uv / np.float32(norm)
            result.append(uv)
    return result


def _uv_for_trimesh(uv):
    """glTF stores image UVs V-down (top-left origin); trimesh's visual.uv convention is V-up
    (``_mesh_data`` flips it back for .glb/.gltf, so the output keeps the file's V-down UVs)."""
    arr = np.ascontiguousarray(uv, dtype=np.float32).copy()
    arr[:, 1] = 1.0 - arr[:, 1]
    return arr


def _attach_raw_gltf_uvs(scene, path: Path):
    """Attach TEXCOORD_0 from glTF/GLB when trimesh discarded it (ColorVisuals)."""
    try:
        prim_uvs = _gltf_texcoords(path)
    except Exception:  # noqa: BLE001  (best effort; regular trimesh UVs still work)
        return
    if not prim_uvs or not hasattr(scene, "geometry"):
        return
    parts = list(scene.geometry.values())
    if len(parts) == len(prim_uvs):
        for part, uv in zip(parts, prim_uvs):
            if uv is not None and len(uv) == len(part.vertices):
                try:
                    uv_up = _uv_for_trimesh(uv)
                    setattr(part, "_utx_raw_uv", uv_up)
                    part.visual.uv = uv_up.copy()
                except Exception:  # noqa: BLE001
                    pass
        return
    # Multi-mesh/primitive files: match remaining raw UV arrays by vertex count.
    remaining = [(i, uv) for i, uv in enumerate(prim_uvs) if uv is not None]
    for part in parts:
        if getattr(getattr(part, "visual", None), "uv", None) is not None or getattr(part, "_utx_raw_uv", None) is not None:
            continue
        for j, (_, uv) in enumerate(remaining):
            if len(uv) == len(part.vertices):
                try:
                    uv_up = _uv_for_trimesh(uv)
                    setattr(part, "_utx_raw_uv", uv_up)
                    part.visual.uv = uv_up.copy()
                except Exception:  # noqa: BLE001
                    pass
                remaining.pop(j)
                break


# --------------------------------------------------------------------------- #
# Draco (KHR_draco_mesh_compression): trimesh cannot decode it (it loads zero
# vertices), so Draco-compressed GLB/gltf files are decoded with the vendored
# DracoPy library (engine\vendor\draco) into a plain trimesh.Scene.
# --------------------------------------------------------------------------- #
def _dracopy():
    import sys

    try:
        import DracoPy
        return DracoPy
    except ImportError:
        vendor = Path(__file__).resolve().parents[1] / "draco"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        try:
            import DracoPy
            return DracoPy
        except ImportError as exc:
            raise RuntimeError(
                "The file uses Draco compression (KHR_draco_mesh_compression), but the DracoPy decoder "
                f"could not be imported from {vendor} (Python {sys.version_info.major}.{sys.version_info.minor})."
            ) from exc


def _gltf_uses_draco(gltf: dict) -> bool:
    for mesh in gltf.get("meshes", []) or []:
        for primitive in mesh.get("primitives", []) or []:
            if "KHR_draco_mesh_compression" in (primitive.get("extensions") or {}):
                return True
    return False


def _quat_to_matrix(rotation) -> np.ndarray:
    x, y, z, w = (float(v) for v in rotation)
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-20:
        return np.eye(3)
    s = 2.0 / norm
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ], dtype=np.float64)


def _gltf_local_matrix(node: dict) -> np.ndarray:
    if node.get("matrix") is not None:
        return np.asarray(node["matrix"], dtype=np.float64).reshape((4, 4)).T  # glTF is column-major
    matrix = np.eye(4)
    rotation = _quat_to_matrix(node.get("rotation") or (0.0, 0.0, 0.0, 1.0))
    scale = np.asarray(node.get("scale") or (1.0, 1.0, 1.0), dtype=np.float64)
    matrix[:3, :3] = rotation * scale[None, :]
    matrix[:3, 3] = np.asarray(node.get("translation") or (0.0, 0.0, 0.0), dtype=np.float64)
    return matrix


def _decode_draco_primitive(DracoPy, gltf: dict, buffers: list, primitive: dict):
    """Return (vertices, faces, normals | None, uv | None) for one compressed glTF primitive."""
    ext = (primitive.get("extensions") or {}).get("KHR_draco_mesh_compression")
    if not ext:
        return None
    view = gltf["bufferViews"][int(ext["bufferView"])]
    buffer_index = int(view.get("buffer", 0))
    payload = buffers[buffer_index] if buffer_index < len(buffers) else None
    if payload is None:
        raise ValueError("Draco buffer is missing (external .bin file not found?)")
    start = int(view.get("byteOffset", 0))
    data = bytes(payload[start: start + int(view["byteLength"])])
    decoded = DracoPy.decode(data)
    vertices = np.asarray(decoded.points, dtype=np.float32).reshape(-1, 3)
    faces = np.asarray(decoded.faces, dtype=np.int64).reshape(-1, 3)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Draco primitive decoded to an empty mesh")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Draco primitive has out-of-range face indices")

    normals = None
    try:
        raw_normals = np.asarray(decoded.normals, dtype=np.float32)
    except Exception:  # noqa: BLE001  (attribute not present in the stream)
        raw_normals = None
    if raw_normals is not None and raw_normals.size and raw_normals.reshape(-1, 3).shape == vertices.shape:
        arr = raw_normals.reshape(-1, 3).astype(np.float64)
        lengths = np.linalg.norm(arr, axis=1, keepdims=True)
        # DracoPy returns normals in the quantized [-127, 127] int8 range.
        if bool((lengths > 1e-6).all()) and np.isfinite(arr).all():
            normals = (arr / lengths).astype(np.float32)

    uv = None
    try:
        raw_uv = np.asarray(decoded.tex_coord, dtype=np.float32)
    except Exception:  # noqa: BLE001
        raw_uv = None
    if raw_uv is not None and raw_uv.size:
        arr = raw_uv.reshape(-1, 2)
        if len(arr) == len(vertices) and np.isfinite(arr).all():
            uv = _uv_for_trimesh(arr)
    return vertices, faces, normals, uv


def _load_draco_scene(gltf: dict, buffers: list):
    """Decode a Draco-compressed glTF/GLB into a trimesh.Scene with node transforms applied."""
    import trimesh

    DracoPy = _dracopy()
    nodes = gltf.get("nodes") or []
    parents: dict[int, int] = {}
    for index, node in enumerate(nodes):
        for child in node.get("children") or []:
            parents[int(child)] = index
    world_cache: dict[int, np.ndarray] = {}

    def world_matrix(index: int) -> np.ndarray:
        if index in world_cache:
            return world_cache[index]
        matrix = _gltf_local_matrix(nodes[index])
        parent = parents.get(index)
        if parent is not None and parent != index:
            matrix = world_matrix(parent) @ matrix
        world_cache[index] = matrix
        return matrix

    meshes = gltf.get("meshes") or []
    decoded_cache: dict[tuple[int, int], tuple | None] = {}

    def decoded_primitive(mesh_index: int, prim_index: int):
        key = (mesh_index, prim_index)
        if key not in decoded_cache:
            primitive = meshes[mesh_index]["primitives"][prim_index]
            decoded_cache[key] = _decode_draco_primitive(DracoPy, gltf, buffers, primitive)
        return decoded_cache[key]

    scene = trimesh.Scene()
    used_names: set[str] = set()
    part_count = 0
    node_indices = [i for i, node in enumerate(nodes) if node.get("mesh") is not None]
    # A node without an explicit transform still needs its mesh: glTF files may list only the scene root.
    if not node_indices:
        node_indices = [None]
    for node_index in node_indices:
        if node_index is None:
            node = {}
            matrix = np.eye(4)
            mesh_index = 0
            primitives = meshes[0].get("primitives") or [] if meshes else []
        else:
            node = nodes[node_index]
            matrix = world_matrix(node_index)
            mesh_index = int(node["mesh"])
            primitives = meshes[mesh_index].get("primitives") or []
        for prim_index in range(len(primitives)):
            result = decoded_primitive(mesh_index, prim_index)
            if result is None:
                continue
            vertices, faces, normals, uv = result
            part = trimesh.Trimesh(
                vertices=vertices.copy(), faces=faces.copy(), process=False, vertex_normals=normals
            )
            if uv is not None:
                part.visual = trimesh.visual.TextureVisuals(uv=uv.copy())
            base = node.get("name") or f"node_{node_index if node_index is not None else 0}"
            wanted = f"{base}_{prim_index}" if len(primitives) > 1 else base
            name = wanted
            suffix = 1
            while name in used_names:
                suffix += 1
                name = f"{wanted}_{suffix}"
            used_names.add(name)
            scene.add_geometry(part, node_name=name, geom_name=f"{name}_geom", transform=matrix)
            part_count += 1
    if part_count == 0:
        raise ValueError("Draco file contains no decodable mesh primitives")
    return scene


def _load_scene(path: Path, blender_path: str = ""):
    import trimesh
    if path.suffix.lower() in {".glb", ".gltf"}:
        try:
            gltf, buffers = _gltf_buffers(path, {})
        except Exception:  # noqa: BLE001  (let the regular trimesh loader report malformed files)
            gltf, buffers = None, None
        if gltf is not None and _gltf_uses_draco(gltf):
            try:
                return _load_draco_scene(gltf, buffers)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"Unable to import Draco-compressed {path.name}: {exc}") from exc
    if path.suffix.lower() not in {".fbx", ".dae"}:
        try:
            scene = trimesh.load_scene(str(path), process=False)
        except Exception as exc:
            raise ValueError(f"Unable to import {path.name}: {exc}") from exc
        if path.suffix.lower() in {".glb", ".gltf"}:
            _attach_raw_gltf_uvs(scene, path)
        return scene
    # Optional Blender is the reliable FBX/DAE bridge; many trimesh installations
    # cannot parse FBX. This conversion is temporary and never edits the source.
    blender = blender_path.strip().strip('"') or shutil.which("blender")
    if not blender:
        raise RuntimeError(f"{path.suffix.upper()} import requires Blender. Set blender_path to blender.exe, or convert to GLB in Blender first.")
    with tempfile.TemporaryDirectory(prefix="utx_mesh_import_") as tmp:
        tmp = Path(tmp)
        script = tmp / "convert.py"
        output = tmp / "converted.glb"
        script.write_text(_BLENDER_FBX_CONVERT, encoding="utf-8")
        cmd = [str(blender), "--background", "--factory-startup", "--python", str(script), "--", str(path), str(output)]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Blender conversion failed: {exc}") from exc
        if result.returncode != 0 or not output.is_file():
            details = (result.stderr or result.stdout)[-1200:]
            raise RuntimeError(f"Blender could not convert {path.name}. {details}")
        scene = trimesh.load_scene(str(output), process=False)
        _attach_raw_gltf_uvs(scene, output)
        return scene


def has_authored_normals(scene) -> bool:
    """True when every mesh part came with NORMAL data from the file.

    Must be called before trimesh lazily computes vertex_normals: a present
    cache entry means the loader populated the authored normals.
    """
    import trimesh
    if isinstance(scene, trimesh.Trimesh):
        parts = [scene]
    elif isinstance(scene, trimesh.Scene):
        parts = [scene.geometry[name] for node in scene.graph.nodes_geometry
                 for _matrix, name in [scene.graph[node]] if name in scene.geometry]
    else:
        return False
    parts = [part for part in parts if isinstance(part, trimesh.Trimesh)]
    return bool(parts) and all(
        "vertex_normals" in getattr(getattr(part, "_cache", None), "cache", {}) for part in parts
    )


def _crease_split_mesh(vertices, faces, uv=None, angle_deg=30.0):
    """Synthesize smoothing-group normals for files that carry no NORMAL data.

    Many exporters omit normals (e.g. Blender GLB with "Normals" unchecked).
    Trimesh then falls back to fully welded vertex normals, which averages flat
    caps together with cylindrical sides and paints radial pinwheel shading into
    the normal G-buffer.  Faces connected across edges below `angle_deg` share
    a smoothing group; every vertex is split per group it touches, so hard edges
    stay crisp while curved surfaces remain smooth.  Geometry and UVs are kept.
    """
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    count = len(faces)
    if count == 0:
        return vertices, faces.astype(np.int32), uv, None
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Weld exact/near-exact duplicate positions for topology only.
    positions = np.round(vertices.astype(np.float64), 5)
    unique_pos, first_index, weld = np.unique(positions, axis=0, return_index=True, return_inverse=True)
    weld = weld.reshape(-1).astype(np.int64)
    welded_faces = weld[faces]
    tri = vertices[faces].astype(np.float64)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(fn, axis=1)
    normal = fn / np.maximum(area[:, None], 1e-20)

    n_weld = len(unique_pos)
    e = np.concatenate([welded_faces[:, [0, 1]], welded_faces[:, [1, 2]], welded_faces[:, [2, 0]]], axis=0)
    ef = np.tile(np.arange(count, dtype=np.int64), 3)
    ea = np.minimum(e[:, 0], e[:, 1])
    eb = np.maximum(e[:, 0], e[:, 1])
    ekey = ea * n_weld + eb
    order = np.argsort(ekey, kind="stable")
    skey = ekey[order]
    sf = ef[order]
    _, starts, counts = np.unique(skey, return_index=True, return_counts=True)

    two = counts == 2
    left = sf[starts[two]]
    right = sf[starts[two] + 1]
    extra_left, extra_right = [], []
    for start, cnt in zip(starts[counts > 2], counts[counts > 2]):
        first = sf[start]
        extra_left.append(np.full(int(cnt) - 1, first, dtype=np.int64))
        extra_right.append(sf[start + 1:start + cnt])
    if extra_left:
        left = np.concatenate([left, *extra_left])
        right = np.concatenate([right, *extra_right])

    cos_thresh = np.cos(np.deg2rad(float(angle_deg)))
    dots = np.einsum("ij,ij->i", normal[left], normal[right])
    smooth = (dots >= cos_thresh) & (area[left] > 1e-12) & (area[right] > 1e-12)
    left, right = left[smooth], right[smooth]
    if len(left):
        graph = coo_matrix((np.ones(len(left), dtype=np.int8), (left, right)), shape=(count, count))
        n_comp, label = connected_components(graph, directed=False)
        label = label.astype(np.int64)
    else:
        n_comp = count
        label = np.arange(count, dtype=np.int64)

    corner_face = np.repeat(np.arange(count, dtype=np.int64), 3)
    corner_vertex = faces.reshape(-1)
    corner_weld = weld[corner_vertex]
    corner_label = label[corner_face]

    # Smooth normal per (welded position, smoothing group): area-weighted sum.
    normal_key = corner_weld * n_comp + corner_label
    unique_nk, inverse_nk = np.unique(normal_key, return_inverse=True)
    weights = np.repeat(np.maximum(area, 1e-12), 3)
    accumulated = np.zeros((len(unique_nk), 3), dtype=np.float64)
    np.add.at(accumulated, inverse_nk, normal[corner_face] * weights[:, None])
    lengths = np.linalg.norm(accumulated, axis=1, keepdims=True)
    accumulated = np.where(lengths > 1e-20, accumulated / np.maximum(lengths, 1e-20), 0.0)
    degenerate = lengths[:, 0] <= 1e-20
    if degenerate.any():
        accumulated[degenerate] = (0.0, 0.0, 1.0)

    # Split vertices per smoothing group.  Without preserved UVs merge equal
    # positions first; with UVs keep the source vertices to retain their seam UVs.
    if uv is None:
        base_vertex = corner_weld
        base_positions = vertices[first_index]
    else:
        base_vertex = corner_vertex
        base_positions = vertices
    split_key = base_vertex * n_comp + corner_label
    unique_split, inverse_split = np.unique(split_key, return_inverse=True)
    new_vertices = base_positions[unique_split // n_comp]
    new_faces = inverse_split.reshape(-1, 3).astype(np.int32)
    new_normals = np.zeros((len(unique_split), 3), dtype=np.float32)
    new_normals[inverse_split] = accumulated[inverse_nk].astype(np.float32)
    new_uv = uv[unique_split // n_comp].copy() if uv is not None else None
    return new_vertices, new_faces, new_uv, new_normals


def _mesh_data(scene, preserve_uv: bool, suffix: str, crease_angle_deg: float = 30.0):
    """Return mesh arrays, preserving all geometry instances and per-vertex seams."""
    import trimesh
    if isinstance(scene, trimesh.Trimesh):
        parts = [(scene,np.eye(4))]
    elif isinstance(scene, trimesh.Scene):
        # Scene.dump() copies meshes without their authored normal cache in
        # supported Trimesh versions. Preserve the source fields and transform
        # each instance explicitly; normals need inverse-transpose for scale.
        parts = [(scene.geometry[name],matrix) for node in scene.graph.nodes_geometry
                 for matrix,name in [scene.graph[node]]]
    else:
        raise ValueError("The file does not contain a supported triangular surface mesh")
    vertices, faces, uvs, normals = [], [], [], []
    uv_valid = bool(preserve_uv)
    offset = 0
    component_count = 0
    for part,transform in parts:
        if not isinstance(part, trimesh.Trimesh) or len(part.vertices) == 0 or len(part.faces) == 0:
            continue
        if not (np.asarray(part.faces).ndim == 2 and np.asarray(part.faces).shape[1] == 3):
            raise ValueError("Only triangular face meshes are supported")
        v = np.asarray(part.vertices, dtype=np.float32)
        f = np.asarray(part.faces, dtype=np.int64)
        transform=np.asarray(transform,np.float64)
        if transform.shape!=(4,4) or not np.isfinite(transform).all():
            raise ValueError('Mesh instance transform is invalid')
        try:normal_matrix=np.linalg.inv(transform[:3,:3])
        except np.linalg.LinAlgError as exc:raise ValueError('Mesh instance transform is singular') from exc

        # Trimesh computes vertex_normals lazily; the cache contains them before
        # the first access only when the file actually provided normal data.
        cache = getattr(part, "_cache", None)
        authored = "vertex_normals" in getattr(cache, "cache", {})

        raw_uv = None
        if preserve_uv:
            source_uv = getattr(getattr(part, "visual", None), "uv", None)
            if source_uv is None:
                source_uv = getattr(part, "_utx_raw_uv", None)
            if source_uv is None:
                uv_valid = False
            else:
                candidate = np.asarray(source_uv, dtype=np.float32)
                if candidate.shape != (len(v), 2) or not np.isfinite(candidate).all():
                    uv_valid = False
                else:
                    raw_uv = candidate.copy()

        if authored:
            raw_normals = np.asarray(part.vertex_normals, dtype=np.float64)
            if raw_normals.shape != (len(v), 3) or not np.isfinite(raw_normals).all():
                raise ValueError("Mesh normals are invalid")
        else:
            # No NORMAL data in the file: derive smoothing-group normals from
            # the face geometry instead of trimesh's fully smooth fallback.
            v, f, raw_uv, raw_normals = _crease_split_mesh(v, f, raw_uv, crease_angle_deg)
            raw_normals = raw_normals.astype(np.float64)

        v=np.asarray(trimesh.transform_points(v,transform),np.float32)
        if np.linalg.det(transform[:3,:3])<0:f=f[:,::-1]
        if not (np.isfinite(v).all() and f.min() >= 0 and f.max() < len(v)):
            raise ValueError("Mesh has invalid/nonfinite vertices or face indices")
        if raw_uv is not None and preserve_uv:
            uv = raw_uv
            if suffix in {".obj", ".glb", ".gltf"}:
                # Trimesh exposes image UVs as V-up, including GLB/glTF
                # imports. Native ComfyUI MESH and its exporter use V-down.
                uv[:, 1] = 1.0 - uv[:, 1]
            uvs.append(uv)
        raw_normals = raw_normals@normal_matrix
        raw_normals/=np.maximum(np.linalg.norm(raw_normals,axis=1,keepdims=True),1e-20)
        raw_normals=np.asarray(raw_normals,np.float32)
        if raw_normals.shape != (len(v), 3) or not np.isfinite(raw_normals).all():
            raise ValueError("Mesh normals are invalid")
        vertices.append(v)
        faces.append(f + offset)
        normals.append(raw_normals)
        offset += len(v)
        component_count += 1
    if not component_count:
        raise ValueError("No surface triangles found in file")
    if preserve_uv and (not uv_valid or len(uvs) != component_count):
        raise ValueError("Copy UVs was selected, but a mesh part has no valid per-vertex UVs. Uncheck Copy UVs, then use UTX UV Unwrap Mesh.")
    merged_vertices = np.ascontiguousarray(np.concatenate(vertices), dtype=np.float32)
    merged_faces = np.ascontiguousarray(np.concatenate(faces).astype(np.int32), dtype=np.int32)
    merged_normals = np.ascontiguousarray(np.concatenate(normals), dtype=np.float32)
    merged_uvs = np.ascontiguousarray(np.concatenate(uvs), dtype=np.float32) if preserve_uv else None
    return merged_vertices, merged_faces, merged_uvs, merged_normals, component_count


class LoadMeshV2(io.ComfyNode):
    """Load OBJ, GLB, glTF, PLY, STL, OFF, 3MF; FBX/DAE via optional Blender."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="UTXLoadMeshV2",
            display_name="UTX 0. Load Mesh (v2)",
            category="UltraTex Modular",
            inputs=[
                io.Combo.Input("mesh_file", options=_available_files(), default=_CUSTOM),
                io.String.Input("file_path", default="", tooltip="Absolute path, or path relative to ComfyUI/input. Overrides the dropdown."),
                io.Boolean.Input("copy_uvs", default=True, tooltip="Preserve imported UV coordinates. Disable to unwrap later."),
                io.String.Input("blender_path", default="", optional=True, tooltip="Optional Blender executable for FBX/DAE import."),
            ],
            outputs=[io.Mesh.Output(display_name="mesh"), io.String.Output(display_name="details")],
            description="Import a local 3D file into native ComfyUI MESH. UV seam vertices are kept when Copy UVs is enabled. FBX/DAE need Blender.",
        )

    @classmethod
    def execute(cls, mesh_file, file_path, copy_uvs, blender_path=""):
        import torch
        path = _resolve_file(mesh_file, file_path)
        scene = _load_scene(path, blender_path)
        v, f, uv, n, parts = _mesh_data(scene, bool(copy_uvs), ".glb" if path.suffix.lower() in {".fbx", ".dae"} else path.suffix.lower())
        result = Types.MESH(
            vertices=torch.from_numpy(v.copy()).unsqueeze(0),
            faces=torch.from_numpy(f.copy()).unsqueeze(0),
            uvs=torch.from_numpy(uv.copy()).unsqueeze(0) if uv is not None else None,
            normals=torch.from_numpy(n.copy()).unsqueeze(0),
        )
        return io.NodeOutput(result, f"Loaded {path.name}: {len(v):,} vertices / {len(f):,} faces / {parts} part(s); UV copied: {uv is not None}. Mesh materials/textures are not imported; use UltraTex material and baking nodes.")
