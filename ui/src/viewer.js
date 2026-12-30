import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { ModelControls, MODE } from './controls.js';
import * as UI from './ui.js';
import * as Studio from './texture.js';
import * as Engine from './engine.js';

// Мост из preload.js. Если его нет (запуск в обычном браузере) — работаем без чтения путей.
const bridge = window.app && typeof window.app.readModel === 'function' ? window.app : null;

const stage = document.getElementById('stage');
const canvas = document.getElementById('canvas');
const infoEl = document.getElementById('model-info');
const meshListEl = document.getElementById('mesh-list');
const fileInput = document.getElementById('file-input');

const RECENT_KEY = 'recent-models';
const MODEL_EXTENSIONS = /\.(glb|gltf|obj|fbx)$/i;
const IMAGE_EXTENSIONS = /\.(png|jpe?g|webp|bmp|tiff?)$/i;
const GLTF_EXTENSIONS = /\.(glb|gltf)$/i;
const MODEL_HINT = 'A .glb, .gltf, .obj, or .fbx file is required';
const SORT_LABELS = {
  name: 'Name (A to Z)',
  'name-desc': 'Name (Z to A)',
  date: 'Date (oldest first)',
  'date-desc': 'Date (newest first)'
};
const TEXTURE_MAP_KEYS = ['map', 'normalMap', 'metalnessMap', 'roughnessMap', 'aoMap', 'emissiveMap', 'alphaMap'];
const DEFAULT_VIEW_DIR = new THREE.Vector3(0.75, 0.55, 1).normalize();

const THEMES = {
  'bg-dark': { grid: 0x2f3640, center: 0x59647a },
  'bg-light': { grid: 0xb6bcc6, center: 0x7d8592 },
  'bg-gradient': { grid: 0x33405a, center: 0x63779c }
};

const settings = {
  grid: true,
  wireframe: false,
  autorotate: false,
  ortho: false,
  extras: true,
  wheel: true,
  background: 'bg-dark',
  upAxis: 'y',
  toneMapping: 'none',
  envIntensity: 1,
  autoRotateDeg: 12, // градусов в секунду, когда включено автовращение
  rotateSpeed: 1, // чувствительность Alt + ЛКМ
  folderSort: 'name', // порядок переключения файлов клавишами PgUp/PgDn
  fov: 50,
  // Быстрые переключатели PBR-слоёв во вьюпорте (не меняют сам файл/экспорт).
  showNormalMap: true,
  showMrMap: true,
  unlit: false
};
const unlitHooks = new WeakMap();

let renderer = null;
let scene = null;
let controls = null;
let perspCamera = null;
let orthoCamera = null;
let activeCamera = null;
let grid = null;
let environment = null;

let model = null;
let sourceInfo = null;
let meshEntries = [];
let stats = { meshes: 0, vertices: 0, triangles: 0 };

const box = new THREE.Box3();
const size = new THREE.Vector3();
const center = new THREE.Vector3();
let maxDim = 1;
let fitDistance = 10;
let fitViewSize = 10;

let gltfLoader = null;
let dracoLoader = null;
let objLoader = null;
let fbxLoader = null;

// Активная вкладка правой панели: texture | refgen | retouch | model.
let panelTab = 'texture';

// ------------------------------------------------ виртуальная камера глубины

// FOV и дистанция шести калиброванных камер UltraTex (core/geometry.py: FOCAL,
// POSES) в нормированных координатах меша (центр в нуле, радиус модели 0.5).
const DEPTH_CAM_FOV = THREE.MathUtils.radToDeg(2 * Math.atan(1 / (2 * (6400 / 4096)))); // 35.489°
const DEPTH_CAM_DISTANCE = 1.67;
const DEPTH_CAM_DISTANCE_MIN = 0.72;
const DEPTH_CAM_DISTANCE_MAX = 9;
const DEPTH_CAM_COLOR = 0xffb454;
const DEPTH_CAM_COLOR_ACTIVE = 0xffdc9a;
const DEPTH_PRESETS = {
  front: { position: [0, 0, DEPTH_CAM_DISTANCE], up: [0, 1, 0] },
  left: { position: [-DEPTH_CAM_DISTANCE, 0, 0], up: [0, 1, 0] },
  back: { position: [0, 0, -DEPTH_CAM_DISTANCE], up: [0, 1, 0] },
  right: { position: [DEPTH_CAM_DISTANCE, 0, 0], up: [0, 1, 0] },
  top: { position: [0, DEPTH_CAM_DISTANCE, 0], up: [0, 0, -1] },
  bottom: { position: [0, -DEPTH_CAM_DISTANCE, 0], up: [0, 0, -1] }
};

const depthCam = {
  enabled: true,
  view: 'front',
  // Поза в нормированных координатах движка (как у шести камер UltraTex).
  position: new THREE.Vector3(0, 0, DEPTH_CAM_DISTANCE),
  quaternion: new THREE.Quaternion(),
  center: new THREE.Vector3(),
  radius: 1,
  ready: false,
  hover: false,
  dragging: false,
  pointerId: null,
  lastX: 0,
  lastY: 0,
  group: null,
  hit: null,
  frustum: null,
  matBody: null,
  matLine: null,
  ray: new THREE.Raycaster()
};

// Ориентация модели в сцене: displayQuat — только настройка «Оси» (Z вверх),
// objectRot — поворот пользователя кнопками по 90° вокруг мировых осей (через центр модели).
const displayQuat = new THREE.Quaternion();
const objectRot = new THREE.Quaternion();

// ---------------------------------------------------------------- WebGL и сцена

function createRenderer() {
  try {
    const instance = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance'
    });
    instance.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    instance.outputColorSpace = THREE.SRGBColorSpace;
    instance.toneMapping = THREE.NoToneMapping;
    return instance;
  } catch (error) {
    const hint = document.getElementById('empty');
    hint.innerHTML =
      'WebGL is unavailable in this window.<br><span>Enable hardware acceleration in your system display settings, then restart the app.</span>';
    hint.classList.remove('hidden');
    UI.toast(`WebGL is unavailable: ${error.message}`, 'error', 20000);
    return null;
  }
}

function createScene() {
  const instance = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  instance.environment = environment;
  instance.environmentIntensity = settings.envIntensity;
  pmrem.dispose();
  return instance;
}

function createGrid() {
  const helper = new THREE.GridHelper(10, 10, THEMES[settings.background].center, THEMES[settings.background].grid);
  helper.material.transparent = true;
  helper.material.opacity = 0.6;
  helper.material.depthWrite = false;
  helper.visible = settings.grid;
  return helper;
}

function niceCeil(value) {
  if (!Number.isFinite(value) || value <= 0) return 1;
  const magnitude = Math.pow(10, Math.floor(Math.log10(value)));
  return Math.ceil(value / magnitude) * magnitude;
}

function rebuildGrid() {
  if (grid) {
    scene.remove(grid);
    grid.geometry.dispose();
    grid.material.dispose();
    grid = null;
  }
  if (!settings.grid) return;

  if (!model) {
    grid = createGrid(); // дефолтная сетка 10×10 до загрузки модели
    scene.add(grid);
    return;
  }

  const gridSize = niceCeil(maxDim * 2);
  const colors = THEMES[settings.background];
  grid = new THREE.GridHelper(gridSize, 20, colors.center, colors.grid);
  grid.material.transparent = true;
  grid.material.opacity = 0.6;
  grid.material.depthWrite = false;
  grid.position.set(center.x, box.min.y - maxDim * 1e-4, center.z);
  scene.add(grid);
}

// ------------------------------------------------------------- разбор исходника

function toArrayBuffer(data) {
  if (data.byteOffset === 0 && data.byteLength === data.buffer.byteLength) return data.buffer;
  return data.slice().buffer;
}

function jsonChunkFromGlb(data) {
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  if (data.byteLength < 20) throw new Error('File is too small to be a GLB');
  if (view.getUint32(0, true) !== 0x46546c67) throw new Error('Not a GLB: missing glTF signature');

  const totalLength = view.getUint32(8, true);
  const limit = Math.min(totalLength, data.byteLength);
  let offset = 12;

  while (offset + 8 <= limit) {
    const chunkLength = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const chunkStart = offset + 8;
    if (chunkStart + chunkLength > limit) break;

    if (chunkType === 0x4e4f534a) {
      const text = new TextDecoder('utf-8', { ignoreBOM: true }).decode(data.subarray(chunkStart, chunkStart + chunkLength));
      return JSON.parse(text);
    }
    offset = chunkStart + chunkLength;
  }

  throw new Error('No glTF JSON chunk found in the file');
}

function readSourceJson(data) {
  let offset = 0;
  while (offset < data.byteLength && (data[offset] === 0x20 || data[offset] === 0x09 || data[offset] === 0x0a || data[offset] === 0x0d)) offset++;
  if (data[offset] === 0x7b) {
    return JSON.parse(new TextDecoder('utf-8', { ignoreBOM: true }).decode(data.subarray(offset)));
  }
  return jsonChunkFromGlb(data);
}

function inspectSource(data) {
  const json = readSourceJson(data);
  const extensions = Array.isArray(json.extensionsUsed) ? json.extensionsUsed : [];
  return {
    generator: json.asset?.generator ?? null,
    version: json.asset?.version ?? null,
    extensions,
    hasDraco: extensions.includes('KHR_draco_mesh_compression'),
    hasMeshopt: extensions.includes('EXT_meshopt_compression'),
    counts: {
      meshes: Array.isArray(json.meshes) ? json.meshes.length : 0,
      materials: Array.isArray(json.materials) ? json.materials.length : 0,
      textures: Array.isArray(json.textures) ? json.textures.length : 0,
      nodes: Array.isArray(json.nodes) ? json.nodes.length : 0,
      animations: Array.isArray(json.animations) ? json.animations.length : 0
    }
  };
}

// -------------------------------------------------------------------- загрузка

function nextPaint() {
  return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
}

function buildLoaders() {
  dracoLoader = new DRACOLoader();
  // Абсолютный URL: страница отдаётся служебной схемой glbview://localhost/
  dracoLoader.setDecoderPath(new URL('vendor/draco/gltf/', document.baseURI).href);
  dracoLoader.setWorkerLimit(4);

  gltfLoader = new GLTFLoader();
  gltfLoader.setDRACOLoader(dracoLoader);
  gltfLoader.setMeshoptDecoder(MeshoptDecoder);

  objLoader = new OBJLoader();
  fbxLoader = new FBXLoader();
}

function parseGltf(data) {
  return new Promise((resolve, reject) => {
    let offset = 0;
    while (offset < data.byteLength && (data[offset] === 0x20 || data[offset] === 0x09 || data[offset] === 0x0a || data[offset] === 0x0d)) offset++;
    const payload = data[offset] === 0x7b ? new TextDecoder().decode(data) : toArrayBuffer(data);
    try {
      gltfLoader.parse(payload, '', resolve, reject);
    } catch (error) {
      reject(error);
    }
  });
}

/** Разбор по расширению: glTF отдаёт объект gltf, obj/fbx — сразу Object3D. */
function parseSource(data, name) {
  if (/\.obj$/i.test(name)) return objLoader.parse(new TextDecoder('utf-8').decode(data));
  if (/\.fbx$/i.test(name)) return fbxLoader.parse(toArrayBuffer(data), '');
  return parseGltf(data);
}

function disposeObject(object) {
  if (!object) return;
  const geometries = new Set();
  const materials = new Set();
  const textures = new Set();

  object.traverse((node) => {
    if (node.geometry) geometries.add(node.geometry);
    if (node.material) {
      for (const material of Array.isArray(node.material) ? node.material : [node.material]) materials.add(material);
    }
  });

  for (const material of materials) {
    for (const key of TEXTURE_MAP_KEYS) {
      const texture = material[key];
      if (texture && texture.isTexture) textures.add(texture);
    }
    material.dispose();
  }
  for (const geometry of geometries) geometry.dispose();
  for (const texture of textures) texture.dispose();
}

function collectMeshes(root) {
  const entries = [];
  let vertices = 0;
  let triangles = 0;

  root.traverse((node) => {
    if (!node.isMesh && !node.isLine && !node.isPoints) return;
    const geometry = node.geometry;
    const position = geometry?.attributes?.position;
    if (!position) return;

    const triangleCount = geometry.index
      ? geometry.index.count / 3
      : position.count / 3;

    vertices += position.count;
    triangles += triangleCount;

    const material = Array.isArray(node.material) ? node.material[0] : node.material;
    entries.push({
      object: node,
      name: node.name || geometry.name || '',
      materialName: material?.name || '',
      vertices: position.count,
      triangles: Math.round(triangleCount)
    });
  });

  return { entries, vertices, triangles: Math.round(triangles) };
}

// Пустая map (из .fbx, где картинка лежит по чужому пути) делает модель чёрной.
const MAP_SLOTS = ['map', 'alphaMap', 'normalMap', 'emissiveMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'bumpMap', 'specularMap'];

function dropUnusableMaps(root) {
  let dropped = 0;

  root.traverse((node) => {
    const materials = Array.isArray(node.material) ? node.material : [node.material];

    for (const material of materials) {
      if (!material || !material.isMaterial) continue;

      let touched = false;
      for (const slot of MAP_SLOTS) {
        const texture = material[slot];
        if (texture && !texture.isDataTexture && !texture.image?.width) {
          material[slot] = null;
          dropped++;
          touched = true;
        }
      }
      if (touched) material.needsUpdate = true;
    }
  });

  return dropped;
}

function collectMaterials(root) {
  const materials = new Set();
  const textures = new Set();

  root.traverse((node) => {
    if (!node.material) return;
    for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
      if (materials.has(material)) continue;
      materials.add(material);
      for (const key of TEXTURE_MAP_KEYS) {
        const texture = material[key];
        if (texture && texture.isTexture) textures.add(texture);
      }
    }
  });

  return { materials: [...materials], textures: textures.size };
}

/** source — объект gltf (glb/gltf) или готовый Object3D (obj/fbx). */
function applyModel(source, meta, { keepAngles = false } = {}) {
  if (model) {
    scene.remove(model);
    disposeObject(model);
  }

  model = source?.isObject3D ? source : source?.scene || source?.scenes?.[0] || null;
  if (!model) throw new Error('The file contains no scenes');

  model.matrixAutoUpdate = true;
  scene.add(model);
  objectRot.identity();
  applyModelOrientation(); // «Оси» (Z вверх) + пользовательский поворот вокруг центра модели

  const droppedMaps = dropUnusableMaps(model); // до того, как печь эти материалы в атлас

  const counted = collectMeshes(model);
  meshEntries = counted.entries;
  stats = { meshes: meshEntries.length, vertices: counted.vertices, triangles: counted.triangles };

  applyWireframe(settings.wireframe);
  applyTextureLayerToggles(); // Normal / Metallic-Roughness: состояние галочек сохраняется между моделями
  applyUnlit(settings.unlit);
  document.getElementById('view-toggles')?.classList.remove('hidden');
  frameView({ resetAngles: !keepAngles }); // PgUp/PgDn оставляют тот же угол обзора
  refreshDepthCamFrame(); // центр/радиус для виртуальной камеры глубины
  invalidateRefgenDepth(); // превью глубины от прошлой модели больше не актуально
  Studio.resetWork(); // маска/атлас относятся к конкретной модели
  resetRetouchForModel(meta);
  renderInfo(meta);
  UI.renderMeshList(meshListEl, meshEntries, (entry, visible) => {
    entry.object.visible = visible;
  });
  UI.setEmptyHint(false);
  UI.setFileLabel(meta.name);
  lastMeta = meta;

  if (droppedMaps > 0) UI.toast(`Could not load ${droppedMaps} image(s); using material colors instead`, 'info', 8000);
}

async function loadModelFromData(data, meta, options) {
  UI.setBusy(true, 'Parsing model…');
  await nextPaint();

  try {
    sourceInfo = GLTF_EXTENSIONS.test(meta.name) ? inspectSource(data) : null;
    const source = await parseSource(data, meta.name);
    applyModel(source, meta, options);
  } catch (error) {
    console.error(error);
    UI.toast(`Could not open model: ${error?.message ?? error}`, 'error', 9000);
  } finally {
    UI.setBusy(false);
  }
}

async function loadModelFromPath(filePath, options = {}) {
  if (!bridge?.readModel) {
    UI.toast('Reading files by path is unavailable in this mode', 'error');
    return;
  }
  if (!options.retouchConfirmed
      && !confirmDiscardRetouchWork('Opening another model will discard these changes. Continue?')) return;

  UI.setBusy(true, 'Reading file…');
  try {
    const result = await bridge.readModel(filePath);
    if (!result || !result.ok) throw new Error(result?.error ?? 'Unknown read error');
    const { name, size: fileSize, data, path } = result.model;
    await loadModelFromData(data, { name, fileSize, path }, options);
    rememberRecent(path, name);
    await rememberFolder(path);
    if (!options?.asResult) setUtxMesh(path, name);
  } catch (error) {
    console.error(error);
    UI.toast(`Could not open file: ${error?.message ?? error}`, 'error', 9000);
  } finally {
    UI.setBusy(false);
  }
}

async function openWithDialog() {
  if (bridge?.openDialog) {
    const filePath = await bridge.openDialog();
    if (filePath) await loadModelFromPath(filePath);
    return;
  }
  fileInput.click(); // резервный путь: обычный input[type=file]
}

/**
 * Файл из input[type=file] или перетаскивания. Если путь к нему известен (Electron),
 * открываем по пути — тогда работают PgUp/PgDn по папке.
 */
async function openFileObject(file) {
  if (!isModelFile(file)) {
    UI.toast(MODEL_HINT, 'error');
    return;
  }

  const filePath = bridge?.pathForFile ? bridge.pathForFile(file) : null;
  if (filePath) {
    await loadModelFromPath(filePath);
    return;
  }

  if (!confirmDiscardRetouchWork('Opening another model will discard these changes. Continue?')) return;
  const data = new Uint8Array(await file.arrayBuffer());
  clearFolder();
  await loadModelFromData(data, { name: file.name, fileSize: file.size });
}

function hasUnsavedRetouchWork() {
  const st = utx.retouch;
  return !!(st.dirty || st.pending || st.running || st.exporting || st.resizing || st.applying
    || Studio.hasMask() || Studio.retouchHistoryCount() > 0);
}

function confirmDiscardRetouchWork(message) {
  return !hasUnsavedRetouchWork()
    || window.confirm(`There are unsaved retouch changes. ${message}`);
}

// ----------------------------------------------------------------- недавние

function readRecent() {
  try {
    const raw = JSON.parse(localStorage.getItem(RECENT_KEY) ?? '[]');
    return Array.isArray(raw) ? raw.filter((item) => item && typeof item.path === 'string') : [];
  } catch {
    return [];
  }
}

function writeRecent(items) {
  localStorage.setItem(RECENT_KEY, JSON.stringify(items.slice(0, 8)));
}

function rememberRecent(filePath, name) {
  const items = readRecent().filter((item) => item.path !== filePath);
  items.unshift({ path: filePath, name });
  writeRecent(items);
  renderRecentMenu();
}

function renderRecentMenu() {
  const menu = document.getElementById('recent-menu');
  menu.textContent = '';
  const items = readRecent();

  if (items.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = 'No recent models';
    menu.append(empty);
    return;
  }

  for (const item of items) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'menu-item';
    button.textContent = item.name || item.path;
    button.title = item.path;
    button.addEventListener('click', () => {
      menu.classList.add('hidden');
      loadModelFromPath(item.path);
    });
    menu.append(button);
  }

  const clear = document.createElement('button');
  clear.type = 'button';
  clear.className = 'menu-item subtle';
    clear.textContent = 'Clear list';
  clear.addEventListener('click', () => {
    writeRecent([]);
    renderRecentMenu();
  });
  menu.append(clear);
}

// ----------------------------------- слои PBR-текстуры (Normal / Metallic-Roughness)

// Оригинальные карты и скаляры материалов: WeakMap живёт, пока жив материал модели.
const textureLayerOriginals = new WeakMap();

/**
 * Применить галочки «Normal» и «Metallic / Roughness» к текущей модели.
 * Выключение карты убирает её из материала (normalMap = null; roughnessMap /
 * metalnessMap = null). Для MR металличность сбрасывается в 0, а шероховатость
 * остаётся исходным коэффициентом (обычно 1.0 — матовая диэлектрическая
 * поверхность), иначе при metallicFactor=1.0 модель стала бы зеркальным металлом.
 * Сам GLB, экспорт и ретушь не меняются — это только отображение.
 */
function applyTextureLayerToggles() {
  if (!model) return;
  const { materials } = collectMaterials(model);
  for (const material of materials) {
    if (!material || !material.isMaterial) continue;
    let original = textureLayerOriginals.get(material);
    if (!original) {
      original = {
        normalMap: material.normalMap || null,
        roughnessMap: material.roughnessMap || null,
        metalnessMap: material.metalnessMap || null,
        roughness: material.roughness,
        metalness: material.metalness
      };
      textureLayerOriginals.set(material, original);
    }
    const hasNormal = !!original.normalMap;
    const hasMr = !!(original.roughnessMap || original.metalnessMap);
    if (!hasNormal && !hasMr) continue;

    let changed = false;
    const set = (key, value) => {
      if (material[key] !== value) {
        material[key] = value;
        changed = true;
      }
    };

    set('normalMap', hasNormal && settings.showNormalMap ? original.normalMap : null);
    if (hasMr) {
      set('roughnessMap', settings.showMrMap ? original.roughnessMap : null);
      set('metalnessMap', settings.showMrMap ? original.metalnessMap : null);
      // Выключенный MR-слой: диэлектрик (metalness=0) с исходной шероховатостью
      // (обычно 1.0). При включённом обратно возвращаются и карты, и скаляры.
      const nextMetal = settings.showMrMap ? original.metalness : 0;
      if (Number.isFinite(nextMetal)) set('metalness', nextMetal);
      if (Number.isFinite(original.roughness)) set('roughness', original.roughness);
    }
    if (changed) material.needsUpdate = true;
  }
}

function applyUnlit(enabled) {
  if (!model) return;
  for (const material of collectMaterials(model).materials) {
    if (!material?.isMaterial) continue;
    if (enabled && !unlitHooks.has(material)) {
      const oldCompile = material.onBeforeCompile;
      const oldKey = material.customProgramCacheKey;
      unlitHooks.set(material, { oldCompile, oldKey });
      material.onBeforeCompile = function (shader, renderer) {
        oldCompile.call(this, shader, renderer);
        shader.fragmentShader = shader.fragmentShader.replace(
          /vec3 outgoingLight = [^;]+;/,
          'vec3 outgoingLight = diffuseColor.rgb;'
        );
      };
      material.customProgramCacheKey = function () {
        return `${oldKey.call(this)}|ultratex-unlit`;
      };
      material.needsUpdate = true;
    } else if (!enabled && unlitHooks.has(material)) {
      const { oldCompile, oldKey } = unlitHooks.get(material);
      material.onBeforeCompile = oldCompile;
      material.customProgramCacheKey = oldKey;
      unlitHooks.delete(material);
      material.needsUpdate = true;
    }
  }
}

function wireTextureLayerToggles() {
  const normal = document.getElementById('chk-show-normal');
  const mr = document.getElementById('chk-show-mr');
  normal?.addEventListener('change', () => {
    settings.showNormalMap = !!normal.checked;
    saveUtxPrefs({ showNormalMap: settings.showNormalMap });
    applyTextureLayerToggles();
  });
  mr?.addEventListener('change', () => {
    settings.showMrMap = !!mr.checked;
    saveUtxPrefs({ showMrMap: settings.showMrMap });
    applyTextureLayerToggles();
  });
}

// --------------------------------------------- файлы в той же папке (PgUp/PgDn)

const collator = new Intl.Collator('ru', { numeric: true, sensitivity: 'base' });

const SORTERS = {
  name: (a, b) => collator.compare(a.name, b.name),
  'name-desc': (a, b) => collator.compare(b.name, a.name),
  date: (a, b) => a.modified - b.modified || collator.compare(a.name, b.name),
  'date-desc': (a, b) => b.modified - a.modified || collator.compare(a.name, b.name)
};

// currentFilePath — что открыто; folder.cursor — на каком файле стоит переключение
// (он сдвигается и если файл оказалось нельзя прочитать, чтобы не ходить по кругу).
let currentFilePath = null;
let folder = { dir: null, items: [], index: -1, cursor: -1 };
let navigating = false;

/** На Windows путь может отличаться регистром и разделителями — сравниваем по ключу. */
function pathKey(filePath) {
  return filePath.replace(/\\/g, '/').toLowerCase();
}

function dirOf(filePath) {
  const trimmed = filePath.replace(/[/\\]+$/, '');
  const cut = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'));
  return cut > 0 ? trimmed.slice(0, cut) : null;
}

function clearFolder() {
  currentFilePath = null;
  folder = { dir: null, items: [], index: -1, cursor: -1 };
}

function sortFolder() {
  const sorter = SORTERS[settings.folderSort] ?? SORTERS.name;
  folder.items.sort(sorter);
  folder.index = currentFilePath ? folder.items.findIndex((item) => pathKey(item.path) === pathKey(currentFilePath)) : -1;
  folder.cursor = folder.index;
}

/** Обновляет список моделей в папке только что открытого файла. */
async function rememberFolder(filePath) {
  const dir = dirOf(filePath);

  if (!bridge?.listModels || !dir) {
    clearFolder();
    return;
  }

  let result;
  try {
    result = await bridge.listModels(dir);
  } catch (error) {
    result = { ok: false, error: error?.message ?? String(error) };
  }

  if (!result?.ok) {
    clearFolder();
    UI.toast(`Could not read folder: ${result?.error ?? 'Error'}`, 'error', 8000);
    return;
  }

  currentFilePath = filePath;
  folder = { dir: result.dir, items: result.items, index: -1, cursor: -1 };
  sortFolder();
  if (result.truncated) UI.toast(`Folder contains too many models; showing the first ${folder.items.length}`, 'info', 7000);
}

function folderHudLabel() {
  if (folder.items.length === 0) return '';
  const position = folder.cursor >= 0 ? `${folder.cursor + 1} / ${folder.items.length}` : `${folder.items.length} files`;
  const sort = SORT_LABELS[settings.folderSort] ?? '';
  return sort ? `${position} · ${sort}` : position;
}

/** PageDown — следующий файл в папке, PageUp — предыдущий; порядок выбирается в панели. */
async function navigateFolder(step) {
  if (navigating) return;

  if (!bridge?.listModels) {
    UI.toast('Switching files by path is available in the Electron app', 'info', 6000);
    return;
  }
  if (folder.items.length === 0) {
    UI.toast('The folder containing this model is unknown', 'info', 6000);
    return;
  }
  if (folder.items.length === 1) {
    UI.toast(`This is the only supported model in ${folder.dir}`, 'info', 5000);
    return;
  }

  const count = folder.items.length;
  let index = (folder.cursor < 0 ? 0 : folder.cursor) + step;
  if (index < 0) index = count - 1; // список замыкается
  if (index >= count) index = 0;

  folder.cursor = index;
  navigating = true;
  try {
    await loadModelFromPath(folder.items[index].path, { keepAngles: true });
  } finally {
    navigating = false;
  }
}

// ----------------------------------------------------------------------- камера

function updateModelBounds() {
  box.setFromObject(model);
  if (box.isEmpty()) return false;
  box.getSize(size);
  box.getCenter(center);
  maxDim = Math.max(size.x, size.y, size.z) || 1;
  return true;
}

function currentDirection(targetVector) {
  const direction = activeCamera.position.clone().sub(targetVector);
  if (direction.lengthSq() < 1e-12) direction.copy(DEFAULT_VIEW_DIR);
  return direction.normalize();
}

function frameView({ resetAngles = false } = {}) {
  if (!model) return;
  if (!updateModelBounds()) return;

  const orbit = controls.orbit;
  const aspect = Math.max(stage.clientWidth, 1) / Math.max(stage.clientHeight, 1);

  const verticalFov = THREE.MathUtils.degToRad(settings.fov);
  const horizontalFov = 2 * Math.atan(Math.tan(verticalFov / 2) * aspect);
  const minFov = Math.min(verticalFov, horizontalFov);

  fitDistance = ((maxDim / 2) / Math.sin(minFov / 2)) * 1.2;
  fitViewSize = maxDim * 1.25;

  perspCamera.fov = settings.fov;
  perspCamera.aspect = aspect;
  perspCamera.near = Math.max(maxDim / 1000, 1e-4);
  perspCamera.far = maxDim * 1000;
  perspCamera.updateProjectionMatrix();

  orthoCamera.top = fitViewSize / 2;
  orthoCamera.bottom = -fitViewSize / 2;
  orthoCamera.right = (fitViewSize / 2) * aspect;
  orthoCamera.left = -(fitViewSize / 2) * aspect;
  orthoCamera.near = -fitViewSize * 50;
  orthoCamera.far = fitViewSize * 50;
  orthoCamera.zoom = 1;
  orthoCamera.updateProjectionMatrix();

  const direction = resetAngles ? DEFAULT_VIEW_DIR.clone() : currentDirection(orbit.target);
  orbit.target.copy(center);

  const distance = settings.ortho ? maxDim * 3 : fitDistance;
  activeCamera.position.copy(center).addScaledVector(direction, distance);
  activeCamera.lookAt(center);

  orbit.minDistance = maxDim * 0.01;
  orbit.maxDistance = maxDim * 200;

  rebuildGrid();
  orbit.update();
}

const VIEW_DIRECTIONS = {
  front: new THREE.Vector3(0, 0, 1),
  back: new THREE.Vector3(0, 0, -1),
  top: new THREE.Vector3(0, 1, 0),
  bottom: new THREE.Vector3(0, -1, 0),
  right: new THREE.Vector3(1, 0, 0),
  left: new THREE.Vector3(-1, 0, 0),
  iso: DEFAULT_VIEW_DIR.clone()
};

function setStandardView(kind) {
  if (!model) return;
  const direction = (VIEW_DIRECTIONS[kind] ?? VIEW_DIRECTIONS.iso).clone();
  const distance = settings.ortho ? maxDim * 3 : fitDistance;
  controls.orbit.target.copy(center);
  activeCamera.position.copy(center).addScaledVector(direction, distance);
  activeCamera.up.set(0, 1, 0);
  activeCamera.lookAt(center);
  controls.orbit.update();
}

function setProjection(useOrtho) {
  if (settings.ortho === useOrtho && activeCamera === (useOrtho ? orthoCamera : perspCamera)) return;
  settings.ortho = useOrtho;

  const orbit = controls.orbit;
  const target = orbit.target.clone();
  const direction = currentDirection(target);
  const halfFov = Math.tan(THREE.MathUtils.degToRad(settings.fov) / 2);

  if (useOrtho) {
    const visibleHeight = 2 * activeCamera.position.distanceTo(target) * halfFov;
    orthoCamera.zoom = Math.max(fitViewSize / Math.max(visibleHeight, 1e-9), 1e-6);
    orthoCamera.position.copy(target).addScaledVector(direction, maxDim * 3);
    orthoCamera.lookAt(target);
    orthoCamera.updateProjectionMatrix();
    activeCamera = orthoCamera;
  } else {
    const visibleHeight = (orthoCamera.top - orthoCamera.bottom) / orthoCamera.zoom;
    const distance = Math.max(visibleHeight / (2 * halfFov), maxDim * 0.011);
    perspCamera.position.copy(target).addScaledVector(direction, distance);
    perspCamera.lookAt(target);
    perspCamera.updateProjectionMatrix();
    activeCamera = perspCamera;
  }

  controls.setObject(activeCamera);
}

function setFov(newFov) {
  const oldHalf = Math.tan(THREE.MathUtils.degToRad(settings.fov) / 2);
  settings.fov = newFov;
  const newHalf = Math.tan(THREE.MathUtils.degToRad(newFov) / 2);

  if (settings.ortho) {
    orthoCamera.zoom *= oldHalf / newHalf;
    orthoCamera.updateProjectionMatrix();
    return;
  }

  const target = controls.orbit.target;
  const direction = currentDirection(target);
  const distance = Math.max(activeCamera.position.distanceTo(target) * (oldHalf / newHalf), maxDim * 0.011);
  perspCamera.fov = newFov;
  perspCamera.updateProjectionMatrix();
  perspCamera.position.copy(target).addScaledVector(direction, distance);
  controls.orbit.update();
}

function onResize() {
  const width = Math.max(stage.clientWidth, 1);
  const height = Math.max(stage.clientHeight, 1);
  renderer.setSize(width, height, false);
  Studio.resizeStudio(); // холст росписи совпадает с размером сцены

  const aspect = width / height;
  perspCamera.aspect = aspect;
  perspCamera.updateProjectionMatrix();

  const viewHeight = orthoCamera.top - orthoCamera.bottom;
  orthoCamera.left = (-viewHeight * aspect) / 2;
  orthoCamera.right = (viewHeight * aspect) / 2;
  orthoCamera.updateProjectionMatrix();
}

// --------------------------------------- виртуальная камера глубины во вьюпорте

/** Поза предустановленной камеры UltraTex в нормированных координатах (three.js: взгляд вдоль -Z). */
function depthPresetPose(name) {
  const preset = DEPTH_PRESETS[name] || DEPTH_PRESETS.front;
  const probe = new THREE.PerspectiveCamera(DEPTH_CAM_FOV, 1, 0.01, 100);
  probe.position.set(...preset.position);
  probe.up.set(...preset.up);
  probe.lookAt(0, 0, 0);
  probe.updateMatrixWorld(true);
  return { position: probe.position.clone(), quaternion: probe.quaternion.clone() };
}

// ------------------------------------------------- поворот модели в сцене (90°)

/**
 * Применить ориентацию модели: поворот «Оси» (Z вверх) и пользовательский
 * objectRot. Пользовательский поворот — вокруг центра модели в мировых осях
 * вьюпорта, поэтому модель остаётся на месте (bounds-центр не уезжает).
 */
function applyModelOrientation() {
  if (!model) return;
  displayQuat.setFromEuler(new THREE.Euler(settings.upAxis === 'z' ? -Math.PI / 2 : 0, 0, 0));

  // Центр геометрии в локальных координатах glTF (без поворотов и смещения).
  model.quaternion.identity();
  model.position.set(0, 0, 0);
  model.updateMatrixWorld(true);
  const local = new THREE.Box3().setFromObject(model).getCenter(new THREE.Vector3());
  const baseCenter = local.clone().applyQuaternion(displayQuat);

  const rotatedCenter = baseCenter.clone().applyQuaternion(objectRot);
  model.quaternion.copy(objectRot).multiply(displayQuat);
  model.position.copy(baseCenter).sub(rotatedCenter);
  model.updateMatrixWorld(true);
}

/** Повернуть модель в сцене на 90° вокруг оси X/Y/Z мировых осей вьюпорта. */
function rotateObject(axis, degrees) {
  if (!model) return;
  const vector = new THREE.Vector3(axis === 'x' ? 1 : 0, axis === 'y' ? 1 : 0, axis === 'z' ? 1 : 0);
  if (vector.lengthSq() < 0.5) return;
  const angle = THREE.MathUtils.degToRad(Number.isFinite(Number(degrees)) ? Number(degrees) : 0);
  if (!angle) return;
  objectRot.premultiply(new THREE.Quaternion().setFromAxisAngle(vector, angle)).normalize();
  applyModelOrientation();
  refreshDepthCamFrame(); // центр/радиус и гизмо глубинной камеры (поза камеры не меняется)
  invalidateRefgenDepth(); // превью глубины от старой ориентации модели
  renderInfo(lastMeta);
}

function resetObjectRotation() {
  if (!model) return;
  objectRot.identity();
  applyModelOrientation();
  refreshDepthCamFrame();
  invalidateRefgenDepth();
  renderInfo(lastMeta);
}

/** Поворот модели, выраженный в базисных (нормированных) координатах камеры/движка. */
function objectRotationInMeshFrame() {
  return displayQuat.clone().invert().multiply(objectRot).multiply(displayQuat);
}

function objectIsRotated() {
  const rel = objectRotationInMeshFrame();
  return Math.abs(Math.abs(rel.w) - 1) > 1e-6;
}

/**
 * Поза виртуальной камеры в системе координат меша (как её ждёт движок):
 * камера стоит на месте в сцене, а повёрнутый объект эквивалентен обратному
 * повороту камеры вокруг центра модели.
 */
function depthCamEnginePose() {
  const relInv = objectRotationInMeshFrame().invert();
  return {
    position: depthCam.position.clone().applyQuaternion(relInv),
    quaternion: depthCam.quaternion.clone().premultiply(relInv)
  };
}

/** Радиус описанной сферы вокруг `at` по вершинам модели (как normalize в prepare_geometry). */
function computeSphereRadius(root, at) {
  let maxSq = 0;
  const vertex = new THREE.Vector3();
  root.updateMatrixWorld(true);
  root.traverse((node) => {
    if (!node.isMesh) return;
    const position = node.geometry?.attributes?.position;
    if (!position) return;
    for (let i = 0; i < position.count; i++) {
      vertex.fromBufferAttribute(position, i).applyMatrix4(node.matrixWorld);
      const d = vertex.distanceToSquared(at);
      if (d > maxSq) maxSq = d;
    }
  });
  return Math.sqrt(maxSq);
}

/** Лучи и рамка кадра виртуальной камеры (локальные координаты: камера в нуле, взгляд -Z). */
function refreshDepthFrustum() {
  const frustum = depthCam.frustum;
  if (!frustum) return;
  const distance = Math.max(depthCam.position.length(), 0.05);
  const length = Math.max(0.1, Math.min(distance * 0.55, distance - 0.05));
  const half = length * Math.tan(THREE.MathUtils.degToRad(DEPTH_CAM_FOV) / 2);
  const corners = [[half, half], [-half, half], [-half, -half], [half, -half]];
  const array = frustum.geometry.attributes.position.array;
  const apexZ = -0.147;
  let offset = 0;
  for (const [x, y] of corners) { // 4 луча от объектива к углам кадра
    array[offset++] = 0; array[offset++] = 0; array[offset++] = apexZ;
    array[offset++] = x; array[offset++] = y; array[offset++] = -length;
  }
  for (let i = 0; i < 4; i++) { // рамка кадра
    const [x1, y1] = corners[i];
    const [x2, y2] = corners[(i + 1) % 4];
    array[offset++] = x1; array[offset++] = y1; array[offset++] = -length;
    array[offset++] = x2; array[offset++] = y2; array[offset++] = -length;
  }
  frustum.geometry.attributes.position.needsUpdate = true;
}

function createDepthGizmo() {
  const group = new THREE.Group();
  group.name = 'depth-camera';
  group.visible = false;

  const matBody = new THREE.MeshBasicMaterial({
    color: DEPTH_CAM_COLOR, transparent: true, opacity: 0.92,
    depthTest: false, depthWrite: false, toneMapped: false
  });
  const matLine = new THREE.LineBasicMaterial({
    color: DEPTH_CAM_COLOR, transparent: true, opacity: 0.95,
    depthTest: false, depthWrite: false, toneMapped: false
  });

  const body = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.08, 0.15), matBody);
  body.position.set(0, 0, 0.01);
  body.renderOrder = 952;

  const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.034, 0.085, 20), matBody);
  lens.rotation.x = Math.PI / 2;
  lens.position.set(0, 0, -0.105);
  lens.renderOrder = 953;

  const topMark = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.028, 0.055), matBody); // метка «верх» кадра
  topMark.position.set(0, 0.054, 0.02);
  topMark.renderOrder = 953;

  const frustumGeometry = new THREE.BufferGeometry();
  frustumGeometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(16 * 3), 3));
  const frustum = new THREE.LineSegments(frustumGeometry, matLine);
  frustum.frustumCulled = false;
  frustum.renderOrder = 951;

  // Невидимая сфера-хват для raycast (клик, перетаскивание, колесо).
  const hit = new THREE.Mesh(
    new THREE.SphereGeometry(0.22, 12, 8),
    new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthTest: false, depthWrite: false, colorWrite: false })
  );
  hit.position.set(0, 0, -0.04);
  hit.renderOrder = 950;

  group.add(body, lens, topMark, frustum, hit);
  scene.add(group);
  depthCam.group = group;
  depthCam.hit = hit;
  depthCam.frustum = frustum;
  depthCam.matBody = matBody;
  depthCam.matLine = matLine;
  refreshDepthFrustum();
  updateDepthGizmo();
}

/** Переносит позу из нормированных координат в мир вьюпорта (по текущим bounds модели). */
function updateDepthGizmo() {
  const group = depthCam.group;
  if (!group) return;
  const visible = depthCam.enabled && !!model && depthCam.ready && panelTab !== 'retouch';
  group.visible = visible;
  if (!visible) return;
  const scale = depthCam.radius * 2; // нормированные единицы движка -> мир вьюпорта
  // Камера глубины привязана к базисной (не повёрнутой) ориентации: displayQuat, без objectRot.
  group.position.copy(depthCam.position).multiplyScalar(scale).applyQuaternion(displayQuat).add(depthCam.center);
  group.quaternion.copy(displayQuat).multiply(depthCam.quaternion);
  group.scale.setScalar(scale);
  group.updateMatrixWorld(true);

  const active = depthCam.dragging || depthCam.hover;
  depthCam.matBody.color.setHex(active ? DEPTH_CAM_COLOR_ACTIVE : DEPTH_CAM_COLOR);
  depthCam.matLine.color.setHex(active ? DEPTH_CAM_COLOR_ACTIVE : DEPTH_CAM_COLOR);
  refreshDepthFrustum();
}

/** Центр и радиус описанной сферы модели — после загрузки/поворота модели. */
function refreshDepthCamFrame() {
  if (!model || !updateModelBounds()) {
    depthCam.ready = false;
    if (depthCam.group) depthCam.group.visible = false;
    return;
  }
  const radius = computeSphereRadius(model, center);
  depthCam.center.copy(center);
  depthCam.radius = radius > 1e-9 ? radius : Math.max(maxDim * 0.5, 1e-6);
  depthCam.ready = true;
  updateDepthGizmo();
  syncDepthCamUi(); // «модель повёрнута» / дистанция в строке состояния камеры
  // Если открыта вкладка «Референс», камера должна быть видна во вьюпорте.
  if (panelTab === 'refgen') revealDepthCamera();
}

function depthCamLabel() {
  if (depthCam.view === 'custom') {
    return `Custom (dragged in viewport, distance ${depthCam.position.length().toFixed(2)})`;
  }
  return `${depthCam.view} (preset camera)`;
}

function syncDepthCamUi() {
  const select = document.getElementById('utx-refgen-view');
  if (select) {
    select.value = depthCam.view === 'custom' ? 'custom' : (DEPTH_PRESETS[depthCam.view] ? depthCam.view : 'front');
  }
  const info = document.getElementById('utx-refgen-caminfo');
  if (info) {
    info.textContent = `Depth camera: ${depthCamLabel()}${objectIsRotated() ? ' · model rotated' : ''}`;
    info.title = 'Drag the camera with the left mouse button; Shift+drag or the wheel over it moves it closer or farther';
  }
}

function depthCamPrefs() {
  if (depthCam.view !== 'custom') return { refgenView: depthCam.view, refgenCamera: null };
  return {
    refgenView: 'custom',
    refgenCamera: {
      position: depthCam.position.toArray().map((v) => Number(v.toFixed(5))),
      quaternion: depthCam.quaternion.toArray().map((v) => Number(v.toFixed(6)))
    }
  };
}

function invalidateRefgenDepth() {
  if (utx.refgen.depthDataUrl || utx.refgen.depthPath) setRefgenImage('depth', null, null);
}

function onDepthCamEdited({ clearDepth = true, save = true } = {}) {
  syncDepthCamUi();
  updateDepthGizmo();
  if (clearDepth) invalidateRefgenDepth();
  if (save) saveUtxPrefs(depthCamPrefs());
}

/** Установить стандартную камеру (front/left/back/right/top/bottom) — как у пайплайна. */
function setDepthPreset(name, { silent = false } = {}) {
  const key = DEPTH_PRESETS[name] ? name : 'front';
  const pose = depthPresetPose(key);
  depthCam.position.copy(pose.position);
  depthCam.quaternion.copy(pose.quaternion);
  depthCam.view = key;
  if (silent) {
    updateDepthGizmo();
    syncDepthCamUi();
  } else {
    onDepthCamEdited();
  }
}

function restoreDepthCamPrefs(prefs) {
  const show = document.getElementById('utx-refgen-cam-show');
  const enabled = prefs.refgenCamShow !== false;
  if (show) show.checked = enabled;
  depthCam.enabled = enabled;

  const savedView = typeof prefs.refgenView === 'string' ? prefs.refgenView : 'front';
  const saved = prefs.refgenCamera;
  let restored = false;
  if (savedView === 'custom' && saved && Array.isArray(saved.position) && Array.isArray(saved.quaternion)
      && saved.position.length === 3 && saved.quaternion.length === 4
      && saved.position.every(Number.isFinite) && saved.quaternion.every(Number.isFinite)) {
    const position = new THREE.Vector3().fromArray(saved.position);
    const quaternion = new THREE.Quaternion().fromArray(saved.quaternion);
    const dist = position.length();
    if (dist >= 0.05 && dist <= 50 && quaternion.lengthSq() > 1e-8) {
      quaternion.normalize();
      depthCam.position.copy(position);
      depthCam.quaternion.copy(quaternion);
      depthCam.view = 'custom';
      restored = true;
    }
  }
  if (!restored) {
    const key = DEPTH_PRESETS[savedView] ? savedView : 'front';
    const pose = depthPresetPose(key);
    depthCam.position.copy(pose.position);
    depthCam.quaternion.copy(pose.quaternion);
    depthCam.view = key;
  }
  updateDepthGizmo();
  syncDepthCamUi();
}

function depthGizmoHit(clientX, clientY) {
  if (!depthCam.group || !depthCam.group.visible || !depthCam.hit) return false;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(rect.width, 1);
  const height = Math.max(rect.height, 1);
  const ndc = new THREE.Vector2(
    ((clientX - rect.left) / width) * 2 - 1,
    -((clientY - rect.top) / height) * 2 + 1
  );
  activeCamera.updateMatrixWorld();
  depthCam.ray.setFromCamera(ndc, activeCamera);
  return depthCam.ray.intersectObject(depthCam.hit, false).length > 0;
}

/** Попадает ли центр виртуальной камеры в кадр вьюпорта (не за камерой и не за краем). */
function depthGizmoInView(margin = 0.86) {
  if (!depthCam.group?.visible) return false;
  activeCamera.updateMatrixWorld();
  const world = new THREE.Vector3().setFromMatrixPosition(depthCam.hit.matrixWorld);
  const ndc = world.clone().project(activeCamera);
  return ndc.z > -1 && ndc.z < 1 && Math.abs(ndc.x) <= margin && Math.abs(ndc.y) <= margin;
}

/**
 * Показать виртуальную камеру во вьюпорте: если она вне кадра (типично для front:
 * камера движка стоит дальше вьюпорта и оказывается за ним), отодвигаем камеру
 * вьюпорта и смотрим сбоку, чтобы были видны и модель, и корпус камеры с рамкой кадра.
 */
function revealDepthCamera({ force = false } = {}) {
  if (!model || !depthCam.ready || !depthCam.enabled || !depthCam.group?.visible) return false;
  if (!force && depthGizmoInView()) return false;
  const world = new THREE.Vector3().setFromMatrixPosition(depthCam.hit.matrixWorld);
  const camOffset = world.clone().sub(depthCam.center);
  const camDist = camOffset.length();
  if (camDist < 1e-6) return false;
  const camDir = camOffset.clone().divideScalar(camDist);

  const side = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), camDir);
  if (side.lengthSq() < 1e-6) side.set(1, 0, 0); // камера строго сверху/снизу
  side.normalize();
  const viewDir = camDir.clone().multiplyScalar(0.4)
    .addScaledVector(side, 0.9)
    .add(new THREE.Vector3(0, 0.35, 0))
    .normalize();

  const aspect = Math.max(stage.clientWidth, 1) / Math.max(stage.clientHeight, 1);
  const verticalFov = THREE.MathUtils.degToRad(settings.fov);
  const horizontalFov = 2 * Math.atan(Math.tan(verticalFov / 2) * aspect);
  const halfMin = Math.min(verticalFov, horizontalFov) / 2;
  const sphere = Math.max(depthCam.radius, camDist + depthCam.radius * 0.15);
  const distance = Math.max((sphere / Math.sin(Math.max(halfMin, 1e-3))) * 1.12, maxDim * 0.5);
  const target = depthCam.center.clone();

  controls.orbit.target.copy(target);
  if (settings.ortho) {
    orthoCamera.position.copy(target).addScaledVector(viewDir, maxDim * 3);
    orthoCamera.up.set(0, 1, 0);
    orthoCamera.lookAt(target);
    const visible = 2 * distance * Math.tan(verticalFov / 2);
    orthoCamera.zoom = Math.max((orthoCamera.top - orthoCamera.bottom) / Math.max(visible, 1e-6), 1e-4);
    orthoCamera.updateProjectionMatrix();
  } else {
    perspCamera.position.copy(target).addScaledVector(viewDir, distance);
    perspCamera.up.set(0, 1, 0);
    perspCamera.lookAt(target);
  }
  controls.orbit.update();
  return true;
}

function maybeRevealDepthCamera() {
  if (!(depthCam.enabled && model && depthCam.ready)) return;
  if (!depthGizmoInView()) revealDepthCamera({ force: true });
}

/** Тянем камеру: по горизонтали — вокруг вертикали вьюпорта, по вертикали — наклон (до полюса). */
function applyDepthDrag(dx, dy, shiftKey = false) {
  if (!depthCam.ready || !model) return;
  const distance = depthCam.position.length();
  if (distance < 1e-6) return;

  if (shiftKey) { // Shift+ЛКМ — приблизить/отдалить
    if (dy !== 0) dollyDepthCamera(Math.exp(dy * 0.0035));
    return;
  }

  const qModelInv = displayQuat.clone().invert(); // оси камеры заданы в базисной (не повёрнутой) системе
  const upAxis = new THREE.Vector3(0, 1, 0).applyQuaternion(qModelInv); // вертикаль вьюпорта в нормированных координатах
  const offset = depthCam.position.clone();

  const dAzimuth = dx * 0.008;
  if (Math.abs(dAzimuth) > 1e-7) {
    const qAz = new THREE.Quaternion().setFromAxisAngle(upAxis, dAzimuth);
    offset.applyQuaternion(qAz);
    depthCam.quaternion.premultiply(qAz);
  }
  if (dy !== 0) {
    const rightAxis = new THREE.Vector3(1, 0, 0).applyQuaternion(depthCam.quaternion); // правая ось камеры (в локальных координатах)
    const elevation = Math.asin(THREE.MathUtils.clamp(offset.dot(upAxis) / distance, -1, 1));
    const target = THREE.MathUtils.clamp(elevation - dy * 0.008, -Math.PI / 2, Math.PI / 2);
    const angle = elevation - target;
    if (Math.abs(angle) > 1e-7) {
      const qTilt = new THREE.Quaternion().setFromAxisAngle(rightAxis, angle);
      offset.applyQuaternion(qTilt);
      depthCam.quaternion.premultiply(qTilt);
    }
  }
  depthCam.quaternion.normalize();
  depthCam.position.copy(offset);
  depthCam.view = 'custom';
  onDepthCamEdited({ save: false });
}

/** Изменить дистанцию камеры глубины (множитель > 1 — дальше). */
function dollyDepthCamera(factor) {
  if (!depthCam.ready || !model || !Number.isFinite(factor) || factor <= 0) return;
  const distance = depthCam.position.length();
  if (distance < 1e-6) return;
  const next = THREE.MathUtils.clamp(distance * factor, DEPTH_CAM_DISTANCE_MIN, DEPTH_CAM_DISTANCE_MAX);
  if (Math.abs(next - distance) < 1e-6) return;
  depthCam.position.multiplyScalar(next / distance);
  depthCam.view = 'custom';
  onDepthCamEdited();
}

function wheelDepthFactor(deltaY, deltaMode) {
  let delta = deltaY;
  if (deltaMode === 1) delta *= 16;
  else if (deltaMode === 2) delta *= 100;
  const steps = Math.min(Math.abs(delta), 240);
  return Math.exp(Math.sign(delta) * steps * 0.0022);
}

function wireDepthCamera() {
  const resetHover = () => {
    if (!depthCam.hover) return;
    depthCam.hover = false;
    updateDepthGizmo();
    if (!depthCam.dragging) canvas.style.cursor = '';
  };

  // Capture-фаза на window: перехватываем событие раньше OrbitControls/росписи.
  window.addEventListener('pointerdown', (event) => {
    if (event.pointerType !== 'mouse' || event.button !== 0) return;
    if (!depthCam.group || !depthCam.group.visible) return;
    if (!depthGizmoHit(event.clientX, event.clientY)) return;
    event.preventDefault();
    event.stopPropagation();
    event.stopImmediatePropagation();
    depthCam.dragging = true;
    depthCam.pointerId = event.pointerId;
    depthCam.lastX = event.clientX;
    depthCam.lastY = event.clientY;
    depthCam.hover = true;
    canvas.style.cursor = 'grabbing';
    updateDepthGizmo();
  }, true);

  window.addEventListener('pointermove', (event) => {
    if (event.pointerType !== 'mouse') return;
    if (depthCam.dragging) {
      if (depthCam.pointerId !== null && event.pointerId !== depthCam.pointerId) return;
      const dx = event.clientX - depthCam.lastX;
      const dy = event.clientY - depthCam.lastY;
      depthCam.lastX = event.clientX;
      depthCam.lastY = event.clientY;
      event.preventDefault();
      event.stopPropagation();
      if (dx !== 0 || dy !== 0) applyDepthDrag(dx, dy, event.shiftKey);
      return;
    }
    if (!depthCam.group || !depthCam.group.visible || event.target !== canvas) {
      resetHover();
      return;
    }
    const hover = depthGizmoHit(event.clientX, event.clientY);
    if (hover !== depthCam.hover) {
      depthCam.hover = hover;
      updateDepthGizmo();
      canvas.style.cursor = hover ? 'grab' : '';
    }
  }, true);

  const endDrag = (event) => {
    if (!depthCam.dragging) return;
    if (event.pointerId !== undefined && depthCam.pointerId !== null && event.pointerId !== depthCam.pointerId) return;
    depthCam.dragging = false;
    depthCam.pointerId = null;
    const hover = event.type === 'pointerup' && event.pointerType === 'mouse'
      && depthGizmoHit(event.clientX, event.clientY);
    depthCam.hover = hover;
    canvas.style.cursor = hover ? 'grab' : '';
    updateDepthGizmo();
    saveUtxPrefs(depthCamPrefs());
  };
  window.addEventListener('pointerup', endDrag, true);
  window.addEventListener('pointercancel', endDrag, true);

  window.addEventListener('wheel', (event) => {
    if (!depthCam.group || !depthCam.group.visible || event.target !== canvas) return;
    if (!depthGizmoHit(event.clientX, event.clientY)) return;
    event.preventDefault();
    event.stopPropagation();
    event.stopImmediatePropagation();
    dollyDepthCamera(wheelDepthFactor(event.deltaY, event.deltaMode));
  }, { capture: true, passive: false });
}

// -------------------------------------------- вкладки панели (как в браузере)

const PANEL_TABS = ['texture', 'refgen', 'retouch', 'model'];

function setPanelTab(name, { save = true, focus = false } = {}) {
  if (!PANEL_TABS.includes(name)) name = 'texture';
  const previous = panelTab;
  panelTab = name;
  document.querySelectorAll('#panel .panel-tab').forEach((tab) => {
    const on = tab.dataset.tab === name;
    tab.classList.toggle('active', on);
    tab.setAttribute('aria-selected', on ? 'true' : 'false');
    tab.tabIndex = on ? 0 : -1;
    if (on && focus) tab.focus();
  });
  document.querySelectorAll('#panel .panel-pane').forEach((pane) => {
    pane.classList.toggle('hidden', pane.dataset.pane !== name);
  });
  if (name === 'retouch') enterRetouch();
  else if (previous === 'retouch') leaveRetouch();
  document.getElementById('retouch-tools')?.classList.toggle('hidden', name !== 'retouch');
  document.getElementById('rt-brush-settings')?.classList.toggle('hidden', name !== 'retouch');
  updateRetouchUi();
  updateDepthGizmo(); // на вкладке «Ретушь» камера глубины не мешает росписи
  if (save) saveUtxPrefs({ panelTab: name });
  if (name === 'refgen') maybeRevealDepthCamera(); // виртуальная камера должна быть видна в окне
}

function cyclePanelTab(step) {
  const index = Math.max(0, PANEL_TABS.indexOf(panelTab));
  const next = PANEL_TABS[(index + step + PANEL_TABS.length) % PANEL_TABS.length];
  setPanelTab(next);
}

/** Спиннер на вкладке, пока в её разделе идёт задача (как анимация загрузки в браузере). */
function setPanelTabBusy(name, busy) {
  const tab = document.querySelector(`#panel .panel-tab[data-tab="${name}"]`);
  if (tab) tab.classList.toggle('busy', !!busy);
}

function wirePanelTabs() {
  const tablist = document.querySelector('#panel .panel-tabs');
  document.querySelectorAll('#panel .panel-tab').forEach((tab) => {
    tab.addEventListener('click', () => setPanelTab(tab.dataset.tab));
  });
  tablist?.addEventListener('keydown', (event) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const index = Math.max(0, PANEL_TABS.indexOf(panelTab));
    let next = index;
    if (event.key === 'ArrowLeft') next = (index - 1 + PANEL_TABS.length) % PANEL_TABS.length;
    else if (event.key === 'ArrowRight') next = (index + 1) % PANEL_TABS.length;
    else if (event.key === 'Home') next = 0;
    else next = PANEL_TABS.length - 1;
    setPanelTab(PANEL_TABS[next], { focus: true });
  });
  setPanelTab(panelTab, { save: false });
}

// ---------------------------------------------------------------------- панель

function applyWireframe(flag) {
  if (!model) return;
  model.traverse((node) => {
    if (!node.isMesh || !node.material) return;
    for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
      material.wireframe = flag;
    }
  });
}

function renderInfo(meta) {
  const rows = [];
  const materials = model ? collectMaterials(model) : { materials: [], textures: 0 };

  rows.push(['File', meta?.name ?? null]);
  rows.push(['Size', meta?.fileSize ? UI.fmtBytes(meta.fileSize) : null]);
  if (meta?.path) rows.push(['Path', meta.path]);

  if (sourceInfo) {
    rows.push(['glTF', sourceInfo.version]);
    rows.push(['Generator', sourceInfo.generator]);
    rows.push(['Nodes / meshes in file', `${sourceInfo.counts.nodes} / ${sourceInfo.counts.meshes}`]);
    rows.push(['Compression', compressionLabel(sourceInfo)]);
    rows.push(['Animations', sourceInfo.counts.animations === 0 ? 'None' : `${sourceInfo.counts.animations} (not played)`]);
  }

  rows.push(['Meshes in scene', UI.fmtInt(stats.meshes)]);
  rows.push(['Vertices', UI.fmtInt(stats.vertices)]);
  rows.push(['Triangles', UI.fmtInt(stats.triangles)]);
  rows.push(['Materials', UI.fmtInt(materials.materials.length)]);
  rows.push(['Textures', UI.fmtInt(materials.textures)]);

  const studio = Studio.studioState();
  rows.push(['Meshes with UVs (bakeable)', UI.fmtInt(studio.targets)]);
  if (studio.uvless > 0) rows.push(['Meshes without UVs', `${UI.fmtInt(studio.uvless)} — not bakeable`]);

  rows.push(['Dimensions X×Y×Z', model ? UI.fmtSize(size) : null]);
  rows.push(['Up axis', settings.upAxis === 'z' ? 'Z up (model rotated)' : 'Y up']);
  rows.push(['Renderer', renderer.capabilities.isWebGL2 ? 'WebGL 2' : 'WebGL 1']);

  UI.renderKeyValue(infoEl, rows);
}

function compressionLabel(info) {
  const marks = [];
  if (info.hasDraco) marks.push('Draco');
  if (info.hasMeshopt) marks.push('Meshopt');
  if (marks.length === 0) return 'None';
  return marks.join(', ');
}

function updateHud(fps) {
  const orbit = controls.orbit;
  const distance = settings.ortho
    ? `zoom ${orthoCamera.zoom.toFixed(2)}`
    : activeCamera.position.distanceTo(orbit.target).toFixed(2);
  UI.setHud({ fps, distance, tris: model ? stats.triangles : null, nav: folderHudLabel() });
}

// -------------------------------------------------------- Asset Texturing Studio

const UTX_STORE_KEY = 'ultratex-ui';
const UTX_VIEW_REFERENCES = ['back', 'character_left_side', 'character_right_side', 'top', 'bottom'];
let retouchUnsavedNotified = false;

const utx = {
  meshPath: null,
  meshName: null,
  referencePath: null,
  referenceDataUrl: null,
  viewReferencePaths: {},
  viewReferenceDataUrls: {},
  outDir: null,
  defaultOutDir: null,
  running: false,
  cancelling: false,
  retouchReplacementConfirmed: false,
  ready: false,
  previews: [],
  // Референс из бестекстурной модели (глубина вида -> Z-Image Turbo).
  refgen: {
    running: false,
    cancelling: false,
    depthPath: null,
    depthDataUrl: null,
    imagePath: null,
    imageDataUrl: null
  },
  // Локальная ретушь готовой текстуры (Qwen Image 2.1 Turbo, вкладка «Ретушь»).
  retouch: {
    running: false,
    cancelling: false,
    exporting: false,
    resizing: false,
    applying: false,
    activeId: null,
    exportId: null,
    sourceGlb: null,
    referencePath: null,
    referenceDataUrl: null,
    eligible: false,
    reason: 'no-model',
    atlasSize: 0,
    dirty: false,
    resized: false,
    brushErase: false,
    navigationMode: false,
    layers: [], // [{ id, name, visible, opacity }] снизу вверх
    activeLayerId: null,
    layerEraser: false,
    pending: null,
    activeRun: null,
    cropPath: null,
    cropDataUrl: null,
    depthDataUrl: null,
    imagePath: null,
    imageDataUrl: null,
    savedPath: null,
    savedError: null,
    lastStatus: ''
  }
};
let retouchIdCounter = 0;

function nextRetouchId(prefix) {
  retouchIdCounter += 1;
  return `${prefix}-${Date.now().toString(36)}-${retouchIdCounter}`;
}

function loadUtxPrefs() {
  try {
    const raw = JSON.parse(localStorage.getItem(UTX_STORE_KEY) ?? '{}');
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
    if (raw.promptFieldsCleared !== true) {
      // Older builds stored prompts as startup defaults; clear them once, then persist new edits.
      delete raw.prompt;
      delete raw.refgenPrompt;
      delete raw.retouchPrompt;
      raw.promptFieldsCleared = true;
      localStorage.setItem(UTX_STORE_KEY, JSON.stringify(raw));
    }
    return raw;
  } catch {
    return {};
  }
}

function saveUtxPrefs(patch) {
  try {
    localStorage.setItem(UTX_STORE_KEY, JSON.stringify({ ...loadUtxPrefs(), ...patch }));
  } catch {
    // localStorage может быть недоступен — не критично
  }
}

function formatMemory(memory) {
  if (!memory || !Number.isFinite(memory.used) || !Number.isFinite(memory.total) || memory.total <= 0) return 'Unavailable';
  const used = memory.used / (1024 ** 3);
  const total = memory.total / (1024 ** 3);
  const percent = Math.max(0, Math.min(100, Math.round(memory.used / memory.total * 100)));
  return `${used.toFixed(1)} / ${total.toFixed(1)} GB · ${percent}%`;
}

let memoryPollRunning = false;
async function refreshMemoryStats() {
  if (!bridge?.memoryStatus || memoryPollRunning) return;
  memoryPollRunning = true;
  try {
    const status = await bridge.memoryStatus();
    const gpuStat = document.getElementById('gpu-memory-stat');
    const gpuValue = document.getElementById('gpu-memory-value');
    const ramValue = document.getElementById('ram-memory-value');
    if (gpuValue) gpuValue.textContent = formatMemory(status?.gpu);
    if (ramValue) ramValue.textContent = formatMemory(status?.ram);
    gpuStat?.classList.toggle('high', !!status?.gpu && status.gpu.used / status.gpu.total >= 0.85);
    document.getElementById('ram-memory-stat')?.classList.toggle(
      'high',
      !!status?.ram && status.ram.used / status.ram.total >= 0.85
    );
  } catch {
    const gpuValue = document.getElementById('gpu-memory-value');
    if (gpuValue) gpuValue.textContent = 'Unavailable';
  } finally {
    memoryPollRunning = false;
  }
}

function openSettings() {
  const dialog = document.getElementById('settings-dialog');
  if (dialog && !dialog.open) dialog.showModal();
}

async function clearAppCache() {
  const statusEl = document.getElementById('cache-clear-status');
  const button = document.getElementById('btn-clear-cache');
  if (!bridge?.clearCache) {
    if (statusEl) statusEl.textContent = 'Cache cleanup is available in the Electron app.';
    return;
  }
  try {
    const engineStatus = await bridge.engineStatus();
    if (engineStatus?.busy) throw new Error('Wait until the current task finishes before clearing the cache.');
    if (!window.confirm(
      'Clear temporary cache files and cached prompt data? This will not delete source models, output files, or the engine log.'
    )) return;
    if (button) button.disabled = true;
    if (statusEl) statusEl.textContent = 'Clearing cache…';
    const result = await bridge.clearCache();
    if (!result?.ok) throw new Error(result?.error || 'Cache cleanup failed');
    if (statusEl) statusEl.textContent = `Cache cleared (${result.removed} item${result.removed === 1 ? '' : 's'} removed).`;
  } catch (error) {
    if (statusEl) statusEl.textContent = error?.message || 'Cache cleanup failed.';
  } finally {
    if (button) button.disabled = false;
  }
}

function baseName(filePath) {
  if (!filePath) return '';
  const parts = String(filePath).split(/[\\/]/);
  return parts[parts.length - 1] || String(filePath);
}

function escapeHtml(text) {
  return String(text ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function setUtxMesh(filePath, name) {
  utx.meshPath = filePath || null;
  utx.meshName = name || baseName(filePath);
  const el = document.getElementById('utx-mesh');
  if (!el) return;
  el.textContent = utx.meshPath ? utx.meshName : 'Not selected — “Open Model…”';
  el.title = utx.meshPath || '';
}

function setUtxOutDir(dirPath) {
  utx.outDir = dirPath || null;
  const el = document.getElementById('utx-outdir');
  if (!el) return;
  const shown = utx.outDir || utx.defaultOutDir || 'output';
  el.textContent = shown;
  el.title = shown;
  saveUtxPrefs({ outDir: utx.outDir });
}

function showUtxReference(dataUrl) {
  const box = document.getElementById('utx-ref-preview');
  const nameEl = document.getElementById('utx-ref-name');
  utx.referenceDataUrl = dataUrl || null;
  if (box) {
    box.textContent = '';
    if (dataUrl) {
      const img = document.createElement('img');
      img.src = dataUrl;
      img.alt = 'Reference';
      box.append(img);
      box.classList.add('has-image');
      box.title = 'Click to enlarge, or drop another image here';
    } else {
      box.textContent = 'Drop image';
      box.classList.remove('has-image');
      box.title = 'Drop a reference image here or click Choose Image';
    }
  }
  if (nameEl) {
    nameEl.textContent = utx.referencePath ? baseName(utx.referencePath) : 'Not selected';
    nameEl.title = utx.referencePath || '';
  }
}

async function setUtxReference(filePath) {
  if (!filePath) {
    utx.referencePath = null;
    showUtxReference(null);
    saveUtxPrefs({ referencePath: null });
    return false;
  }
  const result = await Engine.readImage(filePath);
  if (!result?.ok) {
    UI.toast(`Could not open image: ${result?.error ?? 'Error'}`, 'error', 8000);
    return false;
  }
  utx.referencePath = filePath;
  showUtxReference(result.dataUrl);
  saveUtxPrefs({ referencePath: filePath });
  return true;
}

async function pickReference() {
  const filePath = await Engine.pickImage();
  if (!filePath) return;
  if (await setUtxReference(filePath)) UI.toast(`Reference: ${baseName(filePath)}`, 'info', 4000);
}

/** Картинка, перетащенная в слот референса. */
async function acceptDroppedReference(file) {
  if (!file) return;
  if (!isImageFile(file)) {
    UI.toast('Only image files are supported: png, jpg, webp, bmp, tif', 'error', 7000);
    return;
  }
  const filePath = bridge?.pathForFile ? bridge.pathForFile(file) : null;
  if (!filePath) {
    UI.toast('Could not get the path of the dropped file', 'error', 7000);
    return;
  }
  if (await setUtxReference(filePath)) UI.toast(`Reference: ${baseName(filePath)}`, 'info', 4000);
}

function showUtxViewReference(view, dataUrl) {
  const box = document.getElementById(`utx-viewref-preview-${view}`);
  const nameEl = document.getElementById(`utx-viewref-name-${view}`);
  const clearButton = document.getElementById(`btn-viewref-clear-${view}`);
  utx.viewReferenceDataUrls[view] = dataUrl || null;
  if (box) {
    box.textContent = '';
    if (dataUrl) {
      const img = document.createElement('img');
      img.src = dataUrl;
      img.alt = `${view} reference`;
      box.append(img);
      box.classList.add('has-image');
      box.title = 'Click to enlarge, or drop another image here';
    } else {
      box.textContent = 'Drop image';
      box.classList.remove('has-image');
      box.title = 'Drop a view reference image here or click Choose Image';
    }
  }
  if (nameEl) {
    nameEl.textContent = utx.viewReferencePaths[view] ? baseName(utx.viewReferencePaths[view]) : 'Not selected';
    nameEl.title = utx.viewReferencePaths[view] || '';
  }
  if (clearButton) {
    clearButton.hidden = !utx.viewReferencePaths[view];
    clearButton.classList.toggle('hidden', !utx.viewReferencePaths[view]);
  }
}

async function setUtxViewReference(view, filePath) {
  if (!filePath) {
    delete utx.viewReferencePaths[view];
    showUtxViewReference(view, null);
    saveUtxPrefs({ viewReferences: { ...utx.viewReferencePaths } });
    return false;
  }
  const result = await Engine.readImage(filePath);
  if (!result?.ok) {
    UI.toast(`Could not open image: ${result?.error ?? 'Error'}`, 'error', 8000);
    return false;
  }
  utx.viewReferencePaths[view] = filePath;
  showUtxViewReference(view, result.dataUrl);
  saveUtxPrefs({ viewReferences: { ...utx.viewReferencePaths } });
  return true;
}

async function acceptDroppedViewReference(view, file) {
  if (!file) return;
  if (!isImageFile(file)) {
    UI.toast('Only image files are supported: png, jpg, webp, bmp, tif', 'error', 7000);
    return;
  }
  const filePath = bridge?.pathForFile ? bridge.pathForFile(file) : null;
  if (!filePath) {
    UI.toast('Could not get the path of the dropped file', 'error', 7000);
    return;
  }
  if (await setUtxViewReference(view, filePath)) {
    UI.toast(`${view.replaceAll('_', ' ')} reference: ${baseName(filePath)}`, 'info', 4000);
  }
}

/**
 * Drag&drop картинки в слот референса (не путать с перетаскиванием моделей).
 * Слот принимает только картинки: файлы 3D-моделей не перехватываются и
 * всплывают к общему обработчику, который откроет модель.
 */
function wireImageDropZone(zoneId, acceptDropped) {
  const zone = document.getElementById(zoneId);
  if (!zone) return;
  const stop = (event) => {
    event.preventDefault();
    event.stopPropagation();
  };
  const clear = () => zone.classList.remove('drag-over');

  zone.addEventListener('dragenter', (event) => {
    if (!isImageDrag(event)) return;
    stop(event);
    zone.classList.add('drag-over');
  });
  zone.addEventListener('dragover', (event) => {
    if (!isImageDrag(event)) return;
    stop(event);
    try {
      event.dataTransfer.dropEffect = 'copy';
    } catch {
      // некоторые браузеры запрещают менять dropEffect
    }
    zone.classList.add('drag-over');
  });
  zone.addEventListener('dragleave', (event) => {
    if (!isImageDrag(event)) {
      clear();
      return;
    }
    stop(event);
    if (!event.relatedTarget || !zone.contains(event.relatedTarget)) clear();
  });
  zone.addEventListener('drop', (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (!isImageFile(file)) {
      clear();
      return; // модель или другой файл — пусть обработает окно
    }
    stop(event);
    clear();
    acceptDropped(file).catch((error) => {
      UI.toast(`Could not use image: ${error?.message ?? error}`, 'error', 7000);
    });
  });
}

function wireReferenceDrop() {
  wireImageDropZone('utx-ref-drop', acceptDroppedReference);
}

async function restoreUtxReference() {
  const prefs = loadUtxPrefs();
  const modelsDir = await Engine.modelsDirectory();
  const comfyDir = await Engine.comfyDirectory();
  const pythonPath = await Engine.pythonPath();
  const modelsDirInput = document.getElementById('models-dir');
  const comfyDirInput = document.getElementById('comfy-dir');
  const pythonPathInput = document.getElementById('python-path');
  if (modelsDirInput && typeof modelsDir === 'string') modelsDirInput.value = modelsDir;
  if (comfyDirInput && typeof comfyDir === 'string') comfyDirInput.value = comfyDir;
  if (pythonPathInput && typeof pythonPath === 'string') pythonPathInput.value = pythonPath;
  const layerBudget = Number(prefs.retouchLayerBudgetMb);
  if (Number.isFinite(layerBudget) && Studio.setRetouchLayerBudgetMB(layerBudget)) {
    document.getElementById('sel-retouch-budget').value = String(layerBudget);
  }
  // Вкладка панели — до первого await, чтобы не мигала «Текстура» при старте.
  setPanelTab(typeof prefs.panelTab === 'string' ? prefs.panelTab : 'texture', { save: false });
  if (prefs.referencePath) {
    const result = await Engine.readImage(prefs.referencePath);
    if (result?.ok) {
      utx.referencePath = prefs.referencePath;
      showUtxReference(result.dataUrl);
    } else {
      utx.referencePath = null;
      showUtxReference(null);
    }
  }
  const savedViewReferences = prefs.viewReferences && typeof prefs.viewReferences === 'object'
    ? prefs.viewReferences
    : {};
  for (const view of UTX_VIEW_REFERENCES) {
    const filePath = savedViewReferences[view];
    if (typeof filePath !== 'string' || !filePath) continue;
    const result = await Engine.readImage(filePath);
    if (result?.ok) {
      utx.viewReferencePaths[view] = filePath;
      showUtxViewReference(view, result.dataUrl);
    }
  }
  if (prefs.outDir) utx.outDir = prefs.outDir;
  if (typeof prefs.seed === 'number') document.getElementById('utx-seed').value = prefs.seed;
  if (typeof prefs.steps === 'number') document.getElementById('utx-steps').value = prefs.steps;
  if (typeof prefs.textureSize === 'string') document.getElementById('utx-texsize').value = prefs.textureSize;
  if (typeof prefs.viewResolution === 'string') document.getElementById('utx-viewres').value = prefs.viewResolution;
  if (prefs.uvMode === 'keep_existing' || prefs.uvMode === 'comfy_gpu') document.getElementById('utx-uvmode').value = prefs.uvMode;
  if (typeof prefs.enhance === 'boolean') document.getElementById('utx-enhance').checked = prefs.enhance;
  if (typeof prefs.generateMr === 'boolean') document.getElementById('utx-mr').checked = prefs.generateMr;
  if (typeof prefs.prompt === 'string') document.getElementById('utx-prompt').value = prefs.prompt;
  restoreDepthCamPrefs(prefs);
  if (typeof prefs.refgenPrompt === 'string') document.getElementById('utx-refgen-prompt').value = prefs.refgenPrompt;
  if (prefs.refgenGenerator === 'qwen' || prefs.refgenGenerator === 'zimage') {
    document.getElementById('utx-refgen-generator').value = prefs.refgenGenerator;
  }
  if (typeof prefs.refgenSeed === 'number' && Number.isFinite(prefs.refgenSeed)) {
    document.getElementById('utx-refgen-seed').value = Math.max(0, Math.round(prefs.refgenSeed));
  }
  // Галочки слоёв PBR-текстуры во вьюпорте.
  if (typeof prefs.showNormalMap === 'boolean') {
    settings.showNormalMap = prefs.showNormalMap;
    const el = document.getElementById('chk-show-normal');
    if (el) el.checked = settings.showNormalMap;
  }
  if (typeof prefs.showMrMap === 'boolean') {
    settings.showMrMap = prefs.showMrMap;
    const el = document.getElementById('chk-show-mr');
    if (el) el.checked = settings.showMrMap;
  }
  settings.unlit = prefs.unlit === true;
  document.getElementById('chk-unlit').checked = settings.unlit;
  applyTextureLayerToggles();
  applyUnlit(settings.unlit);
  // Ретушь: промпт, seed, шаги, размер фрагмента и кисть.
  if (typeof prefs.retouchPrompt === 'string') document.getElementById('rt-prompt').value = prefs.retouchPrompt;
  if (typeof prefs.retouchSeed === 'number' && Number.isFinite(prefs.retouchSeed)) {
    document.getElementById('rt-seed').value = Math.max(0, Math.round(prefs.retouchSeed));
  }
  if (typeof prefs.retouchSteps === 'number' && Number.isFinite(prefs.retouchSteps)) {
    document.getElementById('rt-steps').value = Math.max(1, Math.min(40, Math.round(prefs.retouchSteps)));
  }
  if (['768', '1024', '1280', '1536'].includes(prefs.retouchSize)) {
    document.getElementById('rt-size').value = prefs.retouchSize;
  }
  const depthNear = Number.isFinite(Number(prefs.retouchDepthNear))
    ? Math.max(0.25, Math.min(2, Number(prefs.retouchDepthNear))) : 1;
  const depthFar = Number.isFinite(Number(prefs.retouchDepthFar))
    ? Math.max(0.25, Math.min(3, Number(prefs.retouchDepthFar))) : 1;
  document.getElementById('chk-rt-use-depth').checked = prefs.retouchUseDepth !== false;
  document.getElementById('rng-rt-depth-near').value = String(depthNear);
  document.getElementById('rng-rt-depth-far').value = String(depthFar);
  document.getElementById('val-rt-depth-near').textContent = `${depthNear.toFixed(2)}×`;
  document.getElementById('val-rt-depth-far').textContent = `${depthFar.toFixed(2)}×`;
  syncRetouchDepthControls();
  if (Number.isFinite(Number(prefs.retouchBrush))) {
    const value = Math.max(8, Math.min(240, Math.round(Number(prefs.retouchBrush))));
    document.getElementById('rng-rt-brush').value = String(value);
    Studio.setBrushSize(value);
    document.getElementById('val-rt-brush').textContent = `${value} px`;
  }
  if (Number.isFinite(Number(prefs.retouchSoft))) {
    const value = Math.max(0, Math.min(90, Math.round(Number(prefs.retouchSoft))));
    document.getElementById('rng-rt-soft').value = String(value);
    Studio.setBrushHardness(1 - value / 100);
    document.getElementById('val-rt-soft').textContent = softnessLabel(value);
  }
  if (typeof prefs.retouchReferencePath === 'string' && prefs.retouchReferencePath) {
    const result = await Engine.readImage(prefs.retouchReferencePath);
    if (result?.ok) {
      showRetouchReference(result.dataUrl, prefs.retouchReferencePath);
    } else {
      showRetouchReference(null);
      saveUtxPrefs({ retouchReferencePath: null });
    }
  }
  if (utx.outDir) setUtxOutDir(utx.outDir);
  updateRetouchUi();
}

// --------------------------------------------------- референс из модели (Z-Image)

function setRefgenButtons() {
  const rg = utx.refgen;
  const hasResult = !!rg.imagePath;
  const busy = utx.retouch.running || utx.retouch.exporting || utx.retouch.resizing || utx.retouch.applying;
  const setDisabled = (id, disabled) => {
    const el = document.getElementById(id);
    if (el) el.disabled = !!disabled;
  };
  setDisabled('btn-refgen', rg.running || utx.running || busy);
  setDisabled('btn-refgen-cancel', !rg.running);
  setDisabled('btn-refgen-use', rg.running || utx.running || busy || !hasResult);
  setDisabled('btn-refgen-again', rg.running || utx.running || busy || !hasResult);
}

function setRefgenImage(kind, dataUrl, filePath) {
  const isDepth = kind === 'depth';
  const rg = utx.refgen;
  const card = document.getElementById(isDepth ? 'utx-refgen-depth-card' : 'utx-refgen-result-card');
  if (isDepth) {
    rg.depthDataUrl = dataUrl || null;
    rg.depthPath = dataUrl ? (filePath || rg.depthPath) : null;
  } else {
    rg.imageDataUrl = dataUrl || null;
    rg.imagePath = dataUrl ? (filePath || rg.imagePath) : null;
  }
  if (card) {
    card.textContent = '';
    card.classList.remove('has-image');
    if (dataUrl) {
      const img = document.createElement('img');
      img.src = dataUrl;
      img.alt = isDepth ? 'Depth map' : 'Generated reference';
      card.append(img);
      card.classList.add('has-image');
      card.title = isDepth
        ? 'Depth map — click to enlarge'
        : 'Result — click to enlarge, then use as a reference';
    } else {
      card.textContent = isDepth ? 'Depth Map' : 'Result';
      card.title = isDepth ? 'Depth map' : 'Generated result';
    }
  }
  setRefgenButtons();
}

function setRefgenProgress(fraction, status, mode) {
  const fill = document.getElementById('utx-refgen-bar-fill');
  const pct = Math.round(Math.max(0, Math.min(1, Number(fraction) || 0)) * 100);
  if (fill) {
    fill.classList.remove('busy', 'done', 'error');
    if (mode) fill.classList.add(mode);
    fill.style.width = `${pct}%`;
  }
  if (status !== undefined && status !== null) {
    const el = document.getElementById('utx-refgen-status');
    if (el) el.textContent = status;
  }
}

function showRefgenProgress(show) {
  document.getElementById('utx-refgen-progress')?.classList.toggle('hidden', !show);
}

async function loadRefgenImage(kind, filePath) {
  if (!filePath) return;
  const result = await Engine.readImage(filePath);
  if (!result?.ok) {
    UI.toast(`Could not open image: ${result?.error ?? 'Error'}`, 'error', 8000);
    return;
  }
  setRefgenImage(kind, result.dataUrl, filePath);
}

function onRefgenStarted(generatorName = 'zimage') {
  const rg = utx.refgen;
  rg.running = true;
  rg.cancelling = false;
  setPanelTabBusy('refgen', true);
  // Карта глубины всегда новая; прошлый результат оставляем до прихода нового
  // (если генерацию отменят, его всё ещё можно использовать как референс).
  setRefgenImage('depth', null, null);
  showRefgenProgress(true);
  const generator = generatorName === 'qwen'
    ? 'Qwen Image 2.1 Turbo'
    : 'Z-Image Turbo';
  setRefgenProgress(0, `Starting: rendering depth map and generating with ${generator}…`, 'busy');
  setRefgenButtons();
}

async function onRefgenDone(event) {
  const rg = utx.refgen;
  rg.running = false;
  rg.cancelling = false;
  setPanelTabBusy('refgen', false);
  const generator = event.generator === 'qwen' ? 'Qwen Image 2.1 Turbo' : 'Z-Image Turbo';
  setRefgenProgress(1, `${generator} completed in ${Engine.formatDuration(event.seconds)} · seed ${event.seed}`, 'done');
  if (event.depth) await loadRefgenImage('depth', event.depth);
  if (event.image) await loadRefgenImage('result', event.image);
  setRefgenButtons();
  if (event.image) UI.toast(`Reference generated: ${baseName(event.image)}`, 'info', 5000);
}

function onRefgenFailed(toastText, statusText) {
  const rg = utx.refgen;
  rg.running = false;
  rg.cancelling = false;
  setPanelTabBusy('refgen', false);
  showRefgenProgress(true);
  setRefgenProgress(1, statusText || toastText || 'Error', 'error');
  setRefgenButtons();
  UI.toast(toastText || 'Reference generation failed', 'error', 9000);
}

async function runRefgen(seedMode) {
  const rg = utx.refgen;
  if (rg.running) return;
  if (utx.running) {
    UI.toast('Wait for texture generation to finish', 'info', 5000);
    return;
  }
  if (utx.retouch.running || utx.retouch.exporting || utx.retouch.resizing || utx.retouch.applying) {
    UI.toast('Wait for the retouch operation to finish', 'info', 5000);
    return;
  }
  if (!Engine.available()) {
    UI.toast('The engine is available only in the Electron app', 'error', 8000);
    return;
  }
  if (!utx.meshPath) {
    UI.toast('Open a 3D model first (“Open Model…” or drop a file)', 'error', 8000);
    return;
  }
  const seedEl = document.getElementById('utx-refgen-seed');
  const promptEl = document.getElementById('utx-refgen-prompt');
  const view = depthCam.view;
  const rotated = objectIsRotated();
  // Пресет без поворота модели -> движок сам берёт свою калиброванную матрицу вида;
  // своя камера или повёрнутая модель -> передаём позу камеры в системе координат меша.
  const sendPose = view === 'custom' || rotated;
  let seed = Math.max(0, Math.round(Number(seedEl?.value) || 0));
  if (seedMode === 'next') {
    seed += 1;
    if (seedEl) seedEl.value = String(seed);
  }
  const prompt = (promptEl?.value || '').trim().slice(0, 2000);
  const generator = document.getElementById('utx-refgen-generator')?.value === 'qwen' ? 'qwen' : 'zimage';
  if (!prompt) {
    UI.toast('Enter a prompt describing the image (for example, “3d render of a magic cube on a white background”)', 'error', 8000);
    promptEl?.focus();
    return;
  }
  saveUtxPrefs({ ...depthCamPrefs(), refgenSeed: seed, refgenPrompt: prompt, refgenGenerator: generator });
  try {
    const request = { mesh: utx.meshPath, view: sendPose ? 'custom' : view, prompt, seed, generator };
    if (sendPose) {
      // Поза виртуальной камеры с учётом поворота модели (нормированные координаты движка).
      const pose = depthCamEnginePose();
      request.camera = {
        position: pose.position.toArray(),
        quaternion: pose.quaternion.toArray()
      };
    }
    await Engine.generateReference(request);
    // Отражаем занятость сразу, не дожидаясь события reference_started.
    if (!rg.running) onRefgenStarted(generator);
  } catch (error) {
    UI.toast(`Could not start reference generation: ${error?.message ?? error}`, 'error', 10000);
  }
}

async function cancelRefgen() {
  if (!utx.refgen.running || utx.refgen.cancelling) return;
  utx.refgen.cancelling = true;
  const el = document.getElementById('utx-refgen-status');
  if (el) el.textContent = 'Stopping…';
  await Engine.cancel();
}

async function useRefgenResult() {
  if (!utx.refgen.imagePath) return;
  if (await setUtxReference(utx.refgen.imagePath)) {
    UI.toast(`Reference from model selected: ${baseName(utx.refgen.imagePath)} — ready to generate texture`, 'info', 6000);
    setPanelTab('texture'); // сразу к слоту «Референс» и кнопке «Сгенерировать текстуру»
  }
}

// ----------------------------------------- локальная ретушь (Qwen Image 2.1)

function softnessLabel(percent) {
  const value = Number(percent);
  if (!Number.isFinite(value)) return 'Soft';
  if (value >= 75) return 'Very Soft';
  if (value >= 45) return 'Soft';
  if (value >= 15) return 'Medium';
  return 'Hard';
}

function retouchStageSize() {
  return { width: Math.max(stage.clientWidth, 1), height: Math.max(stage.clientHeight, 1) };
}

function showRetouchReference(dataUrl, filePath) {
  const st = utx.retouch;
  const box = document.getElementById('rt-ref-preview');
  const nameEl = document.getElementById('rt-ref-name');
  st.referenceDataUrl = dataUrl || null;
  st.referencePath = dataUrl ? (filePath || null) : null;
  if (box) {
    box.textContent = '';
    box.classList.toggle('has-image', !!dataUrl);
    if (dataUrl) {
      const img = document.createElement('img');
      img.src = dataUrl;
      img.alt = 'Retouch reference';
      box.append(img);
      box.title = 'Click to enlarge, or drop another image here';
    } else {
      box.textContent = 'None';
      box.title = 'Drop a reference image here or click Choose Image';
    }
  }
  if (nameEl) {
    nameEl.textContent = st.referencePath ? baseName(st.referencePath) : 'Not selected';
    nameEl.title = st.referencePath || '';
  }
  updateRetouchUi();
}

async function setRetouchReference(filePath) {
  if (!filePath) return false;
  const result = await Engine.readImage(filePath);
  if (!result?.ok) {
    UI.toast(`Could not open reference: ${result?.error ?? 'Error'}`, 'error', 8000);
    return false;
  }
  showRetouchReference(result.dataUrl, filePath);
  saveUtxPrefs({ retouchReferencePath: filePath });
  return true;
}

async function pickRetouchReference() {
  const picked = await Engine.pickImage();
  if (picked) await setRetouchReference(picked);
}

function clearRetouchReference() {
  showRetouchReference(null);
  saveUtxPrefs({ retouchReferencePath: null });
  UI.toast('Retouch reference removed', 'info', 3000);
}

async function acceptDroppedRetouchReference(file) {
  if (!file) return;
  if (!isImageFile(file)) {
    UI.toast('Only image files are supported: png, jpg, webp, bmp, tif', 'error', 7000);
    return;
  }
  const filePath = bridge?.pathForFile ? bridge.pathForFile(file) : null;
  if (!filePath) {
    UI.toast('Could not get the path of the dropped file', 'error', 7000);
    return;
  }
  if (await setRetouchReference(filePath)) UI.toast(`Retouch reference: ${baseName(filePath)}`, 'info', 4000);
}

/** Drag&drop картинки в слот референса на вкладке «Ретушь». */
function wireRetouchReferenceDrop() {
  wireImageDropZone('rt-ref-drop', acceptDroppedRetouchReference);
}

function renderRetouchSaved() {
  const box = document.getElementById('rt-saved');
  if (!box) return;
  const st = utx.retouch;
  box.textContent = '';
  box.classList.toggle('error', !st.savedPath && !!st.savedError);
  if (st.savedPath) {
    const text = document.createElement('div');
    text.className = 'utx-result-path';
    text.textContent = `Saved: ${st.savedPath}`;
    text.title = st.savedPath;
    const btn = document.createElement('button');
    btn.className = 'btn';
    btn.type = 'button';
    btn.textContent = 'Show in Folder';
    btn.addEventListener('click', () => Engine.showInFolder(st.savedPath));
    box.append(text, btn);
  } else if (st.savedError) {
    box.textContent = st.savedError;
  }
}

/** Сброс состояния ретуши при смене модели (вызывается из applyModel после Studio.resetWork). */
function resetRetouchForModel(meta) {
  const st = utx.retouch;
  if (st.running) {
    Engine.cancel().catch(() => {});
    setPanelTabBusy('retouch', false);
  }
  st.running = false;
  st.cancelling = false;
  st.exporting = false;
  st.resizing = false;
  st.applying = false;
  st.activeId = null;
  st.exportId = null;
  st.activeRun = null;
  st.sourceGlb = typeof meta?.path === 'string' && meta.path ? meta.path : null;
  st.eligible = false;
  st.reason = 'no-model';
  st.atlasSize = 0;
  st.dirty = false;
  st.resized = false;
  st.brushErase = false;
  st.navigationMode = false;
  st.layers = [];
  st.activeLayerId = null;
  st.layerEraser = false;
  st.pending = null;
  st.cropDataUrl = null;
  st.cropPath = null;
  st.depthDataUrl = null;
  st.imageDataUrl = null;
  st.imagePath = null;
  st.savedPath = null;
  st.savedError = null;
  Studio.setBrushErase(false);
  setRetouchPreview('crop', null);
  setRetouchPreview('depth', null);
  setRetouchPreview('result', null);
  showRetouchProgress(false);
  renderRetouchSaved();
  renderRetouchLayers();
  if (panelTab === 'retouch') enterRetouch();
  else updateRetouchUi();
}

function retouchReasonText(st) {
  if (st.reason === 'ok' && st.eligible) {
    return `Ready to retouch: ${baseName(st.sourceGlb || '')} · ${st.atlasSize}×${st.atlasSize} atlas`
      + (st.dirty ? ' · unsaved changes' : '');
  }
  if (st.reason === 'no-model') return 'Open a model first';
  if (st.reason === 'no-uv') return 'The model meshes have no UVs, so texture retouching is unavailable.';
  if (st.reason === 'no-texture') return 'The model has no Base Color texture. Generate one with UltraTex or open a textured GLB first.';
  if (st.reason === 'multi-texture') return 'The model has multiple Base Color textures. Local retouching requires a GLB with a single atlas, such as an UltraTex result.';
  if (st.reason === 'no-path') return 'The model file is not saved to disk, so a new GLB cannot be saved.';
  return 'Retouching is unavailable for this model.';
}

// --------------------------------------------------- слои ретуши (как в Photoshop)

const RETOUCH_EYE_SVG = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M1.5 8s2.4-4.2 6.5-4.2S14.5 8 14.5 8s-2.4 4.2-6.5 4.2S1.5 8 1.5 8z"/><circle cx="8" cy="8" r="1.9"/></svg>';
const RETOUCH_LOCK_SVG = '<svg viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><rect x="3.5" y="7" width="9" height="6.5" rx="1.5"/><path d="M5.5 7V5a2.5 2.5 0 015 0v2"/></svg>';

function activeRetouchLayer() {
  const st = utx.retouch;
  return st.layers.find((layer) => layer.id === st.activeLayerId) || null;
}

/** Синхронизировать состояние слоёв из Studio в UI панели. */
function syncRetouchLayersUi() {
  const st = utx.retouch;
  st.layers = Studio.getRetouchLayers();
  st.activeLayerId = Studio.getActiveRetouchLayerId();
  st.layerEraser = Studio.isLayerEraserMode();
  if (st.eligible) st.dirty = !!st.resized || st.layers.length > 0 || Studio.hasRetouchBaseChanges();
  renderRetouchLayers();
  updateRetouchUi();
}

function renderRetouchLayers() {
  const st = utx.retouch;
  const holder = document.getElementById('rt-layers');
  const info = document.getElementById('rt-layers-info');
  if (!holder) return;
  holder.textContent = '';
  const layers = st.layers.slice().reverse(); // верхний слой сверху, как в Photoshop
  const total = layers.length;

  for (let i = 0; i < total; i++) {
    const layer = layers[i];
    const origIndex = total - 1 - i;
    const row = document.createElement('div');
    row.className = `rt-layer${layer.id === st.activeLayerId ? ' active' : ''}`;
    row.dataset.layerId = layer.id;
    row.setAttribute('role', 'option');
    row.setAttribute('aria-selected', layer.id === st.activeLayerId ? 'true' : 'false');

    const eye = document.createElement('button');
    eye.type = 'button';
    eye.className = `rt-layer-eye${layer.visible ? '' : ' off'}`;
    eye.title = layer.visible ? 'Hide layer' : 'Show layer';
    eye.setAttribute('aria-pressed', layer.visible ? 'true' : 'false');
    eye.innerHTML = RETOUCH_EYE_SVG;
    eye.addEventListener('click', (event) => {
      event.stopPropagation();
      Studio.setRetouchLayerVisible(layer.id, !layer.visible);
    });

    const name = document.createElement('button');
    name.type = 'button';
    name.className = 'rt-layer-name';
    name.textContent = layer.name;
    name.title = `${layer.name} · opacity ${Math.round(layer.opacity * 100)}%`;
    name.addEventListener('click', () => {
      Studio.setActiveRetouchLayer(layer.id);
    });

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'rt-layer-del';
    del.textContent = '×';
    del.title = 'Delete layer';
    del.addEventListener('click', (event) => {
      event.stopPropagation();
      Studio.deleteRetouchLayer(layer.id);
    });

    row.append(eye, name);
    if (total > 1) {
      const up = document.createElement('button');
      up.type = 'button';
      up.className = 'rt-layer-move';
      up.textContent = '▲';
      up.title = 'Move layer up';
      up.disabled = origIndex >= total - 1;
      up.addEventListener('click', (event) => {
        event.stopPropagation();
        Studio.moveRetouchLayer(layer.id, 1);
      });
      const down = document.createElement('button');
      down.type = 'button';
      down.className = 'rt-layer-move';
      down.textContent = '▼';
      down.title = 'Move layer down';
      down.disabled = origIndex <= 0;
      down.addEventListener('click', (event) => {
        event.stopPropagation();
        Studio.moveRetouchLayer(layer.id, -1);
      });
      row.append(up, down);
    }
    row.append(del);
    holder.append(row);
  }

  const base = document.createElement('div');
  base.className = 'rt-layer base';
  base.setAttribute('role', 'option');
  base.setAttribute('aria-selected', 'false');
  base.title = 'Base — original texture (cannot be deleted)';
  const lock = document.createElement('span');
  lock.className = 'rt-layer-lock';
  lock.innerHTML = RETOUCH_LOCK_SVG;
  const baseName = document.createElement('span');
  baseName.className = 'rt-layer-name';
  baseName.textContent = 'Base · original texture';
  base.append(lock, baseName);
  holder.append(base);

  if (info) info.textContent = total ? `${total} / ${Studio.maxRetouchLayers()}` : 'Base only';
}

function onRetouchLayersChanged() {
  syncRetouchLayersUi();
}

function stopRetouchLayerEraser() {
  if (Studio.isLayerEraserMode()) Studio.setLayerEraserMode(false);
  utx.retouch.layerEraser = false;
}

function toggleRetouchLayerEraser() {
  const st = utx.retouch;
  const layer = activeRetouchLayer();
  if (!st.eligible || !layer || !layer.visible || st.running || st.exporting || st.resizing || st.applying) return;
  if (Studio.isLayerEraserMode()) {
    Studio.setLayerEraserMode(false);
  } else {
    st.navigationMode = false;
    if (controls) controls.leftDragMode = MODE.NONE;
    st.brushErase = false;
    Studio.setBrushErase(false);
    if (!Studio.setLayerEraserMode(true)) {
      UI.toast('Select a visible layer in the list first', 'info', 5000);
      return;
    }
    Studio.setPaintMode(true);
  }
  Studio.setPaintMode(true);
  syncRetouchLayersUi();
}

function deleteActiveRetouchLayer() {
  const st = utx.retouch;
  if (!st.activeLayerId) return;
  Studio.deleteRetouchLayer(st.activeLayerId);
}

function mergeActiveRetouchLayerDown() {
  const st = utx.retouch;
  if (!st.activeLayerId) return;
  Studio.mergeRetouchLayerDown(st.activeLayerId);
}

function syncRetouchCanvasMode() {
  const st = utx.retouch;
  const inRetouch = panelTab === 'retouch';
  const busy = st.running || st.exporting || st.resizing || st.applying || utx.running || utx.refgen.running;
  if (controls) controls.leftDragMode = inRetouch && st.navigationMode ? MODE.ROTATE : MODE.NONE;
  Studio.setPaintMode(inRetouch && st.eligible && !st.navigationMode && !busy && !st.pending);
}

function updateRetouchUi() {
  const st = utx.retouch;
  const inRetouch = panelTab === 'retouch';
  document.getElementById('retouch-tools')?.classList.toggle('hidden', !inRetouch);
  document.getElementById('rt-brush-settings')?.classList.toggle('hidden', !inRetouch);
  const statusEl = document.getElementById('rt-status');
  if (statusEl) {
    statusEl.classList.remove('ok', 'warn');
    let text;
    if (st.resizing) {
      text = 'Resizing atlas…';
    } else if (st.applying) {
      text = 'Applying retouch to model…';
    } else if (st.exporting) {
      text = 'Saving new GLB…';
    } else if (st.eligible) {
      statusEl.classList.add('ok');
      text = retouchReasonText(st);
    } else {
      if (st.reason !== 'no-model') statusEl.classList.add('warn');
      text = retouchReasonText(st);
    }
    statusEl.textContent = text;
  }

  const busyOther = utx.running || utx.refgen.running;
  const busy = st.running || st.exporting || st.resizing || st.applying || busyOther;
  const setDisabled = (id, disabled) => {
    const el = document.getElementById(id);
    if (el) el.disabled = !!disabled;
  };
  const canEdit = st.eligible && !busy;
  setDisabled('btn-rt-brush', !canEdit);
  setDisabled('btn-rt-erase', !canEdit);
  setDisabled('btn-rt-clear', !canEdit);
  setDisabled('rng-rt-brush', !canEdit);
  setDisabled('rng-rt-soft', !canEdit);
  const layer = st.layers.find((item) => item.id === st.activeLayerId) || null;
  const layerEraser = !!st.layerEraser && !!layer?.visible;
  document.getElementById('btn-rt-brush')?.classList.toggle('active', !st.navigationMode && !st.brushErase && !layerEraser);
  document.getElementById('btn-rt-erase')?.classList.toggle('active', !st.navigationMode && st.brushErase && !layerEraser);
  document.getElementById('btn-rt-brush')?.setAttribute('aria-pressed', String(!st.navigationMode && !st.brushErase && !layerEraser));
  document.getElementById('btn-rt-erase')?.setAttribute('aria-pressed', String(!st.navigationMode && st.brushErase && !layerEraser));
  document.getElementById('btn-rt-layer-erase')?.classList.toggle('active', layerEraser);
  document.getElementById('btn-rt-layer-erase')?.setAttribute('aria-pressed', String(layerEraser));
  const navigateButton = document.getElementById('btn-rt-navigate');
  if (navigateButton) {
    navigateButton.classList.toggle('active', st.navigationMode);
    navigateButton.setAttribute('aria-pressed', String(st.navigationMode));
    navigateButton.setAttribute('aria-label', st.navigationMode ? 'Return to retouch tools' : 'Inspect model');
    navigateButton.title = st.navigationMode
      ? 'Return to retouch tools — left-drag rotates the model'
      : 'Inspect model — rotate with left-drag; painting is paused';
  }
  const paintHint = document.getElementById('rt-paint-hint');
  if (paintHint) {
    paintHint.textContent = st.navigationMode
      ? 'Drag with the left mouse button to rotate the model; use the wheel to zoom. Select a retouch tool to resume editing.'
      : 'Brush paints the mask. Select Inspect Model to rotate with left-drag; the wheel zooms. Retouch affects the visible side.';
  }
  setDisabled('btn-rt-ref', busy);
  setDisabled('btn-rt-ref-clear', busy || !st.referenceDataUrl);
  document.getElementById('btn-rt-ref-clear')?.classList.toggle('hidden', !st.referenceDataUrl);
  setDisabled('rt-atlas-size', !st.eligible || busy);

  const hasMask = Studio.hasMask();
  const historyCount = Studio.retouchHistoryCount();
  const unsaved = !!(st.dirty || st.pending || st.running || st.exporting
    || st.resizing || st.applying || hasMask || historyCount > 0);
  if (unsaved !== retouchUnsavedNotified) {
    retouchUnsavedNotified = unsaved;
    bridge?.setRetouchUnsaved?.(unsaved);
  }
  const maskRow = document.getElementById('rt-action-mask');
  const resultRow = document.getElementById('rt-action-result');
  const saveRow = document.getElementById('rt-action-save');
  const actionDock = document.querySelector('.rt-action-dock');
  const dockHint = document.querySelector('.rt-dock-hint');
  maskRow?.classList.toggle('hidden', !st.eligible || !!st.pending);
  resultRow?.classList.toggle('hidden', !st.pending);
  saveRow?.classList.toggle('hidden', !st.dirty && historyCount === 0);
  actionDock?.classList.toggle('hidden', !st.eligible && !st.pending && !st.dirty && historyCount === 0);
  dockHint?.classList.toggle('hidden', !st.dirty);
  setDisabled('btn-rt-run', !st.eligible || busy || !hasMask);
  setDisabled('btn-rt-cancel', !st.running);
  document.getElementById('btn-rt-cancel')?.classList.toggle('hidden', !st.running);
  setDisabled('btn-rt-apply', !st.pending || busy);
  setDisabled('btn-rt-again', busy || !st.eligible || !Studio.hasMask());
  setDisabled('btn-rt-undo', busy || Studio.retouchHistoryCount() === 0);
  setDisabled('btn-rt-save', busy || !st.dirty || !st.eligible || !st.sourceGlb);
  setDisabled('btn-rt-navigate', !canEdit);

  // Панель слоёв.
  document.getElementById('rt-layers')?.classList.toggle('disabled', !st.eligible || busy);
  document.getElementById('btn-rt-layer-erase')?.classList.toggle('active', layerEraser);
  setDisabled('btn-rt-layer-erase', !st.eligible || busy || !layer || !layer.visible);
  setDisabled('btn-rt-layer-delete', !st.eligible || busy || !layer);
  setDisabled('btn-rt-layer-merge', !st.eligible || busy || !layer || st.layers.findIndex((item) => item.id === layer.id) < 0);
  const opacity = document.getElementById('rng-rt-layer-opacity');
  const opacityValue = document.getElementById('val-rt-layer-opacity');
  const pct = layer ? Math.round(layer.opacity * 100) : 100;
  if (opacity) {
    opacity.disabled = !st.eligible || busy || !layer;
    if (document.activeElement !== opacity) opacity.value = String(pct);
  }
  if (opacityValue) opacityValue.textContent = `${pct}%`;
  syncRetouchCanvasMode();
}

function leaveRetouch() {
  Studio.setPaintMode(false);
  Studio.setLayerEraserMode(false);
  Studio.setMaskOverlay(false);
  utx.retouch.layerEraser = false;
  utx.retouch.navigationMode = false;
  if (controls) controls.leftDragMode = MODE.NONE;
}

function enterRetouch() {
  const st = utx.retouch;
  const info = Studio.initRetouch();
  st.reason = info.ok ? 'ok' : (info.reason || 'no-model');
  st.atlasSize = Number(info.atlasSize) || 0;
  st.eligible = !!info.ok && !!st.sourceGlb;
  if (info.ok && !st.sourceGlb) st.reason = 'no-path';
  syncRetouchAtlasSelect(st.atlasSize);
  Studio.setLayerEraserMode(false);
  Studio.setMaskOverlay(true);
  Studio.setBrushErase(st.brushErase);
  syncRetouchCanvasMode();
  syncRetouchLayersUi();
}

/** Подставить текущее разрешение в список и отключить варианты выше возможностей GPU. */
function syncRetouchAtlasSelect(value) {
  const select = document.getElementById('rt-atlas-size');
  if (!select) return;
  const max = Studio.maxAtlasSize();
  for (const option of select.options) {
    const size = Number(option.value);
    option.disabled = size > max;
  }
  const wanted = Number(value);
  if (wanted && [...select.options].some((option) => Number(option.value) === wanted && !option.disabled)) {
    select.value = String(wanted);
  }
}

function setRetouchPreview(kind, dataUrl, filePath) {
  const st = utx.retouch;
  const isCrop = kind === 'crop';
  const isDepth = kind === 'depth';
  const card = document.getElementById(isCrop ? 'rt-crop-card' : isDepth ? 'rt-depth-card' : 'rt-result-card');
  if (isDepth) {
    st.depthDataUrl = dataUrl || null;
  } else if (isCrop) {
    st.cropDataUrl = dataUrl || null;
    st.cropPath = dataUrl ? (filePath || st.cropPath) : null;
  } else {
    st.imageDataUrl = dataUrl || null;
    st.imagePath = dataUrl ? (filePath || st.imagePath) : null;
  }
  if (!card) return;
  card.textContent = '';
  card.classList.remove('has-image');
  if (dataUrl) {
    const img = document.createElement('img');
    img.src = dataUrl;
    img.alt = isCrop ? 'Crop for Qwen' : isDepth ? 'Depth map for Qwen' : 'Retouch result';
    card.append(img);
    card.classList.add('has-image');
    card.title = isCrop
      ? 'Crop sent to Qwen (click to enlarge)'
      : isDepth
        ? 'Depth map sent to Qwen as image 3 (click to enlarge)'
        : 'Result on the current view (click to enlarge), then apply as a layer';
  } else {
    card.textContent = isCrop ? 'Crop' : isDepth ? (retouchDepthEnabled() ? 'Depth' : 'Depth Off') : 'Result';
    card.title = isCrop ? 'Crop sent to Qwen'
      : isDepth ? (retouchDepthEnabled() ? 'Depth map will be sent as image 3' : 'Depth map is disabled')
        : 'Result projected onto the view';
  }
}

function retouchDepthRange() {
  return {
    depthNearScale: Math.max(0.25, Math.min(2, Number(document.getElementById('rng-rt-depth-near').value) || 1)),
    depthFarScale: Math.max(0.25, Math.min(3, Number(document.getElementById('rng-rt-depth-far').value) || 1))
  };
}

function retouchDepthEnabled() {
  return document.getElementById('chk-rt-use-depth').checked;
}

function syncRetouchDepthControls() {
  const enabled = retouchDepthEnabled();
  document.getElementById('rng-rt-depth-near').disabled = !enabled;
  document.getElementById('rng-rt-depth-far').disabled = !enabled;
  document.getElementById('btn-rt-depth-auto').disabled = !enabled;
}

function refreshRetouchDepthPreview() {
  if (!retouchDepthEnabled()) {
    setRetouchPreview('depth', null);
    return;
  }
  if (!utx.retouch.eligible || utx.retouch.running) return;
  try {
    setRetouchPreview('depth', Studio.captureRetouchDepthForView(retouchDepthRange()));
  } catch (error) {
    UI.toast(`Could not update depth preview: ${error?.message ?? error}`, 'error', 7000);
  }
}

function showRetouchProgress(show) {
  document.getElementById('rt-progress')?.classList.toggle('hidden', !show);
}

function setRetouchProgress(fraction, stageText, message, mode) {
  const fill = document.getElementById('rt-bar-fill');
  const pctValue = Math.round(Math.max(0, Math.min(1, Number(fraction) || 0)) * 100);
  if (fill) {
    fill.classList.remove('busy', 'done', 'error');
    if (mode) fill.classList.add(mode);
    fill.style.width = `${pctValue}%`;
  }
  const pct = document.getElementById('rt-percent');
  if (pct) pct.textContent = mode === 'busy' ? `${pctValue}%` : '';
  if (stageText !== undefined && stageText !== null) {
    const stageEl = document.getElementById('rt-stage');
    if (stageEl) stageEl.textContent = stageText;
  }
  if (message !== undefined && message !== null) {
    const msgEl = document.getElementById('rt-progress-msg');
    if (msgEl) msgEl.textContent = message;
  }
}

function onRetouchMaskChanged() {
  const st = utx.retouch;
  if (st.pending) {
    // Маска изменилась после генерации — старый результат уже не про эту маску.
    st.pending = null;
    setRetouchPreview('result', null);
    setRetouchPreview('crop', null);
    st.imagePath = null;
    st.imageDataUrl = null;
    showRetouchProgress(true);
    setRetouchProgress(1, 'Mask changed', 'Generate a variation to include the new brush strokes', '');
  }
  updateRetouchUi();
}

function setRetouchBrushMode(erase) {
  const st = utx.retouch;
  if (!st.eligible || st.running || st.exporting || st.resizing || st.applying) return;
  st.navigationMode = false;
  if (controls) controls.leftDragMode = MODE.NONE;
  stopRetouchLayerEraser();
  st.brushErase = !!erase;
  Studio.setBrushErase(st.brushErase);
  saveUtxPrefs({ retouchErase: st.brushErase });
  updateRetouchUi();
}

function toggleRetouchNavigationMode() {
  const st = utx.retouch;
  if (!st.eligible || st.running || st.exporting || st.resizing || st.applying) return;
  st.navigationMode = !st.navigationMode;
  if (st.navigationMode) stopRetouchLayerEraser();
  updateRetouchUi();
}

/**
 * Сменить разрешение рабочего baseColor-атласа: текущий атлас (с уже
 * применёнными правками) ресемплируется, маска/история/неприменённый результат
 * сбрасываются, а новый размер становится тем, в котором сохранит GLB кнопка
 * «Сохранить новый GLB». Дальше можно ретушировать на большем разрешении.
 */
async function changeRetouchResolution(event) {
  const st = utx.retouch;
  const select = event?.target;
  const target = select ? Number(select.value) : NaN;
  const busy = st.running || st.exporting || st.resizing || st.applying || utx.running || utx.refgen.running;
  if (!st.eligible || !st.sourceGlb || busy || !Number.isFinite(target)) {
    if (select) select.value = String(st.atlasSize || target || 1024);
    updateRetouchUi();
    return;
  }
  if (target === st.atlasSize) return;
  const max = Studio.maxAtlasSize();
  if (![1024, 2048, 4096, 8192].includes(target) || target > max) {
    UI.toast(`${target}×${target} resolution is not supported by this GPU (maximum ${max}×${max})`, 'error', 7000);
    syncRetouchAtlasSelect(st.atlasSize);
    return;
  }
  if (hasUnsavedRetouchWork()
      && !window.confirm('Changing resolution will keep only the visible result and delete all layers (including hidden ones), the mask, and undo history. Continue?')) {
    syncRetouchAtlasSelect(st.atlasSize);
    return;
  }

  st.resizing = true;
  stopRetouchLayerEraser();
  // Старый результат/превью относятся к прежней маске и прежнему атласу.
  st.pending = null;
  st.cropDataUrl = null;
  st.cropPath = null;
  st.imageDataUrl = null;
  st.imagePath = null;
  setRetouchPreview('crop', null);
  setRetouchPreview('result', null);
  Studio.setPaintMode(false);
  updateRetouchUi();
  setRefgenButtons();
  showRetouchProgress(true);
  setRetouchProgress(0.15, 'Resizing atlas…', `${st.atlasSize}×${st.atlasSize} → ${target}×${target}…`, 'busy');
  await nextPaint();

  try {
    const ok = Studio.resizeRetouchAtlas(target);
    if (!ok) throw new Error('Could not recreate the atlas');
    st.atlasSize = target;
    st.resized = true;
    st.dirty = true;
    st.savedPath = null;
    st.savedError = null;
    renderRetouchSaved();
    syncRetouchAtlasSelect(target);
    setRetouchProgress(
      1,
      `${target}×${target} Atlas`,
      `Resolution changed. The visible result is now the base; the mask, layers, and history were reset. Continue retouching; Save New GLB will write the Base Color texture at ${target}×${target}.`,
      'done'
    );
    UI.toast(`Texture resolution: ${target}×${target}`, 'info', 5000);
  } catch (error) {
    syncRetouchAtlasSelect(st.atlasSize);
    setRetouchProgress(1, 'Could not change resolution', error?.message ?? String(error), 'error');
    UI.toast(`Could not change resolution: ${error?.message ?? error}`, 'error', 9000);
  } finally {
    st.resizing = false;
    syncRetouchLayersUi();
    setRefgenButtons();
  }
}

function onRetouchStarted(event) {
  const st = utx.retouch;
  st.running = true;
  st.cancelling = false;
  if (event?.id) st.activeId = event.id;
  setPanelTabBusy('retouch', true);
  stopRetouchLayerEraser();
  Studio.setPaintMode(false);
  showRetouchProgress(true);
  setRetouchProgress(0.01, 'Starting…', 'Preparing crop from mask…', 'busy');
  updateRetouchUi();
  setRefgenButtons();
}

function onRetouchProgress(event) {
  const st = utx.retouch;
  if (event.stage && /sampling/i.test(event.stage)) st.lastStatus = 'sampling';
  const parts = [];
  if (event.message) parts.push(event.message);
  if (event.elapsed) parts.push(Engine.formatDuration(event.elapsed));
  setRetouchProgress(
    event.fraction ?? 0,
    event.stage || 'Retouching…',
    parts.join(' · '),
    'busy'
  );
}

function onRetouchPreview(event) {
  if (!event?.dataUrl) return;
  if (event.kind === 'crop') setRetouchPreview('crop', event.dataUrl, event.path);
  else if (event.kind === 'depth') setRetouchPreview('depth', event.dataUrl, event.path);
  else if (event.kind === 'result') setRetouchPreview('result', event.dataUrl, event.path);
  updateRetouchUi();
}

function onRetouchDone(event) {
  const st = utx.retouch;
  st.running = false;
  st.cancelling = false;
  setPanelTabBusy('retouch', false);
  const run = st.activeRun;
  if (event.dataUrl && !st.imageDataUrl) setRetouchPreview('result', event.dataUrl, event.image);
  if (st.imageDataUrl) {
    st.pending = {
      id: event.id || run?.id || null,
      pose: run?.pose || null,
      stageSize: run?.stageSize || null,
      seed: event.seed,
      prompt: event.prompt || run?.prompt || '',
      imagePath: st.imagePath || event.image || null,
      imageDataUrl: st.imageDataUrl
    };
  }
  st.activeRun = null;
  st.activeId = null;
  st.lastStatus = '';
  showRetouchProgress(true);
  setRetouchProgress(
    1,
    `Completed in ${Engine.formatDuration(event.seconds)}`,
    `seed ${event.seed} · ${event.size}px crop · Apply as Layer or Generate Another`,
    'done'
  );
  updateRetouchUi();
  setRefgenButtons();
  if (st.pending) {
    UI.toast('Variation ready — apply it as a layer or generate another', 'info', 5000);
  }
}

function onRetouchFailed(toastText, statusText, message) {
  const st = utx.retouch;
  st.running = false;
  st.cancelling = false;
  st.activeRun = null;
  st.activeId = null;
  setPanelTabBusy('retouch', false);
  showRetouchProgress(true);
  setRetouchProgress(1, statusText || 'Error', message || '', 'error');
  updateRetouchUi();
  setRefgenButtons();
  UI.toast(toastText || 'Retouch failed', 'error', 9000);
}

async function cancelRetouch() {
  const st = utx.retouch;
  if (!st.running || st.cancelling) return;
  st.cancelling = true;
  const msg = document.getElementById('rt-progress-msg');
  if (msg) msg.textContent = 'Stopping…';
  await Engine.cancel();
}

async function runRetouch(seedMode) {
  const st = utx.retouch;
  if (st.running || st.exporting || st.resizing || st.applying) return;
  if (utx.running) {
    UI.toast('Wait for texture generation to finish', 'info', 5000);
    return;
  }
  if (utx.refgen.running) {
    UI.toast('Wait for reference generation to finish', 'info', 5000);
    return;
  }
  if (!Engine.available()) {
    UI.toast('The engine is available only in the Electron app', 'error', 8000);
    return;
  }
  if (!st.eligible) {
    UI.toast(retouchReasonText(st), 'error', 8000);
    return;
  }
  if (!Studio.hasMask()) {
    UI.toast('Paint an area on the model first (or use the eraser to adjust the mask)', 'error', 7000);
    return;
  }
  const promptEl = document.getElementById('rt-prompt');
  const prompt = (promptEl?.value || '').trim().slice(0, 1500);
  // Если приложен референс, промпт можно не писать — движок подставит
  // инструкцию «заменить область по <image2>».
  if (!prompt && !st.referencePath) {
    UI.toast('Describe what should appear in the selected area (for example, “very detailed leather with fine stitching”) or attach a reference', 'error', 8000);
    promptEl?.focus();
    return;
  }
  const seedEl = document.getElementById('rt-seed');
  let seed = Math.max(0, Math.round(Number(seedEl?.value) || 0));
  if (seedMode === 'next') {
    seed += 1;
    if (seedEl) seedEl.value = String(seed);
  }
  const steps = Math.max(1, Math.min(40, Math.round(Number(document.getElementById('rt-steps')?.value) || 8)));
  const size = [768, 1024, 1280, 1536].includes(Number(document.getElementById('rt-size')?.value))
    ? Number(document.getElementById('rt-size').value)
    : 1024;
  const depthRange = retouchDepthRange();
  saveUtxPrefs({
    retouchPrompt: prompt, retouchSeed: seed, retouchSteps: steps, retouchSize: String(size),
    retouchDepthNear: depthRange.depthNearScale, retouchDepthFar: depthRange.depthFarScale,
    retouchUseDepth: retouchDepthEnabled()
  });

  stopRetouchLayerEraser();
  // Глубинная камера не должна попасть в вид для Qwen (и вообще на вкладке «Ретушь» скрыта).
  const gizmo = depthCam.group;
  if (gizmo) gizmo.visible = false;
  let cap;
  try {
    cap = Studio.captureRetouchInput({ ...depthRange, includeDepth: retouchDepthEnabled() });
  } finally {
    updateDepthGizmo();
  }
  if (!cap?.ok) {
    UI.toast(cap?.error || 'Could not capture the retouch view', 'error', 7000);
    updateRetouchUi();
    return;
  }

  const id = nextRetouchId('rt');
  st.activeId = id;
  st.activeRun = {
    id,
    pose: cap.pose,
    stageSize: retouchStageSize(),
    seed,
    steps,
    size,
    prompt,
    referencePath: st.referencePath || null,
    coverage: cap.coverage
  };
  // Новый запуск заменяет прошлый ещё не применённый результат.
  st.pending = null;
  st.cropDataUrl = null;
  st.cropPath = null;
  st.depthDataUrl = cap.depthDataUrl;
  st.imageDataUrl = null;
  st.imagePath = null;
  setRetouchPreview('crop', null);
  setRetouchPreview('depth', cap.depthDataUrl);
  setRetouchPreview('result', null);
  st.running = true;
  st.cancelling = false;
  Studio.setPaintMode(false);
  setPanelTabBusy('retouch', true);
  showRetouchProgress(true);
  setRetouchProgress(0.01, 'Starting…', 'Preparing crop from mask…', 'busy');
  updateRetouchUi();
  setRefgenButtons();

  try {
    await Engine.retouch({
      id,
      viewDataUrl: cap.viewDataUrl,
      maskDataUrl: cap.maskDataUrl,
      depthDataUrl: cap.depthDataUrl,
      prompt,
      seed,
      steps,
      size,
      context: 1.6,
      referencePath: st.referencePath || null
    });
  } catch (error) {
    if (st.activeId !== id) return; // задача уже завершилась/устарела
    st.running = false;
    st.activeRun = null;
    st.activeId = null;
    setPanelTabBusy('retouch', false);
    showRetouchProgress(false);
    updateRetouchUi();
    setRefgenButtons();
    UI.toast(`Could not start retouch: ${error?.message ?? error}`, 'error', 9000);
  }
}

async function applyRetouchResult() {
  const st = utx.retouch;
  const pending = st.pending;
  if (!pending || st.running || st.exporting || st.resizing || st.applying) return;
  if (!pending.pose) {
    UI.toast('The camera pose for the result was not saved — generate another variation', 'error', 8000);
    return;
  }
  const now = retouchStageSize();
  if (pending.stageSize && (Math.abs(now.width - pending.stageSize.width) > 2
      || Math.abs(now.height - pending.stageSize.height) > 2)) {
    UI.toast('The viewport size changed during generation — generate another variation', 'error', 8000);
    return;
  }
  if (!!activeCamera.isOrthographicCamera !== !!pending.pose.ortho) {
    UI.toast('The camera projection changed during generation — generate another variation', 'error', 8000);
    return;
  }
  try {
    st.pending = null;
    st.applying = true;
    stopRetouchLayerEraser();
    Studio.setPaintMode(false);
    updateRetouchUi();
    setRefgenButtons();
    await Studio.applyRetouchResult(pending.imageDataUrl, pending.pose, pending.prompt || '');
    st.savedPath = null;
    st.savedError = null;
    renderRetouchSaved();
    Studio.clearMask();
    showRetouchProgress(true);
    setRetouchProgress(1, 'Layer added', 'The result was added above the base. Hide, erase, or delete this layer; the base remains unchanged.', 'done');
    UI.toast('Result added as a new layer — the base is unchanged', 'info', 6000);
  } catch (error) {
    st.pending = pending;
    UI.toast(`Could not apply retouch: ${error?.message ?? error}`, 'error', 9000);
  } finally {
    st.applying = false;
    syncRetouchLayersUi();
    setRefgenButtons();
  }
}

function undoRetouch() {
  const st = utx.retouch;
  if (st.running || st.exporting || st.resizing || st.applying) return;
  const result = Studio.undoRetouchAction();
  if (!result) {
    updateRetouchUi();
    return;
  }
  st.savedPath = null;
  st.savedError = null;
  renderRetouchSaved();
  stopRetouchLayerEraser();
  const titles = {
    erase: 'Layer erase undone',
    add: 'Layer addition undone',
    delete: 'Layer deletion undone',
    merge: 'Layer merge undone'
  };
  const title = titles[result.action] || 'Action undone';
  showRetouchProgress(true);
  setRetouchProgress(1, title, result.name ? `Layer “${result.name}”` : '', '');
  UI.toast(title, 'info', 3500);
  syncRetouchLayersUi();
}

async function saveRetouch() {
  const st = utx.retouch;
  if (st.running || st.exporting || st.resizing || st.applying || !st.dirty || !st.eligible) return;
  const source = st.sourceGlb || currentFilePath;
  if (!source) {
    UI.toast('Source GLB not found', 'error', 7000);
    return;
  }
  let exported;
  try {
    exported = Studio.exportAtlasPng();
  } catch (error) {
    UI.toast(`Could not export atlas: ${error?.message ?? error}`, 'error', 8000);
    return;
  }
  const id = nextRetouchId('exp');
  st.exportId = id;
  st.exporting = true;
  st.savedPath = null;
  st.savedError = null;
  renderRetouchSaved();
  showRetouchProgress(true);
  setRetouchProgress(0.05, 'Saving new GLB…', 'Encoding PNG atlas and writing file…', 'busy');
  updateRetouchUi();
  setRefgenButtons();
  try {
    await Engine.exportRetouch({
      id,
      sourceGlb: source,
      atlasDataUrl: exported.dataUrl,
      outputDir: utx.outDir || null
    });
  } catch (error) {
    if (st.exportId !== id) return;
    st.exporting = false;
    st.exportId = null;
    st.savedError = error?.message ?? String(error);
    renderRetouchSaved();
    setRetouchProgress(1, 'Save failed', String(st.savedError), 'error');
    updateRetouchUi();
    setRefgenButtons();
    UI.toast(`Could not save GLB: ${error?.message ?? error}`, 'error', 9000);
  }
}

function onRetouchExportError(event) {
  const st = utx.retouch;
  st.exporting = false;
  st.exportId = null;
  st.savedError = `Save failed: ${event.message || 'Unknown error'}`;
  renderRetouchSaved();
  showRetouchProgress(true);
  setRetouchProgress(1, 'Save failed', event.message || '', 'error');
  updateRetouchUi();
  setRefgenButtons();
  UI.toast(st.savedError, 'error', 10000);
}

async function onRetouchExported(event) {
  const st = utx.retouch;
  st.exporting = false;
  st.exportId = null;
  st.dirty = false;
  st.savedPath = event.output || null;
  st.savedError = null;
  renderRetouchSaved();
  setRetouchProgress(1, 'Saved', '', 'done');
  showRetouchProgress(false);
  updateRetouchUi();
  setRefgenButtons();
  if (!event.output) {
    UI.toast('New GLB saved', 'info', 6000);
    return;
  }
  if ((st.pending || Studio.hasMask())
      && !window.confirm('The new GLB was saved, but opening it will discard the mask or unapplied variation. Open it?')) {
    UI.toast(`New GLB saved: ${baseName(event.output)}`, 'info', 8000);
    return;
  }
  UI.toast(`New GLB saved: ${baseName(event.output)} — opening it in the viewport`, 'info', 8000);
  await loadModelFromPath(event.output, { asResult: true, keepAngles: true, retouchConfirmed: true });
  // После перезагрузки модели состояние ретуши сбрасывается — возвращаем сообщение о сохранении.
  utx.retouch.savedPath = event.output;
  renderRetouchSaved();
  updateRetouchUi();
}

function setUtxRunning(running) {
  utx.running = running;
  const runBtn = document.getElementById('btn-run');
  const cancelBtn = document.getElementById('btn-cancel');
  if (runBtn) runBtn.disabled = running;
  if (cancelBtn) cancelBtn.disabled = !running;
  const fill = document.getElementById('utx-bar-fill');
  if (fill && !running) fill.classList.remove('busy');
  if (fill && running) fill.classList.add('busy');
  setPanelTabBusy('texture', running);
  setRefgenButtons();
  updateRetouchUi();
}

function setUtxProgress(fraction, stage, message, elapsed) {
  const fill = document.getElementById('utx-bar-fill');
  const pct = Math.round(Math.max(0, Math.min(1, Number(fraction) || 0)) * 100);
  if (fill) {
    fill.style.width = `${pct}%`;
  }
  document.getElementById('utx-percent').textContent = utx.running ? `${pct}%` : '';
  if (stage !== null && stage !== undefined) document.getElementById('utx-stage').textContent = stage;
  const msgEl = document.getElementById('utx-message');
  if (message !== null && message !== undefined) msgEl.textContent = message;
  const elEl = document.getElementById('utx-elapsed');
  elEl.textContent = elapsed ? `Elapsed: ${Engine.formatDuration(elapsed)}` : '';
}

function clearUtxPreviews() {
  utx.previews = [];
  const holder = document.getElementById('utx-previews');
  if (holder) holder.textContent = '';
}

function hideUtxResult() {
  const box = document.getElementById('utx-result');
  if (!box) return;
  box.textContent = '';
  box.classList.add('hidden');
  box.classList.remove('error');
}

function showUtxError(title, message, traceback = '') {
  const box = document.getElementById('utx-result');
  if (!box) return;
  box.textContent = '';
  box.classList.remove('hidden');
  box.classList.add('error');
  const head = document.createElement('div');
  head.className = 'utx-result-title';
  head.textContent = title;
  const msg = document.createElement('div');
  msg.className = 'utx-result-path';
  msg.textContent = message || '';
  box.append(head, msg);
  if (traceback) {
    const pre = document.createElement('pre');
    pre.textContent = traceback;
    box.append(pre);
  }
}

function openLightbox(dataUrl, label) {
  if (!dataUrl) return;
  const box = document.getElementById('lightbox');
  const img = document.getElementById('lightbox-img');
  img.src = dataUrl;
  img.alt = label || '';
  box.classList.remove('hidden');
}

function closeLightbox() {
  document.getElementById('lightbox')?.classList.add('hidden');
}

function addUtxPreview(event) {
  if (!event?.dataUrl) return;
  const holder = document.getElementById('utx-previews');
  if (!holder) return;
  const label = Engine.previewLabel(event.kind);
  const card = document.createElement('div');
  card.className = 'utx-thumb';
  card.title = `${label} — click to enlarge`;
  const img = document.createElement('img');
  img.src = event.dataUrl;
  img.alt = label;
  const cap = document.createElement('span');
  cap.textContent = label;
  card.append(img, cap);
  card.addEventListener('click', () => openLightbox(event.dataUrl, label));
  holder.append(card);
  utx.previews.push({ kind: event.kind, dataUrl: event.dataUrl, label });
  while (holder.children.length > 12) {
    holder.firstElementChild.remove();
    utx.previews.shift();
  }
}

function handleEngineEvent(event) {
  if (!event || typeof event !== 'object') return;
  switch (event.type) {
    case 'ready': {
      if (!utx.defaultOutDir && event.output_dir) utx.defaultOutDir = event.output_dir;
      if (!utx.outDir && utx.defaultOutDir) setUtxOutDir(null);
      if (!utx.running) {
        const note = event.python ? `Python ${event.python}; loading engine libraries…` : 'Loading engine libraries…';
        setUtxProgress(0, 'Starting engine…', note, 0);
      }
      break;
    }
    case 'warm': {
      utx.ready = true;
      if (!utx.running) {
        setUtxProgress(0, 'Engine ready', 'Choose a model and reference', 0);
      }
      break;
    }
    case 'started': {
      setUtxRunning(true);
      utx.cancelling = false;
      clearUtxPreviews();
      hideUtxResult();
      setUtxProgress(0, 'Starting…', 'Preparing task…', 0);
      break;
    }
    case 'progress': {
      setUtxProgress(event.fraction ?? 0, event.label || event.stage || '', event.message || '', event.elapsed ?? 0);
      break;
    }
    case 'preview': {
      addUtxPreview(event);
      break;
    }
    case 'notice': {
      // Пояснение движка (например, автоснижение разрешения видов из-за нехватки VRAM).
      if (event.message) UI.toast(event.message, 'info', 12000);
      break;
    }
    case 'model_download': {
      const received = Math.max(0, Number(event.received) || 0);
      const total = Math.max(0, Number(event.total) || 0);
      const amount = (bytes) => `${(bytes / (1024 ** 2)).toFixed(1)} MiB`;
      const line = total
        ? `Downloading ${event.name} · ${amount(received)} / ${amount(total)}`
        : `Downloading ${event.name} · ${amount(received)}`;
      if (event.task === 'retouch' && event.id === utx.retouch.activeId) {
        document.getElementById('rt-stage').textContent = 'Downloading model weights…';
        document.getElementById('rt-progress-msg').textContent = line;
      } else if (event.task === 'reference' && utx.refgen.running) {
        document.getElementById('utx-refgen-status').textContent = line;
      } else if (event.task === 'texture' && utx.running) {
        document.getElementById('utx-stage').textContent = 'Downloading model weights…';
        document.getElementById('utx-message').textContent = line;
      }
      break;
    }
    case 'models_dir_error': {
      UI.toast(`Could not apply models folder: ${event.message || 'Engine error'}`, 'error', 9000);
      break;
    }
    case 'cancelling': {
      if (utx.retouch.running && !utx.running && !utx.refgen.running) {
        const msg = document.getElementById('rt-progress-msg');
        if (msg) msg.textContent = 'Stopping engine…';
      } else if (utx.refgen.running && !utx.running) {
        document.getElementById('utx-refgen-status').textContent = 'Stopping engine…';
      } else {
        utx.cancelling = true;
        document.getElementById('utx-message').textContent = 'Stopping engine…';
      }
      break;
    }
    case 'cancelled': {
      setUtxRunning(false);
      utx.cancelling = false;
      const fill = document.getElementById('utx-bar-fill');
      fill.classList.remove('busy', 'done');
      fill.classList.add('error');
      fill.style.width = '100%';
      setUtxProgress(0, 'Cancelled', 'Generation stopped', 0);
      UI.toast('Generation cancelled', 'info', 5000);
      break;
    }
    case 'error': {
      setUtxRunning(false);
      const fill = document.getElementById('utx-bar-fill');
      fill.classList.remove('busy', 'done');
      fill.classList.add('error');
      fill.style.width = '100%';
      setUtxProgress(0, 'Error', '', 0);
      showUtxError('Engine error', event.message || 'Unknown error', event.traceback || '');
      UI.toast(`Error: ${event.message ?? 'engine exited with an error'}`, 'error', 12000);
      break;
    }
    case 'done': {
      onUtxDone(event);
      break;
    }
    case 'reference_started': {
      onRefgenStarted(event.generator);
      break;
    }
    case 'reference_progress': {
      const pct = Math.round(Math.max(0, Math.min(1, Number(event.fraction) || 0)) * 100);
      const parts = [];
      if (event.stage) parts.push(event.stage);
      if (event.message) parts.push(event.message);
      let line = parts.join(': ');
      if (event.elapsed) line += ` · ${Engine.formatDuration(event.elapsed)}`;
      setRefgenProgress(event.fraction ?? 0, `${line} (${pct}%)`, 'busy');
      break;
    }
    case 'reference_preview': {
      if (event.path && (event.kind === 'depth' || event.kind === 'result')) {
        loadRefgenImage(event.kind, event.path).catch(() => {});
      }
      break;
    }
    case 'reference_done': {
      onRefgenDone(event).catch((error) => onRefgenFailed(
        `Reference preview error: ${error?.message ?? error}`,
        'Reference is ready, but the preview could not be loaded'
      ));
      break;
    }
    case 'reference_cancelled': {
      onRefgenFailed('Reference generation cancelled', 'Cancelled');
      break;
    }
    case 'reference_error': {
      onRefgenFailed(
        `Reference generation error: ${event.message ?? 'Unknown error'}`,
        event.message || 'Error'
      );
      break;
    }
    case 'retouch_started': {
      if (event.id === utx.retouch.activeId) onRetouchStarted(event);
      break;
    }
    case 'retouch_progress': {
      if (event.id === utx.retouch.activeId) onRetouchProgress(event);
      break;
    }
    case 'retouch_preview': {
      if (event.id === utx.retouch.activeId) onRetouchPreview(event);
      break;
    }
    case 'retouch_done': {
      if (event.id === utx.retouch.activeId) onRetouchDone(event);
      break;
    }
    case 'retouch_cancelled': {
      if (event.id === utx.retouch.activeId) onRetouchFailed('Retouch generation cancelled', 'Cancelled', '');
      break;
    }
    case 'retouch_error': {
      if (event.id === utx.retouch.activeId) {
        onRetouchFailed(
          `Retouch error: ${event.message ?? 'Unknown error'}`,
          'Error',
          event.message || ''
        );
      }
      break;
    }
    case 'retouch_exported': {
      if (event.id === utx.retouch.exportId) {
        onRetouchExported(event).catch((error) => onRetouchExportError({
          ...event,
          message: `Could not open saved GLB: ${error?.message ?? error}`
        }));
      }
      break;
    }
    case 'retouch_export_error': {
      if (event.id === utx.retouch.exportId) onRetouchExportError(event);
      break;
    }
    case 'engine-exit': {
      utx.ready = false;
      const refgenWasRunning = utx.refgen.running;
      const retouchWasRunning = utx.retouch.running;
      const exportWasRunning = utx.retouch.exporting;
      if (retouchWasRunning) {
        utx.retouch.running = false;
        utx.retouch.cancelling = false;
        utx.retouch.activeRun = null;
        utx.retouch.activeId = null;
        setPanelTabBusy('retouch', false);
        showRetouchProgress(true);
        setRetouchProgress(1, 'Engine stopped', '', 'error');
        UI.toast(event.error || 'Engine exited unexpectedly', 'error', 10000);
      }
      if (exportWasRunning) {
        utx.retouch.exporting = false;
        utx.retouch.exportId = null;
        utx.retouch.savedError = 'Engine stopped while saving GLB';
        renderRetouchSaved();
        showRetouchProgress(true);
        setRetouchProgress(1, 'Engine stopped', '', 'error');
      }
      if (retouchWasRunning || exportWasRunning) {
        updateRetouchUi();
        setRefgenButtons();
      }
      if (refgenWasRunning) {
        utx.refgen.running = false;
        utx.refgen.cancelling = false;
        setPanelTabBusy('refgen', false);
        setRefgenProgress(1, event.error || 'Engine stopped', 'error');
        setRefgenButtons();
        UI.toast(event.error || 'Engine exited unexpectedly', 'error', 10000);
      }
      if (utx.running) {
        setUtxRunning(false);
        setUtxProgress(0, 'Engine stopped', '', 0);
        showUtxError('Engine stopped', event.error || `code ${event.code ?? '?'}`);
        UI.toast(event.error || 'Engine exited unexpectedly', 'error', 10000);
      } else if (event.error && !refgenWasRunning && !retouchWasRunning && !exportWasRunning) {
        setUtxProgress(0, 'Engine not started', event.error, 0);
        showUtxError('Engine not started', event.error);
        UI.toast(event.error, 'error', 10000);
      }
      break;
    }
    default:
      break;
  }
}

async function onUtxDone(event) {
  setUtxRunning(false);
  const fill = document.getElementById('utx-bar-fill');
  fill.classList.remove('busy', 'error');
  fill.classList.add('done');
  fill.style.width = '100%';
  document.getElementById('utx-percent').textContent = '100%';
  document.getElementById('utx-stage').textContent = 'Complete';
  document.getElementById('utx-message').textContent = `Time: ${Engine.formatDuration(event.total_seconds)}`;
  document.getElementById('utx-elapsed').textContent = '';

  const outPath = event.output || '';
  const box = document.getElementById('utx-result');
  box.textContent = '';
  box.classList.remove('hidden', 'error');

  const title = document.createElement('div');
  title.className = 'utx-result-title';
  title.textContent = 'GLB Ready';

  const pathEl = document.createElement('div');
  pathEl.className = 'utx-result-path';
  pathEl.textContent = outPath;
  pathEl.title = outPath;

  const btnRow = document.createElement('div');
  btnRow.className = 'btn-row';
  const showBtn = document.createElement('button');
  showBtn.className = 'btn';
  showBtn.type = 'button';
  showBtn.textContent = 'Show in Folder';
  showBtn.addEventListener('click', () => Engine.showInFolder(outPath));
  const retouchBtn = document.createElement('button');
  retouchBtn.className = 'btn';
  retouchBtn.type = 'button';
  retouchBtn.textContent = 'Retouch Texture →';
  retouchBtn.title = 'Open Retouch to locally repaint part of the texture with Qwen Image 2.1 Turbo';
  retouchBtn.addEventListener('click', () => setPanelTab('retouch'));
  btnRow.append(showBtn, retouchBtn);

  box.append(title, pathEl, btnRow);

  const timings = event.timings || {};
  const entries = Object.entries(timings).filter(([, v]) => Number.isFinite(Number(v)));
  if (entries.length) {
    const timingsEl = document.createElement('div');
    timingsEl.className = 'utx-message';
    timingsEl.textContent = entries.map(([k, v]) => `${k}: ${Number(v).toFixed(1)} s`).join(' · ');
    box.append(timingsEl);
  }

  // Автоснижение разрешения видов (референс занимает слишком большую часть кадра) и т.п.
  const notices = (Array.isArray(event.notices) ? event.notices : []).filter((text) => typeof text === 'string' && text);
  for (const notice of notices) {
    const noticeEl = document.createElement('div');
    noticeEl.className = 'utx-message utx-notice';
    noticeEl.textContent = notice;
    box.append(noticeEl);
  }

  const doneText = `Complete: ${baseName(outPath)}${notices.length ? ` · ${notices.join(' · ')}` : ''}`;
  UI.toast(doneText, 'info', notices.length ? 14000 : 8000);
  if (outPath && bridge?.readModel) {
    await loadModelFromPath(outPath, {
      asResult: true,
      keepAngles: false,
      retouchConfirmed: utx.retouchReplacementConfirmed
    });
  }
}

async function runUltraTex() {
  if (utx.running) return;
  if (utx.refgen.running) {
    UI.toast('Wait for reference generation to finish or cancel it first', 'info', 5000);
    return;
  }
  if (utx.retouch.running || utx.retouch.exporting || utx.retouch.resizing || utx.retouch.applying) {
    UI.toast('Wait for the retouch operation to finish first', 'info', 5000);
    return;
  }
  if (!Engine.available()) {
    UI.toast('The engine is available only in the Electron app', 'error', 8000);
    return;
  }
  if (!utx.meshPath) {
    UI.toast('Open a 3D model first (“Open Model…” or drop a file)', 'error', 8000);
    return;
  }
  if (!utx.referencePath) {
    UI.toast('Choose a reference image (“Choose Image…”)', 'error', 8000);
    return;
  }
  utx.retouchReplacementConfirmed = hasUnsavedRetouchWork();
  if (utx.retouchReplacementConfirmed
      && !window.confirm('Generation will create and open a new model. Unsaved retouch changes to the current model will be lost. Continue?')) {
    utx.retouchReplacementConfirmed = false;
    return;
  }

  const seed = Math.max(0, Math.round(Number(document.getElementById('utx-seed').value) || 0));
  const steps = Math.max(1, Math.min(20, Math.round(Number(document.getElementById('utx-steps').value) || 4)));
  const textureSize = parseInt(document.getElementById('utx-texsize').value, 10) || 4096;
  const viewResolution = parseInt(document.getElementById('utx-viewres').value, 10) || 2048;
  const uvMode = document.getElementById('utx-uvmode').value === 'keep_existing' ? 'keep_existing' : 'comfy_gpu';
  const enhanceEnabled = document.getElementById('utx-enhance').checked;
  const generateMr = document.getElementById('utx-mr').checked;
  const prompt = document.getElementById('utx-prompt').value.trim().slice(0, 2000);
  saveUtxPrefs({
    seed, steps, textureSize: String(textureSize), viewResolution: String(viewResolution), uvMode,
    enhance: enhanceEnabled, generateMr, prompt
  });

  const params = {
    prompt,
    generate_mr: generateMr,
    prepare: { uv_mode: uvMode },
    albedo: { seed, steps, extra_steps: steps, view_resolution: viewResolution },
    mr: { seed, steps, view_resolution: viewResolution },
    enhance: { enabled: enhanceEnabled },
    bake: { texture_size: textureSize }
  };

  fillUtxPending();
  try {
    await Engine.start({
      mesh: utx.meshPath,
      reference: utx.referencePath,
      view_references: { ...utx.viewReferencePaths },
      params,
      output_dir: utx.outDir || undefined
    });
  } catch (error) {
    setUtxRunning(false);
    setUtxProgress(0, 'Could not start', String(error?.message ?? error), 0);
    UI.toast(`Could not start: ${error?.message ?? error}`, 'error', 10000);
  }
}

function fillUtxPending() {
  setUtxRunning(true);
  const fill = document.getElementById('utx-bar-fill');
  fill.classList.remove('done', 'error');
  fill.style.width = '0%';
  fill.classList.add('busy');
  utx.cancelling = false;
  clearUtxPreviews();
  hideUtxResult();
  setUtxProgress(0, 'Starting engine…', 'The first launch loads models and may take some time', 0);
  document.getElementById('utx-percent').textContent = '0%';
}

async function cancelUltraTex() {
  if (!utx.running || utx.cancelling) return;
  utx.cancelling = true;
  document.getElementById('utx-message').textContent = 'Stopping engine…';
  await Engine.cancel();
}

async function pickOutDir() {
  const picked = await Engine.pickDir(utx.outDir || utx.defaultOutDir || undefined);
  if (picked) setUtxOutDir(picked);
}

function wireUltraTex() {
  document.getElementById('btn-ref').addEventListener('click', () => {
    pickReference().catch((error) => UI.toast(`Could not choose image: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('utx-ref-preview').addEventListener('click', () => {
    if (utx.referenceDataUrl) openLightbox(utx.referenceDataUrl, 'Reference');
  });
  wireReferenceDrop();
  for (const view of UTX_VIEW_REFERENCES) {
    document.getElementById(`btn-viewref-${view}`).addEventListener('click', () => {
      Engine.pickImage()
        .then((filePath) => filePath ? setUtxViewReference(view, filePath) : null)
        .catch((error) => UI.toast(`Could not choose image: ${error?.message ?? error}`, 'error'));
    });
    document.getElementById(`btn-viewref-clear-${view}`).addEventListener('click', () => {
      setUtxViewReference(view, null);
    });
    document.getElementById(`utx-viewref-preview-${view}`).addEventListener('click', () => {
      const dataUrl = utx.viewReferenceDataUrls[view];
      if (dataUrl) openLightbox(dataUrl, `${view.replaceAll('_', ' ')} Reference`);
    });
    wireImageDropZone(
      `utx-viewref-drop-${view}`,
      (file) => acceptDroppedViewReference(view, file)
    );
  }
  document.getElementById('btn-run').addEventListener('click', () => {
    runUltraTex().catch((error) => UI.toast(`Could not start: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('btn-cancel').addEventListener('click', () => {
    cancelUltraTex().catch(() => {});
  });
  document.getElementById('btn-outdir').addEventListener('click', () => {
    pickOutDir().catch(() => {});
  });
  document.getElementById('lightbox').addEventListener('click', closeLightbox);
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeLightbox();
  });

  document.getElementById('utx-prompt').addEventListener('input', (event) => {
    saveUtxPrefs({ prompt: (event.target.value || '').slice(0, 2000) });
  });
  document.getElementById('utx-refgen-prompt').addEventListener('input', (event) => {
    saveUtxPrefs({ refgenPrompt: (event.target.value || '').slice(0, 2000) });
  });

  // Референс из модели.
  document.getElementById('btn-refgen').addEventListener('click', () => {
    runRefgen().catch((error) => UI.toast(`Could not start: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('btn-refgen-cancel').addEventListener('click', () => {
    cancelRefgen().catch(() => {});
  });
  document.getElementById('btn-refgen-use').addEventListener('click', () => {
    useRefgenResult().catch((error) => UI.toast(`Could not use reference: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('btn-refgen-again').addEventListener('click', () => {
    runRefgen('next').catch((error) => UI.toast(`Could not start: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('utx-refgen-depth-card').addEventListener('click', () => {
    if (utx.refgen.depthDataUrl) openLightbox(utx.refgen.depthDataUrl, 'Depth Map');
  });
  document.getElementById('utx-refgen-result-card').addEventListener('click', () => {
    if (utx.refgen.imageDataUrl) openLightbox(utx.refgen.imageDataUrl, 'Generated Reference');
  });

  // Вид = предустановленная камера UltraTex; «Своя камера» появляется после перетаскивания в окне.
  document.getElementById('utx-refgen-view').addEventListener('change', (event) => {
    const value = event.target.value;
    if (value === 'custom') {
      syncDepthCamUi(); // выбрать «свою» без перемещения нельзя — возвращаем фактическое положение
      return;
    }
    setDepthPreset(value);
  });
  document.getElementById('utx-refgen-generator').addEventListener('change', (event) => {
    saveUtxPrefs({ refgenGenerator: event.target.value });
  });
  document.getElementById('btn-refgen-cam-front').addEventListener('click', () => {
    setDepthPreset('front');
  });
  document.getElementById('utx-refgen-cam-show').addEventListener('change', (event) => {
    depthCam.enabled = !!event.target.checked;
    saveUtxPrefs({ refgenCamShow: depthCam.enabled });
    updateDepthGizmo();
    if (depthCam.enabled) maybeRevealDepthCamera();
  });
  // Переход с вкладки «Текстура» на вкладку генерации референса.
  document.getElementById('btn-goto-refgen').addEventListener('click', () => {
    setPanelTab('refgen');
  });

  // Локальная ретушь (Qwen Image 2.1 Turbo).
  Studio.setMaskListener(onRetouchMaskChanged);
  Studio.setRetouchChangeListener(onRetouchLayersChanged);
  const rtBrush = document.getElementById('rng-rt-brush');
  const rtBrushLabel = document.getElementById('val-rt-brush');
  rtBrush.addEventListener('input', () => {
    const value = Math.max(8, Math.min(240, Math.round(Number(rtBrush.value) || 64)));
    Studio.setBrushSize(value);
    if (rtBrushLabel) rtBrushLabel.textContent = `${value} px`;
    saveUtxPrefs({ retouchBrush: value });
  });
  const rtSoft = document.getElementById('rng-rt-soft');
  const rtSoftLabel = document.getElementById('val-rt-soft');
  rtSoft.addEventListener('input', () => {
    const value = Math.max(0, Math.min(90, Math.round(Number(rtSoft.value) || 0)));
    Studio.setBrushHardness(1 - value / 100);
    if (rtSoftLabel) rtSoftLabel.textContent = softnessLabel(value);
    saveUtxPrefs({ retouchSoft: value });
  });
  Studio.setBrushSize(Number(rtBrush.value) || 64);
  Studio.setBrushHardness(1 - (Number(rtSoft.value) || 0) / 100);
  if (rtBrushLabel) rtBrushLabel.textContent = `${Number(rtBrush.value) || 64} px`;
  if (rtSoftLabel) rtSoftLabel.textContent = softnessLabel(rtSoft.value);

  // Референс для правки (как <image2> для Qwen).
  wireRetouchReferenceDrop();
  document.getElementById('btn-rt-ref').addEventListener('click', () => {
    pickRetouchReference().catch((error) => UI.toast(`Could not choose image: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('btn-rt-ref-clear').addEventListener('click', () => clearRetouchReference());
  document.getElementById('rt-ref-preview').addEventListener('click', () => {
    if (utx.retouch.referenceDataUrl) openLightbox(utx.retouch.referenceDataUrl, 'Retouch Reference');
  });

  document.getElementById('rt-prompt').addEventListener('input', (event) => {
    saveUtxPrefs({ retouchPrompt: (event.target.value || '').slice(0, 1500) });
  });
  document.getElementById('rt-seed').addEventListener('change', (event) => {
    const value = Math.max(0, Math.round(Number(event.target.value) || 0));
    event.target.value = String(value);
    saveUtxPrefs({ retouchSeed: value });
  });
  document.getElementById('rt-steps').addEventListener('change', (event) => {
    const value = Math.max(1, Math.min(40, Math.round(Number(event.target.value) || 8)));
    event.target.value = String(value);
    saveUtxPrefs({ retouchSteps: value });
  });
  document.getElementById('rt-size').addEventListener('change', (event) => {
    saveUtxPrefs({ retouchSize: event.target.value });
  });
  for (const [id, labelId, key, min, max] of [
    ['rng-rt-depth-near', 'val-rt-depth-near', 'retouchDepthNear', 0.25, 2],
    ['rng-rt-depth-far', 'val-rt-depth-far', 'retouchDepthFar', 0.25, 3]
  ]) {
    const slider = document.getElementById(id);
    const label = document.getElementById(labelId);
    slider.addEventListener('input', () => {
      label.textContent = `${Number(slider.value).toFixed(2)}×`;
    });
    slider.addEventListener('change', () => {
      const value = Math.max(min, Math.min(max, Number(slider.value) || 1));
      slider.value = String(value);
      saveUtxPrefs({ [key]: value });
      refreshRetouchDepthPreview();
    });
  }
  document.getElementById('chk-rt-use-depth').addEventListener('change', (event) => {
    saveUtxPrefs({ retouchUseDepth: !!event.target.checked });
    syncRetouchDepthControls();
    refreshRetouchDepthPreview();
  });
  document.getElementById('btn-rt-depth-auto').addEventListener('click', () => {
    document.getElementById('rng-rt-depth-near').value = '1';
    document.getElementById('rng-rt-depth-far').value = '1';
    document.getElementById('val-rt-depth-near').textContent = '1.00×';
    document.getElementById('val-rt-depth-far').textContent = '1.00×';
    saveUtxPrefs({ retouchDepthNear: 1, retouchDepthFar: 1 });
    refreshRetouchDepthPreview();
  });
  document.getElementById('rt-atlas-size').addEventListener('change', (event) => {
    changeRetouchResolution(event).catch((error) => UI.toast(`Could not change resolution: ${error?.message ?? error}`, 'error'));
  });

  document.getElementById('btn-rt-brush').addEventListener('click', () => setRetouchBrushMode(false));
  document.getElementById('btn-rt-erase').addEventListener('click', () => setRetouchBrushMode(true));
  document.getElementById('btn-rt-navigate').addEventListener('click', () => toggleRetouchNavigationMode());
  document.getElementById('btn-rt-clear').addEventListener('click', () => {
    stopRetouchLayerEraser();
    Studio.clearMask(); // слушатель маски обновит кнопки
    updateRetouchUi();
  });
  document.getElementById('btn-rt-layer-erase').addEventListener('click', () => toggleRetouchLayerEraser());
  document.getElementById('btn-rt-layer-delete').addEventListener('click', () => deleteActiveRetouchLayer());
  document.getElementById('btn-rt-layer-merge').addEventListener('click', () => mergeActiveRetouchLayerDown());
  const rtOpacity = document.getElementById('rng-rt-layer-opacity');
  const rtOpacityLabel = document.getElementById('val-rt-layer-opacity');
  rtOpacity.addEventListener('input', () => {
    if (rtOpacityLabel) rtOpacityLabel.textContent = `${Math.max(0, Math.round(Number(rtOpacity.value) || 0))}%`;
  });
  rtOpacity.addEventListener('change', () => {
    const layer = activeRetouchLayer();
    if (!layer) return;
    const value = Math.max(5, Math.min(100, Math.round(Number(rtOpacity.value) || 100)));
    Studio.setRetouchLayerOpacity(layer.id, value / 100);
  });
  document.getElementById('btn-rt-run').addEventListener('click', () => {
    runRetouch().catch((error) => UI.toast(`Could not start retouch: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('btn-rt-cancel').addEventListener('click', () => {
    cancelRetouch().catch(() => {});
  });
  document.getElementById('btn-rt-apply').addEventListener('click', () => {
    applyRetouchResult().catch((error) => UI.toast(`Could not apply retouch: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('btn-rt-again').addEventListener('click', () => {
    runRetouch('next').catch((error) => UI.toast(`Could not start retouch: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('btn-rt-undo').addEventListener('click', () => undoRetouch());
  document.getElementById('btn-rt-save').addEventListener('click', () => {
    saveRetouch().catch((error) => UI.toast(`Could not save GLB: ${error?.message ?? error}`, 'error'));
  });
  document.getElementById('rt-crop-card').addEventListener('click', () => {
    if (utx.retouch.cropDataUrl) openLightbox(utx.retouch.cropDataUrl, 'Crop for Qwen');
  });
  document.getElementById('rt-depth-card').addEventListener('click', () => {
    if (utx.retouch.depthDataUrl) openLightbox(utx.retouch.depthDataUrl, 'Depth Reference for Qwen');
  });
  document.getElementById('rt-result-card').addEventListener('click', () => {
    if (utx.retouch.imageDataUrl) openLightbox(utx.retouch.imageDataUrl, 'Retouch Result');
  });

  setUtxRunning(false);
  setRefgenButtons();
  setUtxProgress(0, 'Starting engine…', '', 0);
  Engine.onEvent(handleEngineEvent);
  restoreUtxReference()
    .then(() => {
      if (!utx.outDir && utx.defaultOutDir) setUtxOutDir(null);
    })
    .catch(() => {});
  Engine.status()
    .then((status) => {
      if (status?.busy) {
        utx.ready = true;
        setUtxRunning(true);
      }
      if (status?.ready && status?.warm && !utx.running) {
        utx.ready = true;
        setUtxProgress(0, 'Engine ready', 'Choose a model and reference', 0);
      } else if (status?.error) {
        setUtxProgress(0, 'Engine not started', status.error, 0);
        showUtxError('Engine not started', status.error);
      }
    })
    .catch(() => {});
}

function bindCheckbox(id, onChange) {
  const element = document.getElementById(id);
  element.addEventListener('change', () => onChange(element.checked));
  onChange(element.checked);
  return element;
}

function bindSelect(id, onChange) {
  const element = document.getElementById(id);
  onChange(element.value);
  element.addEventListener('change', () => onChange(element.value));
  return element;
}

function bindRange(id, labelId, format, onChange) {
  const element = document.getElementById(id);
  const label = document.getElementById(labelId);
  const show = (value) => {
    label.textContent = format(value);
    onChange(value);
  };
  show(parseFloat(element.value));
  element.addEventListener('input', () => show(parseFloat(element.value)));
  return element;
}

function wireUi() {
  document.getElementById('btn-open').addEventListener('click', () => openWithDialog());
  document.getElementById('btn-settings').addEventListener('click', openSettings);
  document.getElementById('btn-settings-close').addEventListener('click', () => {
    document.getElementById('settings-dialog').close();
  });
  document.getElementById('btn-clear-cache').addEventListener('click', () => clearAppCache());
  document.getElementById('btn-models-dir').addEventListener('click', async (event) => {
    const button = event.currentTarget;
    const status = document.getElementById('models-dir-status');
    button.disabled = true;
    status.textContent = 'Choosing folder…';
    try {
      const result = await Engine.pickModelsDirectory();
      if (result?.ok) {
        document.getElementById('models-dir').value = result.path;
        status.textContent = 'Saved. Missing weights will download when needed.';
      } else if (result?.canceled) {
        status.textContent = '';
      } else {
        status.textContent = result?.error || 'Could not select the models folder';
        UI.toast(status.textContent, 'error', 8000);
      }
    } catch (error) {
      status.textContent = error?.message ?? String(error);
      UI.toast(`Could not choose models folder: ${status.textContent}`, 'error', 8000);
    } finally {
      button.disabled = false;
    }
  });
  document.getElementById('btn-comfy-dir').addEventListener('click', async (event) => {
    const button = event.currentTarget;
    const status = document.getElementById('comfy-dir-status');
    button.disabled = true;
    status.textContent = 'Choosing folder…';
    try {
      const result = await Engine.pickComfyDirectory();
      if (result?.ok) {
        document.getElementById('comfy-dir').value = result.path;
        if (result.pythonPath) document.getElementById('python-path').value = result.pythonPath;
        status.textContent = result.restartRequired
          ? 'Saved. Restart Asset Texturing Studio to use this ComfyUI folder.'
          : 'Saved. The next engine start will use this ComfyUI folder.';
      } else if (result?.canceled) {
        status.textContent = '';
      } else {
        status.textContent = result?.error || 'Could not select the ComfyUI folder';
        UI.toast(status.textContent, 'error', 8000);
      }
    } catch (error) {
      status.textContent = error?.message ?? String(error);
      UI.toast(`Could not choose ComfyUI folder: ${status.textContent}`, 'error', 8000);
    } finally {
      button.disabled = false;
    }
  });
  document.getElementById('btn-python-path').addEventListener('click', async (event) => {
    const button = event.currentTarget;
    const status = document.getElementById('python-path-status');
    button.disabled = true;
    status.textContent = 'Choosing Python…';
    try {
      const result = await Engine.pickPythonPath();
      if (result?.ok) {
        document.getElementById('python-path').value = result.path;
        status.textContent = result.restartRequired
          ? 'Saved. Restart Asset Texturing Studio to use this Python runtime.'
          : 'Saved. The next engine start will use this Python runtime.';
      } else if (result?.canceled) {
        status.textContent = '';
      } else {
        status.textContent = result?.error || 'Could not select Python';
        UI.toast(status.textContent, 'error', 8000);
      }
    } catch (error) {
      status.textContent = error?.message ?? String(error);
      UI.toast(`Could not choose Python: ${status.textContent}`, 'error', 8000);
    } finally {
      button.disabled = false;
    }
  });
  document.getElementById('sel-retouch-budget').addEventListener('change', (event) => {
    const mb = Number(event.target.value);
    if (!Studio.setRetouchLayerBudgetMB(mb)) return;
    saveUtxPrefs({ retouchLayerBudgetMb: mb });
  });
  document.getElementById('settings-dialog').addEventListener('click', (event) => {
    if (event.target === event.currentTarget) event.currentTarget.close();
  });
  refreshMemoryStats();
  setInterval(refreshMemoryStats, 3000);
  document.getElementById('btn-fit').addEventListener('click', () => frameView());
  document.getElementById('btn-reset').addEventListener('click', () => frameView({ resetAngles: true }));
  document.getElementById('btn-panel').addEventListener('click', () => togglePanel());
  wirePanelResize();

  UI.wireDropdown(document.getElementById('btn-recent'), document.getElementById('recent-menu'));
  UI.wireDropdown(document.getElementById('btn-views'), document.getElementById('views-menu'));
  document.querySelectorAll('#views-menu [data-view]').forEach((button) => {
    button.addEventListener('click', () => {
      document.getElementById('views-menu').classList.add('hidden');
      setStandardView(button.dataset.view);
    });
  });
  UI.wireDropdown(document.getElementById('btn-rotate'), document.getElementById('rotate-menu'));
  document.querySelectorAll('#rotate-menu [data-rotate]').forEach((button) => {
    button.addEventListener('click', () => {
      document.getElementById('rotate-menu').classList.add('hidden');
      const action = button.dataset.rotate || '';
      if (action === 'reset') {
        resetObjectRotation();
        return;
      }
      const match = /^([xyz])([+-])(\d+)$/.exec(action);
      if (!match) return;
      rotateObject(match[1], Number(match[3]) * (match[2] === '-' ? -1 : 1));
    });
  });

  bindCheckbox('chk-grid', (checked) => {
    settings.grid = checked;
    rebuildGrid();
  });

  bindCheckbox('chk-wireframe', (checked) => {
    settings.wireframe = checked;
    applyWireframe(checked);
  });

  bindCheckbox('chk-unlit', (checked) => {
    settings.unlit = checked;
    saveUtxPrefs({ unlit: checked });
    applyUnlit(checked);
  });

  bindCheckbox('chk-autorotate', (checked) => {
    settings.autorotate = checked;
    controls.autoRotate = checked;
  });

  bindCheckbox('chk-ortho', (checked) => setProjection(checked));

  bindCheckbox('chk-extras', (checked) => {
    settings.extras = checked;
    controls.allowSecondaryButtons = checked;
  });

  bindCheckbox('chk-wheel', (checked) => {
    settings.wheel = checked;
    controls.wheelEnabled = checked;
  });

  bindSelect('sel-bg', (value) => {
    settings.background = value;
    stage.className = value;
    rebuildGrid();
  });

  bindSelect('sel-up', (value) => {
    settings.upAxis = value;
    if (model) {
      objectRot.identity(); // смена «Оси» начинает поворот модели заново
      applyModelOrientation();
      frameView({ resetAngles: true });
      refreshDepthCamFrame();
      invalidateRefgenDepth();
      renderInfo(lastMeta);
    }
  });

  bindSelect('sel-tone', (value) => {
    settings.toneMapping = value;
    renderer.toneMapping = value === 'aces' ? THREE.ACESFilmicToneMapping : THREE.NoToneMapping;
  });

  const sortSelect = bindSelect('sel-sort', (value) => {
    settings.folderSort = SORTERS[value] ? value : 'name';
    sortFolder(); // порядок нужен и когда список уже лежит в памяти
  });
  // После выбора порядка фокус снимаем: следующий PgUp/PgDn листает файлы, а не список.
  sortSelect.addEventListener('change', () => sortSelect.blur());

  bindRange('rng-env', 'val-env', (v) => v.toFixed(2), (value) => {
    settings.envIntensity = value;
    scene.environmentIntensity = value;
  });

  bindRange('rng-auto', 'val-auto', (v) => `${v.toFixed(0)} °/s`, (value) => {
    settings.autoRotateDeg = value;
    controls.autoRotateSpeed = value;
  });

  bindRange('rng-rot', 'val-rot', (v) => `${v.toFixed(1)}×`, (value) => {
    settings.rotateSpeed = value;
    controls.orbit.rotateSpeed = value;
  });

  bindRange('rng-fov', 'val-fov', (v) => `${v}°`, (value) => setFov(value));

  fileInput.addEventListener('change', async () => {
    const file = fileInput.files?.[0];
    fileInput.value = '';
    if (!file) return;
    await openFileObject(file);
  });

  wireTextureLayerToggles();
  wireUltraTex();
}

let lastMeta = null;

function togglePanel() {
  const button = document.getElementById('btn-panel');
  const hidden = document.body.classList.toggle('no-panel');
  button.classList.toggle('active', !hidden);
  onResize();
}

const PANEL_WIDTH_KEY = 'ultratex-panel-width';
function wirePanelResize() {
  const handle = document.getElementById('panel-resize');
  let width = Number(localStorage.getItem(PANEL_WIDTH_KEY)) || 330;
  const limits = () => {
    const max = Math.max(0, Math.min(720, window.innerWidth - 360));
    return { min: Math.min(280, max), max };
  };
  const setWidth = (value) => {
    const { min, max } = limits();
    width = Math.round(Math.max(min, Math.min(max, value)));
    document.documentElement.style.setProperty('--panel-width', `${width}px`);
    handle.setAttribute('aria-valuemin', String(min));
    handle.setAttribute('aria-valuemax', String(max));
    handle.setAttribute('aria-valuenow', String(width));
  };
  const saveWidth = () => {
    try {
      localStorage.setItem(PANEL_WIDTH_KEY, String(width));
    } catch {
      // localStorage may be unavailable; resizing still works for this session.
    }
  };
  setWidth(width);

  let pointerId = null;
  handle.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    pointerId = event.pointerId;
    try {
      handle.setPointerCapture(pointerId);
    } catch {
      // Synthetic pointer events used by UI checks cannot be captured.
    }
    document.body.classList.add('panel-resizing');
  });
  window.addEventListener('pointermove', (event) => {
    if (event.pointerId === pointerId) setWidth(window.innerWidth - event.clientX);
  });
  const finishResize = (event) => {
    if (event.pointerId !== pointerId) return;
    pointerId = null;
    document.body.classList.remove('panel-resizing');
    saveWidth();
  };
  window.addEventListener('pointerup', finishResize);
  window.addEventListener('pointercancel', finishResize);
  window.addEventListener('resize', () => setWidth(width));

  handle.addEventListener('keydown', (event) => {
    const { min, max } = limits();
    if (event.key === 'ArrowLeft') setWidth(width + 20);
    else if (event.key === 'ArrowRight') setWidth(width - 20);
    else if (event.key === 'Home') setWidth(min);
    else if (event.key === 'End') setWidth(max);
    else return;
    event.preventDefault();
    saveWidth();
  });
}

// ------------------------------------------------------- перетаскивание файлов

const MODEL_MIME_TYPES = new Set([
  'model/gltf-binary',
  'model/gltf+json',
  'model/gltf',
  'model/obj',
  'model/vnd.wavefront.obj',
  'model/fbx',
  'application/x-fbx'
]);

function isModelFile(file) {
  if (!file) return false;
  if (MODEL_EXTENSIONS.test(String(file.name || ''))) return true;
  return MODEL_MIME_TYPES.has(String(file.type || '').toLowerCase());
}

function isImageFile(file) {
  if (!file) return false;
  return IMAGE_EXTENSIONS.test(String(file.name || '')) || /^image\//i.test(String(file.type || ''));
}

function hasFileDrag(event) {
  return Array.from(event.dataTransfer?.types || []).includes('Files');
}

/** Файлы перетаскивания; во время dragover некоторые браузеры отдают их только через items. */
function draggedFiles(event) {
  const dt = event.dataTransfer;
  if (!dt) return [];
  const files = Array.from(dt.files || []);
  if (files.length) return files;
  const out = [];
  for (const item of Array.from(dt.items || [])) {
    if (item.kind !== 'file') continue;
    let file = null;
    try {
      file = item.getAsFile?.() || null;
    } catch {
      file = null;
    }
    out.push(file || { name: '', type: item.type || '' });
  }
  return out;
}

function isImageDrag(event) {
  return hasFileDrag(event) && draggedFiles(event).some(isImageFile);
}

function wireDragAndDrop() {
  let dragDepth = 0;
  const clear = () => {
    dragDepth = 0;
    UI.setDropHint(false);
  };
  const updateHint = (event) => {
    const files = draggedFiles(event);
    const model = files.find(isModelFile);
    if (model?.name) {
      UI.setDropHint(true, `“${model.name}” — model will open immediately`);
      return;
    }
    if (files.length && files.every((file) => isImageFile(file) || !!file.name)) {
      UI.setDropHint(true, `Supported formats: .glb, .gltf, .obj, and .fbx — this file cannot be opened as a model`);
      return;
    }
    UI.setDropHint(true);
  };

  window.addEventListener('dragenter', (event) => {
    if (!hasFileDrag(event)) return;
    event.preventDefault();
    dragDepth++;
    updateHint(event);
  });

  window.addEventListener('dragover', (event) => {
    if (!hasFileDrag(event)) return;
    event.preventDefault();
    try {
      event.dataTransfer.dropEffect = 'copy';
    } catch {
      // некоторые браузеры запрещают менять dropEffect
    }
    updateHint(event);
  });

  window.addEventListener('dragleave', (event) => {
    if (!hasFileDrag(event)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) UI.setDropHint(false);
  });

  window.addEventListener('dragend', clear);
  window.addEventListener('blur', clear);

  window.addEventListener('drop', async (event) => {
    if (!hasFileDrag(event) && !(event.dataTransfer?.files?.length)) return;
    event.preventDefault();
    clear();

    const files = Array.from(event.dataTransfer?.files || []);
    if (!files.length) {
      UI.toast(MODEL_HINT, 'error', 6000);
      return;
    }
    const models = files.filter(isModelFile);
    if (!models.length) {
      const names = files.slice(0, 3).map((file) => `«${file.name}»`).join(', ');
      UI.toast(`${MODEL_HINT}. Unsupported dropped file(s): ${names}`, 'error', 8000);
      return;
    }
    if (models.length > 1) {
      UI.toast(`${models.length} model(s) dropped — opening the first: ${models[0].name}`, 'info', 5000);
    }
    await openFileObject(models[0]);
  });
}

// ------------------------------------------------------------------ клавиатура

function clickCheckbox(id) {
  document.getElementById(id).click();
}

/**
 * Поле, которому должны доставаться клавиши, а не просмотру сцены.
 * Чекбоксы, ползунки и кнопки букв не принимают, поэтому клавиши сцены работают
 * и после клика по такой настройке.
 */
function isTextEntry(element) {
  if (!(element instanceof HTMLElement)) return false;
  if (element.isContentEditable || element.tagName === 'TEXTAREA' || element.tagName === 'SELECT') return true;
  if (element.tagName !== 'INPUT') return false;
  return !/^(checkbox|radio|range|button|file|color)$/.test(element.type || '');
}

function wireKeyboard() {
  window.addEventListener('keydown', (event) => {
    // Ctrl+Tab / Ctrl+Shift+Tab — переключение вкладок панели, как в браузере.
    if (event.ctrlKey && event.code === 'Tab') {
      event.preventDefault();
      cyclePanelTab(event.shiftKey ? -1 : 1);
      return;
    }

    const textEntry = isTextEntry(event.target);

    // PgUp/PgDn ничему в интерфейсе не нужны — это переключение файлов в папке.
    if (event.code === 'PageUp' || event.code === 'PageDown') {
      if (textEntry) return;
      event.preventDefault(); // иначе ползунок сдвинулся бы сам
      navigateFolder(event.code === 'PageDown' ? 1 : -1);
      return;
    }

    if (event.code === 'Tab') {
      event.preventDefault();
      togglePanel();
      return;
    }

    // Alt/Ctrl/Meta заняты навигацией камеры.
    if (event.altKey || event.ctrlKey || event.metaKey || textEntry) return;

    switch (event.code) {
      case 'KeyF':
        frameView();
        break;
      case 'KeyR':
        frameView({ resetAngles: true });
        break;
      case 'KeyG':
        clickCheckbox('chk-grid');
        break;
      case 'KeyW':
        clickCheckbox('chk-wireframe');
        break;
      case 'KeyA':
        clickCheckbox('chk-autorotate');
        break;
      case 'KeyO':
        clickCheckbox('chk-ortho');
        break;
      case 'Escape':
        document.querySelectorAll('.menu').forEach((menu) => menu.classList.add('hidden'));
        break;
      default:
        break;
    }
  });
}

// ----------------------------------------------------------------------- цикл

let frames = 0;
let fpsTime = performance.now();
let frameTime = performance.now();
let fps = 0;

function loop() {
  requestAnimationFrame(loop);

  const now = performance.now();
  // секунды от предыдущего кадра; после скрытого окна большой скачок времени отрезаем
  const deltaTime = Math.min((now - frameTime) / 1000, 0.1);
  frameTime = now;

  if (document.hidden) return;

  controls.update(deltaTime);
  renderer.render(scene, activeCamera);
  Studio.renderMaskOverlay(); // маска поверх модели, пока рисуешь

  frames++;
  if (now - fpsTime >= 500) {
    fps = (frames * 1000) / (now - fpsTime);
    frames = 0;
    fpsTime = now;
    updateHud(fps);
  }
}

// ----------------------------------------------------------------------- старт

function createCameras() {
  const aspect = Math.max(stage.clientWidth, 1) / Math.max(stage.clientHeight, 1);
  perspCamera = new THREE.PerspectiveCamera(settings.fov, aspect, 0.01, 1000);
  perspCamera.position.set(7, 5, 9);

  orthoCamera = new THREE.OrthographicCamera(-10 * aspect, 10 * aspect, 10, -10, -500, 500);
  orthoCamera.position.set(7, 5, 9);
  orthoCamera.zoom = 1;

  activeCamera = perspCamera;
}

async function boot() {
  retouchUnsavedNotified = false;
  bridge?.setRetouchUnsaved?.(false);
  renderer = createRenderer();
  if (!renderer) return;

  scene = createScene();
  createCameras();
  controls = new ModelControls(activeCamera, canvas);
  createDepthGizmo();

  grid = createGrid();
  scene.add(grid);

  buildLoaders();

  Studio.initStudio({
    renderer,
    scene: () => scene,
    camera: () => activeCamera,
    model: () => model,
    grid: () => grid,
    stage: () => stage,
    canvas: () => canvas,
    controls: () => controls,
    bounds: () => (model ? box : null)
  });

  wireUi();
  wirePanelTabs();
  wireDragAndDrop();
  wireKeyboard();
  wireDepthCamera();
  renderRecentMenu();

  const versions = bridge?.versions ?? {};
  document.getElementById('app-version').textContent = versions.electron
    ? `Electron ${versions.electron} · Chromium ${versions.chrome} · three ${THREE.REVISION}`
    : `Browser mode (same navigation) · three ${THREE.REVISION}`;

  UI.renderKeyValue(infoEl, []);
  UI.setEmptyHint(true);

  new ResizeObserver(onResize).observe(stage);
  onResize();

  window.addEventListener('error', (event) => {
    UI.toast(`Error: ${event.message}`, 'error', 9000);
  });

  // Ручная проверка навигации из консоли: откройте страницу с ?debug=1
  if (new URLSearchParams(location.search).has('debug')) {
    window.viewerDebug = {
      THREE,
      settings,
      controls,
      get camera() {
        return activeCamera;
      },
      get target() {
        return controls.orbit.target;
      },
      get model() {
        return model;
      },
      get scene() {
        return scene;
      },
      get folder() {
        return folder;
      },
      get currentPath() {
        return currentFilePath;
      },
      navigateFolder,
      studio: Studio,
      engine: Engine,
      utxState: () => utx,
      runUltraTex,
      cancelUltraTex,
      pickReference,
      setUtxReference,
      setUtxMesh,
      runRefgen,
      cancelRefgen,
      useRefgenResult,
      loadRefgenImage,
      runRetouch,
      cancelRetouch,
      applyRetouchResult,
      undoRetouch,
      saveRetouch,
      updateRetouchUi,
      changeRetouchResolution,
      setRetouchReference,
      clearRetouchReference,
      retouchState: () => {
        const r = utx.retouch;
        return {
          running: r.running,
          cancelling: r.cancelling,
          exporting: r.exporting,
          resizing: r.resizing,
          applying: r.applying,
          activeId: r.activeId,
          exportId: r.exportId,
          sourceGlb: r.sourceGlb,
          referencePath: r.referencePath,
          hasReference: !!r.referenceDataUrl,
          eligible: r.eligible,
          reason: r.reason,
          atlasSize: r.atlasSize,
          dirty: r.dirty,
          baseModified: Studio.hasRetouchBaseChanges(),
          resized: r.resized,
          brushErase: r.brushErase,
          navigationMode: r.navigationMode,
          layerEraser: r.layerEraser,
          layers: (r.layers || []).map((layer) => ({ id: layer.id, name: layer.name, visible: layer.visible, opacity: layer.opacity })),
          activeLayerId: r.activeLayerId,
          undoCount: Studio.retouchHistoryCount(),
          hasPending: !!r.pending,
          pending: r.pending ? { seed: r.pending.seed, pose: !!r.pending.pose, stageSize: r.pending.stageSize } : null,
          hasCrop: !!r.cropDataUrl,
          hasImage: !!r.imageDataUrl,
          imagePath: r.imagePath,
          savedPath: r.savedPath,
          savedError: r.savedError,
          activeRun: r.activeRun ? { id: r.activeRun.id, seed: r.activeRun.seed, size: r.activeRun.size, coverage: r.activeRun.coverage } : null
        };
      },
      depthCamState: () => ({
        enabled: depthCam.enabled,
        view: depthCam.view,
        ready: depthCam.ready,
        radius: depthCam.radius,
        center: depthCam.center.toArray(),
        position: depthCam.position.toArray(),
        quaternion: depthCam.quaternion.toArray(),
        visible: !!depthCam.group?.visible,
        hover: depthCam.hover,
        dragging: depthCam.dragging
      }),
      setDepthPreset,
      applyDepthDrag,
      dollyDepthCamera,
      revealDepthCamera,
      depthGizmoInView,
      panelTab: () => panelTab,
      setPanelTab,
      cyclePanelTab,
      rotateObject,
      resetObjectRotation,
      objectRotState: () => ({
        local: objectRot.toArray(),
        display: displayQuat.toArray(),
        relative: objectRotationInMeshFrame().toArray(),
        rotated: objectIsRotated(),
        center: depthCam.center.toArray(),
        modelQuaternion: model ? model.quaternion.toArray() : null,
        modelPosition: model ? model.position.toArray() : null
      }),
      depthCamEnginePose: () => {
        const pose = depthCamEnginePose();
        return { position: pose.position.toArray(), quaternion: pose.quaternion.toArray() };
      },
      depthGizmoScreen: () => {
        // Экранные координаты центра камеры (для синтетических кликов в self-test).
        if (!depthCam.group?.visible) return null;
        const rect = canvas.getBoundingClientRect();
        const point = new THREE.Vector3().setFromMatrixPosition(depthCam.hit.matrixWorld).project(activeCamera);
        return {
          x: rect.left + ((point.x + 1) / 2) * rect.width,
          y: rect.top + ((1 - point.y) / 2) * rect.height
        };
      },
      setStandardView,
      openWithDialog,
      loadModelFromPath
    };
  }

  const startupPath = bridge?.startupModel ? await bridge.startupModel() : null;
  if (startupPath) await loadModelFromPath(startupPath);

  // Режим браузера (node tools/serve.js): модель берётся из ?model=/test/sample.glb
  if (!bridge) {
    const devModel = new URLSearchParams(location.search).get('model');
    if (devModel) {
      const response = await fetch(devModel);
      if (!response.ok) throw new Error(`Could not load ${devModel}: ${response.status}`);
      const data = new Uint8Array(await response.arrayBuffer());
      await loadModelFromData(data, {
        name: devModel.split('/').pop(),
        fileSize: data.byteLength
      });
    }
  }

  loop();
}

boot().catch((error) => {
  console.error(error);
  UI.toast(`Could not start: ${error?.message ?? error}`, 'error', 15000);
});
