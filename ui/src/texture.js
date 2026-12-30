import * as THREE from 'three';

/**
 * Локальная текстуризация: один UV-атлас, маска во вьюпорте и запекание
 * картинки из вида в атлас. Всё на одном примитиве bakePass(): он умеет
 * растеризовать меш два раза в одном и том же шейдере —
 *   в UV-пространстве (gl_Position из uv) — чтобы писать в атлас;
 *   как обычно (gl_Position из камеры) — чтобы писать экранную маску.
 * Проверка видимости texel'а идёт по z-буферу захвата вида: texel, который
 * из этого вида закрыт чем-то ближним, не запекается.
 */

let renderer = null;
let refs = null; // { scene, camera(), model(), grid(), stage }

const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), null);
quad.frustumCulled = false;
const dummyCamera = new THREE.Camera();

const bakeVertex = /* glsl */ `
varying vec2 vUv;
varying vec4 vClip;

uniform float uToAtlas;

void main() {
  vUv = uv;
  vec4 clip = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
  vClip = clip;

  if ( uToAtlas > 0.5 ) {
    gl_Position = vec4( uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, 0.0, 1.0 );
  } else {
    gl_Position = clip;
  }
}
`;

const bakeFragment = /* glsl */ `
varying vec2 vUv;
varying vec4 vClip;

uniform sampler2D uSource;   // откуда берём цвет
uniform sampler2D uMaskTex;  // экранная маска (для запекания по маске)
uniform sampler2D uDepthTex; // z-буфер захвата вида
uniform vec2 uResolution;    // размер той картинки, где смотрим на uDepthTex
uniform float uToAtlas;
uniform float uFromScreen;   // 1 - цвет из экранной картинки, 0 - из uv-картинки
uniform float uOcclude;
uniform float uUseMask;
uniform float uUseColor;
uniform float uEncodeSrgb;   // источник был линеаризован three -> кодируем обратно
uniform vec3 uColor;
uniform float uDepthBias;

vec3 encodeSrgb( vec3 c ) {
  c = clamp( c, 0.0, 1.0 );
  return mix( c * 12.92, pow( c, vec3( 1.0 / 2.4 ) ) * 1.055 - 0.055, step( vec3( 0.0031308 ), c ) );
}

void main() {
  if ( vClip.w <= 0.0 && ( uToAtlas < 0.5 || uOcclude > 0.5 || uUseMask > 0.5 ) ) discard;

  // Свой экран position и своя глубина. В UV-проходе gl_FragCoord относится к атласу,
  // поэтому экранные координаты считаем из vClip; в обычном проходе они уже готовы.
  vec2 screen = vec2( 0.0 );
  float ownZ = 0.0;

  if ( uOcclude > 0.5 || uUseMask > 0.5 || uToAtlas < 0.5 ) {
    if ( uToAtlas > 0.5 ) {
      screen = ( vClip.xy / vClip.w ) * 0.5 + 0.5;
      ownZ = ( vClip.z / vClip.w ) * 0.5 + 0.5;
    } else {
      screen = gl_FragCoord.xy / uResolution;
      ownZ = gl_FragCoord.z;
    }

    if ( screen.x < 0.0 || screen.x > 1.0 || screen.y < 0.0 || screen.y > 1.0 ) discard;

    if ( uOcclude > 0.5 ) {
      if ( ownZ <= 0.0 || ownZ >= 1.0 ) discard;
      float visible = texture2D( uDepthTex, screen ).r;
      if ( visible < 1.0 && ownZ > visible + uDepthBias ) discard;
    }
  }

  vec4 color;
  if ( uUseColor > 0.5 ) {
    color = vec4( uColor, 1.0 );
  } else if ( uFromScreen > 0.5 ) {
    color = texture2D( uSource, screen );
  } else {
    color = texture2D( uSource, vUv );
  }

  if ( uEncodeSrgb > 0.5 ) color.rgb = encodeSrgb( color.rgb ); // uColor и линеаризованная map — линейные

  if ( uUseMask > 0.5 ) color.a *= texture2D( uMaskTex, screen ).r;

  if ( color.a <= 0.004 ) discard;
  gl_FragColor = color;
}
`;

const compositeVertex = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4( position.xy, 0.0, 1.0 );
}
`;

const compositeFragment = /* glsl */ `
varying vec2 vUv;
uniform sampler2D uBase;  // текущий атлас или маска
uniform sampler2D uLayer; // что запекаем
uniform float uStrength;  // 0..1: насколько сильно перекрывать
uniform float uMaxMode;   // 1 - копить маску (max), 0 - смешивать цвет

void main() {
  vec4 base = texture2D( uBase, vUv );
  vec4 layer = texture2D( uLayer, vUv );
  float amount = clamp( layer.a * uStrength, 0.0, 1.0 );

  if ( uMaxMode > 2.5 ) {
    // Резинка по слою: цвет слоя не меняем, только уменьшаем его альфу.
    gl_FragColor = vec4( base.rgb, base.a * clamp( 1.0 - amount, 0.0, 1.0 ) );
    return;
  }

  if ( uMaxMode > 1.5 ) {
    // Ластик: вычитаем мазок из накопленной маски.
    float keep = clamp( 1.0 - amount, 0.0, 1.0 );
    float mask = base.r * keep;
    gl_FragColor = vec4( mask, mask, mask, mask );
    return;
  }

  if ( uMaxMode > 0.5 ) {
    float mask = max( base.a, amount );
    gl_FragColor = vec4( mask, mask, mask, mask );
    return;
  }

  gl_FragColor = vec4( mix( base.rgb, layer.rgb, amount ), max( base.a, amount ) );
}
`;

const mergeLayersFragment = /* glsl */ `
varying vec2 vUv;
uniform sampler2D uBelow;
uniform sampler2D uAbove;
uniform float uBelowStrength;
uniform float uAboveStrength;

void main() {
  vec4 below = texture2D( uBelow, vUv );
  vec4 above = texture2D( uAbove, vUv );
  float a = clamp( below.a * uBelowStrength, 0.0, 1.0 );
  float b = clamp( above.a * uAboveStrength, 0.0, 1.0 );
  float alpha = a + b * ( 1.0 - a );
  vec3 color = alpha > 0.000001
    ? ( below.rgb * a * ( 1.0 - b ) + above.rgb * b ) / alpha
    : vec3( 0.0 );
  gl_FragColor = vec4( color, alpha );
}
`;

// Раздувание (dilation) отредактированного слоя в UV-атласе: заливка padding'а
// вокруг UV-островов, чтобы на швах не проступала старая текстура.
const dilateFragment = /* glsl */ `
varying vec2 vUv;
uniform sampler2D uSource;
uniform sampler2D uCoverage; // 1 = texel принадлежит UV-острову, 0 = padding
uniform sampler2D uProtect;  // padding, «занятый» неотредактированными UV-островами
uniform vec2 uTexel;

void main() {
  vec4 center = texture2D( uSource, vUv );
  if ( center.a > 0.004 ) {
    gl_FragColor = center;
    return;
  }
  // Чужие UV-острова и их padding не трогаем: раздуваем только в свободный
  // padding вокруг редактируемых островов, иначе цвет правки протекал бы на
  // соседние (в т.ч. невидимые с этой камеры) участки.
  if ( texture2D( uCoverage, vUv ).a > 0.5 ) {
    gl_FragColor = vec4( 0.0 );
    return;
  }
  if ( texture2D( uProtect, vUv ).a > 0.004 ) {
    gl_FragColor = vec4( 0.0 );
    return;
  }
  vec3 sum = vec3( 0.0 );
  float weight = 0.0;
  for ( int y = -1; y <= 1; y++ ) {
    for ( int x = -1; x <= 1; x++ ) {
      if ( x == 0 && y == 0 ) continue;
      vec4 n = texture2D( uSource, vUv + vec2( float( x ), float( y ) ) * uTexel );
      if ( n.a > 0.004 ) {
        sum += n.rgb * n.a;
        weight += n.a;
      }
    }
  }
  if ( weight > 0.0 ) {
    gl_FragColor = vec4( sum / weight, 1.0 );
  } else {
    gl_FragColor = vec4( 0.0 );
  }
}
`;

// Начальная карта защиты: 1 там, где texel покрыт UV, но не попал в правку
// (неотредактированные острова). Дальше она раздувается на радиус padding'а.
const protectInitFragment = /* glsl */ `
varying vec2 vUv;
uniform sampler2D uLayer;
uniform sampler2D uCoverage;

void main() {
  float cov = texture2D( uCoverage, vUv ).a;
  float a = texture2D( uLayer, vUv ).a;
  float p = ( cov > 0.5 && a <= 0.004 ) ? 1.0 : 0.0;
  gl_FragColor = vec4( p, p, p, p );
}
`;

const overlayFragment = /* glsl */ `
varying vec2 vUv;
uniform sampler2D uMask;
uniform float uOpacity;
void main() {
  float mask = texture2D( uMask, vUv ).r;
  if ( mask <= 0.02 ) discard;
  gl_FragColor = vec4( 1.0, 0.35, 0.75, mask * uOpacity );
}
`;

const depthVertex = /* glsl */ `
varying float vDepth;
uniform float uMin;
uniform float uMax;
void main() {
  vec4 mv = modelViewMatrix * vec4( position, 1.0 );
  vDepth = clamp( ( -mv.z - uMin ) / max( uMax - uMin, 1e-6 ), 0.0, 1.0 );
  gl_Position = projectionMatrix * mv;
}
`;

const depthFragment = /* glsl */ `
varying float vDepth;
void main() {
  gl_FragColor = vec4( vec3( 1.0 - vDepth ), 1.0 ); // ближе = светлее, как в depth-ControlNet
}
`;

// ------------------------------------------------------------------ состояние

const studio = {
  atlasSize: 2048,
  captureRes: 1024,
  brushSize: 64, // диаметр кисти в пикселях вьюпорта
  brushHardness: 0.5,
  maskOverlay: true,
  showAtlas: false
};

const atlasRTs = [null, null];
const maskRTs = [null, null];
let atlasIndex = 0;
let maskIndex = 0;
let layerRT = null; // буфер под то, что запекаем, размером с атлас
let captureRT = null; // цвет текущего вида + его z-буфер
let dataRT = null; // маска в экране, карта глубины, карта нормалей

let bakeMaterial = null;
let compositeMaterial = null;
let mergeLayersMaterial = null;
let dilateMaterial = null;
let protectInitMaterial = null;
let overlayMaterial = null;
let depthMaterial = null;
let dilateRT = null; // вторая половина пинг-понга для раздувания отредактированного слоя
let protectRT = null; // карта padding'а вокруг неотредактированных UV-островов
let uvCoverageRT = null; // белые texel'ы, покрытые UV-треугольниками (1 = остров, 0 = padding)
let uvCoverageBuilt = false;

let targets = []; // меши с uv — их можно печь в атлас
let uvlessMeshes = 0;
let savedMaps = null; // что вернуть, когда выключаем просмотр атласа на модели

// Режим локальной ретуши (вкладка «Ретушь»): один baseColor-атлас модели.
let retouchActive = false;
let retouchInfo = { ok: false, reason: 'no-model' };
let maskListener = null;
let blankTexture = null; // 1x1 прозрачная текстура: нужна composite-пассу при восстановлении атласа

// Слои ретуши (как в фотошопе): baseRT — основа (исходный/пересэмплированный
// baseColor-атлас), retouchLayers — применённые правки (каждая в своём RGBA-RT,
// rgb = цвет правки, alpha = маска/стёртость). atlasRT — склеенный видимый результат.
let baseRT = null;
let baseModified = false;
const retouchLayers = []; // снизу вверх (порядок наложения)
let activeRetouchLayerId = null;
let layerSeq = 0;
let layerEraseMode = false;
let retouchChangeListener = null;
let retouchHistory = []; // линейный стек отмены: add / delete / erase
let retouchLayerBudget = 512 * 1024 * 1024;
const RETOUCH_HISTORY_SNAPSHOT_BUDGET = 384 * 1024 * 1024; // снимки для отмены резинки
const RETOUCH_HISTORY_RT_BUDGET = 512 * 1024 * 1024;

const tmpColor = new THREE.Color();

function atlasRT() {
  return atlasRTs[atlasIndex];
}

function maskRT() {
  return maskRTs[maskIndex];
}

function makeRT(size, options = {}) {
  return makeRTXY(size, size, options);
}

function clearRT(rt) {
  renderer.setRenderTarget(rt);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, false, false);
  renderer.setRenderTarget(null);
}

function ensureAtlas(size) {
  if (atlasRTs[0] && atlasRTs[0].width === size) return;

  // Слои и их история относятся к прежнему размеру атласа.
  disposeRetouchLayers();
  clearRetouchHistory();
  if (baseRT) baseRT.dispose();
  baseRT = null;
  baseModified = false;
  for (const rt of [...atlasRTs, ...maskRTs, layerRT, dilateRT, protectRT, uvCoverageRT]) {
    if (rt) rt.dispose();
  }

  const wasShown = studio.showAtlas;
  applyAtlasToModel(false);
  disposeAtlasDisplay();

  studio.atlasSize = size;
  atlasRTs[0] = makeRT(size);
  atlasRTs[1] = makeRT(size);
  maskRTs[0] = makeRT(size);
  maskRTs[1] = makeRT(size);
  layerRT = makeRT(size);
  dilateRT = makeRT(size);
  protectRT = makeRT(size);
  uvCoverageRT = makeRT(size);
  baseRT = makeRT(size);
  uvCoverageBuilt = false;
  atlasIndex = 0;
  maskIndex = 0;

  // Все наши RT — простые RGBA8: в атласе лежат уже закодированные в sRGB байты,
  // как в PNG. readRenderTargetPixels читает байты как есть; для показа на модели
  // из них собирается sRGB CanvasTexture (refreshAtlasDisplay).
  for (const rt of [atlasRTs[0], atlasRTs[1], maskRTs[0], maskRTs[1], baseRT]) clearRT(rt);

  if (wasShown) applyAtlasToModel(true);
}

export function disposeStudio() {
  disposeAtlasDisplay();
  disposeRetouchLayers();
  clearRetouchHistory();
  for (const rt of [...atlasRTs, ...maskRTs, layerRT, dilateRT, protectRT, uvCoverageRT, baseRT, captureRT, dataRT]) {
    if (rt) rt.dispose();
  }
  captureRT = null;
  dataRT = null;
  dilateRT = null;
  protectRT = null;
  uvCoverageRT = null;
  baseRT = null;
  baseModified = false;
  uvCoverageBuilt = false;
}

// ------------------------------------------------------- меши, которые можно печь

function refreshTargets() {
  targets = [];
  uvlessMeshes = 0;

  const model = refs.model();
  if (!model) return;

  model.traverse((node) => {
    if (!node.isMesh || !node.geometry) return;
    if (!node.geometry.attributes.position) return;
    if (node.geometry.boundingSphere === null) node.geometry.computeBoundingSphere();
    if (!node.geometry.attributes.uv) {
      uvlessMeshes++;
      return;
    }
    targets.push(node);
  });

  if (studio.showAtlas) {
    applyAtlasToModel(false);
    applyAtlasToModel(true);
  }
}

/** Камера должна стоять там же, где стояла при захвате, иначе запечём не туда. */
function rememberPose() {
  const camera = refs.camera();
  const orbit = refs.controls().orbit;
  return {
    position: camera.position.clone(),
    target: orbit.target.clone(),
    zoom: camera.zoom,
    ortho: camera.isOrthographicCamera
  };
}

function restorePose(pose) {
  if (!pose) return;
  const camera = refs.camera();
  const orbit = refs.controls().orbit;
  camera.position.copy(pose.position);
  orbit.target.copy(pose.target);
  if (pose.ortho && camera.isOrthographicCamera) {
    camera.zoom = pose.zoom;
    camera.updateProjectionMatrix();
  }
  orbit.update();
}

// ------------------------------------------------------------------- проходы

function drawTargets(material) {
  for (const node of targets) {
    const saved = node.material;
    node.material = material;
    renderer.render(node, refs.camera());
    node.material = saved;
  }
}

/**
 * Один bakePass. dst — буфер, куда пишем (атласного размера либо размера захвата).
 * opts:
 *   source      — текстура-источник цвета;
 *   fromScreen  — 1: брать цвет по экранным координатам вида, 0: по uv меша;
 *   occlude     — проверять видимость по z-буферу захвата вида;
 *   maskTex     — экранная маска (умножает альфу), нужен occlude-проверка;
 *   color       — сплошной цвет вместо текстуры;
 *   perMaterial — источник для каждого меша свой (его map либо color);
 *   encodeSrgb  — источник был линеаризован three -> кодировать обратно в sRGB;
 *   toScreen    — писать не в атлас, а в экран (для получения экранной маски).
 */
function bakePass(dst, opts = {}) {
  const u = bakeMaterial.uniforms;
  const capture = opts.occlude ? refreshCaptureDepth() : ensureCapture();

  u.uSource.value = opts.perMaterial ? null : opts.source || null;
  u.uMaskTex.value = opts.maskTex || null;
  u.uDepthTex.value = opts.occlude ? capture.depthTexture : null;
  u.uResolution.value.set(dst.width, dst.height);
  u.uToAtlas.value = opts.toScreen ? 0 : 1;
  u.uFromScreen.value = opts.fromScreen ? 1 : 0;
  u.uOcclude.value = opts.occlude ? 1 : 0;
  u.uUseMask.value = opts.maskTex ? 1 : 0;
  u.uUseColor.value = opts.color ? 1 : 0;
  u.uEncodeSrgb.value = opts.encodeSrgb ? 1 : 0;
  if (opts.color) u.uColor.value.copy(opts.color);
  // Камера вьюпорта имеет near=0.01/far=1000, поэтому на дистанции модели
  // разница глубин «перед/зад» — порядка 1e-3. Прежний допуск 9e-4 пропускал
  // сквозную проекцию через модель; 2e-5 надёжно отделяет перед от зада.
  u.uDepthBias.value = opts.depthBias ?? 0.00002;

  renderer.setRenderTarget(dst);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, false, false);

  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;

  if (opts.perMaterial) {
    for (const node of targets) {
      const material = Array.isArray(node.material) ? node.material[0] : node.material;
      const map = material?.map;

      // У map из fbx иногда нет картинки (ссылка на внешний файл) — печем цвет материала.
      if (map && map.image && map.image.width) {
        u.uSource.value = map;
        u.uUseColor.value = 0;
        u.uEncodeSrgb.value = map.colorSpace === THREE.SRGBColorSpace ? 1 : 0;
      } else {
        u.uColor.value.copy(material?.color || tmpColor.setRGB(1, 1, 1));
        u.uUseColor.value = 1;
        u.uEncodeSrgb.value = 1; // material.color у three в линейном рабочем пространстве
      }

      node.material = bakeMaterial;
      renderer.render(node, refs.camera());
      node.material = material;
    }
  } else {
    drawTargets(bakeMaterial);
  }

  renderer.autoClear = savedAutoClear;
  renderer.setRenderTarget(null);
}

/**
 * Смешать layer с текущим атласом (или накопить/стереть маску) и поменять буферы местами.
 * maxMode: false — цвет (amount = layer.a * strength), true — накопить маску (max),
 * erase: true — вычесть мазок из маски (base * (1 - amount)).
 */
function compositeLayer(layer, { strength = 1, maxMode = false, erase = false, refresh = true } = {}) {
  const maskOp = maxMode || erase;
  const src = maskOp ? maskRT() : atlasRT();
  const dst = maskOp ? maskRTs[1 - maskIndex] : atlasRTs[1 - atlasIndex];

  if (!maskOp) {
    renderCompositeTo(src, layer, dst, strength);
  } else {
    compositeMaterial.uniforms.uBase.value = src.texture;
    compositeMaterial.uniforms.uLayer.value = layer.texture;
    compositeMaterial.uniforms.uStrength.value = Math.max(0, Math.min(1, strength));
    compositeMaterial.uniforms.uMaxMode.value = erase ? 2 : 1;
    quad.material = compositeMaterial;
    renderer.setRenderTarget(dst);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, false, false);
    const savedAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.render(quad, dummyCamera);
    renderer.autoClear = savedAutoClear;
    renderer.setRenderTarget(null);
  }

  if (maskOp) maskIndex = 1 - maskIndex;
  else {
    atlasIndex = 1 - atlasIndex;
    if (refresh) repointAtlas();
  }
}

function renderCompositeTo(src, layer, dst, strength = 1) {
  compositeMaterial.uniforms.uBase.value = src.texture;
  compositeMaterial.uniforms.uLayer.value = layer.texture;
  compositeMaterial.uniforms.uStrength.value = Math.max(0, Math.min(1, strength));
  compositeMaterial.uniforms.uMaxMode.value = 0;
  quad.material = compositeMaterial;
  renderer.setRenderTarget(dst);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, false, false);
  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  renderer.render(quad, dummyCamera);
  renderer.autoClear = savedAutoClear;
  renderer.setRenderTarget(null);
}

function renderMergedLayers(below, above, dst) {
  mergeLayersMaterial.uniforms.uBelow.value = below.rt.texture;
  mergeLayersMaterial.uniforms.uAbove.value = above.rt.texture;
  mergeLayersMaterial.uniforms.uBelowStrength.value = below.visible ? below.opacity : 0;
  mergeLayersMaterial.uniforms.uAboveStrength.value = above.visible ? above.opacity : 0;
  quad.material = mergeLayersMaterial;
  renderer.setRenderTarget(dst);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, false, false);
  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  renderer.render(quad, dummyCamera);
  renderer.autoClear = savedAutoClear;
  renderer.setRenderTarget(null);
}

/** Полная копия RGBA-содержимого одного RT в другой (пиксель-в-пиксель, без цветовых преобразований). */
function copyRT(srcRT, dstRT) {
  if (!srcRT || !dstRT || srcRT === dstRT) return false;
  compositeMaterial.uniforms.uBase.value = srcRT.texture;
  compositeMaterial.uniforms.uLayer.value = ensureBlankTexture();
  compositeMaterial.uniforms.uStrength.value = 0;
  compositeMaterial.uniforms.uMaxMode.value = 0;
  quad.material = compositeMaterial;
  renderer.setRenderTarget(dstRT);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, false, false);
  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  renderer.render(quad, dummyCamera);
  renderer.autoClear = savedAutoClear;
  renderer.setRenderTarget(null);
  compositeMaterial.uniforms.uBase.value = null;
  return true;
}

/**
 * Раздуть альфу отредактированного слоя в UV-атласе на iterations пикселей,
 * заполняя padding вокруг UV-островов цветом ближайших отредактированных texel'ов.
 * Возвращает тот из layerRT/dilateRT, где лежит итог (пинг-понг).
 */
function dilateLayer(layer, iterations) {
  if (!dilateRT || !dilateMaterial || iterations <= 0) return layer;
  const blank = ensureBlankTexture();
  const coverage = uvCoverageBuilt && uvCoverageRT ? uvCoverageRT.texture : blank;
  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  dilateMaterial.uniforms.uTexel.value.set(1 / layer.width, 1 / layer.height);
  quad.material = dilateMaterial;

  let protectTexture = blank;
  const scratch = atlasRTs[1 - atlasIndex]; // свободный буфер: compositeLayer его всё равно перезапишет
  if (uvCoverageBuilt && protectRT && scratch) {
    // Временная карта видимых с этой камеры texel'ов (затем dilateRT пойдёт под правку).
    bakePass(dilateRT, { color: new THREE.Color(1, 1, 1), fromScreen: false, occlude: true });

    // 1. Карта защиты: видимые НЕотредактированные UV-острова (то, что видно на
    // экране и не входит в маску). Скрытые/задетые правкой острова сюда не
    // попадают, но их самих всё равно не тронет карта полного UV-покрытия.
    protectInitMaterial.uniforms.uLayer.value = layer.texture;
    protectInitMaterial.uniforms.uCoverage.value = dilateRT.texture;
    quad.material = protectInitMaterial;
    renderer.setRenderTarget(protectRT);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, false, false);
    renderer.render(quad, dummyCamera);

    let srcP = protectRT;
    let dstP = scratch;
    dilateMaterial.uniforms.uCoverage.value = blank;
    dilateMaterial.uniforms.uProtect.value = blank;
    // Узкий padding (1 px на 2048, 2 px на 4096) вокруг видимых неотредактированных
    // островов: не даём правке просачиваться на незатронутые участки, но оставляем
    // место для padding'а самой правки в плотной развёртке из мелких островов.
    const protectSteps = Math.max(1, Math.round(layer.width / 2048));
    for (let i = 0; i < protectSteps; i++) {
      dilateMaterial.uniforms.uSource.value = srcP.texture;
      quad.material = dilateMaterial;
      renderer.setRenderTarget(dstP);
      renderer.setClearColor(0x000000, 0);
      renderer.clear(true, false, false);
      renderer.render(quad, dummyCamera);
      const swapP = srcP;
      srcP = dstP;
      dstP = swapP;
    }
    protectTexture = srcP.texture;
  }

  // 2. Раздуваем правку только в padding (uCoverage = полное UV-покрытие) и
  // только вне защиты видимых неотредактированных участков. Ни один чужой
  // UV-остров (ни видимый, ни скрытый) не перезаписывается.
  let src = layer;
  let dst = dilateRT;
  dilateMaterial.uniforms.uCoverage.value = coverage;
  dilateMaterial.uniforms.uProtect.value = protectTexture;
  for (let i = 0; i < iterations; i++) {
    dilateMaterial.uniforms.uSource.value = src.texture;
    quad.material = dilateMaterial;
    renderer.setRenderTarget(dst);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, false, false);
    renderer.render(quad, dummyCamera);
    const swap = src;
    src = dst;
    dst = swap;
  }
  renderer.autoClear = savedAutoClear;
  renderer.setRenderTarget(null);
  return src;
}

function renderSceneTo(rt, override) {
  const scene = refs.scene();
  const grid = refs.grid();
  const savedOverride = scene.overrideMaterial;
  const savedGrid = grid ? grid.visible : false;

  scene.overrideMaterial = override || null;
  if (grid) grid.visible = false;
  renderer.setRenderTarget(rt);
  renderer.render(scene, refs.camera());
  renderer.setRenderTarget(null);
  scene.overrideMaterial = savedOverride;
  if (grid) grid.visible = savedGrid;
}

export function initStudio(context) {
  refs = context;
  renderer = context.renderer;

  bakeMaterial = new THREE.ShaderMaterial({
    vertexShader: bakeVertex,
    fragmentShader: bakeFragment,
    uniforms: {
      uSource: { value: null },
      uMaskTex: { value: null },
      uDepthTex: { value: null },
      uResolution: { value: new THREE.Vector2(1, 1) },
      uToAtlas: { value: 1 },
      uFromScreen: { value: 0 },
      uOcclude: { value: 0 },
      uUseMask: { value: 0 },
      uUseColor: { value: 0 },
      uEncodeSrgb: { value: 0 },
      uColor: { value: new THREE.Color(1, 1, 1) },
      uDepthBias: { value: 0.00002 }
    },
    side: THREE.DoubleSide,
    depthTest: false, // видимость решает сам шейдер по z-буферу захвата
    depthWrite: false
  });

  compositeMaterial = new THREE.ShaderMaterial({
    vertexShader: compositeVertex,
    fragmentShader: compositeFragment,
    uniforms: {
      uBase: { value: null },
      uLayer: { value: null },
      uStrength: { value: 1 },
      uMaxMode: { value: 0 }
    },
    depthTest: false,
    depthWrite: false
  });

  mergeLayersMaterial = new THREE.ShaderMaterial({
    vertexShader: compositeVertex,
    fragmentShader: mergeLayersFragment,
    uniforms: {
      uBelow: { value: null },
      uAbove: { value: null },
      uBelowStrength: { value: 1 },
      uAboveStrength: { value: 1 }
    },
    depthTest: false,
    depthWrite: false
  });

  dilateMaterial = new THREE.ShaderMaterial({
    vertexShader: compositeVertex,
    fragmentShader: dilateFragment,
    uniforms: {
      uSource: { value: null },
      uCoverage: { value: null },
      uProtect: { value: null },
      uTexel: { value: new THREE.Vector2(1, 1) }
    },
    depthTest: false,
    depthWrite: false
  });

  protectInitMaterial = new THREE.ShaderMaterial({
    vertexShader: compositeVertex,
    fragmentShader: protectInitFragment,
    uniforms: {
      uLayer: { value: null },
      uCoverage: { value: null }
    },
    depthTest: false,
    depthWrite: false
  });

  overlayMaterial = new THREE.ShaderMaterial({
    vertexShader: bakeVertex,
    fragmentShader: overlayFragment,
    uniforms: {
      uMask: { value: null },
      uOpacity: { value: 0.5 },
      uToAtlas: { value: 0 }
    },
    transparent: true,
    depthTest: true,
    depthWrite: false,
    side: THREE.DoubleSide
  });

  depthMaterial = new THREE.ShaderMaterial({
    vertexShader: depthVertex,
    fragmentShader: depthFragment,
    uniforms: { uMin: { value: 0 }, uMax: { value: 1 } },
    depthTest: true,
    depthWrite: true
  });

  ensureAtlas(studio.atlasSize);
}

// ---------------------------------------------------------------- захват вида

function round8(value) {
  return Math.max(64, Math.round(value / 8) * 8);
}

function captureDimensions() {
  const stage = refs.stage();
  const max = studio.captureRes;
  const aspect = Math.max(stage.clientWidth, 1) / Math.max(stage.clientHeight, 1);

  if (aspect >= 1) return { w: round8(max), h: round8(max / aspect) };
  return { w: round8(max * aspect), h: round8(max) };
}

function makeRTXY(w, h, { depth = false, depthTexture = false } = {}) {
  const rt = new THREE.WebGLRenderTarget(w, h, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    depthBuffer: depth || depthTexture,
    stencilBuffer: false
  });
  if (depthTexture) rt.depthTexture = new THREE.DepthTexture(w, h);
  return rt;
}

/** Цвет текущего вида плюс его z-буфер; dataRT — туда же, но для данных (маска/глубина/нормали). */
function ensureCapture() {
  const { w, h } = captureDimensions();

  if (!captureRT || captureRT.width !== w || captureRT.height !== h) {
    if (captureRT) captureRT.dispose();
    captureRT = makeRTXY(w, h, { depthTexture: true });
  }

  if (!dataRT || dataRT.width !== w || dataRT.height !== h) {
    if (dataRT) dataRT.dispose();
    dataRT = makeRTXY(w, h, { depth: true });
  }

  return captureRT;
}

function refreshCaptureDepth() {
  const capture = ensureCapture();
  renderSceneTo(capture, null);
  return capture;
}

const corners = [
  new THREE.Vector3(),
  new THREE.Vector3()
];

function viewDepthBounds() {
  const box = refs.bounds();
  if (!box || box.isEmpty()) return { min: 0.01, max: 1 };

  const camera = refs.camera();
  camera.updateMatrixWorld();
  const toView = new THREE.Matrix4().copy(camera.matrixWorld).invert();

  let min = Infinity;
  let max = -Infinity;
  for (const x of [box.min.x, box.max.x]) {
    for (const y of [box.min.y, box.max.y]) {
      for (const z of [box.min.z, box.max.z]) {
        corners[0].set(x, y, z).applyMatrix4(toView);
        const depth = -corners[0].z;
        min = Math.min(min, depth);
        max = Math.max(max, depth);
      }
    }
  }
  if (!(min < max)) return { min: 0.01, max: 1 };
  return { min, max };
}

const toSrgb = (value) => {
  const c = value / 255;
  const s = c <= 0.0031308 ? c * 12.92 : Math.pow(c, 1 / 2.4) * 1.055 - 0.055;
  return Math.round(Math.max(0, Math.min(1, s)) * 255);
};

/**
 * Пиксели рендер-таргета -> canvas. По умолчанию строки переворачиваем: в GL строка 0 —
 * нижняя, а для экранных картинок (вид, маска) canvas должен идти сверху вниз.
 * flipY=false — для UV-атласов: glTF-UV с v=0 смотрят в верхнюю строку PNG, а в атласе
 * v=0 лежит в нижней строке RT, поэтому её и кладём в верхнюю строку canvas.
 */
function readRTToCanvas(rt, { srgb = false, flipY = true } = {}) {
  const w = rt.width;
  const h = rt.height;
  const px = new Uint8Array(w * h * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, w, h, px);

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const context = canvas.getContext('2d');
  const image = context.createImageData(w, h);
  const out = image.data;

  for (let y = 0; y < h; y++) {
    const src = (flipY ? h - 1 - y : y) * w * 4;
    const dst = y * w * 4;
    for (let x = 0; x < w * 4; x += 4) {
      out[dst + x] = srgb ? toSrgb(px[src + x]) : px[src + x];
      out[dst + x + 1] = srgb ? toSrgb(px[src + x + 1]) : px[src + x + 1];
      out[dst + x + 2] = srgb ? toSrgb(px[src + x + 2]) : px[src + x + 2];
      out[dst + x + 3] = 255;
    }
  }

  context.putImageData(image, 0, 0);
  return canvas;
}

const normalMaterial = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });

/**
 * Три карты текущего вида: цвет (то, что видно), относительная глубина, нормали.
 * Всё в разрешении захвата (studio.captureRes), кратном 8 — так латенту SDXL удобно.
 */
export function captureView() {
  const capture = refreshCaptureDepth();

  const bounds = viewDepthBounds();
  depthMaterial.uniforms.uMin.value = bounds.min;
  depthMaterial.uniforms.uMax.value = bounds.max;
  renderSceneTo(dataRT, depthMaterial);
  const depth = readRTToCanvas(dataRT);

  renderSceneTo(dataRT, normalMaterial);
  const normal = readRTToCanvas(dataRT);

  return {
    color: readRTToCanvas(capture, { srgb: true }),
    depth,
    normal,
    width: capture.width,
    height: capture.height
  };
}

/** Маска из атласа обратно на экран текущего вида — то, что уйдёт в ComfyUI. */
export function captureScreenMask() {
  ensureCapture();
  bakePass(dataRT, { source: maskRT().texture, fromScreen: false, occlude: true, toScreen: true });
  return readRTToCanvas(dataRT);
}

/**
 * Экранная маска для наложения результата: та же проекция maskRT, но с
 * морфологическим закрытием (max-фильтр радиуса radius). В UV-атласе у многих
 * моделей тысячи мелких островов (4×4 px), и projection маски даёт тонкие
 * «царапины» по швам; они закрываются, а край маски слегка расширяется.
 * Возвращает DataTexture для шейдера (строки снизу вверх, как экран в GL).
 */
function closedScreenMaskTexture(radius) {
  ensureCapture();
  bakePass(dataRT, { source: maskRT().texture, fromScreen: false, occlude: true, toScreen: true });
  const w = dataRT.width;
  const h = dataRT.height;
  const px = new Uint8Array(w * h * 4);
  renderer.readRenderTargetPixels(dataRT, 0, 0, w, h, px);
  const src = new Uint8Array(w * h);
  for (let i = 0; i < src.length; i++) src[i] = px[i * 4];

  const r = Math.max(1, Math.round(radius));
  const tmp = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let m = 0;
      const from = Math.max(0, x - r);
      const to = Math.min(w - 1, x + r);
      for (let xx = from; xx <= to; xx++) {
        const v = src[row + xx];
        if (v > m) m = v;
      }
      tmp[row + x] = m;
    }
  }
  const closed = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const from = Math.max(0, y - r);
    const to = Math.min(h - 1, y + r);
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let m = 0;
      for (let yy = from; yy <= to; yy++) {
        const v = tmp[yy * w + x];
        if (v > m) m = v;
      }
      closed[row + x] = m;
    }
  }

  const data = new Uint8Array(w * h * 4);
  for (let i = 0; i < closed.length; i++) {
    const v = closed[i];
    const o = i * 4;
    data[o] = v;
    data[o + 1] = v;
    data[o + 2] = v;
    data[o + 3] = 255;
  }
  const texture = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.colorSpace = THREE.NoColorSpace;
  texture.flipY = false;
  texture.needsUpdate = true;
  return texture;
}

export function capturePose() {
  return rememberPose();
}

// --------------------------------------------------------------------- роспись

let paintCanvas = null;
let paintContext = null;
let paintTexture = null;
let brushRing = null;
let brushSprite = null;
let brushSpriteKey = '';
let paintMode = false;
let brushErase = false;
let strokeActive = false;
let strokeErase = false;
let lastPoint = null;
let maskStrokes = 0;

function notifyMaskChange() {
  if (typeof maskListener === 'function') {
    try {
      maskListener();
    } catch (error) {
      console.error('mask listener failed', error);
    }
  }
}

/** Подписка на изменение маски (мазок, ластик, очистка) — для кнопок панели ретуши. */
export function setMaskListener(listener) {
  maskListener = typeof listener === 'function' ? listener : null;
}

export function setBrushErase(flag) {
  brushErase = !!flag;
  if (brushRing) brushRing.classList.toggle('erase', brushErase);
}

export function setBrushSize(px) {
  const value = Number(px);
  studio.brushSize = Math.max(4, Math.min(400, Number.isFinite(value) ? value : 64));
}

export function setBrushHardness(value) {
  const number = Number(value);
  if (Number.isFinite(number)) studio.brushHardness = Math.max(0.02, Math.min(0.98, number));
}

function ensurePaintDom() {
  if (paintCanvas) return;

  const stage = refs.stage();

  paintCanvas = document.createElement('canvas');
  paintCanvas.id = 'paint-canvas';
  stage.append(paintCanvas);

  brushRing = document.createElement('div');
  brushRing.id = 'brush-ring';
  brushRing.classList.add('hidden');
  stage.append(brushRing);

  paintTexture = new THREE.CanvasTexture(paintCanvas);
  paintTexture.colorSpace = THREE.NoColorSpace;
  paintTexture.minFilter = THREE.LinearFilter;
  paintTexture.magFilter = THREE.LinearFilter;

  resizePaintCanvas();
  wirePainting();
}

function resizePaintCanvas() {
  if (!paintCanvas) return;
  const stage = refs.stage();
  paintCanvas.width = Math.max(stage.clientWidth, 1);
  paintCanvas.height = Math.max(stage.clientHeight, 1);
  paintContext = null;
}

export function resizeStudio() {
  resizePaintCanvas();
}

function context2d() {
  if (!paintContext) paintContext = paintCanvas.getContext('2d');
  return paintContext;
}

function clearPaintCanvas() {
  if (!paintCanvas) return;
  context2d().clearRect(0, 0, paintCanvas.width, paintCanvas.height);
}

/** Кисть как готовый спрайт: радиальный градиент, середину задаёт жёсткость. */
function brushSpriteFor(radius, hardness) {
  const key = `${Math.round(radius)}:${hardness}`;
  if (brushSprite && brushSpriteKey === key) return brushSprite;

  const size = Math.max(2, Math.ceil(radius * 2));
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext('2d');
  const gradient = context.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, radius);
  const core = Math.min(0.98, Math.max(0.02, hardness));
  gradient.addColorStop(0, 'rgba(255,255,255,1)');
  gradient.addColorStop(core, 'rgba(255,255,255,1)');
  gradient.addColorStop(1, 'rgba(255,255,255,0)');
  context.fillStyle = gradient;
  context.fillRect(0, 0, size, size);

  brushSprite = canvas;
  brushSpriteKey = key;
  return brushSprite;
}

function stamp(context, x, y) {
  const sprite = brushSpriteFor(studio.brushSize / 2, studio.brushHardness);
  const half = sprite.width / 2;
  // Экранный холст всегда копит форму мазка; ластик вычитает её из маски при запекании.
  context.globalCompositeOperation = 'source-over';
  context.drawImage(sprite, Math.round(x - half), Math.round(y - half));
}

function paintAlong(from, to) {
  const context = context2d();
  const spacing = Math.max(1, studio.brushSize * 0.15);
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const distance = Math.hypot(dx, dy);
  const steps = Math.max(1, Math.ceil(distance / spacing));

  for (let step = 0; step <= steps; step++) {
    stamp(context, from.x + (dx * step) / steps, from.y + (dy * step) / steps);
  }
}

function localPoint(event) {
  const rect = paintCanvas.getBoundingClientRect();
  return { x: event.clientX - rect.left, y: event.clientY - rect.top };
}

/** ЛКМ без модификаторов — роспись. Alt/Shift+Alt/Ctrl+Alt остались камере. */
function navPressed(event) {
  return event.altKey || event.ctrlKey || event.metaKey;
}

function wirePainting() {
  const canvas = refs.canvas();

  canvas.addEventListener('pointerdown', (event) => {
    if (!paintMode || event.button !== 0 || navPressed(event) || !targets.length) return;
    ensurePaintCanvasSize();
    strokeActive = true;
    strokeErase = brushErase || event.shiftKey;
    lastPoint = localPoint(event);
    stamp(context2d(), lastPoint.x, lastPoint.y);
    event.preventDefault();
  });

  canvas.addEventListener('pointermove', (event) => {
    if (!paintMode) return;
    moveBrushRing(event);
    if (!strokeActive) return;
    const point = localPoint(event);
    paintAlong(lastPoint, point);
    lastPoint = point;
  });

  window.addEventListener('pointerup', () => {
    if (!strokeActive) return;
    strokeActive = false;
    lastPoint = null;
    if (layerEraseMode) bakeLayerEraseStroke();
    else bakePaintToMask(strokeErase);
  });

  window.addEventListener('pointercancel', () => {
    strokeActive = false;
    clearPaintCanvas();
  });
}

function ensurePaintCanvasSize() {
  if (!paintCanvas) return;
  const stage = refs.stage();
  if (paintCanvas.width !== Math.max(stage.clientWidth, 1) || paintCanvas.height !== Math.max(stage.clientHeight, 1)) {
    resizePaintCanvas();
  }
}

function moveBrushRing(event) {
  const radius = studio.brushSize / 2;
  brushRing.classList.toggle('hidden', !paintMode);
  brushRing.style.width = `${radius * 2}px`;
  brushRing.style.height = `${radius * 2}px`;
  const rect = refs.canvas().getBoundingClientRect();
  brushRing.style.left = `${event.clientX - rect.left - radius}px`;
  brushRing.style.top = `${event.clientY - rect.top - radius}px`;
}

function bakePaintToMask(erase = false) {
  if (!paintCanvas || !maskRT()) return;

  paintTexture.needsUpdate = true;
  bakePass(layerRT, { source: paintTexture, fromScreen: true, occlude: true });
  if (erase) compositeLayer(layerRT, { strength: 1, erase: true });
  else compositeLayer(layerRT, { strength: 1, maxMode: true });

  maskStrokes++;
  clearPaintCanvas();
  notifyMaskChange();
}

function bakeLayerEraseStroke() {
  if (!paintCanvas || !layerRT || !atlasRTs[0]) return false;
  const layer = findRetouchLayer(activeRetouchLayerId);
  if (!layer || !layer.rt || !layer.visible) {
    clearPaintCanvas();
    return false;
  }
  const snapshot = readRT(layer.rt);
  paintTexture.needsUpdate = true;
  // Мазок резинки в экранных координатах -> UV-альфа (только видимые texel'ы).
  bakePass(layerRT, { source: paintTexture, fromScreen: true, occlude: true });
  const scratch = atlasRTs[1 - atlasIndex];
  if (!scratch) {
    clearPaintCanvas();
    return false;
  }
  // Режим 3: цвет слоя не меняем, альфа *= (1 - альфа мазка).
  compositeMaterial.uniforms.uBase.value = layer.rt.texture;
  compositeMaterial.uniforms.uLayer.value = layerRT.texture;
  compositeMaterial.uniforms.uStrength.value = 1;
  compositeMaterial.uniforms.uMaxMode.value = 3;
  quad.material = compositeMaterial;
  renderer.setRenderTarget(scratch);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, false, false);
  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  renderer.render(quad, dummyCamera);
  renderer.autoClear = savedAutoClear;
  renderer.setRenderTarget(null);
  compositeMaterial.uniforms.uBase.value = null;
  copyRT(scratch, layer.rt);
  clearPaintCanvas();
  if (snapshot) pushRetouchHistory({ type: 'erase', layerId: layer.id, snapshot });
  composeDocument();
  notifyRetouchChange();
  return true;
}

export function setPaintMode(on) {
  paintMode = !!on;
  ensurePaintDom();
  if (brushRing) {
    brushRing.classList.toggle('hidden', !paintMode);
    brushRing.classList.toggle('erase', brushErase);
    brushRing.classList.toggle('layer-erase', layerEraseMode);
  }
  refs.stage().classList.toggle('painting', paintMode);
  if (!paintMode) {
    strokeActive = false;
    lastPoint = null;
    clearPaintCanvas();
  }
}

function clearMaskInternal(notify = true) {
  clearPaintCanvas();
  for (const rt of maskRTs) if (rt) clearRT(rt);
  maskIndex = 0;
  maskStrokes = 0;
  strokeActive = false;
  lastPoint = null;
  if (notify) notifyMaskChange();
}

export function clearMask() {
  clearMaskInternal(true);
}

export function hasMask() {
  return maskStrokes > 0;
}

// --------------------------------------------------------------- запекание

/** Текущие текстуры модели в атлас (uv-проход, без проверки видимости). */
export function bakeModelTextures() {
  if (!targets.length) throw new Error('No meshes with UVs to bake');
  bakePass(layerRT, { perMaterial: true, fromScreen: false, occlude: false });
  compositeLayer(layerRT, { strength: 1 });
  return { meshes: targets.length, uvless: uvlessMeshes };
}

/**
 * Полная карта покрытия UV (все треугольники, без проверки видимости):
 * 1 = texel принадлежит UV-острову, 0 = padding. Статична для модели и
 * используется, чтобы при раздувании правки никогда не задевать чужие
 * (в том числе скрытые) UV-острова: иначе правка «просвечивает» с другой стороны.
 */
function buildUvCoverage() {
  if (!uvCoverageRT) return;
  bakePass(uvCoverageRT, { color: new THREE.Color(1, 1, 1), fromScreen: false, occlude: false });
  uvCoverageBuilt = true;
}

/**
 * Картинка из ComfyUI (dataUrl) -> атлас текущего вида.
 * useMask — запекать только там, где нарисована маска; strength — насколько сильно.
 */
export async function bakeGeneratedImage(dataUrl, {
  strength = 1, useMask = false, pose = null, maskTex = null, asLayer = false, layerName = ''
} = {}) {
  if (asLayer && (!retouchActive || !baseRT)) throw new Error('Retouch mode is not active');
  if (asLayer && retouchLayers.length >= maxRetouchLayersForSize(atlasRT().width)) {
    throw new Error(`Layer limit reached (${maxRetouchLayersForSize(atlasRT().width)}) for the ${atlasRT().width}×${atlasRT().width} atlas — delete a layer or reduce the resolution`);
  }
  restorePose(pose);

  const image = new Image();
  image.src = dataUrl;
  await image.decode();
  const width = image.naturalWidth;
  const height = image.naturalHeight;

  const source = document.createElement('canvas');
  source.width = width;
  source.height = height;
  const context = source.getContext('2d');
  context.drawImage(image, 0, 0);
  const pixels = context.getImageData(0, 0, width, height);

  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const srcRow = (height - 1 - y) * width * 4; // строка 0 PNG'а -> верх, то есть uv.y = 1
    data.set(pixels.data.subarray(srcRow, srcRow + width * 4), y * width * 4);
  }

  const texture = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.colorSpace = THREE.NoColorSpace;
  texture.needsUpdate = true;

  // Для наложения результата маску слегка «закрываем» (max-фильтр 4 px на
  // 1024-wide захват): дырки-царапины по UV-швам не остаются незакрашенными.
  let applyMask = maskTex || null;
  let tempMask = null;
  if (useMask && !applyMask) {
    ensureCapture();
    const radius = Math.max(2, Math.round(dataRT.width / 256));
    applyMask = closedScreenMaskTexture(radius);
    tempMask = applyMask;
  }
  bakePass(layerRT, {
    source: texture,
    fromScreen: true,
    occlude: true,
    maskTex: applyMask
  });
  if (tempMask) {
    bakeMaterial.uniforms.uMaskTex.value = null;
    tempMask.dispose();
  }
  // Заполняем padding вокруг UV-островов (16 px на 2048, 32 px на 4096): без
  // этого на швах сквозь новую текстуру просвечивает старая (UV-острова у
  // не-wrapped текстур бывают мелкими, а padding — широким). Видимая карта
  // покрытия защищает лишь видимые неотредактированные участки.
  const fill = Math.max(12, Math.round(atlasRT().width / 128));
  const projected = useMask ? dilateLayer(layerRT, fill) : layerRT;

  let layerInfo = null;
  if (asLayer && retouchActive && baseRT) {
    if (retouchLayers.length >= maxRetouchLayersForSize(atlasRT().width)) {
      texture.dispose();
      throw new Error(`Layer limit reached (${maxRetouchLayersForSize(atlasRT().width)}) at this resolution`);
    }
    const rt = makeRT(atlasRT().width);
    copyRT(projected, rt);
    layerSeq += 1;
    const label = String(layerName || '').trim().replace(/\s+/g, ' ').slice(0, 34);
    const layer = {
      id: `layer-${layerSeq}`,
      name: `Layer ${layerSeq}${label ? `: ${label}` : ''}`,
      rt,
      visible: true,
      opacity: 1,
    };
    retouchLayers.push(layer);
    activeRetouchLayerId = layer.id;
    layerEraseMode = false;
    syncLayerEraserRing();
    pushRetouchHistory({ type: 'add', layerId: layer.id });
    composeDocument();
    notifyRetouchChange();
    layerInfo = publicRetouchLayer(layer);
  } else {
    compositeLayer(projected, { strength });
  }

  texture.dispose();
  return { width, height, ...(layerInfo ? { layer: layerInfo, layersCount: retouchLayers.length } : {}) };
}

/** Проверка: атлас и маска не пустые (по пикселям атласа). */
export function atlasCoverage() {
  const size = atlasRT().width;
  const px = new Uint8Array(size * size * 4);
  renderer.readRenderTargetPixels(atlasRT(), 0, 0, size, size, px);
  let painted = 0;
  for (let i = 3; i < px.length; i += 4) {
    if (px[i] > 8) painted++;
  }

  const maskPx = new Uint8Array(size * size * 4);
  renderer.readRenderTargetPixels(maskRT(), 0, 0, size, size, maskPx);
  let mask = 0;
  for (let i = 3; i < maskPx.length; i += 4) {
    if (maskPx[i] > 8) mask++;
  }

  return { painted, mask, texels: size * size };
}

export function exportAtlasPng() {
  const size = atlasRT().width;
  // flipY=false: PNG должен лежать в той же системе строк, что и исходный baseColor glTF.
  const canvas = readRTToCanvas(atlasRT(), { srgb: false, flipY: false });
  return { dataUrl: canvas.toDataURL('image/png'), size, coverage: atlasCoverage() };
}

function materialsOf(node) {
  return Array.isArray(node.material) ? node.material : [node.material];
}

function ensureBlankTexture() {
  if (!blankTexture) {
    blankTexture = new THREE.DataTexture(new Uint8Array([0, 0, 0, 0]), 1, 1, THREE.RGBAFormat, THREE.UnsignedByteType);
    blankTexture.minFilter = THREE.NearestFilter;
    blankTexture.magFilter = THREE.NearestFilter;
    blankTexture.colorSpace = THREE.NoColorSpace;
    blankTexture.needsUpdate = true;
  }
  return blankTexture;
}

// ------------------------------------------------------------------ показ атласа
// Атлас (WebGLRenderTarget) хранит sRGB-байты. Материалу three нужна обычная
// текстура с colorSpace=SRGB, чтобы железо само декодировало её в линейное
// пространство. Поэтому после каждого изменения атласа собираем CanvasTexture
// из его пикселей; это надёжнее, чем onBeforeCompile-патч материала (тот мог
// не скомпилироваться заново и давал пересвеченную текстуру).

let atlasDisplayCanvas = null;
let atlasDisplayTexture = null;
let atlasDisplayContext = null;

function disposeAtlasDisplay() {
  if (atlasDisplayTexture) atlasDisplayTexture.dispose();
  atlasDisplayTexture = null;
  atlasDisplayCanvas = null;
  atlasDisplayContext = null;
}

/** Пересобрать sRGB CanvasTexture из текущего пикселя атласа (без переворота строк). */
function refreshAtlasDisplay() {
  const rt = atlasRT();
  if (!rt) return null;
  const w = rt.width;
  const h = rt.height;
  const px = new Uint8Array(w * h * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, w, h, px);

  if (!atlasDisplayCanvas || atlasDisplayCanvas.width !== w || atlasDisplayCanvas.height !== h) {
    disposeAtlasDisplay();
    atlasDisplayCanvas = document.createElement('canvas');
    atlasDisplayCanvas.width = w;
    atlasDisplayCanvas.height = h;
    atlasDisplayContext = atlasDisplayCanvas.getContext('2d');
    atlasDisplayTexture = new THREE.CanvasTexture(atlasDisplayCanvas);
    atlasDisplayTexture.flipY = false; // canvas top row = RT row 0 = glTF-UV v=0
    atlasDisplayTexture.colorSpace = THREE.SRGBColorSpace;
    // Как у исходной glTF-текстуры (sampler LINEAR): без мип-уровней, иначе
    // на швах размывается соседний padding и появляются полосы.
    atlasDisplayTexture.minFilter = THREE.LinearFilter;
    atlasDisplayTexture.magFilter = THREE.LinearFilter;
    atlasDisplayTexture.generateMipmaps = false;
  }

  const image = atlasDisplayContext.createImageData(w, h);
  image.data.set(px);
  for (let i = 3; i < image.data.length; i += 4) image.data[i] = 255; // атлас непрозрачный
  atlasDisplayContext.putImageData(image, 0, 0);
  atlasDisplayTexture.needsUpdate = true;
  return atlasDisplayTexture;
}

/**
 * Залить атлас исходной картинкой (чёрный фон под UV-островами давал бы тёмные
 * швы при фильтрации на краях). Копирует sRGB-байты без цветовых преобразований.
 */
function seedAtlasFromImage(image, size) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext('2d');
  // Для смены разрешения (ретушь) — максимально качественный ресемплинг.
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = 'high';
  context.drawImage(image, 0, 0, size, size);
  const texture = new THREE.CanvasTexture(canvas);
  texture.flipY = false;
  texture.colorSpace = THREE.NoColorSpace; // сырые sRGB-байты, как в атласе
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;
  texture.needsUpdate = true;

  compositeMaterial.uniforms.uBase.value = texture;
  compositeMaterial.uniforms.uLayer.value = ensureBlankTexture();
  compositeMaterial.uniforms.uStrength.value = 0;
  compositeMaterial.uniforms.uMaxMode.value = 0;
  quad.material = compositeMaterial;

  renderer.setRenderTarget(atlasRT());
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, false, false);
  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  renderer.render(quad, dummyCamera);
  renderer.autoClear = savedAutoClear;
  renderer.setRenderTarget(null);

  compositeMaterial.uniforms.uBase.value = null;
  texture.dispose();
}

/** Показать атлас прямо на модели (и вернуть как было). */
function applyAtlasToModel(on) {
  if (on) {
    refreshAtlasDisplay();
    const texture = atlasDisplayTexture;
    savedMaps = new Map();
    for (const node of targets) {
      for (const material of materialsOf(node)) {
        if (!material || !material.isMaterial || savedMaps.has(material)) continue;
        savedMaps.set(material, {
          map: material.map,
          color: material.color ? material.color.clone() : null
        });
        material.map = texture;
        if (material.color) material.color.setRGB(1, 1, 1);
        material.needsUpdate = true;
      }
    }
    return;
  }

  if (savedMaps) {
    for (const [material, saved] of savedMaps) {
      material.map = saved.map;
      if (saved.color && material.color) material.color.copy(saved.color);
      material.needsUpdate = true;
    }
    savedMaps = null;
  }
}

// Атлас пинг-понгует: CanvasTexture остаётся тем же объектом, обновляем её картинку.
function repointAtlas(refresh = true) {
  if (!savedMaps || !refresh) return;
  refreshAtlasDisplay();
}

// ------------------------------------------------------------ слои ретуши

function findRetouchLayer(id) {
  return retouchLayers.find((layer) => layer.id === id) || null;
}

function publicRetouchLayer(layer) {
  return layer ? { id: layer.id, name: layer.name, visible: !!layer.visible, opacity: layer.opacity } : null;
}

function maxRetouchLayersForSize(size) {
  const bytes = Math.max(1, size * size * 4);
  return Math.max(1, Math.min(8, Math.floor(retouchLayerBudget / bytes)));
}

export function maxRetouchLayers() {
  return maxRetouchLayersForSize(atlasRT()?.width || studio.atlasSize || 2048);
}

export function setRetouchLayerBudgetMB(value) {
  const mb = Number(value);
  if (![256, 512, 768, 1024, 1536, 2048].includes(mb)) return false;
  const next = mb * 1024 * 1024;
  if (next === retouchLayerBudget) return true;
  retouchLayerBudget = next;
  notifyRetouchChange();
  return true;
}

function notifyRetouchChange() {
  if (typeof retouchChangeListener !== 'function') return;
  try {
    retouchChangeListener();
  } catch (error) {
    console.error('retouch change listener failed', error);
  }
}

export function setRetouchChangeListener(listener) {
  retouchChangeListener = typeof listener === 'function' ? listener : null;
}

function syncLayerEraserRing() {
  if (brushRing) brushRing.classList.toggle('layer-erase', layerEraseMode);
}

function disposeRetouchLayers() {
  for (const layer of retouchLayers) {
    if (layer.rt) layer.rt.dispose();
    layer.rt = null;
  }
  retouchLayers.length = 0;
  activeRetouchLayerId = null;
  layerSeq = 0;
  layerEraseMode = false;
  syncLayerEraserRing();
}

function dropRetouchHistoryEntry(entry) {
  if (!entry) return;
  if (entry.type === 'delete' && entry.layer) {
    if (entry.layer.rt) entry.layer.rt.dispose();
    entry.layer.rt = null;
    entry.layer = null;
  }
  if (entry.type === 'erase') entry.snapshot = null;
  if (entry.type === 'merge') {
    for (const layer of [entry.below, entry.above]) {
      if (layer?.rt) layer.rt.dispose();
      if (layer) layer.rt = null;
    }
    entry.below = entry.above = null;
  }
  if (entry.type === 'merge-base') {
    entry.baseRT?.dispose();
    if (entry.layer?.rt) entry.layer.rt.dispose();
    if (entry.layer) entry.layer.rt = null;
    entry.baseRT = null;
    entry.layer = null;
  }
}

function clearRetouchHistory() {
  for (const entry of retouchHistory) dropRetouchHistoryEntry(entry);
  retouchHistory = [];
}

function pushRetouchHistory(entry) {
  retouchHistory.push(entry);
  while (retouchHistory.length > 24) dropRetouchHistoryEntry(retouchHistory.shift());
  const renderTargetBytes = (item) => {
    const targets = item.type === 'delete' ? [item.layer?.rt]
      : item.type === 'merge' ? [item.below?.rt, item.above?.rt]
        : item.type === 'merge-base' ? [item.baseRT, item.layer?.rt] : [];
    return targets.reduce((sum, rt) => sum + (rt ? rt.width * rt.height * 4 : 0), 0);
  };
  let rtBytes = retouchHistory.reduce((sum, item) => sum + renderTargetBytes(item), 0);
  while (rtBytes > RETOUCH_HISTORY_RT_BUDGET) {
    const index = retouchHistory.findIndex((item) => renderTargetBytes(item) > 0);
    if (index < 0) break;
    for (const expired of retouchHistory.splice(0, index + 1)) {
      rtBytes -= renderTargetBytes(expired);
      dropRetouchHistoryEntry(expired);
    }
  }
  let bytes = 0;
  for (const item of retouchHistory) {
    if (item.type === 'erase' && item.snapshot) bytes += item.snapshot.byteLength;
  }
  while (bytes > RETOUCH_HISTORY_SNAPSHOT_BUDGET) {
    const index = retouchHistory.findIndex((item) => item.type === 'erase' && item.snapshot);
    if (index < 0) break;
    const [removed] = retouchHistory.splice(index, 1);
    bytes -= removed.snapshot?.byteLength || 0;
    removed.snapshot = null;
  }
}

export function getRetouchLayers() {
  return retouchLayers.map(publicRetouchLayer);
}

export function getActiveRetouchLayerId() {
  return activeRetouchLayerId;
}

export function retouchLayerCount() {
  return retouchLayers.length;
}

export function hasRetouchBaseChanges() {
  return baseModified;
}

export function retouchHistoryCount() {
  return retouchHistory.length;
}

export function isLayerEraserMode() {
  return layerEraseMode;
}

export function setLayerEraserMode(on) {
  if (on) {
    const layer = findRetouchLayer(activeRetouchLayerId);
    if (!layer || !layer.visible) {
      layerEraseMode = false;
      syncLayerEraserRing();
      return false;
    }
    layerEraseMode = true;
  } else {
    layerEraseMode = false;
  }
  syncLayerEraserRing();
  return layerEraseMode;
}

export function setActiveRetouchLayer(id) {
  const layer = findRetouchLayer(id);
  if (!layer) return false;
  activeRetouchLayerId = id;
  if (layerEraseMode && !layer.visible) {
    layerEraseMode = false;
    syncLayerEraserRing();
  }
  notifyRetouchChange();
  return true;
}

/** Пересобрать видимый baseColor-атлас: основа + видимые слои по порядку. */
function composeDocument() {
  if (!baseRT || !atlasRTs[0]) return;
  copyRT(baseRT, atlasRTs[0]);
  atlasIndex = 0;
  for (const layer of retouchLayers) {
    if (!layer.rt || !layer.visible || !(layer.opacity > 0.001)) continue;
    compositeLayer(layer.rt, { strength: layer.opacity, refresh: false });
  }
  refreshAtlasDisplay();
}

export function setRetouchLayerVisible(id, visible) {
  const layer = findRetouchLayer(id);
  if (!layer) return false;
  layer.visible = !!visible;
  if (!layer.visible && activeRetouchLayerId === id) {
    layerEraseMode = false;
    syncLayerEraserRing();
  }
  composeDocument();
  notifyRetouchChange();
  return true;
}

export function setRetouchLayerOpacity(id, opacity) {
  const layer = findRetouchLayer(id);
  if (!layer) return false;
  const value = Number(opacity);
  if (!Number.isFinite(value)) return false;
  layer.opacity = Math.max(0, Math.min(1, Math.round(value * 100) / 100));
  composeDocument();
  notifyRetouchChange();
  return true;
}

export function deleteRetouchLayer(id) {
  const index = retouchLayers.findIndex((layer) => layer.id === id);
  if (index < 0) return false;
  const [layer] = retouchLayers.splice(index, 1);
  pushRetouchHistory({ type: 'delete', layer, index });
  if (activeRetouchLayerId === id) {
    activeRetouchLayerId = retouchLayers.length ? retouchLayers[retouchLayers.length - 1].id : null;
    layerEraseMode = false;
    syncLayerEraserRing();
  }
  composeDocument();
  notifyRetouchChange();
  return true;
}

export function mergeRetouchLayerDown(id) {
  const index = retouchLayers.findIndex((layer) => layer.id === id);
  if (index < 0 || !baseRT) return false;
  const above = retouchLayers[index];
  if (index === 0) {
    const baseModifiedBefore = baseModified;
    const mergedBase = makeRT(studio.atlasSize);
    try {
      if (above.visible && above.opacity > 0) renderCompositeTo(baseRT, above.rt, mergedBase, above.opacity);
      else copyRT(baseRT, mergedBase);
    } catch (error) {
      mergedBase.dispose();
      throw error;
    }
    const oldBase = baseRT;
    baseRT = mergedBase;
    baseModified = baseModified || (above.visible && above.opacity > 0);
    retouchLayers.splice(index, 1);
    pushRetouchHistory({ type: 'merge-base', layer: above, index, baseRT: oldBase, baseModifiedBefore });
    activeRetouchLayerId = null;
  } else {
    const below = retouchLayers[index - 1];
    const mergedRT = makeRT(studio.atlasSize);
    try {
      renderMergedLayers(below, above, mergedRT);
    } catch (error) {
      mergedRT.dispose();
      throw error;
    }
    const merged = {
      id: below.id,
      name: below.name,
      visible: below.visible || above.visible,
      opacity: 1,
      rt: mergedRT
    };
    retouchLayers.splice(index - 1, 2, merged);
    pushRetouchHistory({ type: 'merge', below, above, index: index - 1 });
    activeRetouchLayerId = merged.id;
  }
  layerEraseMode = false;
  syncLayerEraserRing();
  composeDocument();
  notifyRetouchChange();
  return true;
}

export function moveRetouchLayer(id, delta) {
  const index = retouchLayers.findIndex((layer) => layer.id === id);
  const target = index + Math.sign(Number(delta) || 0);
  if (index < 0 || target < 0 || target >= retouchLayers.length || target === index) return false;
  const [layer] = retouchLayers.splice(index, 1);
  retouchLayers.splice(target, 0, layer);
  composeDocument();
  notifyRetouchChange();
  return true;
}

function readRT(rt) {
  if (!rt) return null;
  const px = new Uint8Array(rt.width * rt.height * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, rt.width, rt.height, px);
  return px;
}

function restoreRTFromSnapshot(rt, snapshot) {
  if (!rt || !snapshot || snapshot.length !== rt.width * rt.height * 4) return false;
  const texture = new THREE.DataTexture(new Uint8Array(snapshot), rt.width, rt.height, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.minFilter = THREE.NearestFilter;
  texture.magFilter = THREE.NearestFilter;
  texture.colorSpace = THREE.NoColorSpace;
  texture.flipY = false;
  texture.needsUpdate = true;

  compositeMaterial.uniforms.uBase.value = texture;
  compositeMaterial.uniforms.uLayer.value = ensureBlankTexture();
  compositeMaterial.uniforms.uStrength.value = 0;
  compositeMaterial.uniforms.uMaxMode.value = 0;
  quad.material = compositeMaterial;
  renderer.setRenderTarget(rt);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, false, false);
  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  renderer.render(quad, dummyCamera);
  renderer.autoClear = savedAutoClear;
  renderer.setRenderTarget(null);
  compositeMaterial.uniforms.uBase.value = null;
  texture.dispose();
  return true;
}

export function undoRetouchAction() {
  const entry = retouchHistory.pop();
  if (!entry) return null;

  if (entry.type === 'erase') {
    const layer = findRetouchLayer(entry.layerId);
    const snapshot = entry.snapshot;
    entry.snapshot = null;
    if (!layer || !layer.rt || !snapshot) return { action: 'erase', layerId: entry.layerId, skipped: true };
    const restored = restoreRTFromSnapshot(layer.rt, snapshot);
    if (!restored) return { action: 'erase', layerId: entry.layerId, skipped: true };
    composeDocument();
    notifyRetouchChange();
    return { action: 'erase', layerId: layer.id, name: layer.name, skipped: false };
  }

  if (entry.type === 'add') {
    const index = retouchLayers.findIndex((layer) => layer.id === entry.layerId);
    if (index < 0) return { action: 'add', layerId: entry.layerId, skipped: true };
    const [layer] = retouchLayers.splice(index, 1);
    if (layer.rt) layer.rt.dispose();
    layer.rt = null;
    if (activeRetouchLayerId === layer.id) {
      activeRetouchLayerId = retouchLayers.length ? retouchLayers[retouchLayers.length - 1].id : null;
      const next = findRetouchLayer(activeRetouchLayerId);
      if (!next || !next.visible) {
        layerEraseMode = false;
        syncLayerEraserRing();
      }
    }
    composeDocument();
    notifyRetouchChange();
    return { action: 'add', layerId: layer.id, name: layer.name, skipped: false };
  }

  if (entry.type === 'delete') {
    const layer = entry.layer;
    if (!layer) return { action: 'delete', skipped: true };
    const index = Math.max(0, Math.min(retouchLayers.length, Number(entry.index) || 0));
    retouchLayers.splice(index, 0, layer);
    activeRetouchLayerId = layer.id;
    if (!layer.visible) {
      layerEraseMode = false;
      syncLayerEraserRing();
    }
    composeDocument();
    notifyRetouchChange();
    return { action: 'delete', layerId: layer.id, name: layer.name, skipped: false };
  }

  if (entry.type === 'merge') {
    const mergedIndex = retouchLayers.findIndex((layer) => layer.id === entry.below?.id);
    if (mergedIndex < 0 || !entry.below || !entry.above) return { action: 'merge', skipped: true };
    const [merged] = retouchLayers.splice(mergedIndex, 1, entry.below, entry.above);
    if (merged?.rt) merged.rt.dispose();
    activeRetouchLayerId = entry.above.id;
    layerEraseMode = false;
    syncLayerEraserRing();
    composeDocument();
    notifyRetouchChange();
    return { action: 'merge', name: entry.above.name, skipped: false };
  }

  if (entry.type === 'merge-base') {
    if (!entry.layer || !entry.baseRT) return { action: 'merge', skipped: true };
    const mergedBase = baseRT;
    baseRT = entry.baseRT;
    entry.baseRT = null;
    baseModified = !!entry.baseModifiedBefore;
    mergedBase?.dispose();
    retouchLayers.splice(Math.max(0, Math.min(retouchLayers.length, entry.index)), 0, entry.layer);
    activeRetouchLayerId = entry.layer.id;
    layerEraseMode = false;
    syncLayerEraserRing();
    composeDocument();
    notifyRetouchChange();
    return { action: 'merge', name: entry.layer.name, skipped: false };
  }

  return null;
}

export function setShowAtlas(on) {
  applyAtlasToModel(!!on);
  studio.showAtlas = !!on;
}

// --------------------------------------------------- локальная ретушь (Qwen)

function imageSize(image) {
  const w = Number(image?.width ?? image?.naturalWidth ?? image?.videoWidth ?? 0);
  const h = Number(image?.height ?? image?.naturalHeight ?? image?.videoHeight ?? 0);
  return { w, h };
}

/**
 * Подготовить UV-атлас для ретуши: запечь текущую baseColor-текстуру модели в
 * один атлас и показать его на модели. Поддерживается GLB с одной baseColor-картинкой
 * (как результат UltraTex); несколько разных текстур — неоднозначный экспорт.
 */
export function initRetouch() {
  if (retouchActive) {
    return { ok: true, atlasSize: studio.atlasSize, ...retouchInfo };
  }
  if (!refs?.model()) {
    retouchInfo = { ok: false, reason: 'no-model' };
    return { ...retouchInfo };
  }
  if (!targets.length) {
    retouchInfo = { ok: false, reason: 'no-uv' };
    return { ...retouchInfo };
  }

  const images = new Map(); // image -> первая текстура (для материала/канала)
  for (const node of targets) {
    for (const material of materialsOf(node)) {
      const map = material?.isMaterial ? material.map : null;
      const image = map?.image;
      if (!map || !image) continue;
      const { w, h } = imageSize(image);
      if (w > 0 && h > 0 && !images.has(image)) images.set(image, map);
    }
  }
  if (images.size === 0) {
    retouchInfo = { ok: false, reason: 'no-texture' };
    return { ...retouchInfo };
  }
  if (images.size > 1) {
    retouchInfo = { ok: false, reason: 'multi-texture', count: images.size };
    return { ...retouchInfo };
  }

  const [image, sampleMap] = [...images.entries()][0];
  const { w, h } = imageSize(image);
  const maxAtlas = maxAtlasSize();
  let size = 1024;
  while (size < Math.max(w, h) && size < maxAtlas) size *= 2;
  if (size > maxAtlas) size = maxAtlas;

  // ensureAtlas() сам вернёт на модель исходные материалы, если атлас показывался.
  ensureAtlas(size);
  for (const rt of [atlasRTs[0], atlasRTs[1], maskRTs[0], maskRTs[1]]) if (rt) clearRT(rt);
  atlasIndex = 0;
  maskIndex = 0;

  // Под UV-островами сохраняем исходную картинку: тогда швы не темнеют от
  // фильтрации по чёрному фону, а экспорт PNG совпадает с исходником вне правок.
  seedAtlasFromImage(image, size);

  // Роспись/ретушь опираются на UV-проекцию с проверкой видимости по z-буферу,
  // поэтому запекаем именно в UV-проекции (fromScreen: false, без occlusion).
  const baked = bakeModelTextures();
  buildUvCoverage();
  // Основа = исходная (запечённая в UV) текстура; правки лягут отдельными слоями поверх.
  if (!baseRT) baseRT = makeRT(size);
  disposeRetouchLayers();
  clearRetouchHistory();
  layerSeq = 0;
  baseModified = false;
  copyRT(atlasRT(), baseRT);
  studio.showAtlas = true;
  applyAtlasToModel(true);

  retouchActive = true;
  retouchInfo = {
    ok: true,
    reason: null,
    atlasSize: size,
    sourceWidth: w,
    sourceHeight: h,
    meshes: baked.meshes,
  };
  return { ok: true, ...retouchInfo };
}

export function retouchState() {
  return { active: retouchActive, atlasSize: studio.atlasSize, ...retouchInfo };
}

/** Максимальное разрешение рабочего атласа: до 8192, если GPU/WebGL позволяет. */
export function maxAtlasSize() {
  const cap = Number(renderer?.capabilities?.maxTextureSize) || 4096;
  return Math.max(1024, Math.min(8192, cap));
}

/**
 * Сменить разрешение рабочего baseColor-атласа в режиме ретуши.
 * Текущий атлас (включая уже применённые правки) ресемплируется в size×size,
 * UV-покрытие пересчитывается, маска очищается; отмена/история в UI сбрасываются.
 */
export function resizeRetouchAtlas(size) {
  const target = Number(size);
  if (!retouchActive || !atlasRT()) return false;
  if (!Number.isFinite(target) || target < 1024 || target > maxAtlasSize()) return false;
  if ((target & (target - 1)) !== 0) return false; // только степени двойки
  if (atlasRT().width === target) return false; // уже в этом разрешении — не сбрасываем слои/историю

  const source = readRTToCanvas(atlasRT(), { srgb: false, flipY: false });
  // ensureAtlas() не должен сам переприменять пустой атлас к модели.
  applyAtlasToModel(false);
  studio.showAtlas = false;
  ensureAtlas(target);
  seedAtlasFromImage(source, target);
  buildUvCoverage();
  if (!baseRT) baseRT = makeRT(target);
  copyRT(atlasRT(), baseRT);
  studio.showAtlas = true;
  applyAtlasToModel(true);
  clearMaskInternal(false);
  retouchInfo = { ...retouchInfo, ok: true, atlasSize: target };
  return true;
}

/** Снимок текущего атласа (пиксели RGBA8, строки снизу вверх как в GL). */
export function snapshotAtlas() {
  const rt = atlasRT();
  if (!rt) return null;
  const px = new Uint8Array(rt.width * rt.height * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, rt.width, rt.height, px);
  return px;
}

/** Вернуть атлас из снимка snapshotAtlas() без результирующего PNG и без замены буферов. */
export function restoreAtlas(snapshot) {
  const rt = atlasRT();
  if (!rt || !snapshot) return false;
  const w = rt.width;
  const h = rt.height;
  if (snapshot.length !== w * h * 4) return false;
  const texture = new THREE.DataTexture(new Uint8Array(snapshot), w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.minFilter = THREE.NearestFilter;
  texture.magFilter = THREE.NearestFilter;
  texture.colorSpace = THREE.NoColorSpace;
  texture.flipY = false;
  texture.needsUpdate = true;

  compositeMaterial.uniforms.uBase.value = texture;
  compositeMaterial.uniforms.uLayer.value = ensureBlankTexture();
  compositeMaterial.uniforms.uStrength.value = 0;
  compositeMaterial.uniforms.uMaxMode.value = 0;
  quad.material = compositeMaterial;

  renderer.setRenderTarget(rt);
  renderer.setClearColor(0x000000, 0);
  renderer.clear(true, false, false);
  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;
  renderer.render(quad, dummyCamera);
  renderer.autoClear = savedAutoClear;
  renderer.setRenderTarget(null);

  compositeMaterial.uniforms.uBase.value = null;
  texture.dispose();
  repointAtlas(); // пересобрать CanvasTexture, если атлас показан на модели
  return true;
}

/**
 * Отрисовать модель в captureRT без освещения, только цвет baseColor (albedo).
 * Так в Qwen уходит текстура, а не засвеченный студийным светом вид: иначе
 * блики и свет вьюпорта впечатываются в baseColor и модель пересвечивается.
 */
function renderFlatAlbedoTo(rt) {
  const sceneRef = refs.scene();
  const grid = refs.grid();
  const model = refs.model();
  if (!sceneRef || !model) return;
  const savedGrid = grid ? grid.visible : false;
  if (grid) grid.visible = false;

  const saved = [];
  const created = [];
  const cache = new Map();
  const convert = (material) => {
    if (!material || !material.isMaterial) return material;
    if (cache.has(material)) return cache.get(material);
    const basic = new THREE.MeshBasicMaterial({
      map: material.map || null,
      color: material.color ? material.color.clone() : new THREE.Color(1, 1, 1),
      vertexColors: !!material.vertexColors,
      side: THREE.DoubleSide,
      toneMapped: false
    });
    cache.set(material, basic);
    created.push(basic);
    return basic;
  };

  model.traverse((node) => {
    if (!node.isMesh || !node.geometry) return;
    const original = node.material;
    saved.push([node, original]);
    node.material = Array.isArray(original) ? original.map(convert) : convert(original);
  });

  const savedAutoClear = renderer.autoClear;
  renderer.setRenderTarget(rt);
  renderer.setClearColor(0x000000, 0);
  renderer.autoClear = false;
  renderer.clear(true, true, true);
  renderer.render(sceneRef, refs.camera());
  renderer.setRenderTarget(null);
  renderer.autoClear = savedAutoClear;

  for (const [node, material] of saved) node.material = material;
  for (const material of created) material.dispose();
  if (grid) grid.visible = savedGrid;
}

/**
 * Вид и экранная маска для Qwen: цвет текущего вида (sRGB PNG) и белая маска
 * (только видимые с этой камеры места). Возвращает dataURL'ы и позу камеры.
 * Вид для Qwen — плоский albedo без освещения вьюпорта.
 */
export function captureRetouchInput({ depthNearScale = 1, depthFarScale = 1, includeDepth = true } = {}) {
  if (!targets.length || !maskRT()) return { ok: false, error: 'No model with UVs available for retouching' };
  if (maskStrokes === 0) return { ok: false, error: 'Paint an area on the model first' };

  const capture = ensureCapture();
  renderFlatAlbedoTo(capture);
  const view = readRTToCanvas(capture, { srgb: true });
  const mask = captureScreenMask();
  const w = mask.width;
  const h = mask.height;

  const data = mask.getContext('2d').getImageData(0, 0, w, h).data;
  let count = 0;
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < h; y++) {
    const row = y * w * 4;
    for (let x = 0; x < w; x++) {
      if (data[row + x * 4] > 24) {
        count++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (count === 0) {
    return { ok: false, error: 'No mask on the visible side — rotate the model or paint the mask again' };
  }
  const pose = rememberPose();
  const depthDataUrl = includeDepth
    ? captureRetouchDepth(capture.width, capture.height, { depthNearScale, depthFarScale })
    : null;
  return {
    ok: true,
    viewDataUrl: view.toDataURL('image/png'),
    maskDataUrl: mask.toDataURL('image/png'),
    depthDataUrl,
    width: w,
    height: h,
    coverage: count / (w * h),
    maskBox: [minX, minY, maxX + 1, maxY + 1],
    pose,
  };
}

export function captureRetouchDepthForView(options = {}) {
  const capture = ensureCapture();
  return captureRetouchDepth(capture.width, capture.height, options);
}

function captureRetouchDepth(width, height, { depthNearScale = 1, depthFarScale = 1 } = {}) {
  const root = refs.model();
  const camera = refs.camera();
  const target = new THREE.WebGLRenderTarget(width, height, {
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    depthBuffer: true
  });
  root.updateMatrixWorld(true);
  camera.updateMatrixWorld(true);
  const sphere = new THREE.Box3().setFromObject(root).getBoundingSphere(new THREE.Sphere());
  const centerViewZ = -sphere.center.clone().applyMatrix4(camera.matrixWorldInverse).z;
  const nearScale = THREE.MathUtils.clamp(Number(depthNearScale) || 1, 0.25, 2);
  const farScale = THREE.MathUtils.clamp(Number(depthFarScale) || 1, 0.25, 3);
  const depthNear = Math.max(camera.near, centerViewZ - sphere.radius * nearScale);
  const depthFar = Math.max(depthNear + 0.001, Math.min(camera.far, centerViewZ + sphere.radius * farScale));
  const depthMaterial = new THREE.ShaderMaterial({
    uniforms: { uDepthNear: { value: depthNear }, uDepthFar: { value: depthFar } },
    vertexShader: `
      uniform float uDepthNear;
      uniform float uDepthFar;
      varying float vLinearDepth;
      void main() {
        vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
        vLinearDepth = clamp((-viewPosition.z - uDepthNear) / (uDepthFar - uDepthNear), 0.0, 1.0);
        gl_Position = projectionMatrix * viewPosition;
      }
    `,
    fragmentShader: `
      varying float vLinearDepth;
      void main() {
        gl_FragColor = vec4(vec3(1.0 - vLinearDepth), 1.0);
      }
    `,
    side: THREE.DoubleSide,
    depthTest: true,
    depthWrite: true,
    toneMapped: false
  });
  const savedMaterials = [];
  const oldTarget = renderer.getRenderTarget();
  const oldClear = renderer.getClearColor(new THREE.Color());
  const oldAlpha = renderer.getClearAlpha();
  try {
    root.traverse((node) => {
      if (node.isMesh) {
        savedMaterials.push([node, node.material]);
        node.material = depthMaterial;
      }
    });
    renderer.setRenderTarget(target);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, true, true);
    renderer.render(root, camera);
    const pixels = new Uint8Array(width * height * 4);
    renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    const image = ctx.createImageData(width, height);
    for (let y = 0; y < height; y++) {
      const src = (height - 1 - y) * width * 4;
      image.data.set(pixels.subarray(src, src + width * 4), y * width * 4);
    }
    ctx.putImageData(image, 0, 0);
    return canvas.toDataURL('image/png');
  } finally {
    for (const [node, material] of savedMaterials) node.material = material;
    renderer.setRenderTarget(oldTarget);
    renderer.setClearColor(oldClear, oldAlpha);
    target.dispose();
    depthMaterial.dispose();
  }
}

/** Применить готовый вид ретуши: результат внутри маски становится новым слоем поверх основы. */
export async function applyRetouchResult(dataUrl, pose, layerName = '') {
  return bakeGeneratedImage(dataUrl, {
    strength: 1, useMask: true, pose, asLayer: true, layerName
  });
}

export function setMaskOverlay(on) {
  studio.maskOverlay = !!on;
}

/** Маска поверх модели во вьюпорте (после основного кадра). */
export function renderMaskOverlay() {
  if (!studio.maskOverlay || maskStrokes === 0 || !targets.length) return;

  overlayMaterial.uniforms.uMask.value = maskRT().texture;
  const savedAutoClear = renderer.autoClear;
  renderer.autoClear = false;

  for (const node of targets) {
    const saved = node.material;
    node.material = overlayMaterial;
    renderer.render(node, refs.camera());
    node.material = saved;
  }

  renderer.autoClear = savedAutoClear;
}

export function resetWork() {
  // Сначала вернуть материалы (у старой модели они уже могли быть удалены),
  // затем очистить буферы и сбросить состояние ретуши.
  applyAtlasToModel(false);
  disposeAtlasDisplay();
  disposeRetouchLayers();
  clearRetouchHistory();
  layerSeq = 0;
  studio.showAtlas = false;
  retouchActive = false;
  retouchInfo = { ok: false, reason: 'no-model' };
  uvCoverageBuilt = false;
  for (const rt of [atlasRTs[0], atlasRTs[1], maskRTs[0], maskRTs[1], uvCoverageRT, baseRT]) if (rt) clearRT(rt);
  clearMaskInternal(false);
  refreshTargets();
}

/** Настройки: с патчем меняет (atlasSize пересоздаёт буферы), без него — что сейчас есть. */
export function studioState(patch) {
  if (patch) {
    Object.assign(studio, patch);
    if (patch.atlasSize) ensureAtlas(patch.atlasSize);
    if (patch.captureRes) {
      if (captureRT) captureRT.dispose();
      if (dataRT) dataRT.dispose();
      captureRT = null;
      dataRT = null;
    }
  }
  return {
    studio,
    targets: targets.length,
    uvless: uvlessMeshes,
    atlasSize: studio.atlasSize,
    strokes: maskStrokes,
    retouchActive,
    retouchInfo,
    showAtlas: studio.showAtlas,
    paintMode,
  };
}

function uvCoverageStats() {
  if (!uvCoverageRT) return null;
  const w = uvCoverageRT.width;
  const h = uvCoverageRT.height;
  const px = new Uint8Array(w * h * 4);
  renderer.readRenderTargetPixels(uvCoverageRT, 0, 0, w, h, px);
  let white = 0;
  for (let i = 0; i < px.length; i += 4) if (px[i] > 128) white++;
  return { built: uvCoverageBuilt, frac: white / (w * h), white, size: w };
}

export const studioInternals = {
  bakePass,
  compositeLayer,
  uvCoverageStats,
  captureView,
  captureScreenMask,
  readRTToCanvas,
  atlasRT,
  maskRT,
  layerRT: () => layerRT,
  captureRT: () => captureRT,
  dataRT: () => dataRT,
  targets: () => targets,
  brushSpriteFor
};
