import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export const MODE = {
  NONE: 'none',
  ROTATE: 'rotate',
  PAN: 'pan',
  ZOOM: 'zoom'
};

const TWO_PI = Math.PI * 2;
const BUTTON_MASK = { 0: 1, 1: 2, 2: 4 };

/** Только модификаторы левой кнопки: Ctrl+Alt -> зум, Shift+Alt -> пан, Alt -> вращение. Ctrl один — ничего. */
function modeFromModifiers(event) {
  if (event.altKey && event.ctrlKey) return MODE.ZOOM;
  if (event.altKey && event.shiftKey) return MODE.PAN;
  if (event.altKey) return MODE.ROTATE;
  return MODE.NONE;
}

/** Кнопка мыши плюс модификаторы; leftDragMode позволяет явно включить навигацию ЛКМ. */
export function resolveMode(event, allowSecondary, leftDragMode = MODE.NONE) {
  if (event.button === 0) {
    const modifiedMode = modeFromModifiers(event);
    return modifiedMode !== MODE.NONE ? modifiedMode : leftDragMode;
  }
  if (!allowSecondary) return MODE.NONE;
  if (event.button === 1) return MODE.ZOOM; // СКМ
  if (event.button === 2) return MODE.PAN; // ПКМ
  return MODE.NONE;
}

/**
 * Навигация поверх OrbitControls:
 *   Alt + ЛКМ              - вращение
 *   Shift + Alt + ЛКМ      - панорамирование
 *   Ctrl + Alt + ЛКМ       - зум (тянуть вверх - ближе, вниз - дальше)
 *   ЛКМ без Alt            - ничего, если не включён режим навигации
 *   колесо                 - зум
 *   СКМ / ПКМ              - зум / панорамирование, отключаются настройкой
 * Собственные обработчики нужны потому, что в three 0.187 раскладку мыши
 * нельзя описать декларативно (Alt не поддерживается, а STATE приватный).
 */
export class ModelControls {
  constructor(camera, domElement) {
    this.domElement = domElement;
    this.state = MODE.NONE;
    this.pointerId = null;
    this.button = null;
    this.last = new THREE.Vector2();
    this.wheelEnabled = true;
    this.allowSecondaryButtons = true;
    this.leftDragMode = MODE.NONE;

    // Автовращение считаем здесь сами: публичные rotateLeft()/pan()/dollyIn() OrbitControls
    // каждый раз вызывают update() без deltaTime, поэтому его скорость зависела бы от
    // частоты кадров и от числа событий мыши и не зависела бы от настройки панели.
    this.autoRotate = false;
    this.autoRotateSpeed = 12; // градусов в секунду вокруг вертикальной оси
    this._offset = new THREE.Vector3();

    const orbit = new OrbitControls(camera, domElement);
    orbit.enableDamping = true;
    orbit.dampingFactor = 0.12;
    orbit.rotateSpeed = 1;
    orbit.panSpeed = 1;
    orbit.zoomSpeed = 1;
    orbit.screenSpacePanning = true;
    // остаётся выключенным навсегда: автовращение ведёт этот класс (см. update())
    orbit.autoRotate = false;
    // Зум OrbitControls выключен: колесо и Ctrl+Alt+ЛКМ обрабатываем сами,
    // иначе Ctrl+колесо приводил бы к масштабированию страницы.
    orbit.enableZoom = false;
    // Все кнопки мыши разбирает этот класс, OrbitControls остаётся «немаем».
    orbit.mouseButtons = { LEFT: null, MIDDLE: null, RIGHT: null };
    orbit.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };

    this.orbit = orbit;
    // _STATE.NONE OrbitControls (значение известно из свежего контроллера): пока он другой,
    // контроллер занят жестом касания и автовращению не место.
    this.orbitStateNone = orbit.state;

    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerMove = this._onPointerMove.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);
    this._onWheel = this._onWheel.bind(this);
    this._onContextMenu = this._onContextMenu.bind(this);

    domElement.addEventListener('pointerdown', this._onPointerDown);
    domElement.addEventListener('wheel', this._onWheel, { passive: false });
    domElement.addEventListener('contextmenu', this._onContextMenu);
  }

  dispose() {
    this.endDrag();
    this.domElement.removeEventListener('pointerdown', this._onPointerDown);
    this.domElement.removeEventListener('wheel', this._onWheel);
    this.domElement.removeEventListener('contextmenu', this._onContextMenu);
    this.orbit.dispose();
  }

  /** Смена активной камеры (перспектива <-> ортографическая). */
  setObject(camera) {
    this.orbit.object = camera;
    this.orbit.update();
  }

  /**
   * Один кадр анимации: автовращение (пока модель не перетаскивают) и пересчёт камеры.
   * deltaTime — секунды от предыдущего кадра, чтобы скорость не зависела от частоты кадров.
   */
  update(deltaTime = 0) {
    const orbit = this.orbit;
    const idle = this.state === MODE.NONE && orbit.state === this.orbitStateNone;
    if (this.autoRotate && idle && deltaTime > 0) this._autoRotate(deltaTime);
    orbit.update(deltaTime);
  }

  _autoRotate(deltaTime) {
    const orbit = this.orbit;
    const angle = THREE.MathUtils.degToRad(this.autoRotateSpeed) * deltaTime;
    const offset = this._offset.copy(orbit.object.position).sub(orbit.target);
    offset.applyAxisAngle(orbit.object.up, -angle);
    orbit.object.position.copy(orbit.target).add(offset);
  }

  _onPointerDown(event) {
    if (event.pointerType !== 'mouse') return; // жесты ведёт OrbitControls

    const mode = resolveMode(event, this.allowSecondaryButtons, this.leftDragMode);
    if (mode === MODE.NONE) return;

    this.state = mode;
    this.pointerId = event.pointerId;
    this.button = event.button;
    this.last.set(event.clientX, event.clientY);

    window.addEventListener('pointermove', this._onPointerMove);
    window.addEventListener('pointerup', this._onPointerUp);
    window.addEventListener('pointercancel', this._onPointerUp);

    event.preventDefault();
  }

  _onPointerMove(event) {
    if (this.state === MODE.NONE) return;
    if (this.pointerId !== null && event.pointerId !== this.pointerId) return;

    const pressed = (event.buttons & (BUTTON_MASK[this.button] ?? 1)) !== 0;
    if (!pressed) {
      this.endDrag();
      return;
    }

    // Модификаторы можно менять прямо во время перетаскивания ЛКМ.
    if (this.button === 0) {
      const modifiedMode = modeFromModifiers(event);
      const mode = modifiedMode !== MODE.NONE ? modifiedMode : this.leftDragMode;
      if (mode === MODE.NONE) {
        this.endDrag();
        return;
      }
      this.state = mode;
    }

    const dx = event.clientX - this.last.x;
    const dy = event.clientY - this.last.y;
    this.last.set(event.clientX, event.clientY);
    if (dx === 0 && dy === 0) return;

    this._apply(this.state, dx, dy);
  }

  _onPointerUp(event) {
    if (this.pointerId !== null && event.pointerId !== this.pointerId) return;
    this.endDrag();
  }

  endDrag() {
    this.state = MODE.NONE;
    this.pointerId = null;
    this.button = null;
    window.removeEventListener('pointermove', this._onPointerMove);
    window.removeEventListener('pointerup', this._onPointerUp);
    window.removeEventListener('pointercancel', this._onPointerUp);
  }

  _apply(mode, dx, dy) {
    const orbit = this.orbit;
    const height = Math.max(this.domElement.clientHeight, 1);

    switch (mode) {
      case MODE.ROTATE:
        orbit.rotateLeft(((TWO_PI * dx) / height) * orbit.rotateSpeed);
        orbit.rotateUp(((TWO_PI * dy) / height) * orbit.rotateSpeed);
        break;

      case MODE.PAN:
        orbit.pan(dx * orbit.panSpeed, dy * orbit.panSpeed);
        break;

      case MODE.ZOOM:
        this._dolly(dy);
        break;

      default:
        break;
    }
  }

  _onWheel(event) {
    // Всегда гасим стандартное поведение: Ctrl+колесо не меняет масштаб страницы.
    event.preventDefault();
    if (!this.wheelEnabled) return;

    let delta = event.deltaY;
    if (event.deltaMode === 1) delta *= 16; // строки
    else if (event.deltaMode === 2) delta *= 100; // страницы
    if (delta === 0) return;

    this._dolly(delta);
  }

  _onContextMenu(event) {
    event.preventDefault();
  }

  /** delta > 0 - отдаляемся, delta < 0 - приближаемся. */
  _dolly(delta) {
    const sign = delta > 0 ? 1 : -1;
    const steps = Math.min(Math.abs(delta), 240);
    const scale = Math.pow(0.95, (steps / 100) * this.orbit.zoomSpeed);
    if (scale === 1) return;

    if (sign > 0) this.orbit.dollyOut(scale);
    else this.orbit.dollyIn(scale);
  }
}
