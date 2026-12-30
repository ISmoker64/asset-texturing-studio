/** DOM helpers: formatting, toast messages, and panels. */

export function fmtInt(value) {
  return Math.round(value).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
}

export function fmtBytes(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  if (bytes < 1024) return `${bytes} B`;

  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(kb < 10 ? 2 : 1)} KB`;

  const mb = kb / 1024;
  if (mb < 1000) return `${mb.toFixed(mb < 10 ? 2 : 1)} MB`;
  return `${(mb / 1024).toFixed(2)} GB`;
}

export function fmtSize(size) {
  const pick = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(4));
  return `${pick(size.x)} × ${pick(size.y)} × ${pick(size.z)}`;
}

let toastTimer = null;

export function toast(message, kind = 'info', duration = 5000) {
  const el = document.getElementById('toast');
  el.textContent = message;
  el.className = `toast ${kind}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.className = 'toast hidden';
  }, duration);
}

export function setBusy(active, label = 'Loading model…') {
  const el = document.getElementById('busy');
  el.textContent = label;
  el.classList.toggle('hidden', !active);
}

export function setEmptyHint(active) {
  document.getElementById('empty').classList.toggle('hidden', !active);
}

export function setFileLabel(text) {
  const el = document.getElementById('file-label');
  el.textContent = text || '';
  el.title = text || '';
}

export function setDropHint(active, detail = '') {
  const el = document.getElementById('drop');
  if (!el) return;
  el.classList.toggle('hidden', !active);
  if (!active) return;
  const sub = document.getElementById('drop-sub');
  if (sub) sub.textContent = detail || '.glb, .gltf, .obj, or .fbx — the model opens immediately';
}

export function setHud({ fps, distance, tris, nav }) {
  document.getElementById('hud-fps').textContent = `${Math.round(fps)} FPS`;
  document.getElementById('hud-dist').textContent = distance === null ? '' : `dist. ${distance}`;
  document.getElementById('hud-tris').textContent = tris === null ? '' : `${fmtInt(tris)} tris`;

  const navEl = document.getElementById('hud-nav');
  navEl.textContent = nav || '';
  navEl.title = nav ? 'File in the current model folder · PgUp/PgDn to switch' : '';
}

export function renderKeyValue(container, rows) {
  container.textContent = '';
  if (rows.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = 'No model loaded';
    container.append(empty);
    return;
  }

  for (const [key, value] of rows) {
    const row = document.createElement('div');
    row.className = 'kv-row';
    const k = document.createElement('span');
    k.textContent = key;
    const v = document.createElement('span');
    v.textContent = value === null || value === undefined || value === '' ? '—' : String(value);
    if (typeof value === 'string' && value.length > 0) v.title = value;
    row.append(k, v);
    container.append(row);
  }
}

export function renderMeshList(container, meshes, onToggle) {
  container.textContent = '';
  if (meshes.length === 0) return;

  const title = document.createElement('div');
  title.className = 'list-title';
  title.textContent = `Meshes: ${meshes.length}`;
  container.append(title);

  for (const entry of meshes) {
    const row = document.createElement('label');
    row.className = 'mesh-row';

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = entry.object.visible;
    checkbox.addEventListener('change', () => onToggle(entry, checkbox.checked));

    const name = document.createElement('span');
    name.className = 'mesh-name';
    name.textContent = entry.name || '(unnamed)';
    name.title = entry.name || '';

    const meta = document.createElement('span');
    meta.className = 'mesh-meta';
    meta.textContent = `${fmtInt(entry.triangles)} tris / ${fmtInt(entry.vertices)} verts`;

    row.append(checkbox, name, meta);
    container.append(row);
  }
}

/** Dropdown menu next to a button. */
export function wireDropdown(button, menu) {
  const close = () => menu.classList.add('hidden');

  button.addEventListener('click', (event) => {
    event.stopPropagation();
    const willOpen = menu.classList.contains('hidden');
    document.querySelectorAll('.menu').forEach((el) => el.classList.add('hidden'));
    menu.classList.toggle('hidden', !willOpen);
  });

  menu.addEventListener('click', (event) => event.stopPropagation());
  window.addEventListener('click', close);
  window.addEventListener('blur', close);
}
