'use strict';

/**
 * Asset Texturing Studio — главный процесс Electron.
 *
 * Окно, служебная схема glbview:// для раздачи локальных файлов, IPC для
 * чтения моделей и мост к Python-движку (engine\ultratex_app\runner.py):
 * движок живёт дочерним процессом и общается строками JSON через stdin/stdout.
 */

const { app, BrowserWindow, dialog, ipcMain, Menu, net, protocol, shell } = require('electron');
const { spawn, execFile } = require('node:child_process');
const path = require('node:path');
const fs = require('node:fs/promises');
const fsSync = require('node:fs');
const os = require('node:os');
const { pathToFileURL } = require('node:url');

const APP_NAME = 'Asset Texturing Studio';
// Keep the existing settings/localStorage directory when the product is renamed.
app.setName(APP_NAME);
app.setPath('userData', path.join(app.getPath('appData'), 'ultratex-ai'));

const ROOT = __dirname;
const APP_ROOT = path.resolve(ROOT, '..');
const DATA_ROOT = app.isPackaged ? app.getPath('userData') : APP_ROOT;
const SCHEME = 'glbview';
const START_URL = `${SCHEME}://localhost/index.html`;
const MODEL_EXTENSIONS = new Set(['.glb', '.gltf', '.obj', '.fbx']);
const IMAGE_EXTENSIONS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff']);
const MAX_MODEL_BYTES = 1024 * 1024 * 1024;
const MAX_IMAGE_BYTES = 64 * 1024 * 1024;
const MAX_FOLDER_ITEMS = 1000;

// ---- движок -----------------------------------------------------------------
const ENGINE_DIR = path.join(APP_ROOT, 'engine');
const RUNNER = path.join(ENGINE_DIR, 'ultratex_app', 'runner.py');
const CACHE_DIR = path.join(DATA_ROOT, 'cache');
const UI_DUMP = path.join(CACHE_DIR, 'ui');
const UI_SPILL = path.join(CACHE_DIR, 'ui_spill');
const ENGINE_LOG = path.join(CACHE_DIR, 'engine.log');

const MIME_TYPES = new Map([
  ['.html', 'text/html; charset=utf-8'],
  ['.js', 'text/javascript; charset=utf-8'],
  ['.mjs', 'text/javascript; charset=utf-8'],
  ['.css', 'text/css; charset=utf-8'],
  ['.json', 'application/json; charset=utf-8'],
  ['.map', 'application/json; charset=utf-8'],
  ['.wasm', 'application/wasm'],
  ['.png', 'image/png'],
  ['.jpg', 'image/jpeg'],
  ['.jpeg', 'image/jpeg'],
  ['.gif', 'image/gif'],
  ['.webp', 'image/webp'],
  ['.svg', 'image/svg+xml'],
  ['.bin', 'application/octet-stream'],
  ['.glb', 'model/gltf-binary'],
  ['.gltf', 'model/gltf+json'],
  ['.obj', 'text/plain; charset=utf-8'],
  ['.mtl', 'text/plain; charset=utf-8'],
  ['.fbx', 'application/octet-stream']
]);

// Схема должна быть объявлена до готовности приложения.
protocol.registerSchemesAsPrivileged([
  {
    scheme: SCHEME,
    privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true }
  }
]);

/** Путь к локальному файлу по URL вида glbview://localhost/dist/viewer.bundle.js */
function localPathFromUrl(rawUrl) {
  const url = new URL(rawUrl);
  if (url.host !== 'localhost') return null;

  let pathname;
  try {
    pathname = decodeURIComponent(url.pathname);
  } catch {
    return null;
  }

  if (pathname === '/' || pathname === '/index.html') {
    return path.join(ROOT, 'src', 'index.html');
  }

  const target = path.normalize(path.join(ROOT, pathname.replace(/^[/\\]+/, '')));
  if (target !== ROOT && !target.startsWith(ROOT + path.sep)) return null;
  return target;
}

function contentTypeFor(filePath) {
  return MIME_TYPES.get(path.extname(filePath).toLowerCase()) || 'application/octet-stream';
}

/** Путь модели, переданной командной строкой: electron . path\to\model.glb */
function modelPathFromArgv() {
  for (const arg of process.argv.slice(1)) {
    if (!arg || arg.startsWith('-')) continue;
    if (!MODEL_EXTENSIONS.has(path.extname(arg).toLowerCase())) continue;
    return path.resolve(arg);
  }
  return null;
}

async function readModelFile(filePath) {
  if (typeof filePath !== 'string' || !path.isAbsolute(filePath)) {
    throw new Error('Invalid file path');
  }

  const extension = path.extname(filePath).toLowerCase();
  if (!MODEL_EXTENSIONS.has(extension)) {
    throw new Error(`Unsupported file format: ${extension || 'no extension'}`);
  }

  const stats = await fs.stat(filePath);
  if (!stats.isFile()) throw new Error('The specified path is not a file');
  if (stats.size === 0) throw new Error('File is empty');
  if (stats.size > MAX_MODEL_BYTES) {
    throw new Error(`File is too large: ${(stats.size / 1024 / 1024).toFixed(1)} MB`);
  }

  const buffer = await fs.readFile(filePath);
  const data = new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  return { path: path.resolve(filePath), name: path.basename(filePath), size: stats.size, data };
}

async function listModelFiles(dirPath) {
  if (typeof dirPath !== 'string' || !path.isAbsolute(dirPath)) {
    throw new Error('Invalid folder path');
  }

  const dirStats = await fs.stat(dirPath);
  if (!dirStats.isDirectory()) throw new Error('The specified path is not a folder');

  const entries = await fs.readdir(dirPath, { withFileTypes: true });
  const items = [];
  let truncated = false;

  for (const entry of entries) {
    if (!MODEL_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) continue;
    if (items.length >= MAX_FOLDER_ITEMS) {
      truncated = true;
      break;
    }

    const fullPath = path.resolve(dirPath, entry.name);
    try {
      const stats = await fs.stat(fullPath);
      if (!stats.isFile() || stats.size === 0) continue;
      items.push({ path: fullPath, name: entry.name, size: stats.size, modified: stats.mtimeMs });
    } catch {
      // файл успел исчезнуть — пропускаем
    }
  }

  return { dir: path.resolve(dirPath), items, truncated };
}

function imageMime(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === '.jpg' || ext === '.jpeg') return 'image/jpeg';
  if (ext === '.webp') return 'image/webp';
  if (ext === '.bmp') return 'image/bmp';
  if (ext === '.tif' || ext === '.tiff') return 'image/tiff';
  return 'image/png';
}

async function readImageDataUrl(filePath) {
  if (typeof filePath !== 'string' || !path.isAbsolute(filePath)) {
    throw new Error('Invalid file path');
  }
  const extension = path.extname(filePath).toLowerCase();
  if (!IMAGE_EXTENSIONS.has(extension)) throw new Error(`Not an image file: ${extension || 'no extension'}`);
  const stats = await fs.stat(filePath);
  if (!stats.isFile()) throw new Error('The specified path is not a file');
  if (stats.size > MAX_IMAGE_BYTES) throw new Error('Image is too large (over 64 MB)');
  const buffer = await fs.readFile(filePath);
  return `data:${imageMime(filePath)};base64,${buffer.toString('base64')}`;
}

// ---- процесс движка -----------------------------------------------------------

const engine = {
  proc: null,
  buffer: '',
  ready: false,
  warm: false,
  busy: false,
  cacheClearing: false,
  stopping: false,
  error: null,
  logStream: null
};

function resolvePython() {
  const fromEnv = process.env.ULTX_PYTHON;
  if (fromEnv && fsSync.existsSync(fromEnv)) return fromEnv;
  const selected = getPythonPath();
  return selected && fsSync.existsSync(selected) ? selected : 'python';
}

function settingsFile() {
  return path.join(app.getPath('userData'), 'settings.json');
}

function defaultModelsDir() {
  const override = process.env.ULTX_MODELS_DIR;
  if (override) return path.resolve(override);
  const comfyRoot = getComfyDir();
  return comfyRoot ? path.join(comfyRoot, 'models') : path.join(DATA_ROOT, 'models');
}

function defaultComfyDir() {
  const override = process.env.ULTX_COMFY_ROOT;
  return override ? path.resolve(override) : '';
}

function defaultPythonPath(comfyRoot = getComfyDir()) {
  const override = process.env.ULTX_PYTHON;
  if (override && fsSync.existsSync(override)) return path.resolve(override);
  if (!comfyRoot) return '';
  const portableRoot = path.dirname(comfyRoot);
  for (const candidate of [
    path.join(portableRoot, 'python_embeded', 'python.exe'),
    path.join(comfyRoot, 'python_embeded', 'python.exe')
  ]) {
    if (fsSync.existsSync(candidate)) return candidate;
  }
  return '';
}

function getModelsDir() {
  try {
    const saved = JSON.parse(fsSync.readFileSync(settingsFile(), 'utf8')).modelsDir;
    if (typeof saved === 'string' && path.isAbsolute(saved)) return saved;
  } catch {
    // First launch or settings file not readable.
  }
  return defaultModelsDir();
}

function getComfyDir() {
  try {
    const saved = JSON.parse(fsSync.readFileSync(settingsFile(), 'utf8')).comfyDir;
    if (typeof saved === 'string' && path.isAbsolute(saved)) return saved;
  } catch {
    // First launch or settings file not readable.
  }
  return defaultComfyDir();
}

function getPythonPath() {
  try {
    const saved = JSON.parse(fsSync.readFileSync(settingsFile(), 'utf8')).pythonPath;
    if (typeof saved === 'string' && saved) return saved;
  } catch {
    // First launch or settings file not readable.
  }
  return defaultPythonPath();
}

async function saveSettings(updates) {
  const file = settingsFile();
  await fs.mkdir(path.dirname(file), { recursive: true });
  let settings = {};
  try {
    settings = JSON.parse(await fs.readFile(file, 'utf8'));
  } catch {
    // Start with an empty settings object.
  }
  if (!settings || typeof settings !== 'object' || Array.isArray(settings)) settings = {};
  await fs.writeFile(file, JSON.stringify({ ...settings, ...updates }, null, 2), 'utf8');
}

function isComfyRoot(dirPath) {
  if (typeof dirPath !== 'string' || !dirPath) return false;
  const ggufDir = process.env.ULTX_GGUF_NODE_DIR
    ? path.resolve(process.env.ULTX_GGUF_NODE_DIR)
    : path.join(dirPath, 'custom_nodes', 'ComfyUI-GGUF');
  return fsSync.existsSync(path.join(dirPath, 'folder_paths.py'))
    && fsSync.existsSync(path.join(dirPath, 'comfy'))
    && fsSync.existsSync(path.join(ggufDir, '__init__.py'));
}

function broadcast(event) {
  for (const win of BrowserWindow.getAllWindows()) {
    if (!win.isDestroyed()) win.webContents.send('engine:event', event);
  }
}

function logEngine(message) {
  try {
    engine.logStream?.write(`${new Date().toISOString()} ${message}\n`);
  } catch {
    // лог не критичен
  }
}

function handleEngineEvent(event) {
  if (!event || typeof event !== 'object') return;
  const quiet = event.type === 'progress' || event.type === 'reference_progress'
    || event.type === 'retouch_progress' || event.type === 'model_download';
  if (!quiet) {
    logEngine(`event: ${event.type}${event.message ? ` — ${event.message}` : ''}`);
  }

  // Превью и результаты ретуши тоже несут PNG-путь: прикладываем dataUrl для UI.
  const previewPath = event.type === 'retouch_done'
    ? (typeof event.image === 'string' ? event.image : null)
    : (typeof event.path === 'string' ? event.path : null);
  if (['preview', 'reference_preview', 'retouch_preview', 'retouch_done'].includes(event.type) && previewPath) {
    try {
      const bytes = fsSync.readFileSync(previewPath);
      event.dataUrl = `data:image/png;base64,${bytes.toString('base64')}`;
    } catch (error) {
      logEngine(`[preview] Could not read ${previewPath}: ${error.message}`);
    }
  }

  if (event.type === 'ready') {
    engine.ready = true;
    engine.error = null;
  }
  if (event.type === 'warm') engine.warm = true;
  if (event.type === 'started' || event.type === 'reference_started' || event.type === 'retouch_started') {
    engine.busy = true;
  }
  if (event.type === 'done' || event.type === 'error' || event.type === 'cancelled'
    || event.type === 'reference_done' || event.type === 'reference_error' || event.type === 'reference_cancelled'
    || event.type === 'retouch_done' || event.type === 'retouch_error' || event.type === 'retouch_cancelled') {
    engine.busy = false;
  }

  broadcast(event);
}

function startEngine() {
  if (engine.proc) return engine;

  try {
    fsSync.mkdirSync(CACHE_DIR, { recursive: true });
    engine.logStream = fsSync.createWriteStream(ENGINE_LOG, { flags: 'a' });
    engine.logStream.write(`\n==== ${new Date().toISOString()} engine start ====\n`);
  } catch {
    engine.logStream = null;
  }

  const comfyRoot = getComfyDir();
  if (!isComfyRoot(comfyRoot)) {
    engine.error = 'Choose a compatible ComfyUI folder in Settings before using the engine.';
    broadcast({ type: 'engine-exit', error: engine.error });
    return engine;
  }
  const python = resolvePython();
  if (python === 'python') {
    engine.error = 'Choose python.exe from the ComfyUI runtime in Settings before using the engine.';
    broadcast({ type: 'engine-exit', error: engine.error });
    return engine;
  }
  logEngine(`spawn ${python} -u ${RUNNER}`);

  let proc;
  try {
    proc = spawn(python, ['-u', RUNNER], {
      cwd: APP_ROOT,
      env: {
        ...process.env,
        PYTHONIOENCODING: 'utf-8',
        PYTHONUNBUFFERED: '1',
        PYTHONUTF8: '1',
        PYTHONPATH: ENGINE_DIR,
        ULTX_PYTHON: python,
        ULTX_INPUT_DIR: path.join(DATA_ROOT, 'input'),
        ULTX_OUTPUT_DIR: path.join(DATA_ROOT, 'output'),
        ULTX_CACHE_DIR: CACHE_DIR,
        ULTX_MODELS_DIR: getModelsDir(),
        ULTX_COMFY_ROOT: comfyRoot
      },
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true
    });
  } catch (error) {
    engine.error = `Could not start engine: ${error.message}`;
    broadcast({ type: 'engine-exit', error: engine.error });
    return engine;
  }

  engine.proc = proc;
  engine.error = null;
  engine.buffer = '';
  engine.ready = false;
  engine.warm = false;
  engine.busy = false;
  engine.stopping = false;

  proc.stdout.setEncoding('utf8');
  proc.stdout.on('data', (chunk) => {
    if (engine.proc !== proc) return;
    engine.buffer += chunk;
    let index;
    while ((index = engine.buffer.indexOf('\n')) >= 0) {
      const line = engine.buffer.slice(0, index).trim();
      engine.buffer = engine.buffer.slice(index + 1);
      if (!line) continue;
      let event;
      try {
        event = JSON.parse(line);
      } catch {
        logEngine(`[stdout] ${line}`);
        continue;
      }
      handleEngineEvent(event);
    }
  });

  proc.stderr.setEncoding('utf8');
  proc.stderr.on('data', (chunk) => logEngine(chunk.replace(/\s+$/, '')));

  proc.on('error', (error) => {
    logEngine(`engine spawn error: ${error.message}`);
    if (engine.proc === proc) {
      engine.proc = null;
      engine.ready = false;
      engine.warm = false;
      engine.busy = false;
      engine.error = `Could not start engine (${python}): ${error.message}`;
      broadcast({ type: 'engine-exit', error: engine.error });
    }
  });

  proc.on('exit', (code, signal) => {
    logEngine(`engine exit code=${code} signal=${signal}`);
    if (engine.proc !== proc) return;
    const wasStopping = engine.stopping;
    engine.proc = null;
    engine.ready = false;
    engine.warm = false;
    engine.busy = false;
    if (!wasStopping && !app.isQuitting) {
      engine.error = `Engine exited (code ${code ?? signal ?? '?'})`;
      broadcast({ type: 'engine-exit', code, signal, error: engine.error });
    }
  });

  return engine;
}

function sendEngine(command) {
  if (engine.cacheClearing) return false;
  const proc = engine.proc;
  if (!proc || !proc.stdin || proc.stdin.destroyed) return false;
  try {
    logEngine(`send: ${JSON.stringify(command).slice(0, 300)}`);
    proc.stdin.write(`${JSON.stringify(command)}\n`);
    return true;
  } catch (error) {
    logEngine(`stdin write failed: ${error.message}`);
    return false;
  }
}

function stopEngine() {
  const proc = engine.proc;
  if (!proc) return;
  engine.stopping = true;
  try {
    proc.stdin.write('{"cmd":"quit"}\n');
    proc.stdin.end();
  } catch {
    // уже закрыт
  }
  setTimeout(() => {
    if (engine.proc === proc) {
      try {
        proc.kill();
      } catch {
        // уже завершён
      }
    }
  }, 500).unref?.();
}

// ---- окно и self-test ---------------------------------------------------------

function selfTestConfig() {
  const shot = process.env.VIEWER_SELFTEST || null;
  const script = process.env.VIEWER_SELFTEST_SCRIPT || null;
  const delay = parseInt(process.env.VIEWER_SELFTEST_DELAY || '4000', 10);
  return shot || script ? { shot, script, delay: Number.isFinite(delay) ? delay : 4000 } : null;
}

function createWindow() {
  const selfTest = selfTestConfig();

  const win = new BrowserWindow({
    width: 1380,
    height: 900,
    minWidth: 900,
    minHeight: 560,
    backgroundColor: '#15181d',
    autoHideMenuBar: true,
    title: APP_NAME,
    webPreferences: {
      preload: path.join(ROOT, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      spellcheck: false,
      backgroundThrottling: false
    }
  });

  win.setMenuBarVisibility(false);

  win.retouchUnsaved = false;
  win.on('close', (event) => {
    if (selfTest || !win.retouchUnsaved) return;
    const response = dialog.showMessageBoxSync(win, {
      type: 'warning',
      title: 'Unsaved Retouch Changes',
      message: `Close ${APP_NAME} without saving changes?`,
      detail: 'The mask, result, layers, and retouch history from this session cannot be restored.',
      buttons: ['Keep Working', 'Close Without Saving'],
      defaultId: 0,
      cancelId: 0,
      noLink: true
    });
    if (response !== 1) event.preventDefault();
  });

  win.webContents.on('did-finish-load', () => {
    win.webContents.setVisualZoomLevelLimits(1, 1);
  });

  win.loadURL(selfTest ? `${START_URL}?debug=1` : START_URL);

  if (selfTest) {
    win.webContents.on('console-message', (_event, level, message) => {
      console.log(`[renderer:${level}] ${message}`);
    });
    setTimeout(async () => {
      try {
        if (selfTest.script) {
          const script = await fs.readFile(selfTest.script, 'utf8');
          console.log('selftest: executing script');
          const value = await win.webContents.executeJavaScript(script, true);
          console.log(`selftest: ${JSON.stringify(value)}`);
        }

        if (selfTest.shot) {
          const image = await win.webContents.capturePage();
          await fs.writeFile(selfTest.shot, image.toPNG());
          console.log(`selftest: screenshot saved to ${selfTest.shot}`);
        }
      } catch (error) {
        console.error('selftest: failed', error);
      } finally {
        app.quit();
      }
    }, selfTest.delay);
  }

  return win;
}

app.whenReady().then(() => {
  Menu.setApplicationMenu(null);

  ipcMain.on('retouch:unsaved', (event, unsaved) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    if (win) win.retouchUnsaved = !!unsaved;
  });

  protocol.handle(SCHEME, async (request) => {
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return new Response('Method Not Allowed', { status: 405 });
    }

    const filePath = localPathFromUrl(request.url);
    if (!filePath) return new Response('Not Found', { status: 404 });

    try {
      const response = await net.fetch(pathToFileURL(filePath).href);
      const body = await response.arrayBuffer();
      return new Response(body, {
        status: 200,
        headers: { 'Content-Type': contentTypeFor(filePath), 'Cache-Control': 'no-cache' }
      });
    } catch {
      return new Response('Not Found', { status: 404 });
    }
  });

  ipcMain.handle('model:open', async (event) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    const result = await dialog.showOpenDialog(win, {
      title: 'Open 3D Model',
      buttonLabel: 'Open',
      properties: ['openFile', 'promptToCreate'],
      filters: [
        { name: '3D Models (*.glb, *.gltf, *.obj, *.fbx)', extensions: ['glb', 'gltf', 'obj', 'fbx'] },
        { name: 'All Files', extensions: ['*'] }
      ]
    });

    if (result.canceled || result.filePaths.length === 0) return null;
    return result.filePaths[0];
  });

  ipcMain.handle('model:read', async (_event, filePath) => {
    try {
      return { ok: true, model: await readModelFile(filePath) };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  ipcMain.handle('model:list', async (_event, dirPath) => {
    try {
      return { ok: true, ...(await listModelFiles(dirPath)) };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  ipcMain.handle('models:get-dir', () => getModelsDir());
  ipcMain.handle('comfy:get-dir', () => getComfyDir());
  ipcMain.handle('python:get-path', () => getPythonPath());

  ipcMain.handle('python:pick-file', async (event) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    const result = await dialog.showOpenDialog(win, {
      title: 'Choose Python Interpreter',
      buttonLabel: 'Use This Python',
      defaultPath: getPythonPath() || undefined,
      properties: ['openFile'],
      filters: [{ name: 'Python', extensions: ['exe'] }]
    });
    if (result.canceled || !result.filePaths.length) return { ok: false, canceled: true };
    const pythonPath = path.resolve(result.filePaths[0]);
    if (path.basename(pythonPath).toLowerCase() !== 'python.exe') {
      return { ok: false, error: 'Choose python.exe from the ComfyUI runtime' };
    }
    await saveSettings({ pythonPath });
    return { ok: true, path: pythonPath, restartRequired: !!engine.proc };
  });

  ipcMain.handle('models:pick-dir', async (event) => {
    if (engine.busy) return { ok: false, error: 'Wait for the current generation to finish before changing the model folder' };
    const win = BrowserWindow.fromWebContents(event.sender);
    const result = await dialog.showOpenDialog(win, {
      title: 'Choose ComfyUI Models Folder',
      buttonLabel: 'Use This Folder',
      defaultPath: getModelsDir(),
      properties: ['openDirectory']
    });
    if (result.canceled || !result.filePaths.length) return { ok: false, canceled: true };
    try {
      let modelsDir = path.resolve(result.filePaths[0]);
      const nestedModels = path.join(modelsDir, 'models');
      if (path.basename(modelsDir).toLowerCase() !== 'models' && fsSync.existsSync(nestedModels)
          && fsSync.statSync(nestedModels).isDirectory()) {
        modelsDir = nestedModels;
      }
      if (!(await fs.stat(modelsDir)).isDirectory()) return { ok: false, error: 'Choose a models folder' };
      await saveSettings({ modelsDir });
      if (engine.proc && !sendEngine({ cmd: 'set_models_dir', path: modelsDir })) {
        return { ok: false, error: `Could not update the engine. Restart ${APP_NAME} to apply this folder.` };
      }
      return { ok: true, path: modelsDir };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  ipcMain.handle('comfy:pick-dir', async (event) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    const result = await dialog.showOpenDialog(win, {
      title: 'Choose ComfyUI Folder',
      buttonLabel: 'Use This Folder',
      defaultPath: getComfyDir() || undefined,
      properties: ['openDirectory']
    });
    if (result.canceled || !result.filePaths.length) return { ok: false, canceled: true };
    try {
      const comfyDir = path.resolve(result.filePaths[0]);
      if (!isComfyRoot(comfyDir)) {
        return {
          ok: false,
          error: 'Choose a compatible ComfyUI root with folder_paths.py, the comfy folder, and ComfyUI-GGUF'
        };
      }
      await saveSettings({ comfyDir, pythonPath: '' });
      return {
        ok: true,
        path: comfyDir,
        pythonPath: defaultPythonPath(comfyDir),
        restartRequired: !!engine.proc
      };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  ipcMain.handle('model:startup', () => modelPathFromArgv());

  // ---- UltraTex: движок и диалоги ----
  ipcMain.handle('engine:status', () => ({
    running: !!engine.proc,
    ready: engine.ready,
    warm: !!engine.warm,
    busy: engine.busy,
    error: engine.error,
    appRoot: APP_ROOT
  }));

  ipcMain.handle('system:memory', async () => {
    const total = os.totalmem();
    const free = os.freemem();
    const ram = { used: total - free, total };
    const gpu = await new Promise((resolve) => {
      execFile('nvidia-smi', [
        '--query-gpu=memory.used,memory.total',
        '--format=csv,noheader,nounits'
      ], { timeout: 2500, windowsHide: true, maxBuffer: 1024 }, (error, stdout) => {
        if (error) return resolve(null);
        const [usedText, totalText] = String(stdout).trim().split(/\r?\n/, 1)[0]?.split(',') ?? [];
        const usedMiB = Number(usedText?.trim());
        const totalMiB = Number(totalText?.trim());
        resolve(Number.isFinite(usedMiB) && Number.isFinite(totalMiB) && totalMiB > 0
          ? { used: usedMiB * 1024 * 1024, total: totalMiB * 1024 * 1024 }
          : null);
      });
    });
    return { ram, gpu };
  });

  ipcMain.handle('cache:clear', async () => {
    if (engine.busy || engine.cacheClearing) {
      return { ok: false, error: 'Wait until the current task finishes before clearing the cache' };
    }
    engine.cacheClearing = true;
    try {
      const entries = await fs.readdir(CACHE_DIR, { withFileTypes: true });
      let removed = 0;
      for (const entry of entries) {
        if (entry.name === path.basename(ENGINE_LOG)) continue;
        await fs.rm(path.join(CACHE_DIR, entry.name), { recursive: true, force: true });
        removed += 1;
      }
      return { ok: true, removed };
    } catch (error) {
      return { ok: false, error: error.message };
    } finally {
      engine.cacheClearing = false;
    }
  });

  ipcMain.handle('engine:start', async (_event, request) => {
    try {
      if (!request || typeof request.mesh !== 'string' || typeof request.reference !== 'string') {
        return { ok: false, error: 'Model or reference not selected' };
      }
      if (!fsSync.existsSync(request.mesh)) return { ok: false, error: `Model file not found: ${request.mesh}` };
      if (!fsSync.existsSync(request.reference)) return { ok: false, error: `Reference file not found: ${request.reference}` };

      startEngine();
      if (!engine.proc) return { ok: false, error: 'Engine did not start' };
      engine.stopping = false;

      const outputDir = typeof request.output_dir === 'string' && request.output_dir
        ? request.output_dir
        : path.join(DATA_ROOT, 'output');

      const ok = sendEngine({
        cmd: 'run',
        mesh: request.mesh,
        reference: request.reference,
        params: request.params && typeof request.params === 'object' ? request.params : {},
        output_dir: outputDir,
        dump_dir: UI_DUMP,
        spill_dir: UI_SPILL
      });
      if (!ok) return { ok: false, error: 'Could not send task to engine' };
      return { ok: true };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  ipcMain.handle('engine:cancel', () => ({ ok: sendEngine({ cmd: 'cancel' }) }));

  // Референс из бестекстурной модели: глубина вида -> выбранный генератор.
  ipcMain.handle('reference:generate', async (_event, request) => {
    try {
      if (!request || typeof request.mesh !== 'string') {
        return { ok: false, error: 'Open a 3D model first' };
      }
      if (!fsSync.existsSync(request.mesh)) return { ok: false, error: `Model file not found: ${request.mesh}` };
      const prompt = typeof request.prompt === 'string' ? request.prompt.trim() : '';
      if (!prompt) return { ok: false, error: 'Enter a prompt for reference generation' };
      const generator = request.generator === undefined ? 'zimage' : request.generator;
      if (generator !== 'zimage' && generator !== 'qwen') {
        return { ok: false, error: 'Unknown reference generator' };
      }

      startEngine();
      if (!engine.proc) return { ok: false, error: 'Engine is not running' };
      engine.stopping = false;

      const ok = sendEngine({
        cmd: 'generate_reference',
        mesh: request.mesh,
        generator,
        view: typeof request.view === 'string' && request.view ? request.view : 'front',
        prompt,
        seed: Number.isFinite(Number(request.seed)) ? Math.max(0, Math.round(Number(request.seed))) : 0,
        camera: request.camera && Array.isArray(request.camera.position) && Array.isArray(request.camera.quaternion)
          ? { position: request.camera.position.slice(0, 3), quaternion: request.camera.quaternion.slice(0, 4) }
          : undefined,
        options: request.options && typeof request.options === 'object' ? request.options : {}
      });
      if (!ok) return { ok: false, error: 'Could not send task to engine' };
      return { ok: true };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  // Локальная ретушь: вид + маска (PNG в dataURL) -> Qwen Image 2.1 Turbo inpaint.
  ipcMain.handle('retouch:generate', async (_event, request) => {
    try {
      if (!request || typeof request !== 'object') return { ok: false, error: 'Invalid retouch request' };
      const id = String(request.id || '');
      if (!/^[\w.-]{1,80}$/.test(id)) return { ok: false, error: 'Invalid retouch task ID' };
      const prompt = typeof request.prompt === 'string' ? request.prompt.trim() : '';
      const hasReference = typeof request.referencePath === 'string' && request.referencePath.length > 0;
      if (!prompt && !hasReference) {
        return { ok: false, error: 'Describe the selected area or attach a reference' };
      }
      const png = /^data:image\/png;base64,([A-Za-z0-9+/=\r\n]+)$/;
      for (const [key, label] of [['viewDataUrl', 'view'], ['maskDataUrl', 'mask']]) {
        const value = request[key];
        if (typeof value !== 'string' || !png.test(value)) {
          return { ok: false, error: `Could not send ${label}: PNG required` };
        }
        if (value.length > 32 * 1024 * 1024) return { ok: false, error: `Image is too large (${label})` };
      }
      if (request.depthDataUrl != null
          && (typeof request.depthDataUrl !== 'string' || !png.test(request.depthDataUrl))) {
        return { ok: false, error: 'Could not send depth map: PNG required' };
      }
      if (typeof request.depthDataUrl === 'string' && request.depthDataUrl.length > 32 * 1024 * 1024) {
        return { ok: false, error: 'Image is too large (depth map)' };
      }

      const dir = path.join(CACHE_DIR, 'retouch', 'requests', id);
      await fs.mkdir(dir, { recursive: true });
      const viewPath = path.join(dir, 'view.png');
      const maskPath = path.join(dir, 'mask.png');
      await fs.writeFile(viewPath, Buffer.from(request.viewDataUrl.split(',')[1], 'base64'));
      await fs.writeFile(maskPath, Buffer.from(request.maskDataUrl.split(',')[1], 'base64'));
      let depthPath = null;
      if (typeof request.depthDataUrl === 'string') {
        depthPath = path.join(dir, 'depth.png');
        await fs.writeFile(depthPath, Buffer.from(request.depthDataUrl.split(',')[1], 'base64'));
      }

      // Необязательный референс для правки (уходит в Qwen как <image2>).
      let referencePath = undefined;
      if (typeof request.referencePath === 'string' && request.referencePath) {
        referencePath = request.referencePath;
        const ext = path.extname(referencePath).toLowerCase();
        if (!IMAGE_EXTENSIONS.has(ext)) {
          return { ok: false, error: 'Retouch reference must be png, jpg, jpeg, webp, bmp, or tif' };
        }
        if (!fsSync.existsSync(referencePath)) {
          return { ok: false, error: `Reference file not found: ${referencePath}` };
        }
        const refStats = await fs.stat(referencePath);
        if (!refStats.isFile()) return { ok: false, error: 'Retouch reference path is not a file' };
        if (refStats.size > MAX_IMAGE_BYTES) return { ok: false, error: 'Retouch reference is too large (over 64 MB)' };
      }

      startEngine();
      if (!engine.proc) return { ok: false, error: 'Engine is not running' };
      engine.stopping = false;

      const ok = sendEngine({
        cmd: 'retouch',
        id,
        view: viewPath,
        mask: maskPath,
        depth: depthPath,
        reference: referencePath,
        prompt: prompt.slice(0, 1500),
        seed: Number.isFinite(Number(request.seed)) ? Math.max(0, Math.round(Number(request.seed))) : 0,
        steps: Number.isFinite(Number(request.steps)) ? Math.max(1, Math.min(40, Math.round(Number(request.steps)))) : 8,
        size: Number.isFinite(Number(request.size)) ? Math.max(512, Math.min(1536, Math.round(Number(request.size)))) : 1024,
        context: Number.isFinite(Number(request.context)) ? Number(request.context) : 1.6,
        negative_prompt: typeof request.negative_prompt === 'string' ? request.negative_prompt : ''
      });
      if (!ok) return { ok: false, error: 'Could not send retouch task to engine' };
      return { ok: true, id };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  // Сохранение ретуши: новый атлас PNG -> новый GLB (исходный не перезаписывается).
  ipcMain.handle('retouch:export', async (_event, request) => {
    try {
      if (!request || typeof request !== 'object') return { ok: false, error: 'Invalid save request' };
      const id = String(request.id || '');
      if (!/^[\w.-]{1,80}$/.test(id)) return { ok: false, error: 'Invalid save ID' };
      const sourceGlb = typeof request.sourceGlb === 'string' ? request.sourceGlb : '';
      if (!sourceGlb || !path.isAbsolute(sourceGlb) || path.extname(sourceGlb).toLowerCase() !== '.glb') {
        return { ok: false, error: 'Source file must be a .glb' };
      }
      if (!fsSync.existsSync(sourceGlb)) return { ok: false, error: `Source GLB not found: ${sourceGlb}` };
      if (typeof request.atlasDataUrl !== 'string' || !/^data:image\/png;base64,[A-Za-z0-9+/=]+$/.test(request.atlasDataUrl)) {
        return { ok: false, error: 'Could not send atlas PNG' };
      }
      // 8192² PNG в base64 может быть в десятки МБ — запас 256 МБ.
      if (request.atlasDataUrl.length > 256 * 1024 * 1024) return { ok: false, error: 'Atlas PNG is too large' };

      const dir = path.join(CACHE_DIR, 'retouch', 'exports', id);
      await fs.mkdir(dir, { recursive: true });
      const atlasPath = path.join(dir, 'atlas.png');
      await fs.writeFile(atlasPath, Buffer.from(request.atlasDataUrl.split(',')[1], 'base64'));

      startEngine();
      if (!engine.proc) return { ok: false, error: 'Engine is not running' };
      engine.stopping = false;

      const outputDir = typeof request.outputDir === 'string' && request.outputDir
        ? request.outputDir
        : path.join(DATA_ROOT, 'output');
      const ok = sendEngine({
        cmd: 'export_retouch',
        id,
        source_glb: sourceGlb,
        atlas_png: atlasPath,
        output_dir: outputDir
      });
      if (!ok) return { ok: false, error: 'Could not send save task to engine' };
      return { ok: true, id };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  ipcMain.handle('dialog:pick-image', async (event) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    const result = await dialog.showOpenDialog(win, {
      title: 'Choose Reference Image',
      buttonLabel: 'Choose',
      properties: ['openFile'],
      filters: [
        { name: 'Images (*.png, *.jpg, *.jpeg, *.webp, *.bmp, *.tif)', extensions: ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff'] },
        { name: 'All Files', extensions: ['*'] }
      ]
    });
    if (result.canceled || result.filePaths.length === 0) return null;
    return result.filePaths[0];
  });

  ipcMain.handle('dialog:pick-dir', async (event, defaultPath) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    const result = await dialog.showOpenDialog(win, {
      title: 'Output Folder',
      buttonLabel: 'Choose',
      defaultPath: typeof defaultPath === 'string' && defaultPath ? defaultPath : path.join(DATA_ROOT, 'output'),
      properties: ['openDirectory', 'createDirectory']
    });
    if (result.canceled || result.filePaths.length === 0) return null;
    return result.filePaths[0];
  });

  ipcMain.handle('image:read', async (_event, filePath) => {
    try {
      return { ok: true, dataUrl: await readImageDataUrl(filePath) };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  ipcMain.handle('shell:show', async (_event, targetPath) => {
    try {
      if (typeof targetPath !== 'string' || !targetPath) return { ok: false, error: 'Empty path' };
      const stats = await fs.stat(targetPath);
      if (stats.isDirectory()) await shell.openPath(targetPath);
      else shell.showItemInFolder(targetPath);
      return { ok: true };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  /** Диалог сохранения и запись PNG (атлас из просмотрщика). */
  ipcMain.handle('png:save', async (event, payload) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    const result = await dialog.showSaveDialog(win, {
      title: 'Save PNG',
      defaultPath: String(payload?.name || 'image.png'),
      filters: [{ name: 'PNG', extensions: ['png'] }]
    });
    if (result.canceled || !result.filePath) return { ok: false, canceled: true };

    const bytes = Buffer.from(String(payload?.dataUrl || '').split(',')[1] ?? '', 'base64');
    if (bytes.length === 0) return { ok: false, error: 'Nothing to save' };

    try {
      await fs.writeFile(result.filePath, bytes);
      return { ok: true, path: result.filePath };
    } catch (error) {
      return { ok: false, error: error.message };
    }
  });

  createWindow();
  // Прогреваем движок заранее: загрузка библиотек ComfyUI/torch занимает ~6–35 с.
  startEngine();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('before-quit', () => {
  app.isQuitting = true;
  stopEngine();
});

app.on('window-all-closed', () => {
  app.quit();
});
