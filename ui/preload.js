'use strict';

/** Мост между рендерером и главным процессом. Только нужные вызовы, без Node API. */

const { contextBridge, ipcRenderer, webUtils } = require('electron');

contextBridge.exposeInMainWorld('app', {
  openDialog: () => ipcRenderer.invoke('model:open'),
  readModel: (filePath) => ipcRenderer.invoke('model:read', filePath),
  listModels: (dirPath) => ipcRenderer.invoke('model:list', dirPath),
  getModelsDir: () => ipcRenderer.invoke('models:get-dir'),
  pickModelsDir: () => ipcRenderer.invoke('models:pick-dir'),
  getComfyDir: () => ipcRenderer.invoke('comfy:get-dir'),
  pickComfyDir: () => ipcRenderer.invoke('comfy:pick-dir'),
  getPythonPath: () => ipcRenderer.invoke('python:get-path'),
  pickPythonPath: () => ipcRenderer.invoke('python:pick-file'),
  startupModel: () => ipcRenderer.invoke('model:startup'),

  // UltraTex-движок (Python-процесс в главном процессе).
  engineStatus: () => ipcRenderer.invoke('engine:status'),
  memoryStatus: () => ipcRenderer.invoke('system:memory'),
  clearCache: () => ipcRenderer.invoke('cache:clear'),
  engineStart: (request) => ipcRenderer.invoke('engine:start', request),
  engineCancel: () => ipcRenderer.invoke('engine:cancel'),
  generateReference: (request) => ipcRenderer.invoke('reference:generate', request),
  generateRetouch: (request) => ipcRenderer.invoke('retouch:generate', request),
  exportRetouch: (request) => ipcRenderer.invoke('retouch:export', request),
  onEngineEvent: (callback) => {
    const handler = (_event, payload) => callback(payload);
    ipcRenderer.on('engine:event', handler);
    return () => ipcRenderer.removeListener('engine:event', handler);
  },

  pickImage: () => ipcRenderer.invoke('dialog:pick-image'),
  pickDir: (defaultPath) => ipcRenderer.invoke('dialog:pick-dir', defaultPath),
  readImage: (filePath) => ipcRenderer.invoke('image:read', filePath),
  showInFolder: (targetPath) => ipcRenderer.invoke('shell:show', targetPath),
  setRetouchUnsaved: (unsaved) => ipcRenderer.send('retouch:unsaved', !!unsaved),

  savePng: (payload) => ipcRenderer.invoke('png:save', payload),
  // Файл из перетаскивания: путь к нему (File.path в Electron удалён).
  pathForFile: (file) => {
    try {
      return webUtils.getPathForFile(file) || null;
    } catch {
      return null;
    }
  },
  versions: {
    electron: process.versions.electron,
    chrome: process.versions.chrome,
    three: 'see Model tab'
  }
});
