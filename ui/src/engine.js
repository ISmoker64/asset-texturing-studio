/**
 * Asset Texturing Studio engine client for the renderer.
 *
 * The Python process runs in main.js; events arrive through
 * window.app.onEngineEvent. This module provides small wrappers and formatting.
 */

const api = window.app && typeof window.app.engineStart === 'function' ? window.app : null;

export function available() {
  return !!api;
}

export async function start(request) {
  if (!api) throw new Error('The engine is available only in the Electron app');
  const answer = await api.engineStart(request);
  if (!answer || !answer.ok) throw new Error(answer?.error || 'Engine rejected the task');
  return answer;
}

export async function cancel() {
  if (!api) return { ok: false };
  try {
    return await api.engineCancel();
  } catch {
    return { ok: false };
  }
}

export async function generateReference(request) {
  if (!api || typeof api.generateReference !== 'function') {
    throw new Error('The engine is available only in the Electron app');
  }
  const answer = await api.generateReference(request);
  if (!answer || !answer.ok) throw new Error(answer?.error || 'Engine rejected the task');
  return answer;
}

export async function retouch(request) {
  if (!api || typeof api.generateRetouch !== 'function') {
    throw new Error('The engine is available only in the Electron app');
  }
  const answer = await api.generateRetouch(request);
  if (!answer || !answer.ok) throw new Error(answer?.error || 'Engine rejected the retouch task');
  return answer;
}

export async function exportRetouch(request) {
  if (!api || typeof api.exportRetouch !== 'function') {
    throw new Error('The engine is available only in the Electron app');
  }
  const answer = await api.exportRetouch(request);
  if (!answer || !answer.ok) throw new Error(answer?.error || 'Engine rejected the GLB save request');
  return answer;
}

export async function status() {
  if (!api) return null;
  try {
    return await api.engineStatus();
  } catch {
    return null;
  }
}

export function onEvent(callback) {
  if (!api || typeof api.onEngineEvent !== 'function') return () => {};
  return api.onEngineEvent(callback);
}

export async function pickImage() {
  return api?.pickImage ? api.pickImage() : null;
}

export async function pickDir(defaultPath) {
  return api?.pickDir ? api.pickDir(defaultPath) : null;
}

export async function modelsDirectory() {
  return api?.getModelsDir ? api.getModelsDir() : null;
}

export async function pickModelsDirectory() {
  return api?.pickModelsDir ? api.pickModelsDir() : { ok: false, error: 'Folder selection is unavailable' };
}

export async function comfyDirectory() {
  return api?.getComfyDir ? api.getComfyDir() : null;
}

export async function pickComfyDirectory() {
  return api?.pickComfyDir ? api.pickComfyDir() : { ok: false, error: 'Folder selection is unavailable' };
}

export async function pythonPath() {
  return api?.getPythonPath ? api.getPythonPath() : null;
}

export async function pickPythonPath() {
  return api?.pickPythonPath ? api.pickPythonPath() : { ok: false, error: 'File selection is unavailable' };
}

export async function readImage(filePath) {
  if (!api?.readImage) return { ok: false, error: 'File access is unavailable' };
  try {
    return await api.readImage(filePath);
  } catch (error) {
    return { ok: false, error: error?.message ?? String(error) };
  }
}

export async function showInFolder(targetPath) {
  if (!api?.showInFolder) return { ok: false };
  try {
    return await api.showInFolder(targetPath);
  } catch (error) {
    return { ok: false, error: error?.message ?? String(error) };
  }
}

export const PREVIEW_LABELS = {
  reference_2496: 'Reference 2496×2496',
  reference_mask: 'BiRefNet Mask',
  normal_views: 'G-buffer: Normals (6 views)',
  albedo_views: 'Albedo: 10 views',
  mr_views: 'Roughness / Metallic: 6 views',
  enhanced_views: 'Albedo after RealESR',
  base_color: 'Base Color (atlas)'
};

export function previewLabel(kind) {
  return PREVIEW_LABELS[kind] || kind || 'Preview';
}

export function formatDuration(seconds) {
  const total = Math.max(0, Math.round(Number(seconds) || 0));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return m > 0 ? `${m} min ${s} sec` : `${s} sec`;
}
