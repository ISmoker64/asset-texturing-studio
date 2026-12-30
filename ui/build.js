'use strict';

/**
 * Сборка рендерера esbuild'ом (three.js ESM -> один модуль dist/viewer.bundle.js)
 * и копирование Draco-декодеров из node_modules в vendor/draco.
 */

const path = require('node:path');
const fs = require('node:fs');
const esbuild = require('esbuild');

const ROOT = __dirname;
const watch = process.argv.includes('--watch');

const dracoSource = path.join(ROOT, 'node_modules', 'three', 'examples', 'jsm', 'libs', 'draco');
const dracoTarget = path.join(ROOT, 'vendor', 'draco');

function copyTree(source, target) {
  fs.mkdirSync(target, { recursive: true });
  for (const entry of fs.readdirSync(source, { withFileTypes: true })) {
    const from = path.join(source, entry.name);
    const to = path.join(target, entry.name);
    if (entry.isDirectory()) copyTree(from, to);
    else fs.copyFileSync(from, to);
  }
}

function ensureDracoDecoders() {
  if (!fs.existsSync(dracoSource)) {
    console.warn('Не найден каталог Draco-декодеров: three не установлен?');
    return;
  }
  copyTree(dracoSource, dracoTarget);
}

async function main() {
  ensureDracoDecoders();

  const options = {
    entryPoints: [path.join(ROOT, 'src', 'viewer.js')],
    outfile: path.join(ROOT, 'dist', 'viewer.bundle.js'),
    bundle: true,
    format: 'esm', // import.meta.url внутри three должен оставаться рабочим
    target: 'es2022',
    platform: 'browser',
    sourcemap: 'linked',
    minify: false,
    legalComments: 'none',
    // esbuild пишет сводку в stderr, что в bat/cmd выглядит как ошибка;
    // вывод печатаем сами через console.log.
    logLevel: 'silent'
  };

  if (watch) {
    const context = await esbuild.context(options);
    await context.watch();
    console.log('Сборка в режиме наблюдения...');
    return;
  }

  const started = Date.now();
  await esbuild.build(options);
  console.log(`dist/viewer.bundle.js собран за ${Date.now() - started} мс`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
