# Releasing

The Windows x64 build uses electron-builder's NSIS web target. ComfyUI, Python,
and model weights are not part of the installer.

1. Set the version in `ui/package.json`.
2. From `ui`, run:

   ```powershell
   npm ci
   npm run dist:web
   ```

3. Create a GitHub Release tagged `v<version>` and upload the generated
   `Asset-Texturing-Studio-Setup.exe`, matching `*.nsis.7z` application package,
   and `latest.yml` from `release/nsis-web`.

The small Setup.exe downloads that matching package from the GitHub Release.
Do not publish the Setup.exe alone; it will have no application payload to fetch.
`dist:web` uses `--publish never`, so it only builds artifacts locally.

The installer is currently unsigned. Windows SmartScreen may show a publisher
warning until a code-signing certificate is configured.
