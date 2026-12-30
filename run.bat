@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist "ui\node_modules\electron\dist\electron.exe" (
  echo First run: installing UI dependencies, please wait...
  pushd ui
  call npm install --no-audit --no-fund
  if errorlevel 1 goto fail
  popd
)

pushd ui
call npm run build
if errorlevel 1 goto fail
echo Starting Asset Texturing Studio...
"node_modules\electron\dist\electron.exe" . %*
popd
goto end

:fail
echo.
echo ERROR: UI build failed. Read the messages above.
pause

:end
endlocal
