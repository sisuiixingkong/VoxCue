@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "ELECTRON_CACHE=%~dp0.cache\electron"
set "electron_config_cache=%~dp0.cache\electron"
set "NPM_CONFIG_CACHE=%~dp0.cache\npm"
set "SPEECH_MODEL_DIR=%~dp0models"
set "SPEECH_NO_UPDATE_CHECK=1"
if not exist "dist\index.html" (
  echo 首次启动正在构建界面...
  call npm run build
)
start "" "node_modules\electron\dist\electron.exe" .
