@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "BOOT_PY=%LOCALAPPDATA%\LocalModelLearning\transformers\Scripts\python.exe"
if not exist "%BOOT_PY%" set "BOOT_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%BOOT_PY%" goto missing
"%BOOT_PY%" -u "%~dp0launch.py" --stop
if errorlevel 1 goto failed
exit /b 0

:missing
echo 找不到 AgentLab 的启动 Python。
:failed
pause
exit /b 1
