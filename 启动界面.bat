@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title 漫画 AI 自动汉化工具
set "PY_EXE="
set "PY_ARGS="
for /f "delims=" %%p in ('where python 2^>nul') do call :try_py "%%p"
if not defined PY_EXE if exist "%USERPROFILE%\miniconda3\python.exe" call :try_py "%USERPROFILE%\miniconda3\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\anaconda3\python.exe" call :try_py "%USERPROFILE%\anaconda3\python.exe"
if not defined PY_EXE (
    py -3 --version >nul 2>nul
    if not errorlevel 1 (
        set "PY_EXE=py"
        set "PY_ARGS=-3"
    )
)
if not defined PY_EXE (
    echo [错误] 未检测到可用的 Python（3.10~3.13），请先安装 Python 或 Miniconda。
    pause
    exit /b 1
)
echo 正在启动可视化界面，请勿关闭本窗口...
"%PY_EXE%" %PY_ARGS% app.py %*
if errorlevel 1 (
    echo.
    echo [错误] 启动失败，请确认已安装 Python 与依赖（可先双击 1_安装依赖.bat）。
    pause
    exit /b 1
)
goto :eof

:try_py
if defined PY_EXE goto :eof
"%~1" --version >nul 2>nul
if not errorlevel 1 set "PY_EXE=%~1"
goto :eof
