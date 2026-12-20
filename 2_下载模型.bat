@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title 下载漫画 AI 汉化模型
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
echo 正在下载所需 AI 模型到 .\models（支持断点续传）...
"%PY_EXE%" %PY_ARGS% download_models.py
if errorlevel 1 (
    echo.
    echo [错误] 模型下载未完成，可重新双击本脚本断点续传。
    pause
    exit /b 1
)
pause
goto :eof

:try_py
if defined PY_EXE goto :eof
"%~1" --version >nul 2>nul
if not errorlevel 1 set "PY_EXE=%~1"
goto :eof
