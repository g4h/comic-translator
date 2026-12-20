@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title 安装漫画 AI 汉化依赖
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
echo === 1. 安装 CUDA 版 PyTorch（如已安装可跳过或自动复用）===
"%PY_EXE%" %PY_ARGS% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo.
    echo [警告] CUDA 版 PyTorch 安装失败，可稍后重试或改用 CPU 版。
)
echo.
echo === 2. 安装其余依赖 ===
"%PY_EXE%" %PY_ARGS% -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [错误] 依赖安装失败，请检查上方报错信息。
    pause
    exit /b 1
)
echo.
echo 安装完成！如 models 目录为空，请继续双击「2_下载模型.bat」。
pause
goto :eof

:try_py
if defined PY_EXE goto :eof
"%~1" --version >nul 2>nul
if not errorlevel 1 set "PY_EXE=%~1"
goto :eof
