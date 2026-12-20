@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title 清理个人配置以便分发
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
echo 正在清空 config.yaml 中的个人 API Key、硬件指纹、历史目录记录与临时缓存...
"%PY_EXE%" %PY_ARGS% -c "from comic_tl.config import load_raw_config_dict, save_config_dict; c=load_raw_config_dict(); c['translator']['openai_api_key']=''; c['hardware_fingerprint']=''; c['auto_hardware_profile']=True; save_config_dict(c); print('已清空 API Key 与硬件指纹（对方首次启动将自动匹配硬件）。')"
if exist ".ui_state.json" del /f /q ".ui_state.json"
for /d /r %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d"
echo 清理完成！现在可以安全复制或压缩本目录分发给他人。
pause
goto :eof

:try_py
if defined PY_EXE goto :eof
"%~1" --version >nul 2>nul
if not errorlevel 1 set "PY_EXE=%~1"
goto :eof
