@echo off
setlocal
title Applio

if not exist env (
    echo Please run 'run-applio.bat' and choose Install first to set up the environment.
    pause
    exit /b 1
)

set HIP_VISIBLE_DEVICES="0"
set ZLUDA_COMGR_LOG_LEVEL=1
SET DISABLE_ADDMM_CUDA_LT=1
zluda\zluda.exe -- env\python.exe app.py --open
echo.
pause