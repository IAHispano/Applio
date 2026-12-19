@echo off
setlocal
cd /d "%~dp0"
title Applio
set "PYTHONNOUSERSITE=1"
set "choice=%~1"
if defined choice goto dispatch
if not exist "env\python.exe" (
    call "assets\scripts\install.bat" || exit /b 1
    goto run
)
echo Applio
echo   1^) Run Gradio
echo   2^) Install or update dependencies
echo   3^) TensorBoard
echo   4^) Update
set "choice=1"
set /p "choice=Select an option [1]: "
:dispatch
if /i "%choice%"=="2" goto install
if /i "%choice%"=="install" goto install
if /i "%choice%"=="reinstall" goto install
if /i "%choice%"=="4" goto update
if /i "%choice%"=="update" goto update
:run
if not exist "env\python.exe" (
    echo Run run-applio.bat install first.
    exit /b 1
)
set "PATH=%CD%\env;%CD%\env\Scripts;%CD%\env\Library\bin;%CD%\env\Lib\site-packages\torch\lib;%PATH%"
if /i "%choice%"=="3" goto tensorboard
if /i "%choice%"=="tensorboard" goto tensorboard
if /i "%choice%"=="cli" goto cli
if not exist "env\Lib\site-packages\gradio" (
    echo Run run-applio.bat install to add Gradio.
    exit /b 1
)
if /i "%choice%"=="run" goto explicit
if /i "%choice%"=="1" goto explicit
env\python.exe app.py --open %*
exit /b %errorlevel%
:explicit
env\python.exe app.py --open %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%
:install
call "assets\scripts\install.bat" "%~2"
exit /b %errorlevel%
:tensorboard
env\python.exe core.py tensorboard %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%
:cli
env\python.exe -c "import sys,frontend.applio_engine as a; a.launch_cli(*sys.argv[2:])" %*
exit /b %errorlevel%
:update
call "run-updater.bat"
exit /b %errorlevel%
