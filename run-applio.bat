@echo off
setlocal
cd /d "%~dp0"

if /i "%cd%"=="C:\Windows\System32" (
    color 0C
    echo Applio does not require administrator permissions and should be run as a regular user.
    echo.
    pause
    exit /b 1
)

for %%F in ("%~dp0.") do set "folder_name=%%~nF"
title %folder_name%
set "PYTHONNOUSERSITE=1"

rem Usage: run-applio.bat [run|install|tensorboard|update]
set "choice=%~1"
if not "%choice%"=="" goto :dispatch

rem First launch: no environment yet, so install and then start Applio.
if not exist "env\python.exe" if exist "assets\scripts\install.bat" (
    echo No installation detected. Installing Applio...
    echo.
    call "assets\scripts\install.bat" || exit /b 1
    goto :run
)

:menu
echo Applio
echo.
echo   1^) Run Applio ^(default^)
echo   2^) Reinstall
echo   3^) Tensorboard
echo   4^) Update
echo.
set "choice=1"
set /p "choice=Select an option [1]: "

:dispatch
if /i "%choice%"=="1" goto :run
if /i "%choice%"=="run" goto :run
if /i "%choice%"=="2" goto :install
if /i "%choice%"=="install" goto :install
if /i "%choice%"=="reinstall" goto :install
if /i "%choice%"=="3" goto :tensorboard
if /i "%choice%"=="tensorboard" goto :tensorboard
if /i "%choice%"=="4" goto :update
if /i "%choice%"=="update" goto :update
echo Unknown option: %choice%
echo.
goto :menu

:require_env
if exist "env\python.exe" exit /b 0
echo The environment is not installed. Choose "Install" first.
pause
exit /b 1

:run
call :require_env || exit /b 1
echo Applio is starting, please wait...
env\python.exe app.py --open
echo.
pause
exit /b 0

:install
if not exist "assets\scripts\install.bat" (
    echo The installer is not included in this build.
    pause
    exit /b 1
)
if exist "env" (
    set "confirm=n"
    set /p "confirm=This deletes the current environment and installs it again. Continue? [y/N]: "
    call :confirm_reinstall || exit /b 0
)
call "assets\scripts\install.bat"
exit /b %errorlevel%

:confirm_reinstall
if /i not "%confirm%"=="y" exit /b 1
rmdir /s /q "env"
exit /b 0

:tensorboard
call :require_env || exit /b 1
env\python.exe core.py tensorboard
echo.
pause
exit /b 0

:update
rem The updater may replace this file, so hand off inside one parsed block.
(
    call "%~dp0run-updater.bat"
    exit /b
)
