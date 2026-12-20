@echo off
setlocal DisableDelayedExpansion
title Applio Updater
cd /d "%~dp0"
if not exist "bin\applio-update.exe" (
    echo Extract ApplioUpdater.zip into the compiled Applio folder first.
    exit /b 1
)
rem Run outside the installation so Windows allows replacing the updater itself.
set "work=%TEMP%\applio-update-%RANDOM%-%RANDOM%"
mkdir "%work%" || exit /b 1
copy /b "bin\applio-update.exe" "%work%\updater.exe" >nul || exit /b 1
rem Parse the whole tail before the updater replaces this running batch file.
(
    "%work%\updater.exe" %*
    call set "update_result=%%errorlevel%%"
    del "%work%\updater.exe"
    rmdir "%work%"
    if not defined CI pause
    call exit /b %%update_result%%
)
