@echo off
setlocal
cd /d "%~dp0..\.."
title Applio Installer
set "ENV_DIR=%CD%\env"
set "CONDA_DIR=%USERPROFILE%\Miniconda3"
where cargo >nul 2>nul || (
    echo Install Rust 1.92 or newer for MSVC and Visual Studio C++ Build Tools, then restart this installer.
    goto :error
)
if not exist "%CONDA_DIR%\Scripts\conda.exe" (
    echo Installing Miniconda for this user...
    powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://repo.anaconda.com/miniconda/Miniconda3-py312_25.11.1-1-Windows-x86_64.exe' -OutFile '%TEMP%\applio-miniconda.exe'" || goto :error
    start /wait "" "%TEMP%\applio-miniconda.exe" /InstallationType=JustMe /RegisterPython=0 /S /D=%CONDA_DIR%
    if errorlevel 1 goto :error
    del "%TEMP%\applio-miniconda.exe"
)
if not exist "%ENV_DIR%\python.exe" (
    "%CONDA_DIR%\Scripts\conda.exe" create --no-shortcuts -y --prefix "%ENV_DIR%" python=3.12 || goto :error
)
call "%CONDA_DIR%\condabin\conda.bat" activate "%ENV_DIR%" || goto :error
python -m pip install uv || goto :error
if not defined UV_TORCH_BACKEND set "UV_TORCH_BACKEND=auto"
set "REQUIREMENTS=requirements.txt"
if /i "%~1"=="--cli" set "REQUIREMENTS=requirements-engine.txt"
uv pip install --python "%ENV_DIR%\python.exe" -r "%REQUIREMENTS%" || goto :error
set "PATH=%ENV_DIR%\Lib\site-packages\torch\lib;%PATH%"
set "CARGO_FLAGS="
if "%APPLIO_HEADLESS%"=="1" set "CARGO_FLAGS=--no-default-features"
if "%APPLIO_ASIO%"=="1" set "CARGO_FLAGS=--features asio"
cargo build --release --locked %CARGO_FLAGS% || goto :error
if not defined CARGO_TARGET_DIR set "CARGO_TARGET_DIR=target"
"%CARGO_TARGET_DIR%\release\applio.exe" --version || goto :error
echo Applio installed. Run run-applio.bat cli --help for CLI options.
if not defined CI pause
exit /b 0

:error
echo Applio installation failed. See the details above.
if not defined CI pause
exit /b 1
