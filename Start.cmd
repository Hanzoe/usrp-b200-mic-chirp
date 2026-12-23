@echo off
setlocal
cd /d "%~dp0"
if defined CONDA_PREFIX if not defined UHD_IMAGES_DIR set "UHD_IMAGES_DIR=%CONDA_PREFIX%\Library\share\uhd\images"
python mic.py
if errorlevel 1 pause
