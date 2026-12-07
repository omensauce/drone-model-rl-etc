@echo off
rem Trail tracking demo launcher (Windows). Run from anywhere:
rem   demo.bat --list ^| demo.bat sim ^| demo.bat realsense --bottom SERIAL [--front SERIAL]
rem Python: %TRAIL_PYTHON% if set, otherwise "py -3.12". Optional local package folders
rem .notebook-opencv4 / .notebook-deps next to this file are put on PYTHONPATH when present.
set "ROOT=%~dp0"
set "PYTHONPATH=%ROOT%"
if exist "%ROOT%.notebook-opencv4" set "PYTHONPATH=%ROOT%.notebook-opencv4;%PYTHONPATH%"
if exist "%ROOT%.notebook-deps" set "PYTHONPATH=%PYTHONPATH%;%ROOT%.notebook-deps"
set "PYTHONWARNINGS=ignore"
set "PYTHONIOENCODING=utf-8"
pushd "%ROOT%"
if defined TRAIL_PYTHON ("%TRAIL_PYTHON%" demo_realsense.py %*) else (py -3.12 demo_realsense.py %*)
popd
