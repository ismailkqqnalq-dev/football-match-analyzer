@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python bulunamadi. Lutfen Python 3.10 veya uzerini kurun ^(python.org^).
  pause
  exit /b 1
)
echo SahaLens baslatiliyor, lutfen bekleyin...
%PY% utils\start_ui.py
if errorlevel 1 (
  echo.
  echo SahaLens baslatilamadi. Gerekli paketler eksik olabilir:
  echo   pip install -r requirements.txt
  pause
  exit /b 1
)
pause
