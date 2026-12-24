@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  py -3.11 -m venv .venv
  if errorlevel 1 goto fail
)
if not exist ".venv\installed-v3" (
  "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 goto fail
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 goto fail
  "%PY%" -c "import torch, ultralytics, cv2, paddleocr"
  if errorlevel 1 goto fail
  echo OK > ".venv\installed-v3"
)
"%PY%" NutritionOCR_v3.pyz --port 8767
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python 3.11 x64, network, port 8767 and the error above.
pause
exit /b 1
