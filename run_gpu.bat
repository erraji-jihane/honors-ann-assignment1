@echo off
rem sets up python packages, trains on the gpu, makes figures
cd /d "%~dp0"

python --version || (echo Install Python 3.12 from python.org and tick "Add to PATH". & goto end)
if not exist .venv python -m venv .venv || goto fail
set PY=.venv\Scripts\python.exe
set CHECK=%PY% -c "import torch; x=torch.ones(8,device='cuda'); print((x*2).sum().item(), torch.cuda.get_device_name(0))"

%CHECK% >nul 2>&1 && goto train
%PY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto fail
%PY% -m pip install numpy matplotlib || goto fail
%CHECK% && goto train
rem older cards need the older cuda build
%PY% -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126 || goto fail
%CHECK% || (echo No usable NVIDIA GPU. Update the NVIDIA driver and run again. & goto end)

:train
%CHECK% || goto fail
%PY% -u replication.py || goto fail
%PY% plot.py || goto fail
powershell -NoProfile -Command "Compress-Archive -Force -Path results,figures -DestinationPath send_back.zip"
echo.
echo DONE. Copy send_back.zip back to the first computer.
goto end

:fail
echo.
echo Something failed. Take a photo of the messages above.
:end
pause
