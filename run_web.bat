@echo off
echo Iniciando servidor web para el Detector 3D...
echo.
echo Abre en tu navegador: http://localhost:8000/web/
echo.
echo Presiona Ctrl+C para detener.
echo.
cd /d "%~dp0"
python -m http.server 8000
