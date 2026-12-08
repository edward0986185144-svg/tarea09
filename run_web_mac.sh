#!/usr/bin/env bash
# Sirve la versión web 3D y abre el navegador en macOS.
cd "$(dirname "$0")"

PORT="${PORT:-8000}"

echo "Servidor web en: http://127.0.0.1:$PORT/web/"
echo "Presiona Ctrl+C para detener."
echo

( sleep 1; open "http://127.0.0.1:$PORT/web/" ) &

exec python3 -m http.server "$PORT" --bind 127.0.0.1
