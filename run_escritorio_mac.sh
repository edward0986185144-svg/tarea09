#!/usr/bin/env bash
# Ejecuta el detector de escritorio (webcam + TFLite) en macOS.
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "No existe el entorno .venv."
  echo "Créalo con:"
  echo "  ~/.local/bin/python3.12 -m venv .venv"
  echo "  .venv/bin/python -m pip install -r requirements.txt"
  exit 1
fi

exec .venv/bin/python deteccion_objetos.py "$@"
