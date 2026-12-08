# Detector de objetos con webcam y TensorFlow Lite

Detecta en tiempo real estas 7 clases:

- Persona
- Botella
- Silla
- Laptop
- Mouse
- Teclado
- Celular

## Requisitos

```powershell
pip install -r requirements.txt
```

En este equipo TensorFlow 2.15 no funciona con NumPy 2.x, por eso se usa
`ai-edge-litert`, el runtime actual de TensorFlow Lite.

## Modelo

Los archivos ya están en `modelos/`:

- `detect.tflite`: SSD MobileNet V1 cuantizado (COCO, entrada 300x300).
- `labelmap.txt`: nombres de las clases.

## Uso

```powershell
# Webcam
python deteccion_objetos.py

# Ver todas las predicciones crudas (útil para el celular)
python deteccion_objetos.py --debug

# Probar con una imagen
python deteccion_objetos.py --image foto.jpg --debug

# Guardar el resultado de una imagen
python deteccion_objetos.py --image foto.jpg --save resultado.jpg

# Otra cámara o vista espejo
python deteccion_objetos.py --camera 1 --flip

# Detectar cada 50 ms (20 veces por segundo) o en cada frame
python deteccion_objetos.py --delay 50
python deteccion_objetos.py --delay 0
```

Teclas: `Q` o `ESC` para salir.

## Delay de detección

La cámara se muestra en todos los frames, pero el modelo se ejecuta cada
`--delay` milisegundos (por defecto **100 ms**). Entre análisis se reutiliza la
última detección, así la imagen se ve fluida y no se desperdicia CPU.

- `--delay 0`: analiza cada frame (máxima reactividad).
- `--delay 50`: 20 detecciones por segundo.
- `--delay 100`: 10 detecciones por segundo (equilibrio recomendado).
- `--delay 250`: 4 detecciones por segundo (menos CPU).

## Umbrales por clase

Para mejorar la detección de los 7 objetos se usan umbrales distintos:

| Clase | Umbral |
|---|---:|
| Persona | 0.50 |
| Botella | 0.35 |
| Silla | 0.40 |
| Laptop | 0.45 |
| Mouse | 0.35 |
| Teclado | 0.40 |
| Celular | 0.30 |

- Para cambiar solo el celular: `--phone-threshold 0.25`.
- Para forzar un umbral global: `--threshold 0.40`.
- La ventana muestra un panel con el conteo de las 7 clases.

## Si no detecta el celular

1. Ejecuta con `--debug` y observa si aparece `ID 76 | cell phone`.
2. Si aparece con confianza baja, baja solo el umbral del celular:

   ```powershell
   python deteccion_objetos.py --phone-threshold 0.20 --debug
   ```

3. Acerca el celular, mantén la pantalla encendida y evita fondos con pantallas
   o monitores parecidos.
4. El modelo puede confundir el celular con `remote` o `book`; el modo debug
   muestra la clase real que está prediciendo.
5. Si una pantalla de laptop se detecta como celular, sube solo ese umbral:

   ```powershell
   python deteccion_objetos.py --phone-threshold 0.60
   ```

## Rendimiento

La inferencia tarda aproximadamente 10 ms en este equipo. Con `--delay 100`
el modelo se ejecuta 10 veces por segundo y la cámara se sigue mostrando a su
FPS normal, reutilizando la última detección entre análisis.

## Nota sobre los IDs

Este modelo devuelve IDs **0-based**. Por eso el código elimina la primera
línea `???` del labelmap antes de buscar los nombres. Así:

- `0` = persona
- `43` = botella
- `61` = silla
- `72` = laptop
- `73` = mouse
- `75` = teclado
- `76` = celular

## Versión web (YOLO)

La carpeta `web/` ya no usa COCO-SSD: ahora ejecuta **YOLO26m** (máxima precisión
en tiempo real) con **ONNX Runtime Web** sobre WebGPU, y cae a **YOLO26n** cuando
solo hay WASM. Está pensada para detectar mejor personas y objetos pequeños como
el celular o el mouse. La escena 3D usa un tema neón oscuro (cian, magenta, lima y
violeta) y la experiencia entra sola a los 5 segundos de abrir la página.

```bash
# Servir la versión web
./run_web_mac.sh        # macOS: servidor + navegador
python -m http.server 8000
```

Abre `http://localhost:8000/web/`. Si WebGPU falla, prueba
`http://localhost:8000/web/?yolo=wasm`. Puedes elegir el modelo con
`?model=m`, `?model=s` o `?model=n`, o desde el selector **MODELO** de la
interfaz. Más detalles en `web/README.md`.
