# Entorno Web 3D Inmersivo — Detector de Objetos

Esta carpeta contiene la versión web inmersiva del detector. La cámara del navegador
alimenta un modelo **YOLO26m** (Ultralytics, exportado a ONNX y ejecutado con
**ONNX Runtime Web** sobre WebGPU, con WASM como respaldo) y cada objeto reconocido
se proyecta como una entidad 3D en la escena. Usa el mismo dominio COCO que el
`detect.tflite` local, pero YOLO26m es más preciso que YOLO26n/s y que el antiguo COCO-SSD.

## Clases detectadas

- Persona
- Botella
- Silla
- Laptop
- Mouse
- Teclado
- Celular

## Cómo ejecutar

La cámara requiere servir la página por HTTP (no abrir el archivo directamente).
Desde la raíz del proyecto:

```powershell
python -m http.server 8000
```

Luego abre en el navegador:

```
http://localhost:8000/web/
```

Haz clic en **"Entrar al entorno"** y concede permiso de cámara.

## Controles

- **Arrastrar**: orbitar la cámara 3D
- **Rueda del mouse**: acercar / alejar
- **Espacio**: pausar / reanudar detección
- **M**: activar/desactivar espejo
- **S**: capturar el rostro actual (si no hay cámara, abre una foto)
- **R**: guardar el rostro capturado con el nombre escrito
- **Umbral**: ajusta la confianza mínima de detección

## Registro de personas (S / R)

1. Inicia la cámara con **Entrar al entorno**.
2. Coloca a la persona al frente y presiona **S** (o el botón **Capturar**).
   Se analiza el rostro y aparece una miniatura.
3. Escribe el nombre en el campo de texto y presiona **R** (o **Guardar**).
4. A partir de ese momento, cuando esa persona aparezca en cámara su nombre se
   muestra en la caja 2D y en la etiqueta 3D.

También puedes usar **Cargar foto** para registrar a alguien desde un archivo de
imagen. Los rostros registrados se guardan en el navegador (`localStorage`) y, al
volver a entrar con personas ya registradas, el reconocimiento se prepara solo en
segundo plano. La primera vez se activa al usar **S** o **Cargar foto**. En ese
momento también se importan, si están disponibles por HTTP, las fotos de la carpeta
`rostros_conocidos/` del proyecto.

### Tamaño de los objetos

Las cajas de los objetos (botella, silla, laptop, mouse, teclado, celular) muestran
su **ancho × alto en píxeles**, por ejemplo `Botella 84×152px · 92%`. Las personas
muestran su nombre reconocido en lugar de las dimensiones.

## Rendimiento

La experiencia está optimizada para equipos modestos:

- La cámara se captura a **640×480** (antes 720p).
- La inferencia se hace sobre un canvas reducido a **320 px de ancho**.
- La detección se limita a **~9 FPS** y se adapta si la inferencia tarda más.
- El 3D usa materiales ligeros, sin luces por objeto, con menos partículas y
  sin desenfoques (`backdrop-filter`) en la interfaz.
- El render 3D limita la resolución de dibujado para no castigar pantallas grandes.
- El reconocimiento facial y sus modelos se cargan **solo cuando lo usas** (S/R o
  cargar foto) o automáticamente si ya hay personas guardadas, y se evalúan
  aproximadamente **1 vez por segundo**.

Si necesitas aún más fluidez, baja el **umbral de detección** o reduce el tamaño
de la ventana del navegador.

## Modelo de detección (YOLO26)

| Archivo | Contenido |
|---|---|
| `vendor/yolo/yolo26m.onnx` | YOLO26m de Ultralytics (COCO, 640×640, máxima precisión) |
| `vendor/yolo/yolo26s.onnx` | YOLO26s (COCO, 640×640, equilibrado) |
| `vendor/yolo/yolo26n.onnx` | YOLO26n (COCO, 640×640, respaldo rápido) |
| `vendor/yolo/coco-classes.json` | Las 80 clases COCO en orden |
| `vendor/ort/` | ONNX Runtime Web (WebGPU/WASM) y sus binarios |
| `yolo.js` | Letterbox, inferencia, decodificación y NMS |

- **YOLO26m** se usa por defecto cuando hay **WebGPU** (~120–160 ms por frame,
  mAP 52.6). Si solo hay WASM, se usa **YOLO26n** (~185 ms, mAP 40.9).
- El modelo corre a **640×640** con *letterbox* para no deformar la imagen.
- Las cajas se filtran a las 7 clases del proyecto y se aplica **NMS** por clase.
- Parámetros de URL:
  - `?model=m` fuerza YOLO26m (máxima precisión).
  - `?model=s` fuerza YOLO26s (equilibrado).
  - `?model=n` fuerza YOLO26n (más rápido).
  - `?yolo=wasm` fuerza el respaldo CPU.
- También puedes cambiar el modelo con el selector **MODELO** de la interfaz
  (se guarda en `localStorage`).
- Para regenerar los ONNX desde los pesos originales:

  ```bash
  yolo export model=yolo26m.pt format=onnx imgsz=640 simplify=True
  yolo export model=yolo26s.pt format=onnx imgsz=640 simplify=True
  yolo export model=yolo26n.pt format=onnx imgsz=640 simplify=True
  ```

  **Nota:** las herramientas de exportación (ultralytics, torch, onnx) se
  desinstalaron de `.venv` para ahorrar ~1 GB. Si necesitas regenerar los ONNX,
  vuelve a instalarlas con:

  ```bash
  .venv/bin/python -m pip install ultralytics onnx onnxruntime onnxslim
  ```

Los pesos vienen **preentrenados en COCO** (80 clases). Para mejorar la precisión
en tu entorno concreto (tu cuarto, tus objetos), hay que hacer *fine-tuning* con
fotos etiquetadas; el modelo actual no necesita reentrenarse para funcionar.

## Notas

- Todas las librerías y los pesos del modelo están en `web/vendor/` (funciona sin CDN).
- Las 7 clases corresponden a las mismas del proyecto Python (`modelos/detect.tflite`).
- Para la versión de escritorio con el modelo TFLite local, usa `deteccion_objetos.py`.
