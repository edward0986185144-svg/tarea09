"""Deteccion frontal en tiempo real con OpenCV + TensorFlow Lite + Reconocimiento Facial.

Clases mostradas:
    Persona, Botella, Silla, Laptop, Mouse, Teclado y Celular.

Solo toma detecciones ubicadas casi al frente de la camara (--front-zone).

Uso:
    python deteccion_objetos.py
    python deteccion_objetos.py --front-zone 0.45
    python deteccion_objetos.py --phone-threshold 0.50
    python deteccion_objetos.py --image foto.jpg --debug
    python deteccion_objetos.py --camera 1 --flip
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError as error:
    raise SystemExit(
        "Falta el runtime de TensorFlow Lite. "
        "Instala las dependencias con: pip install -r requirements.txt"
    ) from error

try:
    import face_recognition
    FACE_REC_DISPONIBLE = True
except ImportError:
    face_recognition = None
    FACE_REC_DISPONIBLE = False

BASE_DIR = Path(__file__).resolve().parent
MODELO_POR_DEFECTO = BASE_DIR / "modelos" / "detect.tflite"
ETIQUETAS_POR_DEFECTO = BASE_DIR / "modelos" / "labelmap.txt"
ROSTROS_POR_DEFECTO = BASE_DIR / "rostros_conocidos"
VENTANA = "Detector de Objetos Frontal - TFLite"
FUENTE = cv2.FONT_HERSHEY_SIMPLEX

EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

NOMBRES_ES = {
    "person": "Persona",
    "bottle": "Botella",
    "chair": "Silla",
    "laptop": "Laptop",
    "mouse": "Mouse",
    "keyboard": "Teclado",
    "cell phone": "Celular",
}

COLORES = {
    "Persona": (0, 255, 0),
    "Botella": (255, 128, 0),
    "Silla": (0, 220, 255),
    "Laptop": (255, 0, 180),
    "Mouse": (180, 0, 255),
    "Teclado": (255, 120, 0),
    "Celular": (0, 255, 255),
}

UMBRALES_POR_CLASE = {
    "Persona": 0.48,
    "Botella": 0.32,
    "Silla": 0.38,
    "Laptop": 0.42,
    "Mouse": 0.30,
    "Teclado": 0.35,
    "Celular": 0.45,
}

NMS_POR_CLASE = {
    "Persona": (0.40, 0.65),
    "Botella": (0.45, 0.70),
    "Silla": (0.45, 0.70),
    "Laptop": (0.45, 0.70),
    "Mouse": (0.50, 0.75),
    "Teclado": (0.45, 0.70),
    "Celular": (0.45, 0.65),
}

ORDEN_CLASES = ["Persona", "Botella", "Silla", "Laptop", "Mouse", "Teclado", "Celular"]

HUD_ANCHO = 250
HUD_ALTO = 104


@dataclass
class Deteccion:
    clase: int
    puntaje: float
    x1: int
    y1: int
    x2: int
    y2: int
    identidad: str | None = None


@dataclass
class PistaTemporal:
    id_pista: int
    clase: int
    x1: int
    y1: int
    x2: int
    y2: int
    puntaje: float
    confirmaciones: int
    frames_perdidos: int
    confirmada: bool
    identidad: str | None = None


def _area(deteccion: Deteccion) -> int:
    return max(0, deteccion.x2 - deteccion.x1) * max(0, deteccion.y2 - deteccion.y1)


def _interseccion(a: Deteccion, b: Deteccion) -> int:
    ancho = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    alto = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return ancho * alto


def _iou_coords(
    ax1: int, ay1: int, ax2: int, ay2: int,
    bx1: int, by1: int, bx2: int, by2: int,
) -> float:
    ancho = max(0, min(ax2, bx2) - max(ax1, bx1))
    alto = max(0, min(ay2, by2) - max(ay1, by1))
    inter = max(0, ancho) * max(0, alto)
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _esta_casi_al_frente(
    deteccion: Deteccion,
    ancho_frame: int,
    alto_frame: int,
    front_zone: float = 0.45,
) -> bool:
    """Devuelve True si el centro del objeto cae dentro de la franja frontal central."""
    if ancho_frame <= 0 or alto_frame <= 0:
        return True
    cx = ((deteccion.x1 + deteccion.x2) * 0.5) / ancho_frame
    cy = ((deteccion.y1 + deteccion.y2) * 0.5) / alto_frame
    mitad_x = front_zone * 0.5
    if abs(cx - 0.5) > mitad_x:
        return False
    # Margen vertical generoso para objetos en mesa o frente a la camara
    if cy < 0.05 or cy > 0.95:
        return False
    return True


def _es_celular_plausible(
    deteccion: Deteccion,
    ancho_frame: int,
    alto_frame: int,
) -> bool:
    ancho_box = max(1, deteccion.x2 - deteccion.x1)
    alto_box = max(1, deteccion.y2 - deteccion.y1)
    area_box = ancho_box * alto_box
    area_frame = max(1, ancho_frame * alto_frame)

    if (area_box / area_frame) > 0.35:
        return False
    if max(ancho_box / alto_box, alto_box / ancho_box) > 3.6:
        return False
    return True


def asegurar_face_recognition() -> None:
    if not FACE_REC_DISPONIBLE:
        raise RuntimeError(
            "No esta instalada la libreria 'face_recognition'. "
            "Instalala con: pip install face_recognition"
        )


def cargar_rostros_conocidos(carpeta: Path) -> tuple[list[str], list[np.ndarray]]:
    asegurar_face_recognition()
    carpeta.mkdir(parents=True, exist_ok=True)

    nombres: list[str] = []
    encodings: list[np.ndarray] = []

    archivos = sorted(
        p for p in carpeta.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONES_IMAGEN
    )

    for archivo in archivos:
        imagen_rgb = face_recognition.load_image_file(str(archivo))
        codigos = face_recognition.face_encodings(imagen_rgb)
        if not codigos:
            print(f"[Aviso] No se detecto ningun rostro en {archivo.name}; se omite.")
            continue
        nombres.append(archivo.stem)
        encodings.append(codigos[0])

    return nombres, encodings


def identificar_rostro_en_region(
    frame_bgr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    nombres_conocidos: list[str],
    encodings_conocidos: list[np.ndarray],
    tolerancia: float = 0.6,
    escala_rostro: float = 0.4,
) -> str:
    if not nombres_conocidos or not encodings_conocidos:
        return "Desconocido"

    alto_frame, ancho_frame = frame_bgr.shape[:2]
    margen_x = int((x2 - x1) * 0.08)
    margen_y = int((y2 - y1) * 0.08)

    rx1 = max(0, x1 - margen_x)
    ry1 = max(0, y1 - margen_y)
    rx2 = min(ancho_frame, x2 + margen_x)
    ry2 = min(alto_frame, y2 + margen_y)

    if rx2 <= rx1 or ry2 <= ry1:
        return "Desconocido"

    recorte_bgr = frame_bgr[ry1:ry2, rx1:rx2]
    if 0.2 <= escala_rostro < 1.0:
        nuevo_w = max(32, int(round(recorte_bgr.shape[1] * escala_rostro)))
        nuevo_h = max(32, int(round(recorte_bgr.shape[0] * escala_rostro)))
        recorte_bgr = cv2.resize(recorte_bgr, (nuevo_w, nuevo_h), interpolation=cv2.INTER_LINEAR)

    recorte_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
    ubicaciones = face_recognition.face_locations(recorte_rgb, model="hog")
    if not ubicaciones:
        return "Desconocido"

    codigos_rostro = face_recognition.face_encodings(recorte_rgb, [ubicaciones[0]], num_jitters=1)
    if not codigos_rostro:
        return "Desconocido"

    distancias = face_recognition.face_distance(encodings_conocidos, codigos_rostro[0])
    mejor_idx = int(np.argmin(distancias))
    if distancias[mejor_idx] <= tolerancia:
        return nombres_conocidos[mejor_idx]

    return "Desconocido"


def enriquecer_con_rostros(
    frame_bgr: np.ndarray,
    detecciones: list[Deteccion],
    ids_objetivo: dict[int, str],
    nombres_conocidos: list[str],
    encodings_conocidos: list[np.ndarray],
    tolerancia: float = 0.6,
    escala_rostro: float = 0.4,
) -> None:
    asegurar_face_recognition()
    for det in detecciones:
        if ids_objetivo.get(det.clase) == "Persona":
            det.identidad = identificar_rostro_en_region(
                frame_bgr,
                det.x1,
                det.y1,
                det.x2,
                det.y2,
                nombres_conocidos,
                encodings_conocidos,
                tolerancia=tolerancia,
                escala_rostro=escala_rostro,
            )


def guardar_y_registrar_en_vivo(
    frame_bgr: np.ndarray,
    carpeta_rostros: Path,
    nombres_conocidos: list[str],
    encodings_conocidos: list[np.ndarray],
    lock_rostros: threading.Lock | None = None,
) -> bool:
    asegurar_face_recognition()

    pequeno = cv2.resize(frame_bgr, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR)
    rgb_pequeno = cv2.cvtColor(pequeno, cv2.COLOR_BGR2RGB)
    ubicaciones = face_recognition.face_locations(rgb_pequeno, model="hog")
    if not ubicaciones:
        print(
            "[Aviso] No se detecto ningun rostro claro en el frame. "
            "Acercate o mejora la luz y presiona 's'."
        )
        return False

    rgb_completo = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    locs_escaladas = [(t * 2, r * 2, b * 2, l * 2) for (t, r, b, l) in ubicaciones]
    codigos = face_recognition.face_encodings(rgb_completo, [locs_escaladas[0]], num_jitters=1)
    if not codigos:
        print("[Aviso] No se pudo extraer la caracteristica facial. Intenta de nuevo.")
        return False

    try:
        nombre_raw = input(
            "\nIngresa el nombre para guardar este rostro (Enter para cancelar): "
        ).strip()
    except EOFError:
        nombre_raw = ""

    nombre_limpio = Path(nombre_raw).stem.strip()
    if not nombre_limpio:
        print("Registro cancelado.")
        return False

    carpeta_rostros.mkdir(parents=True, exist_ok=True)
    destino = carpeta_rostros / f"{nombre_limpio}.jpg"
    cv2.imwrite(str(destino), frame_bgr)

    nuevo_encoding = codigos[0]
    if lock_rostros is not None:
        with lock_rostros:
            if nombre_limpio in nombres_conocidos:
                idx = nombres_conocidos.index(nombre_limpio)
                encodings_conocidos[idx] = nuevo_encoding
            else:
                nombres_conocidos.append(nombre_limpio)
                encodings_conocidos.append(nuevo_encoding)
    else:
        if nombre_limpio in nombres_conocidos:
            idx = nombres_conocidos.index(nombre_limpio)
            encodings_conocidos[idx] = nuevo_encoding
        else:
            nombres_conocidos.append(nombre_limpio)
            encodings_conocidos.append(nuevo_encoding)

    print(f"Rostro guardado y listo para reconocer: {nombre_limpio} ({destino})")
    return True


class EstabilizadorDetecciones:
    def __init__(
        self,
        confirmaciones_requeridas: int = 1,
        frames_retencion: int = 2,
        iou_asociacion: float = 0.25,
        suavizado: float = 0.50,
    ) -> None:
        self.confirmaciones_requeridas = max(1, confirmaciones_requeridas)
        self.frames_retencion = max(0, frames_retencion)
        self.iou_asociacion = iou_asociacion
        self.suavizado = min(0.90, max(0.0, suavizado))
        self._pistas: list[PistaTemporal] = []
        self._siguiente_id = 1

    def actualizar(self, detecciones: list[Deteccion]) -> list[Deteccion]:
        if self.confirmaciones_requeridas <= 1 and self.frames_retencion <= 0:
            return detecciones

        pistas_usadas: set[int] = set()
        detecciones_usadas: set[int] = set()

        pares: list[tuple[float, int, int]] = []
        for idx_det, det in enumerate(detecciones):
            for idx_pista, pista in enumerate(self._pistas):
                if pista.clase != det.clase:
                    continue
                iou = _iou_coords(
                    det.x1, det.y1, det.x2, det.y2,
                    pista.x1, pista.y1, pista.x2, pista.y2,
                )
                if iou >= self.iou_asociacion:
                    pares.append((iou, idx_det, idx_pista))

        pares.sort(key=lambda item: item[0], reverse=True)

        for _, idx_det, idx_pista in pares:
            if idx_det in detecciones_usadas or idx_pista in pistas_usadas:
                continue
            detecciones_usadas.add(idx_det)
            pistas_usadas.add(idx_pista)

            det = detecciones[idx_det]
            pista = self._pistas[idx_pista]
            alpha = self.suavizado

            pista.x1 = int(round(alpha * pista.x1 + (1.0 - alpha) * det.x1))
            pista.y1 = int(round(alpha * pista.y1 + (1.0 - alpha) * det.y1))
            pista.x2 = int(round(alpha * pista.x2 + (1.0 - alpha) * det.x2))
            pista.y2 = int(round(alpha * pista.y2 + (1.0 - alpha) * det.y2))
            pista.puntaje = max(
                det.puntaje, alpha * pista.puntaje + (1.0 - alpha) * det.puntaje
            )
            if det.identidad is not None:
                pista.identidad = det.identidad
            elif pista.identidad is not None:
                det.identidad = pista.identidad
            pista.confirmaciones += 1
            pista.frames_perdidos = 0
            if pista.confirmaciones >= self.confirmaciones_requeridas:
                pista.confirmada = True

        for idx_det, det in enumerate(detecciones):
            if idx_det in detecciones_usadas:
                continue
            confirmada = self.confirmaciones_requeridas <= 1
            self._pistas.append(
                PistaTemporal(
                    id_pista=self._siguiente_id,
                    clase=det.clase,
                    x1=det.x1,
                    y1=det.y1,
                    x2=det.x2,
                    y2=det.y2,
                    puntaje=det.puntaje,
                    confirmaciones=1,
                    frames_perdidos=0,
                    confirmada=confirmada,
                    identidad=det.identidad,
                )
            )
            self._siguiente_id += 1

        pistas_activas: list[PistaTemporal] = []
        for idx_pista, pista in enumerate(self._pistas):
            if idx_pista in pistas_usadas:
                pistas_activas.append(pista)
                continue

            pista.frames_perdidos += 1
            limite = self.frames_retencion if pista.confirmada else 0
            if pista.frames_perdidos <= limite:
                pistas_activas.append(pista)

        self._pistas = pistas_activas

        salidas: list[Deteccion] = []
        for pista in self._pistas:
            if not pista.confirmada:
                continue
            puntaje_mostrado = (
                pista.puntaje * (0.88 ** pista.frames_perdidos)
                if pista.frames_perdidos > 0
                else pista.puntaje
            )
            salidas.append(
                Deteccion(
                    clase=pista.clase,
                    puntaje=puntaje_mostrado,
                    x1=pista.x1,
                    y1=pista.y1,
                    x2=pista.x2,
                    y2=pista.y2,
                    identidad=pista.identidad,
                )
            )

        return salidas


def cargar_etiquetas(ruta: Path) -> list[str]:
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe el labelmap: {ruta}")

    with ruta.open(encoding="utf-8") as archivo:
        etiquetas = [linea.strip() for linea in archivo]

    while etiquetas and not etiquetas[-1]:
        etiquetas.pop()

    if etiquetas and etiquetas[0] == "???":
        etiquetas = etiquetas[1:]

    return etiquetas


def construir_ids_objetivo(etiquetas: list[str]) -> dict[int, str]:
    ids = {
        indice: NOMBRES_ES[nombre]
        for indice, nombre in enumerate(etiquetas)
        if nombre in NOMBRES_ES
    }

    faltantes = set(NOMBRES_ES) - set(etiquetas)
    if faltantes:
        raise RuntimeError(
            "El labelmap no contiene estas clases: " + ", ".join(sorted(faltantes))
        )

    return ids


def cargar_modelo(ruta: Path):
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No existe el modelo: {ruta}\n"
            "Descarga detect.tflite y labelmap.txt en la carpeta modelos/."
        )

    interprete = Interpreter(model_path=str(ruta), num_threads=4)
    interprete.allocate_tensors()

    entrada = interprete.get_input_details()[0]
    salidas = interprete.get_output_details()

    if len(salidas) < 4:
        raise RuntimeError(
            "El modelo no tiene el formato esperado (boxes, classes, scores, num)."
        )

    return interprete, entrada, salidas


def preparar_entrada(frame, detalles_entrada):
    alto_modelo = int(detalles_entrada["shape"][1])
    ancho_modelo = int(detalles_entrada["shape"][2])
    alto_frame, ancho_frame = frame.shape[:2]

    escala = min(ancho_modelo / ancho_frame, alto_modelo / alto_frame)
    nuevo_ancho = max(1, int(round(ancho_frame * escala)))
    nuevo_alto = max(1, int(round(alto_frame * escala)))

    redimensionado = cv2.resize(
        frame, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_LINEAR
    )
    lienzo = np.full((alto_modelo, ancho_modelo, 3), 114, dtype=np.uint8)
    pad_x = (ancho_modelo - nuevo_ancho) // 2
    pad_y = (alto_modelo - nuevo_alto) // 2
    lienzo[pad_y:pad_y + nuevo_alto, pad_x:pad_x + nuevo_ancho] = cv2.cvtColor(
        redimensionado, cv2.COLOR_BGR2RGB
    )

    dtype = detalles_entrada["dtype"]
    if dtype == np.uint8:
        datos = lienzo
    elif dtype == np.float32:
        datos = lienzo.astype(np.float32) / 255.0
    else:
        raise RuntimeError(f"Tipo de entrada no soportado: {dtype}")

    return np.expand_dims(datos, axis=0), escala, pad_x, pad_y


def analizar(frame, interprete, entrada, salidas) -> list[Deteccion]:
    datos, escala, pad_x, pad_y = preparar_entrada(frame, entrada)
    interprete.set_tensor(entrada["index"], datos)
    interprete.invoke()

    cajas = interprete.get_tensor(salidas[0]["index"])[0]
    clases = interprete.get_tensor(salidas[1]["index"])[0]
    puntajes = interprete.get_tensor(salidas[2]["index"])[0]
    cantidad = int(interprete.get_tensor(salidas[3]["index"])[0])

    alto_modelo, ancho_modelo = datos.shape[1], datos.shape[2]
    alto_frame, ancho_frame = frame.shape[:2]
    detecciones: list[Deteccion] = []

    for i in range(min(cantidad, len(puntajes), len(cajas))):
        ymin, xmin, ymax, xmax = (float(valor) for valor in cajas[i])

        x1 = int(round((xmin * ancho_modelo - pad_x) / escala))
        y1 = int(round((ymin * alto_modelo - pad_y) / escala))
        x2 = int(round((xmax * ancho_modelo - pad_x) / escala))
        y2 = int(round((ymax * alto_modelo - pad_y) / escala))

        x1 = max(0, min(ancho_frame - 1, x1))
        y1 = max(0, min(alto_frame - 1, y1))
        x2 = max(0, min(ancho_frame - 1, x2))
        y2 = max(0, min(alto_frame - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        detecciones.append(
            Deteccion(
                clase=int(clases[i]),
                puntaje=float(puntajes[i]),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )

    return detecciones


def suprimir_duplicados(
    detecciones: list[Deteccion],
    ids_objetivo: dict[int, str],
    umbral_iou_defecto: float = 0.45,
    umbral_contencion_defecto: float = 0.70,
) -> list[Deteccion]:
    resultado: list[Deteccion] = []

    for clase in {deteccion.clase for deteccion in detecciones}:
        nombre = ids_objetivo.get(clase, "")
        umbral_iou, umbral_contencion = NMS_POR_CLASE.get(
            nombre, (umbral_iou_defecto, umbral_contencion_defecto)
        )
        grupo = sorted(
            (d for d in detecciones if d.clase == clase),
            key=lambda d: d.puntaje,
            reverse=True,
        )
        conservadas: list[Deteccion] = []

        for deteccion in grupo:
            area = _area(deteccion)
            duplicada = False

            for previa in conservadas:
                interseccion = _interseccion(deteccion, previa)
                if interseccion == 0:
                    continue

                union = area + _area(previa) - interseccion
                iou = interseccion / union if union else 0.0
                menor = min(area, _area(previa))
                contencion = interseccion / menor if menor else 0.0

                if iou > umbral_iou or contencion > umbral_contencion:
                    duplicada = True
                    break

            if not duplicada:
                conservadas.append(deteccion)

        resultado.extend(conservadas)

    return resultado


def filtrar(
    detecciones: list[Deteccion],
    ids_objetivo: dict[int, str],
    ancho_frame: int,
    alto_frame: int,
    umbral_global: float | None = None,
    umbral_celular: float | None = None,
    front_zone: float = 0.45,
) -> list[Deteccion]:
    candidatas: list[Deteccion] = []

    for deteccion in detecciones:
        if deteccion.clase not in ids_objetivo:
            continue

        nombre = ids_objetivo[deteccion.clase]

        if umbral_global is not None:
            umbral = umbral_global
        elif nombre == "Celular" and umbral_celular is not None:
            umbral = umbral_celular
        else:
            umbral = UMBRALES_POR_CLASE.get(nombre, 0.35)

        if deteccion.puntaje < umbral:
            continue

        if not _esta_casi_al_frente(deteccion, ancho_frame, alto_frame, front_zone=front_zone):
            continue

        if nombre == "Celular" and not _es_celular_plausible(
            deteccion, ancho_frame, alto_frame
        ):
            continue

        candidatas.append(deteccion)

    return suprimir_duplicados(candidatas, ids_objetivo)


def imprimir_debug(
    detecciones: list[Deteccion], etiquetas: list[str], umbral: float
) -> None:
    visibles = [d for d in detecciones if d.puntaje >= umbral]
    if not visibles:
        print(f"  (sin detecciones con puntaje >= {umbral:.2f})")
        return

    for deteccion in sorted(visibles, key=lambda d: d.puntaje, reverse=True):
        nombre = etiquetas[deteccion.clase] if 0 <= deteccion.clase < len(etiquetas) else f"ID {deteccion.clase}"
        print(
            f"  ID {deteccion.clase:3d} | {nombre:15s} | "
            f"{deteccion.puntaje:.3f} | "
            f"({deteccion.x1},{deteccion.y1})-({deteccion.x2},{deteccion.y2})"
        )


def dibujar_zona_frontal(frame, front_zone: float) -> None:
    alto_f, ancho_f = frame.shape[:2]
    mitad = front_zone * 0.5
    izq = int(round((0.5 - mitad) * ancho_f))
    der = int(round((0.5 + mitad) * ancho_f))
    cv2.line(frame, (izq, 0), (izq, alto_f), (120, 120, 120), 1, cv2.LINE_AA)
    cv2.line(frame, (der, 0), (der, alto_f), (120, 120, 120), 1, cv2.LINE_AA)


def dibujar_hud(
    frame,
    total: int,
    fps: float | None,
    delay_ms: float | None,
) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (6, 6), (HUD_ANCHO, HUD_ALTO), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(
        frame, f"Objetos: {total}", (14, 32),
        FUENTE, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
    )
    if fps is not None:
        cv2.putText(
            frame, f"FPS: {fps:.1f}", (14, 60),
            FUENTE, 0.6, (0, 255, 0), 2, cv2.LINE_AA,
        )
    if delay_ms is not None:
        cv2.putText(
            frame, f"Deteccion: {delay_ms:.0f} ms", (14, 88),
            FUENTE, 0.55, (0, 255, 0), 2, cv2.LINE_AA,
        )


def dibujar_panel(
    frame,
    detecciones: list[Deteccion],
    ids_objetivo: dict[int, str],
) -> None:
    conteo = Counter(ids_objetivo[d.clase] for d in detecciones)
    alto_frame, ancho_frame = frame.shape[:2]

    ancho_panel = min(190, max(120, ancho_frame - 16))
    alto_panel = 30 + 19 * len(ORDEN_CLASES)
    x0 = max(8, ancho_frame - ancho_panel - 8)
    y0 = 8

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + ancho_panel, y0 + alto_panel), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(
        frame, "Detecciones", (x0 + 10, y0 + 20),
        FUENTE, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
    )

    for indice, nombre in enumerate(ORDEN_CLASES):
        y = y0 + 42 + indice * 19
        color = COLORES.get(nombre, (0, 255, 0))
        texto = f"{nombre}: {conteo.get(nombre, 0)}"
        cv2.putText(
            frame, texto, (x0 + 10, y),
            FUENTE, 0.48, color, 1, cv2.LINE_AA,
        )


def dibujar(
    frame,
    detecciones: list[Deteccion],
    ids_objetivo: dict[int, str],
    fps: float | None = None,
    delay_ms: float | None = None,
    front_zone: float = 0.45,
) -> None:
    dibujar_zona_frontal(frame, front_zone)
    dibujar_hud(frame, len(detecciones), fps, delay_ms)

    ordenadas = sorted(
        detecciones,
        key=lambda d: (d.x2 - d.x1) * (d.y2 - d.y1),
        reverse=True,
    )

    for deteccion in ordenadas:
        nombre = ids_objetivo[deteccion.clase]
        color = COLORES.get(nombre, (0, 255, 0))
        cv2.rectangle(
            frame,
            (deteccion.x1, deteccion.y1),
            (deteccion.x2, deteccion.y2),
            color,
            2,
        )

        alto_frame, ancho_frame = frame.shape[:2]
        if deteccion.identidad:
            texto = f"{nombre}: {deteccion.identidad} {deteccion.puntaje * 100:.0f}%"
        else:
            texto = f"{nombre} {deteccion.puntaje * 100:.0f}%"
        (ancho_texto, alto_texto), base = cv2.getTextSize(texto, FUENTE, 0.6, 2)

        x_texto = max(0, min(deteccion.x1, ancho_frame - ancho_texto - 12))
        y_texto = deteccion.y1 - 8
        if y_texto - alto_texto - 4 < 0:
            y_texto = deteccion.y2 + alto_texto + 8
        if y_texto + base > alto_frame:
            y_texto = alto_frame - base - 2

        if x_texto < HUD_ANCHO + 12 and y_texto - alto_texto - 4 < HUD_ALTO + 8:
            y_texto = HUD_ALTO + alto_texto + 12
            if y_texto + base > alto_frame:
                y_texto = alto_frame - base - 2

        cv2.rectangle(
            frame,
            (x_texto, max(0, y_texto - alto_texto - 4)),
            (x_texto + ancho_texto + 8, min(alto_frame - 1, y_texto + base)),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            frame,
            texto,
            (x_texto + 4, y_texto),
            FUENTE,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    dibujar_panel(frame, detecciones, ids_objetivo)


def ventana_visible() -> bool:
    try:
        return cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return True


def esperar_primer_frame(captura, intentos: int = 10) -> bool:
    for _ in range(intentos):
        correcto, _ = captura.read()
        if correcto:
            return True
        time.sleep(0.2)
    return False


def abrir_camara(indice: int, ancho: int, alto: int):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]

    for backend in backends:
        captura = cv2.VideoCapture(indice, backend)
        if not captura.isOpened():
            captura.release()
            continue

        captura.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
        captura.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)

        if esperar_primer_frame(captura):
            return captura

        captura.release()

    return None


def bucle_camara(
    args,
    interprete,
    entrada,
    salidas,
    ids_objetivo,
    etiquetas,
    nombres_conocidos: list[str],
    encodings_conocidos: list[np.ndarray],
    reconocimiento_activo: bool,
) -> None:
    captura = abrir_camara(args.camera, args.width, args.height)
    if captura is None:
        raise RuntimeError(
            "No se pudo abrir la camara. Revisa permisos, cierra Zoom/Teams/"
            "Camara de Windows o prueba con --camera 1."
        )

    estabilizador = EstabilizadorDetecciones(
        confirmaciones_requeridas=1 if args.no_tracking else args.confirm_hits,
        frames_retencion=0 if args.no_tracking else args.hold_frames,
    )

    lock_estado = threading.Lock()
    lock_rostros = threading.Lock()
    evento_detener = threading.Event()
    estado_compartido = {
        "frame": None,
        "detecciones": [],
        "reconocimiento_activo": reconocimiento_activo,
        "forzar_rostro": False,
        "ultimo_debug": 0.0,
    }

    def trabajador_inferencia() -> None:
        ultimo_analisis = 0.0
        ultimo_rostro = 0.0
        delay_s = max(0.0, args.delay / 1000.0)
        intervalo_rostro_s = max(0.0, args.face_interval)

        while not evento_detener.is_set():
            ahora = time.perf_counter()
            if ahora - ultimo_analisis < delay_s:
                time.sleep(0.005)
                continue

            with lock_estado:
                frame_copia = estado_compartido["frame"]
                if frame_copia is not None:
                    frame_copia = frame_copia.copy()
                activo = estado_compartido["reconocimiento_activo"]
                forzar_rostro = estado_compartido["forzar_rostro"]
                if forzar_rostro:
                    estado_compartido["forzar_rostro"] = False

            if frame_copia is None:
                time.sleep(0.01)
                continue

            alto_frame, ancho_frame = frame_copia.shape[:2]
            crudas = analizar(frame_copia, interprete, entrada, salidas)

            if args.debug:
                with lock_estado:
                    if ahora - estado_compartido["ultimo_debug"] >= 1.0:
                        estado_compartido["ultimo_debug"] = ahora
                        print("--- detecciones crudas ---")
                        imprimir_debug(crudas, etiquetas, args.debug_threshold)

            filtradas = filtrar(
                crudas,
                ids_objetivo,
                ancho_frame,
                alto_frame,
                args.threshold,
                args.phone_threshold,
                front_zone=args.front_zone,
            )

            with lock_rostros:
                hay_rostros = bool(nombres_conocidos)
                nombres_snap = list(nombres_conocidos)
                encodings_snap = list(encodings_conocidos)

            if (activo or hay_rostros) and (
                forzar_rostro or (ahora - ultimo_rostro >= intervalo_rostro_s)
            ):
                enriquecer_con_rostros(
                    frame_copia,
                    filtradas,
                    ids_objetivo,
                    nombres_snap,
                    encodings_snap,
                    tolerancia=args.face_tolerance,
                    escala_rostro=args.face_scale,
                )
                ultimo_rostro = ahora

            estables = estabilizador.actualizar(filtradas)
            ultimo_analisis = time.perf_counter()

            with lock_estado:
                estado_compartido["detecciones"] = estables

    hilo_inferencia = threading.Thread(target=trabajador_inferencia, daemon=True)
    hilo_inferencia.start()

    fps = 0.0
    anterior = time.perf_counter()
    fallos = 0

    try:
        while True:
            correcto, frame = captura.read()
            if not correcto:
                fallos += 1
                if fallos >= 10:
                    print("La camara dejo de entregar imagenes.")
                    break
                time.sleep(0.01)
                continue
            fallos = 0

            if args.flip:
                frame = cv2.flip(frame, 1)

            with lock_estado:
                estado_compartido["frame"] = frame
                detecciones_actuales = list(estado_compartido["detecciones"])

            ahora = time.perf_counter()
            delta = ahora - anterior
            anterior = ahora
            if delta > 0:
                instantaneo = 1.0 / delta
                fps = instantaneo if fps == 0.0 else 0.9 * fps + 0.1 * instantaneo

            dibujar(frame, detecciones_actuales, ids_objetivo, fps, args.delay, args.front_zone)
            cv2.imshow(VENTANA, frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("s"):
                if guardar_y_registrar_en_vivo(
                    frame,
                    args.faces_dir,
                    nombres_conocidos,
                    encodings_conocidos,
                    lock_rostros=lock_rostros,
                ):
                    with lock_estado:
                        estado_compartido["reconocimiento_activo"] = True
                        estado_compartido["forzar_rostro"] = True
                anterior = time.perf_counter()
                continue
            if tecla == ord("r"):
                nombres_actuales, encodings_actuales = cargar_rostros_conocidos(args.faces_dir)
                with lock_rostros:
                    nombres_conocidos[:] = nombres_actuales
                    encodings_conocidos[:] = encodings_actuales
                with lock_estado:
                    estado_compartido["forzar_rostro"] = True
                print(
                    f"Rostros recargados ({len(nombres_conocidos)}): "
                    f"{', '.join(nombres_conocidos) or 'ninguno'}"
                )
                anterior = time.perf_counter()
                continue
            if tecla in (27, ord("q")) or not ventana_visible():
                break
    finally:
        evento_detener.set()
        hilo_inferencia.join(timeout=1.5)
        captura.release()
        cv2.destroyAllWindows()


def procesar_imagen(
    args,
    interprete,
    entrada,
    salidas,
    ids_objetivo,
    etiquetas,
    nombres_conocidos: list[str],
    encodings_conocidos: list[np.ndarray],
    reconocimiento_activo: bool,
) -> None:
    ruta = Path(args.image).expanduser()
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe la imagen: {ruta}")

    frame = cv2.imread(str(ruta))
    if frame is None:
        raise RuntimeError(f"No se pudo leer la imagen: {ruta}")

    alto_frame, ancho_frame = frame.shape[:2]
    crudas = analizar(frame, interprete, entrada, salidas)

    if args.debug:
        print("--- detecciones crudas ---")
        imprimir_debug(crudas, etiquetas, args.debug_threshold)

    detecciones = filtrar(
        crudas,
        ids_objetivo,
        ancho_frame,
        alto_frame,
        args.threshold,
        args.phone_threshold,
        front_zone=args.front_zone,
    )
    if reconocimiento_activo or nombres_conocidos:
        enriquecer_con_rostros(
            frame,
            detecciones,
            ids_objetivo,
            nombres_conocidos,
            encodings_conocidos,
            tolerancia=args.face_tolerance,
            escala_rostro=args.face_scale,
        )
    dibujar(frame, detecciones, ids_objetivo, front_zone=args.front_zone)

    print(f"Objetos detectados en {ruta.name}: {len(detecciones)}")
    for deteccion in sorted(detecciones, key=lambda d: d.puntaje, reverse=True):
        nombre = ids_objetivo[deteccion.clase]
        extra = f" ({deteccion.identidad})" if deteccion.identidad else ""
        print(f"  {nombre}{extra}: {deteccion.puntaje * 100:.1f}%")

    if args.save:
        salida = Path(args.save).expanduser()
        salida.parent.mkdir(parents=True, exist_ok=True)
        if cv2.imwrite(str(salida), frame):
            print(f"Resultado guardado en: {salida}")
        else:
            print(f"No se pudo guardar el resultado en: {salida}")

    cv2.imshow(VENTANA, frame)
    print("Presiona cualquier tecla para cerrar la ventana.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detector de objetos frontal con webcam y TensorFlow Lite"
    )
    parser.add_argument("--model", type=Path, default=MODELO_POR_DEFECTO, help="ruta del modelo .tflite")
    parser.add_argument("--labels", type=Path, default=ETIQUETAS_POR_DEFECTO, help="ruta del labelmap.txt")
    parser.add_argument("--camera", type=int, default=0, help="indice de camara")
    parser.add_argument("--image", type=Path, help="procesar una imagen fija")
    parser.add_argument("--threshold", type=float, default=None, help="umbral global para todas las clases")
    parser.add_argument("--phone-threshold", type=float, default=None, help="umbral solo para el celular")
    parser.add_argument("--delay", type=float, default=120.0, help="milisegundos entre detecciones")
    parser.add_argument("--confirm-hits", type=int, default=1, help="confirmaciones consecutivas (1-10)")
    parser.add_argument("--hold-frames", type=int, default=3, help="ciclos de retencion de caja (0-10)")
    parser.add_argument("--no-tracking", action="store_true", help="desactiva el tracker temporal")
    parser.add_argument("--reconocer", action="store_true", help="activa reconocimiento facial en Persona")
    parser.add_argument("--faces-dir", type=Path, default=ROSTROS_POR_DEFECTO, help="carpeta de rostros conocidos")
    parser.add_argument("--face-tolerance", type=float, default=0.6, help="tolerancia facial (0-1)")
    parser.add_argument("--face-interval", type=float, default=0.8, help="segundos entre comparaciones faciales")
    parser.add_argument("--face-scale", type=float, default=0.4, help="escala del recorte facial (0.2-1.0)")
    parser.add_argument(
        "--front-zone",
        type=float,
        default=0.45,
        help="ancho relativo de la zona frontal central (0.15-1.0, por defecto 0.45)",
    )
    parser.add_argument("--debug", action="store_true", help="imprimir detecciones crudas")
    parser.add_argument("--debug-threshold", type=float, default=0.15, help="confianza minima en debug")
    parser.add_argument("--flip", action="store_true", help="vista espejo")
    parser.add_argument("--save", type=Path, help="guardar resultado de imagen")
    parser.add_argument("--width", type=int, default=640, help="ancho de captura")
    parser.add_argument("--height", type=int, default=480, help="alto de captura")

    args = parser.parse_args()

    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold debe estar entre 0 y 1")
    if args.phone_threshold is not None and not 0.0 <= args.phone_threshold <= 1.0:
        parser.error("--phone-threshold debe estar entre 0 y 1")
    if not 0.0 <= args.debug_threshold <= 1.0:
        parser.error("--debug-threshold debe estar entre 0 y 1")
    if not 0.0 <= args.face_tolerance <= 1.0:
        parser.error("--face-tolerance debe estar entre 0 y 1")
    if args.face_interval < 0:
        parser.error("--face-interval debe ser mayor o igual que 0")
    if not 0.2 <= args.face_scale <= 1.0:
        parser.error("--face-scale debe estar entre 0.2 y 1.0")
    if not 0.15 <= args.front_zone <= 1.0:
        parser.error("--front-zone debe estar entre 0.15 y 1.0")
    if args.delay < 0:
        parser.error("--delay debe ser mayor o igual que 0")
    if not 1 <= args.confirm_hits <= 10:
        parser.error("--confirm-hits debe estar entre 1 y 10")
    if not 0 <= args.hold_frames <= 10:
        parser.error("--hold-frames debe estar entre 0 y 10")
    if args.width < 1 or args.height < 1:
        parser.error("--width y --height deben ser mayores que cero")

    return args


def main() -> None:
    args = parsear_argumentos()

    nombres_conocidos: list[str] = []
    encodings_conocidos: list[np.ndarray] = []
    reconocimiento_activo = args.reconocer

    if FACE_REC_DISPONIBLE and (args.reconocer or args.faces_dir.is_dir()):
        nombres_conocidos, encodings_conocidos = cargar_rostros_conocidos(args.faces_dir)
        if nombres_conocidos:
            reconocimiento_activo = True
        if args.debug:
            print(
                f"Rostros cargados ({len(nombres_conocidos)}): "
                f"{', '.join(nombres_conocidos) or 'ninguno'}"
            )
    elif args.reconocer:
        asegurar_face_recognition()

    etiquetas = cargar_etiquetas(args.labels)
    ids_objetivo = construir_ids_objetivo(etiquetas)
    interprete, entrada, salidas = cargar_modelo(args.model)

    if args.image:
        procesar_imagen(
            args, interprete, entrada, salidas, ids_objetivo, etiquetas,
            nombres_conocidos, encodings_conocidos, reconocimiento_activo,
        )
    else:
        bucle_camara(
            args, interprete, entrada, salidas, ids_objetivo, etiquetas,
            nombres_conocidos, encodings_conocidos, reconocimiento_activo,
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")
    except (RuntimeError, FileNotFoundError) as error:
        print(f"Error: {error}")
        raise SystemExit(1)