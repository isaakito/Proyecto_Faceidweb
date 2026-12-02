"""
Módulo: core/detector.py
────────────────────────
Responsabilidad:
    Provee una interfaz orientada a objetos para la detección facial utilizando los modelos de la librería InsightFace (específicamente la familia 'buffalo_l' que incluye SCRFD para detección y ArcFace para embeddings).

Relaciones:
    - Instanciado por `ui.main_window.py` al arrancar la aplicación.
    - Utilizado constantemente por `core.inference.py` para procesar cada frame entrante.
    - Utilizado esporádicamente por `ui.registration_view.py` para capturar el rostro de un nuevo usuario.

Decisiones Técnicas Críticas:
    - Fallback Automático (GPU -> CPU): El procesamiento de imágenes con redes neuronales es computacionalmente masivo. Si ONNX Runtime detecta compatibilidad con CUDA (tarjeta gráfica NVIDIA), el análisis tardará ~15ms por frame. Si no hay hardware compatible, el sistema atrapa el error y cae automáticamente a procesamiento por CPU (tardando ~100ms por frame). Esto garantiza que el sistema NUNCA crashee por falta de hardware especializado, aunque los FPS disminuyan.
    - Umbral Dinámico (`min_det_score`): Descarta detecciones basura (sombras o rostros extremadamente borrosos) ahorrando tiempo de procesamiento en etapas posteriores.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """
    Estructura de datos puramente informativa que almacena los resultados
    de la detección facial en un formato estándar desligado de las clases
    internas de InsightFace.

    Atributos:
        bbox (np.ndarray): Coordenadas de la caja delimitadora del rostro en formato [x1, y1, x2, y2].
        landmarks (np.ndarray): Puntos anatómicos clave (ojos, nariz, comisuras). Se usan para alinear el rostro.
        det_score (float): Nivel de certeza de la red neuronal de que el objeto detectado es realmente un rostro humano (0.0 a 1.0).
        embedding (np.ndarray | None): Vector matemático de características faciales (extraído posteriormente).
        _face_obj (object): Objeto nativo de InsightFace. Se mantiene oculto (`repr=False`) para compatibilidad interna sin ensuciar los logs de depuración.
    """
    bbox: np.ndarray            
    landmarks: np.ndarray       
    det_score: float            
    embedding: np.ndarray | None = field(default=None)  
    _face_obj: object = field(default=None, repr=False)  


class FaceDetector:
    """
    Motor de Inteligencia Artificial para la ubicación y análisis geométrico de rostros.

    Responsabilidad:
        Cargar los modelos binarios de ONNX en memoria de video (VRAM) o RAM del sistema
        y exponer una función sencilla (`detect`) para procesar imágenes en crudo.
    """

    def __init__(
        self,
        det_size: tuple[int, int] = (640, 640),
        min_det_score: float = 0.5,
    ) -> None:
        """
        Prepara la configuración inicial pero no carga el modelo hasta invocar `_init_model`.
        
        Args:
            det_size: Resolución de reescalado interno para la red neuronal. 
                      Resoluciones mayores detectan rostros más lejanos pero castigan severamente el rendimiento.
            min_det_score: Umbral de confianza mínimo. Detecciones por debajo de este % se ignoran como falsos positivos.
        """
        self._det_size = det_size
        self._min_det_score = min_det_score
        self._app = None
        self._provider_name: str = "Inicializando..."

        self._init_model()

    def _init_model(self) -> None:
        """
        Estrategia robusta de carga de modelos de IA.
        Intenta priorizar la ejecución por Hardware (CUDAExecutionProvider). 
        Si el controlador de video falta, la tarjeta no es NVIDIA o no se instaló cuDNN,
        captura la excepción y levanta el modelo utilizando el Procesador (CPUExecutionProvider).
        """
        from insightface.app import FaceAnalysis

        # ── Intento 1: Aceleración por Hardware (GPU / CUDA) ──
        try:
            log.info("Iniciando secuencia de carga de InsightFace solicitando CUDAExecutionProvider...")
            app = FaceAnalysis(
                name="buffalo_l",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            # ctx_id=0 indica la primera GPU disponible
            app.prepare(ctx_id=0, det_size=self._det_size)

            # Verificación real: revisar qué proveedor quedó asignado a cada sesión de ONNX.
            # (get_available_providers() solo indica qué está instalado, no qué se está usando).
            providers = set()
            for model in getattr(app, "models", {}).values():
                session = getattr(model, "session", None)
                if session is not None:
                    try:
                        providers.update(session.get_providers())
                    except Exception:
                        pass

            if "CUDAExecutionProvider" in providers:
                self._app = app
                self._provider_name = "GPU (CUDA)"
                log.info("✓ Éxito: InsightFace ejecutándose en GPU (CUDA)")
                return

            log.warning("CUDA no quedó activo (falta cuDNN/driver). Activando fallback a CPU...")

        except Exception as error_gpu:
            log.warning(f"Error crítico al comunicarse con la GPU: {error_gpu}")
            log.info("Aplicando fallback de seguridad hacia CPUExecutionProvider...")

        # ── Intento 2: Procesamiento por Software (CPU) ──
        try:
            app = FaceAnalysis(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
            )
            # ctx_id=-1 instruye a la librería a utilizar únicamente la CPU del sistema
            app.prepare(ctx_id=-1, det_size=self._det_size)
            self._app = app
            self._provider_name = "CPU"
            log.info("✓ Éxito: InsightFace levantado en CPU (Modo de Compatibilidad Total)")
        except Exception as error_fatal:
            log.error(f"Fallo catastrófico. No fue posible levantar los modelos de IA: {error_fatal}")
            # Si la CPU también falla, el sistema está corrupto (librerías ONNX dañadas o RAM insuficiente).
            raise RuntimeError(
                "Imposible inicializar el motor de InsightFace. Verifique las dependencias del sistema operativo."
            ) from error_fatal

    @property
    def provider(self) -> str:
        """
        Permite a la interfaz visual (UI) consultar el modo de ejecución actual para mostrarlo al administrador.
        """
        return self._provider_name

    def detect(self, frame: np.ndarray) -> List[DetectedFace]:
        """
        Analiza un frame de video mediante la red neuronal.

        Args:
            frame: Matriz de píxeles (numpy array) en formato BGR directo desde la cámara.

        Returns:
            Lista de objetos `DetectedFace`. Si no hay rostros, retorna lista vacía.
        
        Detalle Técnico:
            Dependiendo de la configuración de InsightFace, la extracción del embedding 
            (ArcFace) puede ocurrir automáticamente aquí o dejarse para un paso posterior.
            En este proyecto, se extrae el vector directamente si está disponible.
        """
        if self._app is None:
            return []

        # Invocación masiva al modelo ONNX
        raw_faces = self._app.get(frame)
        processed_results: List[DetectedFace] = []

        for face_data in raw_faces:
            # Descartar detecciones basura inmediatamente
            if face_data.det_score < self._min_det_score:
                continue

            # Extracción segura de datos lidiando con cambios de API en diferentes versiones de InsightFace
            landmarks_seguros = face_data.landmark_2d_106 if hasattr(face_data, 'landmark_2d_106') and face_data.landmark_2d_106 is not None else face_data.kps
            embedding_seguro = face_data.normed_embedding if hasattr(face_data, 'normed_embedding') and face_data.normed_embedding is not None else face_data.embedding

            rostro_detectado = DetectedFace(
                bbox=face_data.bbox.astype(int),
                landmarks=landmarks_seguros,
                det_score=float(face_data.det_score),
                embedding=embedding_seguro,
                _face_obj=face_data,
            )
            processed_results.append(rostro_detectado)

        return processed_results
