"""
Módulo: core/faiss_index.py
───────────────────────────
Responsabilidad:
    Mantener un índice en memoria RAM de altísima velocidad para realizar búsquedas del 
    "vecino más cercano" (K-Nearest Neighbors) entre miles de firmas biométricas.

Relaciones:
    - Instanciado globalmente por `main.py` al arranque de la aplicación.
    - Alimentado inicialmente por `main.py` usando `build_index` con los rostros descifrados de la BD.
    - Actualizado en caliente por `ui.registration_view.py` usando `add` cuando se inscribe un nuevo usuario.
    - Consultado constantemente (hasta 30 veces por segundo) por `core.inference.py` usando `search`.

Decisiones Técnicas Críticas:
    - Uso de FAISS (Facebook AI Similarity Search): La búsqueda iterativa en Python (comparar el rostro actual contra 1,000 rostros guardados mediante bucles for) consumiría demasiados milisegundos, reduciendo drásticamente los FPS. FAISS está escrito en C++ altamente optimizado y realiza esta búsqueda en fracciones de milisegundo.
    - IndexFlatIP: Significa "Flat Inner Product". Realiza un cálculo de fuerza bruta (sin aproximaciones) utilizando el Producto Punto. Como todos los vectores insertados aquí ya fueron normalizados por `core.embedder.py` (Norma L2 = 1), el Producto Punto es matemáticamente idéntico a la Similitud del Coseno.
    - Manejo Concurrente (Thread Safety): Como `inference.py` lee del índice al mismo tiempo que `registration_view.py` podría estar escribiendo un nuevo usuario, se utiliza un `threading.Lock()` para garantizar exclusión mutua. Sin este Lock, el índice de FAISS podría corromperse o arrojar *Segmentation Faults* (Crash de C++) si se altera mientras se busca.
"""

import threading
from typing import Optional

import faiss
import numpy as np

from config.settings import EMBEDDING_DIM, SIMILARITY_THRESHOLD


class FaissIndex:
    """
    Motor de búsqueda de similitud biométrica thread-safe.

    Atributos Internos:
        - _dim (int): Número de dimensiones esperadas por vector (512).
        - _index (faiss.IndexFlatIP): Estructura nativa de C++ donde residen los vectores.
        - _user_ids (list): Mapeo paralelo. Como FAISS solo maneja índices numéricos internos (0, 1, 2...),
                            esta lista relaciona el índice interno de FAISS con el `id` real del usuario en PostgreSQL.
        - _lock (threading.Lock): Semáforo que impide lecturas y escrituras simultáneas.
    """

    def __init__(self, dimension: int = EMBEDDING_DIM) -> None:
        """
        Inicializa el índice vacío.
        
        Args:
            dimension: Tamaño de los vectores (dictado por config.settings).
        """
        self._dim = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self._user_ids: list[int] = []
        self._lock = threading.Lock()

    # ── Construcción y Mantenimiento ──────────────────────────────────────

    def build_index(self, embeddings: list[np.ndarray], user_ids: list[int]) -> None:
        """
        Reconstruye el índice por completo a partir de una lista masiva.
        Usado durante el arranque del sistema para cargar toda la base de datos a RAM.

        Args:
            embeddings: Lista de vectores biométricos crudos.
            user_ids: Lista de identificadores de base de datos asociados.
        
        Advertencia:
            Esta función destruye cualquier dato previo almacenado en el índice.
        """
        with self._lock:
            # Reseteo forzado del motor subyacente
            self._index = faiss.IndexFlatIP(self._dim)
            self._user_ids = []

            if not embeddings:
                return

            # Agrupación de vectores individuales en una única super-matriz continua (Nx512)
            matrix = np.vstack(embeddings).astype(np.float32)
            
            # FAISS cuenta con una función super-optimizada en C++ para normalizar matrices enteras
            faiss.normalize_L2(matrix)
            
            # Inserción en bloque (extremadamente rápido)
            self._index.add(matrix)
            self._user_ids = list(user_ids)

    def add(self, embedding: np.ndarray, user_id: int) -> None:
        """
        Añade dinámicamente un único vector biométrico al índice en tiempo real.
        Permite que el sistema reconozca a un usuario inmediatamente después de su registro
        sin necesidad de reiniciar la aplicación.

        Args:
            embedding: Vector extraído por ArcFace.
            user_id: ID correspondiente en PostgreSQL.
        """
        with self._lock:
            # Remodelar de vector 1D a matriz 2D de 1 fila (requerimiento estricto de FAISS)
            vec = embedding.astype(np.float32).reshape(1, -1)
            faiss.normalize_L2(vec)
            self._index.add(vec)
            self._user_ids.append(user_id)

    # ── Ejecución de Búsqueda ─────────────────────────────────────────────

    def search(
        self,
        embedding: np.ndarray,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> Optional[tuple[int, float]]:
        """
        Calcula la similitud matemática del vector entrante contra todos los vectores en memoria.

        Args:
            embedding: Vector biométrico del rostro capturado en vivo por la cámara.
            threshold: Calificación mínima aceptable (0.0 a 1.0) para considerar que es la misma persona.

        Returns:
            Una tupla `(user_id, nivel_de_certeza)` si se encontró una coincidencia válida.
            Retorna `None` si la persona no está registrada o si se parece a alguien pero no alcanza el umbral mínimo.
        """
        with self._lock:
            # Si la memoria está vacía, no hay nada que buscar.
            if self._index.ntotal == 0:
                return None

            vec = embedding.astype(np.float32).reshape(1, -1)
            faiss.normalize_L2(vec)

            # Búsqueda K-NN (K=1): Solo interesa el rostro MÁS parecido, no el segundo ni el tercero.
            scores, indices = self._index.search(vec, 1)
            
            score_certeza = float(scores[0][0])
            indice_interno = int(indices[0][0])

            # Filtro de Seguridad:
            # Si el índice es -1 (error interno de FAISS) o si la calificación matemática
            # es menor a nuestra barrera de seguridad, rechazamos la coincidencia.
            if indice_interno < 0 or score_certeza < threshold:
                return None

            # Conversión del índice interno de C++ al ID real de la base de datos
            return self._user_ids[indice_interno], score_certeza

    # ── Utilidades de Monitoreo ───────────────────────────────────────────

    @property
    def total(self) -> int:
        """
        Expone la cantidad total de rostros cargados en RAM.
        Usado para mostrar estadísticas en la Interfaz Gráfica de forma segura.
        """
        with self._lock:
            return self._index.ntotal

    def reset(self) -> None:
        """
        Vacía completamente la memoria RAM de rostros.
        Llamado por la función crítica 'Limpiar Sistema' en el panel de administrador.
        (Renombrado de 'clear' a 'reset' para compatibilidad con la UI).
        """
        with self._lock:
            self._index = faiss.IndexFlatIP(self._dim)
            self._user_ids = []
