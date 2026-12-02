"""
Módulo: core/embedder.py
────────────────────────
Responsabilidad:
    Procesar y limpiar los datos matemáticos brutos generados por el modelo de IA (ArcFace) 
    para convertirlos en vectores estandarizados (embeddings) de 512 dimensiones.

Relaciones:
    - Invocado por `ui.registration_view.py` al dar de alta un nuevo usuario para guardar su rostro.
    - Invocado por `core.faiss_index.py` y `core.inference.py` para comparar el rostro actual contra la base de datos.

Decisiones Técnicas Críticas:
    - Normalización L2 (Euclidiana): El motor de búsqueda FAISS está configurado como `IndexFlatIP` (Index Flat Inner Product). 
      Para que el "Inner Product" (Producto Punto) matemáticamente equivalga a la "Similitud del Coseno", 
      ambos vectores deben tener una longitud (norma L2) exactamente igual a 1. 
      Si este archivo no dividiera el vector por su norma, FAISS arrojaría valores de similitud inflados o erráticos, 
      lo que permitiría que impostores abrieran el sistema (Falsos Positivos) o bloqueara a usuarios legítimos (Falsos Negativos).
"""

import numpy as np
from core.detector import DetectedFace


class FaceEmbedder:
    """
    Clase utilitaria (sin estado) para la manipulación y normalización de firmas biométricas.
    
    Por qué existe:
        InsightFace ya extrae el embedding durante el paso de detección (gracias al modelo integrado buffalo_l).
        Sin embargo, no podemos confiar en que esos números en bruto vengan perfectamente listos para FAISS.
        Esta clase actúa como un filtro de calidad matemático.
    """

    # Dimensión estricta dictada por el modelo ArcFace. 
    # Alterar este número romperá la compatibilidad con todas las bases de datos guardadas.
    EMBEDDING_DIM = 512

    @staticmethod
    def get_embedding(face: DetectedFace) -> np.ndarray | None:
        """
        Extrae, aplana y normaliza matemáticamente el vector facial.

        Args:
            face: Objeto que contiene los datos detectados por `core.detector.py`.

        Returns:
            Vector unidimensional de numpy (float32) con norma L2 igual a 1.
            Retorna None si la IA falló en extraer las características o si la dimensión es incorrecta.

        Consecuencias de modificar esto:
            Cambiar el tipo de dato de `float32` a `float64` destruiría la compatibilidad con FAISS y duplicaría el consumo de memoria.
        """
        if face.embedding is None:
            return None

        # flatten() asegura que sea un vector 1D (un simple arreglo de números), no una matriz.
        emb = face.embedding.astype(np.float32).flatten()

        # Validación de integridad: Evita insertar vectores rotos en el índice.
        if emb.shape[0] != FaceEmbedder.EMBEDDING_DIM:
            return None

        # Norma L2: Se calcula la longitud total del vector usando el Teorema de Pitágoras generalizado.
        norm = np.linalg.norm(emb)
        
        # Evitar división por cero en caso de que la red neuronal colapse y devuelva un vector de ceros absolutos.
        if norm < 1e-10:
            return None

        # Se divide cada uno de los 512 números por la longitud total, convirtiendo el vector en un "Vector Unitario".
        return emb / norm

    @staticmethod
    def compute_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Calcula qué tan parecidos son dos rostros comparando sus vectores.
        
        Por qué se usa el Producto Punto:
            Como `get_embedding` ya garantizó que ambos vectores son unitarios (norma = 1),
            el producto punto (`np.dot`) es matemáticamente idéntico al Coseno del ángulo entre ellos.
            Esto es muchísimo más rápido de procesar para el CPU que calcular distancias euclidianas.

        Returns:
            Un valor flotante entre -1.0 y 1.0. 
            - 1.0 significa que los rostros son idénticos.
            - 0.0 significa que no tienen relación.
            - Valores negativos indican características diametralmente opuestas.
        """
        return float(np.dot(emb1, emb2))
