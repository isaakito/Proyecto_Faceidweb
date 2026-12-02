"""
Módulo: config/settings.py
──────────────────────────
Responsabilidad:
    Punto de entrada único de todas las variables críticas del entorno (Environment Variables).
    Se encarga de parsear, tipar y validar las configuraciones de seguridad antes de que 
    el resto del programa intente arrancar.

Relaciones:
    - Es el primer módulo en ser evaluado durante la carga del sistema.
    - Exporta constantes inmutables usadas por `database.py`, `encryption.py` y `inference.py`.

Decisiones Técnicas Críticas:
    - Falla Rápida (Fail-Fast): Si falta una variable crítica (como la clave AES) o si 
      está mal formateada, el sistema invoca `sys.exit(1)` inmediatamente abortando la ejecución. 
      Es preferible que el programa no arranque a que corra con configuraciones corruptas o inseguras.
    - Desacoplamiento de Secretos: Ninguna contraseña ni clave de base de datos se escribe en el código fuente.
      Esto previene que credenciales corporativas se filtren accidentalmente si este código se sube a Github.
"""

import os
import sys
import base64
from pathlib import Path
from dotenv import load_dotenv

# ── Descubrimiento de Configuración ───────────────────────────────────

# Resuelve matemáticamente la ruta absoluta del archivo `.env` asumiendo que 
# se encuentra exactamente dos carpetas arriba de este archivo.
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

# Inyecta los pares llave-valor del `.env` en el módulo `os.environ` de Python.
load_dotenv(_ENV_PATH)


def _require(name: str) -> str:
    """
    Función de vigilancia de configuración.

    Por qué existe:
        El método `os.getenv` por defecto devuelve `None` si la variable no existe. 
        Si se lo pasamos a SQLAlchemy, arrojará un error arcano kilómetros más adentro.
        Esta función aborta en la línea cero con un mensaje humano claro.
    """
    value = os.getenv(name)
    if not value:
        print(f"[ERROR CRÍTICO] La variable de seguridad obligatoria '{name}' no fue encontrada en el archivo .env")
        sys.exit(1)
    return value


# ── Validaciones de Seguridad y Bases de Datos ────────────────────────

# Cadena de conexión estricta de SQLAlchemy esperada en formato de driver asíncrono.
# Ejemplo: postgresql+asyncpg://usuario:password@localhost:5432/dbname
DATABASE_URL: str = _require("DATABASE_URL")

# La clave AES maestra es binaria (caracteres no imprimibles). 
# Por ello, se almacena en el `.env` codificada en Base64.
_aes_b64: str = _require("AES_SECRET_KEY")

try:
    # Intenta revertir el Base64 a bytes puros
    AES_KEY: bytes = base64.b64decode(_aes_b64)
    
    # Verificación criptográfica: El estándar AES-256 demanda exactamente 256 bits (32 bytes).
    if len(AES_KEY) != 32:
        raise ValueError(f"Violación del estándar: La clave AES debe tener 32 bytes de longitud, la actual tiene {len(AES_KEY)}")
except Exception as exc:
    print(f"[ERROR CRÍTICO] Corrupción en AES_SECRET_KEY: {exc}")
    sys.exit(1)


# ── Configuraciones de Hardware e IA ──────────────────────────────────

# En sistemas operativos Windows/Linux, 0 suele ser la cámara web principal.
# 1 o superior apuntará a cámaras USB secundarias o tarjetas capturadoras.
CAMERA_INDEX: int = int(os.getenv("CAMERA_INDEX", "0"))

# El Umbral de Similitud (Cosine Similarity Threshold).
# 0.6 (60%) es el estándar de la industria para ArcFace. 
# Bajar a 0.5 aumentará los Falsos Positivos (confundirá a dos personas distintas).
# Subir a 0.7 aumentará los Falsos Negativos (rechazará a la persona legítima si usa lentes o cambia la luz).
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.6"))


# ── Constantes Fijas Inmutables ───────────────────────────────────────

# Tamaño de salida de la Red Neuronal buffalo_l. Cambiar esto colapsará el índice FAISS.
EMBEDDING_DIM: int = 512

# Tamaño de resolución con el que trabaja el detector facial antes de extraer el rostro.
# Mayor tamaño = detecta rostros lejanos pero hunde los FPS.
DET_SIZE: tuple[int, int] = (640, 640)

# Umbral de confianza inicial (No confundir con Similarity_Threshold).
# Ignora cualquier mancha en la pantalla de la que la IA no esté 50% segura de que es un rostro humano.
MIN_DET_SCORE: float = 0.5
