"""
Módulo: core/encryption.py
──────────────────────────
Responsabilidad:
    Proteger la privacidad biométrica de los usuarios mediante encriptación simétrica autenticada (AES-256-GCM).
    Este archivo garantiza que, incluso si la base de datos es vulnerada o robada, 
    los rostros (embeddings) sean ilegibles sin la clave maestra alojada físicamente en el servidor (.env).

Relaciones:
    - Instanciado una única vez por `main.py` pasando la clave maestra del entorno.
    - Utilizado por `ui.registration_view.py` para cifrar el rostro antes de insertarlo a PostgreSQL.
    - Utilizado por `config.database.py` (indirectamente a través del flujo) y `main.py` para descifrar todos los rostros y cargarlos a FAISS al iniciar el programa.

Decisiones Técnicas Críticas:
    - Se eligió AES en modo GCM (Galois/Counter Mode) en lugar de modos clásicos como CBC.
      GCM no solo cifra los datos, sino que además adjunta una "Etiqueta de Autenticación" (Auth Tag).
      Si un atacante intenta alterar un solo bit del vector cifrado en la base de datos, 
      el algoritmo lo detectará al intentar descifrar y arrojará un error, previniendo inyección de datos falsos.
    - El uso de primitivas `hazmat` (Hazardous Materials) de la librería `cryptography` ofrece 
      el máximo rendimiento, crucial cuando se tienen que descifrar miles de rostros en segundos al arrancar la app.
"""

import os
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class AESCipher:
    """
    Motor criptográfico principal del sistema.

    Por qué existe:
        Los embeddings faciales caen bajo regulaciones de protección de datos (ej. GDPR, Leyes de Privacidad).
        Almacenar una huella biométrica en texto plano es una negligencia crítica. Esta clase 
        asegura el cumplimiento de normativas de seguridad empresarial.
    """

    # Tamaño estricto dictado por el estándar del NIST para el modo GCM.
    # Un "Nonce" (Number used ONCE) de 12 bytes permite que incluso si dos personas
    # tuvieran matemáticamente el mismo rostro, sus versiones cifradas en la base de datos 
    # se vean completamente distintas, dificultando ataques de reconocimiento de patrones.
    _NONCE_SIZE = 12

    def __init__(self, key: bytes) -> None:
        """
        Inyecta la clave maestra al motor de cifrado.

        Args:
            key: Array de 32 bytes puros (256 bits). Generalmente extraída y decodificada 
                 (desde base64 o hexadecimal) a partir del archivo `.env`.

        Riesgos si se altera:
            Cambiar la longitud de la clave romperá la instancia de AESGCM.
            Perder esta clave significa la pérdida irrecuperable de toda la base de datos de usuarios.
        """
        if len(key) != 32:
            raise ValueError(
                f"Fallo de seguridad: La clave AES-256 debe tener estrictamente 32 bytes. Se recibieron {len(key)}"
            )
        # Se pre-computan las tablas internas de AESGCM para que las miles de llamadas 
        # a encrypt/decrypt sean lo más veloces posibles.
        self._aesgcm = AESGCM(key)

    # ── Capa Base: Operaciones con Bytes ──────────────────────────────────

    def encrypt(self, plaintext: bytes) -> bytes:
        """
        Aplica el algoritmo AES-256-GCM sobre cualquier secuencia de bytes.

        Args:
            plaintext: Datos en texto plano o crudos que necesitan protección.

        Returns:
            Una cadena de bytes estructurada como: [Nonce (12 bytes)] + [Texto Cifrado] + [Etiqueta MAC (16 bytes implícita)].
            
        Decisión Técnica:
            El Nonce no es un secreto, es simplemente un inicializador aleatorio único.
            Por ello, se concatena al principio del resultado cifrado para que 
            la función `decrypt` pueda leerlo sin necesidad de guardarlo en una columna separada en la BD.
        """
        nonce = os.urandom(self._NONCE_SIZE)
        
        # associated_data=None: No se añaden metadatos adicionales sin cifrar a la verificación de integridad.
        ciphertext_and_tag = self._aesgcm.encrypt(nonce, plaintext, associated_data=None)
        
        return nonce + ciphertext_and_tag

    def decrypt(self, data: bytes) -> bytes:
        """
        Revierte el proceso de cifrado, verificando primero la autenticidad matemática de los datos.

        Args:
            data: La cadena completa proveniente de la base de datos ([Nonce] + [Cifrado+Tag]).

        Returns:
            Los bytes originales (plaintext).

        Excepciones:
            Lanzará `InvalidTag` si los datos fueron alterados o si se usa una clave incorrecta.
        """
        nonce = data[: self._NONCE_SIZE]
        ciphertext_and_tag = data[self._NONCE_SIZE :]
        
        return self._aesgcm.decrypt(nonce, ciphertext_and_tag, associated_data=None)

    # ── Capa de Abstracción: Operaciones con Embeddings (NumPy) ───────────

    def encrypt_embedding(self, embedding: np.ndarray) -> bytes:
        """
        Serializa un array matemático de NumPy a una cadena binaria y lo encripta.

        Args:
            embedding: Vector biométrico de 512 números flotantes (float32).

        Returns:
            Bytes encriptados listos para ser guardados en la columna `LargeBinary` (bytea) de PostgreSQL.
        """
        # .tobytes() convierte el arreglo de memoria contigua C-like a una cadena de bytes nativa de Python.
        raw_bytes = embedding.astype(np.float32).tobytes()
        return self.encrypt(raw_bytes)

    def decrypt_embedding(self, data: bytes) -> np.ndarray:
        """
        Descifra la información binaria y la reconstruye en su forma matemática original.

        Args:
            data: El paquete cifrado extraído de la base de datos.

        Returns:
            Vector `np.ndarray` de tipo float32, listo para ser inyectado en el índice FAISS.
        """
        raw_bytes = self.decrypt(data)
        
        # np.frombuffer lee los bytes puros y los interpreta como números flotantes,
        # restaurando la matriz exacta que teníamos antes de cifrar.
        return np.frombuffer(raw_bytes, dtype=np.float32)
