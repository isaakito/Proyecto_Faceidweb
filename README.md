# FaceID Web

Versión **web** del sistema de reconocimiento facial FaceID. Reutiliza el motor de
Inteligencia Artificial (InsightFace/ArcFace), el cifrado AES-256-GCM, la búsqueda
vectorial FAISS y la base de datos PostgreSQL + pgvector del proyecto original de
escritorio, pero expone todo mediante una aplicación web (FastAPI + plantillas Jinja2).

## Características

- Autenticación de administradores (bcrypt + sesión firmada).
- Panel de control con estadísticas y actividad reciente.
- Registro de usuarios capturando la foto desde la **webcam del navegador** o subiendo un archivo.
- Reconocimiento facial en vivo desde el navegador, con cajas y confianza dibujadas sobre el video.
- Registro automático de accesos (bitácora) y de asistencia (puntual / retardo / falta).
- Gestión de horarios y exportación de reportes de asistencia en PDF.

## Requisitos

- Python 3.11.9
- PostgreSQL 16 + extensión `pgvector`
- (Opcional) NVIDIA CUDA 12 para acelerar la inferencia; si no está, usa CPU automáticamente.

## Instalación

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Configuración

Copia `.env.example` a `.env` y ajusta:

```env
DATABASE_URL=postgresql+asyncpg://postgres:TU_PASSWORD@localhost:5432/faceid_db
AES_SECRET_KEY=...           # 32 bytes en base64
CAMERA_INDEX=0
SIMILARITY_THRESHOLD=0.6
SECRET_KEY=...               # clave para firmar cookies de sesión
```

Generar una clave AES válida:

```cmd
python -c "import os, base64; print(base64.b64encode(os.urandom(32)).decode())"
```

Crear la base de datos y la extensión:

```sql
CREATE DATABASE faceid_db;
\c faceid_db
CREATE EXTENSION IF NOT EXISTS vector;
```

## Ejecución

```cmd
python run.py
```

Abre <http://127.0.0.1:8000>. Acceso por defecto: **admin / admin123**
(cámbialo tras el primer inicio de sesión).

## Estructura

```
FACEIDWEB/
├── app/            # Capa web (FastAPI, routers, servicios)
├── config/         # Configuración y acceso a PostgreSQL
├── core/           # Motor de IA, cifrado, FAISS, modelos
├── templates/      # Plantillas HTML (Jinja2)
├── static/         # CSS y JavaScript
├── run.py          # Lanzador de Uvicorn
└── requirements.txt
```

## Notas

- El archivo `.env` **no** debe subirse a Git (ya está en `.gitignore`).
- La primera vez que se usa InsightFace se descargan los modelos `buffalo_l` (~300 MB).
