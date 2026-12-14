<h1 align="center">FaceID Web — Reconocimiento facial en el navegador</h1>

<p align="center">
  Versión web del sistema FaceID: mismo motor de IA (<b>InsightFace/ArcFace</b>), cifrado <b>AES-256-GCM</b>,<br>
  búsqueda vectorial <b>FAISS</b> y <b>PostgreSQL + pgvector</b>, ahora con <b>FastAPI</b> y plantillas Jinja2.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11.9-000000?style=for-the-badge&logo=python&logoColor=3776AB" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-000000?style=for-the-badge&logo=fastapi&logoColor=009688" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Jinja2-000000?style=for-the-badge&logo=jinja&logoColor=B41717" alt="Jinja2" />
  <img src="https://img.shields.io/badge/InsightFace-ArcFace-000000?style=for-the-badge&logo=opencv&logoColor=5C3EE8" alt="InsightFace" />
  <img src="https://img.shields.io/badge/PostgreSQL-16-000000?style=for-the-badge&logo=postgresql&logoColor=4169E1" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/pgvector-000000?style=for-the-badge&logo=postgresql&logoColor=4169E1" alt="pgvector" />
  <img src="https://img.shields.io/badge/FAISS-000000?style=for-the-badge" alt="FAISS" />
  <img src="https://img.shields.io/badge/AES--256--GCM-000000?style=for-the-badge" alt="AES-256-GCM" />
  <img src="https://img.shields.io/badge/Uvicorn-000000?style=for-the-badge" alt="Uvicorn" />
</p>

<p align="center">
  <a href="https://github.com/isaakito/Proyecto_Faceidweb"><img src="https://img.shields.io/badge/Repositorio-000000?style=for-the-badge&logo=github&logoColor=white" alt="Repositorio" /></a>
  <a href="https://github.com/isaakito/sistema-asistencia-facial"><img src="https://img.shields.io/badge/Versi%C3%B3n%20escritorio-000000?style=for-the-badge&logo=qt&logoColor=41CD52" alt="Versión escritorio" /></a>
  <a href="https://github.com/isaakito"><img src="https://img.shields.io/badge/Perfil-000000?style=for-the-badge&logo=github&logoColor=9ECE6A" alt="Perfil" /></a>
</p>

---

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

---

<p align="center">
  <b>Isaac Aparicio Bravo</b><br>
  <sub>Estudiante de Ingeniería en Ciencias de la Computación</sub>
</p>

<p align="center">
  <a href="https://github.com/isaakito"><img src="https://img.shields.io/badge/GitHub-000000?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" /></a>
  <a href="https://github.com/isaakito?tab=repositories"><img src="https://img.shields.io/badge/Repositorios-000000?style=for-the-badge&logo=github&logoColor=58A6FF" alt="Repositorios" /></a>
  <a href="https://github.com/isaakito/isaakito"><img src="https://img.shields.io/badge/Perfil-000000?style=for-the-badge&logo=github&logoColor=9ECE6A" alt="Perfil" /></a>
</p>
