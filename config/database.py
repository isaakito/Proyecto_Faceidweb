"""
Módulo: config/database.py
──────────────────────────
Responsabilidad:
    Establecer, mantener y gestionar el "Pool de Conexiones" hacia PostgreSQL.
    Define las entidades centrales (Usuario y Log) y provee herramientas para ejecutar 
    consultas a la base de datos de manera asíncrona (sin congelar la pantalla).

Relaciones:
    - Es el pilar de acceso a datos de TODO el sistema. Prácticamente cualquier archivo 
      que necesite guardar o leer algo lo importa (`get_session_factory`, `run_async`).
    - Las entidades declaradas aquí conviven con las de `core.attendance_models.py`.

Decisiones Técnicas Críticas:
    - Uso de `asyncpg`: El driver de PostgreSQL más rápido para Python. Si hubiéramos usado `psycopg2` (que es síncrono),
      la aplicación entera se congelaría durante milisegundos por cada rostro que pasa frente a la cámara.
    - Hilo Dedicado a BD (`_db_thread`): PyQt6 maneja su propio "Bucle de Eventos" (Event Loop). Mezclar el Event Loop 
      de asyncio con el de PyQt6 suele causar crasheos catastróficos. Al crear un hilo (`threading.Thread`) exclusivo
      para correr el bucle de `asyncio`, logramos que las consultas a la base de datos fluyan por su propio "carril" 
      sin estorbar jamás al dibujo de la Interfaz Gráfica.
    - Pooling (`pool_size=5`): En lugar de abrir y cerrar una conexión de red cada que detectamos un rostro 
      (lo cual es extremadamente lento), SQLAlchemy mantiene 5 conexiones vivas "en pausa". Cuando se ocupa una, 
      simplemente la despierta.
"""

import asyncio
from datetime import datetime
from typing import Optional
import threading

from sqlalchemy import String, Float, ForeignKey, LargeBinary, func, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector

from config.settings import DATABASE_URL, EMBEDDING_DIM


# ── Base Arquitectónica ──────────────────────────────────────────────

class Base(DeclarativeBase):
    """
    Clase madre de SQLAlchemy. Todas las clases que hereden de 'Base'
    serán interpretadas como tablas que deben existir en PostgreSQL.
    """
    pass


# ── Modelos de Base de Datos Base ────────────────────────────────────

class User(Base):
    """
    Entidad de Base de Datos: Usuarios (Alumnos o Empleados).
    
    Responsabilidad:
        Almacenar la identidad física y los vectores biométricos de las personas.
        Esta es la tabla más importante y crítica del sistema en términos de privacidad.
    """
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    id_number: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    
    # Define si el motor de inferencia debe dibujar la caja Verde (permitido) o Roja (denegado).
    access_level: Mapped[str] = mapped_column(String(20), nullable=False)
    
    # Vector de 512 puntos convertido a bytes y cifrado en AES-256-GCM.
    embedding_encrypted: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    
    # Foto real del usuario comprimida en JPEG. Guardada en BD para evitar problemas 
    # de permisos de carpetas o borrados accidentales en el disco duro.
    photo: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    
    registered_at: Mapped[datetime] = mapped_column(server_default=func.now())

    # ORM Relationship: Permite hacer `user.access_logs` y recibir una lista de todos sus accesos pasados.
    access_logs: Mapped[list["AccessLog"]] = relationship(back_populates="user")

    def __repr__(self) -> str:
        return f"<Usuario id={self.id} nombre='{self.full_name}' acceso={self.access_level}>"


class AccessLog(Base):
    """
    Entidad de Base de Datos: Historial Crudo de Detecciones (Raw Logs).
    
    Responsabilidad:
        Cada vez que una cámara detecta un rostro (reconocido o desconocido),
        se inserta un registro aquí. Es la "Caja Negra" del sistema.
    """
    __tablename__ = "access_logs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    
    # Puede ser Nulo porque la cámara detectará rostros "Desconocidos" que no tienen un ID.
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True)
    
    # Valores esperados: 'granted' (concedido), 'denied' (denegado), 'unknown' (desconocido)
    result: Mapped[str] = mapped_column(String(50), nullable=False)
    
    # Similitud matemática (0 a 100). Útil para que los ingenieros auditen por qué 
    # ocurrió un Falso Positivo evaluando esta calificación.
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    timestamp: Mapped[datetime] = mapped_column(server_default=func.now())

    user: Mapped[Optional["User"]] = relationship(back_populates="access_logs")


# ── Motores y Fábricas de Sesiones ───────────────────────────────────

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """
    Devuelve la maquinaria principal (Engine) que maneja el Pool de Conexiones a Postgres.
    Se usa un patrón Singleton (crea una vez, reutiliza siempre).
    """
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            DATABASE_URL,
            echo=False,  # Si se cambia a True, imprimirá todo el código SQL en la consola (útil para depurar)
            pool_size=5, # Mantener 5 conductos de red abiertos permanentemente
            max_overflow=10, # Si hay un pico de actividad, permitir hasta 10 conductos extra temporales
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """
    Devuelve la fábrica de sesiones. 
    Una 'Sesión' es el equivalente a una 'Transacción' de Base de Datos.
    """
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            get_engine(),
            expire_on_commit=False, # Optimización: Evita que SQLAlchemy haga otro SELECT oculto después de un INSERT.
        )
    return _session_factory


# ── Inicialización y Destrucción ─────────────────────────────────────

async def init_db() -> None:
    """
    Llamada una vez al arrancar `main.py`.
    Responsabilidad:
        1. Activar extensiones avanzadas en PostgreSQL (como pgvector).
        2. Crear todas las tablas si no existen.
        3. Insertar datos semilla (El usuario "admin" base y materias de prueba).
    """
    # Importación local para evitar ciclos circulares.
    # Así obligamos a SQLAlchemy a "leer" estos modelos y crear sus tablas.
    import core.attendance_models 
    from core.attendance_models import Schedule, Administrator
    from sqlalchemy import select
    import bcrypt
    from datetime import time as dt_time

    engine = get_engine()
    
    # Fase 1: Creación estructural
    async with engine.begin() as conn:
        # pgvector es vital para habilitar futuras escalabilidades del índice FAISS a BD remota
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        
        # Sincroniza la estructura de las clases Python con las tablas SQL
        await conn.run_sync(Base.metadata.create_all)

    # Fase 2: Inyección de datos predeterminados (Seeders)
    factory = get_session_factory()
    async with factory() as session:
        # 1. Administrador "Root" (si no existe)
        admin_result = await session.execute(select(Administrator).where(Administrator.username == "admin"))
        if admin_result.scalar_one_or_none() is None:
            # Bcrypt automáticamente genera un Salt aleatorio por nosotros y lo concatena al hash final.
            salt = bcrypt.gensalt()
            hashed = bcrypt.hashpw(b"admin123", salt).decode('utf-8')
            
            admin = Administrator(
                username="admin", 
                password_hash=hashed, 
                must_change_password=True # Fuerza al usuario a cambiar 'admin123' inmediatamente
            )
            session.add(admin)

        # 2. Horarios por defecto para que el sistema tenga con qué interactuar en el primer despliegue
        sched_result = await session.execute(select(Schedule).where(Schedule.subject_code == "CCOS 254"))
        if sched_result.scalar_one_or_none() is None:
            sched1 = Schedule(
                subject_name="Sistemas Operativos II",
                subject_code="CCOS 254",
                teacher_name="Josué Pérez Lucero",
                day_of_week=0, # Lunes
                start_time=dt_time(11, 0),
                end_time=dt_time(13, 0),
                room_name="Laboratorio 2"
            )
            session.add(sched1)

        sched_result2 = await session.execute(select(Schedule).where(Schedule.subject_code == "ICCS 256"))
        if sched_result2.scalar_one_or_none() is None:
            sched2 = Schedule(
                subject_name="Base de Datos para Ingeniería",
                subject_code="ICCS 256",
                teacher_name="Brenda Iturbide Martínez",
                day_of_week=2, # Miércoles
                start_time=dt_time(11, 0),
                end_time=dt_time(13, 0),
                room_name="Laboratorio 2"
            )
            session.add(sched2)

        # Confirmar los cambios (Commit)
        await session.commit()


async def dispose_engine() -> None:
    """
    Cierra cortésmente todas las conexiones a la Base de Datos.
    Llamado al cerrar la aplicación para evitar que queden conexiones huérfanas o "Zombies" en PostgreSQL.
    """
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None


# ── Magia de Concurrencia: Integración PyQt6 <-> Asyncio ─────────────

_db_loop: asyncio.AbstractEventLoop | None = None
_db_thread: threading.Thread | None = None

def _start_background_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Función de arranque para el hilo dedicado de la base de datos."""
    asyncio.set_event_loop(loop)
    loop.run_forever()

def get_db_loop() -> asyncio.AbstractEventLoop:
    """
    Crea e inicia el hilo de la base de datos (Daemon Thread) si no existe.
    Un "Daemon Thread" morirá automáticamente cuando se cierre la aplicación principal.
    """
    global _db_loop, _db_thread
    if _db_loop is None:
        _db_loop = asyncio.new_event_loop()
        _db_thread = threading.Thread(target=_start_background_loop, args=(_db_loop,), daemon=True)
        _db_thread.start()
    return _db_loop

def run_async(coro):
    """
    Puente Crítico del Sistema.
    
    Responsabilidad:
        Permite a cualquier parte del código normal de Python (síncrono) enviar una 
        tarea a la base de datos (asíncrona) y esperar su resultado.
        
    Cómo funciona:
        Empuja la función deseada (coroutine) al bucle que corre en el hilo secundario
        (`_db_thread`) y espera de manera segura (thread-safe) a que termine.
    """
    loop = get_db_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result()
