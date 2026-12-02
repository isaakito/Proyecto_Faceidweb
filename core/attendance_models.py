"""
Módulo: core/attendance_models.py
─────────────────────────────────
Responsabilidad:
    Definir el esquema relacional de la base de datos (PostgreSQL) usando el ORM de SQLAlchemy 2.0.
    Sirve como puente entre los objetos de Python en memoria y las tablas SQL en disco.

Relaciones:
    - Es importado por `config.database.py` durante la inicialización (`Base.metadata.create_all`) para crear las tablas físicas si no existen.
    - Utilizado intensivamente por `core.attendance_manager.py` para leer horarios y escribir asistencias.

Decisiones Técnicas Críticas:
    - Uso del paradigma "Declarative Mapping" (`Mapped[tipo]`) introducido en SQLAlchemy 2.0. 
      Esto provee tipado fuerte estático, permitiendo a los analizadores de código (como mypy o Pylance)
      detectar errores antes de ejecutar la aplicación, lo que es vital en sistemas de producción.
    - Claves Foráneas Estrictas (`ForeignKey`): Se garantiza la integridad referencial. 
      Si se intenta borrar un `User` que tiene `Attendance` o `AccessLog` vinculados, la base de datos 
      bloqueará la acción (a menos que se use un borrado en cascada), previniendo bases de datos corruptas u huérfanas.
"""

from datetime import datetime, time, date
from typing import Optional

from sqlalchemy import String, Integer, Boolean, ForeignKey, Time, Date, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from config.database import Base


class Administrator(Base):
    """
    Entidad de Base de Datos: Administradores.
    
    Responsabilidad:
        Almacenar de forma segura el registro del personal de IT o RRHH que tiene 
        permisos para entrar al Panel de Control (ui/admin_panel_view.py).
    
    Seguridad:
        La columna `password_hash` NUNCA guarda contraseñas reales. Guarda hashes 
        criptográficos unidireccionales generados por Bcrypt. Si la tabla es robada, 
        las cuentas permanecen seguras.
    """
    __tablename__ = "administrators"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    
    # 128 caracteres acomoda holgadamente el hash generado por Bcrypt ($2b$...)
    password_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    
    # Bandera para forzar a un nuevo administrador a cambiar su clave temporal la primera vez que entra.
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    
    # Fecha de creación manejada automáticamente por el motor de base de datos (server_default).
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Schedule(Base):
    """
    Entidad de Base de Datos: Horarios de Clases o Turnos Laborales.
    
    Responsabilidad:
        Definir las "ventanas de tiempo" en las cuales el sistema de asistencia (`AttendanceManager`)
        espera que las personas se presenten frente a la cámara.
    """
    __tablename__ = "schedules"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    subject_name: Mapped[str] = mapped_column(String(100), nullable=False)
    subject_code: Mapped[str] = mapped_column(String(20), nullable=False)
    teacher_name: Mapped[str] = mapped_column(String(100), nullable=False)
    
    # Enum Numérico: 0=Lunes, 1=Martes ... 6=Domingo.
    # Esta convención obedece al estándar de la función datetime.weekday() de Python
    # y la función EXTRACT(DOW) de PostgreSQL.
    day_of_week: Mapped[int] = mapped_column(Integer, nullable=False)
    
    start_time: Mapped[time] = mapped_column(Time, nullable=False)
    end_time: Mapped[time] = mapped_column(Time, nullable=False)
    room_name: Mapped[str] = mapped_column(String(50), nullable=False)
    
    # Soft-delete: En bases de datos corporativas nunca se borran horarios históricos 
    # (porque romperían los reportes pasados). Se cambia esta bandera a False.
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class Attendance(Base):
    """
    Entidad de Base de Datos: Registros Históricos de Asistencia.
    
    Responsabilidad:
        Almacenar el resultado de la evaluación matemática del `AttendanceManager` cada vez
        que un usuario registrado pasa frente a la cámara, o cuando una clase termina y 
        alguien no se presentó.
    """
    __tablename__ = "attendance"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    
    # Integridad Referencial: Relaciona este registro con el modelo `User` en `config.database.py`
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False)
    
    # Integridad Referencial: Relaciona este registro con la tabla `schedules`
    schedule_id: Mapped[int] = mapped_column(ForeignKey("schedules.id"), nullable=False)
    
    date: Mapped[date] = mapped_column(Date, nullable=False)
    
    # Puede ser NULO porque si el sistema genera una "Falta" automática, no hay hora de check-in física.
    check_in_time: Mapped[Optional[time]] = mapped_column(Time, nullable=True)
    
    # Clasificador estricto esperado por el Dashboard (Matplotlib): 'puntual', 'retardo', 'falta'
    status: Mapped[str] = mapped_column(String(20), nullable=False)  
    
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    # ORM Relationships: Permite acceder a `attendance.user.full_name` sin hacer JOINS manuales en Python.
    user = relationship("User", foreign_keys=[user_id])
    schedule = relationship("Schedule", foreign_keys=[schedule_id])


class AdminLog(Base):
    """
    Entidad de Base de Datos: Bitácora de Auditoría (Audit Log).
    
    Responsabilidad:
        Rastrear y almacenar inmutablemente todas las acciones críticas ejecutadas en el Panel de Administración.
        Esto es un requerimiento legal en sistemas de control de acceso corporativo.
    """
    __tablename__ = "admin_logs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    
    # La FK es opcional (Nullable) porque ciertos eventos (como mantenimientos automáticos del sistema)
    # podrían no estar asociados a un humano en particular.
    admin_id: Mapped[Optional[int]] = mapped_column(ForeignKey("administrators.id"), nullable=True)
    
    # Categoría del evento. Útil para filtrar en la UI (ej. 'LOGIN', 'TOTAL_RESET', 'USER_ADD')
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    
    # Texto humano con los pormenores del evento.
    description: Mapped[str] = mapped_column(String(500), nullable=False)
    
    timestamp: Mapped[datetime] = mapped_column(server_default=func.now())

    # ORM Relationships: Permite extraer el nombre del administrador para mostrarlo en la tabla visual.
    admin = relationship("Administrator", foreign_keys=[admin_id])
