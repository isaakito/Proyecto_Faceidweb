"""Dependencias compartidas de FastAPI (sesión de BD, autenticación)."""

from fastapi import HTTPException, Request

from config.database import get_session_factory


async def get_session():
    """Entrega una sesión asíncrona de SQLAlchemy por petición."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


def get_face(request: Request):
    """Devuelve el servicio de reconocimiento cargado en el arranque."""
    return request.app.state.face


def current_admin(request: Request):
    """Devuelve el administrador logueado o None."""
    return request.session.get("admin")


def require_admin(request: Request):
    """Dependencia que exige sesión de administrador válida."""
    admin = request.session.get("admin")
    if not admin:
        raise HTTPException(status_code=401, detail="No autenticado")
    return admin
