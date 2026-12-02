"""Rutas de autenticación del panel web."""

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import select

import bcrypt

from app.templating import templates
from config.database import get_session_factory
from core.attendance_models import Administrator

router = APIRouter()


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    if request.session.get("admin"):
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse(
        request, "login.html", {"admin": None, "error": None}
    )


@router.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    factory = get_session_factory()
    async with factory() as session:
        result = await session.execute(
            select(Administrator).where(Administrator.username == username)
        )
        admin = result.scalar_one_or_none()

    if admin and bcrypt.checkpw(password.encode("utf-8"), admin.password_hash.encode("utf-8")):
        request.session["admin"] = {
            "id": admin.id,
            "username": admin.username,
            "must_change": admin.must_change_password,
        }
        return RedirectResponse("/", status_code=303)

    return templates.TemplateResponse(
        request,
        "login.html",
        {"admin": None, "error": "Usuario o contraseña incorrectos."},
        status_code=401,
    )


@router.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)
