"""Aplicación FastAPI de FaceID Web."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from starlette.middleware.sessions import SessionMiddleware

from app.routers import api, auth
from app.services import FaceService, finalize_finished_classes
from app.templating import BASE_DIR, templates
from config.database import AccessLog, User, get_session_factory, init_db
from core.attendance_models import Attendance, Schedule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("faceid.web")

SECRET_KEY = os.getenv("SECRET_KEY", "faceid-dev-secret-cambiar-en-produccion")


async def attendance_loop() -> None:
    """Tarea de fondo: cada minuto cierra clases y aplica faltas automáticas."""
    while True:
        await asyncio.sleep(60)
        try:
            factory = get_session_factory()
            async with factory() as session:
                await finalize_finished_classes(session)
        except Exception as exc:
            log.warning("Loop de asistencia: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Inicializando FaceID Web...")
    await init_db()
    face = FaceService()
    factory = get_session_factory()
    async with factory() as session:
        total = await face.load_index(session)
    app.state.face = face
    log.info("Sistema listo: %s rostros cargados. Proveedor: %s", total, face.provider)
    task = asyncio.create_task(attendance_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="FaceID Web", lifespan=lifespan)
app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    session_cookie="faceid_session",
    max_age=60 * 60 * 8,
)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.include_router(auth.router)
app.include_router(api.router)


def _admin(request: Request):
    return request.session.get("admin")


def _ctx(request: Request, **extra):
    ctx = {
        "request": request,
        "admin": _admin(request),
        "provider": request.app.state.face.provider,
    }
    ctx.update(extra)
    return ctx


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    if not _admin(request):
        return RedirectResponse("/login", status_code=303)
    factory = get_session_factory()
    async with factory() as session:
        users = (await session.execute(select(func.count()).select_from(User))).scalar()
        logs = (await session.execute(select(func.count()).select_from(AccessLog))).scalar()
        attendance_today = (
            await session.execute(
                select(func.count()).select_from(Attendance).where(Attendance.date == date.today())
            )
        ).scalar()
        recent_rows = (
            await session.execute(
                select(AccessLog, User.full_name)
                .outerjoin(User, AccessLog.user_id == User.id)
                .order_by(AccessLog.timestamp.desc())
                .limit(12)
            )
        ).all()

    recent = [
        {
            "name": name or "Desconocido",
            "result": entry.result,
            "confidence": entry.confidence,
            "timestamp": entry.timestamp,
        }
        for entry, name in recent_rows
    ]
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        _ctx(request, users=users, logs=logs, attendance_today=attendance_today, recent=recent),
    )


@app.get("/users", response_class=HTMLResponse)
async def users_page(request: Request):
    if not _admin(request):
        return RedirectResponse("/login", status_code=303)
    factory = get_session_factory()
    async with factory() as session:
        users = (await session.execute(select(User).order_by(User.id.desc()))).scalars().all()
    return templates.TemplateResponse(request, "users.html", _ctx(request, users=users))


@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    if not _admin(request):
        return RedirectResponse("/login", status_code=303)
    return templates.TemplateResponse(request, "register.html", _ctx(request))


@app.get("/recognize", response_class=HTMLResponse)
async def recognize_page(request: Request):
    if not _admin(request):
        return RedirectResponse("/login", status_code=303)
    return templates.TemplateResponse(request, "recognize.html", _ctx(request))


@app.get("/attendance", response_class=HTMLResponse)
async def attendance_page(request: Request):
    if not _admin(request):
        return RedirectResponse("/login", status_code=303)
    factory = get_session_factory()
    async with factory() as session:
        rows = (
            await session.execute(
                select(Attendance, User.full_name, User.id_number, Schedule.subject_name)
                .join(User, Attendance.user_id == User.id)
                .join(Schedule, Attendance.schedule_id == Schedule.id)
                .order_by(Attendance.date.desc(), Attendance.id.desc())
                .limit(300)
            )
        ).all()
    records = [
        {
            "date": att.date,
            "check_in": att.check_in_time,
            "status": att.status,
            "full_name": name,
            "id_number": id_number,
            "subject": subject,
        }
        for att, name, id_number, subject in rows
    ]
    return templates.TemplateResponse(request, "attendance.html", _ctx(request, records=records))


@app.get("/logs", response_class=HTMLResponse)
async def logs_page(request: Request):
    if not _admin(request):
        return RedirectResponse("/login", status_code=303)
    factory = get_session_factory()
    async with factory() as session:
        rows = (
            await session.execute(
                select(AccessLog, User.full_name, User.id_number)
                .outerjoin(User, AccessLog.user_id == User.id)
                .order_by(AccessLog.timestamp.desc())
                .limit(300)
            )
        ).all()
    records = [
        {
            "timestamp": entry.timestamp,
            "result": entry.result,
            "confidence": entry.confidence,
            "full_name": name or "Desconocido",
            "id_number": id_number,
        }
        for entry, name, id_number in rows
    ]
    return templates.TemplateResponse(request, "logs.html", _ctx(request, records=records))


@app.get("/schedules", response_class=HTMLResponse)
async def schedules_page(request: Request):
    if not _admin(request):
        return RedirectResponse("/login", status_code=303)
    factory = get_session_factory()
    async with factory() as session:
        schedules = (
            await session.execute(
                select(Schedule).order_by(Schedule.day_of_week, Schedule.start_time)
            )
        ).scalars().all()
    return templates.TemplateResponse(request, "schedules.html", _ctx(request, schedules=schedules))
