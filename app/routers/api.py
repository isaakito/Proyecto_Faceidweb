"""API REST consumida por el frontend (JSON)."""

from datetime import date, time as dt_time

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from sqlalchemy import delete, func, select

from app.deps import get_session, require_admin
from app.services import build_attendance_pdf
from config.database import AccessLog, User
from core.attendance_models import Attendance, Schedule

router = APIRouter()


@router.get("/api/stats")
async def stats(request: Request, admin=Depends(require_admin), session=Depends(get_session)):
    users = (await session.execute(select(func.count()).select_from(User))).scalar()
    logs = (await session.execute(select(func.count()).select_from(AccessLog))).scalar()
    today = (
        await session.execute(
            select(func.count()).select_from(Attendance).where(Attendance.date == date.today())
        )
    ).scalar()
    return {
        "users": users,
        "logs": logs,
        "attendance_today": today,
        "provider": request.app.state.face.provider,
    }


@router.post("/api/users/register")
async def register_user(
    request: Request,
    full_name: str = Form(...),
    id_number: str = Form(...),
    access_level: str = Form(...),
    file: UploadFile = File(...),
    admin=Depends(require_admin),
    session=Depends(get_session),
):
    data = await file.read()
    try:
        result = await request.app.state.face.register(
            session, full_name, id_number, access_level, data
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "user": result}


@router.post("/api/users/{user_id}/delete")
async def delete_user(
    user_id: int,
    request: Request,
    admin=Depends(require_admin),
    session=Depends(get_session),
):
    await session.execute(delete(AccessLog).where(AccessLog.user_id == user_id))
    await session.execute(delete(Attendance).where(Attendance.user_id == user_id))
    await session.execute(delete(User).where(User.id == user_id))
    await session.commit()
    await request.app.state.face.load_index(session)
    return {"ok": True}


@router.post("/api/recognize")
async def recognize(
    request: Request,
    file: UploadFile = File(...),
    admin=Depends(require_admin),
    session=Depends(get_session),
):
    data = await file.read()
    try:
        faces = await request.app.state.face.recognize(session, data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "faces": faces}


def _parse_time(value: str) -> dt_time:
    parts = value.split(":")
    return dt_time(int(parts[0]), int(parts[1]))


@router.post("/api/schedules")
async def create_schedule(
    subject_name: str = Form(...),
    subject_code: str = Form(...),
    teacher_name: str = Form(...),
    day_of_week: int = Form(...),
    start_time: str = Form(...),
    end_time: str = Form(...),
    room_name: str = Form(...),
    admin=Depends(require_admin),
    session=Depends(get_session),
):
    schedule = Schedule(
        subject_name=subject_name,
        subject_code=subject_code,
        teacher_name=teacher_name,
        day_of_week=day_of_week,
        start_time=_parse_time(start_time),
        end_time=_parse_time(end_time),
        room_name=room_name,
        is_active=True,
    )
    session.add(schedule)
    await session.commit()
    return {"ok": True, "id": schedule.id}


@router.post("/api/schedules/{schedule_id}/delete")
async def delete_schedule(
    schedule_id: int,
    admin=Depends(require_admin),
    session=Depends(get_session),
):
    schedule = (
        await session.execute(select(Schedule).where(Schedule.id == schedule_id))
    ).scalar_one_or_none()
    if schedule:
        schedule.is_active = False
        await session.commit()
    return {"ok": True}


@router.get("/reports/attendance.pdf")
async def attendance_report(admin=Depends(require_admin), session=Depends(get_session)):
    rows = (
        await session.execute(
            select(Attendance, User.full_name, User.id_number, Schedule.subject_name)
            .join(User, Attendance.user_id == User.id)
            .join(Schedule, Attendance.schedule_id == Schedule.id)
            .order_by(Attendance.date.desc(), Attendance.id.desc())
        )
    ).all()
    data = [
        {
            "date": att.date,
            "subject_name": subject,
            "full_name": name,
            "id_number": id_number,
            "status": att.status,
        }
        for att, name, id_number, subject in rows
    ]
    pdf = build_attendance_pdf(data, "Todas las asistencias")
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=asistencia.pdf"},
    )
