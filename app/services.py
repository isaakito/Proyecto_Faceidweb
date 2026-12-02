"""Servicios de negocio de FaceID Web (sin dependencias de PyQt6)."""

from __future__ import annotations

import io
import logging
import time
from datetime import datetime, timedelta

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import and_, select

from config.database import AccessLog, User
from config.settings import (
    AES_KEY,
    DET_SIZE,
    EMBEDDING_DIM,
    MIN_DET_SCORE,
)
from core.attendance_models import Attendance, Schedule
from core.detector import FaceDetector
from core.embedder import FaceEmbedder
from core.encryption import AESCipher
from core.faiss_index import FaissIndex

log = logging.getLogger("faceid.web")


def _decode(image_bytes: bytes) -> np.ndarray:
    """Convierte los bytes de una imagen (JPEG/PNG) a una matriz BGR de OpenCV."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("No se pudo decodificar la imagen.")
    return img


class FaceService:
    """Orquesta detección, embeddings, FAISS, cifrado y base de datos."""

    def __init__(self) -> None:
        log.info("Cargando motor InsightFace...")
        self.detector = FaceDetector(det_size=DET_SIZE, min_det_score=MIN_DET_SCORE)
        self.cipher = AESCipher(AES_KEY)
        self.faiss = FaissIndex(dimension=EMBEDDING_DIM)
        self._user_cache: dict[int, dict] = {}
        self._last_log: dict[int, float] = {}
        self._log_throttle = 5.0
        log.info("Motor de IA listo (proveedor: %s)", self.detector.provider)

    @property
    def provider(self) -> str:
        return self.detector.provider

    async def load_index(self, session) -> int:
        """Descifra todos los embeddings de la BD y reconstruye el índice FAISS."""
        result = await session.execute(select(User))
        users = result.scalars().all()
        embeddings: list[np.ndarray] = []
        ids: list[int] = []
        for user in users:
            try:
                emb = self.cipher.decrypt_embedding(user.embedding_encrypted)
                norm = np.linalg.norm(emb)
                if norm > 1e-10:
                    embeddings.append(emb / norm)
                    ids.append(user.id)
            except Exception as exc:
                log.warning("No se pudo descifrar el usuario %s: %s", user.id, exc)
        self.faiss.build_index(embeddings, ids)
        self._user_cache.clear()
        return len(ids)

    async def _get_user(self, session, user_id: int) -> dict | None:
        if user_id in self._user_cache:
            return self._user_cache[user_id]
        result = await session.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        if not user:
            return None
        data = {
            "id": user.id,
            "full_name": user.full_name,
            "id_number": user.id_number,
            "access_level": user.access_level,
        }
        self._user_cache[user_id] = data
        return data

    async def register(self, session, full_name: str, id_number: str, access_level: str, image_bytes: bytes) -> dict:
        """Detecta un rostro, extrae su embedding, lo cifra y guarda al usuario."""
        full_name = full_name.strip()
        id_number = id_number.strip()
        if not full_name or not id_number:
            raise ValueError("Nombre y matrícula son obligatorios.")

        existing = (
            await session.execute(select(User).where(User.id_number == id_number))
        ).scalar_one_or_none()
        if existing:
            raise ValueError("Ya existe un usuario con esa matrícula/ID.")

        img = _decode(image_bytes)
        faces = self.detector.detect(img)
        if not faces:
            raise ValueError("No se detectó ningún rostro en la imagen.")

        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embedding = FaceEmbedder.get_embedding(face)
        if embedding is None:
            raise ValueError("No se pudo extraer la firma facial.")

        encrypted = self.cipher.encrypt_embedding(embedding)
        ok, buf = cv2.imencode(".jpg", img)
        photo = buf.tobytes() if ok else b""

        user = User(
            full_name=full_name,
            id_number=id_number,
            access_level=access_level,
            embedding_encrypted=encrypted,
            photo=photo,
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)

        self.faiss.add(embedding, user.id)
        self._user_cache.pop(user.id, None)
        log.info("Usuario registrado: %s (%s)", full_name, id_number)
        return {
            "id": user.id,
            "full_name": user.full_name,
            "id_number": user.id_number,
            "access_level": user.access_level,
        }

    async def recognize(self, session, image_bytes: bytes) -> list[dict]:
        """Analiza una imagen y devuelve los rostros detectados con su identidad."""
        img = _decode(image_bytes)
        faces = self.detector.detect(img)
        results: list[dict] = []

        for face in faces:
            x1, y1, x2, y2 = (int(v) for v in face.bbox)
            item = {
                "bbox": [x1, y1, x2, y2],
                "name": None,
                "id_number": None,
                "status": "unknown",
                "color": "#eab308",
                "confidence": 0.0,
            }
            embedding = FaceEmbedder.get_embedding(face)
            if embedding is not None:
                match = self.faiss.search(embedding)
                if match:
                    user_id, score = match
                    data = await self._get_user(session, user_id)
                    if data:
                        confidence = round(score * 100, 1)
                        granted = data["access_level"] == "permitido"
                        item.update({
                            "name": data["full_name"],
                            "id_number": data["id_number"],
                            "confidence": confidence,
                            "status": "granted" if granted else "denied",
                            "color": "#22c55e" if granted else "#ef4444",
                        })
                        if granted:
                            await attendance_check_in(session, user_id)
                        await self._throttled_log(
                            session, user_id, "granted" if granted else "denied", confidence
                        )
            results.append(item)
        return results

    async def _throttled_log(self, session, user_id: int, result: str, confidence: float) -> None:
        """Evita saturar la bitácora con eventos repetidos de la misma persona."""
        now = time.time()
        if now - self._last_log.get(user_id, 0.0) < self._log_throttle:
            return
        self._last_log[user_id] = now
        session.add(AccessLog(user_id=user_id, result=result, confidence=confidence))
        await session.commit()


async def attendance_check_in(session, user_id: int) -> None:
    """Registra puntualidad/retardo si hay una clase activa en este momento."""
    now = datetime.now()
    current_date, current_time, dow = now.date(), now.time(), now.weekday()

    schedules = (
        await session.execute(
            select(Schedule).where(
                and_(Schedule.day_of_week == dow, Schedule.is_active.is_(True))
            )
        )
    ).scalars().all()

    active = None
    for sch in schedules:
        start_dt = datetime.combine(current_date, sch.start_time)
        checkin_start = (start_dt - timedelta(minutes=15)).time()
        if checkin_start <= current_time <= sch.end_time:
            active = sch
            break

    if active is None:
        return

    already = (
        await session.execute(
            select(Attendance).where(
                and_(
                    Attendance.user_id == user_id,
                    Attendance.schedule_id == active.id,
                    Attendance.date == current_date,
                )
            )
        )
    ).scalar_one_or_none()
    if already:
        return

    start_dt = datetime.combine(current_date, active.start_time)
    curr_dt = datetime.combine(current_date, current_time)
    diff = (curr_dt - start_dt).total_seconds() / 60.0
    status = "puntual" if diff <= 10 else "retardo"

    user = (
        await session.execute(select(User).where(User.id == user_id))
    ).scalar_one_or_none()
    if not user or user.access_level != "permitido":
        return

    session.add(
        Attendance(
            user_id=user_id,
            schedule_id=active.id,
            date=current_date,
            check_in_time=current_time,
            status=status,
        )
    )
    await session.commit()
    log.info("Asistencia: %s en %s (%s)", user.full_name, active.subject_name, status)


async def finalize_finished_classes(session) -> None:
    """Aplica faltas automáticas a quienes no asistieron a una clase recién terminada."""
    now = datetime.now()
    current_date, current_time, dow = now.date(), now.time(), now.weekday()

    schedules = (
        await session.execute(
            select(Schedule).where(
                and_(Schedule.day_of_week == dow, Schedule.is_active.is_(True))
            )
        )
    ).scalars().all()

    for sch in schedules:
        end_dt = datetime.combine(current_date, sch.end_time)
        curr_dt = datetime.combine(current_date, current_time)
        diff = (curr_dt - end_dt).total_seconds()
        if not (0 <= diff < 60):
            continue

        users = (
            await session.execute(select(User).where(User.access_level == "permitido"))
        ).scalars().all()
        present = set(
            (
                await session.execute(
                    select(Attendance.user_id).where(
                        and_(
                            Attendance.schedule_id == sch.id,
                            Attendance.date == current_date,
                        )
                    )
                )
            ).scalars()
        )
        for user in users:
            if user.id not in present:
                session.add(
                    Attendance(
                        user_id=user.id,
                        schedule_id=sch.id,
                        date=current_date,
                        check_in_time=None,
                        status="falta",
                    )
                )
        await session.commit()
        log.info("Cierre de clase %s: faltas aplicadas.", sch.subject_name)


def build_attendance_pdf(rows: list[dict], filters_str: str) -> bytes:
    """Construye un PDF de asistencia y devuelve sus bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle("Title", parent=styles["Heading1"], alignment=1, spaceAfter=14)
    meta = ParagraphStyle("Meta", parent=styles["Normal"], textColor=colors.dimgrey, spaceAfter=20)

    elements = [Paragraph("Reporte de Asistencia - FaceID", title)]
    elements.append(Paragraph(f"<b>Filtros:</b> {filters_str}", meta))
    elements.append(
        Paragraph(f"<b>Emitido:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", meta)
    )
    elements.append(Spacer(1, 10))

    data = [["Fecha", "Materia", "Alumno", "Matrícula", "Estado"]]
    for row in rows:
        data.append([
            str(row.get("date", "")),
            row.get("subject_name", ""),
            row.get("full_name", ""),
            row.get("id_number", ""),
            str(row.get("status", "")).capitalize(),
        ])

    table = Table(data, repeatRows=1)
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D1117")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 10),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
            ("BACKGROUND", (0, 1), (-1, -1), colors.white),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.black),
            ("ALIGN", (0, 1), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 1, colors.lightgrey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ])
    )
    elements.append(table)
    doc.build(elements)
    return buffer.getvalue()
