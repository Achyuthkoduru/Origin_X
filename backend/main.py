import json
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.orm import Session

load_dotenv(Path(__file__).resolve().parent / ".env")

from database import Base, check_db_connection, engine, get_db  # noqa: E402
from db_models import ContactMessage, ScanRecord  # noqa: E402
from detectors import (  # noqa: E402
    analyze_image,
    analyze_media,
    analyze_text,
    extract_text_from_document_image,
)

# Automatically creates scan_records & contact_messages tables in MySQL
Base.metadata.create_all(bind=engine)

app = FastAPI(title="CSM KINGS — Hybrid C2PA, NLP & Deepfake Detector API")

allowed_origins = [
    "https://csm-kings.netlify.app",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
extra_origin = os.getenv("FRONTEND_ORIGIN", "").strip()
if extra_origin:
    allowed_origins.append(extra_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextAnalyzeRequest(BaseModel):
    text: str


class ContactRequest(BaseModel):
    name: str
    email: str
    subject: str
    message: str


def _format_size(bytes_val: int) -> str:
    n = int(bytes_val or 0)
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    return f"{n / (1024 * 1024 * 1024):.2f} GB"


def _save_scan_record(db: Session, result: dict, file_size_bytes: int = 0) -> Optional[int]:
    try:
        record = ScanRecord(
            modality=result.get("modality", "unknown"),
            filename=result.get("filename", "unknown"),
            file_size_bytes=file_size_bytes,
            ai_probability=float(result.get("ai_probability", 0.0)),
            human_probability=float(result.get("human_probability", 0.0)),
            confidence=float(result.get("confidence", 0.0)),
            verdict=result.get("verdict", ""),
            detection_mode=result.get("signals", ["hybrid"])[0].replace("Detection Mode: ", "")[:100],
            watermark_detected=bool(result.get("watermark_detected", False)),
            watermark_type=str(result.get("watermark_type", "None"))[:120],
            ai_generator=str(result.get("ai_generator", ""))[:120],
            signals_json=json.dumps(result.get("signals", [])),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        result["db_id"] = record.id
        return record.id
    except Exception as exc:
        db.rollback()
        print(f"[WARN] Failed to persist ScanRecord to MySQL: {exc}")
        return None


@app.get("/health")
@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "database": check_db_connection(),
        "c2pa_enabled": True,
        "nlp_text_model": os.getenv("TEXT_DETECTOR_MODEL", "roberta-base-openai-detector"),
        "gemini_key_configured": bool(
            os.getenv("GEMINI_API_KEY")
            and os.getenv("GEMINI_API_KEY") != "your_gemini_api_key_here"
        ),
    }


@app.get("/api/history")
def get_scan_history(limit: int = 100, db: Session = Depends(get_db)):
    records = (
        db.query(ScanRecord)
        .order_by(ScanRecord.created_at.desc(), ScanRecord.id.desc())
        .limit(limit)
        .all()
    )
    items = []
    for r in records:
        ai_pct = min(100, max(0, round(float(r.ai_probability or 0))))
        human_pct = 100 - ai_pct
        items.append(
            {
                "id": f"db-{r.id}",
                "db_id": r.id,
                "category": r.modality,
                "name": r.filename,
                "sizeLabel": _format_size(r.file_size_bytes),
                "aiLikelihood": ai_pct,
                "humanLikelihood": human_pct,
                "demoConfidence": f"MySQL • {r.confidence}% Conf.",
                "status": "MySQL Verified",
                "isBackendLive": True,
                "watermark": {
                    "detected": bool(r.watermark_detected),
                    "type": r.watermark_type or "None",
                    "generator": r.ai_generator or "",
                    "details": "",
                },
                "summaryHeadline": r.verdict,
                "findings": json.loads(r.signals_json or "[]"),
                "highlightedSegments": [],
                "timestamp": r.created_at.isoformat() if r.created_at else None,
            }
        )
    return items


@app.delete("/api/history/{record_id}")
def delete_scan_record(record_id: int, db: Session = Depends(get_db)):
    record = db.query(ScanRecord).filter(ScanRecord.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    db.delete(record)
    db.commit()
    return {"status": "deleted", "id": record_id}


@app.delete("/api/history")
def clear_all_scan_records(db: Session = Depends(get_db)):
    deleted_count = db.query(ScanRecord).delete()
    db.commit()
    return {"status": "cleared", "deleted": deleted_count}


@app.post("/api/contact")
def submit_contact_message(payload: ContactRequest, db: Session = Depends(get_db)):
    if not payload.name.strip() or not payload.email.strip() or not payload.message.strip():
        raise HTTPException(status_code=400, detail="Name, email, and message are required.")
    msg = ContactMessage(
        name=payload.name.strip(),
        email=payload.email.strip(),
        subject=payload.subject.strip() or "General Inquiry",
        message=payload.message.strip(),
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return {"status": "saved", "id": msg.id}


@app.post("/api/ocr/scan-text")
async def scan_text_ocr_endpoint(file: UploadFile = File(...)):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded scan image is empty.")
    return extract_text_from_document_image(file_bytes, file.content_type or "image/png")


@app.post("/api/analyze/text")
@app.post("/api/detect/text")
def analyze_text_endpoint(payload: TextAnalyzeRequest, db: Session = Depends(get_db)):
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    result = analyze_text(payload.text)
    _save_scan_record(db, result, file_size_bytes=len(payload.text.encode("utf-8")))
    return result


@app.post("/api/detect/image")
async def detect_image_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    result = analyze_image(
        file_bytes=file_bytes,
        filename=file.filename or "image_upload.png",
        mime_type=file.content_type or "image/png",
    )
    _save_scan_record(db, result, file_size_bytes=len(file_bytes))
    return result


@app.post("/api/detect/video")
async def detect_video_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    try:
        result = analyze_media(
            file_bytes=file_bytes,
            filename=file.filename or "video_upload.mp4",
            mime_type=file.content_type or "video/mp4",
            modality="video",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _save_scan_record(db, result, file_size_bytes=len(file_bytes))
    return result


@app.post("/api/detect/audio")
async def detect_audio_endpoint(file: UploadFile = File(...), db: Session = Depends(get_db)):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    result = analyze_media(
        file_bytes=file_bytes,
        filename=file.filename or "audio_upload.wav",
        mime_type=file.content_type or "audio/wav",
        modality="audio",
    )
    _save_scan_record(db, result, file_size_bytes=len(file_bytes))
    return result


@app.post("/api/analyze/media")
@app.post("/api/detect/media")
async def analyze_media_endpoint(
    file: UploadFile = File(...),
    modality: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    filename = file.filename or "upload"
    mime_type = file.content_type or "application/octet-stream"
    detected_modality = (modality or "").lower().strip()

    if detected_modality not in {"image", "audio", "video"}:
        if mime_type.startswith("image/"):
            detected_modality = "image"
        elif mime_type.startswith("audio/"):
            detected_modality = "audio"
        elif mime_type.startswith("video/"):
            detected_modality = "video"
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type '{mime_type}'.")

    if detected_modality == "image":
        result = analyze_image(file_bytes, filename, mime_type)
    else:
        result = analyze_media(file_bytes, filename, mime_type, detected_modality)

    _save_scan_record(db, result, file_size_bytes=len(file_bytes))
    return result


# Serve built frontend if present
DIST_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
if os.path.isdir(DIST_DIR):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST_DIR, "assets")), name="assets")

    @app.get("/")
    def serve_frontend():
        return FileResponse(os.path.join(DIST_DIR, "index.html"))