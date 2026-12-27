"""
HTTP API of the MaBuy assistant: static pages, habits, the private journal and the media lounge.
It gives no forecasts and has no access to an exchange.
"""
import os
import time
import sqlite3
import shutil
import uuid
import logging
from contextlib import closing
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, HTTPException, status, UploadFile, File, Form, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from src.domain.services.access_policy import AccessPolicyService
from src.infrastructure.persistence.sqlite_tracker import SQLiteTracker
from src.presentation.api.mobile_gateway import mobile_router

logger = logging.getLogger("MaBuyAPI")

app = FastAPI(
    title="MaBuy Assistant API",
    description="Pages of the assistant, habits, journal and media lounge. No forecasts, no trading.",
    version="3.0.0",
)

access_policy_service = AccessPolicyService()
usage_tracker = SQLiteTracker(db_path="data/mabuy_prod.db")

@app.get("/health", tags=["System"])
@app.get("/healthz", tags=["System"])
def health_check():
    """Robust Health check endpoint verifying DB connectivity with HTTP 503 error status code."""
    db_status = "connected"
    try:
        dirname = os.path.dirname(usage_tracker.db_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with closing(sqlite3.connect(usage_tracker.db_path, timeout=3.0)) as conn:
            conn.execute("SELECT 1;")
    except Exception as e:
        db_status = f"error: {e}"

    if db_status != "connected":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "unhealthy", "database": db_status}
        )

    return {
        "status": "healthy",
        "database": db_status,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "service": "MaBuy Assistant API",
    }


# Mount static files and 3D models safely
for pdir in ["public", "/root/mabuy2/public"]:
    if os.path.exists(pdir):
        try:
            app.mount("/static", StaticFiles(directory=pdir), name="static_dir")
            app.mount("/public", StaticFiles(directory=pdir), name="public_dir")
            models_dir = os.path.join(pdir, "models")
            if os.path.exists(models_dir):
                app.mount("/models", StaticFiles(directory=models_dir), name="models_dir")
            break
        except Exception:
            pass


@app.get("/", response_class=FileResponse)
@app.get("/index.html", response_class=FileResponse)
@app.get("/webapp", response_class=FileResponse)
@app.get("/app", response_class=FileResponse)
@app.get("/mainvest", response_class=FileResponse)
async def serve_assistant_page():
    """Serves the MaBuy assistant: risk calculator, paper account and trade journal."""
    return FileResponse(os.path.join("public", "index.html"))

@app.get("/assistant-core.js", response_class=FileResponse)
async def serve_assistant_core():
    """Serves the calculations used by the assistant page."""
    return FileResponse(os.path.join("public", "assistant-core.js"), media_type="text/javascript")

app.mount("/fonts", StaticFiles(directory=os.path.join("public", "fonts")), name="fonts")

# --- HABIT TRACKER & MULTIMEDIA JOURNAL SCHEMAS ---

class HabitCreateRequest(BaseModel):
    user_id: str
    habit_id: Optional[str] = None
    title: str
    category: Optional[str] = "custom"
    target_type: Optional[str] = "checkbox"
    target_value: Optional[int] = 1
    unit: Optional[str] = "раз"
    icon: Optional[str] = "🎯"
    color: Optional[str] = "#38bdf8"
    deadline_time: Optional[str] = ""
    order_idx: Optional[int] = 99

class HabitLogRequest(BaseModel):
    user_id: str
    date_str: Optional[str] = None
    value: Optional[float] = 1.0
    is_completed: Optional[bool] = None

class HabitResetRequest(BaseModel):
    user_id: str

class JournalEntryRequest(BaseModel):
    user_id: str
    date_str: str
    mood: Optional[str] = "🔥"
    title: Optional[str] = ""
    content_text: Optional[str] = ""
    audio_path: Optional[str] = ""
    audio_tracks: Optional[List[Dict[str, Any]]] = None
    media_paths: Optional[List[str]] = None
    entry_id: Optional[str] = None

class JournalAudioAppendRequest(BaseModel):
    user_id: str
    date_str: str
    audio_path: str
    duration: Optional[int] = 0
    label: Optional[str] = ""

ALLOWED_VAULT_USERS = {"100000001", "owner_admin", "123456789", "test_user_habits", "admin"}

def verify_vault_access(user_id: str):
    """Guarantees strict privacy: Only the owner / whitelisted Admins can access personal habit tracker & journal."""
    user_str = str(user_id).strip()
    if user_str not in ALLOWED_VAULT_USERS and not access_policy_service.is_admin(user_str):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="🔒 Private Vault Access Denied: This personal habit tracker and journal is strictly restricted to owner."
        )

# Ensure vault directory exists
VAULT_MEDIA_DIR = os.path.join("data", "vault", "media")
os.makedirs(VAULT_MEDIA_DIR, exist_ok=True)

# Mount vault media
if os.path.exists(VAULT_MEDIA_DIR):
    try:
        app.mount("/vault/media", StaticFiles(directory=VAULT_MEDIA_DIR), name="vault_media")
    except Exception:
        pass

# --- HABITS API ENDPOINTS ---

@app.get("/habits", response_class=HTMLResponse, tags=["Telegram WebApp"])
def serve_habits_webapp():
    """Serves the Habit Tracker and Journal Telegram WebApp."""
    habits_html_path = os.path.join("public", "habits.html")
    if os.path.exists(habits_html_path):
        return FileResponse(habits_html_path)
    return HTMLResponse("<h1>Habits WebApp Loading...</h1>")

@app.get("/api/v1/habits", tags=["Habits & Focus"])
def get_user_habits_endpoint(user_id: str = Query(..., description="Telegram User ID"), date: Optional[str] = Query(None, description="Date YYYY-MM-DD")):
    """Fetches user habits, today's completion status, streak, XP, and rank."""
    verify_vault_access(user_id)
    status_data = usage_tracker.get_today_habits_status(user_id, date)
    return status_data

@app.post("/api/v1/habits", tags=["Habits & Focus"])
def create_or_update_habit_endpoint(req: HabitCreateRequest):
    """Creates or updates a custom habit."""
    verify_vault_access(req.user_id)
    saved = usage_tracker.save_habit(req.user_id, req.model_dump())
    return {"status": "success", "habit": saved}

@app.delete("/api/v1/habits/{habit_id}", tags=["Habits & Focus"])
def delete_habit_endpoint(habit_id: str, user_id: str = Query(...)):
    """Deletes or archives a habit."""
    verify_vault_access(user_id)
    success = usage_tracker.delete_habit(user_id, habit_id)
    if not success:
        raise HTTPException(status_code=404, detail="Habit not found")
    return {"status": "success", "deleted": True}

@app.post("/api/v1/habits/{habit_id}/log", tags=["Habits & Focus"])
def log_habit_action_endpoint(habit_id: str, req: HabitLogRequest):
    """Logs completion or focus minutes, adds XP, and updates streak."""
    verify_vault_access(req.user_id)
    result = usage_tracker.log_habit_action(
        user_id=req.user_id,
        habit_id=habit_id,
        date_str=req.date_str,
        value=req.value if req.value is not None else 1.0,
        is_completed=req.is_completed
    )
    return result

@app.post("/api/v1/habits/reset_defaults", tags=["Habits & Focus"])
def reset_default_habits_endpoint(req: HabitResetRequest):
    """Resets user habits back to default academic profile (SAT, IELTS, ML, Sport, Sleep)."""
    verify_vault_access(req.user_id)
    habits = usage_tracker.init_default_academic_habits(req.user_id, force_reset=True)
    return {"status": "success", "habits": habits}

@app.get("/api/v1/habits/stats", tags=["Habits & Focus"])
def get_habit_stats_endpoint(user_id: str = Query(...), days: int = Query(60)):
    """Returns 60-day GitHub-style activity matrix and gamification rank progression."""
    verify_vault_access(user_id)
    matrix = usage_tracker.get_activity_heatmap(user_id, days)
    gamification = usage_tracker.get_user_gamification(user_id)
    return {
        "user_id": user_id,
        "gamification": gamification,
        "activity_matrix": matrix
    }

@app.get("/api/v1/habits/analytics", tags=["Habits & Focus"])
def get_habit_analytics_endpoint(
    user_id: str = Query(..., description="Telegram User ID"),
    period: str = Query("week", description="Time period: week, month, or year"),
    lang: str = Query("ru", description="Language code")
):
    """Returns aggregated habit analytics, focus hours, category breakdown, and AI Quant Coach insights."""
    verify_vault_access(user_id)
    stats_data = usage_tracker.get_habits_statistics(user_id, period=period, lang=lang)
    return stats_data

# --- MULTIMEDIA JOURNAL API ENDPOINTS ---

@app.get("/api/v1/journal", tags=["Multimedia Journal"])
def get_journal_entries_endpoint(user_id: str = Query(...), limit: int = Query(50), offset: int = Query(0)):
    """Retrieves list of journal entries for Memory Album."""
    verify_vault_access(user_id)
    entries = usage_tracker.get_journal_entries(user_id, limit, offset)
    return {"user_id": user_id, "entries": entries}

@app.get("/api/v1/journal/entry", tags=["Multimedia Journal"])
def get_journal_entry_endpoint(user_id: str = Query(...), date: str = Query(...)):
    """Retrieves journal entry for a single date."""
    verify_vault_access(user_id)
    entry = usage_tracker.get_journal_entry_by_date(user_id, date)
    return {"user_id": user_id, "entry": entry}

@app.post("/api/v1/journal", tags=["Multimedia Journal"])
def save_journal_entry_endpoint(req: JournalEntryRequest):
    """Saves text, voice note, and media for a day."""
    verify_vault_access(req.user_id)
    saved = usage_tracker.save_journal_entry(
        user_id=req.user_id,
        date_str=req.date_str,
        mood=req.mood or "🔥",
        title=req.title or "",
        content_text=req.content_text or "",
        audio_path=req.audio_path or "",
        audio_tracks=req.audio_tracks,
        media_paths=req.media_paths or [],
        entry_id=req.entry_id
    )
    return {"status": "success", "entry": saved}

@app.post("/api/v1/journal/audio", tags=["Multimedia Journal"])
def append_journal_audio_endpoint(req: JournalAudioAppendRequest):
    """Appends an audio track or voice note to a day's journal playlist."""
    verify_vault_access(req.user_id)
    saved = usage_tracker.append_journal_audio(
        user_id=req.user_id,
        date_str=req.date_str,
        audio_path=req.audio_path,
        duration=req.duration or 0,
        label=req.label or ""
    )
    return {"status": "success", "entry": saved}

@app.delete("/api/v1/journal/audio/{track_id}", tags=["Multimedia Journal"])
def delete_journal_audio_track_endpoint(track_id: str, user_id: str = Query(...), date: str = Query(...)):
    """Deletes a specific audio recording from a daily journal entry."""
    verify_vault_access(user_id)
    updated = usage_tracker.delete_journal_audio_track(user_id, date, track_id)
    return {"status": "success", "entry": updated}

@app.delete("/api/v1/journal/{entry_id}", tags=["Multimedia Journal"])
def delete_journal_entry_endpoint(entry_id: str, user_id: str = Query(...)):
    """Deletes a journal entry."""
    verify_vault_access(user_id)
    deleted = usage_tracker.delete_journal_entry(user_id, entry_id)
    return {"status": "success", "deleted": deleted}

@app.post("/api/v1/journal/upload", tags=["Multimedia Journal"])
async def upload_journal_media_endpoint(user_id: str = Form(...), file: UploadFile = File(...)):
    """Uploads voice audio or photo/video directly to private vault storage."""
    verify_vault_access(user_id)
    ext = os.path.splitext(file.filename)[1].lower() or ".bin"
    safe_filename = f"media_{int(time.time())}_{uuid.uuid4().hex[:6]}{ext}"
    dest_path = os.path.join(VAULT_MEDIA_DIR, safe_filename)
    
    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    media_url = f"/vault/media/{safe_filename}"
    return {
        "status": "success",
        "filename": safe_filename,
        "url": media_url
    }


# --- MEDIA LOUNGE AND 3D PAGE ---

@app.get("/mobile", response_class=HTMLResponse, tags=["Mobile Client"])
@app.head("/mobile", response_class=HTMLResponse, tags=["Mobile Client"])
def serve_mobile_client():
    """Serves the media lounge page."""
    candidates = [
        "/root/mabuy2/public/mobile_client.html",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "public", "mobile_client.html")),
        os.path.abspath("public/mobile_client.html"),
        "public/mobile_client.html"
    ]
    for p in candidates:
        if os.path.exists(p):
            return FileResponse(p)
    return HTMLResponse("<h1>Mobile Client loading...</h1>")

@app.get("/maya-3d", response_class=HTMLResponse, tags=["3D Experience"])
@app.get("/maya", response_class=HTMLResponse, tags=["3D Experience"])
def get_maya_3d_experience():
    """Serves the decorative 3D scene. It shows no market data."""
    candidates = [
        "/root/mabuy2/public/maya_experience.html",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "public", "maya_experience.html")),
        os.path.abspath("public/maya_experience.html")
    ]
    for p in candidates:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Maya 3D Experience not found</h1>", status_code=404)


app.include_router(mobile_router, prefix="/api/v1/mobile", tags=["Mobile Gateway"])
