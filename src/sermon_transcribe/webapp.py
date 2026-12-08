import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Dict, Optional
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from flask import Flask, abort, jsonify, render_template, request, send_file, redirect, url_for, session
from flask_socketio import SocketIO, emit
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from urllib.parse import urlparse, urljoin

from sermon_transcribe.ai import AIClient, configure_ai_logging
from sermon_transcribe.cleanup import (
    apply_disclaimer,
    clean_transcript,
    strip_disclaimer,
    summarize_transcript,
    write_text,
    DEFAULT_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_OPENAI_MODEL,
)
from sermon_transcribe.distribution import managed_directory, summary_is_stale
from sermon_transcribe.distribution_web import (
    DistributionWorker, active_distribution, delivery_date_locked, local_files_unavailable, register_storage,
)
from sermon_transcribe.job_store import JobStore
from sermon_transcribe.storage_config import DEFAULTS as STORAGE_DEFAULTS
from sermon_transcribe.storage_config import PROVIDERS as STORAGE_PROVIDERS
from sermon_transcribe.storage_config import component, sermon_date
from sermon_transcribe.sermon_views import ARTIFACT_LABELS, preview_recording, sermon_metadata, sermon_status, summary_sections
from sermon_transcribe.storage_providers import content_type
from sermon_transcribe.folder_jobs import FolderJob, file_version, resolve_folder, scan_folder
from sermon_transcribe.io_utils import ensure_dir
from sermon_transcribe.settings import (
    COMPATIBLE_PROVIDER,
    PROVIDERS,
    compatible_base_url,
    load_keys,
    save_keys,
    get_active_provider,
    verify_key,
)
from sermon_transcribe.transcription import (
    build_config,
    build_model,
    transcribe_file,
)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", secrets.token_hex(32))
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024  # 4GB max file size
app.config["UPLOAD_FOLDER"] = Path("/app/uploads").resolve()
app.config["OUTPUT_FOLDER"] = Path("/app/output").resolve()
app.config["MODEL_CACHE"] = Path("/app/model_cache").resolve()
app.config["SERMON_FOLDER_ROOT"] = os.environ.get("SERMON_FOLDER_ROOT")
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("SESSION_COOKIE_SECURE", "").lower() == "true"
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["PERMANENT_SESSION_LIFETIME"] = 3600  # 1 hour session timeout
MAX_TRANSCRIPT_UPLOAD_BYTES = 8 * 1024 * 1024
TRANSCRIPT_FORM_OVERHEAD_BYTES = 64 * 1024

# Setup Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"
login_manager.login_message = "Please log in to access this page."

# User credentials from environment variables
users = {}
auth_username = os.environ.get("AUTH_USERNAME")
auth_password = os.environ.get("AUTH_PASSWORD")

if bool(auth_username) != bool(auth_password):
    raise RuntimeError("Set both AUTH_USERNAME and AUTH_PASSWORD, or leave both empty for local open-access mode.")

if auth_username and auth_password:
    # Store hashed password for security
    users[auth_username] = generate_password_hash(auth_password)
    print(f"Authentication enabled for user: {auth_username}", flush=True)
else:
    print("Warning: No authentication configured (AUTH_USERNAME and AUTH_PASSWORD not set)", flush=True)
    print("Application is running in OPEN ACCESS mode - not suitable for public deployment!", flush=True)


# Simple User class for Flask-Login
class User(UserMixin):
    def __init__(self, username):
        self.id = username
        self.username = username


@login_manager.user_loader
def load_user(user_id):
    """Load user from session."""
    if user_id in users or not users:
        return User(user_id)
    return None


@login_manager.unauthorized_handler
def unauthorized():
    """Redirect unauthorized users to login page."""
    return redirect(url_for("login"))


def is_safe_url(target):
    """Check if a redirect target URL is safe (prevents open redirects)."""
    if not target:
        return False
    ref_url = urlparse(request.host_url)
    test_url = urlparse(urljoin(request.host_url, target))
    return test_url.scheme in ('http', 'https') and ref_url.netloc == test_url.netloc

socketio = SocketIO(
    app,
    max_http_buffer_size=4 * 1024 * 1024 * 1024,  # 4GB max for uploads
    async_mode='threading'  # Use threading instead of eventlet
)

# Global state for jobs
jobs: Dict[str, dict] = {}
jobs_lock = threading.RLock()
distribution_worker: Optional[DistributionWorker] = None
register_storage(app, lambda: distribution_worker, lambda: bool(users))


def persist_job(job):
    if distribution_worker:
        distribution_worker.save_job(job)


def storage_settings():
    return distribution_worker.settings() if distribution_worker and users else STORAGE_DEFAULTS


def public_job(job, configured=None):
    public = {key: value for key, value in job.items()
              if not key.endswith("_path") and key not in {"distribution", "distribution_history"}}
    public.update(sermon_metadata(job))
    public["summary_stale"] = summary_is_stale(job)
    if public["summary_stale"]:
        public.pop("summary_url", None)
    status_job = job if users else {**job, "distribution": {}}
    public.update(sermon_status(status_job, configured if configured is not None else storage_settings()))
    public["local_files_unavailable"] = local_files_unavailable(job)
    if users:
        public["distribution"] = {
            name: {key: value for key, value in stage.items() if key in {"status", "manifest"}}
            for name, stage in job.get("distribution", {}).items()
        }
    return public


def processing_stage(job_id, **stages):
    with jobs_lock:
        job = jobs[job_id]
        job.setdefault("processing_stages", {}).update(stages)
        job["updated_at"] = datetime.utcnow().isoformat()
        persist_job(job)


def guard_local_edits(function):
    @wraps(function)
    def guarded(job_id):
        with jobs_lock:
            job = jobs.get(job_id)
            if job and (active_distribution(job) or local_files_unavailable(job) or zip_readers[job_id]):
                return jsonify({"error": "Wait for distribution and check that local files are available."}), 409
            return function(job_id)
    return guarded

MAX_BULK_DOWNLOAD_JOBS = 10
zip_readers = Counter()

# Cancelled jobs tracking
cancelled_jobs = set()
cancelled_lock = threading.Lock()

# Processing semaphore - ensures only one transcription runs at a time
processing_semaphore = threading.Semaphore(1)

# Login attempt tracking for rate limiting (simple in-memory tracking)
login_attempts = {}
login_attempts_lock = threading.Lock()

# Model instance (loaded once at startup)
model = None
config = None


def language_option(value: Optional[str]) -> Optional[str]:
    """Keep an explicit Auto-detect selection distinct from the server default."""
    value = (value or "").strip().lower()
    return "auto" if value in {"auto", "none"} else value or None


def init_model():
    """Initialize the Whisper model at startup."""
    global model, config
    ensure_dir(app.config["MODEL_CACHE"])

    model_name = os.environ.get("WHISPER_MODEL", "large-v3")
    device = os.environ.get("WHISPER_DEVICE", "auto")
    compute_type = os.environ.get("WHISPER_COMPUTE_TYPE")
    hf_token = os.environ.get("HF_TOKEN")

    # Get default language from environment (defaults to "en" for English)
    default_language = language_option(os.environ.get("WHISPER_LANGUAGE", "en"))

    config = build_config(
        model=model_name,
        device=device,
        compute_type=compute_type,
        beam_size=5,
        language=None if default_language == "auto" else default_language,
        task="transcribe",
        vad_filter=True,
        cache_dir=app.config["MODEL_CACHE"],
        hf_token=hf_token,
    )

    print(f"Loading model: {config.model}", flush=True)
    model = build_model(config)
    print("Model loaded successfully", flush=True)


def emit_progress(job_id: str, status: str, progress: int, message: str, data: Optional[dict] = None):
    """Emit progress update via WebSocket."""
    folder_job = False
    summary_stale = False
    with jobs_lock:
        if job_id in jobs:
            folder_job = jobs[job_id].get("folder_job", False)
            if folder_job and jobs[job_id]["status"] == "cancelling":
                if status in ("queued", "processing"):
                    return
                status, progress, message = "cancelled", 0, "Job cancelled by user"
            jobs[job_id]["status"] = status
            jobs[job_id]["progress"] = progress
            jobs[job_id]["message"] = message
            jobs[job_id]["updated_at"] = datetime.utcnow().isoformat()
            if data:
                jobs[job_id].update(data)
            job = jobs[job_id]
            summary_stale = summary_is_stale(job)
            if status in {"failed", "cancelled"}:
                for name, phase in job.get("processing_stages", {}).items():
                    if phase == "running":
                        job["processing_stages"][name] = status
            if status == "completed" and distribution_worker:
                if job.get("summary_pending"):
                    job["distribution_blocked"] = "Complete summary generation before distributing."
                distribution_worker.completed(job)
            persist_job(job)

    if folder_job:
        return

    payload = {
        "job_id": job_id,
        "status": status,
        "progress": progress,
        "message": message,
    }
    if data:
        payload.update(data)
    payload["summary_stale"] = summary_stale

    socketio.emit("progress", payload, namespace="/")


def convert_audio(job_id: str, audio_path: Path, output_dir: Path, convert_m4a: bool, convert_flac: bool):
    """Convert audio to M4A and/or FLAC with mono and -20 LUFS normalization."""
    results = {}
    base_name = audio_path.stem

    try:
        if convert_m4a:
            emit_progress(job_id, "processing", 51, "Converting to M4A (analyzing audio)...")
            m4a_path = output_dir / f"{base_name}.m4a"

            # Use two-pass loudnorm filter for accurate -20 LUFS normalization
            # First pass: analyze audio
            cmd_analyze = [
                "ffmpeg", "-i", str(audio_path),
                "-af", "loudnorm=I=-20:TP=-1.5:LRA=11:print_format=json",
                "-f", "null", "-"
            ]

            result = subprocess.run(
                cmd_analyze,
                capture_output=True,
                text=True,
                timeout=300
            )

            # Extract loudnorm parameters from analysis
            loudnorm_stats = None
            output_lines = result.stderr.split('\n')
            json_start = -1
            for i, line in enumerate(output_lines):
                if '"input_i"' in line:
                    json_start = i - 1
                    break

            if json_start >= 0:
                json_str = '\n'.join(output_lines[json_start:])
                try:
                    loudnorm_stats = json.loads(json_str)
                except json.JSONDecodeError:
                    pass

            # Second pass: apply normalization with analyzed parameters
            emit_progress(job_id, "processing", 53, "Converting to M4A (normalizing and encoding)...")

            if loudnorm_stats:
                cmd_convert = [
                    "ffmpeg", "-i", str(audio_path),
                    "-af",
                    f"loudnorm=I=-20:TP=-1.5:LRA=11:"
                    f"measured_I={loudnorm_stats['input_i']}:"
                    f"measured_TP={loudnorm_stats['input_tp']}:"
                    f"measured_LRA={loudnorm_stats['input_lra']}:"
                    f"measured_thresh={loudnorm_stats['input_thresh']}:"
                    f"offset={loudnorm_stats['target_offset']}:"
                    f"linear=true:print_format=summary",
                    "-ac", "1",  # Convert to mono
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-y",
                    str(m4a_path)
                ]
            else:
                # Fallback to single-pass if analysis failed
                cmd_convert = [
                    "ffmpeg", "-i", str(audio_path),
                    "-af", "loudnorm=I=-20:TP=-1.5:LRA=11",
                    "-ac", "1",  # Convert to mono
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-y",
                    str(m4a_path)
                ]

            subprocess.run(cmd_convert, check=True, capture_output=True, timeout=600)
            results["m4a_path"] = str(m4a_path.absolute())
            results["m4a_url"] = f"/download/{job_id}/m4a"
            emit_progress(job_id, "processing", 55, "M4A conversion complete")

        if convert_flac:
            emit_progress(job_id, "processing", 56, "Converting to FLAC (analyzing audio)...")
            flac_path = output_dir / f"{base_name}.flac"

            # Similar two-pass process for FLAC
            cmd_analyze = [
                "ffmpeg", "-i", str(audio_path),
                "-af", "loudnorm=I=-20:TP=-1.5:LRA=11:print_format=json",
                "-f", "null", "-"
            ]

            result = subprocess.run(
                cmd_analyze,
                capture_output=True,
                text=True,
                timeout=300
            )

            loudnorm_stats = None
            output_lines = result.stderr.split('\n')
            json_start = -1
            for i, line in enumerate(output_lines):
                if '"input_i"' in line:
                    json_start = i - 1
                    break

            if json_start >= 0:
                json_str = '\n'.join(output_lines[json_start:])
                try:
                    loudnorm_stats = json.loads(json_str)
                except json.JSONDecodeError:
                    pass

            emit_progress(job_id, "processing", 58, "Converting to FLAC (normalizing and encoding)...")

            if loudnorm_stats:
                cmd_convert = [
                    "ffmpeg", "-i", str(audio_path),
                    "-af",
                    f"loudnorm=I=-20:TP=-1.5:LRA=11:"
                    f"measured_I={loudnorm_stats['input_i']}:"
                    f"measured_TP={loudnorm_stats['input_tp']}:"
                    f"measured_LRA={loudnorm_stats['input_lra']}:"
                    f"measured_thresh={loudnorm_stats['input_thresh']}:"
                    f"offset={loudnorm_stats['target_offset']}:"
                    f"linear=true:print_format=summary",
                    "-ac", "1",  # Convert to mono
                    "-c:a", "flac",
                    "-y",
                    str(flac_path)
                ]
            else:
                cmd_convert = [
                    "ffmpeg", "-i", str(audio_path),
                    "-af", "loudnorm=I=-20:TP=-1.5:LRA=11",
                    "-ac", "1",  # Convert to mono
                    "-c:a", "flac",
                    "-y",
                    str(flac_path)
                ]

            subprocess.run(cmd_convert, check=True, capture_output=True, timeout=600)
            results["flac_path"] = str(flac_path.absolute())
            results["flac_url"] = f"/download/{job_id}/flac"
            emit_progress(job_id, "processing", 60, "FLAC conversion complete")

    except Exception as exc:
        print(f"Audio conversion error for {job_id}: {exc}", flush=True)
        # Don't fail the entire job if conversion fails
        emit_progress(job_id, "processing", 50, f"Audio conversion warning: {str(exc)}")

    return results


def is_job_cancelled(job_id: str) -> bool:
    """Check if a job has been cancelled."""
    with cancelled_lock:
        return job_id in cancelled_jobs


def process_transcription(job_id: str, audio_path: Path, output_dir: Path, do_cleanup: bool, convert_m4a: bool = False, convert_flac: bool = False, language: Optional[str] = None, *, provider_info: Optional[dict] = None):
    """Background task for transcribing audio."""
    # Small delay to ensure client receives upload response before WebSocket updates
    time.sleep(0.2)

    # Wait for semaphore (ensures sequential processing)
    emit_progress(job_id, "queued", 5, "Waiting in processing queue...")

    with processing_semaphore:
        try:
            # Check for cancellation before starting
            if is_job_cancelled(job_id):
                emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
                return

            with jobs_lock:
                jobs[job_id].update(original_path=str(audio_path.absolute()), convert_m4a=convert_m4a, convert_flac=convert_flac)
            processing_stage(job_id, transcription="running")
            emit_progress(job_id, "processing", 10, "Starting transcription...")
            emit_progress(job_id, "processing", 15, "Transcribing audio... (this may take several minutes)")

            # Create a config with the specified language (or use default)
            transcription_config = config
            if language is not None:
                transcription_config = replace(config, language=None if language == "auto" else language)

            result = transcribe_file(
                model=model,
                source_path=audio_path,
                output_dir=output_dir,
                config=transcription_config,
                convert_flac=False,
                raw_suffix="_timestamps" if do_cleanup else "",
            )

            # Check for cancellation after transcription
            if is_job_cancelled(job_id):
                emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
                return

            if distribution_worker and distribution_worker.authenticated and not strip_disclaimer(
                    result.text_path.read_text(encoding="utf-8")):
                with jobs_lock:
                    jobs[job_id]["distribution_blocked"] = "The transcript is empty. Review the recording and reprocess."
            # A new transcription replaces any unfinished summary checkpoint.
            (output_dir / SUMMARY_CHECKPOINT).unlink(missing_ok=True)
            with jobs_lock:
                jobs[job_id]["summary_pending"] = False
                jobs[job_id]["raw_text_path"] = str(result.text_path.absolute())
                jobs[job_id]["text_path"] = str(result.text_path.absolute())
                if jobs[job_id].get("summary_path"):
                    jobs[job_id]["summary_stale"] = True
                jobs[job_id]["json_path"] = str(result.json_path.absolute())
            processing_stage(job_id, transcription="completed")
            emit_progress(job_id, "processing", 50, "Transcription complete")

            # Perform audio conversion if requested
            conversion_results = {}
            if convert_m4a or convert_flac:
                # Check for cancellation before conversion
                if is_job_cancelled(job_id):
                    emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
                    return
                processing_stage(job_id, audio_conversion="running")
                conversion_results = convert_audio(job_id, audio_path, output_dir, convert_m4a, convert_flac)

            missing_conversion = any(requested and f"{kind}_path" not in conversion_results
                                     for kind, requested in (("m4a", convert_m4a), ("flac", convert_flac)))
            with jobs_lock:
                jobs[job_id].update(conversion_results, conversion_failed=missing_conversion)
                if missing_conversion:
                    jobs[job_id]["distribution_blocked"] = "A requested audio conversion failed. Regenerate the complete outputs."
            processing_stage(job_id, audio_conversion="failed" if missing_conversion else
                             "completed" if convert_m4a or convert_flac else "skipped")

            if do_cleanup:
                # Check for cancellation before cleanup
                if is_job_cancelled(job_id):
                    emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
                    return
                cleaned_path = output_dir / f"{result.audio_path.stem}.txt"
                cleanup_transcript(job_id, result.text_path, cleaned_path, provider_info=provider_info)
            else:
                processing_stage(job_id, transcript_processing="skipped", summary="skipped", validation="skipped")

            # Check for cancellation before completing
            if is_job_cancelled(job_id):
                emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
                return

            download_urls = {
                "text_url": f"/download/{job_id}/text",
                "json_url": f"/download/{job_id}/json",
            }
            download_urls.update({k: v for k, v in conversion_results.items() if k.endswith("_url")})

            emit_progress(
                job_id,
                "completed",
                100,
                "Processing complete",
                download_urls
            )

        except Exception as exc:
            # Don't report error if job was cancelled
            if is_job_cancelled(job_id):
                emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
            else:
                emit_progress(job_id, "failed", 0, f"Error: {str(exc)}")


def cleanup_transcript(
    job_id: str, text_path: Path, cleaned_path: Path, *, provider_info: Optional[dict] = None
):
    """Clean up transcript with an LLM and generate summary."""
    provider_info = provider_info or get_active_provider()
    if not provider_info:
        with jobs_lock:
            jobs[job_id]["distribution_blocked"] = "Cleanup was requested. Enable an AI provider and reprocess."
        processing_stage(job_id, transcript_processing="skipped", summary="skipped", validation="skipped")
        emit_progress(job_id, "processing", 60, "Skipping cleanup (no API key)")
        return

    raw_text = strip_disclaimer(text_path.read_text(encoding="utf-8"))
    if not raw_text:
        with jobs_lock:
            jobs[job_id]["distribution_blocked"] = "The transcript is empty. Review the recording and reprocess."
        processing_stage(job_id, transcript_processing="skipped", summary="skipped", validation="skipped")
        emit_progress(job_id, "processing", 90, "Skipping cleanup (empty transcript)")
        return

    client = job_ai_client(job_id, provider_info)
    with client.report():
        processing_stage(job_id, transcript_processing="running")
        cleaned = clean_transcript(
            raw_text, client, progress=lambda index, count: emit_progress(
                job_id, "processing", 65 + (index * 10 // count), f"Cleaning chunk {index}/{count}",
            ),
        )
        if is_job_cancelled(job_id):
            return
        write_text(cleaned_path, apply_disclaimer(cleaned))
        processing_stage(job_id, transcript_processing="completed")
        finish_job_summary(job_id, cleaned_path, client, cleaned, source_kind="cleaned")


def job_ai_client(job_id: str, provider_info: dict) -> AIClient:
    provider = provider_info["provider"]
    defaults = {
        "openrouter": DEFAULT_OPENROUTER_MODEL,
        "openai": DEFAULT_OPENAI_MODEL,
        "anthropic": os.environ.get("CLAUDE_MODEL") or DEFAULT_MODEL,
    }
    return AIClient(
        provider, provider_info["model"] or defaults.get(provider), provider_info["key"],
        base_url=provider_info.get("base_url"), enable_thinking=provider_info.get("enable_thinking"),
        job_id=job_id, cancelled=lambda: is_job_cancelled(job_id),
    )


SUMMARY_CHECKPOINT = ".summary-pending"


def finish_job_summary(job_id: str, text_path: Path, client: AIClient, transcript: str, *, source_kind: str):
    checkpoint = text_path.with_name(SUMMARY_CHECKPOINT)
    write_text(checkpoint, text_path.name)
    with jobs_lock:
        jobs[job_id].update(
            text_path=str(text_path.absolute()), text_url=f"/download/{job_id}/text", summary_pending=True,
        )

    processing_stage(job_id, summary="running", validation="running")
    emit_progress(job_id, "processing", 80, "Generating and verifying summary...")
    summary = summarize_transcript(
        transcript, client, progress=lambda index, count: emit_progress(
            job_id, "processing", 80 + (index * 5 // count), f"Summary chunk {index}/{count}",
        ),
        source_name=text_path.name, source_kind=source_kind,
    )
    if is_job_cancelled(job_id):
        return
    summary_path = text_path.with_name(f"{text_path.stem}_summary.txt")
    write_text(summary_path, summary + "\n")
    checkpoint.unlink(missing_ok=True)
    processing_stage(job_id, summary="completed", validation="completed")
    emit_progress(job_id, "processing", 90, "Summary complete", {
        "summary_path": str(summary_path.absolute()),
        "summary_url": f"/download/{job_id}/summary",
        "summary_pending": False,
        "summary_stale": False,
    })


@app.route("/login", methods=["GET", "POST"])
def login():
    """Handle user login with rate limiting."""
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        # Get client IP for rate limiting
        client_ip = request.headers.get("X-Forwarded-For", request.remote_addr)
        if client_ip:
            client_ip = client_ip.split(",")[0].strip()

        # Rate limiting: max 5 failed attempts per IP within 15 minutes
        with login_attempts_lock:
            now = time.time()
            if client_ip in login_attempts:
                attempts = login_attempts[client_ip]
                # Clean old attempts (older than 15 minutes)
                attempts = [t for t in attempts if now - t < 900]

                if len(attempts) >= 5:
                    return render_template("login.html",
                        error="Too many failed login attempts. Please try again in 15 minutes."), 429

                login_attempts[client_ip] = attempts
            else:
                login_attempts[client_ip] = []

        # If no users configured, allow any login (backward compatibility)
        if not users:
            user = User(username if username else "anonymous")
            login_user(user)
            # Clear rate limit on successful login
            with login_attempts_lock:
                if client_ip in login_attempts:
                    login_attempts[client_ip] = []
            next_page = request.args.get("next")
            if next_page and is_safe_url(next_page):
                return redirect(next_page)
            return redirect(url_for("index"))

        # Validate credentials
        if username in users and check_password_hash(users[username], password):
            user = User(username)
            login_user(user)
            # Clear rate limit on successful login
            with login_attempts_lock:
                if client_ip in login_attempts:
                    login_attempts[client_ip] = []
            next_page = request.args.get("next")
            if next_page and is_safe_url(next_page):
                return redirect(next_page)
            return redirect(url_for("index"))
        else:
            # Record failed attempt
            with login_attempts_lock:
                if client_ip in login_attempts:
                    login_attempts[client_ip].append(now)
                else:
                    login_attempts[client_ip] = [now]

            return render_template("login.html", error="Invalid username or password")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    """Handle user logout."""
    logout_user()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    """Main upload page."""
    response = app.make_response(render_template(
        "index.html", folder_processing_enabled=bool(app.config["SERMON_FOLDER_ROOT"]),
        max_bulk_download_jobs=MAX_BULK_DOWNLOAD_JOBS,
        max_transcript_upload_bytes=MAX_TRANSCRIPT_UPLOAD_BYTES,
        storage_available=bool(users),
        configured_providers=[key for key, value in storage_settings().items()
                              if key in STORAGE_PROVIDERS and value["enabled"]],
    ))
    # Prevent browser caching to ensure users always get latest version
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/settings")
@login_required
def settings():
    """Settings page."""
    response = app.make_response(render_template("settings.html"))
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/api/settings/keys", methods=["GET"])
@login_required
def api_get_keys():
    """List all stored API keys (masked)."""
    data = load_keys()
    keys = data.get("keys", [])
    masked = []
    for entry in keys:
        raw = entry.get("key", "")
        masked_key = raw[:8] + "..." + raw[-4:] if len(raw) > 12 else ("****" if raw else "")
        masked.append({
            "id": entry["id"],
            "label": entry.get("label", ""),
            "provider": entry.get("provider", "anthropic"),
            "model": entry.get("model", ""),
            "enabled": entry.get("enabled", False),
            "masked_key": masked_key,
            "base_url": entry.get("base_url", ""),
            "enable_thinking": entry.get("enable_thinking"),
        })
    env_key = os.environ.get("ANTHROPIC_API_KEY", "")
    env_configured = bool(env_key)
    return jsonify({"keys": masked, "env_key_configured": env_configured})


@app.route("/api/settings/keys", methods=["POST"])
@login_required
def api_add_key():
    """Add an AI provider."""
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict) or any(
        not isinstance(body.get(field, ""), str) for field in ("label", "provider", "key", "model")
    ):
        return jsonify({"error": "Provider settings must be text"}), 400
    label = body.get("label", "").strip()
    provider = body.get("provider", "anthropic").strip()
    key = body.get("key", "").strip()
    model = body.get("model", "").strip()

    if provider not in PROVIDERS:
        return jsonify({"error": "Unknown AI provider"}), 400
    if not key and provider != COMPATIBLE_PROVIDER:
        return jsonify({"error": "API key is required"}), 400
    if not label:
        return jsonify({"error": "Label is required"}), 400

    data = load_keys()
    new_id = secrets.token_hex(8)
    new_entry = {
        "id": new_id,
        "label": label,
        "provider": provider,
        "key": key,
        "model": model,
        "enabled": False,
    }
    if provider == COMPATIBLE_PROVIDER:
        if not model:
            return jsonify({"error": "Model ID is required"}), 400
        enable_thinking = body.get("enable_thinking")
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            return jsonify({"error": "Thinking must be On, Off, or Server default"}), 400
        if enable_thinking is not None:
            new_entry["enable_thinking"] = enable_thinking
        try:
            new_entry["base_url"] = compatible_base_url(body.get("base_url", ""))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    data.setdefault("keys", []).append(new_entry)
    save_keys(data)
    return jsonify({"success": True, "id": new_id})


@app.route("/api/settings/keys/<key_id>", methods=["PUT"])
@login_required
def api_update_key(key_id: str):
    """Update a stored provider's settings or enabled state."""
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict) or any(
        not isinstance(body.get(field, ""), str) for field in ("label", "key", "model")
    ):
        return jsonify({"error": "Provider settings must be text"}), 400
    data = load_keys()
    keys = data.get("keys", [])

    entry = next((k for k in keys if k["id"] == key_id), None)
    if not entry:
        return jsonify({"error": "Key not found"}), 404

    if entry.get("provider") == COMPATIBLE_PROVIDER:
        try:
            base_url = compatible_base_url(body.get("base_url", entry.get("base_url", "")))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        model = body.get("model", entry.get("model", ""))
        if not model.strip():
            return jsonify({"error": "Model ID is required"}), 400
        if "enable_thinking" in body:
            enable_thinking = body["enable_thinking"]
            if enable_thinking is None:
                entry.pop("enable_thinking", None)
            elif isinstance(enable_thinking, bool):
                entry["enable_thinking"] = enable_thinking
            else:
                return jsonify({"error": "Thinking must be On, Off, or Server default"}), 400
        if "key" in body or base_url != entry.get("base_url"):
            entry["key"] = body.get("key", "").strip()
        entry["base_url"] = base_url

    if "label" in body:
        entry["label"] = body["label"].strip()
    if "key" in body and body["key"].strip():
        entry["key"] = body["key"].strip()
    if "model" in body:
        entry["model"] = body["model"].strip()
    if "enabled" in body:
        enable = bool(body["enabled"])
        if enable:
            # Only one key enabled at a time
            for k in keys:
                k["enabled"] = False
        entry["enabled"] = enable

    save_keys(data)
    return jsonify({"success": True})


@app.route("/api/settings/keys/<key_id>", methods=["DELETE"])
@login_required
def api_delete_key(key_id: str):
    """Delete a stored API key."""
    data = load_keys()
    keys = data.get("keys", [])
    new_keys = [k for k in keys if k["id"] != key_id]
    if len(new_keys) == len(keys):
        return jsonify({"error": "Key not found"}), 404
    data["keys"] = new_keys
    save_keys(data)
    return jsonify({"success": True})


@app.route("/api/settings/keys/<key_id>/verify", methods=["POST"])
@login_required
def api_verify_key(key_id: str):
    """Verify a stored API key by making a test request."""
    data = load_keys()
    entry = next((k for k in data.get("keys", []) if k["id"] == key_id), None)
    if not entry:
        return jsonify({"error": "Key not found"}), 404

    result = verify_key(
        entry.get("provider", "anthropic"), entry.get("key", ""),
        base_url=entry.get("base_url", ""), model=entry.get("model", ""),
    )
    return jsonify(result)


@app.route("/api/settings/keys/verify-raw", methods=["POST"])
@login_required
def api_verify_key_raw():
    """Verify a key without storing it — used to load models before saving."""
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict) or any(
        not isinstance(body.get(field, ""), str) for field in ("provider", "key")
    ):
        return jsonify({"error": "Provider settings must be text"}), 400
    provider = body.get("provider", "anthropic").strip()
    key = body.get("key", "").strip()
    if provider not in PROVIDERS:
        return jsonify({"error": "Unknown AI provider"}), 400
    if not key and provider != COMPATIBLE_PROVIDER:
        return jsonify({"error": "key is required"}), 400
    result = verify_key(provider, key, base_url=body.get("base_url", ""))
    return jsonify(result)


def sermon_files(job):
    if local_files_unavailable(job):
        return {}
    result = {}
    for kind in ("original", "m4a", "flac", "text", "raw", "json", "summary"):
        if kind == "summary" and summary_is_stale(job):
            continue
        value = job.get("raw_text_path" if kind == "raw" else kind + "_path")
        path = find_original_audio(job["job_id"]) if kind == "original" else Path(value) if value else None
        if path and path.is_file() and not path.is_symlink() and (kind != "raw" or value != job.get("text_path")):
            result[kind] = path
    return result


def preview_text(path):
    try:
        with path.open(encoding="utf-8") as stream:
            text = stream.read(1_000_001)
        return text[:1_000_000], len(text) > 1_000_000
    except (OSError, UnicodeError):
        return "", False


@app.get("/sermons/<job_id>")
@login_required
def sermon_detail(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            abort(404)
        job = dict(job)
        configured = storage_settings()
    tab = request.args.get("tab", "overview")
    if tab not in {"overview", "transcript", "files", "delivery"}:
        abort(404)
    if not users:
        job.pop("distribution", None)
    activity = sermon_status(job, configured)
    providers = {name: STORAGE_PROVIDERS[name] for name in activity["delivery"]}
    provider = request.args.get("provider")
    if provider not in providers:
        provider = activity["affected_provider"] or next(iter(providers), None)
    files = sermon_files(job)
    version = "raw" if request.args.get("version") == "raw" and "raw" in files else "text"
    transcript, truncated = preview_text(files[version]) if tab == "transcript" and version in files else ("", False)
    summary = summary_sections(preview_text(files["summary"])[0]) if tab == "overview" and "summary" in files else []
    return render_template(
        "distribution_job.html", active_page="dashboard", job=job, metadata=sermon_metadata(job),
        activity=activity, tab=tab, provider=provider, providers=providers, settings=configured,
        active=active_distribution(job), csrf=session.setdefault("storage_csrf", secrets.token_urlsafe(32)),
        files=files, labels=ARTIFACT_LABELS, summary=summary, transcript=transcript,
        summary_stale=summary_is_stale(job),
        truncated=truncated, version=version, has_zip=bool(set(files) - {"original", "raw"}),
        date_locked=delivery_date_locked(job),
    )


@app.post("/api/intake/preview")
@login_required
def intake_preview():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or data.get("mode") not in ("audio", "transcript", "folder"):
        return jsonify(error="Select a recording source."), 400
    options = data.get("options")
    files = data.get("files")
    if (not isinstance(options, dict) or not isinstance(files, list) or len(files) > 200
            or any(type(options.get(key)) is not bool for key in ("cleanup", "convert_m4a", "convert_flac"))):
        return jsonify(error="Invalid preview options."), 400
    mode = data["mode"]
    action = data.get("action", "")
    settings = storage_settings()
    has_ai = bool(get_active_provider())
    try:
        results = []
        for item in files:
            if not isinstance(item, dict):
                raise ValueError("Invalid preview recording.")
            filename = component(item.get("name"))
            recorded = validated_recording_date(item.get("date", ""), filename)
            original = item.get("original", "")
            if original:
                component(original)
            safe = filename
            if mode != "folder":
                safe = secure_filename(filename) or ("audio.wav" if mode == "audio" else "transcript.txt")
            results.append(preview_recording(safe, mode, action, options, settings, has_ai,
                                             recorded=recorded, original=original))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(recordings=results, ai_available=has_ai)


@app.route("/review/<job_id>")
@login_required
def review(job_id: str):
    """Review page for editing transcript."""
    with jobs_lock:
        job = jobs.get(job_id)

    if not job:
        return "Job not found", 404
    if local_files_unavailable(job):
        return "Local files have expired.", 410

    if job.get("status") != "completed":
        return "Job not completed yet", 400

    audio = find_original_audio(job_id)
    return render_template(
        "review.html",
        job=job,
        summary_stale=summary_is_stale(job),
        has_audio=audio is not None,
        has_wav=audio is not None and audio.suffix.lower() == ".wav",
        has_segments=bool(job.get("json_path") and Path(job["json_path"]).is_file()),
    )


@app.route("/api/transcript/<job_id>", methods=["GET"])
@login_required
def get_transcript(job_id: str):
    """Get transcript content."""
    with jobs_lock:
        job = jobs.get(job_id)

    if not job or "text_path" not in job:
        return jsonify({"error": "Transcript not found"}), 404

    text_path = Path(job["text_path"])
    if not text_path.exists():
        return jsonify({"error": "Transcript file not found"}), 404

    # Check if backup exists (indicates manual edits have been made)
    backup_path = text_path.with_suffix(text_path.suffix + ".backup")
    has_manual_edits = backup_path.exists()

    content = text_path.read_text(encoding="utf-8")

    # If manually edited, also load the original (backup) for comparison
    original_content = None
    if has_manual_edits:
        original_content = backup_path.read_text(encoding="utf-8")

    return jsonify({
        "content": content,
        "original_content": original_content,
        "has_manual_edits": has_manual_edits,
        "filename": text_path.name,
        "last_modified": datetime.fromtimestamp(text_path.stat().st_mtime).isoformat()
    })


@app.route("/api/transcript/<job_id>", methods=["POST"])
@login_required
@guard_local_edits
def save_transcript(job_id: str):
    """Save edited transcript."""
    with jobs_lock:
        job = jobs.get(job_id)

    if not job or "text_path" not in job:
        return jsonify({"error": "Transcript not found"}), 404

    text_path = Path(job["text_path"])
    if not text_path.exists():
        return jsonify({"error": "Transcript file not found"}), 404

    data = request.get_json()
    if not data or "content" not in data:
        return jsonify({"error": "No content provided"}), 400

    # Create backup on first edit
    backup_path = text_path.with_suffix(text_path.suffix + ".backup")
    if not backup_path.exists():
        import shutil
        shutil.copy2(text_path, backup_path)

    # Save new content
    text_path.write_text(data["content"], encoding="utf-8")
    job["local_content_modified"] = True
    if job.get("summary_path"):
        job["summary_stale"] = True
        job["distribution_blocked"] = "The transcript was edited. Reprocess it before distributing."
    persist_job(job)

    return jsonify({
        "success": True,
        "last_modified": datetime.fromtimestamp(text_path.stat().st_mtime).isoformat(),
        "has_backup": backup_path.exists(),
        "summary_stale": summary_is_stale(job),
    })


@app.route("/api/transcript/<job_id>/reload", methods=["POST"])
@login_required
@guard_local_edits
def reload_transcript(job_id: str):
    """Reload transcript from backup."""
    with jobs_lock:
        job = jobs.get(job_id)

    if not job or "text_path" not in job:
        return jsonify({"error": "Transcript not found"}), 404

    text_path = Path(job["text_path"])
    backup_path = text_path.with_suffix(text_path.suffix + ".backup")

    if not backup_path.exists():
        return jsonify({"error": "No backup available"}), 404

    # Restore from backup
    import shutil
    shutil.copy2(backup_path, text_path)
    job["local_content_modified"] = True
    if job.get("summary_path"):
        job["summary_stale"] = True
        job["distribution_blocked"] = "The transcript was restored. Reprocess it before distributing."
    persist_job(job)

    content = text_path.read_text(encoding="utf-8")
    return jsonify({
        "success": True,
        "content": content,
        "last_modified": datetime.fromtimestamp(text_path.stat().st_mtime).isoformat(),
        "summary_stale": summary_is_stale(job),
    })


@app.route("/api/transcript/<job_id>/regenerate", methods=["POST"])
@login_required
def regenerate_cleaned_transcript(job_id: str):
    """Regenerate cleaned transcript and summary from current transcript content."""
    return start_reprocessing(job_id, {"cleanup": True})


@app.route("/api/audio/<job_id>")
@login_required
def stream_audio(job_id: str):
    """Stream audio file."""
    with jobs_lock:
        job = jobs.get(job_id)

    if not job:
        return "Job not found", 404

    audio_path = find_original_audio(job_id)
    if audio_path is None:
        return "Audio file not found", 404
    return send_file(audio_path, mimetype=content_type(audio_path.name))


@app.route("/api/audio/<job_id>/trim", methods=["POST"])
@login_required
@guard_local_edits
def trim_audio(job_id: str):
    """Trim audio file and optionally re-transcribe."""
    with jobs_lock:
        job = jobs.get(job_id)

    if not job:
        return jsonify({"error": "Job not found"}), 404

    # Get trim parameters
    data = request.get_json()
    start_time = float(data.get("start_time", 0))
    end_time = data.get("end_time")

    if end_time is None:
        return jsonify({"error": "end_time is required"}), 400

    end_time = float(end_time)

    if start_time < 0 or end_time <= start_time:
        return jsonify({"error": "Invalid trim times"}), 400

    # Find audio file
    upload_dir = app.config["UPLOAD_FOLDER"] / job_id
    if not upload_dir.exists():
        return jsonify({"error": "Audio not found"}), 404

    wav_files = list(upload_dir.glob("*.WAV")) + list(upload_dir.glob("*.wav"))
    if not wav_files:
        return jsonify({"error": "Audio file not found"}), 404

    audio_path = wav_files[0]

    # Create backup of original audio
    backup_path = audio_path.with_suffix(audio_path.suffix + ".backup")
    if not backup_path.exists():
        shutil.copy2(audio_path, backup_path)

    # Create temporary output path
    temp_output = audio_path.with_suffix(".trimmed.wav")

    # Calculate duration
    duration = end_time - start_time

    # Use ffmpeg to trim the audio
    try:
        cmd = [
            "ffmpeg",
            "-i", str(audio_path),
            "-ss", str(start_time),
            "-t", str(duration),
            "-c", "copy",
            "-y",
            str(temp_output)
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )

        # Replace original with trimmed version
        shutil.move(str(temp_output), str(audio_path))

        job["distribution_blocked"] = "The recording was trimmed. Upload a new source to distribute updated audio."
        job["audio_trimmed"] = True
        persist_job(job)

        # Update segments timestamps by subtracting start_time
        if job.get("json_path"):
            json_path = Path(job["json_path"])
            if json_path.is_file():
                try:
                    with open(json_path, 'r') as f:
                        segments_data = json.load(f)

                    # Update timestamps in segments
                    if "segments" in segments_data:
                        for segment in segments_data["segments"]:
                            segment["start"] = max(0, segment["start"] - start_time)
                            segment["end"] = max(0, segment["end"] - start_time)

                        # Filter out segments that are now outside the trimmed range
                        segments_data["segments"] = [
                            s for s in segments_data["segments"]
                            if s["start"] < duration
                        ]

                        # Save updated segments
                        with open(json_path, 'w') as f:
                            json.dump(segments_data, f, indent=2)
                except Exception as e:
                    print(f"Warning: Failed to update segment timestamps: {e}", flush=True)

        return jsonify({
            "success": True,
            "message": f"Audio trimmed successfully. New duration: {duration:.2f}s",
            "new_duration": duration,
            "backup_created": True
        })

    except subprocess.CalledProcessError as e:
        # Clean up temp file if it exists
        if temp_output.exists():
            temp_output.unlink()

        return jsonify({
            "error": f"Failed to trim audio: {e.stderr}"
        }), 500
    except Exception as e:
        # Clean up temp file if it exists
        if temp_output.exists():
            temp_output.unlink()

        return jsonify({
            "error": f"Failed to trim audio: {str(e)}"
        }), 500


@app.route("/api/segments/<job_id>")
@login_required
def get_segments(job_id: str):
    """Get transcript segments with timestamps."""
    with jobs_lock:
        job = jobs.get(job_id)

    if not job:
        return jsonify({"error": "Job not found"}), 404

    if not job.get("json_path") or not Path(job["json_path"]).is_file():
        return jsonify({"error": "Segments not found"}), 404

    json_path = Path(job["json_path"])

    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": f"Failed to load segments: {str(e)}"}), 500


# Track chunked uploads
chunked_uploads: Dict[str, dict] = {}
chunked_uploads_lock = threading.Lock()

# Cleanup configuration
CHUNKED_UPLOAD_TIMEOUT = 30 * 60  # 30 minutes in seconds
CHUNKED_UPLOAD_MARKER = ".chunked-upload"


def upload_part_path(audio_path, index):
    return audio_path.with_name(f".upload-part-{index}")


def prune_abandoned_uploads():
    """Expire inactive chunked uploads, including uploads left by a restart."""
    cutoff = time.time() - CHUNKED_UPLOAD_TIMEOUT
    with chunked_uploads_lock:
        for directory in app.config["UPLOAD_FOLDER"].iterdir():
            upload_id = directory.name
            if directory.is_symlink() or not directory.is_dir():
                continue
            info = chunked_uploads.get(upload_id)
            try:
                if info:
                    if info["assembling"] or info["last_activity"] > cutoff:
                        continue
                else:
                    marker = directory / CHUNKED_UPLOAD_MARKER
                    last_activity = directory.stat().st_mtime
                    if last_activity > cutoff:
                        continue
                    if marker.is_file() and not marker.is_symlink():
                        last_activity = marker.stat().st_mtime
                    # Recognize browser upload IDs and chunk files left by older versions.
                    elif not (re.fullmatch(r"upload_[0-9]+_[a-z0-9]+", upload_id) or
                              any(directory.glob(".upload-part-[0-9]*"))):
                        continue
                    if last_activity > cutoff:
                        continue
                with jobs_lock:
                    if upload_id in jobs or (app.config["OUTPUT_FOLDER"] / upload_id).exists():
                        continue
                shutil.rmtree(directory)
                chunked_uploads.pop(upload_id, None)
                app.logger.info("Removed abandoned upload %s", upload_id)
            except OSError:
                app.logger.exception("Could not clean up abandoned upload %s", upload_id)


def cleanup_stale_uploads():
    """Run periodic chunked-upload cleanup."""
    while True:
        try:
            prune_abandoned_uploads()
        except OSError:
            app.logger.exception("Could not scan for abandoned uploads")
        time.sleep(5 * 60)


@app.route("/upload/chunk", methods=["POST"])
@login_required
def upload_chunk():
    """Handle chunked file upload."""
    if "chunk" not in request.files:
        return jsonify({"error": "No chunk provided"}), 400

    chunk = request.files["chunk"]
    upload_id = request.form.get("upload_id")

    # Validate upload_id format (should be alphanumeric with underscores)
    if (not upload_id or len(upload_id) > 100 or not upload_id.isascii()
            or not upload_id.replace("_", "").isalnum()):
        return jsonify({"error": "Invalid upload_id"}), 400

    # Parse and validate chunk parameters
    try:
        chunk_index = int(request.form.get("chunk_index", 0))
        total_chunks = int(request.form.get("total_chunks", 1))
    except ValueError:
        return jsonify({"error": "Invalid chunk parameters"}), 400

    # Validate chunk index and total chunks
    if chunk_index < 0 or total_chunks <= 0:
        return jsonify({"error": "Invalid chunk index or total chunks"}), 400

    if chunk_index >= total_chunks:
        return jsonify({"error": "Chunk index exceeds total chunks"}), 400

    # Bound request bookkeeping even for clients sending very small chunks.
    if total_chunks > 10000:
        return jsonify({"error": "File too large (too many chunks)"}), 400

    chunk.stream.seek(0, os.SEEK_END)
    chunk_size = chunk.stream.tell()
    chunk.stream.seek(0)
    if not chunk_size:
        return jsonify({"error": "Upload chunks cannot be empty"}), 400
    raw_filename = request.form.get("filename", "audio.wav")
    try:
        component(raw_filename)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    # Keep the existing filename normalisation for valid uploads.
    filename = secure_filename(raw_filename)

    if not filename:
        # If secure_filename returns empty (e.g., filename was "../../../etc/passwd"), use default
        filename = "audio.wav"

    # Initialize chunked upload tracking
    with chunked_uploads_lock:
        if upload_id not in chunked_uploads:
            upload_path = app.config["UPLOAD_FOLDER"] / upload_id
            output_path = app.config["OUTPUT_FOLDER"] / upload_id
            with jobs_lock:
                if upload_id in jobs or output_path.exists() or output_path.is_symlink():
                    return jsonify({"error": "Upload ID is already in use"}), 409
            try:
                upload_path.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                return jsonify({"error": "Upload ID is already in use"}), 409
            except OSError:
                return jsonify({"error": "Could not create the upload directory. Check local disk space."}), 500
            try:
                (upload_path / CHUNKED_UPLOAD_MARKER).touch()
            except OSError:
                upload_path.rmdir()
                return jsonify({"error": "Could not initialise the upload. Check local disk space."}), 500
            audio_path = upload_path / filename

            chunked_uploads[upload_id] = {
                "filename": filename,
                "original_filename": raw_filename,
                "audio_path": audio_path,
                "total_chunks": total_chunks,
                "received_chunks": set(),
                "received_bytes": 0,
                "last_activity": time.time(),
                "assembling": False,  # Prevent race condition
            }

        upload_info = chunked_uploads[upload_id]

        if upload_info["filename"] != filename or upload_info["total_chunks"] != total_chunks:
            return jsonify({"error": "Upload metadata changed"}), 409

        already_received = chunk_index in upload_info["received_chunks"]
        if not already_received:
            if upload_info["received_bytes"] + chunk_size > app.config["MAX_CONTENT_LENGTH"]:
                return jsonify({"error": "The assembled recording would exceed the upload limit"}), 413
            try:
                chunk.save(str(upload_part_path(upload_info["audio_path"], chunk_index)))
                (upload_info["audio_path"].parent / CHUNKED_UPLOAD_MARKER).touch()
            except OSError:
                return jsonify({"error": "Could not save the upload chunk. Check local disk space."}), 500
            upload_info["received_chunks"].add(chunk_index)
            upload_info["received_bytes"] += chunk_size
            upload_info["last_activity"] = time.time()
        elif upload_info.get("ready"):
            return jsonify({"status": "complete", "upload_id": upload_id}), 200

        chunks_received = len(upload_info["received_chunks"])

        # Check if all chunks received
        if chunks_received == total_chunks:
            # Prevent duplicate assembly attempts (race condition)
            if upload_info["assembling"]:
                return jsonify({
                    "status": "assembling",
                    "upload_id": upload_id,
                    "message": "File is being assembled"
                }), 202  # 202 Accepted

            upload_info["assembling"] = True

            # Copy path info before releasing lock for assembly
            audio_path = upload_info["audio_path"]
            assembly_total_chunks = total_chunks
        else:
            # Return status for incomplete upload
            return jsonify({
                "status": "receiving",
                "upload_id": upload_id,
                "chunks_received": chunks_received,
                "total_chunks": total_chunks,
                "message": f"Chunk {chunk_index + 1}/{total_chunks} received"
            })

    # Keep the chunks until the complete recording has been published.
    try:
        with TemporaryDirectory(dir=audio_path.parent, prefix=".assembling-") as work:
            staged = Path(work) / "audio"
            with staged.open("wb") as assembled:
                for index in range(assembly_total_chunks):
                    with upload_part_path(audio_path, index).open("rb") as part:
                        shutil.copyfileobj(part, assembled, length=1024 * 1024)
            staged.replace(audio_path)
    except OSError:
        with chunked_uploads_lock:
            upload_info["assembling"] = False
        return jsonify({"error": "Could not assemble the recording. Check local disk space and retry."}), 500

    for index in range(assembly_total_chunks):
        try:
            upload_part_path(audio_path, index).unlink(missing_ok=True)
        except OSError:
            app.logger.warning("Could not remove a processed upload chunk")
    with chunked_uploads_lock:
        upload_info["ready"] = True
        upload_info["assembling"] = False
        upload_info["last_activity"] = time.time()
    return jsonify({
        "status": "complete",
        "upload_id": upload_id,
        "chunks_received": chunks_received,
        "total_chunks": total_chunks,
        "message": "All chunks received, file assembled",
    })


@app.route("/upload/start", methods=["POST"])
@login_required
def start_transcription():
    """Start transcription after chunked upload completes."""
    data = request.get_json()
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid processing options"}), 400
    upload_id = data.get("upload_id")

    if not upload_id:
        return jsonify({"error": "No upload_id provided"}), 400

    with chunked_uploads_lock:
        if not isinstance(upload_id, str):
            return jsonify({"error": "Invalid upload ID"}), 400
        upload_info = chunked_uploads.get(upload_id)
        if not upload_info:
            return jsonify({"error": "Upload not found"}), 404
        if not upload_info.get("ready"):
            return jsonify({"error": "Upload incomplete"}), 400
        try:
            recorded = validated_recording_date(data.get("sermon_date", ""), upload_info["original_filename"])
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if any(type(data.get(key, False)) is not bool for key in ("cleanup", "convert_m4a", "convert_flac")):
            return jsonify({"error": "Invalid processing options"}), 400
        if not isinstance(data.get("language", ""), str):
            return jsonify({"error": "Invalid transcription language"}), 400
        # Reserve this upload on disk before dropping its in-memory entry.
        output_dir = app.config["OUTPUT_FOLDER"] / upload_id
        ensure_dir(output_dir)
        del chunked_uploads[upload_id]

    # Get transcription options
    do_cleanup = data.get("cleanup", False)
    convert_m4a = data.get("convert_m4a", False)
    convert_flac = data.get("convert_flac", False)
    language = language_option(data.get("language"))

    # Use upload_id as job_id
    job_id = upload_id
    audio_path = upload_info["audio_path"]
    filename = upload_info["filename"]
    created_at = datetime.utcnow().isoformat()

    # Initialize job
    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "filename": filename,
            "original_filename": upload_info["original_filename"],
            "sermon_date": recorded,
            "original_path": str(audio_path),
            "size_bytes": audio_path.stat().st_size,
            "status": "queued",
            "progress": 0,
            "message": "Job queued",
            "created_at": created_at,
            "updated_at": datetime.utcnow().isoformat(),
            "cleanup": do_cleanup,
            "convert_m4a": convert_m4a,
            "convert_flac": convert_flac,
            "language": language or config.language,
        }

        persist_job(jobs[job_id])

    # Start background processing
    thread = threading.Thread(
        target=process_transcription,
        args=(job_id, audio_path, output_dir, do_cleanup, convert_m4a, convert_flac, language),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id, "status": "queued", "created_at": created_at})


def validated_recording_date(value, filename):
    if not isinstance(value, str):
        raise ValueError("Enter a valid sermon recording date.")
    return sermon_date(value, filename)


@app.route("/upload", methods=["POST"])
@login_required
def upload():
    """Handle file upload and start transcription."""
    if "audio" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    try:
        component(file.filename)
        recorded = validated_recording_date(request.form.get("sermon_date", ""), file.filename)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    do_cleanup = request.form.get("cleanup", "false").lower() == "true"
    convert_m4a = request.form.get("convert_m4a", "false").lower() == "true"
    convert_flac = request.form.get("convert_flac", "false").lower() == "true"

    # Get language parameter (defaults to environment setting, which defaults to "en")
    language = language_option(request.form.get("language"))

    # Generate job ID
    job_id = secrets.token_hex(16)

    # Save uploaded file
    ensure_dir(app.config["UPLOAD_FOLDER"])
    upload_path = app.config["UPLOAD_FOLDER"] / job_id
    ensure_dir(upload_path)

    # Sanitize filename to prevent path traversal attacks
    audio_filename = secure_filename(file.filename) if file.filename else "audio.wav"
    if not audio_filename:
        audio_filename = "audio.wav"
    audio_path = upload_path / audio_filename

    file.save(str(audio_path))

    # Create output directory
    output_dir = app.config["OUTPUT_FOLDER"] / job_id
    ensure_dir(output_dir)

    # Initialize job
    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "filename": audio_filename,
            "original_filename": file.filename,
            "sermon_date": recorded,
            "original_path": str(audio_path),
            "size_bytes": audio_path.stat().st_size,
            "status": "queued",
            "progress": 0,
            "message": "Job queued",
            "created_at": datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "cleanup": do_cleanup,
            "convert_m4a": convert_m4a,
            "convert_flac": convert_flac,
            "language": language or config.language,  # Store language used
        }

        persist_job(jobs[job_id])

    # Start background processing
    thread = threading.Thread(
        target=process_transcription,
        args=(job_id, audio_path, output_dir, do_cleanup, convert_m4a, convert_flac, language),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id, "status": "queued"})


def find_original_audio(job_id: str) -> Optional[Path]:
    upload_dir = app.config["UPLOAD_FOLDER"] / job_id
    for path in sorted(upload_dir.glob("*")):
        if path.is_file() and not path.is_symlink() and not (
            path.name.startswith(".")
            or path.name.endswith((".backup", ".trimmed.wav"))
            or (path.suffix.startswith(".part") and path.suffix[5:].isdigit())
        ):
            return path
    return None


def process_existing_transcript(job_id: str, text_path: Path, provider_info: dict, *, summary_only=False):
    """Clean and summarise the saved transcript using the job's normal progress updates."""
    try:
        if summary_only and not is_job_cancelled(job_id):
            client = job_ai_client(job_id, provider_info)
            with client.report():
                transcript = strip_disclaimer(text_path.read_text(encoding="utf-8"))
                finish_job_summary(job_id, text_path, client, transcript, source_kind="checkpoint")
        elif not is_job_cancelled(job_id):
            base_name = text_path.stem
            if base_name.endswith("_timestamps"):
                base_name = base_name.removesuffix("_timestamps")
            else:
                base_name = base_name.removesuffix("_raw")
            cleaned_path = text_path.with_name(f"{base_name}.txt")
            cleanup_transcript(job_id, text_path, cleaned_path, provider_info=provider_info)

        if is_job_cancelled(job_id):
            emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
        else:
            emit_progress(job_id, "completed", 100, "Processing complete", {
                "text_url": f"/download/{job_id}/text",
            })
    except Exception as exc:
        if is_job_cancelled(job_id):
            emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
        else:
            emit_progress(job_id, "failed", 0, f"Error: {exc}")


def start_reprocessing(job_id: str, data: dict, *, legacy_retranscribe: bool = False):
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid reprocessing options"}), 400

    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        if job["status"] in ("queued", "processing", "cancelling") or active_distribution(job) or zip_readers[job_id]:
            return jsonify({"error": "This job is already running"}), 409
        if local_files_unavailable(job):
            return jsonify({"error": "Local files have expired. Upload the source again to regenerate this sermon."}), 410

        do_retranscribe = legacy_retranscribe or data.get("retranscribe", False)
        do_cleanup = data.get("cleanup", job.get("cleanup", False) if legacy_retranscribe else False)
        if not isinstance(do_retranscribe, bool) or not isinstance(do_cleanup, bool):
            return jsonify({"error": "Invalid reprocessing options"}), 400
        if not (do_retranscribe or do_cleanup):
            return jsonify({"error": "Select at least one step to reprocess"}), 400

        options = {"cleanup": do_cleanup}
        if do_retranscribe:
            audio_path = find_original_audio(job_id)
            if audio_path is None:
                return jsonify({"error": "Original audio file not found"}), 404

            language = data.get("language", job.get("language"))
            if language is not None and not isinstance(language, str):
                return jsonify({"error": "Invalid transcription language"}), 400
            language = "auto" if "language" in data and language is None else language_option(language)
            options["language"] = language or config.language
        else:
            if not job.get("text_path") or not Path(job["text_path"]).is_file():
                return jsonify({"error": "Transcript file not found"}), 404
            text_path = Path(job["text_path"])
            if not strip_disclaimer(text_path.read_text(encoding="utf-8")):
                return jsonify({"error": "Transcript is empty"}), 400

        provider_info = get_active_provider() if do_cleanup else None
        if do_cleanup and not provider_info and not legacy_retranscribe:
            return jsonify({"error": "Enable an AI provider in Settings to clean and summarise"}), 400

        if do_retranscribe:
            output_dir = app.config["OUTPUT_FOLDER"] / job_id
            rerun_conversions = job.get("processing_interrupted") or job.get("conversion_failed")
            thread = threading.Thread(
                target=process_transcription,
                args=(job_id, audio_path, output_dir, do_cleanup,
                      bool(rerun_conversions and job.get("convert_m4a")),
                      bool(rerun_conversions and job.get("convert_flac")), language),
                kwargs={"provider_info": provider_info},
                daemon=True,
            )
        else:
            thread = threading.Thread(
                target=process_existing_transcript, args=(job_id, text_path, provider_info),
                kwargs={"summary_only": bool(job.get("summary_pending"))}, daemon=True,
            )

        with cancelled_lock:
            cancelled_jobs.discard(job_id)
        queued = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "message": "Reprocessing queued",
            **options,
        }
        job.update(queued, updated_at=datetime.utcnow().isoformat())
        if summary_is_stale(job):
            job["summary_stale"] = True
        previous = job.pop("distribution", None)
        if previous:
            job["distribution_history"] = [*job.get("distribution_history", [])[-4:], previous]
        if not job.get("audio_trimmed") and (do_retranscribe or not job.get("conversion_failed")):
            job.pop("distribution_blocked", None)
        job.pop("local_content_modified", None)
        job.pop("processing_interrupted", None)
        persist_job(job)

    try:
        thread.start()
    except RuntimeError:
        emit_progress(job_id, "failed", 0, "Could not start reprocessing")
        return jsonify({"error": "Could not start reprocessing"}), 503

    return jsonify({"success": True, **queued})


@app.route("/api/reprocess/<job_id>", methods=["POST"])
@login_required
def reprocess(job_id: str):
    return start_reprocessing(job_id, request.get_json())


@app.route("/api/retranscribe/<job_id>", methods=["POST"])
@login_required
def retranscribe(job_id: str):
    return start_reprocessing(job_id, request.get_json() or {}, legacy_retranscribe=True)


@app.route("/upload-transcript", methods=["POST"])
@login_required
def upload_transcript():
    """Handle raw transcript upload and optionally use the active AI provider."""
    request.max_content_length = min(
        app.config["MAX_CONTENT_LENGTH"], MAX_TRANSCRIPT_UPLOAD_BYTES + TRANSCRIPT_FORM_OVERHEAD_BYTES,
    )
    error = f"Transcript files must be no larger than {MAX_TRANSCRIPT_UPLOAD_BYTES // (1024 * 1024)} MiB."
    try:
        file = request.files.get("transcript")
    except RequestEntityTooLarge:
        return jsonify({"error": error}), 413
    if file is None:
        return jsonify({"error": "No file provided"}), 400
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    uploaded_bytes = file.read(MAX_TRANSCRIPT_UPLOAD_BYTES + 1)
    if len(uploaded_bytes) > MAX_TRANSCRIPT_UPLOAD_BYTES:
        return jsonify({"error": error}), 413
    try:
        component(file.filename)
        recorded = validated_recording_date(request.form.get("sermon_date", ""), file.filename)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    do_cleanup = request.form.get("cleanup", "false").lower() == "true"

    provider_info = get_active_provider() if do_cleanup else None

    try:
        transcript_content = uploaded_bytes.decode("utf-8").strip()
        size_bytes = len(uploaded_bytes)
        del uploaded_bytes
    except UnicodeDecodeError:
        return jsonify({"error": "Invalid text file encoding. Please use UTF-8."}), 400

    if not transcript_content:
        return jsonify({"error": "Transcript file is empty"}), 400

    job_id = secrets.token_hex(16)
    output_dir = app.config["OUTPUT_FOLDER"] / job_id
    ensure_dir(output_dir)

    # Save raw transcript - sanitize filename to prevent path traversal
    safe_filename = secure_filename(file.filename) if file.filename else "transcript.txt"
    if not safe_filename:
        safe_filename = "transcript.txt"
    transcript_filename = Path(safe_filename).stem
    raw_suffix = "_timestamps" if do_cleanup else ""
    text_path = output_dir / f"{transcript_filename}{raw_suffix}.txt"
    text_path.write_text(transcript_content, encoding="utf-8")

    status = "processing" if provider_info else "completed"
    created_at = datetime.utcnow().isoformat()
    # Initialize job
    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "filename": file.filename,
            "sermon_date": recorded,
            "raw_text_path": str(text_path.absolute()),
            "size_bytes": size_bytes,
            "status": status,
            "progress": 50 if provider_info else 100,
            "message": "Processing transcript..." if provider_info else "Transcript uploaded",
            "created_at": created_at,
            "updated_at": datetime.utcnow().isoformat(),
            "cleanup": do_cleanup,
            "text_path": str(text_path.absolute()),
            "text_url": f"/download/{job_id}/text",
        }

        if status == "completed" and do_cleanup:
            jobs[job_id]["distribution_blocked"] = "Cleanup was requested. Enable an AI provider and reprocess."
        if status == "completed" and distribution_worker:
            distribution_worker.completed(jobs[job_id])
        persist_job(jobs[job_id])

    if provider_info:
        thread = threading.Thread(
            target=process_existing_transcript, args=(job_id, text_path, provider_info), daemon=True
        )
        thread.start()

    return jsonify({"job_id": job_id, "status": jobs[job_id]["status"], "created_at": created_at})


@app.route("/status/<job_id>")
@login_required
def status(job_id: str):
    """Get job status."""
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "Job not found"}), 404
        has_transcript = bool(job.get("text_path") and Path(job["text_path"]).is_file())
        job = public_job(job)

    job["has_audio"] = find_original_audio(job_id) is not None
    job["has_transcript"] = has_transcript
    return jsonify(job)


@app.route("/jobs")
@login_required
def list_jobs():
    """List all jobs."""
    with jobs_lock:
        configured = storage_settings()
        job_list = [public_job(job, configured) for job in jobs.values()]

    # Sort by creation time, newest first
    job_list.sort(key=lambda x: x.get("created_at", ""), reverse=True)

    return jsonify({"jobs": job_list})


def configured_folder(relative: str) -> tuple[Path, Path]:
    setting = app.config["SERMON_FOLDER_ROOT"]
    if not setting:
        raise FileNotFoundError("Folder processing is not configured")
    root = Path(setting).resolve()
    return root, resolve_folder(root, relative)


@app.get("/api/sermon-folders")
@login_required
def list_sermon_folder():
    try:
        relative = request.args.get("folder", "")
        root, folder = configured_folder(relative)
        directories, sermons = scan_folder(folder)
        return jsonify({
            "folder": folder.relative_to(root).as_posix(),
            "parent": folder.parent.relative_to(root).as_posix() if folder != root else None,
            "directories": directories,
            "sermons": [
                {
                    "name": item.stem,
                    "files": [path.name for paths in item.files.values() for path in paths],
                    "has_wav": item.has_wav(),
                    "has_transcript": item.has_source("transcript"),
                    "transcript_name": item.files["transcript"][0].name if item.has_source("transcript") else "",
                    "recorded": sermon_metadata({"filename": item.stem})["recorded"],
                }
                for item in sermons.values()
            ],
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except OSError:
        return jsonify({"error": "The folder could not be read"}), 403


def verify_folder_source(source: Path, version: tuple[int, int, int, int]):
    if source.parent.resolve() != source.parent or file_version(source) != version:
        raise RuntimeError("A sermon source changed. Scan the folder and retry.")


def copy_folder_source(source: Path, version: tuple[int, int, int, int], destination: Path):
    """Copy a verified source into job storage without publishing a partial copy."""
    ensure_dir(destination.parent)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        verify_folder_source(source, version)
        shutil.copyfile(source, staged)
        verify_folder_source(source, version)
        staged.replace(destination)


def process_folder_jobs(
    batch: list[tuple[str, FolderJob]], action: str, do_cleanup: bool, provider_info: Optional[dict]
):
    for job_id, plan in batch:
        try:
            if is_job_cancelled(job_id):
                emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
                continue

            emit_progress(job_id, "processing", 1, "Copying sermon source files...")
            output_dir = app.config["OUTPUT_FOLDER"] / job_id
            audio_path = None
            if plan.audio:
                audio_path = app.config["UPLOAD_FOLDER"] / job_id / plan.audio.with_suffix(".wav").name
                copy_folder_source(plan.audio, plan.versions[plan.audio], audio_path)
                with jobs_lock:
                    jobs[job_id]["original_path"] = str(audio_path)

            if plan.transcript is None:
                assert audio_path is not None
                convert = action == "full"
                process_transcription(
                    job_id, audio_path, output_dir, do_cleanup, convert, convert, provider_info=provider_info
                )
                continue

            text_path = output_dir / plan.transcript.with_suffix(".txt").name
            copy_folder_source(plan.transcript, plan.versions[plan.transcript], text_path)
            with jobs_lock:
                jobs[job_id].update(raw_text_path=str(text_path), text_path=str(text_path), text_url=f"/download/{job_id}/text")

            with processing_semaphore:
                if is_job_cancelled(job_id):
                    emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
                    continue
                transcript = strip_disclaimer(text_path.read_text(encoding="utf-8"))
                if not transcript:
                    raise RuntimeError("The saved transcript is empty")
                client = job_ai_client(job_id, provider_info)
                with client.report():
                    finish_job_summary(job_id, text_path, client, transcript, source_kind="folder_transcript")
                if is_job_cancelled(job_id):
                    emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
                else:
                    emit_progress(job_id, "completed", 100, "Processing complete")
        except Exception as exc:
            if is_job_cancelled(job_id):
                emit_progress(job_id, "cancelled", 0, "Job cancelled by user")
            else:
                emit_progress(job_id, "failed", 0, f"Error: {exc}")


@app.post("/api/folder-jobs")
@login_required
def queue_folder_jobs():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid folder job request"}), 400
    action = data.get("action")
    selected = data.get("sermons")
    relative = data.get("folder")
    cleanup = data.get("cleanup", True)
    dates = data.get("dates", {})
    if (
        action not in ("full", "transcriptions", "summaries")
        or not isinstance(relative, str) or not isinstance(cleanup, bool)
        or not isinstance(selected, list) or not selected
        or not all(isinstance(name, str) for name in selected)
        or not isinstance(dates, dict)
    ):
        return jsonify({"error": "Choose a folder, sermons and a bulk action"}), 400

    do_cleanup = action == "full" or (action == "transcriptions" and cleanup)
    try:
        root, folder = configured_folder(relative)
        _, sermons = scan_folder(folder)
        plans = []
        recorded_dates = {}
        for name in dict.fromkeys(selected):
            sermon = sermons.get(name)
            if sermon is None:
                raise ValueError("The selected files changed. Scan the folder and try again.")
            transcript = None
            if action == "summaries":
                if not sermon.has_source("transcript"):
                    raise ValueError(f"{name} needs a saved transcript to regenerate its summary")
                transcript = sermon.files["transcript"][0]
            audio = sermon.files["wav"][0] if sermon.has_wav() else None
            if transcript is None and audio is None:
                raise ValueError(f"{name} needs one unambiguous WAV file to retranscribe")

            versions = {}
            for path in (audio, transcript):
                if path is not None:
                    version = file_version(path)
                    if version is None or version[2] == 0:
                        raise ValueError(f"{path.name} is missing or empty")
                    versions[path] = version
            key = (folder.relative_to(root) / name).as_posix()
            plans.append(FolderJob(key, audio, transcript, versions))
            recorded_dates[key] = validated_recording_date(dates.get(name, ""), name)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except OSError:
        return jsonify({"error": "The folder could not be read"}), 403

    provider = get_active_provider() if do_cleanup or action == "summaries" else None
    if (do_cleanup or action == "summaries") and not provider:
        return jsonify({"error": "Enable an AI provider in Settings for this action"}), 400

    with jobs_lock:
        busy = {
            job["folder_key"]
            for job in jobs.values()
            if job.get("folder_job") and job["status"] in ("queued", "processing", "cancelling")
        }
        if any(plan.key in busy for plan in plans):
            return jsonify({"error": "A selected sermon already has a running or queued job"}), 409
        queued = []
        batch = []
        now = datetime.utcnow().isoformat()
        for plan in plans:
            job_id = secrets.token_hex(16)
            job = {
                "job_id": job_id,
                "folder_job": True,
                "folder_key": plan.key,
                "filename": plan.key,
                "sermon_date": recorded_dates[plan.key],
                "convert_m4a": action == "full",
                "convert_flac": action == "full",
                "size_bytes": plan.versions[plan.audio or plan.transcript][2],
                "status": "queued",
                "progress": 0,
                "message": "Folder job queued",
                "created_at": now,
                "updated_at": now,
                "cleanup": do_cleanup,
                "language": config.language,
            }
            jobs[job_id] = job
            persist_job(job)
            queued.append(public_job(job))
            batch.append((job_id, plan))

    thread = threading.Thread(
        target=process_folder_jobs, args=(batch, action, do_cleanup, provider), daemon=True
    )
    try:
        thread.start()
    except RuntimeError:
        with jobs_lock:
            for job_id, _ in batch:
                jobs.pop(job_id, None)
                if distribution_worker:
                    distribution_worker.store.delete("job", job_id)
        return jsonify({"error": "Could not start the folder jobs"}), 503
    return jsonify({"jobs": queued}), 202


def job_output_paths(job: dict) -> list[Path]:
    paths = (Path(job[key]) for key in ("text_path", "json_path", "summary_path", "m4a_path", "flac_path")
             if job.get(key) and (key != "summary_path" or not summary_is_stale(job)))
    return [path for path in paths if path.is_file()]


def job_download_name(job: dict) -> str:
    name = Path(job.get("filename") or "transcription").name
    return Path(name).stem if name.lower().endswith((".mp3", ".wav", ".m4a", ".flac")) else name


def download_zip(entries: list[tuple[Path, str]], filename: str):
    # Keep the archive on disk for large audio files. The response closes it after streaming.
    archive = None
    try:
        archive = TemporaryFile()
        with ZipFile(archive, "w", ZIP_DEFLATED) as zip_file:
            for path, archive_name in entries:
                # Audio outputs are already compressed.
                compression = ZIP_STORED if path.suffix.lower() in (".m4a", ".flac") else ZIP_DEFLATED
                zip_file.write(path, archive_name, compress_type=compression)
        size = archive.tell()
        archive.seek(0)
        response = send_file(
            archive, as_attachment=True, download_name=filename, mimetype="application/zip", conditional=False
        )
        response.content_length = size
        return response.make_conditional(request.environ, accept_ranges=True, complete_length=size)
    except Exception:
        if archive is not None:
            archive.close()
        app.logger.exception("Could not create download archive %s", filename)
        return jsonify({"error": "Could not create the download archive."}), 500


@app.route("/download/selected")
@login_required
def download_selected():
    job_ids = request.args.getlist("job_id")
    if not 1 <= len(job_ids) <= MAX_BULK_DOWNLOAD_JOBS:
        return jsonify({"error": f"Select 1 to {MAX_BULK_DOWNLOAD_JOBS} jobs per download."}), 400
    if len(set(job_ids)) != len(job_ids):
        return jsonify({"error": "Select each job only once."}), 400

    with jobs_lock:
        selected = []
        for job_id in job_ids:
            job = jobs.get(job_id)
            if job is None:
                return jsonify({"error": "A selected job no longer exists."}), 404
            if local_files_unavailable(job):
                return jsonify({"error": "A selected sermon's local files have expired."}), 410
            if job["status"] != "completed":
                return jsonify({"error": "Select completed jobs to download."}), 409
            selected.append(job.copy())

        entries = []
        for index, job in enumerate(selected, 1):
            paths = job_output_paths(job)
            if not paths:
                return jsonify({"error": "A selected job no longer has files to download."}), 404
            folder = secure_filename(job_download_name(job)) or "transcription"
            entries.extend((path, f"{index:02d}-{folder}/{path.name}") for path in paths)
        zip_readers.update(job_ids)
    return build_reserved_zip(job_ids, entries, "selected-sermons.zip")


def build_reserved_zip(job_ids, entries, filename):
    try:
        return download_zip(entries, filename)
    finally:
        with jobs_lock:
            zip_readers.subtract(job_ids)
            for job_id in job_ids:
                if not zip_readers[job_id]:
                    del zip_readers[job_id]


@app.route("/download/<job_id>/<file_type>")
@login_required
def download(job_id: str, file_type: str):
    """Download transcription results."""
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        if local_files_unavailable(job):
            return jsonify({"error": "Local files have expired. Upload the source again to regenerate them."}), 410
        if file_type != "all":
            if file_type == "summary" and summary_is_stale(job):
                return jsonify({"error": "Reprocess the transcript to generate an updated summary."}), 404
            if file_type in {"original", "raw"}:
                path = sermon_files(job).get(file_type)
                if path:
                    return send_file(path, as_attachment=True, mimetype=content_type(path.name))
                return jsonify({"error": "File not found"}), 404
            field = {"text": "text_path", "json": "json_path", "summary": "summary_path",
                     "m4a": "m4a_path", "flac": "flac_path"}.get(file_type)
            if not field or not job.get(field) or not Path(job[field]).is_file():
                return jsonify({"error": "File not found"}), 404
            mimetype = {"m4a": "audio/mp4", "flac": "audio/flac"}.get(file_type)
            return send_file(job[field], as_attachment=True, mimetype=mimetype)
        paths = job_output_paths(job)
        if not paths:
            return jsonify({"error": "No files available to download."}), 404
        zip_readers.update([job_id])
    return build_reserved_zip([job_id], [(path, path.name) for path in paths], f"{job_download_name(job)}_complete.zip")


@app.route("/api/log-error", methods=["POST"])
@login_required
def log_error():
    """Log client-side JavaScript errors for debugging."""
    data = request.get_json()
    print(f"CLIENT ERROR from {request.remote_addr}:", flush=True)
    print(f"  Message: {data.get('message')}", flush=True)
    print(f"  User-Agent: {data.get('userAgent')}", flush=True)
    print(f"  URL: {data.get('url')}", flush=True)
    if data.get('stack'):
        print(f"  Stack: {data.get('stack')}", flush=True)
    return jsonify({"success": True})


@app.route("/job/<job_id>/cancel", methods=["POST"])
@login_required
def cancel_job(job_id: str):
    """Cancel a running or queued job."""
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404

        # Only allow cancellation of queued or processing jobs
        if job["status"] not in ["queued", "processing"]:
            return jsonify({"error": f"Cannot cancel job with status: {job['status']}"}), 400
        if job.get("folder_job"):
            with cancelled_lock:
                cancelled_jobs.add(job_id)
            job.update(status="cancelling", message="Cancelling job...", updated_at=datetime.utcnow().isoformat())
            return jsonify({"success": True, "message": "Job cancellation requested"})

    # Add job to cancelled set
    with cancelled_lock:
        cancelled_jobs.add(job_id)

    # Update job status
    emit_progress(job_id, "cancelling", job.get("progress", 0), "Cancelling job...")

    return jsonify({"success": True, "message": "Job cancellation requested"})


@app.route("/job/<job_id>", methods=["DELETE"])
@login_required
def delete_job(job_id: str):
    """Delete the job and its app-managed files."""
    finished = ("completed", "failed", "cancelled")
    delete_files = request.args.get("delete_files") == "true"
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        if job["status"] not in finished:
            return jsonify({"error": "Wait for this job to finish"}), 409
        if active_distribution(job):
            return jsonify({"error": "Wait for delivery to finish before deleting this sermon."}), 409
        if zip_readers[job_id]:
            return jsonify({"error": "Wait for the ZIP download to finish preparing, then try again."}), 409
        if delete_files and job["status"] != "completed":
            return jsonify({"error": "Choose a completed job to delete its sermon"}), 409

        try:
            for setting in ("OUTPUT_FOLDER", "UPLOAD_FOLDER"):
                directory = managed_directory(app.config[setting], job_id)
                if directory.exists() or directory.is_symlink():
                    shutil.rmtree(directory)
        except (OSError, ValueError):
            app.logger.exception("Could not delete files for job %s", job_id)
            return jsonify({"error": "Could not delete all server files. Try deleting the job again."}), 500

        if distribution_worker:
            distribution_worker.store.delete("job", job_id)
        del jobs[job_id]
        with cancelled_lock:
            cancelled_jobs.discard(job_id)

    return jsonify({"success": True, "message": "Job deleted successfully", "removed_job_ids": [job_id]})


def load_existing_jobs():
    """Load previously processed jobs from output directory."""
    output_folder = app.config["OUTPUT_FOLDER"]
    if not output_folder.exists():
        return

    loaded_count = 0
    for job_dir in output_folder.iterdir():
        if not job_dir.is_dir() or job_dir.is_symlink():
            continue

        job_id = job_dir.name
        if job_id in jobs or not job_id.replace("_", "").replace("-", "").isalnum():
            continue

        # Find the original filename from any of the output files
        txt_files = [path for path in job_dir.glob("*.txt") if path.is_file() and not path.is_symlink()]
        json_files = [path for path in job_dir.glob("*.json") if path.is_file() and not path.is_symlink()]

        if not txt_files and not json_files:
            continue

        # Try to get the base filename
        base_filename = None
        text_path = None
        raw_text_path = None
        summary_path = None

        # Look for audio files
        m4a_path = None
        flac_path = None
        m4a_files = [path for path in job_dir.glob("*.m4a") if path.is_file() and not path.is_symlink()]
        flac_files = [path for path in job_dir.glob("*.flac") if path.is_file() and not path.is_symlink()]

        if m4a_files:
            m4a_path = m4a_files[0]
        if flac_files:
            flac_path = flac_files[0]

        # Look for files
        for txt_file in txt_files:
            if txt_file.stem.endswith("_summary"):
                summary_path = txt_file
            elif txt_file.stem.endswith(("_timestamps", "_raw")):
                raw_text_path = txt_file
            else:
                text_path = txt_file
                base_filename = txt_file.stem

        json_path = max(json_files, key=lambda path: path.stat().st_mtime_ns, default=None)
        text_path = text_path or raw_text_path
        checkpoint = job_dir / SUMMARY_CHECKPOINT
        summary_pending = False
        if checkpoint.is_file():
            try:
                name = checkpoint.read_text(encoding="utf-8")
                if name == Path(name).name and (job_dir / name).is_file():
                    text_path = job_dir / name
                    summary_pending = True
            except (OSError, ValueError):
                app.logger.warning("Could not read the summary checkpoint for job %s", job_id)
        if not base_filename:
            source = text_path or json_path
            if source:
                base_filename = source.stem.removesuffix("_timestamps").removesuffix("_raw")

        if base_filename and (text_path or json_path):
            # Get file modification time
            if text_path and text_path.exists():
                mtime = datetime.fromtimestamp(text_path.stat().st_mtime)
            elif json_path and json_path.exists():
                mtime = datetime.fromtimestamp(json_path.stat().st_mtime)
            else:
                mtime = datetime.utcnow()

            job_data = {
                "job_id": job_id,
                "filename": base_filename,
                "status": "failed" if summary_pending else "completed",
                "progress": 0 if summary_pending else 100,
                "message": "Summary unfinished. Use Reprocess to retry the summary." if summary_pending else "Previously processed",
                "summary_pending": summary_pending,
                "created_at": mtime.isoformat(),
                "updated_at": mtime.isoformat(),
            }

            source = find_original_audio(job_id) or raw_text_path or text_path
            if source:
                try:
                    job_data["size_bytes"] = source.stat().st_size
                except OSError:
                    app.logger.debug("Could not read source size for job %s", job_id)

            if raw_text_path and raw_text_path.exists():
                job_data["raw_text_path"] = str(raw_text_path.absolute())
            if text_path and text_path.exists():
                job_data["text_path"] = str(text_path.absolute())
                job_data["text_url"] = f"/download/{job_id}/text"

            if json_path and json_path.exists():
                job_data["json_path"] = str(json_path.absolute())
                job_data["json_url"] = f"/download/{job_id}/json"

            if summary_path and summary_path.exists():
                job_data["summary_path"] = str(summary_path.absolute())
                job_data["summary_url"] = f"/download/{job_id}/summary"

            if m4a_path and m4a_path.exists():
                job_data["m4a_path"] = str(m4a_path.absolute())
                job_data["m4a_url"] = f"/download/{job_id}/m4a"

            if flac_path and flac_path.exists():
                job_data["flac_path"] = str(flac_path.absolute())
                job_data["flac_url"] = f"/download/{job_id}/flac"

            if source and source.parent == app.config["UPLOAD_FOLDER"] / job_id:
                job_data["original_path"] = str(source.absolute())
            with jobs_lock:
                jobs[job_id] = job_data
                persist_job(job_data)

            loaded_count += 1

    if loaded_count > 0:
        print(f"Loaded {loaded_count} existing job(s) from output directory", flush=True)


@socketio.on("connect")
def handle_connect():
    """Handle WebSocket connection."""
    if users and not current_user.is_authenticated:
        return False
    emit("connected", {"message": "Connected to server"})


def main():
    """Run the Flask web app."""
    global distribution_worker
    configure_ai_logging()
    ensure_dir(app.config["UPLOAD_FOLDER"])
    ensure_dir(app.config["OUTPUT_FOLDER"])
    ensure_dir(app.config["MODEL_CACHE"])

    store = JobStore(Path(os.environ.get("CONFIG_DIR", "/app/config")))
    store.claim_instance()
    distribution_worker = DistributionWorker(
        store, jobs, jobs_lock, app.config["UPLOAD_FOLDER"], app.config["OUTPUT_FOLDER"], bool(users),
        local_readers=zip_readers,
    )
    print("Loading existing jobs...", flush=True)
    distribution_worker.recover()
    load_existing_jobs()

    print("Initializing transcription model...", flush=True)
    init_model()
    distribution_worker.start()

    # Start background cleanup thread for stale chunked uploads
    print("Starting chunked upload cleanup thread...", flush=True)
    cleanup_thread = threading.Thread(target=cleanup_stale_uploads, daemon=True)
    cleanup_thread.start()

    host = os.environ.get("FLASK_HOST", "0.0.0.0")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

    print(f"Starting web server on {host}:{port}", flush=True)
    socketio.run(app, host=host, port=port, debug=debug, use_reloader=False, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
