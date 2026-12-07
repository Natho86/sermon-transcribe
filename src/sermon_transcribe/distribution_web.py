"""Authenticated storage controls and the web app's durable background worker."""

import copy
import logging
import secrets
import shutil
import threading
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hmac import compare_digest

from flask import Blueprint, abort, jsonify, render_template, request, session
from flask_login import login_required

from sermon_transcribe.distribution import (
    ACTIVE, ISSUES, SUCCESS, distribute, generate_manifest, inventory_prefix, job_artifacts, make_provider,
    managed_directory, new_stage, reconcile, retry, scope_parts,
)
from sermon_transcribe.job_store import now
from sermon_transcribe.storage_config import (
    DEFAULTS, PROVIDERS, credentials_present, endpoint_fingerprint, path_parts, sermon_date, validate_settings,
)
from sermon_transcribe.storage_providers import GoogleDrive, StorageError, storage_error

blueprint = Blueprint("storage", __name__)
RUN_TYPES = {"dry_run": "Check archive", "sync": "Synchronise missing files", "manifest": "Regenerate manifest"}


class DistributionWorker:
    def __init__(self, store, jobs, lock, upload_root, output_root, authenticated, *, local_readers=None):
        self.store = store
        self.jobs = jobs
        self.lock = lock
        self.upload_root = upload_root
        self.output_root = output_root
        self.authenticated = authenticated
        self.local_readers = local_readers if local_readers is not None else {}
        self.scratch = store.path.parent / ".reconcile-work"
        self.wake = threading.Event()
        self.last_cleanup = 0
        self.next_schedule = 0
        self.last_was_job = False

    def settings(self):
        if not self.authenticated:
            return DEFAULTS
        return self.store.get("settings", "storage", DEFAULTS)

    def save_job(self, job):
        self.store.put("job", job["job_id"], job)

    def completed(self, job):
        job["processing_completed_at"] = now()
        if not job.get("sermon_date"):
            job["sermon_date"] = sermon_date(filename=job["filename"])
        settings = self.settings()
        for provider in PROVIDERS:
            config = settings[provider]
            if config["enabled"] and config["automatic"]:
                self.queue_provider(job, provider, settings)

    def queue_provider(self, job, provider, settings):
        stages = job.setdefault("distribution", {})
        stage = stages.get(provider)
        target = dict(settings[provider])
        if provider == "r2":
            target["endpoint_fingerprint"] = endpoint_fingerprint()
        if not stage:
            operations = {**settings["operations"], "manifest": provider == "r2" and settings["operations"]["manifest"]}
            stages[provider] = new_stage(target, operations)
        else:
            if not any(file.get("attempts") for file in stage["files"].values()):
                stage["settings"] = target
            stage.update(status="pending", error=None, queued_at=now())
            if stage["manifest"] == "failed":
                stage["manifest"] = "pending"
        job["updated_at"] = now()
        self.wake.set()

    def recover(self):
        for key, job in self.store.all("job").items():
            if job.get("status") in {"queued", "processing", "cancelling"}:
                # Keep the current pipeline's summary checkpoint and download pointers.
                job.update(status="failed", message="Processing was interrupted. Use Reprocess to resume.",
                           processing_interrupted=True, updated_at=now())
                for name, phase in job.get("processing_stages", {}).items():
                    if phase == "running":
                        job["processing_stages"][name] = "failed"
            for stage in job.get("distribution", {}).values():
                if stage["status"] in ACTIVE:
                    if self.authenticated:
                        stage["status"] = "pending"
                    else:
                        stage.update(status="failed", error="Configure application authentication to resume.", finished_at=now())
            self.jobs[key] = job
            self.save_job(job)
        for key, run in self.store.all("operation").items():
            if run["status"] in {"queued", "running"}:
                if self.authenticated:
                    run.update(status="queued", message="Restarting interrupted operation")
                else:
                    run.update(status="failed", error="Configure application authentication to resume.", finished_at=now())
                self.store.put("operation", key, run)

    def start(self):
        # SDK diagnostics can include request headers and resumable session URLs.
        for name in ("boto3", "botocore", "googleapiclient", "google.auth", "google_auth_httplib2", "httplib2"):
            logging.getLogger(name).setLevel(logging.CRITICAL + 1)
        # This directory belongs exclusively to the single web process holding the config lock.
        if self.scratch.is_symlink():
            raise RuntimeError("Reconciliation scratch must be an application-managed directory.")
        if self.scratch.exists():
            shutil.rmtree(self.scratch)
        self.scratch.mkdir(mode=0o700)
        threading.Thread(target=self.work, daemon=True, name="sermon-distribution").start()

    def work(self):
        while True:
            try:
                if self.authenticated:
                    self.schedule()
                    if time.monotonic() >= self.last_cleanup + 60:
                        self.last_cleanup = time.monotonic()
                        self.cleanup()
                    if self.last_was_job and self.run_next_operation():
                        self.last_was_job = False
                        continue
                    if self.run_next_job():
                        self.last_was_job = True
                        continue
                    if not self.last_was_job and self.run_next_operation():
                        continue
            except Exception as exc:
                # SDK exceptions can contain signed URLs, credentials or provider response bodies.
                logging.getLogger(__name__).error("Background storage worker: %s", storage_error(exc))
            self.wake.wait(timeout=5)
            self.wake.clear()

    def run_next_job(self):
        with self.lock:
            pending = next(((job, provider, stage) for job in self.jobs.values()
                            for provider, stage in job.get("distribution", {}).items()
                            if job["status"] == "completed" and stage["status"] == "pending"), None)
            if pending is None:
                return False
            job, provider, stage = pending
            current_settings = self.settings()
            if not current_settings[provider]["enabled"]:
                stage.update(status="failed", error="This storage provider is disabled.", finished_at=now())
                self.save_job(job)
                return True
            # Work on a private copy so web requests always see a consistent snapshot.
            stage = copy.deepcopy(stage)
            if not current_settings["operations"]["manifest"] and stage["manifest"] == "pending":
                stage["manifest"] = "disabled"

        def persist():
            with self.lock:
                job["distribution"][provider] = copy.deepcopy(stage)
                job["updated_at"] = now()
                self.save_job(job)

        try:
            paths = list(job_artifacts(job, self.upload_root, self.output_root))
            distribute(provider, stage, job, paths, self.store, persist)
        except Exception as exc:
            stage.update(status="failed", error=str(storage_error(exc)), finished_at=now())
            persist()
        return True

    def add_operation(self, action, scope, settings):
        with self.lock:
            if any(run["status"] in {"queued", "running"} for run in self.store.all("operation").values()):
                return None
            snapshot = {**settings, "r2": {**settings["r2"], "endpoint_fingerprint": endpoint_fingerprint()}}
            run = {"id": secrets.token_hex(16), "action": action, "scope": scope, "settings": snapshot,
                   "status": "queued", "created_at": now()}
            self.store.put("operation", run["id"], run)
            self.wake.set()
            self.prune_operations()
            return run

    def prune_operations(self):
        finished = [run for run in self.store.all("operation").values() if run["status"] not in {"queued", "running"}]
        for run in sorted(finished, key=lambda run: run["created_at"], reverse=True)[10:]:
            self.store.delete("operation", run["id"])
            self.store.delete("report", run["id"])

    def schedule(self):
        settings = self.settings()
        hours = settings["operations"]["reconcile_hours"]
        if not hours or time.monotonic() < self.next_schedule:
            return
        self.next_schedule = time.monotonic() + 60
        last = self.store.get("settings", "last_reconciliation")
        if last and datetime.fromisoformat(last) + timedelta(hours=hours) > datetime.now(timezone.utc):
            return
        if self.add_operation("sync", "", settings):
            self.store.put("settings", "last_reconciliation", now())

    def run_next_operation(self):
        pending = [run for run in self.store.all("operation").values() if run["status"] == "queued"]
        if not pending:
            return False
        run = min(pending, key=lambda run: run["created_at"])
        settings = run["settings"]
        operation = settings["operations"]

        def save(**data):
            run.update(data)
            self.store.put("operation", run["id"], run)

        def save_report(report):
            summary = {key: value for key, value in report.items() if key != "files"}
            summary["outcomes"] = dict(Counter(row["status"] for row in report["files"]))
            self.store.put("report", run["id"], {**summary, "files": report["files"]})

        self.store.delete("report", run["id"])
        save(status="running", message="Checking storage inventory", error=None, started_at=now())
        try:
            current = self.settings()
            if not current["r2"]["enabled"] or run["action"] != "manifest" and not current["drive"]["enabled"]:
                raise StorageError("Enable the required storage providers before running this operation.")
            if run["action"] == "manifest" and not current["operations"]["manifest"]:
                raise StorageError("Enable manifest generation before running this operation.")
            r2_settings = settings["r2"]
            with closing(make_provider("r2", r2_settings, self.store)) as r2:
                def manifest():
                    return retry(lambda: generate_manifest(
                        r2, path_parts(r2_settings["prefix"]), operation["manifest_key"],
                    ), r2_settings["attempts"])

                if run["action"] == "manifest":
                    save(status="completed", message=f"Manifest {manifest()}")
                    return True
                with closing(GoogleDrive(settings["drive"], self.store, readonly=True)) as drive:
                    report = reconcile(
                        drive, r2, r2_settings, operation, run["scope"], run["action"] == "dry_run",
                        self.scratch, save_report,
                    )
                issues = any(row["status"] in ISSUES for row in report["files"])
                if run["action"] == "sync" and not issues and operation["manifest"] and current["operations"]["manifest"]:
                    save(message="Updating the media manifest")
                    try:
                        save(manifest=manifest())
                    except Exception as exc:
                        save(status="partial", message="Reconciliation finished. Manifest generation failed.",
                             error=str(storage_error(exc)))
                        return True
                save(status="partial" if issues else "completed",
                     message="Archive check finished" if run["action"] == "dry_run" else "Reconciliation finished")
        except Exception as exc:
            save(status="failed", error=str(storage_error(exc)))
        finally:
            save(finished_at=now())
        return True

    def cleanup(self):
        settings = self.settings()
        days = settings["operations"]["retention_days"]
        if days == 0:
            return
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        with self.lock:
            candidates = list(self.jobs.values())
        for job in candidates:
            with self.lock:
                if self.local_readers.get(job["job_id"]) or not cleanup_ready(job, settings, cutoff):
                    continue
                # Validate both paths before deleting either one.
                try:
                    roots = [managed_directory(root, job["job_id"]) for root in (self.upload_root, self.output_root)]
                    if not job.get("local_cleanup_started"):
                        job["local_cleanup_started"] = now()
                        self.save_job(job)
                    for directory in roots:
                        if directory.is_dir():
                            shutil.rmtree(directory)
                except (OSError, ValueError):
                    job.update(retention_error="Local cleanup could not finish. Check the managed storage mounts.")
                else:
                    job.pop("retention_error", None)
                    job.pop("local_cleanup_started", None)
                    job["local_files_removed"] = now()
                job["updated_at"] = now()
                self.save_job(job)


def cleanup_ready(job, settings, cutoff):
    if job["status"] != "completed" or not job.get("processing_completed_at") or job.get("local_files_removed"):
        return False
    if job.get("distribution_blocked") or job.get("local_content_modified"):
        return False
    stages = job.get("distribution", {})
    if any(settings[name]["enabled"] and name not in stages for name in PROVIDERS):
        return False
    if any(stage["status"] not in SUCCESS or any(
        not file.get("verified") for file in stage["files"].values()
    ) for stage in stages.values()):
        return False
    completed = max([job["processing_completed_at"], *(stage["finished_at"] for stage in stages.values())])
    return datetime.fromisoformat(completed) <= cutoff


def local_files_unavailable(job):
    return bool(job.get("local_cleanup_started") or job.get("local_files_removed"))


def active_distribution(job):
    return any(stage["status"] in ACTIVE for stage in job.get("distribution", {}).values())


def register_storage(app, get_worker, authenticated):
    def worker():
        if not authenticated():
            abort(403, "Configure AUTH_USERNAME and AUTH_PASSWORD to use storage integrations.")
        service = get_worker()
        if service is None:
            abort(503, "The storage worker is unavailable.")
        if request.method == "POST":
            expected = session.get("storage_csrf")
            received = request.headers.get("X-Storage-CSRF", "")
            if not expected or not compare_digest(expected, received):
                abort(403)
        return service

    @blueprint.get("/storage")
    @login_required
    def storage_page():
        if not authenticated():
            return render_template("storage.html", active_page="storage", unavailable=True)
        service = worker()
        return render_template("storage.html", active_page="storage", settings=service.settings(),
                               credentials=credentials_present(), providers=PROVIDERS,
                               csrf=session.setdefault("storage_csrf", secrets.token_urlsafe(32)))

    @blueprint.get("/storage/jobs/<job_id>")
    @login_required
    def storage_job(job_id):
        service = worker()
        with service.lock:
            job = service.jobs.get(job_id)
            if not job:
                abort(404)
            return render_template("distribution_job.html", active_page="storage", job=job,
                                   providers=PROVIDERS, settings=service.settings(), active=active_distribution(job),
                                   csrf=session.setdefault("storage_csrf", secrets.token_urlsafe(32)))

    @blueprint.post("/api/storage/settings")
    @blueprint.post("/api/storage/settings/<group>")
    @login_required
    def storage_settings(group=None):
        service = worker()
        if group is not None and group not in DEFAULTS:
            abort(404)
        data = request.get_json()
        with service.lock:
            if group is not None:
                data = {**service.settings(), group: data}
            try:
                settings = validate_settings(data)
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            service.store.put("settings", "storage", settings)
            service.next_schedule = 0
        service.wake.set()
        return jsonify(message="Storage settings saved." if group is None else "Settings saved.")

    @blueprint.post("/api/storage/test/<provider>")
    @login_required
    def test_storage(provider):
        service = worker()
        if provider not in PROVIDERS:
            abort(404)
        settings = service.settings()[provider]
        try:
            with closing(make_provider(provider, settings, service.store)) as client:
                return jsonify(client.test() if provider == "drive" else client.test(
                    inventory_prefix(path_parts(settings["prefix"]))
                ))
        except Exception as exc:
            return jsonify(error=str(storage_error(exc))), 400

    @blueprint.post("/api/storage/jobs/<job_id>")
    @login_required
    def distribute_job(job_id):
        service = worker()
        data = request.get_json()
        if not isinstance(data, dict):
            abort(400)
        provider = data.get("provider")
        if not isinstance(provider, str) or provider not in PROVIDERS:
            abort(400)
        with service.lock:
            job = service.jobs.get(job_id)
            if not job:
                abort(404)
            if job["status"] != "completed" or local_files_unavailable(job) or active_distribution(job):
                return jsonify(error="Wait for processing and uploads, and check that local files are available."), 409
            settings = service.settings()
            stage = job.get("distribution", {}).get(provider, {})
            if not settings[provider]["enabled"] or stage.get("status") in SUCCESS:
                return jsonify(error="The provider is disabled or has already completed this job."), 409
            if job.get("distribution_blocked"):
                return jsonify(error=job["distribution_blocked"]), 409
            try:
                raw_date = data.get("sermon_date", "")
                if not isinstance(raw_date, str):
                    raise ValueError("Enter a valid sermon recording date.")
                recorded = sermon_date(raw_date, job["filename"])
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            if recorded != job.get("sermon_date") and any(
                file.get("attempts") for result in job.get("distribution", {}).values() for file in result["files"].values()
            ):
                return jsonify(error="The date is locked after an upload attempt, which may have committed remotely."), 409
            job["sermon_date"] = recorded
            service.queue_provider(job, provider, settings)
            service.save_job(job)
        return jsonify(message="Distribution queued."), 202

    @blueprint.get("/api/storage/operations")
    @login_required
    def storage_operations():
        service = worker()
        runs = sorted(service.store.all("operation").values(), key=lambda run: run["created_at"], reverse=True)
        return jsonify(runs=[{k: v for k, v in run.items() if k not in {"settings", "report"}} for run in runs])

    @blueprint.get("/api/storage/operations/<run_id>")
    @login_required
    def storage_operation(run_id):
        service = worker()
        run = service.store.get("operation", run_id)
        if not run:
            abort(404)
        start = max(0, request.args.get("start", 0, type=int))
        report = service.store.get("report", run_id)
        if report:
            rows = report["files"]
            run["report"] = {**report, "files": rows[start:start + 100], "total_rows": len(rows)}
        return jsonify({k: v for k, v in run.items() if k != "settings"})

    @blueprint.post("/api/storage/operations")
    @login_required
    def add_storage_operation():
        service = worker()
        data = request.get_json()
        if not isinstance(data, dict):
            abort(400)
        action, scope = data.get("action"), data.get("scope", "")
        if not isinstance(action, str) or action not in RUN_TYPES:
            abort(400)
        try:
            scope_parts(scope)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        settings = service.settings()
        if not settings["r2"]["enabled"] or (
            action == "manifest" and not settings["operations"]["manifest"]
            or action != "manifest" and not settings["drive"]["enabled"]
        ):
            return jsonify(error="Enable the required storage providers and options first."), 409
        run = service.add_operation(action, scope, settings)
        if not run:
            return jsonify(error="An archive or manifest operation is already running."), 409
        return jsonify(id=run["id"]), 202

    app.register_blueprint(blueprint)
