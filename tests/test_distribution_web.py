import json
import math
import os
import runpy
import shutil
import struct
import time
import unittest
import wave
from contextlib import nullcontext
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

from sermon_transcribe import settings as ai_settings
from sermon_transcribe.job_store import JobStore
from sermon_transcribe.storage_config import DEFAULTS

try:
    from sermon_transcribe import webapp
except ModuleNotFoundError as error:
    if error.name not in {"flask", "flask_socketio", "flask_login", "ctranslate2", "faster_whisper"}:
        raise
    webapp = None


@unittest.skipIf(webapp is None, "Web and Whisper dependencies are required")
class WebDistributionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs = {}
        self.worker = webapp.DistributionWorker(JobStore(self.root / "config"), self.jobs, webapp.jobs_lock,
                                                self.root / "uploads", self.root / "output", True)
        for path in (self.worker.upload_root, self.worker.output_root):
            path.mkdir()
        model_config = webapp.build_config(
            model="base", device="cpu", compute_type=None, beam_size=5, language="en",
            task="transcribe", vad_filter=True, cache_dir=self.root, hf_token=None,
        )
        state = patch.multiple(webapp, jobs=self.jobs, distribution_worker=self.worker, chunked_uploads={},
                               config=model_config)
        state.start()
        self.addCleanup(state.stop)
        config = patch.dict(webapp.app.config, {
            "TESTING": True, "UPLOAD_FOLDER": self.worker.upload_root, "OUTPUT_FOLDER": self.worker.output_root,
        })
        config.start()
        self.addCleanup(config.stop)
        keys = patch.object(ai_settings, "_config_path", self.root / "config" / "api_keys.json")
        keys.start()
        self.addCleanup(keys.stop)
        users = patch.dict(webapp.users, {"tester": "irrelevant"})
        users.start()
        self.addCleanup(users.stop)
        self.client = webapp.app.test_client()
        with self.client.session_transaction() as session:
            session["_user_id"] = "tester"
            session["_fresh"] = True
            session["storage_csrf"] = "session-token"
        self.headers = {"X-Storage-CSRF": "session-token"}

    def wait_for_processing(self, job_id):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with webapp.jobs_lock:
                job = self.jobs[job_id]
                if job["status"] in {"completed", "failed", "cancelled"}:
                    self.assertEqual(job["status"], "completed", job["message"])
                    return job
            time.sleep(.02)
        self.fail("The processing thread did not complete")

    @staticmethod
    def fake_transcribe(source_path, output_dir, raw_suffix, **unused):
        output_dir.mkdir(parents=True, exist_ok=True)
        text = output_dir / (source_path.stem + raw_suffix + ".txt")
        segments = output_dir / (source_path.stem + ".json")
        text.write_text("A complete sermon transcript.", encoding="utf-8")
        segments.write_text(json.dumps({"segments": []}), encoding="utf-8")
        return SimpleNamespace(text_path=text, json_path=segments, audio_path=source_path)

    @staticmethod
    def recording():
        data = BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"".join(struct.pack("<h", int(5500 * math.sin(2 * math.pi * 440 * frame / 16000)))
                                     for frame in range(16000)))
        return data.getvalue()

    def upload(self, **options):
        return self.client.post("/upload", data={
            "audio": (BytesIO(self.recording()), "2026-12-06 sermon.wav"), **options,
        })

    def test_startup_rejects_partial_authentication(self):
        for username, password in (("tester", ""), ("", "test-password")):
            with self.subTest(username_configured=bool(username)), patch.dict(webapp.os.environ, {
                "AUTH_USERNAME": username, "AUTH_PASSWORD": password,
            }):
                with self.assertRaisesRegex(RuntimeError, "Set both AUTH_USERNAME and AUTH_PASSWORD"):
                    runpy.run_path(webapp.__file__)

    def test_transcript_upload_rejects_oversized_file_and_request(self):
        limit = webapp.MAX_TRANSCRIPT_UPLOAD_BYTES
        request_limit = limit + webapp.TRANSCRIPT_FORM_OVERHEAD_BYTES
        for reason, data in (
            ("file", {"transcript": (BytesIO(b"x" * (limit + 1)), "2026-12-06 sermon.txt")}),
            ("request", {
                "transcript": (BytesIO(b"short transcript"), "2026-12-06 sermon.txt"),
                "extra": (BytesIO(b"x" * request_limit), "extra.txt"),
            }),
        ):
            with self.subTest(reason=reason):
                result = self.client.post("/upload-transcript", data=data)
                self.assertEqual(result.status_code, 413)
                self.assertIn("8 MiB", result.json["error"])
                self.assertFalse(self.jobs)
                self.assertEqual(list(self.worker.output_root.iterdir()), [])

    def test_transcript_upload_accepts_file_at_limit(self):
        limit = webapp.MAX_TRANSCRIPT_UPLOAD_BYTES
        result = self.client.post("/upload-transcript", data={
            "transcript": (BytesIO(b"x" * limit), "2026-12-06 sermon.txt"),
        })
        self.assertEqual(result.status_code, 200)
        job = self.jobs[result.json["job_id"]]
        self.assertEqual(job["size_bytes"], limit)
        self.assertEqual(job["status"], "completed")

    def test_standalone_wav_upload_downloads_and_legacy_restore(self):
        with patch.object(webapp, "transcribe_file", side_effect=self.fake_transcribe) as transcribe:
            response = self.upload()
            self.assertEqual(response.status_code, 200)
            job_id = response.json["job_id"]
            job = self.wait_for_processing(job_id)
        transcribe.assert_called_once()
        self.assertEqual(transcribe.call_args.kwargs["config"].language, "en")
        self.assertFalse(job.get("distribution"))
        self.assertEqual(job["sermon_date"], "2026-12-06")
        with self.client.get(f"/download/{job_id}/text") as result:
            self.assertEqual(result.data, b"A complete sermon transcript.")
        with self.client.get(f"/download/{job_id}/all") as result:
            with ZipFile(BytesIO(result.data)) as archive:
                self.assertCountEqual(archive.namelist(), ["2026-12-06_sermon.txt", "2026-12-06_sermon.json"])
        with self.client.get(f"/download/selected?job_id={job_id}") as result:
            self.assertEqual(result.status_code, 200)
        self.assertNotIn("text_path", self.client.get(f"/status/{job_id}").json)
        self.jobs.clear()
        self.worker.recover()
        self.assertEqual(self.jobs[job_id]["status"], "completed")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for the audio conversion smoke test")
    def test_automatic_wav_to_both_providers_after_successful_processing(self):
        settings = deepcopy(DEFAULTS)
        settings["drive"].update(enabled=True, automatic=True)
        settings["r2"].update(enabled=True, automatic=True)
        self.worker.store.put("settings", "storage", settings)
        ai_client = Mock()
        ai_client.report.side_effect = nullcontext
        summary = "Summary\n\nA sermon overview.\n\nBible references\n\nNone"
        with patch.object(webapp, "transcribe_file", side_effect=self.fake_transcribe) as transcribe, \
                patch.object(webapp, "get_active_provider", return_value={"provider": "mock"}), \
                patch.object(webapp, "job_ai_client", return_value=ai_client), \
                patch.object(webapp, "clean_transcript", return_value="Cleaned sermon transcript."), \
                patch.object(webapp, "summarize_transcript", return_value=summary):
            response = self.upload(cleanup="true", convert_m4a="true", convert_flac="true")
            job_id = response.json["job_id"]
            job = self.wait_for_processing(job_id)
        transcribe.assert_called_once()
        self.assertEqual(job["processing_stages"]["validation"], "completed")
        self.assertFalse(job.get("distribution_blocked"))
        self.assertEqual(set(job["distribution"]), {"r2", "drive"})
        clients = {}
        for name in ("drive", "r2"):
            provider = clients[name] = Mock()
            provider.upload.return_value = {"status": "uploaded", "verified": True}
        with patch("sermon_transcribe.distribution.make_provider", side_effect=lambda name, *_: clients[name]):
            self.worker.run_next_job()
            self.worker.run_next_job()
        self.assertEqual(set(job["distribution"]["drive"]["files"]), {
            "2026-12-06_sermon.wav", "2026-12-06_sermon.m4a", "2026-12-06_sermon.flac",
            "2026-12-06_sermon.txt",
            "2026-12-06_sermon.json", "2026-12-06_sermon_summary.txt",
        })
        self.assertEqual(set(job["distribution"]["r2"]["files"]), {
            "2026-12-06_sermon.m4a", "2026-12-06_sermon_summary.txt",
        })
        key = clients["r2"].upload.call_args.args[0]
        self.assertTrue(key.startswith("sermons/2026/12/"))
        self.assertEqual(self.client.get(f"/storage/jobs/{job_id}", follow_redirects=True).status_code, 200)
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_storage_settings_auth_csrf_and_secret_redaction(self):
        self.assertEqual(webapp.app.test_client().get("/storage").status_code, 302)
        with patch.dict(webapp.os.environ, {
            "SERMON_R2_ENDPOINT": "https://storage.example.invalid",
            "SERMON_R2_ACCESS_KEY_ID": "testing-key",
            "SERMON_R2_SECRET_ACCESS_KEY": "secret-marker",
        }):
            settings = deepcopy(DEFAULTS)
            settings["r2"].update(enabled=True, bucket="sermons-test")
            api = "/api/storage/settings"
            self.assertEqual(self.client.post(api, json=settings).status_code, 403)
            self.assertEqual(self.client.post(api, json=settings, headers=self.headers).status_code, 200)
            result = self.client.get("/storage")
            self.assertEqual(result.status_code, 200)
            self.assertIn(b"Credential configuration detected", result.data)
            self.assertNotIn(b"secret-marker", result.data)
            self.assertNotIn(b"storage.example.invalid", result.data)
            leaked = deepcopy(settings)
            leaked["r2"]["secret"] = "should-not-be-accepted"
            self.assertEqual(self.client.post(api, json=leaked, headers=self.headers).status_code, 400)

    def test_storage_cards_save_independently_and_test_saved_values(self):
        api = "/api/storage/settings/"
        drive = {**DEFAULTS["drive"], "enabled": True, "shared_drive": "shared", "parent": "parent"}
        r2 = {**DEFAULTS["r2"], "enabled": True, "bucket": "sermons-test", "region": "auto", "prefix": "media"}
        operations = {**DEFAULTS["operations"], "retention_days": 30}
        with patch.dict(webapp.os.environ, {"SERMON_R2_ENDPOINT": "https://storage.example.invalid"}):
            self.assertEqual(self.client.post(api + "drive", json=drive, headers=self.headers).status_code, 200)
            self.assertEqual(self.client.post(api + "r2", json={**r2, "region": "WEUR"},
                                              headers=self.headers).status_code, 400)
            self.assertEqual(self.client.post(api + "r2", json=r2, headers=self.headers).status_code, 200)
            self.assertEqual(self.client.post(api + "operations", json=operations,
                                              headers=self.headers).status_code, 200)
        self.assertEqual(self.worker.settings(), {"drive": drive, "r2": r2, "operations": operations})
        with patch("sermon_transcribe.distribution_web.make_provider") as provider:
            provider.return_value.test.return_value = {"message": "Bucket list access confirmed."}
            result = self.client.post("/api/storage/test/r2", json={}, headers=self.headers)
        self.assertEqual(result.status_code, 200)
        provider.assert_called_once_with("r2", r2, self.worker.store)
        provider.return_value.test.assert_called_once_with("media/")
        page = self.client.get("/storage").data
        self.assertIn(b"Save Google Drive settings", page)
        self.assertIn(b"Save R2 settings", page)

    def test_intake_preview_and_delivery_review_use_configured_rules(self):
        settings = deepcopy(DEFAULTS)
        settings["drive"].update(enabled=True, automatic=True)
        settings["r2"].update(enabled=True, automatic=True)
        self.worker.store.put("settings", "storage", settings)
        filename = "2026-11-29_Matthew-15v21-28_ED.WAV"
        with patch.object(webapp, "get_active_provider", return_value={"provider": "mock"}):
            preview = self.client.post("/api/intake/preview", json={
                "mode": "audio", "files": [{"name": filename}],
                "options": {"cleanup": True, "convert_m4a": True, "convert_flac": True},
            })
        self.assertEqual(preview.status_code, 200)
        recording = preview.json["recordings"][0]
        self.assertCountEqual(recording["outputs"], ["Transcript", "Timestamps", "M4A", "FLAC", "Summary"])
        self.assertEqual(recording["destinations"]["r2"]["files"], ["M4A", "Summary"])
        self.assertTrue(recording["destinations"]["r2"]["example"].startswith("sermons/2026/11/"))
        directory = self.worker.output_root / "partial"
        directory.mkdir()
        summary_path = directory / "sermon_summary.txt"
        summary_path.write_text("Summary:\n\nStored summary.\n\nMain Points:\n\n1. A stored point.\n\nBible references:\n\nMatthew 15.", encoding="utf-8")
        self.jobs["partial"] = {
            "job_id": "partial", "filename": filename, "status": "completed", "summary_path": str(summary_path),
            "distribution": {"drive": {"status": "partial", "total_files": 2, "files": {
                "transcript.txt": {"status": "conflict", "path": "11/transcript.txt", "attempts": 1},
                "recording.wav": {"status": "skipped", "verified": True},
            }}},
        }
        job = self.client.get("/jobs").json["jobs"][0]
        self.assertEqual((job["title"], job["speaker"], job["recorded"]), ("Matthew 15:21–28", "ED", "2026-11-29"))
        self.assertEqual(job["processing_label"], "Processing complete")
        self.assertTrue(job["needs_attention"])
        self.assertEqual(job["affected_provider"], "drive")
        detail = self.client.get("/sermons/partial?tab=delivery&provider=drive").get_data(as_text=True)
        self.assertIn("1 file needs review", detail)
        self.assertIn("Retry Google Drive", detail)
        self.assertIn("Already present · verified", detail)
        self.assertLess(detail.index("transcript.txt"), detail.index("recording.wav"))
        with patch.object(webapp, "get_active_provider") as provider:
            overview = self.client.get("/sermons/partial").get_data(as_text=True)
            provider.assert_not_called()
        self.assertIn("Stored summary.", overview)
        self.assertIn("A stored point.", overview)

    def test_legacy_sermon_appears_without_delivery_history_and_downloads(self):
        directory = self.worker.output_root / "legacy"
        directory.mkdir()
        (directory / "2025-12-25_Christmas-Service.txt").write_text("Stored transcript.", encoding="utf-8")
        settings = deepcopy(DEFAULTS)
        settings["drive"]["enabled"] = True
        self.worker.store.put("settings", "storage", settings)
        webapp.load_existing_jobs()
        job = self.client.get("/jobs").json["jobs"][0]
        self.assertEqual(job["title"], "Christmas Service")
        self.assertEqual(job["delivery"]["drive"]["status"], "unrecorded")
        self.assertIn(b"Download ZIP", self.client.get("/sermons/legacy?tab=files").data)
        with self.client.get("/download/legacy/all") as downloaded:
            with ZipFile(BytesIO(downloaded.data)) as archive:
                self.assertEqual(archive.namelist(), ["2025-12-25_Christmas-Service.txt"])

    def test_folder_batch_keeps_recording_dates_and_order(self):
        stage = self.root / "folder"
        stage.mkdir()
        names = ["2026-01-04_First-Service", "2026-01-11_Second-Service"]
        for name in names:
            (stage / (name + ".wav")).write_bytes(self.recording())
        with patch.dict(webapp.app.config, {"SERMON_FOLDER_ROOT": str(stage)}), \
                patch.object(webapp, "transcribe_file", side_effect=self.fake_transcribe) as transcribe:
            response = self.client.post("/api/folder-jobs", json={
                "folder": "", "action": "transcriptions", "cleanup": False, "sermons": names,
                "dates": {names[0]: "2026-01-03", names[1]: "2026-01-10"},
            })
            self.assertEqual(response.status_code, 202)
            for job in response.json["jobs"]:
                self.wait_for_processing(job["job_id"])
        self.assertEqual([job["recorded"] for job in response.json["jobs"]], ["2026-01-03", "2026-01-10"])
        self.assertEqual([call.kwargs["source_path"].stem for call in transcribe.call_args_list], names)

    def test_delete_removes_local_job_and_blocks_while_delivery_is_pending(self):
        directory = self.worker.output_root / "remove"
        directory.mkdir()
        (directory / "sermon.txt").write_text("Local transcript.", encoding="utf-8")
        job = {"job_id": "remove", "status": "completed", "filename": "sermon.wav",
               "distribution": {"drive": {"status": "pending"}}}
        self.jobs["remove"] = job
        self.worker.save_job(job)
        blocked = self.client.delete("/job/remove?delete_files=true")
        self.assertEqual(blocked.status_code, 409)
        self.assertIn("delivery to finish", blocked.json["error"])
        self.assertTrue(directory.exists())
        self.assertIsNotNone(self.worker.store.get("job", "remove"))

        job["distribution"]["drive"]["status"] = "completed"
        deleted = self.client.delete("/job/remove")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json["removed_job_ids"], ["remove"])
        self.assertNotIn("remove", self.jobs)
        self.assertIsNone(self.worker.store.get("job", "remove"))
        self.assertFalse(directory.exists())

    def test_archive_actions_are_serialised_and_recover_after_restart(self):
        settings = deepcopy(DEFAULTS)
        settings["drive"]["enabled"] = True
        settings["r2"]["enabled"] = True
        self.worker.store.put("settings", "storage", settings)
        api = "/api/storage/operations"
        result = self.client.post(api, json={"action": "dry_run", "scope": "2026/12"}, headers=self.headers)
        self.assertEqual(result.status_code, 202)
        run_url = api + "/" + result.json["id"]
        self.assertEqual(self.client.post(api, json={"action": "sync"}, headers=self.headers).status_code, 409)
        self.assertEqual(self.client.post(api, json={"action": "sync", "scope": "../escape"}, headers=self.headers).status_code, 400)
        run = self.worker.store.get("operation", result.json["id"])
        run["status"] = "running"
        self.worker.store.put("operation", run["id"], run)
        self.worker.recover()
        self.assertEqual(self.client.get(run_url).json["status"], "queued")
        with patch("sermon_transcribe.distribution_web.GoogleDrive") as drive, \
                patch("sermon_transcribe.distribution_web.make_provider") as provider:
            drive_client = drive.return_value
            drive_client.root.return_value = {"id": "root"}
            drive_client.lookup.side_effect = [{"mimeType": "application/vnd.google-apps.folder", "id": "year"},
                                             {"mimeType": "application/vnd.google-apps.folder", "id": "month"}]
            drive_client.children.return_value = iter([])
            provider.return_value.inventory.return_value = iter([])
            self.assertTrue(self.worker.run_next_operation())
            self.assertTrue(drive.call_args.kwargs["readonly"])
            drive_client.download.assert_not_called()
            provider.return_value.upload.assert_not_called()
        finished = self.client.get(run_url).json
        self.assertEqual(finished["status"], "completed")
        self.assertEqual(finished["report"]["missing"], 0)
        self.assertNotIn("settings", finished)

    def test_chunk_upload_rejects_invalid_names_and_replay(self):
        for filename in ("../escape.wav", "subdir/escape.wav"):
            response = self.client.post("/upload", data={"audio": (BytesIO(b"wav"), filename)})
            self.assertEqual(response.status_code, 400)
        request_data = {"upload_id": "upload_test", "filename": "../escape.wav", "chunk_index": 0, "total_chunks": 1}
        self.assertEqual(self.client.post("/upload/chunk", data={
            **request_data, "chunk": (BytesIO(b"partial"), "safe.wav"),
        }).status_code, 400)
        with patch.object(webapp, "transcribe_file", side_effect=self.fake_transcribe):
            self.assertEqual(self.client.post("/upload/chunk", data={
                **request_data, "filename": "safe.wav", "chunk": (BytesIO(self.recording()), "safe.wav"),
            }).status_code, 200)
            body = {"upload_id": "upload_test", "sermon_date": "2026-12-06"}
            self.assertEqual(self.client.post("/upload/start", json=body).status_code, 200)
            self.assertEqual(self.client.post("/upload/start", json=body).status_code, 404)
            job = self.wait_for_processing("upload_test")
            self.assertEqual(job["sermon_date"], "2026-12-06")

    def test_chunk_cleanup_removes_abandoned_uploads_and_preserves_active_ones(self):
        now = time.time()
        old = now - webapp.CHUNKED_UPLOAD_TIMEOUT - 10
        for upload_id, total in (("partial", 2), ("ready", 1), ("recent", 2), ("assembling", 2),
                                 ("restarted", 2), ("queued", 1)):
            result = self.client.post("/upload/chunk", data={
                "upload_id": upload_id, "filename": "sermon.wav", "chunk_index": 0, "total_chunks": total,
                "chunk": (BytesIO(b"wav"), "sermon.wav"),
            })
            self.assertEqual(result.status_code, 200)
            upload = webapp.chunked_uploads[upload_id]
            if upload_id != "recent":
                upload["last_activity"] = old
            if upload_id == "assembling":
                upload["assembling"] = True
        with patch.object(webapp, "process_transcription"):
            self.assertEqual(self.client.post("/upload/start", json={"upload_id": "queued"}).status_code, 200)
        queued_dir = self.worker.upload_root / "queued"
        os.utime(queued_dir / webapp.CHUNKED_UPLOAD_MARKER, (old, old))
        os.utime(queued_dir, (old, old))
        restarted_dir = self.worker.upload_root / "restarted"
        os.utime(restarted_dir / webapp.CHUNKED_UPLOAD_MARKER, (old, old))
        os.utime(restarted_dir, (old, old))
        webapp.chunked_uploads.pop("restarted")
        unrelated = self.worker.upload_root / "manual-recordings"
        unrelated.mkdir()
        os.utime(unrelated, (old, old))
        legacy_upload = self.worker.upload_root / "upload_1733610000000_legacy"
        legacy_upload.mkdir()
        (legacy_upload / "sermon.wav").write_bytes(b"wav")
        os.utime(legacy_upload, (old, old))

        webapp.prune_abandoned_uploads()
        self.assertEqual(set(webapp.chunked_uploads), {"recent", "assembling"})
        self.assertEqual({path.name for path in self.worker.upload_root.iterdir()},
                         {"recent", "assembling", "queued", "manual-recordings"})

    def test_auto_detect_reaches_whisper_through_upload_and_reprocessing(self):
        with patch.object(webapp, "transcribe_file", side_effect=self.fake_transcribe) as transcribe:
            direct = self.upload(language="auto")
            job_id = direct.json["job_id"]
            self.assertEqual(self.wait_for_processing(job_id)["language"], "auto")
            self.assertIsNone(transcribe.call_args.kwargs["config"].language)

            chunk = self.client.post("/upload/chunk", data={
                "upload_id": "auto_chunk", "filename": "sermon.wav", "chunk_index": 0, "total_chunks": 1,
                "chunk": (BytesIO(self.recording()), "sermon.wav"),
            })
            self.assertEqual(chunk.status_code, 200)
            queued = self.client.post("/upload/start", json={"upload_id": "auto_chunk", "language": "auto"})
            self.assertEqual(queued.status_code, 200)
            self.assertEqual(self.wait_for_processing("auto_chunk")["language"], "auto")
            self.assertIsNone(transcribe.call_args.kwargs["config"].language)

            for route, options in (
                ("/api/reprocess/", {"retranscribe": True}),
                ("/api/retranscribe/", {"language": None}),
            ):
                result = self.client.post(route + job_id, json=options)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(self.wait_for_processing(job_id)["language"], "auto")
                self.assertIsNone(transcribe.call_args.kwargs["config"].language)
            self.assertEqual(transcribe.call_count, 4)

    def test_stale_summary_is_hidden_in_detail_and_downloads_after_retranscription(self):
        with patch.object(webapp, "transcribe_file", side_effect=self.fake_transcribe):
            response = self.upload()
            job_id = response.json["job_id"]
            job = self.wait_for_processing(job_id)
            summary = Path(job["text_path"]).with_name("sermon_summary.txt")
            summary.write_text("Previously generated summary", encoding="utf-8")
            job.update(summary_path=str(summary), summary_url=f"/download/{job_id}/summary")
            with self.client.get(job["summary_url"]) as result:
                self.assertEqual(result.data, b"Previously generated summary")
            result = self.client.post(f"/api/reprocess/{job_id}", json={"retranscribe": True})
            self.assertEqual(result.status_code, 200)
            self.wait_for_processing(job_id)

        self.assertTrue(summary.exists())
        self.assertEqual(self.client.get(job["summary_url"]).status_code, 404)
        self.assertNotIn("summary_url", self.client.get(f"/status/{job_id}").json)
        self.assertIn(b"Reprocess the transcript to generate an updated summary",
                      self.client.get(f"/sermons/{job_id}").data)
        for endpoint in (f"/download/{job_id}/all", f"/download/selected?job_id={job_id}"):
            with self.client.get(endpoint) as result, ZipFile(BytesIO(result.data)) as archive:
                self.assertEqual(result.status_code, 200)
                self.assertFalse(any(name.endswith(summary.name) for name in archive.namelist()))

        client = Mock()
        client.report.side_effect = nullcontext
        with patch.object(webapp, "get_active_provider", return_value={"provider": "mock"}), \
                patch.object(webapp, "job_ai_client", return_value=client), \
                patch.object(webapp, "clean_transcript", return_value="Cleaned transcript."), \
                patch.object(webapp, "summarize_transcript", return_value="Updated summary."):
            response = self.client.post(f"/api/reprocess/{job_id}", json={"cleanup": True})
            self.assertEqual(response.status_code, 200)
            self.wait_for_processing(job_id)
        with self.client.get(job["summary_url"]) as result:
            self.assertEqual(result.data, b"Updated summary.\n")

        edit = self.client.post(f"/api/transcript/{job_id}", json={"content": "Edited transcript."})
        self.assertEqual(edit.status_code, 200)
        self.assertTrue(edit.json["summary_stale"])
        self.assertEqual(self.client.get(job["summary_url"]).status_code, 404)

    def test_worker_uses_saved_state_for_distribution_and_recovery(self):
        settings = deepcopy(DEFAULTS)
        settings["drive"].update(enabled=True, automatic=True, directory="{year}/{month}")
        self.worker.store.put("settings", "storage", settings)
        with patch.object(webapp, "transcribe_file", side_effect=self.fake_transcribe) as transcribe:
            response = self.client.post("/upload", data={"audio": (BytesIO(self.recording()), "undated.wav")})
            job = self.wait_for_processing(response.json["job_id"])
            original = job["job_id"]
            self.worker.run_next_job()
            self.assertIn("recording date", job["distribution"]["drive"]["error"])
            with patch("sermon_transcribe.distribution.make_provider") as provider:
                provider.return_value.upload.return_value = {"status": "uploaded", "verified": True}
                response = self.client.post(f"/api/storage/jobs/{original}", headers=self.headers,
                                            json={"provider": "drive", "sermon_date": "2026-12-06"})
                self.assertEqual(response.status_code, 202)
                self.worker.run_next_job()
                self.assertEqual(job["distribution"]["drive"]["status"], "completed")
                self.assertEqual(provider.return_value.upload.call_args.args[0][:2], ["2026", "12"])
            transcribe.assert_called_once()


if __name__ == "__main__":
    unittest.main()
