import json
import math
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
        state = patch.multiple(webapp, jobs=self.jobs, distribution_worker=self.worker, chunked_uploads={},
                               config=SimpleNamespace(language="en"))
        state.start()
        self.addCleanup(state.stop)
        config = patch.dict(webapp.app.config, {
            "TESTING": True, "UPLOAD_FOLDER": self.worker.upload_root, "OUTPUT_FOLDER": self.worker.output_root,
        })
        config.start()
        self.addCleanup(config.stop)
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

    def test_standalone_wav_upload_downloads_and_legacy_restore(self):
        with patch.object(webapp, "transcribe_file", side_effect=self.fake_transcribe) as transcribe:
            response = self.upload()
            self.assertEqual(response.status_code, 200)
            job_id = response.json["job_id"]
            job = self.wait_for_processing(job_id)
        transcribe.assert_called_once()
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
            "2026-12-06_sermon_timestamps.txt", "2026-12-06_sermon.txt",
            "2026-12-06_sermon.json", "2026-12-06_sermon_summary.txt",
        })
        self.assertEqual(set(job["distribution"]["r2"]["files"]), {
            "2026-12-06_sermon.m4a", "2026-12-06_sermon_summary.txt",
        })
        key = clients["r2"].upload.call_args.args[0]
        self.assertTrue(key.startswith("sermons/2026/12/"))
        self.assertEqual(self.client.get(f"/storage/jobs/{job_id}").status_code, 200)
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
