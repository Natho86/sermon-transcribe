import hashlib
import json
import os
import threading
import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sermon_transcribe.distribution import (
    distribute, generate_manifest, managed_directory, new_stage, reconcile, retry, walk_drive,
)
from sermon_transcribe.job_store import JobStore
from sermon_transcribe.storage_config import DEFAULTS, directory_parts, matches, object_key, sermon_date, validate_settings
from sermon_transcribe.storage_providers import (
    Artifact, DestinationConflict, FOLDER, GoogleDrive, ObjectStorage, StorageError, storage_error,
)

try:
    from sermon_transcribe.distribution_web import DistributionWorker, cleanup_ready
except ModuleNotFoundError as error:
    if error.name not in {"flask", "flask_login"}:
        raise
    DistributionWorker = None


class APIError(Exception):
    def __init__(self, status, message="secret-key and signed URL"):
        super().__init__(message)
        self.response = {"ResponseMetadata": {"HTTPStatusCode": status}}


def response(value):
    return Mock(execute=Mock(return_value=value))


def remote(data, *, name="sermon.m4a", file_id="f", parents=None):
    return {"id": file_id, "name": name, "mimeType": "audio/mp4", "parents": parents or ["parent"],
            "driveId": "shared", "size": str(len(data)), "md5Checksum": hashlib.md5(data).hexdigest(),
            "sha256Checksum": hashlib.sha256(data).hexdigest()}


class MemoryS3:
    def __init__(self):
        self.objects = {}
        self.lock = threading.Lock()
        self.parts = {}
        self.part_sizes = []
        self.write_count = 0

    def close(self):
        pass

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise APIError(404)
        return self.objects[Key][1]

    def put_object(self, Key, Body, Metadata, **args):
        if not isinstance(Body, bytes):
            Body = Body.read()
        with self.lock:
            if args.get("IfNoneMatch") == "*" and Key in self.objects:
                raise APIError(412)
            if "IfMatch" in args and self.head_object("", Key)["ETag"] != args["IfMatch"]:
                raise APIError(412)
            self.objects[Key] = (Body, {"ContentLength": len(Body), "Metadata": Metadata,
                                       "ETag": '"' + hashlib.md5(Body).hexdigest() + '"'})
            self.write_count += 1

    def get_object(self, Bucket, Key, IfMatch):
        from io import BytesIO
        return {"Body": BytesIO(self.objects[Key][0])}

    def create_multipart_upload(self, **args):
        self.multipart_args = args
        return {"UploadId": "parts"}

    def upload_part(self, PartNumber, Body, ContentMD5, **args):
        import base64
        assert base64.b64decode(ContentMD5) == hashlib.md5(Body).digest()
        self.parts[PartNumber] = Body
        self.part_sizes.append(len(Body))
        return {"ETag": '"part"'}

    def complete_multipart_upload(self, **args):
        self.put_object(Body=b"".join(self.parts.values()), Metadata=self.multipart_args["Metadata"],
                        Key=args["Key"], IfNoneMatch=args["IfNoneMatch"])
        self.objects[args["Key"]][1]["ETag"] = '"multipart-3"'

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"

        def pages(Bucket, Prefix):
            for key, (body, _) in sorted(self.objects.items()):
                if key.startswith(Prefix):
                    yield {"Contents": [{"Key": key, "Size": len(body)}]}

        return SimpleNamespace(paginate=pages)


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = JobStore(self.root / "config")
        self.path = self.root / "sermon.M4A"
        self.path.write_bytes(b"sermon data sample")
        self.info = Artifact.read(self.path)
        self.settings = deepcopy(DEFAULTS)
        self.settings["drive"].update(shared_drive="shared", parent="parent", directory="")
        self.settings["r2"].update(bucket="demo", directory="")
        self.fake_s3 = MemoryS3()
        self.r2 = ObjectStorage(self.settings["r2"], client=self.fake_s3)

    def test_dates_selection_and_traversal(self):
        self.assertEqual(sermon_date(filename="2026-12-06 service.wav"), "2026-12-06")
        self.assertEqual(sermon_date(filename="20261206_service.wav"), "2026-12-06")
        self.assertEqual(sermon_date(filename="2026-12-06 vs 2026-12-07"), "")
        self.assertEqual(sermon_date(filename="unknown.wav"), "")
        self.assertEqual(directory_parts("{year}/{month}/", "2026-12-06"), ["2026", "12"])
        self.assertTrue(matches("RECORDING_SUMMARY.TXT", DEFAULTS["r2"]["patterns"]))
        self.assertFalse(matches("recording.txt", DEFAULTS["r2"]["patterns"]))
        for template in ("../../outside", "/leading", "{year.__class__}", "{year!r}"):
            with self.subTest(template=template), self.assertRaises(ValueError):
                directory_parts(template, "2026-12-06")
        with self.assertRaises(ValueError):
            directory_parts("{year}/{month}", "")
        with self.assertRaises(ValueError):
            sermon_date("2026-02-30")
        with self.assertRaises(ValueError):
            object_key("valid", "../unsafe.wav")
        with patch.dict(os.environ, {"SERMON_R2_ENDPOINT": "http://localhost"}):
            self.settings["r2"]["enabled"] = True
            with self.assertRaises(ValueError):
                validate_settings(self.settings)

    def test_drive_auth_uses_mounted_credentials_and_scopes(self):
        try:
            from google.oauth2.service_account import Credentials
        except ModuleNotFoundError:
            self.skipTest("Google Drive SDK is not installed")
        with patch.dict(os.environ, {"SERMON_DRIVE_CREDENTIALS_FILE": "/run/secrets/audio.json"}), \
                patch.object(Credentials, "from_service_account_file") as credentials, \
                patch("googleapiclient.discovery.build") as build:
            GoogleDrive(self.settings["drive"], self.store)
            self.assertEqual(credentials.call_args.args, ("/run/secrets/audio.json",))
            self.assertEqual(credentials.call_args.kwargs["scopes"], ["https://www.googleapis.com/auth/drive"])
            GoogleDrive(self.settings["drive"], self.store, readonly=True)
            self.assertEqual(credentials.call_args.kwargs["scopes"], ["https://www.googleapis.com/auth/drive.readonly"])
            self.assertEqual(build.call_args.args, ("drive", "v3"))

    def test_shared_drive_pagination_and_ambiguity(self):
        service = Mock()
        files = service.files.return_value
        files.list.side_effect = [response({"files": [{"id": "a"}], "nextPageToken": "next"}),
                                  response({"files": [{"id": "b"}]})]
        client = GoogleDrive(self.settings["drive"], self.store, service=service)
        with self.assertRaises(DestinationConflict):
            client.lookup("parent", "sermon's.wav")
        call = files.list.call_args.kwargs
        self.assertEqual((call["corpora"], call["driveId"], call["pageToken"]), ("drive", "shared", "next"))
        self.assertTrue(call["includeItemsFromAllDrives"] and call["supportsAllDrives"])
        self.assertIn("sermon\\'s.wav", call["q"])

    def test_shared_drive_missing_folder_and_lost_response_reuse_id(self):
        service = Mock()
        files = service.files.return_value
        folder = {"id": "generated", "parents": ["parent"], "name": "2026", "driveId": "shared", "mimeType": FOLDER}
        files.list.return_value = response({"files": []})
        files.get.side_effect = [response({"id": "parent", "driveId": "shared", "mimeType": FOLDER}), response(folder)]
        files.generateIds.return_value = response({"ids": ["generated"]})
        files.create.return_value.execute.side_effect = APIError(409)
        client = GoogleDrive(self.settings["drive"], self.store, service=service)
        self.assertEqual(client.folder(["2026"]), "generated")
        self.assertEqual(files.create.call_args.kwargs["body"]["id"], "generated")
        self.assertEqual(files.get.call_args.kwargs["fileId"], "generated")
        reopened = JobStore(self.root / "config")
        self.assertEqual(reopened.get("drive_ids", "shared/parent/2026"), {"id": "generated"})
        files.generateIds.assert_called_once()

    def test_drive_delivery_retry_replaces_trashed_or_confirmed_missing_reservation(self):
        try:
            import googleapiclient.http
        except ModuleNotFoundError:
            self.skipTest("Google Drive SDK is not installed")
        name = self.path.name
        root = {"id": "parent", "driveId": "shared", "mimeType": FOLDER}
        month = {"id": "month", "name": "12", "driveId": "shared", "parents": ["parent"], "mimeType": FOLDER}
        item = remote(self.path.read_bytes(), name=name, file_id="new", parents=["month"])
        key = f"shared/month/{name}"
        for deleted in ("trashed", "permanent"):
            with self.subTest(deleted=deleted):
                service = Mock()
                files = service.files.return_value
                previous = (response({**item, "id": "old", "trashed": True}) if deleted == "trashed" else
                            Mock(execute=Mock(side_effect=APIError(404))))
                files.get.side_effect = [response(root), previous, response(item)]
                files.list.side_effect = [response({"files": records}) for records in ([month], [], [], [item])]
                files.create.return_value.next_chunk.side_effect = [APIError(409), (None, item)]
                files.generateIds.return_value = response({"ids": ["new"]})
                self.store.put("drive_ids", key, "old" if deleted == "trashed" else {"id": "old"})
                settings = {**self.settings["drive"], "directory": "{month}"}
                stage = new_stage(settings, self.settings["operations"])
                stage["files"][name] = {"status": "conflict", "attempts": 1}
                drive = GoogleDrive(settings, self.store, service=service)
                with patch("sermon_transcribe.distribution.make_provider", return_value=drive):
                    distribute("drive", stage, {"sermon_date": "2026-12-06"}, [self.path], self.store, lambda: None)

                self.assertEqual(stage["status"], "completed", stage)
                self.assertEqual(stage["files"][name]["remote_id"], "new")
                self.assertTrue(stage["files"][name]["verified"])
                self.assertEqual(stage["files"][name]["attempts"], 2)
                self.assertEqual([call.kwargs["body"]["id"] for call in files.create.call_args_list], ["old", "new"])
                self.assertEqual(self.store.get("drive_ids", key), {"id": "new"})

    def test_drive_pending_write_with_missing_id_keeps_reservation(self):
        service = Mock()
        files = service.files.return_value
        key = "shared/parent/12"
        self.store.put("drive_ids", key, "pending")
        files.create.return_value.execute.side_effect = APIError(409)
        files.get.return_value.execute.side_effect = APIError(404)
        drive = GoogleDrive(self.settings["drive"], self.store, service=service)
        with self.assertRaises(StorageError) as caught:
            drive.create("parent", "12", folder=True)
        self.assertTrue(caught.exception.retry)
        files.generateIds.assert_not_called()
        self.assertEqual(self.store.get("drive_ids", key), "pending")

    def test_drive_trashed_reservation_preserves_racing_live_destination(self):
        service = Mock()
        files = service.files.return_value
        key = "shared/parent/12"
        self.store.put("drive_ids", key, "old")
        files.create.return_value.execute.side_effect = APIError(409)
        files.get.return_value = response({"id": "old", "trashed": True})
        files.list.return_value = response({"files": [{"id": "live", "name": "12", "mimeType": FOLDER}]})
        drive = GoogleDrive(self.settings["drive"], self.store, service=service)
        with self.assertRaisesRegex(DestinationConflict, "occupies this destination"):
            drive.create("parent", "12", folder=True)
        files.generateIds.assert_not_called()
        files.create.assert_called_once()

    def test_drive_recovery_checks_previous_content_even_when_verification_is_disabled(self):
        try:
            import googleapiclient.http
        except ModuleNotFoundError:
            self.skipTest("Google Drive SDK is not installed")
        service = Mock()
        files = service.files.return_value
        name = self.path.name
        self.store.put("drive_ids", f"shared/parent/{name}", "old")
        root = {"id": "parent", "driveId": "shared", "mimeType": FOLDER}
        previous = remote(b"previous sermon content", name=name, file_id="old")
        files.get.side_effect = [response(root), response(previous)]
        files.list.return_value = response({"files": []})
        files.create.return_value.next_chunk.side_effect = APIError(409)
        settings = {**self.settings["drive"], "verify": False}
        drive = GoogleDrive(settings, self.store, service=service)
        with self.assertRaisesRegex(DestinationConflict, "different content"):
            drive.upload([name], self.info, settings, Mock())
        files.generateIds.assert_not_called()

    def test_drive_resumable_upload_and_verification(self):
        try:
            import googleapiclient.http
        except ModuleNotFoundError:
            self.skipTest("Google Drive SDK is not installed")
        service = Mock()
        files = service.files.return_value
        item = remote(self.path.read_bytes(), name=self.path.name)
        files.get.side_effect = [response({"id": "parent", "driveId": "shared", "mimeType": FOLDER}), response(item)]
        files.list.return_value = response({"files": []})
        files.generateIds.return_value = response({"ids": ["f"]})
        files.create.return_value.next_chunk.side_effect = [(SimpleNamespace(resumable_progress=8), None), (None, item)]
        client = GoogleDrive(self.settings["drive"], self.store, service=service)
        verifying = Mock()
        result = client.upload([self.path.name], self.info, self.settings["drive"], verifying)
        self.assertTrue(result["verified"])
        self.assertEqual(result["remote_id"], "f")
        self.assertTrue(files.create.call_args.kwargs["media_body"].resumable())
        verifying.assert_called_once()

    def test_drive_transport_passes_upload_progress_to_the_sdk(self):
        try:
            import httplib2
            from google.auth.credentials import AnonymousCredentials
        except ModuleNotFoundError:
            self.skipTest("Google Drive SDK is not installed")

        chunk_size = 256 * 1024
        data = b"a" * chunk_size + b"end"
        self.path.write_bytes(data)
        item = remote(data, name=self.path.name)
        folder = {"id": "parent", "driveId": "shared", "mimeType": FOLDER}

        def reply(code, payload=None, **headers):
            return (httplib2.Response({"status": str(code), "content-type": "application/json", **headers}),
                    json.dumps(payload).encode() if payload is not None else b"")

        replies = iter([
            reply(200, folder),
            reply(200, {"files": []}),
            reply(200, {"ids": ["f"]}),
            reply(200, location="https://www.googleapis.com/upload/session"),
            reply(308, range=f"bytes=0-{chunk_size - 1}"),
            reply(200, item),
            reply(200, {"files": [item]}),
            reply(200, item),
        ])
        chunks = []

        def send(connection, uri, method, body, headers):
            if method == "PUT":
                chunks.append((headers["content-range"], body.read()))
            return next(replies)

        with patch.dict(os.environ, {"SERMON_DRIVE_CREDENTIALS_FILE": "/run/secrets/test.json"}), \
                patch("google.oauth2.service_account.Credentials.from_service_account_file",
                      return_value=AnonymousCredentials()), \
                patch.object(httplib2.Http, "_conn_request", side_effect=send), \
                patch("sermon_transcribe.storage_providers.CHUNK", chunk_size):
            client = GoogleDrive(self.settings["drive"], self.store)
            self.addCleanup(client.close)
            result = client.upload([self.path.name], Artifact.read(self.path), self.settings["drive"], lambda: None)
        self.assertTrue(result["verified"])
        self.assertEqual(chunks, [(f"bytes 0-{chunk_size - 1}/{len(data)}", data[:chunk_size]),
                                  (f"bytes {chunk_size}-{len(data) - 1}/{len(data)}", b"end")])

    def test_drive_expired_session_is_retried(self):
        service = Mock()
        request = service.files.return_value.create.return_value
        request.resumable_uri = "https://www.googleapis.com/upload/session"
        request.next_chunk.side_effect = [APIError(404), (None, {"id": "reserved"})]
        drive = GoogleDrive(self.settings["drive"], self.store, service=service)
        attempted = Mock()
        result = retry(lambda: drive.finish_create("reserved", {"media_body": object()}), 3,
                       attempted, sleep=Mock())
        self.assertEqual(result, {"id": "reserved"})
        self.assertEqual([call.args[0] for call in attempted.call_args_list], [1, 2])

    def test_retry_omits_intermediate_transcript_from_legacy_stage(self):
        raw = self.root / "sermon_timestamps.txt"
        cleaned = self.root / "sermon.txt"
        cleaned.write_text("Cleaned transcript.", encoding="utf-8")
        stage = new_stage(self.settings["drive"], self.settings["operations"])
        stage["files"][raw.name] = {"status": "failed", "attempts": 1}
        job = {"raw_text_path": str(raw), "text_path": str(cleaned)}
        drive = Mock()
        drive.upload.return_value = {"status": "uploaded", "verified": True}
        with patch("sermon_transcribe.distribution.make_provider", return_value=drive):
            distribute("drive", stage, job, [cleaned], self.store, lambda: None)
        self.assertEqual(stage["status"], "completed")
        self.assertEqual(stage["total_files"], 1)
        self.assertEqual(set(stage["files"]), {cleaned.name})
        drive.upload.assert_called_once()

    def test_r2_match_conflict_and_atomic_race(self):
        key = "sermons/sermon.m4a"
        settings = self.settings["r2"]
        # Force both workers past the lookup before either creates the object.
        barrier = threading.Barrier(2)
        original = self.fake_s3.put_object

        def competing_write(**kwargs):
            barrier.wait(timeout=3)
            original(**kwargs)

        results = []
        self.fake_s3.put_object = competing_write
        errors = []

        def upload():
            try:
                results.append(self.r2.upload(key, self.info, settings, lambda: None))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=upload) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertFalse(errors)
        self.assertCountEqual([result["status"] for result in results], ["uploaded", "skipped"])
        self.assertEqual(self.fake_s3.write_count, 1)
        self.assertTrue(all(result["verified"] for result in results))
        self.path.write_bytes(b"different content!")
        with self.assertRaises(DestinationConflict):
            self.r2.upload(key, Artifact.read(self.path), settings, lambda: None)

    def test_multipart_reads_bounded_parts_and_verifies_without_md5_etag(self):
        self.path.write_bytes(b"m" * 55)
        with patch("sermon_transcribe.storage_providers.CHUNK", 8):
            result = self.r2.upload("sermons/whole.m4a", Artifact.read(self.path), self.settings["r2"], lambda: None)
        self.assertTrue(result["verified"])
        self.assertEqual(result["etag"], '"multipart-3"')
        self.assertEqual(sum(self.fake_s3.part_sizes), 55)
        self.assertLessEqual(max(self.fake_s3.part_sizes), 8)

    def test_upload_verification_rejects_wrong_size(self):
        head = self.r2.head
        self.r2.head = lambda key: {**head(key), "ContentLength": 1} if head(key) else None
        with self.assertRaisesRegex(StorageError, "size and checksums"):
            self.r2.upload("sermons/sermon.m4a", self.info, self.settings["r2"], lambda: None)

    def test_retry_rate_limit_and_permission_redaction(self):
        retry_after = APIError(429)
        retry_after.response["ResponseMetadata"]["HTTPHeaders"] = {"retry-after": "3"}
        work = Mock(side_effect=[retry_after, APIError(502), "done"])
        pause = Mock()
        self.assertEqual(retry(work, 3, sleep=pause), "done")
        self.assertEqual([call.args[0] for call in pause.call_args_list], [3, 2])
        work = Mock(side_effect=APIError(403))
        with self.assertRaisesRegex(StorageError, "permissions") as error:
            retry(work, 6, sleep=pause)
        self.assertNotIn("secret-key", str(error.exception))
        work.assert_called_once()
        self.assertFalse(storage_error(APIError(403)).retry)

    def test_recursive_reconciliation_dry_run_sync_and_second_run(self):
        data = b"audio"
        folder = {"name": "2026", "id": "year", "mimeType": FOLDER}
        month = {"name": "12", "id": "month", "mimeType": FOLDER}
        item = remote(data, file_id="track")
        duplicate = remote(b"other", name="dupe_summary.txt", file_id="duplicate")
        entries = {"parent": [folder], "year": [month], "month": [item, duplicate, duplicate]}
        drive = Mock()
        drive.root.return_value = {"id": "parent"}
        drive.children.side_effect = lambda file_id: iter(entries[file_id])
        drive.lookup.side_effect = lambda parent, name: next(
            (entry for entry in entries[parent] if entry["name"] == name), None
        )
        drive.download.side_effect = lambda file_id, stream, size: stream.write(data)
        self.assertEqual(len(list(walk_drive(drive, "parent", []))), 3)
        args = (drive, self.r2, self.settings["r2"], self.settings["operations"], "2026/12")
        report = reconcile(*args, True, self.root, lambda report: None)
        self.assertEqual(report["missing"], 1)
        self.assertEqual(report["transfer_bytes"], len(data))
        self.assertCountEqual([row["status"] for row in report["files"]], ["missing", "ambiguous", "ambiguous"])
        drive.download.assert_not_called()
        self.assertFalse(self.fake_s3.objects)
        report = reconcile(*args, False, self.root, lambda report: None)
        self.assertEqual(report["files"][-1]["status"], "uploaded")
        self.assertIn("sermons/2026/12/sermon.m4a", self.fake_s3.objects)
        report = reconcile(*args, False, self.root, lambda report: None)
        self.assertEqual(report["files"][-1]["status"], "matching")
        drive.download.assert_called_once()
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["config", self.path.name])

    def test_manifest_is_deterministic_paginated_and_preserves_unowned_objects(self):
        manifest = "sermons/media.json"
        for key in ("sermons/2026/Gospel.M4A", "sermons/2026/gospel_summary.txt", "sermons/2026/private.txt"):
            self.r2.upload(key, self.info, self.settings["r2"], lambda: None)
        self.assertEqual(generate_manifest(self.r2, ["sermons"], manifest), "updated")
        payload = json.loads(self.fake_s3.objects[manifest][0])
        self.assertEqual(payload["media"][0]["summary_path"], "sermons/2026/gospel_summary.txt")
        self.assertEqual(len(payload["media"]), 1)
        self.assertEqual(generate_manifest(self.r2, ["sermons"], manifest), "unchanged")
        with self.assertRaises(DestinationConflict):
            generate_manifest(self.r2, ["sermons"], "sermons/2026/private.txt")
        self.assertEqual(self.fake_s3.write_count, 4)

    @unittest.skipIf(DistributionWorker is None, "Flask is not installed")
    def test_partial_failure_and_restart_retry_only_failed_provider(self):
        job = {"job_id": "job", "filename": "2026-12-06.wav", "status": "completed"}
        output = self.root / "outputs" / "job"
        output.mkdir(parents=True)
        asset = output / "test.M4A"
        asset.write_bytes(b"audio")
        job["m4a_path"] = str(asset)
        settings = self.settings
        settings["drive"].update(enabled=True, automatic=True)
        settings["r2"].update(enabled=True, automatic=True)
        self.store.put("settings", "storage", settings)
        worker = DistributionWorker(self.store, {"job": job}, threading.RLock(), self.root / "uploads", output.parent, True)
        worker.completed(job)
        worker.save_job(job)
        drive = Mock()
        drive.upload.return_value = {"verified": True, "status": "uploaded"}
        r2 = Mock()
        r2.upload.side_effect = [APIError(403), {"verified": True, "status": "uploaded"}]
        with patch("sermon_transcribe.distribution.make_provider", side_effect=[drive, r2, r2]) as provider:
            worker.run_next_job()
            worker.run_next_job()
            self.assertEqual(job["distribution"]["drive"]["status"], "completed")
            self.assertEqual(job["distribution"]["r2"]["status"], "failed")
            restarted = DistributionWorker(JobStore(self.root / "config"), {}, threading.RLock(),
                                           self.root / "uploads", output.parent, True)
            restarted.recover()
            saved = restarted.jobs["job"]
            restarted.queue_provider(saved, "r2", settings)
            restarted.save_job(saved)
            restarted.run_next_job()
            self.assertTrue(all(stage["status"] == "completed" for stage in saved["distribution"].values()))
        drive.upload.assert_called_once()
        self.assertEqual(r2.upload.call_count, 2)
        self.assertEqual([call.args[0] for call in provider.call_args_list], ["drive", "r2", "r2"])

    @unittest.skipIf(DistributionWorker is None, "Flask is not installed")
    def test_resume_interrupted_state_and_safe_cleanup(self):
        old = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
        output = self.root / "outputs"
        upload = self.root / "uploads"
        for root in (output, upload):
            (root / "job").mkdir(parents=True)
        self.settings["operations"]["retention_days"] = 1
        self.store.put("settings", "storage", self.settings)
        stage = new_stage(self.settings["r2"], self.settings["operations"])
        stage["status"] = "verification_pending"
        self.store.put("job", "job", {"job_id": "job", "status": "completed", "processing_completed_at": old,
                                       "distribution": {"r2": stage}})
        worker = DistributionWorker(self.store, {}, threading.RLock(), upload, output, True)
        worker.recover()
        job = worker.jobs["job"]
        self.assertEqual(job["distribution"]["r2"]["status"], "pending")
        worker.cleanup()
        self.assertTrue((output / "job").is_dir())
        stage = job["distribution"]["r2"]
        stage.update(status="completed", finished_at=old, files={"a": {"verified": False}})
        self.assertFalse(cleanup_ready(job, self.settings, datetime.now(timezone.utc)))
        stage["files"]["a"]["verified"] = True
        (output / "unrelated").mkdir()
        (output / "link").symlink_to(self.root)
        with self.assertRaises(ValueError):
            managed_directory(output, "link")
        worker.cleanup()
        self.assertFalse((output / "job").exists())
        self.assertFalse((upload / "job").exists())
        self.assertTrue((output / "unrelated").is_dir())
        self.assertTrue(self.store.get("job", "job")["local_files_removed"])


if __name__ == "__main__":
    unittest.main()
