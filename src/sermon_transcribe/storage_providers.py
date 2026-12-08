"""Native storage providers. Provider exceptions are never returned verbatim."""

import base64
import hashlib
import mimetypes
import os
import re
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from sermon_transcribe.storage_config import endpoint_fingerprint, r2_endpoint

CHUNK = 8 * 1024 * 1024
FOLDER = "application/vnd.google-apps.folder"
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive"
DRIVE_READ_SCOPE = "https://www.googleapis.com/auth/drive.readonly"
DRIVE_FIELDS = "id,name,mimeType,size,md5Checksum,sha256Checksum,driveId,parents,trashed,capabilities(canAddChildren)"


class StorageError(Exception):
    def __init__(self, message, *, retry=False, conflict=False, delay=0):
        super().__init__(message)
        self.retry = retry
        self.conflict = conflict
        self.delay = delay


class DestinationConflict(StorageError):
    def __init__(self, message):
        super().__init__(message, conflict=True)


def http_status(exc):
    response = getattr(exc, "response", {})
    if isinstance(response, dict):
        return (response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                or getattr(getattr(exc, "resp", None), "status", None)
                or getattr(response, "status", None))
    return None


def storage_error(exc):
    if isinstance(exc, StorageError):
        return exc
    status = http_status(exc)
    content = getattr(exc, "content", b"")
    response = getattr(exc, "response", {})
    code = response.get("Error", {}).get("Code") if isinstance(response, dict) else None
    headers = getattr(exc, "resp", None) or (
        response.get("ResponseMetadata", {}).get("HTTPHeaders", {}) if isinstance(response, dict) else {}
    )
    try:
        delay = max(0, min(120, int(headers.get("retry-after", 0))))
    except (AttributeError, ValueError, TypeError):
        delay = 0
    throttled = status == 429 or code in {"SlowDown", "Throttling", "RequestTimeout"} or (
        status == 403 and isinstance(content, bytes)
        and any(reason in content for reason in (b"rateLimitExceeded", b"userRateLimitExceeded"))
    )
    if throttled:
        return StorageError("The storage provider throttled the request or timed out.", retry=True, delay=delay)
    if status in {401, 403} or type(exc).__name__ in {"RefreshError", "DefaultCredentialsError", "MalformedError"}:
        return StorageError("Storage access denied. Check the credentials and destination permissions.")
    if status == 404:
        return StorageError("The storage destination or source could not be found.")
    if status == 412:
        return DestinationConflict("The destination changed during the operation. Inspect it before retrying.")
    network_errors = {"ConnectTimeoutError", "ReadTimeoutError", "EndpointConnectionError",
                      "ConnectionClosedError", "ServerNotFoundError", "TransportError", "IncompleteRead",
                      "BadStatusLine", "ResponseNotReady"}
    if (status in {408, 409, 425} or status is not None and 500 <= status < 600
            or isinstance(exc, (TimeoutError, ConnectionError)) or type(exc).__name__ in network_errors):
        return StorageError("The storage provider is temporarily unavailable.", retry=True, delay=delay)
    if isinstance(exc, FileNotFoundError):
        return StorageError("A required local file could not be found. Check the mounted files and job artifacts.")
    if isinstance(exc, OSError):
        return StorageError("A local file or storage connection could not be read. Check mounts, disk space and TLS.")
    if status is not None:
        return StorageError(f"The storage provider rejected the request (HTTP {status}). Check the destination configuration.")
    return StorageError("Storage operation failed. Check the destination configuration and supported API operations.")


def content_type(filename):
    return {".m4a": "audio/mp4", ".txt": "text/plain", ".wav": "audio/wav", ".flac": "audio/flac"}.get(
        Path(filename).suffix.lower(), mimetypes.guess_type(filename)[0] or "application/octet-stream"
    )


@dataclass(frozen=True)
class Artifact:
    path: Path
    size: int
    sha256: str
    md5: str

    @classmethod
    def read(cls, path):
        sha256 = hashlib.sha256()
        md5 = hashlib.md5(usedforsecurity=False)
        size = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(CHUNK), b""):
                size += len(chunk)
                sha256.update(chunk)
                md5.update(chunk)
        return cls(path, size, sha256.hexdigest(), md5.hexdigest())


def drive_match(record, size, sha256, md5):
    checksum, expected = (record.get("sha256Checksum"), sha256) if record.get("sha256Checksum") and sha256 else (
        record.get("md5Checksum"), md5
    )
    return int(record.get("size", -1)) == size and bool(checksum and checksum == expected)


def s3_match(record, size, sha256, md5, *, md5_etag=False):
    if record["ContentLength"] != size:
        return False
    metadata = record.get("Metadata", {})
    if sha256 and metadata.get("sha256"):
        return metadata["sha256"] == sha256
    if md5 and metadata.get("md5"):
        return metadata["md5"] == md5
    etag = record.get("ETag", "").strip('"')
    if md5_etag and md5 and re.fullmatch(r"[0-9a-f]{32}", etag):
        return etag == md5
    return None


class GoogleDrive:
    def __init__(self, settings, store, *, readonly=False, service=None):
        self.settings = settings
        self.store = store
        if service is None:
            import google_auth_httplib2
            import httplib2
            from google.oauth2.service_account import Credentials
            from googleapiclient.discovery import build

            path = os.environ.get("SERMON_DRIVE_CREDENTIALS_FILE")
            if not path:
                raise StorageError("Mount a service account JSON file and set SERMON_DRIVE_CREDENTIALS_FILE.")
            try:
                credentials = Credentials.from_service_account_file(
                    path, scopes=[DRIVE_READ_SCOPE if readonly else DRIVE_SCOPE]
                )
            except (OSError, ValueError):
                raise StorageError("The mounted Google Drive service account file is missing or invalid.") from None
            transport = httplib2.Http(timeout=45)
            # Drive uses 308 as an upload progress response. Passing our own transport
            # bypasses the Drive SDK's default redirect configuration.
            transport.redirect_codes -= {308}
            http = google_auth_httplib2.AuthorizedHttp(credentials, http=transport)
            service = build("drive", "v3", http=http, cache_discovery=False)
        self.service = service
        self.files = service.files()

    def close(self):
        self.service.close()

    def get(self, file_id):
        return self.files.get(fileId=file_id, supportsAllDrives=True, fields=DRIVE_FIELDS).execute()

    def children(self, parent, name=None):
        # IDs come from validated settings or Drive. Escape values for Drive query syntax.
        def quote(value):
            return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"

        query = f"{quote(parent)} in parents and trashed = false"
        if name is not None:
            query += f" and name = {quote(name)}"
        token = None
        while True:
            page = self.files.list(
                q=query, corpora="drive", driveId=self.settings["shared_drive"], spaces="drive",
                supportsAllDrives=True, includeItemsFromAllDrives=True, pageSize=100,
                pageToken=token, fields=f"nextPageToken,incompleteSearch,files({DRIVE_FIELDS})",
            ).execute()
            if page.get("incompleteSearch"):
                raise StorageError("Google Drive returned an incomplete listing. Try again.", retry=True)
            yield from page.get("files", [])
            token = page.get("nextPageToken")
            if not token:
                return

    def root(self):
        record = self.get(self.settings["parent"])
        if record.get("trashed") or record.get("mimeType") != FOLDER or (
            record.get("driveId") != self.settings["shared_drive"]
        ):
            raise StorageError("The configured parent must be a folder in the configured Shared Drive.")
        return record

    def test(self):
        record = self.root()
        next(self.children(record["id"]), None)
        return {"message": "Folder read access confirmed. No write was attempted.",
                "can_add_children": record.get("capabilities", {}).get("canAddChildren")}

    def lookup(self, parent, name):
        matches = iter(self.children(parent, name))
        first = next(matches, None)
        if next(matches, None) is not None:
            raise DestinationConflict("Multiple Google Drive entries have the same destination name.")
        return first

    def reserve_id(self, key):
        file_id = self.files.generateIds(count=1, space="drive").execute()["ids"][0]
        self.store.put("drive_ids", key, file_id)
        return file_id

    def create(self, parent, name, *, folder=False, artifact=None):
        key = f"{self.settings['shared_drive']}/{parent}/{name}"
        reservation = self.store.get("drive_ids", key)
        # Bare IDs include older reservations whose writes may still be unconfirmed.
        confirmed = isinstance(reservation, dict)
        file_id = reservation["id"] if confirmed else reservation or self.reserve_id(key)
        record = self.create_with_id(file_id, parent, name, folder, artifact, confirmed)
        if record is None or record.get("trashed"):
            # A cached ID can still be consumed after its entry leaves the destination.
            if self.lookup(parent, name) is not None:
                raise DestinationConflict("Another Google Drive entry now occupies this destination.")
            file_id = self.reserve_id(key)
            record = self.create_with_id(file_id, parent, name, folder, artifact, False)
        if (record.get("trashed") or record.get("name") != name or parent not in record.get("parents", [])
                or record.get("driveId") != self.settings["shared_drive"]):
            raise DestinationConflict("The reserved Google Drive entry was moved, renamed or trashed during the upload.")
        self.store.put("drive_ids", key, {"id": file_id})
        visible = self.lookup(parent, name)
        if visible and visible["id"] != file_id:
            raise DestinationConflict("Another Google Drive entry now occupies this destination.")
        return record

    def create_with_id(self, file_id, parent, name, folder, artifact, confirmed):
        body = {"id": file_id, "name": name, "parents": [parent]}
        if folder:
            body["mimeType"] = FOLDER
        args = {"body": body, "supportsAllDrives": True, "fields": DRIVE_FIELDS}
        if artifact is not None:
            from googleapiclient.http import MediaIoBaseUpload

            with artifact.path.open("rb") as stream:
                args["media_body"] = MediaIoBaseUpload(stream, content_type(name), chunksize=CHUNK, resumable=True)
                return self.finish_create(file_id, args, confirmed=confirmed, artifact=artifact)
        return self.finish_create(file_id, args, confirmed=confirmed)

    def finish_create(self, file_id, args, *, confirmed=False, artifact=None):
        req = self.files.create(**args)
        is_media = "media_body" in args
        try:
            if not is_media:
                return req.execute()
            response = None
            # Retrying inside next_chunk can reuse a partially consumed body stream.
            # Let the file-level retry start a fresh session with the same reserved ID.
            offset = -1
            stalled = 0
            while response is None:
                status, response = req.next_chunk()
                if response is None:
                    progress = status.resumable_progress
                    stalled = stalled + 1 if progress <= offset else 0
                    if stalled >= 3:
                        raise StorageError("Google Drive upload stopped making progress.", retry=True)
                    offset = max(progress, offset)
            return response
        except Exception as exc:
            status = http_status(exc)
            if is_media and req.resumable_uri and status in {404, 410}:
                raise StorageError("The Google Drive upload session expired. Start a new session.", retry=True) from None
            if status != 409:
                raise
            try:
                record = self.get(file_id)
            except Exception as lookup_error:
                if http_status(lookup_error) == 404:
                    if confirmed:
                        return None
                    raise StorageError("Waiting for a previous Google Drive write to become visible.", retry=True) from None
                raise
            if artifact and not record.get("trashed") and not drive_match(
                record, artifact.size, artifact.sha256, artifact.md5
            ):
                raise DestinationConflict("A previous Google Drive write has different content at the reserved ID.") from None
            return record

    def folder(self, parts):
        parent = self.root()["id"]
        for part in parts:
            record = self.lookup(parent, part) or self.create(parent, part, folder=True)
            if record.get("mimeType") != FOLDER:
                raise DestinationConflict("A Google Drive file occupies a required folder name.")
            parent = record["id"]
        return parent

    def upload(self, parts, artifact, settings, verifying):
        parent = self.folder(parts[:-1])
        name = parts[-1]
        record = self.lookup(parent, name)
        if record is not None:
            if settings["existing"] == "conflict" or not drive_match(record, artifact.size, artifact.sha256, artifact.md5):
                raise DestinationConflict("A Google Drive entry exists and cannot be accepted as identical.")
            return self.result(record, "skipped", True)
        record = self.create(parent, name, artifact=artifact)
        if settings["verify"]:
            verifying()
            record = self.get(record["id"])
            if (record.get("trashed") or record.get("name") != name or parent not in record.get("parents", [])
                    or not drive_match(record, artifact.size, artifact.sha256, artifact.md5)):
                raise StorageError("Google Drive returned a different destination, file size or checksum.")
        return self.result(record, "uploaded", settings["verify"])

    @staticmethod
    def result(record, status, verified):
        return {"status": status, "verified": verified, "remote_id": record["id"],
                "remote_size": record.get("size"), "remote_md5": record.get("md5Checksum"),
                "remote_sha256": record.get("sha256Checksum")}

    def download(self, file_id, stream, size):
        from googleapiclient.http import MediaIoBaseDownload

        media = self.files.get_media(fileId=file_id, supportsAllDrives=True)
        download = MediaIoBaseDownload(stream, media, chunksize=CHUNK)
        done = False
        while not done:
            _, done = download.next_chunk(num_retries=1)
            if stream.tell() > size:
                raise StorageError("The Google Drive file grew after it was listed. Run reconciliation again.")


class ObjectStorage:
    def __init__(self, settings, *, client=None):
        self.bucket = settings["bucket"]
        self.md5_etag = False
        if client is None:
            import boto3
            from botocore.config import Config

            pinned_endpoint = settings.get("endpoint_fingerprint")
            if pinned_endpoint and pinned_endpoint != endpoint_fingerprint():
                raise StorageError("The S3 endpoint changed since this operation was queued. Restore the original endpoint.")
            try:
                endpoint = r2_endpoint()
            except ValueError as exc:
                raise StorageError(str(exc)) from None
            self.md5_etag = urlsplit(endpoint).hostname.endswith(".r2.cloudflarestorage.com")
            key = os.environ.get("SERMON_R2_ACCESS_KEY_ID")
            secret = os.environ.get("SERMON_R2_SECRET_ACCESS_KEY")
            if not key or not secret:
                raise StorageError("Configure dedicated S3 access credentials in the deployment environment.")
            client = boto3.client(
                "s3", endpoint_url=endpoint, region_name=settings["region"],
                aws_access_key_id=key, aws_secret_access_key=secret,
                aws_session_token=os.environ.get("SERMON_R2_SESSION_TOKEN") or None,
                config=Config(connect_timeout=10, read_timeout=45, retries={"total_max_attempts": 1},
                              request_checksum_calculation="when_required", response_checksum_validation="when_required",
                              s3={"addressing_style": "path"}),
            )
        self.client = client

    def close(self):
        self.client.close()

    def head(self, key):
        try:
            return self.client.head_object(Bucket=self.bucket, Key=key)
        except Exception as exc:
            if http_status(exc) != 404:
                raise
            return None

    def inventory(self, prefix):
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            yield from page.get("Contents", [])

    def test(self, prefix):
        self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix, MaxKeys=1)
        return {"message": "Bucket list access confirmed. No write was attempted."}

    def upload(self, key, artifact, settings, verifying):
        existing = self.head(key)
        if existing is not None:
            return self.existing(existing, artifact, settings)
        args = {"Bucket": self.bucket, "Key": key, "ContentType": content_type(artifact.path.name),
                "Metadata": {"md5": artifact.md5, "sha256": artifact.sha256}}
        with artifact.path.open("rb") as stream:
            try:
                if artifact.size <= CHUNK:
                    self.client.put_object(
                        **args, Body=stream, ContentLength=artifact.size, IfNoneMatch="*",
                        ContentMD5=base64.b64encode(bytes.fromhex(artifact.md5)).decode("ascii"),
                    )
                else:
                    self.multipart(args, stream, artifact)
            except Exception as exc:
                if http_status(exc) not in {409, 412}:
                    raise
                existing = self.head(key)
                if existing is not None:
                    return self.existing(existing, artifact, settings)
                raise
        if settings["verify"]:
            verifying()
            record = self.head(key)
            if not record or not self.match(record, artifact):
                raise StorageError("R2 did not return the expected file size and checksums.", retry=True)
            return self.result(record, "uploaded", True)
        return self.result({}, "uploaded", False)

    def multipart(self, args, stream, artifact):
        target = {"Bucket": args["Bucket"], "Key": args["Key"]}
        upload_id = self.client.create_multipart_upload(**args)["UploadId"]
        parts = []
        digest = hashlib.sha256()
        size = 0
        chunk_size = max(CHUNK, ((artifact.size // 10000 + CHUNK) // CHUNK) * CHUNK)
        try:
            for number, body in enumerate(iter(lambda: stream.read(chunk_size), b""), 1):
                size += len(body)
                digest.update(body)
                md5 = hashlib.md5(body, usedforsecurity=False).digest()
                response = self.client.upload_part(
                    **target, UploadId=upload_id, PartNumber=number, Body=body,
                    ContentMD5=base64.b64encode(md5).decode("ascii"),
                )
                parts.append({"PartNumber": number, "ETag": response["ETag"]})
            if size != artifact.size or digest.hexdigest() != artifact.sha256:
                raise StorageError("The local file changed during upload. Try again after processing finishes.")
            self.client.complete_multipart_upload(
                **target, UploadId=upload_id, MultipartUpload={"Parts": parts}, IfNoneMatch="*"
            )
        except Exception:
            # Abort only this unfinished multipart upload. A committed object is unaffected.
            with suppress(Exception):
                self.client.abort_multipart_upload(**target, UploadId=upload_id)
            raise

    def match(self, record, artifact):
        return s3_match(record, artifact.size, artifact.sha256, artifact.md5, md5_etag=self.md5_etag)

    def existing(self, record, artifact, settings):
        if settings["existing"] == "conflict" or not self.match(record, artifact):
            raise DestinationConflict("An R2 object exists and cannot be accepted as identical.")
        return self.result(record, "skipped", True)

    @staticmethod
    def result(record, status, verified):
        return {"status": status, "verified": verified, "remote_size": record.get("ContentLength"),
                "etag": record.get("ETag"), "remote_sha256": record.get("Metadata", {}).get("sha256"),
                "remote_md5": record.get("Metadata", {}).get("md5")}

    def write_manifest(self, key, body):
        checksum = hashlib.sha256(body).hexdigest()
        existing = self.head(key)
        if existing:
            if existing.get("Metadata", {}).get("sermon-manifest") != "1":
                raise DestinationConflict("The manifest key is occupied by an object this app does not manage.")
            if existing["Metadata"].get("sha256") == checksum and existing["ContentLength"] == len(body):
                # An ETag protects the write. Check the bytes before treating it as unchanged.
                with closing(self.client.get_object(Bucket=self.bucket, Key=key, IfMatch=existing["ETag"])["Body"]) as stream:
                    if stream.read(len(body) + 1) == body:
                        return "unchanged"
        condition = {"IfMatch": existing["ETag"]} if existing else {"IfNoneMatch": "*"}
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=body, ContentType="application/json",
            ContentMD5=base64.b64encode(hashlib.md5(body, usedforsecurity=False).digest()).decode("ascii"),
            Metadata={"sermon-manifest": "1", "sha256": checksum}, **condition,
        )
        return "updated"
