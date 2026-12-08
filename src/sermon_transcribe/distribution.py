"""Distribution, historical reconciliation and media inventory."""

import json
import re
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from sermon_transcribe.job_store import now
from sermon_transcribe.storage_config import component, directory_parts, matches, object_key, path_parts
from sermon_transcribe.storage_providers import (
    FOLDER, Artifact, DestinationConflict, GoogleDrive, ObjectStorage, StorageError, drive_match, s3_match, storage_error,
)

ACTIVE = {"pending", "uploading", "verification_pending"}
SUCCESS = {"completed", "skipped"}
MAX_INVENTORY = 50_000
MAX_TRANSFER = 32 * 1024**3
ISSUES = {"failed", "conflict", "ambiguous", "changed", "existing_unverified"}
OUTPUT_FIELDS = ("text_path", "json_path", "summary_path", "m4a_path", "flac_path")


def retry(operation, attempts, on_attempt=lambda attempt: None, *, sleep=time.sleep):
    for attempt in range(1, attempts + 1):
        on_attempt(attempt)
        try:
            return operation()
        except Exception as exc:
            error = storage_error(exc)
            if not error.retry or attempt == attempts:
                raise error from None
            sleep(max(2 ** (attempt - 1), error.delay))


def managed_directory(root, job_id):
    component(job_id)
    root = root.resolve()
    directory = root / job_id
    if directory.resolve() != directory or directory.is_symlink():
        raise ValueError("Job directory is outside managed storage.")
    return directory


def summary_is_stale(job):
    return bool(job.get("summary_path") and any(
        job.get(flag) for flag in ("summary_stale", "summary_pending", "local_content_modified")
    ))


def job_artifacts(job, upload_root, output_root):
    job_id = job["job_id"]
    directories = [managed_directory(root, job_id) for root in (upload_root, output_root)]
    audio = job.get("original_path")
    if not audio:
        candidate = directories[0] / Path(job["filename"]).name
        if candidate.is_file():
            audio = str(candidate)
    paths = [Path(job[field]) for field in OUTPUT_FIELDS
             if job.get(field) and (field != "summary_path" or not summary_is_stale(job))]
    if audio:
        paths.insert(0, Path(audio))
    for path in dict.fromkeys(paths):
        component(path.name)
        if path.parent not in directories or path.is_symlink() or path.resolve() != path:
            raise StorageError("A job artifact is outside the managed job directory.")
        yield path


def new_stage(settings, operations):
    return {"status": "pending", "settings": dict(settings), "files": {},
            "manifest": "pending" if operations["manifest"] else "disabled",
            "manifest_key": operations["manifest_key"], "queued_at": now()}


def distribute(provider, stage, job, paths, store, persist):
    settings = stage["settings"]
    raw_transcript = job.get("raw_text_path")
    if raw_transcript and raw_transcript != job.get("text_path"):
        # Old jobs may have reported on the intermediate transcript before this retry.
        stage["files"].pop(Path(raw_transcript).name, None)
    stage.update(status="uploading", started_at=now(), error=None)
    persist()
    try:
        selected = [path for path in paths if matches(path.name, settings["patterns"])]
        if len({path.name for path in selected}) != len(selected):
            raise DestinationConflict("Multiple local artifacts have the same filename.")
        if job.get("distribution_blocked"):
            raise StorageError(job["distribution_blocked"])
        if not selected:
            stage.update(status="skipped", message="No generated files match the configured patterns.")
            if stage["manifest"] == "pending":
                stage["manifest"] = "skipped"
            return
        if any(not path.is_file() or not path.stat().st_size for path in selected):
            raise StorageError("A selected job artifact is missing or empty. Restore or regenerate the outputs.")
        stage["total_files"] = len(selected)
        try:
            directory = directory_parts(settings["directory"], job.get("sermon_date"))
            prefix = path_parts(settings.get("prefix", ""))
        except ValueError as exc:
            raise StorageError(str(exc)) from None
        with closing(retry(lambda: make_provider(provider, settings, store), settings["attempts"])) as client:
            for path in selected:
                entry = stage["files"].setdefault(path.name, {})
                if entry.get("status") in {"uploaded", "skipped"}:
                    continue
                parts = [*prefix, *directory, path.name]
                try:
                    destination = object_key(*parts) if provider == "r2" else "/".join(parts)
                    if provider == "r2" and destination == stage["manifest_key"]:
                        raise DestinationConflict("The destination is reserved for the media manifest.")
                    info = Artifact.read(path)
                    if not info.size:
                        raise StorageError("A selected job artifact is empty.")
                    entry.update(path=destination, local_path=str(path), size=info.size, sha256=info.sha256, md5=info.md5)

                    def verifying():
                        stage["status"] = entry["status"] = "verification_pending"
                        persist()

                    def attempting(_):
                        stage["status"] = entry["status"] = "uploading"
                        entry["attempts"] = entry.get("attempts", 0) + 1
                        persist()

                    entry.update(retry(
                        lambda: client.upload(destination if provider == "r2" else parts, info, settings, verifying),
                        settings["attempts"], attempting,
                    ), error=None, finished_at=now())
                except Exception as exc:
                    error = storage_error(exc)
                    entry.update(status="conflict" if error.conflict else "failed", error=str(error), finished_at=now())
                persist()
            outcomes = {entry.get("status") for entry in stage["files"].values()}
            if outcomes & {"conflict", "failed"}:
                stage["status"] = "partial" if outcomes & {"uploaded", "skipped"} else (
                    "conflict" if "conflict" in outcomes else "failed"
                )
                stage["error"] = "Review the file results and retry this provider after resolving errors."
                return
            if provider == "r2" and stage["manifest"] == "pending":
                try:
                    stage["manifest"] = retry(
                        lambda: generate_manifest(client, prefix, stage["manifest_key"]), settings["attempts"]
                    )
                except Exception as exc:
                    stage.update(manifest="failed", error=str(storage_error(exc)))
                    stage["status"] = "partial"
                    return
            stage["status"] = "completed"
    except Exception as exc:
        error = storage_error(exc)
        stage.update(status="conflict" if error.conflict else "failed", error=str(error))
    finally:
        stage["finished_at"] = now()
        persist()


def make_provider(provider, settings, store):
    return GoogleDrive(settings, store) if provider == "drive" else ObjectStorage(settings)


def inventory_prefix(parts):
    return object_key(*parts) + "/" if parts else ""


def scope_parts(scope):
    if not isinstance(scope, str) or not re.fullmatch(r"(?:[0-9]{4}(?:/(?:0[1-9]|1[0-2]))?)?", scope):
        raise ValueError("Choose all years, a year, or a year and month (YYYY/MM).")
    return path_parts(scope)


def walk_drive(drive, folder, directory):
    todo = [(folder, directory, False)]
    enumerated = 0
    while todo:
        parent, relative, ambiguous = todo.pop()
        if len(relative) >= 64:
            raise StorageError("The Google Drive hierarchy exceeds the reconciliation depth limit.")
        items = list(bounded(drive.children(parent)))
        enumerated += len(items)
        if enumerated > MAX_INVENTORY:
            raise StorageError("The inventory exceeds 50,000 entries. Choose a smaller scope.")
        counts = Counter(item["name"] for item in items)
        for item in items:
            unsafe_name = False
            try:
                component(item["name"])
            except ValueError:
                unsafe_name = True
            parts = [*relative, item["name"]]
            duplicate = ambiguous or counts[item["name"]] > 1 or unsafe_name
            if item["mimeType"] == FOLDER:
                todo.append((item["id"], parts, duplicate))
            elif not item["mimeType"].startswith("application/vnd.google-apps."):
                yield item, parts, duplicate


def bounded(items):
    for count, item in enumerate(items):
        if count >= MAX_INVENTORY:
            raise StorageError("The inventory exceeds 50,000 entries. Choose a smaller scope.")
        yield item


def reconcile(drive, r2, settings, operations, scope, dry_run, scratch, persist):
    relative = scope_parts(scope)
    root_id = retry(drive.root, settings["attempts"])["id"]
    parent = root_id
    for part in relative:
        match = retry(lambda: drive.lookup(parent, part), settings["attempts"])
        if match is None or match.get("mimeType") != FOLDER:
            raise StorageError("The selected year or month folder could not be found.")
        parent = match["id"]
    prefix = path_parts(settings["prefix"])
    destination_prefix = inventory_prefix([*prefix, *relative])
    destination = retry(lambda: {
        entry["Key"]: entry for entry in bounded(r2.inventory(destination_prefix))
    }, settings["attempts"])
    report = {"discovered": 0, "eligible": 0, "existing": 0, "missing": 0, "transfer_bytes": 0, "files": []}
    sources = defaultdict(list)
    for item, parts, ambiguous in retry(
        lambda: list(walk_drive(drive, parent, relative)), settings["attempts"]
    ):
        report["discovered"] += 1
        if not matches(item["name"], settings["patterns"]):
            continue
        report["eligible"] += 1
        try:
            key = object_key(*prefix, *parts)
        except ValueError:
            key = None
        sources[key].append((item, parts, ambiguous))
    for key, entries in sorted(sources.items(), key=lambda pair: pair[0] or ""):
        if key in destination:
            report["existing"] += 1
        for item, parts, ambiguous in entries:
            size = int(item["size"]) if item.get("size") is not None else None
            row = {"source": "/".join(parts), "destination": key, "size": size}
            if ambiguous or len(entries) > 1 or key is None or key == operations["manifest_key"]:
                row["status"] = "ambiguous"
            elif key in destination:
                try:
                    record = retry(lambda: r2.head(key), settings["attempts"])
                    if not record:
                        row["status"] = "changed"
                    else:
                        equal = s3_match(record, size, item.get("sha256Checksum"), item.get("md5Checksum"),
                                         md5_etag=r2.md5_etag) if size is not None else None
                        row["status"] = {True: "matching", False: "conflict", None: "existing_unverified"}[equal]
                except StorageError as error:
                    row.update(status="failed", error=str(error))
            else:
                report["missing"] += 1
                report["transfer_bytes"] += size or 0
                row["status"] = "missing"
                if size is None or size > MAX_TRANSFER or not (item.get("sha256Checksum") or item.get("md5Checksum")):
                    row.update(status="failed", error="The source needs a checksum and a known size of at most 32 GiB.")
            report["files"].append(row)
            if len(report["files"]) % 250 == 0:
                persist(report)
    persist(report)
    if dry_run:
        return report

    # The same listing powers dry runs and transfers, but uploads still use an atomic precondition.
    processed = 0
    for row in report["files"]:
        if row["status"] != "missing":
            continue
        key = row["destination"]
        item, parts, _ = sources[key][0]
        try:
            existing = retry(lambda: r2.head(key), settings["attempts"])
            if existing is not None:
                equal = s3_match(existing, row["size"], item.get("sha256Checksum"), item.get("md5Checksum"),
                                 md5_etag=r2.md5_etag)
                row["status"] = {True: "matching", False: "conflict", None: "existing_unverified"}[equal]
                continue
            with TemporaryDirectory(dir=scratch) as work:
                path = Path(work) / parts[-1]

                def download():
                    parent = root_id
                    for part in parts[:-1]:
                        found = drive.lookup(parent, part)
                        if not found or found.get("mimeType") != FOLDER:
                            raise StorageError("The Drive source folder changed. Check the archive again.")
                        parent = found["id"]
                    current = drive.lookup(parent, parts[-1])
                    if not current or current["id"] != item["id"]:
                        raise StorageError("The Drive source moved or changed. Check the archive again.")
                    with path.open("wb") as stream:
                        drive.download(item["id"], stream, row["size"])
                    artifact = Artifact.read(path)
                    if not drive_match(item, artifact.size, artifact.sha256, artifact.md5):
                        raise StorageError("The source changed or its downloaded checksum did not match.")
                    return artifact

                artifact = retry(download, settings["attempts"])
                row.update(retry(lambda: r2.upload(
                    key, artifact, {**settings, "existing": "skip_identical"}, lambda: None
                ), settings["attempts"]))
        except Exception as exc:
            error = storage_error(exc)
            row.update(status="conflict" if error.conflict else "failed", error=str(error))
        finally:
            processed += 1
            if processed <= 5 or processed % 25 == 0:
                persist(report)
    persist(report)
    return report


def generate_manifest(r2, prefix, key):
    inventory = {}
    for item in bounded(r2.inventory(inventory_prefix(prefix))):
        if item["Key"] != key:
            inventory[item["Key"]] = item
    def stem(path, suffix):
        folder, _, filename = path.rpartition("/")
        return folder, filename[:-len(suffix)].casefold()

    summaries = defaultdict(list)
    for path in sorted(inventory):
        if path.lower().endswith("_summary.txt"):
            summaries[stem(path, "_summary.txt")].append(path)
    media = []
    for path, item in sorted(inventory.items()):
        if not path.lower().endswith(".m4a"):
            continue
        modified = item.get("LastModified")
        associated = summaries[stem(path, ".m4a")]
        media.append({"path": path, "filename": path.rsplit("/", 1)[-1], "size": item["Size"],
                      "modified": modified.isoformat() if modified else None,
                      "summary_path": associated[0] if len(associated) == 1 else None})
    body = (json.dumps({"version": 1, "media": media}, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    return r2.write_manifest(key, body)
