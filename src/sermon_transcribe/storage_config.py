"""Non-secret storage settings and destination validation."""

import hashlib
import os
import re
from datetime import date
from fnmatch import fnmatchcase
from string import Formatter
from urllib.parse import urlsplit

PROVIDERS = {"drive": "Google Drive", "r2": "Cloudflare R2 / S3"}
DEFAULTS = {
    "drive": {
        "enabled": False, "automatic": False, "verify": True, "attempts": 3,
        "existing": "skip_identical", "shared_drive": "", "parent": "",
        "directory": "{year}/{month}", "patterns": "*.wav,*.m4a,*.flac,*.txt,*.json",
    },
    "r2": {
        "enabled": False, "automatic": False, "verify": True, "attempts": 3,
        "existing": "skip_identical", "bucket": "", "region": "auto", "prefix": "sermons",
        "directory": "{year}/{month}", "patterns": "*.m4a,*_summary.txt",
    },
    "operations": {
        "retention_days": 0, "reconcile_hours": 0, "manifest": False,
        "manifest_key": "sermons/manifest.json",
    },
}


def component(value):
    if (not isinstance(value, str) or not value.strip() or value in {".", ".."}
            or any(c in "/\\" or ord(c) < 32 or ord(c) == 127 for c in value)
            or len(value.encode("utf-8")) > 255):
        raise ValueError("Use a valid filename or path segment without slashes or control characters.")
    return value


def path_parts(value):
    return [component(part) for part in value.split("/")] if value else []


def object_key(*parts):
    key = "/".join(component(part) for part in parts)
    if not key or len(key.encode("utf-8")) > 1024:
        raise ValueError("Object keys must contain between 1 and 1024 bytes.")
    return key


def sermon_date(value="", filename=""):
    if value:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError("Enter a sermon date in YYYY-MM-DD format.")
        return date.fromisoformat(value).isoformat()
    dates = set()
    for match in re.finditer(r"(?<![0-9])(20[0-9]{2})[-_.]?([0-9]{2})[-_.]?([0-9]{2})(?![0-9])", filename):
        try:
            dates.add(date(*map(int, match.groups())).isoformat())
        except ValueError:
            continue
    return dates.pop() if len(dates) == 1 else ""


def directory_parts(template, recorded):
    fields = {"year": "", "month": "", "day": ""}
    if recorded:
        fields.update(zip(fields, recorded.split("-")))
    for _, field, spec, conversion in Formatter().parse(template):
        if field is None:
            continue
        if field not in fields or spec or conversion:
            raise ValueError("Path templates support {year}, {month} and {day}.")
        if not fields[field]:
            raise ValueError("Set the sermon recording date before distributing to this destination.")
    directory = template.format(**fields)
    if directory.startswith("/"):
        raise ValueError("Use a relative destination folder.")
    return path_parts(directory.rstrip("/"))


def matches(filename, patterns):
    return any(fnmatchcase(filename.casefold(), pattern.strip().casefold())
               for pattern in patterns.split(",") if pattern.strip())


def r2_endpoint():
    raw = os.environ.get("SERMON_R2_ENDPOINT", "")
    try:
        url = urlsplit(raw)
        if (url.scheme == "https" and url.hostname and url.username is None
                and url.password is None and url.path in {"", "/"}
                and url.port != 0 and not set(raw) & set("?#\\")
                and not any(char.isspace() or ord(char) < 32 for char in raw)):
            return raw.rstrip("/")
    except ValueError:
        pass
    raise ValueError("Set SERMON_R2_ENDPOINT to a trusted HTTPS origin in the deployment environment.")


def endpoint_fingerprint():
    return hashlib.sha256(os.environ.get("SERMON_R2_ENDPOINT", "").rstrip("/").encode("utf-8")).hexdigest()


def credentials_present():
    return {
        "drive": bool(os.environ.get("SERMON_DRIVE_CREDENTIALS_FILE")),
        "r2": bool(os.environ.get("SERMON_R2_ACCESS_KEY_ID") and os.environ.get("SERMON_R2_SECRET_ACCESS_KEY")),
    }


def validate_settings(data):
    if not isinstance(data, dict) or set(data) != set(DEFAULTS):
        raise ValueError("Submit all storage settings.")
    result = {}
    for name, defaults in DEFAULTS.items():
        group = data[name]
        if not isinstance(group, dict) or set(group) - set(defaults):
            raise ValueError("Unrecognised storage setting.")
        result[name] = values = {}
        for key, default in defaults.items():
            value = group.get(key, default)
            if type(value) is not type(default) or isinstance(value, str) and len(value) > 1024:
                raise ValueError("Invalid value for " + key.replace("_", " ") + ".")
            values[key] = value.strip() if isinstance(value, str) else value
        if name in PROVIDERS:
            directory_parts(values["directory"], "2026-12-06")
            if not 1 <= values["attempts"] <= 6:
                raise ValueError("Choose between 1 and 6 upload attempts.")
            if values["existing"] not in {"skip_identical", "conflict"}:
                raise ValueError("Choose skip identical or report existing files as conflicts.")
            patterns = [item.strip() for item in values["patterns"].split(",") if item.strip()]
            if not patterns or len(patterns) > 32:
                raise ValueError("Enter 1 to 32 filename patterns.")
            for pattern in patterns:
                component(pattern)
    drive, r2, operations = (result[name] for name in ("drive", "r2", "operations"))
    for key in ("shared_drive", "parent"):
        if (drive[key] or drive["enabled"]) and not re.fullmatch(r"[\w-]{1,200}", drive[key], re.ASCII):
            raise ValueError("Enter valid Shared Drive and parent folder IDs.")
    path_parts(r2["prefix"])
    if r2["enabled"]:
        r2_endpoint()
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", r2["bucket"]):
            raise ValueError("Enter a valid S3 bucket name.")
        if not re.fullmatch(r"[a-z0-9-]{1,64}", r2["region"]):
            raise ValueError("Enter a valid S3 region.")
    if not 0 <= operations["retention_days"] <= 3650 or not 0 <= operations["reconcile_hours"] <= 8760:
        raise ValueError("Enter a valid retention period or reconciliation interval.")
    if operations["manifest_key"]:
        object_key(*path_parts(operations["manifest_key"]))
    if operations["manifest"] and (not r2["enabled"] or not operations["manifest_key"]):
        raise ValueError("Enable R2 and choose a manifest object key.")
    if operations["reconcile_hours"] and not (drive["enabled"] and r2["enabled"]):
        raise ValueError("Enable both providers before scheduling reconciliation.")
    return result
