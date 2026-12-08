"""Presentation data for the sermon library, detail page and intake preview."""

import re
from datetime import date
from pathlib import Path

from sermon_transcribe.distribution import ACTIVE
from sermon_transcribe.storage_config import PROVIDERS, component, directory_parts, matches, path_parts, sermon_date

PROCESSING_ACTIVE = {"queued", "processing", "cancelling"}
DELIVERY_ISSUES = {"partial", "conflict", "failed"}
MEDIA_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".txt"}
ARTIFACT_LABELS = {
    "original": "Original recording",
    "text": "Transcript",
    "raw": "Original transcript",
    "json": "Timestamps",
    "summary": "Summary",
    "m4a": "M4A",
    "flac": "FLAC",
}


def sermon_metadata(job):
    filename = Path(job.get("original_filename") or job.get("filename") or "Sermon").name
    recorded = job.get("sermon_date") or sermon_date(filename=filename)
    try:
        recorded = date.fromisoformat(recorded)
    except ValueError:
        recorded = None
    basename = Path(filename).stem if Path(filename).suffix.lower() in MEDIA_SUFFIXES else filename
    title = job.get("title") or filename
    speaker = job.get("speaker_initials", "")
    dated = re.fullmatch(r"[0-9]{4}[-_.]?[0-9]{2}[-_.]?[0-9]{2}[_ ]+(.+)", basename)
    if dated:
        body = dated[1]
        initials = re.fullmatch(r"(.+)_([A-Z]{2,5})", body)
        if initials:
            body = initials[1]
        passage = re.fullmatch(r"((?:[1-3][ _-]?)?[A-Za-z]+(?:[ _-][A-Za-z]+)*)[-_ ]([0-9]+)v([0-9]+)(?:-([0-9]+)(?:v([0-9]+))?)?", body)
        if passage:
            book, chapter, verse, end, end_verse = passage.groups()
            name = re.sub(r"^([1-3])(?=[A-Za-z])", r"\1 ", re.sub(r"[_-]", " ", book))
            tail = f"–{end}:{end_verse}" if end_verse else f"–{end}" if end else ""
            parsed = f"{name} {chapter}:{verse}{tail}"
        elif re.fullmatch(r"[A-Za-z]+(?:[ _-][A-Za-z]+)*", body):
            parsed = re.sub(r"[_-]", " ", body)
        else:
            parsed = ""
        if parsed:
            title = job.get("title") or parsed
            speaker = speaker or (initials[2] if initials else "")
    elif re.fullmatch(r"[A-Za-z]+(?:[ _-][A-Za-z]+)+", basename):
        title = job.get("title") or re.sub(r"[_-]", " ", basename)
    return {"title": title, "speaker": speaker, "recorded": recorded.isoformat() if recorded else "",
            "recorded_label": f"{recorded.day} {recorded.strftime('%b %Y')}" if recorded else ""}


def sermon_status(job, settings):
    processing = job.get("status", "queued")
    delivery = {}
    for name, label in PROVIDERS.items():
        stage = job.get("distribution", {}).get(name, {})
        if not stage and not settings.get(name, {}).get("enabled"):
            continue
        state = stage.get("status", "unrecorded")
        files = stage.get("files", {}).values()
        delivery[name] = {
            "label": label, "status": state,
            "completed": sum(item.get("status") in {"uploaded", "skipped"} for item in files),
            "total": stage.get("total_files", 0),
            "attention": state in DELIVERY_ISSUES or stage.get("manifest") == "failed",
        }
    affected = next((name for name, item in delivery.items() if item["attention"]), "")
    phases = {"transcription": "Transcribing", "audio_conversion": "Converting audio",
              "transcript_processing": "Cleaning transcript", "summary": "Generating summary",
              "validation": "Verifying outputs"}
    running = next((label for key, label in phases.items() if job.get("processing_stages", {}).get(key) == "running"), "")
    return {
        "processing_label": running if processing == "processing" and running else {
            "completed": "Processing complete", "processing": "Processing", "failed": "Processing failed",
            "queued": "Queued", "cancelled": "Cancelled", "cancelling": "Cancelling",
        }.get(processing, processing.capitalize()),
        "delivery": delivery, "affected_provider": affected,
        "needs_attention": bool(affected or job.get("distribution_blocked") or processing in {"failed", "cancelled"}),
        "in_progress": processing in PROCESSING_ACTIVE or any(item["status"] in ACTIVE for item in delivery.values()),
    }


def preview_recording(source, mode, action, options, settings, ai_available, *, recorded="", original=""):
    component(source)
    recorded = sermon_date(recorded, source)
    stem = Path(source).stem
    is_audio = mode == "audio" or mode == "folder" and action != "summaries"
    summary = ai_available and (options["cleanup"] or mode == "folder" and action == "summaries")
    text = stem + ("_timestamps" if mode == "transcript" and options["cleanup"] and not summary else "") + ".txt"
    if is_audio and options["cleanup"] and not summary:
        text = stem + "_timestamps.txt"
    if mode == "folder" and action == "summaries":
        text = source
    outputs = [("text", text)]
    if is_audio:
        outputs.append(("json", stem + ("_timestamps" if options["cleanup"] else "") + ".json"))
        outputs.extend((fmt, f"{stem}.{fmt}") for fmt in ("m4a", "flac") if options["convert_" + fmt])
    if summary:
        outputs.append(("summary", Path(text).stem + "_summary.txt"))
    original = original or (source if is_audio else "")
    if original and mode == "folder":
        original = str(Path(original).with_suffix(".wav"))
    artifacts = ([("original", original)] if original else []) + outputs
    destinations = {}
    if not ai_available and (options["cleanup"] or action == "summaries"):
        return {"source": source, "outputs": [ARTIFACT_LABELS[kind] for kind, _ in outputs],
                "destinations": destinations}
    for provider, label in PROVIDERS.items():
        config = settings[provider]
        if not config["enabled"] or not config["automatic"]:
            continue
        selected = [(kind, filename) for kind, filename in artifacts if matches(filename, config["patterns"])]
        if not selected:
            continue
        try:
            path = [*path_parts(config.get("prefix", "")), *directory_parts(config["directory"], recorded)]
            keys = ["/".join([*path, filename]) for _, filename in selected]
        except ValueError:
            keys = []
        destinations[provider] = {"label": label, "files": [ARTIFACT_LABELS[kind] for kind, _ in selected],
                                  "example": keys[0] if keys else "", "needs_date": not keys}
    return {"source": source, "outputs": [ARTIFACT_LABELS[kind] for kind, _ in outputs],
            "destinations": destinations}


def summary_sections(text):
    sections = []
    heading = "Summary"
    lines = []
    for line in text.strip().splitlines():
        match = re.fullmatch(r"(?:#{1,6}\s*)?(Summary|Overview|Main points|Bible references):?", line.strip(), re.I)
        if match:
            if any(lines):
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = match[1], []
        else:
            lines.append(line)
    if any(lines):
        sections.append((heading, "\n".join(lines).strip()))
    return sections
