# Audio Transcription with Whisper

A powerful audio transcription application designed for processing sermon recordings, built with faster-whisper. Transcribe audio using CPU or GPU acceleration, then automatically clean and summarize transcripts using AI.

## Features

- **High-Quality Transcription**: Uses OpenAI's Whisper model via faster-whisper for accurate speech-to-text
- **CPU & GPU Support**: Runs on CPU for accessibility or GPU (CUDA) for speed
- **AI-Powered Cleanup**: Automatically formats raw transcripts into readable paragraphs and sentences
- **Intelligent Summaries**: Generates concise summaries of transcribed content
- **Web Interface**: User-friendly Flask web application for easy file uploads and management
- **Audio Conversion**: Normalize and convert audio files to M4A or FLAC formats
- **Batch Processing**: Process multiple files or entire directories at once
- **Docker Support**: Easy deployment with Docker and docker-compose

## Requirements

### For Transcription:
- Python 3.11+
- faster-whisper
- ffmpeg
- (Optional) NVIDIA GPU with CUDA support for faster processing

### For Cleanup & Summaries:
- **Anthropic API Key** (required) - Currently supports Claude models
- Support for additional LLM providers coming soon

## Quick Start

### Web Interface (Recommended)

1. **Copy `.env.example` to `.env` and configure:**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys and settings
   ```

2. **Start with Docker Compose:**
   ```bash
   # CPU mode (default)
   docker compose up -d

   # GPU mode (requires NVIDIA GPU)
   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
   ```

3. **Access the web interface:**
   ```
   http://localhost:5000
   ```

Use **Reprocess** in the job actions menu to retranscribe the audio, clean and summarise the saved transcript with AI, or run both steps in order. AI cleanup uses the active provider in **Settings**.

Open **Add recording** on **Recent sermons**. Choose an audio file, transcript file, or server folder, then check the expected outputs and deliveries before queueing. For audio, choose **Transcript only** or **Transcript and summary** and select M4A and FLAC independently. Open a sermon to review its **Overview**, **Transcript**, **Files**, or **Delivery**.

Transcript uploads accept UTF-8 text files up to 8 MiB each. Audio uploads support up to 4 GiB per recording.

Under **Recent sermons**, tick the completed sermons you want to delete and choose **Delete selected**. **Select all visible completed jobs** selects the current search and filter results. Selections are kept when you change filters. Confirming deletion removes each job's uploaded or imported files and its outputs from the server.

Use **Download all** on a completed job to save its output files as a ZIP. To download several sermons in one ZIP, tick up to 10 completed jobs and choose **Download selected**. Each sermon has its own folder inside the archive.

### Process a server folder

To enable the **Server folder** source, mount your staging directory into the app container and set `SERMON_FOLDER_ROOT` to its path inside the container. A read-only mount is sufficient. For example, mount `/mnt/user/sermons/staging` as `/sermons` on Unraid and set `SERMON_FOLDER_ROOT=/sermons`. A Docker Compose override can supply the same settings:

```yaml
services:
  audio-transcribe-web:
    environment:
      SERMON_FOLDER_ROOT: /sermons
    volumes:
      - /mnt/user/sermons/staging:/sermons:ro
```

In **Add recording**, choose **Server folder** and navigate to a month such as `2026/01`. The scan lists that folder's sermons and groups files with the same base name. Check individual sermons or use **Select all sermons**. An action is available when every selected sermon has the source it needs.

| Action | Required source | Files written |
| --- | --- | --- |
| Fully reprocess WAVs | WAV | Transcript, timestamps JSON, summary, M4A, and FLAC |
| Transcribe WAVs only | WAV | Raw transcript and timestamps JSON |
| Regenerate transcriptions | WAV | Transcript and timestamps JSON. With AI cleanup enabled, also regenerates the summary. |
| Regenerate summaries | Saved transcript `<name>.txt` | Copy of the transcript and a new summary |

WAVs are copied into the app's upload storage. A summary job also imports a matching WAV when one is available, so you can retranscribe it later. Results go into the standard output folder, and AI actions use the active provider in **Settings**.

Folder jobs appear under **Recent sermons** with the same **⋮** menu as uploaded jobs. Review or edit the transcript, preview the available outputs, reprocess, or download the ZIP. Review, reprocessing, and deletion operate on the app's job files. If you use rclone, download the reviewed outputs before uploading them to your destination.

## Configuration

### Environment Variables (.env)

Set both `AUTH_USERNAME` and `AUTH_PASSWORD` for authenticated access. Leave both empty only for local open access. The web app refuses to start if only one is set.

```bash
# Authentication (REQUIRED for public deployment)
# IMPORTANT: Set strong credentials if exposing via Cloudflare Tunnel or externally
AUTH_USERNAME=admin
AUTH_PASSWORD=your_secure_password_here

# API Keys
HF_TOKEN=your_huggingface_token          # Optional, helps avoid rate limits
ANTHROPIC_API_KEY=your_anthropic_key     # Required for cleanup/summary features

# Whisper Model Settings
WHISPER_MODEL=base                        # Options: tiny, base, small, medium, large-v3
WHISPER_DEVICE=cpu                        # Options: cpu, cuda, auto
WHISPER_LANGUAGE=en                       # Or leave empty for auto-detection

# Claude Model for Cleanup
CLAUDE_MODEL=claude-sonnet-4-5-20250929  # Default Claude model

# Storage Directories (customize for your setup)
UPLOAD_DIR=./uploads
OUTPUT_DIR=./output
MODEL_CACHE_DIR=./model_cache
```

### Model Selection

**CPU Mode** (slower, but works everywhere):
- `tiny` - Fastest, least accurate (~75MB)
- `base` - Good balance (default, ~145MB)
- `small` - Better accuracy (~465MB)

**GPU Mode** (requires NVIDIA GPU):
- `medium` - High quality (~1.5GB)
- `large-v3` - Best quality (~2.9GB, default for GPU)

## Storage and distribution

The web app can archive processed sermons in a Google Workspace Shared Drive and distribute selected files directly to Cloudflare R2. Providers, automatic distribution, scheduled reconciliation, manifest generation, and automatic cleanup are off by default. Standalone processing and existing file and ZIP downloads are available with the providers disabled.

### Upgrade a self-hosted deployment

1. Stop the current web container and back up its uploads, outputs, configuration, and deployment secrets. Preserve the existing `/app/uploads`, `/app/output`, and `/app/config` mounts and their contents. With Compose, the host directories are set by `UPLOAD_DIR`, `OUTPUT_DIR`, and `CONFIG_DIR`. With `docker run`, bind-mount the same paths and set `CONFIG_DIR=/app/config`.
2. Rebuild with `docker compose up -d --build`, including your existing CPU or GPU Compose files. For Drive, add `-f docker-compose.storage.example.yml` after the base and any GPU file, or copy that example to a private Compose override. Set `SERMON_DRIVE_CREDENTIALS_HOST_FILE` to the real JSON file on the Docker host if it differs from the example.
3. Set a strong `AUTH_PASSWORD`, keep a stable `SECRET_KEY` in private configuration, and set `SESSION_COOKIE_SECURE=true` when serving over HTTPS. Sign in with the configured account. Open **Settings → Storage destinations**. Each integration can be enabled independently. Save the destination with automatic uploads cleared, test the saved connection, and manually distribute a completed test job. Enable automatic uploads after verifying the test results.
4. SQLite state is created automatically under the existing config mount as `web-jobs.sqlite3`. Previous output directories are imported for downloads and optional manual distribution. Imported jobs are excluded from automatic retention until processed again. Older jobs are never uploaded merely because a provider was enabled.

Use one web process per config volume on a local filesystem that supports SQLite WAL and file locks. An Unraid share should keep the database on local storage with working file locks. Stop the web process before backing up the full config, uploads, and outputs together, or use SQLite's backup API for a live database snapshot. Restore all three mounts together so job paths, checksums, and Drive ID reservations agree with the files. Keep the service account key and S3 secrets backed up separately from public artifacts. An interrupted upload or archive run is queued on restart. An interrupted transcription is marked failed and can be reprocessed using the saved source or summary checkpoint.

### Google Drive

1. Create or select a project in Google Cloud Console and enable the Google Drive API under **APIs & Services**. Create a dedicated service account in **IAM & Admin → Service Accounts**. Create a JSON key and place it in a restricted local directory. Mount it read-only in the container and set `SERMON_DRIVE_CREDENTIALS_FILE` to the in-container path. [Google service account key setup](https://docs.cloud.google.com/iam/docs/keys-create-delete)
2. In Google Drive, add the service account email to a dedicated Shared Drive or grant access to the required archive location if your Workspace policies allow that. For folder and file creation through the Drive API, start with the Shared Drive **Contributor** role (`writer`). For historical source reads only, **Viewer** is sufficient where downloads are permitted. The service account needs to list the configured Shared Drive and read the parent folder. A restrictive Workspace external-sharing policy may require a dedicated Shared Drive accessible to the service account. [Shared Drive permissions](https://developers.google.com/workspace/drive/api/guides/about-shareddrives)
3. Get the Shared Drive ID by opening its root and copying the ID from the URL or the Drive API. Get the destination folder ID from its `/folders/…` URL. Use the Shared Drive ID for both fields when storing directly at its root. Set the IDs in **Storage → Google Drive**, save, and select **Test saved connection**. The test lists the folder and reports the advertised ability to add children. Use a manual upload in a test folder to prove write access.

The OAuth scope grants the service account's token the ability to call Drive methods. The Shared Drive role determines the files and folders the service account can actually access. Archival uses `drive` because it must create files and folders and inspect existing files, including items created by other people. The per-file `drive.file` scope cannot cover that historical inventory. Historical reconciliation opens Drive with `drive.readonly`. Runtime authentication uses the dedicated service account directly. [Drive OAuth scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)

For access errors, confirm that the Drive API is enabled in the service account's project, the file is readable inside the container, the two IDs refer to the same Shared Drive, the key is current, and membership or folder sharing grants access. A missing folder response may indicate either an incorrect ID or restricted access. An organisation policy may restrict creating user-managed service account keys.

### Cloudflare R2

1. In the R2 dashboard, create dedicated S3 credentials with **Object Read & Write** scoped to the target bucket. Set `SERMON_R2_ACCESS_KEY_ID`, `SERMON_R2_SECRET_ACCESS_KEY`, and `SERMON_R2_ENDPOINT` in private deployment configuration. The normal endpoint is `https://ACCOUNT_ID.r2.cloudflarestorage.com`. Use the matching jurisdictional endpoint for a jurisdictional bucket. Supply `SERMON_R2_SESSION_TOKEN` when using temporary credentials. [R2 S3 authentication](https://developers.cloudflare.com/r2/api/tokens/)
2. Enter the existing bucket, region (use `auto` for R2), object key prefix, and folder template in **Storage → Cloudflare R2 / S3**. Save and run the connection test. This tests bucket listing at the chosen prefix. Distribute a completed test job to verify object write and read access.

The app uses bucket listing, object HEAD and PUT, multipart initiation, part upload, completion and abort, and object GET for manifest comparison. It needs no account- or bucket-administration privileges. Standard bucket-scoped Object Read & Write credentials grant broader object write access than the app uses. Where narrower authorization is needed, use temporary credentials scoped to the required actions and object paths or prefixes. Include the manifest key when granting prefix-restricted access. Temporary credentials require rotation before expiry. Treat IP restrictions as provider- and credential-specific, verify their enforcement against the S3 credentials in use, and apply network egress controls where needed. [R2 temporary credentials](https://developers.cloudflare.com/r2/examples/authenticate-r2-temp-credentials/)

The endpoint is a trusted HTTPS origin configured by the deployer. Set it to the provider's S3 API endpoint and retain certificate validation. The Storage form has no endpoint or credential fields. S3-compatible servers must support conditional PUT and conditional multipart completion for safe creates. For signature or access failures, check the endpoint, region, exact bucket spelling, key pair, session token, expiry, and bucket scope. HTTP 403 can also mean that the credential cannot list the configured prefix or check whether an object is present. [R2 conditional operations](https://developers.cloudflare.com/r2/api/s3/conditional-operations/)

### Processing and file selection

Upload a WAV and keep the existing M4A, FLAC, and AI summary options selected for the full workflow. Enter the recording date for each upload when needed. Recognised filename dates include `2026-12-06`, `2026_12_06`, `2026.12.06` and `20261206`. Date-based destinations require an unambiguous recording date. If the app cannot infer one, enter it on the job's **Distribution** page and retry. The date is locked after an upload attempt may have committed.

-  Folder templates append the original generated filename to a path using `{year}`, `{month}`, and `{day}`. With prefix `sermons` and template `{year}/{month}`, a recording dated 6 December 2026 can produce `sermons/2026/12/sermon.m4a`. Leave the directory template empty to place files directly under the configured Drive parent or R2 prefix.
-  File patterns are comma-separated, case-insensitive shell globs. Drive defaults to `*.wav,*.m4a,*.flac,*.txt,*.json` across the recorded final artifacts. When cleanup produces a final transcript, the intermediate timestamped text stays local. The final timestamps JSON remains eligible. R2 defaults to `*.m4a,*_summary.txt`. ZIPs are created for downloads on demand.
-  **Distribution** lists the processing stages separately from storage outcomes. Failed requests can be retried per provider against the saved destination and file selection. Files already recorded as uploaded or verified identical are skipped during that retry. Credentials are read from the current deployment. Keep the R2 endpoint stable while uploads are pending or being retried. Reprocessing generates a new set of results and may encounter destination conflicts if files changed. If you trimmed a recording in the review screen, upload the edited audio as a new source to distribute a consistent set of artifacts.
-  Both providers default to skipping verified identical files and reporting differing or unverifiable content as a conflict. A stricter existing-file policy can report all existing entries as conflicts. Resolve conflicts by inspecting the existing remote file or using a distinct destination for the new sermon. Drive names are not unique. The app reports ambiguity, reserves Drive IDs before create requests, and serializes storage work in its single worker. Other Drive clients can still create same-name entries concurrently.
-  Drive checks file size and its published checksum. R2 checks MD5 on transmitted data or individual parts and verifies the committed size and available checksum metadata. A multipart ETag is never interpreted as a full-file MD5. Unverified uploads block automatic local cleanup. For transient errors, the app uses the configured attempt count with exponential delays and respects bounded provider retry delays.
-  Local retention is measured from processing or the last successful distribution stage, whichever is later. A value of zero keeps files indefinitely. Cleanup only touches managed job directories after all enabled providers have succeeded or legitimately skipped, and all uploaded files have been verified. Incomplete jobs are retained. The dashboard indicates expiration. Regenerate expired files by uploading the original source again.

### Historical reconciliation

Enable both providers, then use **Storage → Historical archive**. Start with **Check archive**, optionally entering a year such as `2026` or a month such as `2026/12`. Blank scans the configured Drive parent recursively. The check shows counts, source paths, destination keys, and estimated transfer bytes. It only lists and compares remote data. A legacy R2 object with no comparable checksum is reported as existing and unverified. Duplicate Drive paths and mismatches are flagged for review.

Choose **Synchronise missing files** to copy only absent objects, using the configured R2 prefix and the relative Drive path. This preserves historical layout without applying the new-upload folder template. A retry reruns the scoped check and copies the remaining missing files. Existing objects are preserved. Drive shortcuts and native Workspace documents are ignored. Transfers use bounded chunks and one app-managed temporary file per transfer. Allow enough free disk space for the largest selected file, up to 32 GiB. An inventory is limited to 50,000 entries per provider per run. Use smaller scopes for larger archives. Setting a nonzero reconciliation interval enables in-app missing-file synchronisation. Only one archive or manifest operation runs at a time.

### Media manifest

Enable manifest generation and choose an object key such as `sermons/manifest.json`. Use **Regenerate manifest** for a manual refresh. Successful R2 distribution or reconciliation can refresh the manifest automatically. It inventories actual R2 audio under the configured prefix and links an M4A to a single same-folder `_summary.txt` with a matching stem. A missing or ambiguous summary produces `null`. The generic JSON schema uses `version: 1` and a `media` array ordered by object key. Each record has `path`, `filename`, `size` in bytes, `modified` in ISO 8601 where available, and `summary_path`. It contains no transcript text, Drive identifiers, or credentials. An update uses a conditional write and preserves objects the app does not own.

## Command Line Usage

### Local Transcription

The transcription, cleanup, and conversion commands reject batches that would write more than one result to the same path. Run conflicting inputs in separate batches with separate output directories.

Run the CLI directly from source:

```bash
PYTHONPATH=src python3 -m sermon_transcribe \
    --input /path/to/audio_or_dir
```

Common options:
- `--convert-flac` - Convert input WAV files to FLAC before transcription
- `--language en` - Force a language, otherwise auto-detect
- `--model-cache ./model_cache` - Control where the model is cached
- `--raw-suffix _raw` - Control the raw transcript filename suffix
- `--no-skip-existing` - Re-run transcription even if outputs exist
- `--reprocess` - Force reprocessing and overwrite outputs

### Cleanup Transcripts

Clean up `.txt` transcripts into paragraphs and sentences with minimal edits, then generate a summary:

```bash
ANTHROPIC_API_KEY=your_key_here \
PYTHONPATH=src python3 -m sermon_transcribe.cleanup \
    --input /path/to/transcripts_or_dir
```

Outputs:
- Raw transcript: `*_raw.txt` (original is renamed on first cleanup run)
- Cleaned transcript: `*.txt` (same base name, no suffix)
- Summary: `*_summary.txt`

The cleaned transcript opens with an AI disclaimer. The summary file starts with the overview and includes the Bible references.

Common options:
- `--output /path/to/cleaned` - Write cleaned files elsewhere
- `--suffix _cleaned` - Add a suffix to cleaned filenames (default: none)
- `--raw-suffix _raw` - Set the suffix for original transcripts
- `--summary-suffix _summary` - Change the summary filename suffix
- `--model claude-sonnet-4-5-20250929` - Select a Claude model
- `--no-skip-existing` - Re-run cleanup even if cleaned output exists
- `--reprocess` - Re-run cleanup even if a cleaned file already exists
- `--recursive` - Scan subdirectories

### Audio Conversion

Normalize WAV files to -20 LUFS and convert to M4A:

```bash
./run.sh convert --input /path/to/wav_or_dir --output /path/to/m4a_dir
```

Options:
- `--lufs -20` - Set the integrated loudness target
- `--true-peak -1.5` - Set the true peak limit
- `--lra 11` - Set the loudness range
- `--sample-rate 16000` - Set the output sample rate
- `--channels 1` - Set mono output
- `--jobs 2` - Set concurrent conversions
- `--no-skip-existing` or `--reprocess` - Overwrite existing outputs

## Docker Usage

### Build the Image

```bash
# CPU version
docker build -f Dockerfile.cpu -t audio-transcribe:cpu .

# GPU version (requires NVIDIA Container Toolkit)
docker build -f Dockerfile.web -t audio-transcribe:gpu .
```

### Run with Docker

```bash
# Create directories
mkdir -p uploads output model_cache

# CPU mode
docker run --rm \
  -v ./uploads:/app/uploads \
  -v ./output:/app/output \
  -v ./model_cache:/app/model_cache \
  --env-file .env \
  -p 5000:5000 \
  audio-transcribe:cpu

# GPU mode (requires NVIDIA GPU + Container Toolkit)
docker run --rm \
  --gpus all \
  -v ./uploads:/app/uploads \
  -v ./output:/app/output \
  -v ./model_cache:/app/model_cache \
  --env-file .env \
  -p 5000:5000 \
  audio-transcribe:gpu
```

### Using the Helper Script

```bash
# Build and run
./run-web.sh start              # Auto-detect CPU/GPU
./run-web.sh start --cpu        # Force CPU mode
./run-web.sh start --gpu        # Force GPU mode

# View logs
./run-web.sh logs

# Stop
./run-web.sh stop
```

### CLI Operations with Docker

```bash
# Transcribe audio
docker run --rm --gpus all --env-file .env \
  -v "$PWD:/app" \
  -v "$PWD/model_cache:/app/model_cache" \
  audio-transcribe \
  --input /app/path/to/audio_or_dir \
  --model-cache /app/model_cache

# Cleanup transcripts
docker run --rm --env-file .env \
  -v "$PWD:/app" \
  --entrypoint python3 \
  audio-transcribe \
  -m sermon_transcribe.cleanup \
  --input /app/path/to/transcripts_or_dir

# Convert audio
docker run --rm \
  -v "$PWD:/app" \
  --entrypoint python3 \
  audio-transcribe \
  -m sermon_transcribe.convert \
  --input /app/path/to/wav_or_dir \
  --output /app/path/to/m4a_dir
```

## Project Structure

```
.
├── src/sermon_transcribe/     # Main application code
│   ├── webapp.py              # Flask web interface
│   ├── transcription.py       # Whisper transcription logic
│   ├── cleanup.py             # Claude-powered cleanup & summary
│   ├── convert.py             # Audio format conversion
│   └── templates/             # Web UI templates
├── docker-compose.yml         # Docker Compose configuration
├── docker-compose.gpu.yml     # GPU-specific overrides
├── Dockerfile.cpu             # CPU-only Docker image
├── Dockerfile.web             # GPU-enabled Docker image
├── .env.example               # Environment configuration template
├── run-web.sh                 # Helper script for web deployment
└── run.sh                     # Helper script for CLI operations
```

## API Key Setup

### Local llama.cpp server

1. In the web dashboard, open **Settings → Add provider** and choose **OpenAI-compatible (llama.cpp)**.
2. Enter the API base URL, such as `http://192.168.1.20:8080/v1`, using the host and port reachable from the Sermon Transcribe server or Docker container. Enter an API key if your llama.cpp server requires one.
3. Click **Test connection** to load the server's model IDs. Select or enter the ID, save the provider, and enable it.

If Sermon Transcribe runs on another host, configure llama.cpp to listen on your desktop's LAN address.

Set **Thinking** to **On** or **Off** to override thinking for cleanup and summary requests on models that support it. **Server default** uses the server's existing configuration.

The active provider handles transcript cleanup and summaries, including folder jobs. Speech transcription still uses Whisper. You can switch back to OpenRouter by enabling its saved provider.

### AI generation and logs

Transcript cleanup starts at temperature 0.1 and scales the output allowance with each chunk. Final summaries start at temperature 0.2 and 4,096 output tokens. Requests use the advertised context and output limits when available. OpenRouter requests use minimal reasoning for models that advertise reasoning support. Local servers use the existing **Thinking** setting.

The app prefers to summarise the complete transcript when it fits the reported context. With no context information, it uses a 16,000-character threshold. Larger inputs use ordered extraction notes, with a separate consolidation prompt if the notes still need to be shortened.

Summaries use British English and describe the sermon in one or two factual sentences of up to 40 words total.

The model identifies up to five Bible references from the sermon. The app checks citation form, standardises formatting, combines consecutive verses and removes redundant entries.

The app rejects truncated responses and retries with more room or reduced reasoning when supported. It saves a cleaned transcript only after every chunk passes validation. If summary generation alone fails, **Reprocess** defaults to retrying the unfinished summary from the saved transcript.

Run `docker compose logs -f audio-transcribe-web` on the Docker host to see **AI request** and per-stage totals. The logs include finish reasons, retries, duration, and token usage or cost when the provider reports them. The failed job's message is also shown in the dashboard.

**AI summary source** records the source type, filename, character count and SHA-256 digest of the text used for summary generation.

### Anthropic API Key

1. Sign up at [Anthropic Console](https://console.anthropic.com/)
2. Create an API key
3. Add to `.env`:
   ```bash
   ANTHROPIC_API_KEY=sk-ant-api03-...
   ```

### Tests

Run `PYTHONPATH=src python -m unittest discover -s tests -v`. For the full suite, install the web and Whisper dependencies from the [CPU Dockerfile](Dockerfile.cpu), the [storage requirements](requirements-storage.txt), and FFmpeg. Tests use temporary files and mocked storage, AI, and Whisper calls. The web audio test runs FFmpeg against a generated WAV.

### Hugging Face Token (Optional)

1. Sign up at [Hugging Face](https://huggingface.co/)
2. Create an access token
3. Add to `.env`:
   ```bash
   HF_TOKEN=hf_...
   ```

This helps avoid rate limits when downloading models.

## Supported Audio Formats

Input formats:
- WAV
- MP3
- M4A
- FLAC
- Any format supported by ffmpeg

Output formats:
- TXT (transcripts)
- JSON (transcripts with timestamps)
- M4A (converted audio)
- FLAC (converted audio)

## Security & Authentication

### HTTP Basic Authentication

The application includes built-in HTTP Basic Authentication to protect access when deployed publicly (e.g., via Cloudflare Tunnel).

**Setup:**

1. Set credentials in `.env`:
   ```bash
   AUTH_USERNAME=admin
   AUTH_PASSWORD=your_very_secure_password_here
   ```

2. When accessing the application, your browser will prompt for username and password.

**Important Security Notes:**

- ⚠️ **Always set AUTH_USERNAME and AUTH_PASSWORD for public deployments**
- ⚠️ Use a strong, unique password (recommended: 20+ characters, mix of letters, numbers, symbols)
- ⚠️ If credentials are not set, the application runs in OPEN ACCESS mode (suitable only for private networks)
- ✅ The password is hashed using Werkzeug's secure password hashing (PBKDF2)
- ✅ Authentication is enforced on all routes (pages and API endpoints)

**For Cloudflare Tunnel Users:**

When exposing through Cloudflare Tunnel, the application is fully secured with HTTP Basic Auth. Users will need to log in before accessing any functionality.

**Changing Password:**

1. Update `AUTH_PASSWORD` in `.env`
2. Restart the container: `docker compose restart`

## Troubleshooting

### GPU Not Detected

```bash
# Verify NVIDIA GPU is available
nvidia-smi

# Test GPU in Docker
docker run --rm --gpus all nvidia/cuda:12.0.0-base-ubuntu22.04 nvidia-smi

# Check ctranslate2 CUDA support
docker run --rm --gpus all audio-transcribe \
  python3 -c "import ctranslate2; print('CUDA devices:', ctranslate2.get_cuda_device_count())"
```

### Model Download Issues

- Ensure internet connectivity
- Add HuggingFace token to `.env` to avoid rate limits
- Check disk space (models can be 500MB - 3GB)
- Models are cached in `MODEL_CACHE_DIR` (default: `./model_cache`)

### Memory Issues

For CPU mode with limited RAM, use smaller models:
```bash
WHISPER_MODEL=tiny  # or base
```

### Web Interface Not Loading

- Check logs: `docker compose logs -f`
- Verify port 5000 is not in use: `netstat -tulpn | grep 5000`
- Ensure `.env` file exists and is configured
- Check that templates directory exists: `ls -la src/sermon_transcribe/templates/`

## Performance

Typical transcription speeds (1 hour of audio):

| Hardware | Model | Time |
|----------|-------|------|
| CPU (8 cores) | base | ~30-60 min |
| CPU (8 cores) | small | ~60-120 min |
| GPU (RTX 3080) | large-v3 | ~5-10 min |
| GPU (RTX 3080) | medium | ~3-5 min |

*Actual performance varies based on audio quality, language, and hardware.*

## Roadmap

- [ ] Support for additional LLM providers (OpenAI, local models)
- [ ] Speaker diarization (identify different speakers)
- [ ] Multiple output formats (SRT, VTT subtitles)
- [ ] REST API for programmatic access
- [ ] Batch job queuing and management
- [ ] Audio preprocessing options
- [ ] Custom vocabulary/terminology support

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

[Add your license here]

## Acknowledgments

- Built with [faster-whisper](https://github.com/guillaumekln/faster-whisper)
- Powered by [OpenAI Whisper](https://github.com/openai/whisper)
- AI cleanup by [Anthropic Claude](https://www.anthropic.com/)
