import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from sermon_transcribe import cleanup, convert

try:
    from sermon_transcribe import cli
except ModuleNotFoundError as error:
    if error.name not in {"faster_whisper", "ctranslate2"}:
        raise
    cli = None


class BatchOutputCollisionTests(unittest.TestCase):
    def check_collision(self, command, worker_name, extension, *options):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "input"
            output = root / "output"
            sources = [inputs / month / f"sermon{extension}" for month in ("november", "december")]
            for source in sources:
                source.parent.mkdir(parents=True)
                source.write_bytes(b"original")
            argv = [
                command.__name__, "--input", str(inputs), "--output", str(output),
                "--recursive", "--reprocess", *options,
            ]
            stderr = StringIO()
            with patch.object(sys, "argv", argv), patch.object(command, worker_name) as worker:
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as result:
                    command.main()
                worker.assert_not_called()
            self.assertEqual(result.exception.code, 2)
            self.assertIn(str(output / "sermon"), stderr.getvalue())
            for source in sources:
                self.assertIn(str(source), stderr.getvalue())
                self.assertEqual(source.read_bytes(), b"original")
            self.assertFalse(output.exists())

    @unittest.skipIf(cli is None, "Whisper dependencies are required")
    def test_transcription_rejects_conflicts_before_loading_model(self):
        self.check_collision(cli, "build_model", ".wav")

    def test_parallel_conversion_rejects_conflicts_before_running_ffmpeg(self):
        self.check_collision(convert, "run_ffmpeg", ".wav", "--jobs", "2")

    def test_cleanup_rejects_conflicts_before_renaming_inputs(self):
        with patch.dict(cleanup.os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            self.check_collision(cleanup, "AIClient", ".txt")
