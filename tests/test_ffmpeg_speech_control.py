import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import ffmpeg_speech_control as control


class SpeechControlTests(unittest.TestCase):
    def run_cli(self, src, dst):
        args = ["speed", "--input", str(src), "--output", str(dst)]
        with patch.object(sys, "argv", args), patch.object(control, "check_ffmpeg_availability"):
            control.main()

    def test_partial_failure_keeps_existing_file_and_processes_remaining_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            dst = src / "output"
            dst.mkdir()
            (src / "bad.wav").touch()
            (src / "good.wav").touch()
            existing = dst / "bad_speed_1.0.wav"
            existing.write_bytes(b"old")

            def convert(command, check):
                output = Path(command[-1])
                output.write_bytes(b"converted")
                if Path(command[command.index("-i") + 1]).name == "bad.wav":
                    raise subprocess.CalledProcessError(1, command)

            with patch.object(control.subprocess, "run", side_effect=convert):
                with self.assertRaises(SystemExit) as error:
                    self.run_cli(src, dst)
            self.assertNotEqual(error.exception.code, 0)
            self.assertEqual(existing.read_bytes(), b"old")
            self.assertEqual((dst / "good_speed_1.0.wav").read_bytes(), b"converted")
            self.assertEqual(len(list(dst.iterdir())), 2)

    def test_missing_input_does_not_create_the_source_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "absent"
            with self.assertRaises(SystemExit) as error:
                self.run_cli(src, src / "output")
            self.assertNotEqual(error.exception.code, 0)
            self.assertFalse(src.exists())
