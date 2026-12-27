import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "grpo" / "prepare_data.py"


class PrepareDataTest(unittest.TestCase):
    def test_prompt_features_follow_the_exported_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "grpo" / "data"
            data.mkdir(parents=True)
            (root / "examples").mkdir()
            (data / "sample_syn_text.txt").write_text("今天天气非常好。\n" * 2, encoding="utf-8")
            prompts = root / "examples" / "corner.jsonl"
            rows = [
                {"uttid": key, "prompt_text": "示例", "prompt_speech": "clips/speaker.v1.wav"}
                for key in ("0", "take.2")
            ]
            prompts.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(
                [str(SCRIPT.parents[1]), env.get("PYTHONPATH", "")]
            )
            subprocess.run([sys.executable, str(SCRIPT)], cwd=root, check=True, env=env)

            output = (data / "0.jsonl").read_text(encoding="utf-8").splitlines()
            items = [json.loads(line) for line in output]
            self.assertEqual({row["uttid"].split("--")[0] for row in items}, {"0", "take.2"})
            for item in items:
                key = item["uttid"].split("--")[0]
                self.assertEqual(item["prompt_speech"], "clips/speaker.v1.wav")
                for feature in ("prompt_speech_token", "prompt_speech_feat", "embedding"):
                    self.assertEqual(Path(item[feature]), Path("grpo/data") / feature / f"{key}.npy")
