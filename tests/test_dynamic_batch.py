import json
import tempfile
import unittest
from pathlib import Path

from grpo.loaders.dataloader.dynamic_batch import BucketizerPipe


class DynamicBatchTest(unittest.TestCase):
    def test_retained_batches_keep_their_contents(self):
        for buffer_size in (0, 3):
            with self.subTest(buffer_size=buffer_size):
                pipe = BucketizerPipe(["a", "bb", "ccc"], len, batch_size=4, buffer_size=buffer_size)
                batches = list(pipe)
                self.assertEqual(batches, [["a", "bb"], ["ccc"]])

    def test_partial_batch_can_span_multiple_buckets(self):
        pipe = BucketizerPipe(["a", "b", "c"], len, batch_size=2, bucket_size=1)
        self.assertEqual(list(pipe), [["a", "b"], ["c"]])

    def test_oversized_first_sample_does_not_emit_an_empty_batch(self):
        pipe = BucketizerPipe(["long"], len, batch_size=2)
        self.assertEqual(list(pipe), [["long"]])

    def test_train_loader_accepts_prebatched_samples(self):
        from grpo.loaders import loader_lm_rl

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            samples = [{"prompt_speech": "demo.wav", "syn_text": text} for text in ("a", "bb", "ccc")]
            path.write_text("".join(json.dumps(row) + "\n" for row in samples), encoding="utf-8")
            loader = loader_lm_rl.get_train_loader(
                [str(path)], worker=0, max_token_in_batch=4, mode="SFT"
            )
            # Read one epoch without invoking the model-specific collator.
            loader.dataset.datapipe.datapipe.max_epoch = 1
            loader.collate_fn = list
            batches = [[row["syn_text"] for row in batch] for batch in loader]
            self.assertEqual(batches, [["a", "bb"], ["ccc"]])
