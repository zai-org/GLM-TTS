import unittest
from unittest.mock import patch

import torch

from utils import block_mask_util


class BlockMaskTest(unittest.TestCase):
    def test_empty_prefix(self):
        empty = block_mask_util.create_with_cache([172], 0)
        self.assertEqual(empty.shape, (0, 0))
        self.assertEqual(empty.dtype, torch.int32)

    def test_cached_masks_match_direct_construction_and_are_independent(self):
        blocks = [172, 344, 1378]
        for length in (171, 172, 173, 517, 128):
            with self.subTest(length=length):
                expected = block_mask_util.create(blocks, length)
                actual = block_mask_util.create_with_cache(blocks, length)
                self.assertEqual(actual.dtype, torch.int32)
                self.assertTrue(torch.equal(actual, expected))
                actual.zero_()
                self.assertTrue(torch.equal(block_mask_util.create_with_cache(blocks, length), expected))

    def test_only_the_current_streaming_mask_is_retained(self):
        # The prompt length changes the first block between utterances.
        block_mask_util._cached_mask.cache_clear()
        self.addCleanup(block_mask_util._cached_mask.cache_clear)
        with patch.object(block_mask_util, "create", wraps=block_mask_util.create) as build:
            for prompt in (120, 120, 150, 120):
                block_mask_util.create_with_cache([prompt, 172, 344, 1378], 256)
            self.assertEqual([call.args[1] for call in build.call_args_list], [256, 256, 256])


if __name__ == "__main__":
    unittest.main()
