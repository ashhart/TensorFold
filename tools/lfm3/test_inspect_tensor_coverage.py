import json
import struct
import tempfile
import unittest
from pathlib import Path

import inspect_checkpoint as inspector


class TensorCoverageTests(unittest.TestCase):
    def inspect_layout(self, ranges, data_length):
        header = {f"weight{i}": {"dtype": "U8", "shape": [end - start], "data_offsets": [start, end]}
                  for i, (start, end) in enumerate(ranges)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            encoded = json.dumps(header).encode()
            (root / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(data_length))
            return inspector.inspect(inspector.Local(root))

    def test_rejects_leading_internal_and_trailing_unindexed_bytes(self):
        for ranges, length in (([(2, 4)], 4), ([(0, 2), (4, 6)], 6), ([(0, 2)], 4), ([], 2)):
            with self.subTest(ranges=ranges), self.assertRaisesRegex(inspector.InspectionError, "Unindexed"):
                self.inspect_layout(ranges, length)

    def test_contiguous_and_empty_tensors_are_valid(self):
        result = self.inspect_layout([(2, 4), (2, 2), (0, 2)], 4)
        self.assertEqual(result["tensor_count"], 3)
        self.assertEqual(result["shard_data_lengths"], {"model.safetensors": 4})
        self.assertEqual(self.inspect_layout([(0, 0)], 0)["tensor_count"], 1)

    def test_overlap_remains_an_error(self):
        with self.assertRaisesRegex(inspector.InspectionError, "Overlapping"):
            self.inspect_layout([(0, 3), (2, 4)], 4)


if __name__ == "__main__":
    unittest.main()
