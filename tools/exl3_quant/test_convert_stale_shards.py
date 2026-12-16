"""A conversion written into a folder that holds an earlier conversion leaves only its own weight files."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.convert import SafetensorsReader, ShardedSafetensorsWriter


def _write(out_dir: Path, tensors: int) -> list:
    writer = ShardedSafetensorsWriter(out_dir, shard_gib=2048.0 / (1024**3))
    for i in range(tensors):
        writer.add_tensor(f"model.layers.{i}.weight", "F16", (1024,), bytes([i]) * 2048)
    return writer.finalize()


class StaleShardTests(unittest.TestCase):
    def assert_only(self, out_dir: Path, shards: list, indexed: bool) -> None:
        on_disk = {p.name for p in out_dir.glob("*.safetensors")}
        self.assertEqual(on_disk, {p.name for p in shards})
        self.assertEqual((out_dir / "model.safetensors.index.json").is_file(), indexed)

    def test_sharded_run_after_single_file_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            self.assertEqual([p.name for p in _write(out_dir, 1)], ["model.safetensors"])
            shards = _write(out_dir, 3)
            self.assertEqual(len(shards), 3)
            self.assert_only(out_dir, shards, indexed=True)
            self.assertEqual(len(SafetensorsReader(out_dir).tensors), 3)

    def test_single_file_run_after_sharded_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            self.assertEqual(len(_write(out_dir, 3)), 3)
            shards = _write(out_dir, 1)
            self.assert_only(out_dir, shards, indexed=False)
            self.assertEqual(list(SafetensorsReader(out_dir).tensors), ["model.layers.0.weight"])

    def test_fewer_shards_after_more_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            _write(out_dir, 3)
            shards = _write(out_dir, 2)
            self.assertEqual([p.name for p in shards], ["model-00001-of-00002.safetensors",
                                                         "model-00002-of-00002.safetensors"])
            self.assert_only(out_dir, shards, indexed=True)


if __name__ == "__main__":
    unittest.main()
