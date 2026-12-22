"""The relocated image fixture still carries a real PNG whose bytes the generator reproduces exactly."""
import importlib.util
import struct
from pathlib import Path
import unittest

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "evidence"
PNG = FIXTURES / "synthetic-image-input.png"


def _generator():
    spec = importlib.util.spec_from_file_location(
        "synthetic_image_fixture", Path(__file__).resolve().parents[1] / "lfm3" / "synthetic_image.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CommittedImageFixtureTests(unittest.TestCase):
    def test_png_is_a_filter_zero_rgb_raster_of_the_pinned_size(self):
        data = PNG.read_bytes()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", data[16:29])
        self.assertEqual((width, height), (50, 34))
        self.assertEqual((depth, colour, interlace), (8, 2, 0))

    def test_png_is_exactly_what_the_generator_writes(self):
        self.assertEqual(PNG.read_bytes(), _generator().png())


if __name__ == "__main__":
    unittest.main()
