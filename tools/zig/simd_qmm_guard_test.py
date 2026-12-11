"""Execute the shader's half-eligibility block on the host; device output checks are separate."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class GuardTest(unittest.TestCase):
    def test_shader_eligibility(self):
        root = Path(__file__).resolve().parents[2]
        source = (root / 'zig/kernels/metal/core/simd_qmm.metal').read_text()
        start = source.index('    int e = 0;')
        block = source[start:source.index('    const int t =', start)]
        program = r'''
#include <algorithm>

#include <cstdint>

#include <cstdio>
using std::min;
using std::max;
using uint = uint32_t;
uint flag(int fn, int min_ex, int max_ex) {
BLOCK
  return fl;
}
int main() {
  int bad = 0;
  auto check = [&](int fn, int lo, int hi, uint want) {
    uint got = flag(fn, lo, hi);
    if (got != want) {
      std::printf("fn=%d min=%d max=%d got=%08x want=%08x\n", fn, lo, hi, got, want);
      ++bad;
    }
  };
  check(1, 1000, -1000, 0x45800000u);
  check(0, 1000, -1000, 0);
  for (int ex = -126; ex <= 127; ++ex) {
    int shift = max(0, -14 - ex);
    uint want = shift <= 20 && ex + shift <= 15 ? uint(139 - shift) << 23 : 0;
    check(1, ex, ex, want);
    check(0, ex, ex, 0);
  }
  check(1, -110, -110, 0);
  check(1, -110, 0, 0);
  check(1, -34, -5, uint(119) << 23);
  check(1, -35, -5, 0);
  return bad ? 1 : 0;
}
'''.replace('BLOCK', block)
        cache = root / '.zig-cache'
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='sq-guard-', dir=cache) as tmp:
            cpp, exe = Path(tmp) / 'guard.cpp', Path(tmp) / 'guard'
            cpp.write_text(program)
            subprocess.run(['c++', '-std=c++17', str(cpp), '-o', str(exe)], check=True, capture_output=True)
            result = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == '__main__':
    unittest.main()
