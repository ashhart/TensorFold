"""Adapt the pinned ALDRISE CUDA headers in a private build directory."""
from pathlib import Path
import sys
src = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(exist_ok=True)
core = (src / 'q4_core_kernels.cuh').read_text()
assert core.count("exit(1);") == 2
core = core.replace('exit(1);', 'throw std::runtime_error("ALDRISE CUDA launch failed");')
(out / 'q4_core_kernels.cuh').write_text(core)
arch = (src / 'q4_arch_kernels.cuh').read_text()
first = arch.index("q4_draft_attn_bf16_splitk_gqa8_ring_k(")
last = arch.index("const int ctx_lo1", first)
last = arch.index(";", last) + 1
part = arch[first:last]
# A resumed lane can have a truncated drafter cache. Keep absolute RoPE positions.
assert part.count('max(0, anchor_pos +') == 3
part = part.replace('max(0, anchor_pos +', 'max(d_anchor_pos[1], anchor_pos +')
(out / 'q4_arch_kernels.cuh').write_text(arch[:first]+part+arch[last:])
