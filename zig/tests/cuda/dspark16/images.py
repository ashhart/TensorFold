"""Extract the production archive's GB10 cubin. Compile pristine ring attention as a separate oracle."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
kernels = here.parents[2] / "kernels" / "cuda" / "dspark16"
sys.path.insert(0, str(kernels))
sys.dont_write_bytecode = True
import build

nvcc, repo, archive, image, control = map(Path, sys.argv[1:])
with tempfile.TemporaryDirectory(prefix="tf-ds16-contract-") as tmp:
    work = Path(tmp)
    subprocess.run([nvcc.with_name("cuobjdump"), "-xelf", "all", archive.resolve()], cwd=work, check=True)
    cubin, = work.glob("*.cubin")
    image.write_bytes(cubin.read_bytes())
    build.stage(repo, work)
    # Revert only the attention edit using the exact source bytes validated by stage.
    header = "q4_arch_kernels.cuh"
    raw = (repo / "src" / header).read_bytes()
    line = hashlib.sha256(raw).hexdigest() + "  " + header
    if line not in (kernels / "source.sha256").read_text().splitlines():
        raise ValueError("Pristine attention digest changed")
    (work / header).write_bytes(raw)
    text = raw.decode()
    name = "q4_draft_attn_bf16_splitk_gqa8_ring_k"
    pos = text.index(name + "(")
    body = text[text.rindex("__global__", 0, pos):text.index("\n}", pos) + 2]
    call = "eng_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);"
    if body.count(call) != 1:
        raise ValueError("No unique probability-times-value MMA in ring attention")
    # Force half accumulation between 16-key tiles in a separate control, at origin zero.
    narrow = "".join(f"o{i}[d] = __half2float(__float2half_rn(o{i}[d]));" for i in range(4))
    bad = body.replace(name, "tf_ds16_half").replace(call, call + narrow)
    oracle = work / "oracle.cu"
    oracle.write_text('#include <stdexcept>\n#include <cublas_v2.h>\n#include "q4_arch_kernels.cuh"\n'
                      'using namespace q4_eng;\nextern "C" ' + bad)
    subprocess.run([nvcc, "-std=c++17", "-arch=sm_121a", "-O3", "-cubin", oracle, "-o", control], check=True)
