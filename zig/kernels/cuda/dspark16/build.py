"""Build the explicitly supplied, pinned ALDRISE source subset. No network activity."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
REV = "42ec68eb1f2b355607295fce34aa164dd73631bd"


def stage(repo, dest):
    for row in (ROOT / "source.sha256").read_text().splitlines():
        digest, name = row.split()
        data = (repo / "src" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Use Aldrise/aldrise-qwen4-spark at {REV}. Unexpected source {name}")
        target = dest / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
    subprocess.run([sys.executable, ROOT / "prepare.py", dest, dest], check=True)


def build(nvcc, repo, archive):
    version = subprocess.check_output([nvcc, "--version"], text=True)
    if "release 13." not in version:
        raise ValueError("DSpark-16 needs CUDA 13.x")
    with tempfile.TemporaryDirectory(prefix="dspark16-") as work:
        out = Path(work)
        stage(repo, out)
        flags = ["-std=c++17", "-O3", "-Xcompiler=-fPIC,-fvisibility=hidden", "-I" + work]
        loader = out / "loader.o"
        engine = out / "ds16.o"
        subprocess.run([nvcc, *flags, "-c", out / "q4_weight_loader.cpp", "-o", loader], check=True)
        subprocess.run([nvcc, *flags, "-arch=sm_121a", "-c", ROOT / "ds16.cu", "-o", engine], check=True)
        subprocess.run(["ar", "rcs", archive, engine, loader], check=True)


if __name__ == "__main__":
    build(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
