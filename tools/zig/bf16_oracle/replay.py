"""Prove the BF16 carry rule with AnTT, or compare the checked AArch64 Rattle helper to Zig."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def prove(work, library):
    project = {
        "name": "BF16",
        "mounts": {"native": str(library / "native"), "std": str(library)},
        "native-extensions": ["nat", "char", "string"],
    }
    (work / "antt-project.json").write_text(json.dumps(project))
    src = work / "src"
    src.mkdir()
    shutil.copyfile(HERE / "Nearest.antt", src / "Lib.antt")
    cache = work / "cache"
    env = dict(os.environ, ANTT_CACHE_DIR=str(cache))
    limits = ["--step-limit", "1000000000", "--memory-limit", "4GiB", "-j", "2"]
    subprocess.run(["antt", "check", *limits, src], env=env, timeout=180, check=True)
    result = subprocess.run(
        ["antt-core", "--kernel", "both", "--allow-native-ext", "nat,char,string",
         *limits, "--show", "BF16.nearest", cache],
        env=env, timeout=180, check=True, text=True, stdout=subprocess.PIPE,
    )
    print(result.stdout, end="")
    lines = result.stdout.strip().splitlines()
    if [s for s in lines if s.startswith("kernel:")] != ["kernel: new", "kernel: proved"]:
        raise ValueError("incomplete kernel replay")
    if lines[-1] != "passed" or not any(
        line.startswith('"BF16.nearest" :') and next_line.startswith("-- it rests on ")
        and next_line.endswith("axioms: none") for line, next_line in zip(lines, lines[1:])
    ):
        raise ValueError("missing axiom-free BF16.nearest")


def checked_words(build):
    facts = json.loads((build / "facts.json").read_bytes())
    if (build / "input.rt").read_bytes() != (HERE / "nearest.rt").read_bytes():
        raise ValueError("validator source mismatch")
    if facts["image"] != hashlib.sha256((build / "app").read_bytes()).hexdigest():
        raise ValueError("validator ELF mismatch")
    (helper,) = [row for row in facts["functions"] if row[0] != facts["first"]]
    fid, _, words = helper
    if not words or type(fid) is not int:
        raise ValueError("invalid helper")
    return f"app_{fid}", struct.pack(f"<{len(words)}I", *words)


def replay(work):
    def run(*cmd, capture=False):
        return subprocess.run(cmd, check=True, timeout=900, cwd=work, text=True, capture_output=capture)

    if run("zig", "version", capture=True).stdout.strip() != (ROOT / ".zig-version").read_text().strip():
        raise ValueError("use the repository Zig version")
    build = work / "checked"
    run("rattle-validate", HERE / "nearest.rt", build)
    symbol, code = checked_words(build)
    run("rattle-linux", "--experimental", "--emit", "asm", HERE / "nearest.rt", "-o", work / "nearest.s")
    run("gcc", "-c", "nearest.s", "-o", "original.o")
    run("objcopy", "--redefine-sym", "main=rattle_main", "--redefine-sym",
        f"{symbol}=rt_nearest", "original.o", "renamed.o")
    run("objcopy", "--globalize-symbol=rt_nearest", "renamed.o", "nearest.o")
    shutil.copyfile(HERE / "check.zig", work / "check.zig")
    (work / "nearest.bin").write_bytes(code)
    run("zig", "test", "nearest.o", "-lc", "--dep", "cases", "-Mroot=check.zig",
        "--dep", "bf16_round", f"-Mcases={ROOT / 'zig/tests/bf16_oracle.zig'}",
        f"-Mbf16_round={ROOT / 'zig/src/core/bf16_round.zig'}")
    print(f"PASS linked {len(code) // 4} checked words and compared 458752 fp32 inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prove", type=Path, metavar="ANTT_LIB", help="prove the rule using this AnTT lib directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="bf16-oracle-") as folder:
        if args.prove:
            prove(Path(folder), args.prove.resolve())
        elif (platform.system(), platform.machine()) == ("Linux", "aarch64"):
            replay(Path(folder))
        else:
            raise SystemExit("optional linked replay requires Linux on AArch64")
