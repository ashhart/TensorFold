"""Replay the optional arithmetic lemma against a local AnTT checkout."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def prove(library, tools, project):
    config = {
        "name": "Q4Pair",
        "mounts": {"native": str(library / "native"), "std": str(library)},
        "native-extensions": ["nat", "char", "string"],
    }
    (project / "antt-project.json").write_text(json.dumps(config))
    src = project / "src"
    src.mkdir()
    (src / "Lib.antt").write_bytes(Path(__file__).with_name("Pair.antt").read_bytes())
    cache = project / "cache"
    env = dict(os.environ, ANTT_CACHE_DIR=str(cache))
    limits = ["--step-limit", "1000000000", "--memory-limit", "4GiB", "-j", "2"]
    subprocess.run([tools / "antt", "check", *limits, src], env=env, check=True, timeout=180)
    result = subprocess.run(
        [tools / "antt-core", "--kernel", "both", "--allow-native-ext", "nat,char,string",
         *limits, "--show", "Q4Pair.digits", cache],
        env=env, check=True, timeout=180, text=True, stdout=subprocess.PIPE,
    )
    print(result.stdout, end="")
    lines = result.stdout.strip().splitlines()
    if [s for s in lines if s.startswith("kernel:")] != ["kernel: new", "kernel: proved"]:
        raise RuntimeError("Incomplete kernel replay")
    if lines[-1] != "passed" or not any(
        line.startswith('"Q4Pair.digits" :') and next_line.startswith("-- it rests on ")
        and next_line.endswith("axioms: none") for line, next_line in zip(lines, lines[1:])
    ):
        raise RuntimeError("Missing axiom-free Q4Pair.digits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="AnTT lib directory")
    parser.add_argument("tools", type=Path, help="Directory with antt and antt-core")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="q4-proof-") as work:
        prove(args.library.resolve(), args.tools.resolve(), Path(work))
