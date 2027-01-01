"""Check bind and checkpoint discovery ordering through the engine-less native CLI."""

import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile


def main(executable):
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith(("TF_", "TENSORFOLD_"))}
    with tempfile.TemporaryDirectory() as directory, socket.socket() as occupied:
        if os.name == "nt":
            occupied.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]
        missing = Path(directory) / "missing-checkpoint"
        command = [executable, "serve", str(missing), "--host", "127.0.0.1", "--port", str(port), "--no-pull"]
        conflict = f"cannot listen on 127.0.0.1:{port} (AddressInUse)".encode()
        discovery = b"neither a directory nor a Hugging Face repo id"
        failures = 0
        for state in ("bound", "listening"):
            if state == "listening":
                occupied.listen()
            for mode in ([], ["--early-health"]):
                result = subprocess.run(command + mode, env=env, capture_output=True, timeout=20)
                name = f"{'early health' if mode else 'plain serve'} against {state} socket"
                if result.returncode != 1 or conflict not in result.stderr or discovery in result.stderr:
                    failures += 1
                    print(f"{name}: expected exit 1 and AddressInUse, got {result.returncode} {result.stderr!r}")
                else:
                    print(f"{name}: AddressInUse before checkpoint discovery")
        return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
