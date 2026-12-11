"""Sample one owned server's device and process memory until campaign cleanup."""
import os
import signal
from pathlib import Path
import subprocess
import sys
import time


def main():
    pid, output, device = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "0"
    cancelled = False
    def stop(signum, frame):
        nonlocal cancelled
        cancelled = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with output.open("a") as stream:
        while not cancelled:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            child = subprocess.Popen(["nvidia-smi", "dmon", "-s", "mt", "-c", "1", "-i", device],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            try:
                until = time.monotonic() + 10
                while child.poll() is None and not cancelled and time.monotonic() < until:
                    time.sleep(.05)
                if child.poll() is None:
                    child.terminate()
                text, _ = child.communicate(timeout=1)
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            if cancelled:
                return
            cols, values = {}, {}
            for line in text.splitlines():
                fields = line.split()
                if fields[:2] == ["#", "gpu"]:
                    cols = {name: i for i, name in enumerate(fields[1:])}
                elif fields and not fields[0].startswith("#"):
                    values = {key: fields[i] for key, i in cols.items() if i < len(fields)}
            rss = ""
            status = Path(f"/proc/{pid}/status")
            if status.is_file():
                for line in status.read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        rss = float(line.split()[1]) / 1024
            stream.write(",".join(map(str, [time.time(), values.get("fb", ""), values.get("rxpci", ""),
                                          values.get("txpci", ""), rss])) + "\n")
            stream.flush()
            time.sleep(.1)


if __name__ == "__main__":
    main()
