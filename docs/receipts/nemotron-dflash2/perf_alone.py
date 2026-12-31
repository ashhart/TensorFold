"""tools/perf_receipt.py with --drafter for the --head-bin servers alone: --serve-arg reaches both arms."""

import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
import perf_receipt

drafter, args = sys.argv[1], sys.argv[2:]
head = args[args.index("--head-bin") + 1]
start = perf_receipt._start_server


def start_with_drafter(binary, model, port, extra):
    return start(binary, model, port, [*(extra or []), *(["--drafter", drafter] if binary == head else [])])


perf_receipt._start_server = start_with_drafter
sys.exit(perf_receipt.main(args))
