# CLI entrypoint for `vulkan-tf-serve` and `python3 -m vulkan_tf.server`.
from __future__ import annotations

import argparse
import sys

from . import serve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TensorFold vulkan_tf.server - Bare-Metal Vulkan OpenAI HTTP/SSE Server")
    ap.add_argument("--model", required=True, help="Local model directory, .gguf file, or HuggingFace repo ID")
    ap.add_argument("--draft", default=None, help="Optional DFlash2 drafter directory or HF repo ID")
    ap.add_argument("--dspark", default=None, help="Optional DSpark mtp.safetensors file or directory for Inkling-2 GGUF")
    ap.add_argument("--draft-depth", type=int, default=7, help="DSpark speculative draft depth (1-7, default: 7)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--name", default=None)
    ap.add_argument("--max-context", type=int, default=8192)
    ap.add_argument("--device", type=int, default=-1, help="Vulkan physical device index (-1 = auto)")
    ap.add_argument("--no-wmma", "--force-simd", dest="force_simd", action="store_true", help="Disable cooperative matrix WMMA")
    ap.add_argument("--no-pack", action="store_true", help="Disable QK4 tile pre-packing cache")
    args = ap.parse_args(argv)

    serve(
        args.model,
        port=args.port,
        host=args.host,
        model_name=args.name,
        draft_model=args.draft,
        max_context=args.max_context,
        device=args.device,
        force_simd=args.force_simd,
        no_pack=args.no_pack,
        dspark_path=args.dspark,
        draft_depth=args.draft_depth,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
