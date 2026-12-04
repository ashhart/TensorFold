# CLI entrypoint for `vulkan-tf` and `python3 -m vulkan_tf.generate`.
from __future__ import annotations

import argparse
import sys

from . import generate, load


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="TensorFold vulkan_tf.generate - Bare-Metal Vulkan 1.2-1.4 LLM and VLM CLI")
    ap.add_argument("--model", required=True, help="Local model directory, .gguf file, or HuggingFace repo ID")
    ap.add_argument("--draft", default=None, help="Optional DFlash2 drafter directory or HF repo ID")
    ap.add_argument("--dspark", default=None, help="Optional DSpark mtp.safetensors file or directory for Inkling-2 GGUF")
    ap.add_argument("--draft-depth", type=int, default=7, help="DSpark speculative draft depth (1-7, default: 7)")
    ap.add_argument("--prompt", "-p", required=True)
    ap.add_argument("--image", "-i", action="append", default=None, help="Image file path, file:// URI, or data: URI (repeatable)")
    ap.add_argument("--max-tokens", "-m", type=int, default=256)
    ap.add_argument("--max-context", type=int, default=8192)
    ap.add_argument("--device", type=int, default=-1, help="Vulkan physical device index (-1 = auto)")
    ap.add_argument("--temp", "--temperature", dest="temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--frequency-penalty", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--stop", action="append", default=None, help="Stop sequence (repeatable)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-chat", action="store_true")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--no-wmma", "--force-simd", dest="force_simd", action="store_true", help="Disable cooperative matrix WMMA")
    ap.add_argument("--no-pack", action="store_true", help="Disable QK4 tile pre-packing cache")
    args = ap.parse_args(argv)

    model, tok = load(
        args.model,
        draft_model=args.draft,
        max_context=args.max_context,
        device=args.device,
        force_simd=args.force_simd,
        no_pack=args.no_pack,
        dspark_path=args.dspark,
        draft_depth=args.draft_depth,
    )
    with model:
        if args.image:
            generate(
                model,
                tok,
                prompt=args.prompt,
                images=args.image,
                use_chat_template=not args.no_chat,
                enable_thinking=args.think,
                max_tokens=args.max_tokens,
                temp=args.temp,
                top_p=args.top_p,
                top_k=args.top_k,
                min_p=args.min_p,
                seed=args.seed,
                repetition_penalty=args.repetition_penalty,
                frequency_penalty=args.frequency_penalty,
                presence_penalty=args.presence_penalty,
                stop=args.stop,
                verbose=True,
            )
        else:
            prompt = (
                args.prompt
                if args.no_chat
                else tok.apply_chat_template(
                    [{"role": "user", "content": args.prompt}],
                    add_generation_prompt=True,
                    enable_thinking=args.think,
                )
            )
            generate(
                model,
                tok,
                prompt=prompt,
                max_tokens=args.max_tokens,
                temp=args.temp,
                top_p=args.top_p,
                top_k=args.top_k,
                min_p=args.min_p,
                seed=args.seed,
                repetition_penalty=args.repetition_penalty,
                frequency_penalty=args.frequency_penalty,
                presence_penalty=args.presence_penalty,
                stop=args.stop,
                verbose=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
