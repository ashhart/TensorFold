#!/usr/bin/env python3
"""End-to-end multimodal smoke test for Muse Glimmer 1.5 image (PNG/JPEG/WebP) and video (MP4) fixtures.

Uses only the Python standard library. Run against a live TensorFold server started with `--vision`:

    python3 zig/tests/muse_glimmer/fixtures/smoke_multimodal.py \
        --base-url http://127.0.0.1:8888/v1 --api-key apikey
"""

import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent


def data_url(path: Path, mime: str) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def chat(base_url: str, api_key: str, model: str, content: list, max_tokens: int = 512) -> tuple[str, float]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    elapsed = time.monotonic() - t0
    msg = body["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    return text, elapsed


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoke-test Muse Glimmer 1.5 image and video fixtures.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8888/v1", help="OpenAI-compatible /v1 base URL")
    ap.add_argument("--api-key", default="apikey", help="Bearer API key (empty to omit)")
    ap.add_argument("--model", default="Muse-Glimmer-1.5-30B", help="Served model name")
    ap.add_argument("--skip-video", action="store_true", help="Skip MP4 video checks (when libtfvideo is absent)")
    args = ap.parse_args()

    cases = [
        (
            "image/png (shapes.png)",
            [
                {"type": "image_url", "image_url": {"url": data_url(FIXTURES / "shapes.png", "image/png")}},
                {"type": "text", "text": "Name the two colored shapes from left to right in one short sentence."},
            ],
            lambda s: "red" in s and "circle" in s and "blue" in s and ("square" in s or "rectangle" in s),
        ),
        (
            "image/jpeg (ocr_code.jpg)",
            [
                {"type": "image_url", "image_url": {"url": data_url(FIXTURES / "ocr_code.jpg", "image/jpeg")}},
                {"type": "text", "text": "Transcribe the exact code shown in this image."},
            ],
            lambda s: "code-4829" in s or "4829" in s,
        ),
        (
            "image/webp (bar_chart.webp)",
            [
                {"type": "image_url", "image_url": {"url": data_url(FIXTURES / "bar_chart.webp", "image/webp")}},
                {"type": "text", "text": "Which labeled bar (A, B, or C) is the tallest and what is its value?"},
            ],
            lambda s: "b" in s and "80" in s,
        ),
    ]

    if not args.skip_video:
        cases.extend([
            (
                "video/mp4 (color_transition.mp4)",
                [
                    {"type": "video_url", "video_url": {"url": data_url(FIXTURES / "color_transition.mp4", "video/mp4")}},
                    {"type": "text", "text": "Describe how the background color and number change from the start to the end of this video."},
                ],
                lambda s: "red" in s and "blue" in s and "1" in s and "2" in s,
            ),
            (
                "video/mp4 (moving_dot.mp4)",
                [
                    {"type": "video_url", "video_url": {"url": data_url(FIXTURES / "moving_dot.mp4", "video/mp4")}},
                    {"type": "text", "text": "What color is the moving circle and which direction (left-to-right or right-to-left) does it move?"},
                ],
                lambda s: "green" in s and "left" in s and "right" in s,
            ),
        ])

    failed = 0
    for name, content, check in cases:
        try:
            reply, dt = chat(args.base_url, args.api_key, args.model, content)
            ok = check(reply.lower())
            status = "PASS" if ok else "FAIL"
            if not ok:
                failed += 1
            print(f"[{status}] {name:34s} ({dt:4.2f}s) -> {reply!r}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name:34s} -> ERROR: {exc}")

    print(f"\nSummary: {len(cases) - failed}/{len(cases)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
