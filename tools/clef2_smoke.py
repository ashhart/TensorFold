#!/usr/bin/env python3
"""Check a running Clef-2 service. Only synthetic records are sent."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
import zlib
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(url, route, data, expected):
    req = Request(url.rstrip("/") + route, json.dumps(data).encode(),
                  {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=300) as reply:
            status, body = reply.status, json.load(reply)
    except HTTPError as exc:
        status, body = exc.code, json.load(exc)
    if status != expected:
        raise ValueError(f"{route} returned {status}, expected {expected}: {body}")
    return body


def check_reference(url, support):
    """Known failures only. Check raw levels, independently of the aggregate score."""
    delivery = {
        "priority": {"type": "score", "criteria": ["Routine", "Time sensitive", "Immediate"]},
        "confirmed": {"type": "noul", "instructions": "Is the delivery confirmed to have arrived?"},
        "team": {"type": "choice", "instructions": "Which team can best help?",
                 "criteria": {"warehouse": "Stock and packing", "carrier": "Transport and delivery",
                              "payments": "Payments or refunds"}},
    }
    # Pinned BF16 reference from the clef2-gb10 receipt (git history: docs/receipts/clef2-gb10). Preserve state key order.
    cases = [
        ("I think the last charge might be wrong. The app also showed an error, but checkout seems to work now.",
         313, [0.196397960, 0.284055650, 0.519546390]),
        ("We don't know whether the scheduled maintenance is over.",
         301, [0.513817251, 0.144974098, 0.341208637]),
        ("Some users say that checkout isn't working, though I can't reproduce it.",
         306, [0.187107816, 0.284028828, 0.528863370]),
        ("The invoice has an incorrect address. Could you fix it this month?",
         304, [0.433782786, 0.458018064, 0.108199202]),
        ("I can't tell if this is related to a chargeback or a bug.",
         306, [0.333615750, 0.313135505, 0.353248686]),
        ({"status": "packing", "note": "Please change the quantity before it ships."},
         321, [0.144784361, 0.316300482, 0.538915157]),
        ({"note": "已收到包裹，但颜色不对。", "status": "shipped"},
         323, [0.452587754, 0.258467615, 0.288944662]),
    ]
    changes = crossings = 0
    for index, (state, tokens, expected) in enumerate(cases):
        questions, key = (support, "urgency") if isinstance(state, str) else (delivery, "priority")
        data = dict(model="Cloudflare/clef-2", state=state, questions=questions, raw=True)
        reply = post(url, "/v1/systemone", data, 200)
        item = reply["raw"][key]
        actual = item["probs"]
        if (reply["usage"] != {"input_tokens": tokens, "output_tokens": 0}
                or item["type"] != "score" or item["options"] != ["0", "1", "2"]
                or len(actual) != 3 or not all(type(p) in (int, float) and 0 <= p <= 1 for p in actual)
                or abs(sum(actual) - 1) > 1e-5):
            raise ValueError(f"Reference case {index} changed shape or encoding")
        labels = questions[key]["criteria"]
        before, after = expected.index(max(expected)), actual.index(max(actual))
        if before != after:
            changes += 1
            print(index, "top level changed", labels[before], "->", labels[after])
        for label, x, y in zip(labels, expected, actual):
            if (x >= 0.5) != (y >= 0.5):
                crossings += 1
                print(index, label, "crossed 0.5", x, "->", y)
    print(f"7 selected questions, {changes} top changes, {crossings} threshold crossings")
    return int(bool(changes or crossings))


def prefill_check(url, route, invoice):
    """Print comparable response hashes across full chunks and one-, two- and three-row tails."""
    digest = hashlib.sha256()
    for tokens in (2048, 2049, 2050, 2051, 8192):
        state = {"invoice": dict(invoice["state"]["invoice"], total=0, status="draft"),
                 "history": " event" * (tokens - 258) + " ."}
        start = time.monotonic()
        reply = post(url, route, dict(invoice, state=state), 200)
        elapsed = time.monotonic() - start
        if reply["usage"] != {"input_tokens": tokens, "output_tokens": 0}:
            raise ValueError(f"Unexpected encoding for {tokens} input tokens")
        if set(reply["raw"]) != set(invoice["questions"]):
            raise ValueError("Missing decision probabilities")
        digest.update(json.dumps(reply, sort_keys=True, allow_nan=False).encode())
        print(f"{tokens} input tokens in {elapsed:.3f}s including the decision head", flush=True)
    print(f"Clef-2 response SHA-256 {digest.hexdigest()}")
    return digest.hexdigest()


def solid_png(rgb):
    """Encode a synthetic 256px square entirely in memory."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = (b"\0" + bytes(rgb) * 256) * 256
    header = struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def color_clip(reverse):
    """Two black frames then two white ones at 2 fps, or the reverse."""
    levels = [16, 16, 235, 235]
    if reverse:
        levels.reverse()
    pixels = b"".join(bytes([y]) * 4096 + bytes([128]) * 2048 for y in levels)
    pipeline = ("gst-launch-1.0 -q fdsrc ! rawvideoparse format=i420 width=64 height=64 framerate=2/1 "
                "! vp8enc deadline=1 threads=1 keyframe-max-dist=1 min-quantizer=0 max-quantizer=1 "
                "! webmmux ! fdsink fd=1")
    # Seekable output lets the muxer write the duration and frame index.
    if shutil.which("gst-launch-1.0"):
        with tempfile.TemporaryFile() as out:
            subprocess.run(pipeline.split(), input=pixels, stdout=out, timeout=30, check=True)
            out.seek(0)
            clip = out.read()
    else:
        # Use the same raw frames, time base and keyframe spacing on Macs with FFmpeg.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.webm"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                            "-s", "64x64", "-r", "2", "-i", "pipe:0", "-c:v", "libvpx", "-g", "1",
                            "-threads", "1", "-qmin", "0", "-qmax", "1", "-b:v", "1M", str(path)],
                           input=pixels, timeout=30, check=True)
            clip = path.read_bytes()
    return "data:video/webm;base64," + base64.b64encode(clip).decode("ascii")


def check_vision(url, route, model, video, cuda_parity=False, strict_cuda=False):
    """Hold text constant while changing the visual evidence. Compare to BF16 at 0fe0dd34."""
    replies = []

    def record(subject, colors, **media):
        question = "What is the " + ("" if subject == "image" else "final ") + "background color?"
        return dict(model=model, state=f"Inspect the {subject}.", raw=True, questions={
            "color": {"type": "choice", "instructions": question,
                      "criteria": {key: key.title() for key in colors}},
        }, **media)

    def check(body, tokens, answer, expected):
        reply = post(url, route, body, 200)
        raw = reply["raw"]["color"]
        probs = raw["probs"]
        if (reply["usage"] != {"input_tokens": tokens, "output_tokens": 0}
                or raw["options"] != list(body["questions"]["color"]["criteria"]) or len(probs) != 2
                or reply["answers"]["color"]["choice"] != answer
                or not all(0 <= p <= 1 for p in probs) or abs(sum(probs) - 1) > 1e-5):
            raise ValueError(f"Unexpected color response: {reply}")
        winner = raw["options"].index(answer)
        shift = max(abs(p - (expected if i == winner else 1 - expected)) for i, p in enumerate(probs))
        print(f"{tokens} tokens, {answer}, maximum probability shift {shift:.9g}", flush=True)
        if shift > 0.005:
            raise ValueError("Color probability outside the proposed fixture tolerance")
        replies.append(reply)
        return reply

    red, blue = solid_png((255, 0, 0)), solid_png((0, 0, 255))
    colors = ("blue", "red")
    plain = record("image", colors)
    one = dict(plain, images=[red])
    # Ordered FP32 accumulation changes the text control. Keep the stock
    # reference and all eight media bounds independent of the strict digest.
    text_reply = check(plain, 129, "blue", 0.7057850360870361 if strict_cuda else 0.695689678)
    if strict_cuda:
        print("Text control shift from publisher BF16:", abs(text_reply["raw"]["color"]["probs"][0] - 0.695689678))
    red_reply = check(one, 196, "red", 0.998266935)
    check(dict(plain, images=[blue]), 196, "blue", 0.997674048)
    check(record("images", colors, images=[red, blue]), 263, "blue", 0.998034298)
    check(record("images", colors, images=[blue, red]), 263, "red", 0.998055220)
    if video or cuda_parity or strict_cuda:
        for reverse, answer, alone, mixed in [(False, "white", 0.995027363, 0.996442378),
                                               (True, "black", 0.997088253, 0.996443212)]:
            body = record("video", ("black", "white"), videos=[color_clip(reverse)])
            check(body, 157, answer, alone)
            check(dict(body, images=[red]), 223, answer, mixed)
        post(url, route, dict(plain, videos=["data:video/webm;base64,AAAA"]), 400)
    for extra in [{"images": ["data:image/png;base64,AAAA"]},
                  {"images": [red], "state": "<|image_pad|>"},
                  {"images": [blue], "state": "<|video_pad|>"}]:
        post(url, route, dict(plain, **extra), 400)
    if post(url, route, one, 200) != red_reply or post(url, route, plain, 200) != text_reply:
        raise ValueError("Color response changed after switching inputs")
    if cuda_parity or strict_cuda:
        # GB10 BF16 at 0a2500466, 8192 tokens, one lane, no drafts.
        # Include the text control followed by all eight visual replies in request order.
        checksum = hashlib.sha256(json.dumps(replies, sort_keys=True, allow_nan=False).encode()).hexdigest()
        print(f"Clef-2 text and visual response SHA-256 {checksum}")
        if strict_cuda and checksum != "5a3a77b3f97dee333574956a082d3cade40e7dd90b404377e5b3ae47f99d15f0":
            raise ValueError("Responses differ from the ordered FP32 CUDA controls")
        if cuda_parity and checksum != "f4d1b769a1b9e730fbca30ff464a0bc8e92f3b2c4cded53b0b11ca52b2f12eea":
            raise ValueError("Responses differ from the BF16 CUDA text and visual controls")
    print("Clef-2 visual controls, refusals and exact replay passed.")


def run(url, reference=False, prefill=False, vision=False, video=False, cuda_parity=False, strict_cuda=False):
    model = "Cloudflare/clef-2"
    route = "/v1/systemone"
    invoice = {
        "model": model, "raw": True,
        "state": {"invoice": {"vendor": "Acme", "total": 1250,
                              "currency": "USD", "status": "overdue"}},
        "questions": {
            "status": {"type": "choice", "instructions": "What is the invoice status?",
                       "criteria": {"paid": "Invoice is paid.", "overdue": "Invoice is past due.",
                                    "draft": "Not sent."}},
            "large": {"type": "noul", "instructions": "Is the total above 1000 USD?"},
        },
    }
    response = post(url, route, invoice, 200)
    if response["usage"] != {"input_tokens": 258, "output_tokens": 0}:
        raise ValueError("Unexpected record encoding or generated tokens")
    if response["answers"]["status"]["choice"] != "overdue" or response["answers"]["large"]["noul"] <= 0.5:
        raise ValueError("Invoice decision changed")
    if response["raw"]["status"]["options"] != ["draft", "overdue", "paid"]:
        raise ValueError("Option order changed")
    outage = {
        "model": model, "raw": True,
        "state": "Our checkout started returning errors and orders are blocked.",
        "questions": {
            "department": {"type": "choice", "instructions": "Which team should handle the message?",
                           "criteria": {"billing": "Payments or invoices", "technical": "Bugs or outages"}},
            "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today"]},
            "outage": {"type": "noul", "instructions": "Is a service down?"},
        },
    }
    second = post(url, route, outage, 200)
    if second["usage"]["input_tokens"] != 300 or second["answers"]["department"]["choice"] != "technical":
        raise ValueError("Outage record changed")
    if second["answers"]["urgency"]["score"] <= 1 or second["answers"]["outage"]["noul"] <= 0.5:
        raise ValueError("Outage decision changed")
    for reply in (response, second):
        for question in reply["raw"].values():
            probs = question["probs"]
            if len(probs) != len(question["options"]) or not all(0 <= p <= 1 for p in probs):
                raise ValueError("Invalid option probabilities")
            if abs(sum(probs) - 1) > 1e-5:
                raise ValueError("Unnormalised question")
    post(url, route, dict(invoice, images=["unsupported"]), 400)
    post(url, route, dict(invoice, questions={}), 400)
    post(url, "/v1/chat/completions",
         {"model": model, "messages": [{"role": "user", "content": "Hi"}]}, 400)
    if post(url, route, invoice, 200) != response:
        raise ValueError("Invoice changed after a different request and three refusals")
    print("Clef-2 text smoke passed with five decisions, three refusals and exact replay.")
    if vision or video or cuda_parity or strict_cuda:
        check_vision(url, route, model, video, cuda_parity, strict_cuda)
    if prefill:
        checksum = prefill_check(url, route, invoice)
        if strict_cuda and checksum != "22147c3a49ab753ebae8236934a6156c9a824af59fd6734e44ab1ebe76cc4de5":
            raise ValueError("Chunk boundary responses differ from the ordered FP32 CUDA controls")
        if cuda_parity and checksum != "1a4ae00e91e652cbc83fde25f33f1006c7c6879c727d265f32aad872514c9cdc":
            raise ValueError("Chunk boundary responses differ from the BF16 CUDA controls")
    return check_reference(url, outage["questions"]) if reference else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888")
    parser.add_argument("--check-reference", action="store_true",
                        help="also fail on known raw score ranking or 0.5 threshold differences")
    parser.add_argument("--prefill", action="store_true",
                        help="Compare response hashes across builds at chunk boundaries and full context")
    parser.add_argument("--check-vision", action="store_true",
                        help="check two synthetic images and a text control on a BF16 --vision service")
    parser.add_argument("--check-video", action="store_true",
                        help="also test reversed and mixed VP8 WebM clips using GStreamer or FFmpeg")
    parity = parser.add_mutually_exclusive_group()
    parity.add_argument("--check-cuda-vision", action="store_true",
                        help="require exact GB10 BF16 text, image and video hashes, plus boundaries with --prefill")
    parity.add_argument("--check-strict-cuda-vision", action="store_true",
                        help="compare to the ordered FP32 CUDA diagnostic in docs/clef2/metal.md, including --prefill if set")
    args = parser.parse_args()
    raise SystemExit(run(args.url, args.check_reference, args.prefill, args.check_vision, args.check_video,
                         args.check_cuda_vision, args.check_strict_cuda_vision))
