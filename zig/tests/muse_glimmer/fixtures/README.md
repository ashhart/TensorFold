# Muse Glimmer 1.5 Multimodal Test Fixtures

Compact synthetic image and video fixtures (~16.5 KB total) covering every multimodal input format supported by the Muse Glimmer 1.5 vision/video tower:

| Fixture | Format | Dimensions / Duration | Visual Content & Expected Answer |
| :--- | :--- | :--- | :--- |
| `shapes.png` | PNG (built-in decoder) | `224×112` (`8×16` patches → `32` tokens) | Red circle on the left, blue square on the right |
| `ocr_code.jpg` | JPEG (`libturbojpeg`) | `336×168` | Bold dark text `CODE-4829` on a white card |
| `bar_chart.webp` | WebP (`libwebpdecoder`) | `336×224` | 3-bar chart (`A=20`, `B=80`, `C=45`); bar `B` (`80`) is tallest |
| `color_transition.mp4` | H.264 MP4 (`libtfvideo`) | `224×168`, 4.0 s @ 4 fps | Red screen with `1` (0–2 s) transitioning to blue screen with `2` (2–4 s) |
| `moving_dot.mp4` | H.264 MP4 (`libtfvideo`) | `224×168`, 3.0 s @ 4 fps | Green circle moving smoothly left-to-right across a white canvas |

## Host Unit Test (No Weights Required)

`zig build test-muse-glimmer` runs `fixtures_test.zig`, which embeds `shapes.png` and verifies `media.prepareImage` grid dimensions (`gh=8, gw=16, tokens=32`), temporal patch duplication (`t=2`), normalization bounds, and deterministic hashing.

## Live Server Smoke Test

Start `tensorfold-native` with `--vision` (and companion `libturbojpeg`, `libwebpdecoder`, `libtfvideo` dylibs in `../lib`), then run:

```bash
python3 zig/tests/muse_glimmer/fixtures/smoke_multimodal.py \
  --base-url http://127.0.0.1:8888/v1 --api-key apikey
```

Pass `--skip-video` to test only the image fixtures when `libtfvideo` is not built.
