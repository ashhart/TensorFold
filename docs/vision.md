# Image input

This page describes image input in the Python engine, frozen at 0.6.6, until [The native server](#the-native-server),
which covers the native binary: it reads images for the models listed there and refuses `--vision` for other models.
Install the Python engine from the
[`v0.6.6` tag](https://github.com/ashhart/TensorFold/tree/v0.6.6) for the rest.
Parts of it came from pull requests: GLM-5.3-Flash images by @mgoldwasser
([#101](https://github.com/ashhart/TensorFold/pull/101)), Flash Next images on CUDA by @shantanugoel
([#146](https://github.com/ashhart/TensorFold/pull/146)) from @MiaAI-Lab's patch, video by @MiaAI-Lab
([#240](https://github.com/ashhart/TensorFold/pull/240)), `--vision-max-images` by @edurdias
([#170](https://github.com/ashhart/TensorFold/pull/170)), `--vision-offload` by @barelyworkingcode
([#187](https://github.com/ashhart/TensorFold/pull/187)), `--vision-image-tokens` by @MiaAI-Lab
([#239](https://github.com/ashhart/TensorFold/pull/239)), and HTTPS image URLs and the redacted request log by @di37
([#64](https://github.com/ashhart/TensorFold/pull/64)). The [credits](credits.md) list them all.

The opt-in `--vision` flag accepts image and text content parts through the existing OpenAI-compatible chat API. It supports GLM-5.3-Flash on MLX and Qwen3.5/3.8 dense checkpoints on MLX and CUDA. Image features enter the existing model's prompt prefill; generated text still uses that family's normal decoder and speculative path.
The checkpoint must contain its vision tower, tokenizer, processor files and vision configuration; text-only conversions cannot recover image support from a flag. GLM-5.3-Flash uses its own GLM5-Next image processor and tower while sharing TensorFold's already-loaded language model and MTP head.
Video, audio and image generation are not supported by this adapter.
Qwen3.8 Flash Next supports images on one CUDA GPU with `--parallel` of at least two; see the
[Flash Next image recipe](recipes/flash-next-vision.md), including offline reconstruction of an EXL3 vision sidecar.

## Start a server

Install the Python engine with its optional image dependencies (from a checkout of the `v0.6.6` tag,
`python -m pip install '.[vision]'`):

```bash
python -m pip install 'tensorfold[vision] @ git+https://github.com/ashhart/TensorFold.git@v0.6.6'
tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --vision
tensorfold serve TensorFold/GLM-5.3-Flash-MLX-4bit-MTP --vision
```

GLM-5.3-Flash image input is currently MLX-only. CUDA uses the same flag with `--backend cuda` for supported Qwen checkpoints; their vision tower must use floating-point weights. The native server decodes ModelOpt's MXFP8 and NVFP4 tower linears, as `nvidia/Qwen3.8-Flash-Next-FP4-Local` stores its tower, to bf16 on the host while the tower loads, so the tower runs in bf16 as before; a floating-point tower is read as stored, byte for byte, so its rows do not change. The decoded tower uploads as bf16, so its device bytes are a floating-point tower's, and the decode holds one linear on the host at a time.

On a small CUDA card the resident tower and its 4 GiB workspace reserve take a large part of the startup budget. `--vision-offload` (with `--vision`, CUDA only) keeps the tower in host RAM, copies it to the GPU only while an image is encoded, and reserves 2.25 GiB instead. On one RTX 4090 with the Qwen3.8-27B EXL3 3.50bpw pack and DFlash2, the largest window with `--vision` went from 11,922 to 38,686 tokens; a 4,096-token image peaked about 1.3 GB above idle. Each image request pays the copy of the roughly 0.9 GiB tower to the GPU and back.
MLX also reads per-module quantized tower weights when the checkpoint declares their format.
The tower shares the server process and the existing language model's embeddings; it does not load a second language model.
Dense Qwen CUDA two-rank mode encodes images on rank zero and sends their features and positions to rank one.
Use the model and drafter prerequisites from the [Qwen recipe](recipes/qwen3.8-27b.md) or [GLM recipe](recipes/glm-5.3-flash.md).
GLM derivatives may retain selected BF16 attention output projections, including the MTP layer; these use the existing dense projection path alongside the quantized weights.

## Send an image

Use OpenAI `image_url` content parts in user messages, interleaved with text in the intended order:

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

image = base64.b64encode(Path('photo.png').read_bytes()).decode()
body = {
    'model': 'Qwen3.8-27B-MLX-4bit',
    'messages': [{
        'role': 'user',
        'content': [
            {'type': 'text', 'text': 'Describe this image.'},
            {'type': 'image_url', 'image_url': {
                'url': 'data:image/png;base64,' + image,
                'detail': 'auto',
            }},
        ],
    }],
    'max_tokens': 128,
    'stream': False,
}
request = Request('http://127.0.0.1:8080/v1/chat/completions',
                  data=json.dumps(body).encode(),
                  headers={'Content-Type': 'application/json'})
with urlopen(request) as response:
    print(json.load(response)['choices'][0]['message']['content'])
```

`GET /v1/models` gives the exact model ID for the running server.
Tool results (`role: "tool"`) take `image_url` parts the same way, as agents send screenshots; the model's chat
template renders them inside the tool response.
Remote image URLs are off by default, so a server other machines can reach never fetches URLs on a client's behalf.
Start the server with `--vision-urls` to accept public HTTPS URLs on port 443 that serve `image/jpeg`, `image/png`, `image/webp`, `image/gif`, `image/bmp` or `image/tiff`; plain HTTP, other ports, private, loopback, link-local and metadata addresses, file URLs and redirects to any of them are still refused.
For a local image, send a data URL as above.
`stream: true` uses the usual text completion stream.
Image output is not generated.

## Send a video

Flash Next on CUDA (`--vision`, `--parallel` of at least two) also takes `video_url` parts in user messages, as
MP4, WebM, MOV or MKV data URLs (or public HTTPS URLs with `--vision-urls`); decoding needs PyAV (`pip install av`,
part of the `vision` extra on Linux):

```json
{"role": "user", "content": [
  {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}},
  {"type": "text", "text": "What happens in this clip?"}]}
```

Frames are sampled as Qwen3-VL's processor does: two a second spread over the whole video, at least 4 and at most
256, each pair of frames one block that the prompt prefixes with its time (`<1.5 seconds>`). Frames are sized so a
video takes at most 768 tokens a block and 16,384 in all (`--vision-video-tokens`). The tower encodes a run of
blocks of at most 16,384 patches at a time, the scratch one full-size image needs, and blocks never attend to one
another. A request takes up to two videos of 16 MiB each, 20 MiB in all, so the base64 still fits the 32 MiB
request body, and up to an hour of footage. Videos and images can share a message; the image limits count images
only.

## Limits and state

Requests accept up to four JPEG, PNG, WebP, GIF, BMP or TIFF images by default. GIFs use their first frame; BMP is uncompressed 24/32-bit and TIFF is baseline uncompressed 8-bit grayscale, RGB or RGBA. `--vision-max-images N` sets a positive
image-count limit when serving with `--vision`, on both backends:

```bash
tensorfold serve TensorFold/GLM-5.3-Flash-MLX-4bit-MTP --vision --vision-max-images 8
```

The count includes **all images in the submitted message history**, including images from earlier turns
and tool results, in tool messages or sent as user image parts. Reading images one at a time can therefore
reach the limit. Once that history exceeds it, even a text-only follow-up is refused if the client resends
the images. Remove older image content from the submitted history, start a new conversation, or restart
the server with a larger count limit. The server does not discard images automatically.

A request's images share 4,096 visual tokens, so a higher count makes each image smaller: eight images get about
512 tokens each. `--vision-image-share fixed` trades that for a stable share: every image then takes
`--vision-image-tokens / --vision-max-images` tokens, 1,024 under the defaults, whatever the request's own image
count. A lone image therefore gets less than the default gives it, and in return an image keeps its rows from one
turn to the next, so the prompt cache resumes from the first image instead of re-encoding it. The flag takes
`request` (the default, the request's own count) or `fixed`; any other value is refused by name, and it matters only
together with `--vision`. Where a share divides into nothing — a budget below the image limit — the request is
refused, naming the image and both `--vision-image-tokens` and `--vision-max-images`.
On CUDA Qwen checkpoints (Qwen3.5/3.8 dense and Flash Next), `--vision-image-tokens N` raises
that shared budget, up to 65,536, while each image keeps at most 4,096, so one image is sized as before; under
`--vision-image-share fixed` an image keeps the smaller of that 4,096 and `--vision-image-tokens / --vision-max-images`.
The tower encodes runs of whole images of at most 16,384 patches, the scratch one full-size image already needs; a request
that fits one run is encoded in one call, as before. The byte and pixel limits still apply, and the longer prompt
counts against the context window.

```bash
tensorfold serve Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP --parallel 2 --vision \
  --vision-max-images 50 --vision-image-tokens 16384
```

By default (and fixed in the frozen 0.6.6 Python engine), changing the count does not change the other limits: 10 MiB
encoded per image and 20 MiB total, within a 32 MiB HTTP body. Decoded images default to 8,192 pixels per dimension,
16 MiP per image (32 MiP on GLM-OCR chat when unset), and 32 MiP total across a request (enforced on the native server
under strict mode, `TENSORFOLD_HTTP_STRICT_INPUT_LIMITS=1`). On the native server, `--vision-max-side`,
`--vision-max-pixels`, and `--vision-max-image-bytes` override these defaults (see [The native server](#the-native-server)).
EXIF orientation is applied and transparency is composited onto white; animated and multipage inputs are refused.
Up to 16 requests decode and process images at once; more wait up to a minute, and past 128 waiting the server answers 503 so the client retries.
The request log (`TENSORFOLD_REQUEST_LOG`) records image parts as `<redacted>`.
The model processor bounds the total expanded image tokens to 4,096, with a smaller budget for `detail: low`.
That budget is shared across the images; a higher count can reduce the detail available for each image.
Those expanded tokens count toward prompt usage and the context window before model execution.
The available memory budget may impose a smaller practical image or context limit.

Image requests currently start with a fresh KV cache and do not write reusable prompt checkpoints.
This prevents identical image-placeholder token IDs from reusing another image's state; ordinary text requests retain their prefix caching.
Multi-turn image conversations work when the request includes the original image content parts, but image-prefix reuse and persisted image KV are not implemented.
For Qwen, each image request carries its own multimodal rotary positions and continuation offset, including during concurrent lane rounds. GLM uses its native KDA/NoPE attention state.

## The native server

`tensorfold-native serve` takes `--vision`, `--vision-max-images` (default 4), `--vision-image-tokens` (default
4,096; 13,312 for Nemotron 3.5 Super VL) and `--vision-image-share` (`request`, the default, or `fixed`) for engines
that read images: GLM-5.3-Flash, Qwen3.8-27B, Qwen3.8 Flash Next, Gemma 4
[31B](recipes/gemma-4-native.md#images) and [12B](recipes/gemma-4-12b-native.md#images), Step-5-Preview and Inkling 2 Mini on one
Mac, GLM-5.3-Flash on [CUDA ranks](recipes/glm-5.3-flash-cuda.md#requests) and Nemotron 3.5 Super VL on CUDA. Other
native engines refuse the flag at startup.
On CUDA and HIP a tower loads only with `--vision`, d1-3B's pictures included; a checkpoint with a tower starts
text-only without it. `--vision` on a checkpoint without a tower is refused at startup as "--vision given but this
<model> checkpoint has no vision tower" (core's gate, `zig/src/core/engine_vision.zig`), on Qwen3.5 HIP too.
The CLI accepts explicit image budgets from 16 to 262,144 tokens; each engine still applies its own limits and memory admission.
`--vision-image-cache-mib N` (it needs `--vision`; off by default) keeps up to N MiB of prepared images, so an image a
later request repeats is not decoded, resized and cut into patches again. The served model's folder, the image bytes'
SHA-256, the image's token cap (lower for `detail: low`) and the active decoded image limits key each one; every request
gets its own copy, and the least recently used images leave first.
Three flags (all require `--vision`, and have matching `--config` TOML keys with hyphens or underscores) raise or lower
the per-image decode and byte limits from their defaults:

- `--vision-max-side PX` (`vision-max-side` / `vision_max_side`): maximum decoded image width or height in pixels
  (default `8192`, allowed `1` to `65536`).
- `--vision-max-pixels PX` (`vision-max-pixels` / `vision_max_pixels`): maximum decoded pixels per image (default
  `16777216` / 16 MiP, allowed `1` to `89478485`, the absolute decompression-bomb ceiling).
- `--vision-max-image-bytes N` (`vision-max-image-bytes` / `vision_max_image_bytes`): maximum encoded bytes per image
  (default `10485760` / 10 MiB, allowed `1` to `67108864` / 64 MiB).

Per-request ceilings scale automatically when these flags rise above their defaults: total encoded image bytes per
request is `max(20 MiB, 2 × --vision-max-image-bytes)`, strict per-request decoded pixels
(`TENSORFOLD_HTTP_STRICT_INPUT_LIMITS=1`) stays at 32 MiP across all engines when `--vision-max-pixels` is unset and
scales as `max(32 MiP, 2 × --vision-max-pixels)` when explicitly set, and when
`--vision-max-image-bytes` exceeds 10 MiB the HTTP request body limit scales as
`max(route base, 4 × ceil(total / 3) + 4 MiB)` (the route's base floor still applies when the scaled value is smaller,
such as 10 MiB + 1 byte):

- **Vision routes (`info.vision`):** `/v1/chat/completions`, `/v1/completions` (which accepts nonempty `messages` with
  images), `/v1/responses`, `/v1/messages`, `/api/chat`, `/api/generate` (which accepts nested `messages`), `/tokenize`,
  `/apply-template`, `/v1/imprint/*`, and `/v1/imprint/handover/*` scale only when `--vision` is active. Both OpenAI
  routes (`/v1/chat/completions` and `/v1/completions`) keep their 160 MiB baseline when audio is offered; other vision
  routes use a 32 MiB baseline.
- **Clef-2 decisions** use the 32 MiB vision route baseline for `/v1/systemone` and scale with `info.vision`.
  The [BF16 endpoint on CUDA and Metal](api.md#system-one-on-a-clef-engine) accepts inline data URLs only, even with
  `--vision-urls`. Video input requires `libtfvideo`. See the checks on
  [GB10](https://github.com/ashhart/TensorFold/blob/7b0a0971abb87116ce26ee764c0b53e48f1358b5/docs/receipts/clef2-gb10/README.md#images-and-video-with-bf16-cuda) and
  [Apple Silicon](clef2/metal.md).
- **System One (`info.pictures`, e.g., LFM2/d1-3B):** `/v1/decisions` (`/v1/systemone`) scales its 32 MiB body limit
  only when `info.pictures` is active, without enlarging unrelated routes on a pictures-only server. LFM2 picture
  loading enforces the same 20 MiB default per-request encoded aggregate (10 MiB per picture by default, scaling with
  `--vision-max-image-bytes`), so three 7 MiB pictures exceed the default 20 MiB aggregate unless
  `--vision-max-image-bytes` is raised. Under strict mode (`TENSORFOLD_HTTP_STRICT_INPUT_LIMITS=1`), LFM2 preflights
  recognized PNG/JPEG/WebP header dimensions against the per-request decoded pixel budget before decoding.
- **GLM-OCR chat defaults and refusals:** GLM-OCR chat keeps its 32 MiP per-image decoded default when
  `--vision-max-pixels` is unset while keeping the 32 MiP strict per-request total across all engines until
  `--vision-max-pixels` is explicitly set; setting `--vision-max-pixels` (including explicitly to `16777216`) or
  `--vision-max-side` overrides the corresponding ceiling for both preparation and refusals. Refusals report the active
  resolved ceilings (whole MiB/MiP when exact, exact bytes/pixels otherwise), and inputs whose resized dimensions exceed
  GLM-OCR's 16,384-pixel model output bound are refused naming that model output limit.
- **Anthropic `/v1/messages/count_tokens`:** counts rendered image placeholders without decoding or fetching media
  (matching [the API reference](api.md#anthropic-messages)); `/v1/messages` generation enforces the configured image
  limits.

Route and transport bounds that stay independent of these flags:

- **Strict JSON strings (`TENSORFOLD_HTTP_STRICT_INPUT_LIMITS=1`):** strict mode still caps any single JSON string at
  1 MiB (`server/json_parse.zig`), including inline base64 image data URLs; use `--vision-urls` over public HTTPS when
  sending images larger than 1 MiB encoded in strict mode.
- **Dedicated OCR (`/v1/ocr`, `/ocr`):** keeps its 32 MiB HTTP body and encoded-byte override; `--vision-max-side` and
  `--vision-max-pixels` override the reader's decoded page default (32 MiP for GLM-OCR, 16 MiP for block readers;
  8,192 px/side) across header checks, first decode and chat handoff.
- **Other transports and routes:** `/v1/embeddings` is a separate feature boundary that refuses `--vision`; Responses
  WebSocket frames and queues keep their 32 MiB cap, the `--router` proxy keeps its 32 MiB cap, and `--check-request`
  keeps its 64 MiB cap.
- **PDF-only rendering:** inline PDF files keep independent rendering limits (see [PDF inputs](#pdf-inputs) below).

- Images arrive as `image_url` data URLs in user messages and tool results. With `--vision-urls` (it needs
  `--vision`), a part may name a public HTTPS URL instead, fetched as 0.6.6 fetched it: port 443 without credentials
  or a fragment; every address the host resolves to public (no private, loopback, link-local, carrier-grade NAT,
  documentation, multicast or metadata address, and for IPv6 global unicast only, without 6to4 or Teredo); TLS
  verified for the host against the system's certificates, on the address that was checked; up to 3 redirects,
  each checked again; a declared `image/jpeg`, `image/png`, `image/webp`, `image/gif`, `image/bmp` or `image/tiff`, uncompressed; by default 10 MiB an image
  and 20 MiB a request across data URLs and downloads (scaled by `--vision-max-image-bytes`, up to 64 MiB per image and
  128 MiB per request); 10 s a download and 30 s a request's downloads. The refusals are
  0.6.6's words; a TLS failure, like any other failed connection, is "image download failed or timed out". Host
  names that aren't ASCII and IPv6 address literals are refused. Without the flag, an HTTPS URL is refused with the
  flag's name.
- PNG and JPEG are decoded to the pixels 0.6.6 decoded with Pillow 12.3 (`zig/src/core/picture/`, which d1-3B's
  pictures on CUDA use too): PNG from the PNG specification, JPEG by libjpeg-turbo 3.1.4.1's TurboJPEG library
  (`libturbojpeg`, the release Pillow 12.3 bundles) at Pillow's settings. TensorFold does not ship that library;
  [JPEG input](#jpeg-input) says where the server looks for it and what its warnings mean.
- WebP is decoded by libwebp 1.6.0's decoder library (`libwebpdecoder`, the release Pillow 13.0.0 bundles), to the
  RGB bytes Pillow 13.0.0 gives the same file (lossy and lossless, with and without alpha, EXIF-oriented:
  `zig/tests/fixtures/picture/webp.json`, from `tools/zig/picture_webp_fixtures.py`). TensorFold does not ship it
  either; the server checks it at startup with `--vision`, or when running `capabilities --json`, from the file
  `TENSORFOLD_LIBWEBP` names, else `lib/` beside the
  server's folder, beside the server, Homebrew's `webp` on macOS, then the system's library path, and refuses WebP
  images by name when it is missing or another release (`WebPGetDecoderVersion`). Animated WebP is refused as
  animated pictures are. Other formats are refused.
- Startup warns about unusable JPEG and WebP decoders without refusing PNG or text requests. In
  `capabilities --json`, optional libraries' `found` field means the loader opened a candidate. JPEG and WebP also
  report `usable`, checked against the decoder's required exports and exact version, and a `problem` when refused.
  For other libraries, `usable` and `problem` are null and further checks remain unchecked. No pixels are decoded
  by these diagnostics. Restart after changing a codec library, because each process caches its decoder check.
- The limits and the processing are 0.6.6's: EXIF and XMP orientation, alpha composited over white, the model's
  processor's sizing (GLM5-Next's, or Gemma 4's PIL processor) and Pillow's bicubic resampler. The decoder gives 0.6.6's pixels for every picture in
  `zig/tests/fixtures/lfm2/images.json` and `zig/tests/fixtures/picture/edges.json`, except where it departs on
  purpose: a CMYK JPEG is refused, and a JPEG holding several pictures (MPO) gives its first, which 0.6.6 refused.
- Images are counted from the request's image parts. A user or tool message whose text spells the model's image
  markers (GLM's `<|image|>`, `<|begin_of_image|>`, `<|end_of_image|>`; Qwen's `<|vision_start|>`, `<|image_pad|>`,
  `<|vision_end|>`) is tokenized as ordinary text, so only the chat template's own markers, one wrapper for each image
  part, become image tokens.
- The prompt cache keys each image's placeholder rows by the image's content, so a kept state resumes the same image
  and never another one under the same placeholders. Image conversations reuse their history like text ones.

### JPEG input

JPEG images are decoded by libjpeg-turbo 3.1.4.1 and no other release. Decoders can give different pixels for the
same file from one release to the next, and different pixels give the image tower different rows, so the image's
tokens, and the reply, could change with the library installed. 3.1.4.1 is the release Pillow 12.3 decoded with for
0.6.6, so the server gets 0.6.6's pixels. The release archives do not include it.

The server tries these in order and uses the first that has TurboJPEG 3's `tj3` functions and whose version string,
which libjpeg-turbo writes into the file, is exactly `3.1.4.1`:

1. The file `TENSORFOLD_LIBTURBOJPEG` names. While the variable is set, even to an empty value, nothing else is tried.
2. `lib/` in the folder above the executable's (`../lib/` from `bin/`).
3. The executable's own folder.
4. On macOS only, `/opt/homebrew/opt/jpeg-turbo/lib/`, then `/usr/local/opt/jpeg-turbo/lib/`.
5. The file name alone, through the system loader's search, never from the working directory: `LD_LIBRARY_PATH` and
   the system directories on Linux, `DYLD_LIBRARY_PATH` and then `DYLD_FALLBACK_LIBRARY_PATH` (or `/usr/lib`) on
   macOS, the DLL search order with `PATH` on Windows.

| Platform | File name |
| --- | --- |
| macOS | `libturbojpeg.0.dylib` |
| Linux | `libturbojpeg.so.0` |
| Windows | `turbojpeg.dll` |

From step 2 on, a file of another release is skipped and the search goes on, as is one without the `tj3` functions.
Homebrew's `jpeg-turbo` is a search location, not the pin: a newer package is skipped like any other release, and
updating it does not satisfy the pin. Put a separately built 3.1.4.1 in `lib/` or beside the server, or name it with
the variable. The Homebrew formula (`ashhart/tensorfold/tensorfold`) builds 3.1.4.1 into the install's `lib/`, so a
tap install serves JPEG with no setup; an older install picks it up with `brew reinstall tensorfold`.

With `--vision`, the server checks the library before it loads the model, and `capabilities --json` runs the same
check. Neither decodes an image. A failed check is a warning, not a refusal: the server starts and PNG, WebP and text
requests still serve, but each JPEG image is refused with the warning's words.

- `FILE is not libjpeg-turbo 3.1.4.1; JPEG images are refused until it is`: that candidate was another release and
  was skipped. If no warning below follows, a later candidate was 3.1.4.1 and JPEG images serve.
- `JPEG images need libjpeg-turbo 3.1.4.1 (libturbojpeg); the library has another release, whose pixels can
  differ; ...`: a library was found, but every one found was another release.
- `libturbojpeg.0.dylib is required for JPEG inputs (--vision); install libjpeg-turbo 3.1.4.1 and set
  TENSORFOLD_LIBTURBOJPEG to its file, or put it on the documented loader path`: nothing usable was found, or the
  named file did not load or lacks the `tj3` functions. The file name is the platform's, and the documented loader
  path is the list above.

In `capabilities --json`, `found: true` with `usable: false` means a candidate opened but was refused; `problem`
holds the warning's words.

### Qwen3.8-27B

With `--vision`, the 27B loads its checkpoint's image tower (the `vision_tower.*` tensors of
`TensorFold/Qwen3.8-27B-MLX-4bit`, kept in bf16) beside the language model. Without the flag nothing of the tower
loads. An image is prepared as transformers' Qwen2-VL processor prepares it: decoded as above, sized by `smart_resize`
to multiples of 32 pixels between the processor's 65,536 pixels and the image's share of `--vision-image-tokens`
(split evenly over the request's images, 1,024 pixels a token, at most 16,777,216 pixels), resized with Pillow's
bicubic, and cut into 16-pixel patches. The tower runs once an image as its request's prompt pass starts, on the GPU
in bf16 with fp32 sums. Its 2 x 2 merged rows replace the `<|image_pad|>` placeholders' embeddings. The text's
attention layers turn each image row by its row and column (M-RoPE), and the rows after an image carry the shift those
positions leave, through decoding, drafts and later turns. Text-only requests get the tokens they got without the
flag. Video parts are refused with HTTP 400.

The tower, its scratch and a request's image rows take 1.79 GiB at the default 4,096 image tokens, and the server
counts them against the 70% load limit and the prompt cache's budget. On an M3 Ultra, six test pictures got the
processor's grids, token counts and patches bit for bit, and the tower's rows came closer to transformers' float32
tower than its bf16 run does (mean row error 1.0 to 2.2% against 1.6 to 4.1%). A 1,120-token photo takes 0.6 s in the
tower there. With an image, drafted replies equal `"draft": false`, four requests at once equal each alone, a later
turn resumes past its image and equals a fresh server's reply, and DFlash2 keeps 2.6 to 3.0 tokens a round where the
same asks without the image get 2.8 to 3.4.

### Qwen3.8 Flash Next

With `--vision`, Flash Next loads its checkpoint's image tower beside the language model, one stream or several
(`--parallel`). It is the 27B's tower (the same 333 bf16 `vision_tower.*` tensors and processor) with 2,560-wide output,
run by the same code (`zig/src/core/qwen_vl/`); images are prepared as above. Its rows replace the `<|image_pad|>`
embeddings in all four of the model's hyper-connection streams, and the prompt pass turns them by interleaved M-RoPE
(sections 11, 11 and 10 over the first 64 dimensions). The positions are transformers' `get_rope_index` shifted so that
the text after the last image keeps its own slot: decoding, drafts and later tokens run as for text. Text-only requests
get the tokens they got without the flag.

- **Prompt cache:** image and video conversations resume past their images. The shift moves every position before the
  request's last image, so a kept state is named by the shift as well as the tokens and images: a later turn with the
  same images resumes, and a turn that adds an image reads its prompt again. The tower skips the images a resumed state
  already holds. Replies equal the cache off's in multi-turn image and video chats, on one stream and shared sessions.
- **Memory:** the tower and its scratch take 1.73 GiB at the default 4,096 image tokens, counted against the load limit;
  a request's rows take 20 KiB a visual token while its prompt pass runs.
- **Checks on an M5 Ultra:** five test pictures got the grids and patches of transformers' Pillow processor bit for bit;
  the tower's rows came closer to transformers' float32 `Qwen4ExpVisionModel` than its bf16 run does (mean row error 1.4
  to 3.1% against 1.8 to 5.7%). Six fixed image prompts gave drafted replies equal to `"draft": false`, the same tokens
  on one stream and on shared sessions, and the expected answers. A 441-token picture takes 53 ms in the tower.
- **Video:** `video_url` parts as described below, in the Qwen3-VL layout: each pair of frames is one image, and its
  block is `<X.Y seconds><|vision_start|>` and its `<|video_pad|>` rows then `<|vision_end|>`, inside the template's own
  `<|vision_start|>…<|vision_end|>`, as transformers 5.17's `Qwen3VLProcessor` writes it. Frames are sampled at 2 a
  second (at least 4; at most 256, where the processor allows 768), the clip's pixels kept between 65,536 and 16,777,216
  and inside the request's `--vision-video-tokens` share, and resized with torch's antialiased uint8 bicubic. On three
  test clips the served prompt was as long as the processor's (239, 387 and 8,215 tokens); a 30-second 720p clip takes
  3.2 s to its first token.

### Video on the native server

With `--vision`, GLM-5.3-Flash also reads `video_url` parts in user messages (Flash Next too, in its own layout above),
as transformers 5.19's `Glm5NextProcessor` prepares them:
- **Sampling:** 2 frames a second, deduplicated and padded to an even count, at most 256 frames.
- **Frame pairs:** each pair of frames is one image to the tower.
- **Prompt:** the template's `<|begin_of_video|><|video|><|end_of_video|>` holds one
  `<|begin_of_image|>…<|end_of_image|>T.T seconds` block a pair.
- **Budget:** a request's videos share `--vision-video-tokens` visual tokens (default 16,384, the processor's
  `max_image_tokens`; 64 when no video library loads). The frames are sized under it and resized with torch's antialiased uint8 bicubic.
  `--max-frames N` caps the frames a video is sampled to, from 1 through 8,190; without it the engine samples at
  most 256.

Video needs `libtfvideo`, an optional library over FFmpeg 9.0.2 (the release PyAV 19.0.1 ships). The server loads it
at startup for a model that reads video. Without it the startup log names the library, `/v1/models` lists no `"video"`
in the model's `input_types`, and `video_url` parts get HTTP 400:

```sh
tools/zig/build_ffmpeg.sh ~/ffmpeg-9.0.2        # static FFmpeg: H.264, HEVC, VP8, VP9, MPEG-4; MP4/MOV, MKV/WebM
zig build video -Dffmpeg=$HOME/ffmpeg-9.0.2     # zig-out/native/lib/libtfvideo.dylib, beside the server
```

- **Limits (0.6.6's):** 2 videos a request, 16 MB each and 20 MB together, an hour of footage, 8192 pixels a side.
  Data URLs work, and with `--vision-urls` public HTTPS URLs too (MP4, WebM, QuickTime or Matroska; 20 s a download,
  120 s a request).
- **Too short:** a clip too short for one sampled frame (under half a second) is refused, as the processor samples
  nothing.
- **Frame counts:** a container without one (Matroska, WebM) is counted by its video packets. transformers' PyAV loader
  can't read these at all.
- **Checks:** `tools/zig/glm_video_fixtures.py` checks the patches bit for bit against the processor on frames PyAV
  decodes, over 13 clips. `tools/zig/video_served.py` checks a served model's prompt ids against the processor's.

### DeepSeek-V4.1 on native Metal: short videos

The experimental single-node Metal engine accepts `video_url` parts in user messages with `--vision`, a checkpoint with its existing image tower, the native DeepSeek chat template and a `libtfvideo` built with the bounded decoder symbols.
Build the library with `zig build video` as above; older libraries that only support the ordinary decoder do not enable this input.
With `--vision`, if the native template is overridden or the bounded decoder is unavailable, `/v1/models` omits `video` from `input_types` and video requests get HTTP 400 naming the missing requirement.

Send an inline `data:` URL, for example `data:video/mp4;base64,...`; remote URLs are refused even with `--vision-urls`.
The decoder accepts the MP4/MOV and Matroska/WebM demuxers and requires a supported video codec, such as H.264, HEVC, VP8, VP9 or MPEG-4 in the standard build.
The first video stream supplies still images in presentation order, with a seconds label measured from its first frame; its samples are at least 250 ms apart, spread over the clip with the endpoints included when at least two samples fit.
A single frame is enough, but the model sees only the selected, silent stills through its existing image tower, not continuous motion or a separate video encoder.
The bounded decoder verifies the entire clip against the packet timeline through decoder EOF, even when it delivers just one frame.
Audio tracks are ignored, and separate audio input is not supported.

- **Per request:** At most two clips, each at most 16 MiB encoded and at most 20 MiB together, including clips resubmitted in message history.
- **Per clip:** At most 600 source frames, 12 seconds from first to last source frame, 1,920 pixels on either side, 2,073,600 pixels per frame and 268,435,456 pixel-frames (source frame count × frame area).
- **Decoder work:** At most eight container streams, separate budgets of 1,024 packet reads to reach demuxer EOF during discovery and during a single slice-thread decode pass, and a shared input read budget of eight times the clip size plus 64 KiB.
- **Frame and token caps:** At most 16 samples per clip and 256 visual tokens per sample, within a separate request budget of at most 4,096 video tokens shared equally among clips.
  The CLI’s `--max-frames` does not change the DeepSeek sampler’s cap.
- **Smaller budgets:** `--vision-max-videos` and `--vision-video-tokens` can lower their respective ceilings but cannot raise them above two clips and 4,096 tokens.
- **Mixing media:** Still-image parts may be interleaved with clips and use the ordinary image limits and token budget separately; the complete prompt must still fit the request context.
- **Refusals:** The server rejects excess bytes, clip count, geometry or decode work, a token budget too small for a frame, corrupt or unsupported media, missing or inconsistent presentation times, and non-identity display transformations or frame size changes it encounters during decoding.
- **Timing limitations:** The clip must have distinct packet presentation timestamps that match actual decoded frames; average frame rate is not used as a substitute.

### PDF inputs

With `--vision --vision-pdf`, user messages and tool results also accept inline PDF documents: `file` parts in
`/v1/chat/completions`, `input_file` parts in `/v1/responses`, `document` blocks in `/v1/messages`, or
`data:application/pdf;base64,...` URLs. Without `--vision-pdf`, PDF parts are refused with the flag's name. Remote URLs
(`file_url` or `document.source.type: "url"`) are refused.

- **Libraries:** rendering requires PDFium (`chromium/7725`, `libpdfium.so` on Linux, `libpdfium.dylib` on macOS,
  `pdfium.dll` on Windows) installed in `lib/` beside the server or named by `TENSORFOLD_LIBPDFIUM` (the ambient loader
  search path is not used), plus libjpeg-turbo 3.1.4.1 (`libturbojpeg`, `TENSORFOLD_LIBTURBOJPEG`). At startup with
  `--vision-pdf`, the server logs the loaded PDFium file path and its SHA-256 digest; missing libraries are reported in
  `capabilities --json`, logged at startup, and return HTTP `501` at request time.
- **Two-stage request-wide budget accounting:** across the entire request, PDF pages and regular images share one
  running count and encoded-byte budget: at most `min(16, --vision-max-images)` PDF pages (`TENSORFOLD_MAX_PDF_PAGES`
  can lower or raise the 16-page cap up to `--vision-max-images`), `--vision-max-images` total images, and the active
  request-wide encoded image byte limit (`max(20 MiB, 2 × --vision-max-image-bytes)`). PDF rendering itself keeps
  independent caps: 32 MiB per inline PDF input, 32 megapixels across rendered PDF pages, 2,048 pixels a side and
  3.6 megapixels per rendered page at 144 DPI, and 10 MiB per rendered page JPEG. Before rendering each page, the
  renderer checks page count, total image count, total rendered PDF pixels, and that at least 1 byte of the request-wide
  encoded budget remains; after encoding the page to JPEG, it checks the actual JPEG length against both the 10 MiB
  per-page cap and the request-wide encoded budget. Earlier direct inline images are charged before rendering, while
  later images and remote HTTPS image lengths are accounted for when processed; rendered page JPEGs also pass through
  ordinary per-image expansion, so lowering `--vision-max-image-bytes` below 10 MiB can reject a rendered page at
  expansion even when it fits the independent 10 MiB PDF render bound. A page that fails to load or render is refused
  explicitly rather than skipped.
- **Images only, no text layer:** each page is rendered at 144 DPI (bounded to 2,048 pixels a side and 3.6 megapixels)
  and passed to the vision tower as a JPEG image (bounded by the 10 MiB rendered-page limit and the request-wide encoded
  byte limit). No PDF text layer is extracted.
- **Resource and crash isolation:** on POSIX (`Linux` and `macOS`), each PDF renders in a fresh worker process, the
  server's own executable started again (`posix_spawn` on macOS) to run only the renderer, so no framework state is
  inherited from the multithreaded server. The worker reads the PDF on its standard input and replies on its standard
  output, closes every other inherited descriptor, sets `setrlimit` CPU, core, file-size, and (on Linux) 1 GiB
  address-space growth limits before it opens PDFium, checks progressive-rendering pauses (`IFSDK_PAUSE`), and is held
  to a 10-second wall-clock deadline (`SIGKILL` on timeout) under a serializing lock so one PDF renders at a time and
  the OS reclaims PDFium's heap after each document. A worker stopped at a limit is reported as `PDF rendering exceeded
  resource limits or failed`; one killed by any other signal is reported by name, for example `the PDF render worker
  crashed (SIGSEGV)`.

### Nemotron 3.5 Super VL on CUDA

With `--vision`, Nemotron 3.5 Super VL reads images through the checkpoint's own RADIO tower and projector, run in
TensorFold's CUDA kernels (`zig/src/families/radio/`).

- **Processor:** the checkpoint's. Each image becomes one tile whose patch grid (16 pixels a patch, an even number each
  way) holds up to 13,312 patches and at least 1,024, except that a picture smaller than that sent with
  `"detail": "low"` keeps its own grid, down to 2 x 2 patches and one token. It is resized with torch's antialiased
  bicubic on float samples and normalized with CLIP's mean and deviation. The pixels equal the checkpoint processor's
  bit for bit. An image takes a quarter of its patches as tokens (at most 3,328), written between `<img>` and `</img>`.
- **Budget:** a request's images share `--vision-image-tokens`, 13,312 by default for Super VL, so up to four images
  keep the size NVIDIA's processor gives them; a smaller budget makes them smaller. Four full-size images on one GB10
  took 13,124 prompt tokens and 11.45 s to the first token.
- **Tower:** the checkpoint's bf16 weights as stored, bf16 activations and fp32 sums. Against a float32 run of the
  checkpoint's own modules on the same pixels, its rows' error equals the modules' own bf16 run's (1.2% to 1.9% a row,
  relative, on six pictures). The tower and projector take about 2.1 GiB of GPU memory beside the language model, and
  a 13,000-patch image about 0.9 s on a GB10. On two GB10s the first runs the tower; the second holds only its share
  of the experts.
- **Not read yet:** video and audio. The checkpoint's video embedder and sound encoder stay unloaded, and video and
  audio parts are refused.
- **Checks:** `tf-cuda-test radio-processor` compares the decoded pictures, the processor's pixels, its resizes and
  3,000 patch grids with the checkpoint's processor; `tf-cuda-test radio` compares the tower's and projector's rows
  with a float32 reference.

## Verification

Compare image requests with `draft: true` and `draft: false` at identical sampling settings and seed, then compare concurrent requests with their solo results.
Tests cover input validation, bounded fetching, expanded prompt accounting, cache isolation, memory admission, rotary metadata and distributed transport contracts.
Hardware qualification is separate from these tests: each backend and chip needs real image understanding, drafted/serial equality, concurrency, chunked-prefill and memory checks before a release claim.
Checkpoint metadata must describe the decoder separately from MTP: the `mlp_layer_types` list must match `num_hidden_layers` for Transformers validation. Preserve the separate MTP configuration and weights.
Image input stays experimental until the hardware matrix is complete, and makes no throughput claim.

## Native CUDA: Qwen3.5/3.8

`tensorfold-native serve <checkpoint> --vision` loads the checkpoint's vision tower beside the language model on the
Qwen CUDA engine (`families/qwen3_5/cuda_vision.zig`, kernels in `qwen_vision.cu`, its Linears on cuBLASLt). The
server prepares each image as it does on a Mac: core/picture decodes it and core/qwen_vl resizes and cuts it with the
checkpoint's processor settings, so an image's patches, grid and cache identity are the same on both backends. The
tower and the scratch of one 16,384-patch call are allocated at startup and counted as model memory, so the stream
budget never has to make room for an image. A request's images go through the tower before its prompt; their rows
replace the `<|image_pad|>` placeholders in the prompt chunks, which rotate at M-RoPE's t, h and w positions
(interleaved sections 11, 11 and 10), and the reply's rows rotate at their position plus the layout's shift, as
transformers' `get_rope_index` lays them out. Text-only requests keep their bits. One image holds at most 4,096
tokens (one tower call); `--vision-image-tokens` bounds a request's images together. A tower whose linears ModelOpt
stores as MXFP8 or NVFP4, as the Flash Next FP4 checkpoints store theirs, is decoded to bf16 at load
(`zig/src/vision/qwen_cuda_weights.zig`; a floating-point tower is read as stored). JPEG needs libturbojpeg on the
machine (PNG decodes everywhere); video parts are refused.
