# Standalone Qwen4 release archives

The standalone release steps produce these additional artifacts:

- `tensorfold-1.3.10-windows-x86_64-vulkan.zip`
- `tensorfold-1.3.10-macos-arm64-mlx_tf.tar.gz`

Each has a sibling `<archive>.sha256`, using the same checksum filename convention as the native releases.
Each archive contains one directory named after the archive, with `VERSION`, `LICENSE`, `NOTICE`, `LICENSES/`,
`THIRD_PARTY_NOTICES.md`, `SHA256SUMS`, and either `bin/vulkan_tf.exe` or `bin/mlx_tf`.

A separate macOS archive keeps the existing native release and its CUDA and grammar inputs unchanged.
The mlx_tf packager consumes the executable from the separately owned Qwen4 frontend build; it does not rebuild
or modify that frontend. Its `--version` must print `TensorFold mlx_tf 1.3.10` for qualification to pass.

## Inputs and build

Use Zig 0.17.0. Run one Zig build at a time, with `-j2`.
The Windows Qwen4 executable needs the #6333 runtime in the checkout, Vulkan SDK headers, and the 28 qualified
Qwen4 Vulkan 1.2 SPIR-V images accepted by that runtime. The release step selects x86_64-windows-gnu and
ReleaseFast explicitly and embeds those images; it does not download or compile shaders.

Both archives require the same pinned tokenizer directory as the native Qwen4 release:
`tokenizer.json`, `chat_template.jinja`, `LICENSE.qwen-tokenizer`, and `provenance.json`.
Their SHA-256 values are checked before copying. The Apache notice and provenance ship alongside the assets in
`share/tensorfold/tokenizers/qwen4-ultra/`. Checkpoint weights are not packaged.

From the repository root, replace the capitalized directory and executable arguments with the qualified inputs:

```sh
zig build dist-vulkan-tf-windows -j2 -Dversion=1.3.10 \
  -Dstandalone-qwen4-tokenizer=TOKENIZER_ASSETS \
  -Ddist-vulkan-shaders=QWEN4_SPIRV -Ddist-vulkan-include=VULKAN_SDK_INCLUDE

zig build dist-mlx-tf -j2 -Dversion=1.3.10 \
  -Dstandalone-qwen4-tokenizer=TOKENIZER_ASSETS \
  -Ddist-mlx-tf-binary=QUALIFIED_MLX_TF_EXECUTABLE
```

Outputs are installed in `zig-out/dist/`. Fixed archive timestamps, numeric permissions, canonical LF manifests
and sorted relative filenames make repeated packaging of identical input bytes reproducible.
Executable reproducibility still depends on matching compiler, source and qualified runtime inputs.

## Qualification

Run these on the matching operating system. Python 3 is needed; neither a model nor a GPU is used.
The script can be copied and run outside the checkout. It verifies the archive checksum, extracts into a fresh
directory, verifies every internal checksum and pinned tokenizer asset, checks `VERSION`, and runs the binary's
`--version` and `--help` from a different empty working directory with a clean environment.

Windows:

```powershell
python tools/release/standalone.py qualify --version 1.3.10 --platform windows-x86_64-vulkan --archive zig-out/dist/tensorfold-1.3.10-windows-x86_64-vulkan.zip
```

macOS:

```sh
python3 tools/release/standalone.py qualify --version 1.3.10 --platform macos-arm64-mlx_tf \
  --archive zig-out/dist/tensorfold-1.3.10-macos-arm64-mlx_tf.tar.gz
```

The equivalent Zig targets, `qualify-vulkan-tf-windows` and `qualify-mlx-tf`, accept the build inputs above and
run the corresponding executable qualification after packaging. Running one on another OS fails explicitly.

Host packaging controls:

```sh
zig build test-dist-standalone -j2
```

Those tests use synthetic asset bytes with test-only pins and synthetic executable headers. The production CLI
always requires the pinned release hashes. Its subprocess qualification controls use mock process results;
a separate host executable tests the actual release wrapper's version and command forwarding.
Windows/macOS executable checks and real Qwen4 token equality remain release-owner gates.
