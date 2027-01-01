<p align="center">
  <a href="https://ko-fi.com/ashxhart">Help Support TensorFold</a> ·
  <a href="https://x.com/tensorfold_dev">@tensorfold_dev on X</a>
</p>

<p align="center">
  <img src="assets/tensorfold-logo.png" alt="TensorFold logo" width="160">
</p>

# TensorFold

TensorFold serves language models from a Zig binary on Apple Silicon, NVIDIA and AMD GPUs.
The engine reads checkpoints, tokenizes requests and runs Metal, CUDA or HIP kernels directly.
Serving needs no Python or MLX installation.

Building with a coding agent? Have it load the [contributor skill](docs/recipes/SKILL.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md#contributing-with-agents).

## 100% Bit-Exact / Zero-Lossy Pledge

TensorFold serves 100% bit-exact inference with zero lossy runtime techniques, not even behind opt-in or default-off switches.

**Preserved and supported:**

- Pre-quantized checkpoint weight formats served bit-exact to their stored weights on disk: `EXL3`, `EXLR8`, `FITQ`/`FITQ2`, `UTQ`, `GGUF`, `MLX4` (MLX affine 4-bit), `MXFP4`, `NVFP4`, `FP8` weights, and `TFQ`.
- Verbatim `BF16` and `FP16` KV caches.
- 100% lossless bit-exact compression and storage formats.
- Mathematically lossless speculative decoding (every drafted token is verified against the exact target distribution).

**Strictly banned everywhere (including opt-in or default-off flags, environment variables, and UI toggles):**

- No quantized or low-bit KV caches (no FP8, INT8, 4.5-bit, Q4, Q8, ManifoldKV, KIVI, TurboQuant, PolarQuant, or QJL KV caches).
- No lossy KV or token eviction and no attention-sink dropping.
- No LayerSkip or early-exit layer skipping.
- No expert dropping or cache-biased routing.
- No online runtime weight or activation requantization (no W4A8, W8A8, INT8 prefill, or runtime NF4 requantization).
- No fast-math or approximate-math compiler flags and no approximate GPU intrinsics.
- No `allow_lossy` flags and no logit-altering shortcuts.

## Quick start

Go from zero to a running local model wired into your coding agent in two steps.

### 1. Install TensorFold

**macOS (Apple Silicon — Homebrew):**

```sh
brew install ashhart/tensorfold/tensorfold
```

**macOS & Linux (signature-verifying installer for the v1.5.3 release archive + `PATH` setup):**

```sh
V=1.5.3
curl -fsSLO "https://raw.githubusercontent.com/ashhart/TensorFold/v$V/packaging/install.sh"
sh install.sh --version "$V" --modify-path
export PATH="$HOME/.local/bin:$PATH"
```

The installer checks the Ed25519 signature on the [v1.5.3 release](https://github.com/ashhart/TensorFold/releases/tag/v1.5.3) `.sha256` file against the TensorFold release key, then the archive's SHA-256, before it extracts anything. The Ed25519 signature is the integrity control: a `.sha256` file downloaded beside the archive (`shasum -c` alone) only detects a damaged download, not a replaced one.

`--modify-path` adds the install directory to your shell profile so future shells find `tensorfold`; leave it out to edit `~/.zshrc` or `~/.bashrc` yourself.

**Windows (PowerShell) & Linux AMD (ROCm / HIP):** see [Quick Start: Windows PowerShell](docs/quickstart.md#windows-powershell) ([Windows guide](docs/WINDOWS.md)) and [Quick Start: AMD ROCm / HIP](docs/quickstart.md#linux-with-an-amd-gpu-rocm--hip) ([ROCm / HIP runbook](RUNBOOK.md#linux-and-amd-rocm--hip)). Linux NVIDIA archives require glibc 2.28+ and NVIDIA driver R580+ (CUDA 13.0; see [platform setup](docs/run-guide.md#platform-setup)). Release packaging definitions, Homebrew formula templates, and archive verifiers live in [packaging/](packaging/README.md).

### 2. Start a persistent local model and connect your coding agent

**Terminal 1** — verify once (`--check` picks a catalog model that fits this machine, downloads its pinned checkpoint
after confirmation, prints one reply, and stops), then keep serving until Ctrl-C with a nonempty `TENSORFOLD_API_KEY`:

```sh
export TENSORFOLD_API_KEY="local-dev-key"
tensorfold start --check && tensorfold start
```

**Terminal 2** — make `$HOME/.local/bin` available (for archive installs), export the same `TENSORFOLD_API_KEY`, wire your coding agent, then launch it:

```sh
export PATH="$HOME/.local/bin:$PATH"
export TENSORFOLD_API_KEY="local-dev-key"
tensorfold setup claude-code --apply
claude
```

Model weights have their own licenses. `tensorfold setup` preserves existing settings, writes atomically with `0600`
permissions, and wires both the local TensorFold endpoint and `tensorfold mcp` across all five top coding agents:

```sh
tensorfold setup --list                # list all supported coding agents
tensorfold setup claude-code --apply   # Claude Code (Anthropic Messages + MCP)
tensorfold setup codex --apply         # Codex (OpenAI Responses + MCP)
tensorfold setup cursor --apply        # Cursor (MCP + Settings UI values)
tensorfold setup opencode --apply      # OpenCode (OpenAI-compatible + MCP)
tensorfold setup continue --apply      # Continue (OpenAI-compatible + MCP)
```

Use `--dry-run` to preview (secrets redacted), `--check` to verify wiring, `--no-mcp` to skip MCP changes, or
`--uninstall` to cleanly restore or remove TensorFold-owned entries. See the [Quick Start guide](docs/quickstart.md)
for curl requests, persistent serving details, and build-from-source options.

### Chat, API, and MCP

- **Terminal chat:** `tensorfold chat mlx-community/Qwen3.5-2B-MLX-4bit` starts a local server, streams replies, and stops on `/bye` or Ctrl-D; attach to a running server with `--url http://127.0.0.1:8080` ([chat guide](docs/chat.md)).
- **OpenAI & Anthropic API:** serves `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, and `/v1/models` ([curl example](docs/quickstart.md#send-a-request), [API reference](docs/api.md)).
- **MCP tools:** `tensorfold mcp` lets Claude Code, Codex, or Cursor inspect hardware, pull models, and start/stop local servers — add directly to Claude Code with `claude mcp add tensorfold -- tensorfold mcp` ([MCP guide](docs/mcp.md)).

## Docs

- [Quick start](docs/quickstart.md): macOS, Linux NVIDIA, Linux AMD ROCm / HIP, and Windows PowerShell setup, persistent serving, coding-agent wiring, curl requests, and terminal chat.
- [Run guide](docs/run-guide.md): platform setup, requests, parallel requests, exact decoding, context compaction,
  Cortheon mode, every serve flag, the Mac app and TensorFold Starlight.
- [Supported models](docs/supported-models.md): which checkpoints run on which machines, models on disk and model discovery.
- [Living Weights (experimental)](docs/living-weights.md): teach a running model new facts in its own weights.
- [Model deltas](docs/model-deltas.md): update a model folder from a small pack of what changed with `tensorfold delta`, checked by SHA-256.
- [Control vectors](docs/control-vectors.md): steer Qwen3.8-27B on Metal with `--glp FILE` and `--glp-alpha ALPHA`, the vector file's format and how one is brought.
- [Installation runbook](RUNBOOK.md): macOS, CUDA and AMD ROCm/HIP installation, paired Metal serving and troubleshooting.
- [Windows](docs/WINDOWS.md), [TensorFold Web](docs/web.md) and [the Mac app](app/README.md).
- [API](docs/api.md), [Cortheon mode](docs/cortheon.md) and [known issues](docs/known-issues.md).
- [Claude Code](docs/claude-code.md): point it at a local server, name its model, and keep its prompt prefix cacheable.
- [Evaluating TensorFold](docs/evaluating.md), [reproducible benchmarks (`tensorfold bench`)](docs/benchmarks/README.md), and [community benchmarks](docs/community-benchmarks.md).
- [Usable memory profiles](docs/memory-profiling.md): how to record applied budgets, context, cache state and process peaks.
- [Agent-state proof suite](docs/agent-state-proof.md): reproducible cross-process freeze/thaw, 8-way fork, and signed receipt-chain verification.
- [Contributing](CONTRIBUTING.md): ATC and agents, builds, tests and the exactness and performance gates.
- [Changes](CHANGELOG.md), [1.0.0 release notes](docs/release-notes-1.0.0.md) and [the Zig engine preview](docs/zig-preview.md).
- TensorFold is Apache-2.0: [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [SECURITY.md](SECURITY.md).

## Contributors

Thank you to everyone who has sent TensorFold a pull request, a measurement or a bug report:

[@0mao0](https://github.com/0mao0),
[@321sssrt-bit](https://github.com/321sssrt-bit),
[@AbrahamCete](https://github.com/AbrahamCete),
[@aditya1503](https://github.com/aditya1503),
[@AdrianBinDC](https://github.com/AdrianBinDC),
[@ajensenwaud](https://github.com/ajensenwaud),
[@akol1](https://github.com/akol1),
[@alenperic](https://github.com/alenperic),
[@Alexbob0](https://github.com/Alexbob0),
[@alexderz](https://github.com/alexderz),
[@anvilsong](https://github.com/anvilsong),
[@Arminova](https://github.com/Arminova),
[@b-ostrov](https://github.com/b-ostrov),
[@BadAd84](https://github.com/BadAd84),
[@barelyworkingcode](https://github.com/barelyworkingcode),
[@Benjamin-Wegener](https://github.com/Benjamin-Wegener),
[@benthecarman](https://github.com/benthecarman),
[@benwilson](https://github.com/benwilson),
[@BHCC2025](https://github.com/BHCC2025),
[@Bizuayeu](https://github.com/Bizuayeu),
[@BlivionIaG](https://github.com/BlivionIaG),
[@BobClawblaw](https://github.com/BobClawblaw),
[@borodach23](https://github.com/borodach23),
[@Boscoeuk](https://github.com/Boscoeuk),
[@boxabirds](https://github.com/boxabirds),
[@brandonmmusic-max](https://github.com/brandonmmusic-max),
[@bunnyfu](https://github.com/bunnyfu),
[@CanadaApollo6](https://github.com/CanadaApollo6),
[@CerebralCoding](https://github.com/CerebralCoding),
[@cesarswong](https://github.com/cesarswong),
[@chadhurley25075-png](https://github.com/chadhurley25075-png),
[@chaog992](https://github.com/chaog992),
[@Charlie-Louis](https://github.com/Charlie-Louis),
[@Chedrian07](https://github.com/Chedrian07),
[@chris247474](https://github.com/chris247474),
[@christrade215](https://github.com/christrade215),
[@crescit](https://github.com/crescit),
[@cshintov](https://github.com/cshintov),
[@cwschroeder](https://github.com/cwschroeder),
[@DakotaTexas](https://github.com/DakotaTexas),
[@danyo1399](https://github.com/danyo1399),
[@Deesha08](https://github.com/Deesha08),
[@Defilan](https://github.com/Defilan),
[@DevRico003](https://github.com/DevRico003),
[@di37](https://github.com/di37),
[@diwakergupta](https://github.com/diwakergupta),
[@drowzeys](https://github.com/drowzeys),
[@easthambuilds](https://github.com/easthambuilds),
[@ecohash-co](https://github.com/ecohash-co),
[@edurdias](https://github.com/edurdias),
[@eleqtrizit](https://github.com/eleqtrizit),
[@ericlsimplifi](https://github.com/ericlsimplifi),
[@EugeneClaw](https://github.com/EugeneClaw),
[@fche](https://github.com/fche),
[@feni6](https://github.com/feni6),
[@florianbrede-ayet](https://github.com/florianbrede-ayet),
[@gbgbgbg](https://github.com/gbgbgbg),
[@GDACONSULT](https://github.com/GDACONSULT),
[@gecobattya](https://github.com/gecobattya),
[@gilby](https://github.com/gilby),
[@Gogo6969](https://github.com/Gogo6969),
[@gprot42](https://github.com/gprot42),
[@GraithSecurity](https://github.com/GraithSecurity),
[@grantoverton](https://github.com/grantoverton),
[@grearjake-star](https://github.com/grearjake-star),
[@greatyingzi](https://github.com/greatyingzi),
[@GustavBlack](https://github.com/GustavBlack),
[@harrisonfriia](https://github.com/harrisonfriia),
[@haxudev](https://github.com/haxudev),
[@heitke](https://github.com/heitke),
[@hichaiuse](https://github.com/hichaiuse),
[@ivanfioravanti](https://github.com/ivanfioravanti),
[@jasontitus](https://github.com/jasontitus),
[@javierbits](https://github.com/javierbits),
[@jayleaton](https://github.com/jayleaton),
[@jeffpeng3](https://github.com/jeffpeng3),
[@jeidbugs404](https://github.com/jeidbugs404),
[@Jenpo](https://github.com/Jenpo),
[@jerryfane](https://github.com/jerryfane),
[@jetnet](https://github.com/jetnet),
[@jishnuvenugopal](https://github.com/jishnuvenugopal),
[@jkuepker](https://github.com/jkuepker),
[@joeynyc](https://github.com/joeynyc),
[@johnymoo](https://github.com/johnymoo),
[@JordiPosthumus](https://github.com/JordiPosthumus),
[@joshuaswarren](https://github.com/joshuaswarren),
[@JRaxworthy](https://github.com/JRaxworthy),
[@jrb-ai](https://github.com/jrb-ai),
[@jschmied](https://github.com/jschmied),
[@juliankang4](https://github.com/juliankang4),
[@justincasey](https://github.com/justincasey),
[@kelchm](https://github.com/kelchm),
[@kieranscotney](https://github.com/kieranscotney),
[@kingjamez](https://github.com/kingjamez),
[@kky42](https://github.com/kky42),
[@laudney](https://github.com/laudney),
[@lcgutierrez](https://github.com/lcgutierrez),
[@LECYWZA](https://github.com/LECYWZA),
[@lijian1999](https://github.com/lijian1999),
[@liumorrisclaw](https://github.com/liumorrisclaw),
[@LXD-8](https://github.com/LXD-8),
[@m-naoki-m](https://github.com/m-naoki-m),
[@mapamalu](https://github.com/mapamalu),
[@mcclanahanaman](https://github.com/mcclanahanaman),
[@MESevenJourney](https://github.com/MESevenJourney),
[@mgoldwasser](https://github.com/mgoldwasser),
[@MiaAI-Lab](https://github.com/MiaAI-Lab),
[@mikolaj92](https://github.com/mikolaj92),
[@millaguie](https://github.com/millaguie),
[@Mirrdhyn](https://github.com/Mirrdhyn),
[@Moutonc](https://github.com/Moutonc),
[@MovieMaker93](https://github.com/MovieMaker93),
[@mrpmorris](https://github.com/mrpmorris),
[@mrv777](https://github.com/mrv777),
[@MV10](https://github.com/MV10),
[@NeoAiLabs](https://github.com/NeoAiLabs),
[@Nipale-ai](https://github.com/Nipale-ai),
[@nmcbride](https://github.com/nmcbride),
[@nood-co1](https://github.com/nood-co1),
[@nullburn](https://github.com/nullburn),
[@olexale](https://github.com/olexale),
[@omar16100](https://github.com/omar16100),
[@optimisme](https://github.com/optimisme),
[@otarkhan](https://github.com/otarkhan),
[@outcastofmusic](https://github.com/outcastofmusic),
[@paragontasx](https://github.com/paragontasx),
[@peacockesq](https://github.com/peacockesq),
[@philip-pentatonic](https://github.com/philip-pentatonic),
[@plotarmordev](https://github.com/plotarmordev),
[@pmeenan](https://github.com/pmeenan),
[@ppardus](https://github.com/ppardus),
[@pulseandthread](https://github.com/pulseandthread),
[@quigles1977](https://github.com/quigles1977),
[@rafafortes](https://github.com/rafafortes),
[@raymondkpwong](https://github.com/raymondkpwong),
[@robertpitt](https://github.com/robertpitt),
[@rootsbymenda](https://github.com/rootsbymenda),
[@RoscoeTT](https://github.com/RoscoeTT),
[@RS91Dev](https://github.com/RS91Dev),
[@russellmm](https://github.com/russellmm),
[@salmanarshad321](https://github.com/salmanarshad321),
[@samwang0041-star](https://github.com/samwang0041-star),
[@sanjaibalajee](https://github.com/sanjaibalajee),
[@satindergrewal](https://github.com/satindergrewal),
[@scottleimroth](https://github.com/scottleimroth),
[@sethforprivacy](https://github.com/sethforprivacy),
[@sfxnz](https://github.com/sfxnz),
[@shantanugoel](https://github.com/shantanugoel),
[@simon-lin88](https://github.com/simon-lin88),
[@simonmd](https://github.com/simonmd),
[@spenchey](https://github.com/spenchey),
[@squarrier](https://github.com/squarrier),
[@ss-cong](https://github.com/ss-cong),
[@Stephane-Eden](https://github.com/Stephane-Eden),
[@styles01](https://github.com/styles01),
[@SvangenStudios](https://github.com/SvangenStudios),
[@swbiggart](https://github.com/swbiggart),
[@SxMShaDoW](https://github.com/SxMShaDoW),
[@sxuff](https://github.com/sxuff),
[@taussoe](https://github.com/taussoe),
[@tfolkman](https://github.com/tfolkman),
[@ThinkOffApp](https://github.com/ThinkOffApp),
[@ThomasHalwax](https://github.com/ThomasHalwax),
[@Thotheris](https://github.com/Thotheris),
[@tinyapps](https://github.com/tinyapps),
[@tolewis](https://github.com/tolewis),
[@tomByrer](https://github.com/tomByrer),
[@tonydehnke](https://github.com/tonydehnke),
[@tournierjc](https://github.com/tournierjc),
[@tovereast](https://github.com/tovereast),
[@tpischke](https://github.com/tpischke),
[@urtho](https://github.com/urtho),
[@valacroix](https://github.com/valacroix),
[@vcruz305](https://github.com/vcruz305),
[@vinicius-symetrix](https://github.com/vinicius-symetrix),
[@wojo](https://github.com/wojo),
[@xjqx2z](https://github.com/xjqx2z),
[@yguanrong](https://github.com/yguanrong),
[@Yuepixel](https://github.com/Yuepixel),
[@YvesLaRose](https://github.com/YvesLaRose),
[@ZackSample](https://github.com/ZackSample),
[@zweck](https://github.com/zweck).

[docs/credits.md](docs/credits.md) names whose Python engine work each part of the native engine carries.
