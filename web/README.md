# TensorFold Web

A web interface for [TensorFold](https://github.com/ashhart/TensorFold): pick a model that fits the machine, run it,
watch it work, chat with it, teach it (Living Weights), measure it and connect tools to it, from a browser tab. In daily
use on a Mac mini M6 (Metal) and two DGX Spark GB10 (CUDA). Tested with TensorFold 1.0.11 on the Mac and 1.0.9 on
the Sparks: those are the releases installed there for now, not a limit, as TensorFold Web reads what the installed engine
offers (`capabilities --json`) and takes the newest native release it finds. Working name: the TensorFold name and
logo are yours, and their use here is for you to agree to (`docs/questions-for-ash.md`, A1).

`docs/features.md` describes every screen and the module behind it; `docs/questions-for-ash.md` lists what TensorFold Web
would like from the engine, with the bugs found on 1.0.7 and checked again on 1.0.9.

## Run it

```bash
uv sync --frozen --extra dev                   # locked dependencies from uv.lock
. .venv/bin/activate
tensorfold-web                               # http://127.0.0.1:8090, opens the page
tensorfold-web --mock-engine                 # without a model: a stand-in engine on port 8080
tensorfold-web --engine-url http://engine.local:8080   # watch a TensorFold running elsewhere
tensorfold-web --host 0.0.0.0 --token <secret>        # reachable from other machines, the controls behind a token
tensorfold-web service install               # keep it running (launchd on macOS, a systemd user unit on Linux)
```

Tests: `pytest` and `cd ui && npm test`; lint: `ruff check`. The page is prebuilt in `tensorfold_web/ui_dist/`, so running
TensorFold Web needs no Node; to work on the page: `cd ui && npm install && npm run dev` (proxies `/api` and `/engine` to
TensorFold Web on 8090), then `npm run build` to refresh `tensorfold_web/ui_dist/`.

## How it is built

- `tensorfold_web/`: a Python package (FastAPI, Python 3.11+). It detects the machine (`machine.py`), computes for each catalog
  entry whether it fits the memory (`fit.py`, `catalog.py`), starts, adopts and stops the engine as a child process that
  outlives TensorFold Web (`engine.py`, `native.py`, `engines.py`), downloads checkpoints into the Hugging Face cache
  (`pull.py`), relays the engine's HTTP under `/engine/` so the browser talks to one origin (`proxy.py`), and serves the
  page. Conversations, Bench runs and usage are kept in SQLite under the user's config folder.
- `ui/`: TypeScript, React and Vite, built to static files shipped inside the Python package.
- `tests/`: pytest against a stand-in engine (`tensorfold_web/mock_engine.py`) that speaks the same HTTP as TensorFold.
- `pocket/`: a separate demo page, outside the package, that runs a small model in the browser and checks its tokens
  against the native server ([how to run it](pocket/README.md)).

Sources follow CONTRIBUTING's 600-line limit. HTTP routes, engine control, benchmark modes, learning and reports are split by responsibility.

The opening screen is a new chat. Saved conversations live in the sidebar. Models contains My models, Discover, Learning and API; its Benchmarks button opens measurements and Compute and clusters opens a drawer. Settings has its own section list, including setup checks and version information. Existing feature links and keyboard shortcuts still work; Cmd-K opens commands and the header button hides the sidebar.

Startup reads local catalog metadata and polls the configured engine. Only opening Discover, refreshing sizes there, or requesting a download contacts Hugging Face. Engine and peer RPCs go directly to the configured address without using system proxy settings. The development stand-in reports the native version generated from `build.zig.zon` during the UI build.

## What it uses from TensorFold

The native binary (`tensorfold-native` or `tensorfold`, found on PATH, `TENSORFOLD_BIN`, Homebrew and the archives'
usual places):

- `capabilities --json`: the families and formats it serves on this chip, the `serve` flags;
- `info <model>`: a downloaded checkpoint's weights, memory floor and context;
- `serve <model> --host … --port …` with `--context`, `--thinking`/`--no-thinking`, `--slide` for a copy that learns,
  `--cortheon` when Settings' Web research is on (off by default), and the API key through `TENSORFOLD_API_KEY` (never on the command line); the startup lines are read for the admitted
  context, the load time and the CUDA sizing.

Its HTTP API: `/health`, `/metrics`, `/v1/models`, `/v1/chat/completions` (streamed, with the `tensorfold` and
`speculative` blocks, `"draft": false` for the exactness check, log-probabilities for KL), `/v1/completions` with
`prompt_logprobs` (KL over every position of a fixed text, CUDA from 1.0.8), `/v1/messages`,
`/v1/responses`, and Living Weights' `/v1/slide/learn` and `/v1/slide/graph`. The frozen Python line (0.6.6) is used
only for the families the native engine does not serve yet, when it is installed in TensorFold Web's environment.

## License

Apache License 2.0, as TensorFold. The logos in `ui/src/assets/` belong to their owners; each folder's README says
where each one comes from.

Downloads are limited to the shipped catalog's checkpoints and their required or optional drafters.
Custom repository IDs are refused, including from authenticated clients. A download resolves one
40-hex commit and its file sizes before checking disk space, and the child fetches that exact revision.
If the hub cannot supply a commit and complete sizes, the request fails with HTTP 502 and can be retried.
The progress object includes `revision`. Existing Web token, Host and Origin checks also cover `/api/pull`;
tokenless loopback mode still accepts same-origin and non-browser local callers for catalog downloads.
