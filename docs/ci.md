# Contributor and PR CI

TensorFold separates fast PR feedback, full No-GPU host builds, and label-triggered hosted checks so external
contributors get quick results on ephemeral GitHub-hosted runners without exposing privileged boxes or secrets.

## 1. Automatic checks on every pull request

All PR workflows run on GitHub-hosted ephemeral runners with `permissions: contents: read` and no secrets:

- **`PR fast checks` (`.github/workflows/pr-fast.yml`):** runs in ~1 minute on every PR (including forks):
  `tools/pr_check.py` (600-line cap, lean diff, import cycles, zero-lossy gate, hygiene warnings), `git diff --check`, CUDA primitive
  and PDL SASS fixture checks, CI tool tests, `zig fmt --check`, and Windows portable-name checks.
- **`No GPU` (`.github/workflows/no-gpu.yml`):** classifies changed paths with `tools/ci_scope.py` so docs-, app-, or
  web-only PRs skip irrelevant Linux jobs, runs parallel `pytest -n auto`, and runs the fast Linux Zig host suite
  (`test test-cuda-host test-host-ci-linux-fast`) on PRs while keeping full `test-host-a`, `zig-b`, Windows, macOS,
  and `release-paths` on `main`, nightly, and manual dispatch. Pushes to `main` let an in-progress run finish to save
  fresh caches, `release-paths` and `zig-macos-dev-tools` deduplicate cache keys by shared-source hash, and each
  `lead/train-*` branch keeps its own concurrency group. Full local CI on the landing train remains the merge gate.
  Every suite a PR runs is pinned to `test-host-a`, because only its job saves the build cache that PRs restore.
  `test-host-b` leaves out whatever `test-host-a` runs, so only the two together are a full run.
- **Scoped workflows:** `app.yml`, `web.yml`, `pack-compare.yml`, and `runtime-feed-checks.yml` run on matching paths
  and all expose `workflow_dispatch` so fork owners can run them manually on their own fork before opening a PR.

The fast checks also run `python3 tools/doc_links.py`, which fails on any broken local link or heading anchor in the
repository's Markdown. It reads every page except `CHANGELOG.md`, whose old entries keep the links they shipped with.

## 2. One-command local CI for contributors

Run the same checks locally before pushing with `tools/ci_local.py`:

```sh
python3 tools/ci_local.py --mode fast                # static, lean, doc links, fmt, env_names, fixtures
python3 tools/ci_local.py --mode changed --markdown  # fast + only suites touched vs origin/main
python3 tools/ci_local.py --mode full                # full OS No-GPU host suite
python3 tools/ci_local.py --mode gpu --backend metal # local Metal/CUDA/HIP kernel contract
python3 tools/ci_local.py --mode changed --dry-run   # preview commands without running
```

`--markdown` prints a redacted receipt (home paths, hostnames, and non-loopback IPv4 addresses masked) ready to paste
into the PR template.

## 3. On-demand PR checks via maintainer labels (PR-scoped, hosted runners only)

Maintainers can trigger heavier on-demand checks on any open PR directly from GitHub's PR label sidebar (or via
`gh pr edit <N> --add-label <label>`). No `issue_comment` trigger, PAT, or self-hosted runner is involved:

| Label | Where it runs | What it checks |
| --- | --- | --- |
| `ci:fast` | `ubuntu-24.04` (PR scope) | Fast PR gate on the PR head |
| `ci:full` | `ubuntu-24.04` (PR scope) | Full Linux No-GPU Zig host suite (`test-host-a` + `test-host-b`) |
| `ci:cuda-compile` | `ubuntu-24.04` (PR scope) | Installs `nvcc` + `cuobjdump`, compiles CUDA fatbins/contract images/CLI, runs `check-pdl-loads` |

Security properties of `.github/workflows/pr-ci-labeled.yml`:
- Triggers on `pull_request` (`labeled`, `synchronize`) with `permissions: contents: read`, `persist-credentials: false`,
  zero secrets, and GitHub-hosted `ubuntu-24.04` runners in the PR's own isolated cache scope (PR code cannot write
  `main`'s Actions cache).
- Because GitHub enforces repository label permissions natively, only collaborators with label permission can apply
  `ci:*` labels; once labeled, subsequent pushes re-run the check automatically until the label is removed.

## 4. One-time GitHub repository settings

1. **Fork PR auto-runs (Settings -> Actions -> General -> Fork pull request workflows from outside collaborators):**
   choose *"Require approval for first-time contributors who are new to GitHub"* (safe only while no self-hosted runner
   is attached to the repository).
2. **Optional Actions variables:** `TF_CUDA_APT_VERSION` (default `13-0`) and `TF_CUDA_COMPILE_SMS`
   (default `80,86,89,120,121`) customize `ci:cuda-compile`.
3. **SHA pinning (Settings -> Actions -> General):** every workflow in `.github/workflows/` pins all third-party
   actions by full 40-character commit SHA (enforced by `tools/test_ci_workflow_conditions.py`), so requiring
   full-length commit SHA pinning can be enabled cleanly once this change lands on `main`.
