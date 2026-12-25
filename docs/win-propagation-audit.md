# All-Models x All-Backends Win Propagation Audit

[`tools/win_propagation_audit.py`](../tools/win_propagation_audit.py) inspects TensorFold's live source tree (`zig/src/families/` and `zig/kernels/`) to generate a code-grounded **All-Models x All-Backends Lossless Win Propagation Matrix** across Metal, CUDA, Vulkan, XPU, and CPU.

Every `Y` cell is backed by concrete backend-attributed non-test source or kernel code in the checkout. Line and block comments are stripped before matching; test, selftest, fixture, and contract files (`*_test.zig`, `*_selftest.zig`, `*_test_*.zig`, `*_tests.*`, `*_fixture*.zig`, `contract_*`, `tests/`, `controls/`, `fixtures/`) are excluded. Non-tracked backend files (`hip`, `rocm`, `hexagon`) are isolated so they never inflate tracked backend cells, and shared family host/config files are recorded separately under per-family `shared_wins` in `--json` output rather than broadcast onto unimplemented backends.

## Tracked lossless wins

| Win ID | Scope |
| --- | --- |
| `int_ordered_argmax` | Integer bit-ordered BF16/FP16 greedy argmax preserving exact subnormal ordering |
| `ozaki2_exact_crt` | Multi-modulus Ozaki-II exact CRT dense and MoE GEMM accumulation |
| `exl3_routed_moe` | Native EXL3 routed MoE expert kernels and decode dispatch |
| `device_spec_verify` | Device-side DFlash-2, MTP, or draft-tree verification kernels and hooks |
| `paged_radix_cache` | Paged KV pool and radix prefix sharing (`TF_KV_SHARE` / `kv_pages` / `snap_fork`) |
| `strict_tool_grammar` | Family decode/verify integration with strict grammar masks or tool-call hooks |
| `tfsnap_session` | Lossless `.tfsnap` session snapshot, exppack, or hibernation support |

## Usage

Print the Markdown matrix and coverage summary:

```bash
python3 tools/win_propagation_audit.py
```

Emit machine-readable JSON (including per-cell evidence file paths, `shared_wins`, and gap lists):

```bash
python3 tools/win_propagation_audit.py --json --check-coverage
```

Inspect a branch or commit diff for single-family or single-backend win touches that have uncovered sibling cells (`--diff-base` resolves and verifies the commit via `git rev-parse --verify` and rejects option-like or non-commit values):

```bash
python3 tools/win_propagation_audit.py --diff-base origin/main
```

Pass `--fail-on-single-scope` with `--diff-base` to exit `1` when a diff touches a lossless win in only one family or only one backend while sibling cells remain uncovered, or pass `--min-coverage WIN_ID=COUNT` (strict non-negative integer `COUNT`) to guard against coverage regressions. Unknown `--family` or `--win` filters, invalid `--diff-base` revisions, and malformed `--min-coverage` entries fail closed with exit `2`.

## Matrix cell legend

Each cell displays 5 characters in backend order `M C V X P` (`metal`, `cuda`, `vulkan`, `xpu`, `cpu`):

- `Y`: win detected in backend-classified non-test source or kernel code for that `(family, backend)`.
- `-`: backend is implemented for that family, win not yet detected on that backend (propagation candidate).
- `.`: backend is not implemented for that family.

## Related documentation

- [Optimization ledger](optimization-ledger.md): cross-family speed and memory optimization tracker.
- [Kernel contract](kernel-contract.md): exactness gates every ported kernel must satisfy.
