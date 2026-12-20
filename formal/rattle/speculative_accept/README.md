# Speculative Draft Acceptance and Tree Sanitization Formal Policy

This directory holds machine-checked [AnTT](https://github.com/anthropics/rattle) proofs and an executable Rattle
policy covering TensorFold's speculative draft acceptance and tree sanitization invariants in
`zig/src/core/lanes/accept.zig`:

- `AcceptSpec.antt`:
  - `accept_len_le_k`: accepted draft prefix never exceeds the drafted window length `k`.
  - `committed_bounds`: committed token count (`1 + accepted`) stays in `[1, k + 1]`.
  - `rollback_conservation`: `accepted + rollback == k`.
  - `root_mismatch_stops_at_zero`: mismatch at the first draft token yields zero accepted drafts (root-only path `[0]`).
  - `accepted_tokens_match_target`: every accepted draft position matches the target model's pick token-for-token.
  - `all_match_accepts_all`: if all `k` drafts match the target picks, all `k` are accepted.
  - `tree_step_strict_progress`: topological parent order implies strict forward row progress along any accepted path.
  - `chain_depth_eq_row`: in a chain window, each row's depth equals its row index.
- `TreeSanitize.antt`:
  - `scan_bound_le_budget`: scanned prefix never exceeds `budget`.
  - `orphan_never_kept`: a child whose parent was dropped is never retained.
  - `forward_parent_never_kept`: a child with `parent >= index` (cycle or forward reference) is never retained.
  - `kept_child_valid`: every retained child has a strictly preceding retained parent (`q < i`).
  - `kept_before_mono`, `remap_preserves_topological_order`, and `kept_before_le_n`: index compaction preserves strict
    parent-before-child ordering and bounds output size by `n`.

## Replay

Run the pure-Python differential checks and (when AnTT / Rattle are installed) dual-kernel proof replay, planted negative
controls, and ARM64 word validation via:

```sh
ANTT_BIN=/path/to/antt \
ANTT_CORE_BIN=/path/to/antt-core \
ANTT_STD=/path/to/rattle/src/antt/lib \
RATTLE_VALIDATE=/path/to/rattle-validate \
python3 -m unittest tools/tests/test_formal_speculative_accept.py -v
```

Without those environment variables, the pure-Python reference checks run and the AnTT/Rattle replay tests skip cleanly.
