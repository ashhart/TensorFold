# Prompt-Cache Salt Keying and Room-Budget Formal Policy

This directory holds machine-checked [AnTT](https://github.com/anthropics/rattle) proofs and an executable Rattle
policy covering TensorFold's prompt-cache keying and budget-control invariants:

- `zig/src/core/cache_salt_key.zig` (`SaltKey.antt`):
  - `word0_sets_disk_bit`: bit 31 (the disk-exclusion marker) is set on word 0 for every token and salt mask.
  - `word0_in_u32` and `word_later_in_u32`: masked words remain strictly within `u32`.
  - `word0_injective`: fixed-salt zero-collision proof across all `2^31` text tokens on word 0.
  - `word0_mask_injective`: distinct low-31 salt masks never collide on word 0 for a fixed token.
  - `word_later_injective`: fixed-salt zero-collision proof across all `2^32` words on positions `1..3` (preserving bit 31).
  - `high_bit_word0_collides`: proves why `cache_salt_key.salted` must reject high-bit word 0 (`UnsupportedCacheSaltPrefix`).
  - `tail_preserved`: indices `>= 4` are preserved verbatim without masking.
- `zig/src/core/cache_room.zig` and `zig/src/core/cache_credits.zig` (`CacheRoom.antt`):
  - `budget_le_cap` and `budget_le_req`: `cache_room.fit` clamps `store.budget` to `@min(cache_cap, bytes)`.
  - `restoring_never_evicted` and `borrowed_never_evicted`: active restore and borrowed snapshots stay immune to eviction.
  - `evict_strictly_decreases`: evicting any positive-size entry strictly reduces `held`.
  - `credit_count_bounds` and `credit_count_covers_bytes`: `Layout.count` stays in `[1, units]` and covers requested bytes up to pool capacity.

## Replay

Run the pure-Python differential checks and (when AnTT / Rattle are installed) dual-kernel proof replay, planted negative
controls, and ARM64 word validation via:

```sh
ANTT_BIN=/path/to/antt \
ANTT_CORE_BIN=/path/to/antt-core \
ANTT_STD=/path/to/rattle/src/antt/lib \
RATTLE_VALIDATE=/path/to/rattle-validate \
python3 -m unittest tools/tests/test_formal_cache_salt.py -v
```

Without those environment variables, the pure-Python reference checks run and the AnTT/Rattle replay tests skip cleanly.
