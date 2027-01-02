# A one-slot prompt cache specification

Run this optional check at the repository root with Python 3, Lean 4.24.0
(including Std) and the Zig version in [`.zig-version`](../../.zig-version) on PATH.

```sh
python3 tools/cache_proof/replay.py
```

[Slot.lean](Slot.lean) models a single snapshot at a fixed token prefix.
A loan records the salt that obtained it. On invalidation, the state remains
allocated until the final loan returns. A new keep can touch a matching live
entry but cannot replace an entry with outstanding loans. Release covers
cancellation and the ownership effect of a successful restore. A failed
restore expires the entry and returns a loan. A release or failure with no
loan is a driver no-op, never a call with an invalid pointer.

The induction in `safe_trace` covers every finite ordering of these atomic
events from an empty slot. Every outstanding loan has the resident owner's
salt. The lemmas also check that a different salt misses, cancellation
undoes a successful borrow, clear preserves held loans and the final
release reclaims an invalidated slot. Borrowers of a given snapshot are
interchangeable here. The model has unbounded counts and no timing or
threading assumptions. It does not address progress, allocation failure,
counter overflow, multiple prefixes, disk or GPU operations.

Two bit-vector lemmas separately check the high-bit marker and injectivity
of [the first word](../../zig/src/core/cache_salt_key.zig) for an arbitrary
**fixed** mask on admitted inputs. Different salts can yield colliding
masks. Correct lookup also depends on checking the owner.

## Connecting the model to the implementation

Lean emits 16 seeds and 12 successors per seed. The tenants are an absent
salt, zero and the high bit alone. Each has zero to two live borrowers or
one to two draining borrowers. The last seed is empty. The low two bits
identify the tenant (zero for empty), bits 2–3 count loans and bit 4
indicates draining. Columns after the seed give keep, borrow and forget
for each tenant, then clear, release and failure.

[The host replay](../../zig/src/core/cache_proof_test.zig) constructs each
seed through the store with identical prompt words for all tenants, then
compares each successor, ownership, charges and live snapshot count. It
also checks the returned keep and borrow results. Only this finite replay
connects the Lean model to the Zig implementation. The proofs apply to
the model. A changed expected cell must fail the replay at its seed and
event. Removing the salt comparison from the Lean borrow rule breaks the
miss and safety proofs.

## Optional Rattle cross-check

```sh
work=$(mktemp -d)
python3 tools/cache_proof/replay.py --emit "$work/slot.rt"
rattle-validate "$work/slot.rt" "$work/build" && timeout 30 "$work/build/app"
```

The first command in Python also runs the host replay and writes a fresh
Rattle program using [slot.rt](slot.rt). Each group of 12 expected results
occupies 60 bits. The Rattle implementation uses a packed integer instead
of Lean's loan list. Its executable returns zero on agreement or the first
mismatching seed plus one. Changing the owner equality in the Rattle
borrow rule to inequality is a negative control.

The last command requires an external experimental AArch64 Linux Rattle
port with an application-word validator. It is optional and is absent from
the upstream Rattle checkout. Checking a translation and running the
emitted program are separate checks. Neither supplies a proof of the
compiler, the Zig implementation or a deployed model.
