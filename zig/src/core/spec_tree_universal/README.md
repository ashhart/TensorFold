# Draft trees for a backend that only runs chains

A draft tree holds several guesses for the same position. Many model families can only verify a chain, so they refuse
trees. This folder runs a tree as chain windows, so such a family can take trees without a new operator or kernel.

The first chain is the pending row and its first children. If the target draws a later sibling's token, the adapter undoes
the window and runs one more chain through that sibling. It ends when the target's draw is no draft in the tree.

## Why replies stay exact

The family draws every row by its own rule, at the position the undrafted reply would use. A draft stays only where that
draw is the very token. So a reply with trees is the undrafted reply for the same seed, token for token.

Rejection sampling is not used. It keeps the distribution, but it changes the reply for a given seed.

## Attaching a family

The backend gets one field and one function, and its vtable goes through `attach`:

```zig
const Trees = @import("core").spec_tree_universal.Trees(@import("lanes"));

trees: Trees, // a field of the backend: .init(gpa), and deinit with the backend

/// Put the stream's caches back to where its last verify began.
fn undo(ptr: *anyopaque, w: Window) anyerror!void { ... }

const vtable = Trees.attach(Backend, "trees", chain_vtable, .{ .undo = undo, .rows = 16 });
```

| Option | Default | Meaning |
| --- | --- | --- |
| `undo` | required | A `keep` of no rows: none of the last window stays, recurrent state included |
| `rows` | 64 | The most rows one forward takes. Set it no higher than the width the family is exact at |
| `again` | false | True only if a second verify, before the keep, leaves the other streams' windows alone |
| `spare` | none | `fork`, `adopt` and `free` for lanes that run other chains of a tree in the same forward |

With `again` false, set the model's `shared_trees` to false too, so the lane engine plans trees only for a stream alone.

The family must meet two conditions:

- **A row draws the same token in any chain window that holds its ancestors.** The adapter compares rows that run twice and
  stops with `BranchUnstable` if they differ. It cannot see a difference in a row that ran once.
- **Its verify is not split in two.** `attach` refuses a vtable with `verify_issue` at compile time.

A window that cannot be resolved is refused by name before any forward, for example `SharedTrees` or `TreeDraws`.

## What it costs

A second chain is a second forward, and it runs the accepted rows again. On one lane it can save only the drafter's pass,
so a tree may well be slower than drafting again. Spare lanes avoid the second forward. A family with its own tree forward
is still better off with that, since it runs each shared row once. `Trees.stats` counts forwards, repeated rows and wins
of spare lanes: measure a family with it before switching trees on.

No backend is attached yet. DeepSeek-V4.1 uses the resolver (`resolve.zig`) directly for its own chain-only slots.

`zig build test-spec-tree-universal-host` runs the tests. They need no GPU and no model.
