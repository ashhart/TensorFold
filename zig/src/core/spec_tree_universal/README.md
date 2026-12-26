# Draft trees for a backend that only runs chains

A draft tree holds several guesses for the same position. Many model families can only verify a chain, so they refuse
trees. This folder runs a tree as chain windows, so such a family can take trees without a new operator or kernel.

The first chain is the pending row and its first children. If the target draws a later sibling's token, the adapter undoes
the window and runs one more chain through that sibling. It ends when the target's draw is no draft in the tree.

Every chain starts at the window's first row, even where an earlier chain already ran some of its rows. The rest of the
engine counts on that. Penalties read the reply's tokens as they stood before the window, a drafter reads the features of
the last window only, and a stop or a thinking budget may still cut the path at any row.

## Why replies stay exact

The family draws every row by its own rule, at the position the undrafted reply would use. A draft stays only where that
draw is the very token. So a reply with trees is the undrafted reply for the same seed, token for token.

Rejection sampling is not used. It keeps the distribution, but it changes the reply for a given seed.

## Attaching a family

| The trees come from | Use | It needs |
| --- | --- | --- |
| The family's own draft head | `Trees.attach` | A field in the backend, its vtable known at compile time |
| A drafter outside the family | `Drafting` in place of `lanes.drafted` | The target backend, the drafter and the hooks below |
| Any other backend with a run-time vtable | `Trees.wrap` | A function that finds the `Trees` from the backend's pointer |

A family with its own head:

```zig
const Trees = @import("core").spec_tree_universal.Trees(@import("lanes"));

trees: Trees, // a field of the backend: .init(gpa), and deinit with the backend

/// Put the stream's caches back to where its last verify began.
fn undo(ptr: *anyopaque, w: Window) anyerror!void { ... }

const vtable = Trees.attach(Backend, "trees", chain_vtable, .{ .undo = undo, .rows = 16 });
```

A target with a drafter outside it:

```zig
pair = try Drafting(lanes).init(gpa, target, drafter, .{ .undo = undo }); // where it stays: `backend` points into it
const backend = try pair.backend();
const facts = pair.facts(target_facts);
```

The hooks are the same in all three:

| Hook | Default | Meaning |
| --- | --- | --- |
| `undo` | required | A `keep` of no rows: none of the last window stays, recurrent state included |
| `rows` | 64 | The most rows one forward takes. Set it no higher than the width the family is exact at |
| `again` | false | True only if a second verify, before the keep, leaves the other streams' windows alone |
| `spare` | none | `fork`, `adopt` and `free` for lanes that run other chains of a tree in the same forward |

With `again` false, set the model's `shared_trees` to false too, so the lane engine plans trees only for a stream alone.
`Drafting` does this itself and ignores `again`, because `lanes.drafted` keeps only the windows of its last verify.

The family must meet two conditions:

- **A row draws the same token in any chain window that holds its ancestors.** The adapter compares rows that run twice and
  stops with `BranchUnstable` if they differ. It cannot see a difference in a row that ran once.
- **Its verify is not split in two.** `attach` refuses a vtable with `verify_issue` at compile time, `wrap` at run time.

A window that cannot be resolved is refused by name before any forward, for example `SharedTrees` or `TreeDraws`.

A round without trees goes to the family as it came, and nothing is allocated for it.

## What it costs

On one lane a second chain is a second forward, and it runs the accepted rows again. What it saves is a drafter's pass. So
on one lane a tree pays only if both of these hold:

- Its second guesses have drafts of their own behind them. One without any costs a whole forward for a single token.
- The drafter's pass takes a good part of a forward's time.

Spare lanes run the chains in one forward, with more rows in it. A family with its own tree forward needs the fewest rows,
since it runs each shared row once, and is still better off with that.

The lane engine does not know this yet. It prices a tree by its number of rows alone, so on one lane it may well pick trees
that do not pay. Measure a family before switching trees on. `Trees.stats` counts forwards, repeated rows and the wins of
spare lanes.

A drafter that learns how often its nodes land, as DFlash2 does, learns less through `Drafting`. It is told only of windows
that ran its tree's first nodes in order, never of a tree that branched.

No backend is attached yet. DeepSeek-V4.1 uses the resolver (`resolve.zig`) directly for its own chain-only slots.

`zig build test-spec-tree-universal-host` runs the tests. They need no GPU and no model.
