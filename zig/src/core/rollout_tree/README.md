# Rollout trees

One prompt, many continuations: a trunk that every branch repeats, branches that each draw their own tokens, and
branches of those, as an agent's tools or a search answer them. The trunk is prefilled once and stays pinned. Every
branch draws the tokens that the same prompt and seed draw when sent alone, and leaves a receipt.

Nothing serves this yet: no route and no engine host calls it. `tree.zig` decides, and a host does what it asks.

| File | What it holds |
| --- | --- |
| `tree.zig` | The schedule: what to start next, from which fork, and what each branch left |
| `keys.zig` | The seed each branch draws with |
| `receipt.zig`, `merkle.zig` | The digests of the trunk, of each branch and of the whole tree, and proofs against it |
| `pins.zig` | The tree's forks in the paged prompt store (`../kv_fork`) |
| `journal.zig` | A tree as one line of JSON, for a restart |
| `snap.zig` | That line inside a `.tfsnap` file of the trunk's session |

## Running one

```zig
var t = try Tree.init(gpa, spec, .{ .width = 16, .pins = 4 }, prompt);
for (0..16) |i| _ = try t.branch(tree.trunk, @intCast(i), &.{});
while (t.next()) |step| switch (step) {
    .fill => {}, // send t.text(id), then pins.open and t.filled, or t.unfilled
    .run => {}, // send t.text(id) under t.sampling(id), then t.ended or t.failed
    .drop => {}, // pins.close
    .cancel => {}, // end that request
};
```

`next` returns null when nothing can start. Ask again after each request that ends and each `branch` added. An
answer to a branch is a branch of it: `given` is the text the caller puts after what it drew, such as a tool's result.
`prune` drops the unfinished work at and below a branch, and `prune(trunk)` closes the tree.

A step's `from` is the fork its request names. The request holds it through `pins.attach` until it ends, and checks
`forks.honoured` once its pass has begun, so it can never prefill the fork's tokens unnoticed.

- A `fill` prefills a node's text once and forks it. The trunk is always filled first. Another node is filled only for
  two waiting branches or more, while fewer than `pins` forks are open. Otherwise its branches start from the nearest
  fork above it: slower, with the same tokens.
- A fork that a flush or its time to live took is opened again under a new name. Report it with `lost`, then `failed`
  or `unfilled` for the request it stopped. The branch runs again and draws the same tokens.
- If the store refuses the trunk's fork, a fork further down gives up its place. If that does not help and nothing is
  running, `unfilled` returns `TrunkUnpinned`: no branch prefills the trunk quietly. A caller that accepts that cost
  sets `pins` to 0, for example when the trunk is shorter than the store keeps.

## Seeds

A branch's seed depends on the tree's seed and on its path, the branch indexes from the trunk down:

```
seed(trunk) = the tree's seed
seed(P, 0)  = seed(P)
seed(P, i)  = mix(seed(P) ^ i) & (2^63 - 1)                                  for P the trunk
seed(P, i)  = mix(mix(seed(P) + depth(P) * 0x9E3779B97F4A7C15) ^ i) & (2^63 - 1)   below it
```

`mix` is `lanes.sampling.mix`. The trunk's own branches therefore draw as the `n` choices of one request do, and a
line of zeros is a chat that keeps its seed. The sampler keys each draw by its seed and position, so a line never uses
one key twice. The inner `mix` matters: `mix(0)` is 0, and without it branch 7 of seed 7 would give its own branches
the seeds that the trunk's branches already use.

## Receipts

Every digest is SHA-256. Integers are little-endian and floats are the 64 bits they are.

- `ids(x)` is the digest of token ids in decimal joined by commas, as an answer's `token_sha256` is, and then their
  number as a u32.
- Trunk: `"tensorfold rollout trunk v1\n"`, model, contract, settings (32 bytes each), 0 for greedy or 1 and then
  seed u64, temperature f64, top_k u32, top_p f64, min_p f64, then max_new u32 and `ids(prompt)`.
- Branch: `"tensorfold rollout branch v1\n"`, its parent's receipt, index u32, seed u64 (0 in a greedy tree),
  `ids(prompt)`, `ids(output)`, and one byte for how it ended: 1 stop, 2 length, 4 pruned.
- Tree: `"tensorfold rollout tree v1\n"`, the trunk's receipt, the number of branches u32 and their RFC 6962 root in
  path order.

A pruned branch keeps its place with no tokens, so a rollout cannot be left out of the tree's digest unseen. Which
branches were pruned is the caller's choice: a caller that prunes by what finished first gets a digest that depends on
time. Everything else in it is independent of width, forks, order, failures and restarts.

A receipt is not a signature. It shows which tokens belong together. That a model drew them is shown by running a
branch again, or by whoever signs the tree's digest.

## Restarts

`journal.save` writes a tree at any moment, branches in flight as waiting ones. `journal.load` takes only text written
exactly that way, works every receipt out again and compares them. `snap.In(format)` puts the text in the tool state of a
`.tfsnap` file beside the trunk's rows. The format's module is passed in as a type, for a Zig file has one module. It
takes 4 MiB of tool state, about 600,000 token ids; keep the journal of a larger tree in a file of its own.

## Checks

`zig build test-kv-pool` runs `pool_test.zig`, whole trees over a real page pool under flushes, failed restores and
too little room. `zig build test-lane-api-host` runs the other tests with `engine_api`'s. The digests they compare with
were worked out with Python's hashlib from the layouts above.
