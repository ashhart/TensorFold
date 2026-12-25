# Copy-on-write forks of a cached prompt

A fork is a named pin on a prompt the server has already cached. Requests that name it all resume from the same KV
pages, so an agent swarm or a tree search prefills its shared text once. No KV rows are copied to open a fork or to
start a branch from it.

This folder holds the registry (`forks.zig`), the HTTP contract (`contract.zig`) and their checks. No route serves
the contract yet, and a store's forks are off until its owner sets `Store.forks.limits`.

## HTTP contract

### `POST /v1/kv/fork`

The body is the shared part of a `/v1/chat/completions` body (`messages`, and `tools` if the branches send them), or
`prefix`: the first token ids of the rendered prompt, as `POST /v1/imprint/forget` takes them. Three more fields are
optional:

| Field | Default | Meaning |
| --- | --- | --- |
| `ttl_seconds` | 600 | Idle seconds the fork lives, 1 to 3600. Each branch that ends starts the time again. |
| `min_tokens` | unset | Accept a state this long. Unset, the state must reach the last place this prompt can be cut. |
| `cache_salt` | unset | As on a chat request. Every branch must send the same one. |

```json
{"id":"kvf_5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a","object":"kv.fork","tokens":199680,"pages":390,"expires_in_seconds":600}
```

`tokens` is what no branch prefills again. A fork never prefills anything itself: send the prompt once as an ordinary
request, then fork it with the same `messages`. Prompt images and audio are outside this contract for now.

Some models' states also read the token after them (Flash Next, Nemotron). Their forks end early enough that this token
is shared text too, so a branch may go on with any token. A history that ends exactly on a page edge may then have no
state to fork, and gets `kv_fork_not_cached`: add a word to it, or accept a shorter state with `min_tokens`.

### `kv_fork_id` on `/v1/chat/completions` and `/v1/responses`

The request's prompt must repeat every token the fork holds, under the same `cache_salt` and the same API key, and add
at least one. It then resumes at the fork or deeper. If it cannot, it is refused by name before any prefill. The tokens
it draws are those the same request draws without the field.

### `DELETE /v1/kv/fork/{id}`

```json
{"id":"kvf_5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a","object":"kv.fork.deleted","deleted":true,"in_use":3}
```

Later requests no longer find the fork. The `in_use` requests that already named it finish as if it were still there,
and its pages go back when the last of them ends.

### Refusals

| Status | Code | When |
| --- | --- | --- |
| 400 | `kv_fork_bad_id` | `kv_fork_id` is not `kvf_` and 32 lower-case hex digits |
| 400 | `kv_fork_bad_ttl` | `ttl_seconds` is outside 1 to 3600 |
| 400 | `kv_fork_mismatch` | The prompt differs from the fork's tokens or salt, or adds nothing to them |
| 404 | `kv_fork_not_found` | Never opened, deleted, out of time, or opened by another API key |
| 409 | `kv_fork_not_cached` | No kept state reaches far enough into the prompt |
| 409 | `kv_fork_lost` | A flush, a forgotten prefix or a failed restore dropped the state |
| 409 | `kv_fork_unaligned` | The request's own prompt chunks do not start where the fork ends |
| 429 | `kv_fork_limit` | The server holds as many forks as it may |
| 429 | `kv_fork_no_room` | The fork would leave too few pages for the other requests |
| 501 | `kv_fork_unsupported` | The model runs without a paged prompt store that can hold forks |
| 503 | `kv_fork_no_memory` | The host ran out of memory while opening the fork |

## How a fork holds pages

`open` finds the deepest kept state inside the shared text, pins its tree node and takes one pool reference on every
page of its path. These hold after every operation:

1. A page's holders are the streams that map it, the tree, the kept state it belongs to and the forks, each once.
2. The forks' reference on a page counts the live forks that name it, and is given back with the last.
3. A live fork's state is in the tree, and its pages are that state's path and own pages.
4. A page a fork names has another holder too, so the pool never counts it as one an eviction could free.
5. Nobody writes a page with two holders. A branch writes only pages from its own promise.
6. A branch that attached resumes at its fork or deeper, or fails by name.
7. Forks stay within `limits.pages`. Set from `room`, that leaves a lone request of the largest size its pages. At
   least one of the store's state slots is never pinned.

Because a branch resumes through `Store.begin`, its rows come from the same restore and the same prefill as any cached
request's. A fork adds no arithmetic, so it cannot change a token.

The registry belongs to the store and runs on the engine's thread. It has no lock. A request calls `attach` when it is
admitted, `honoured` once its pass has begun and `detach` when it ends, whatever ended it. The engine calls `expire`
between rounds, so a fork nobody uses gives its pages back on time.

## Stores that can fork

The store must keep one state a node, at a page's edge. Stores that keep only pages, tails inside a page or separate
checkpoint parts answer `kv_fork_unsupported`. So do states that lend pool pages without naming them
(`Snapshots.reclaimable` without `pool_pages`). A family whose states hold pages of their own should list them in
`pool_pages`, and an empty list when they hold none. Until it does, their whole size counts against the forks' room.

GLM lists its states' pages, so its prompts can be forked. Its states end every 2,048 tokens, and they too read the
token after them. With `TF_GLM_REQUEST_STARTS=1`, GLM-5.3-Flash keeps tails and so answers `kv_fork_unsupported`.

## Cost

Opening a fork and starting a branch each take one reference a page, about 400 for 200,000 tokens at 512 tokens a page.
A family with recurrent or window state still restores that fixed-size state for each branch. Text between the fork's
last cut and the end of the shared prompt is prefilled by every branch.

## Checks

`zig build test-kv-pool` runs `pool_test.zig` over a real page pool. `zig build test-model-check-host` runs every
interleaving of two forks and two branches of one page (`model_check/kv_fork_model_test.zig`). The contract's exact
bytes are tested in `contract.zig` with the rest of `engine_api`.
