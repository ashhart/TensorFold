# Indexed verbatim suffix drafts

`TF_INDEXED_SUFFIX=1` selects a host copy proposer in the shared lane worker. The default is `0`, which retains the existing proposer and scheduling. The setting accepts only `0` and `1`; an empty or malformed value fails startup by name. Turning drafts off for a request still disables every copy proposal.

The index stores the most recent 8,192 committed tokens for each request. Keys contain 3, 4, 5 or 10 complete token IDs. A linked occurrence ring and a hash table retain at most four nodes per token; overwriting a ring slot unlinks its old nodes and removes unused keys. Table capacity is reserved once. Queries inspect at most 64 occurrences per key, longest key first, and return at most 64 continuation tokens. Short or crowded histories may conservatively yield no proposal.

Two earlier occurrences must agree on the offered continuation. The pending token and speculative tails can complete a query key but never enter the index as evidence. Only committed history advances it. Truncation or a changed append seam rebuilds the retained history; each new request owns a separate index.

A 10-token suffix with at least six agreed continuation tokens can select a copy window before neural chain encoding. The six-token minimum also respects request room and the configured copy cap. Shorter matches can supply ordinary verified copy windows while retaining neural drafting. The existing target verifier, sampler and accepted-state commit remain authoritative. Copy-only calls still absorb accepted target rows into the neural head's cache so a later miss can resume its ordinary chain.

A partially or fully rejected proposal starts exponential backoff: 2, 4, 8 and up to 256 completed non-forced target rounds, including landed pipelined draws. Queued work, forced replacements and repeated lookups do not consume backoff. Fully accepted proposals clear the failure count. Forced output and requests with drafts disabled retain their existing paths.

`zig build -j2 test-indexed-suffix-host` checks bounded storage, incremental/rebuilt equivalence, corroboration, query isolation, failure cleanup, strict setting parsing, chain admission and exact target output through the real lane core and worker. Device checkpoint equality, memory and throughput measurements are separate qualification work. This host implementation carries no measured inference speedup claim.
