//! What a family's prompt-cache states depend on beyond their position.
pub const Rules = struct {
    /// Tokens past the position a state read (Flash Next's MTP head keys row at-1 with token at: 1).
    lookahead: u32 = 0,
    edit_cache: ?bool = null,
    /// Prompt kernels that change arithmetic with a chunk's rows: resume and keep only at the request's chunk starts.
    planned: bool = false,
    /// A planned family's own zero-anchored chunk rows, its starts when a request names none (0: none).
    grid: u32 = 0,
    /// A mark other than the history's is kept only this far from every other mark and the resume point.
    min_gap: u32 = 256,
    /// Shorter prompts keep only the history's mark, at a chunk end (`chunk`); a planned family's marks add no call.
    min_prompt: u32 = 4096,
    /// Rows an unplanned pass's chunk runs from its resume point or last cut (1: any row; 0: short prompts keep none).
    chunk: u32 = 0,
    /// Unplanned passes also cut at Request.chunks and decoded-span edges (false: only their own grid and marks).
    chunk_starts: bool = true,
    /// Marks always end chunks; false when a backend may capture them inside a chunk without splitting it.
    chunk_marks: bool = true,
    /// Background reply passes kept at their end: .on drops a history mark near the resume point, .waits keeps it.
    warm: enum { off, on, waits } = .off,
    /// A warm pass keeps its end only where `usable` resumes it; its marks still keep (false: any end, as before).
    warm_usable: bool = false,
    /// Planned stores may resume arbitrary kept endpoints only when device-qualified.
    any_endpoint: bool = false,
    /// A reply-end keep may include rows consumed by decode only when prefill can reuse them.
    allow_decoded_reply: bool = true,
    /// A paged store (prompt_radix.zig): the tokens a page holds, where its marks and resumes sit (0: not paged).
    page: u32 = 0,
    /// Keep the prompt's last page for a later turn whose history it did not name (unpaged: last chunk, none named).
    tail: bool = false,
    /// Repeated raw prompts keep near their end; only families that allow any-row cuts opt in (0: off).
    repeat_min: u32 = 0,
    /// Image and keyed prompts also count as repeats, under the key lookups and saves use (false: raw prompts only).
    repeat_keyed: bool = false,
    /// Keep one before where the prompt parts from the one it resumed (a miss: the longest kept one), however near.
    fork: bool = false,
    /// Spacing of a bounded ladder of checkpoints under the history (0: off; only chunk-invariant families opt in).
    intermediate: u32 = 0,
    /// Checkpoints kept from the ladder at most, the largest positions first.
    intermediate_most: u8 = 0,
    /// Prompts shorter than this, and ladder positions before it, keep none.
    intermediate_min: u32 = 32768,
    /// Message starts a request keeps states at, latest first; the rewind moves to its message's start (0: off).
    message_starts: u8 = 0,
    /// Reserve part of the message-start cap for the earliest eligible starts after the head (0: latest only).
    head_message_starts: u8 = 0,
    /// Minimum surviving tail tokens after the last deleted span for zero-RoPE KV splice (0: off; Inkling2: 1027).
    splice_min_tail: u32 = 0,
    /// Opt-in 0-length hole parity gate: route exact prefix hits through copy-on-write splice([at/2, at/2)).
    splice_zero_test: bool = false,
    /// Lossless KV compression for RAM and disk prompt cache (default off; TF_KV_COMPRESS_LOSSLESS=1 opts in).
    lossless_compress: bool = false,
    /// Token IDs that open a reasoning block (e.g. `<think>`, `[THINK]`) for pre-reasoning prefix anchoring.
    reasoning_open_tokens: []const u32 = &.{},
    /// True when the chat template preserves `0..history` as an exact prefix after stripping prior reasoning.
    reasoning_strip_preserves_prefix: bool = false,
    /// Minimum marginal new prefill tokens before paying an interior split+copy (0 uses `min_gap`).
    min_interior_split_gain: u32 = 0,
    /// Linear split+copy cost weight in permille of anchor position (50 = 5% of anchor; 0 disables linear deferral).
    split_copy_cost_permille: u16 = 50,
};
