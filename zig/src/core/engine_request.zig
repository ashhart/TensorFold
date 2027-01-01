//! A reply to decode: its prompt, limits, images and stop check (``engine_api.Request``).
const std = @import("std");
const lanes = @import("lanes");
const CallGate = @import("engine_request_controls.zig").CallGate;
const Structure = @import("engine_request_controls.zig").Structure;
const Image = lanes.stream.Image;
const Audio = lanes.stream.Audio;
const Sampling = lanes.Sampling;
const Penalties = lanes.Penalties;

/// Stop strings checked on the engine thread after each committed token; the server decodes the tail.
pub const Stop = struct {
    ctx: *anyopaque,
    check: *const fn (ctx: *anyopaque, emitted: []const u32) bool,
};

/// A reply to decode. The request and every slice in it stay valid until its ``finished`` event.
pub const Request = struct {
    /// Accounts for an external request when usage collection is enabled.
    usage: ?lanes.pocket_usage.Observer = null,
    prompt: []const u32,
    embedding: ?lanes.embedding.Batch = null,
    readout: ?*const lanes.readout.Spec = null, // an answer from the prompt's rows (Info.readouts engines only)
    max_tokens: u32,
    sampling: ?Sampling = null,
    penalties: Penalties = .{},
    /// Tokens that end the reply as ``stop`` (the token is delivered); empty when the request ignores EOS.
    eos: []const u32 = &.{},
    stop: ?Stop = null,
    /// Optional text codec for shadow suffix copies (null: raw token suffix lookup only).
    copy_codec: ?lanes.proposer.TextCodec = null,
    /// Request-local static patterns, borrowed until finished and accepted only by ordinary target verification.
    draft_patterns: ?lanes.proposer.Proposer = null,
    /// false: one token a round and no drafts, the serial reference drafted replies must equal.
    drafts: bool = true,
    draft_token_ids: []const u32 = &.{},
    /// Background work yields to foreground arrivals.
    background: bool = false,
    /// The prompt length its kept states count as (0: its own); a pass prefilling a reply carries that request's.
    born: u32 = 0,
    /// Prompt prefix lengths worth keeping for a later turn: the rendered history, then shared system blocks.
    history_len: u32 = 0,
    shared_prefixes: []const u32 = &.{},
    /// Latest user text start: a state kept before it lets an edited turn resume (0: none).
    rewind_len: u32 = 0,
    /// End of the latest user message in this prompt (0: unknown); background reply passes leave it unknown.
    user_end: u32 = 0,
    /// Prompt chunk starts after 0 (Python PrefillPlan); empty selects the engine's plan.
    chunks: []const u32 = &.{},
    /// Where each message the chat template renders begins, sorted, past 0; empty for raw prompts (never a cut).
    message_starts: []const u32 = &.{},
    /// Token offset where an open reasoning header starts in `prompt` (0: none or auto-detect).
    reasoning_open_at: u32 = 0,
    /// Tokenizer ID of the active single-token reasoning opener (`<think>`, `[THINK]`, etc.), when known.
    reasoning_open_token: ?u32 = null,
    /// Sorted, nonempty, separated decode intervals [start,end); an empty list uses prompt arithmetic.
    decode_spans: []const [2]u32 = &.{},
    /// Most reply tokens inside a think block before the engine writes ``think_close`` (0: no limit).
    think_budget: u32 = 0,
    think_close: []const u32 = &.{},
    think_end: ?u32 = null,
    /// The header a reply opens a thought with; one that opens otherwise is an answer (empty: it opens thinking).
    think_prefix: []const u32 = &.{},
    /// Reply token cap after ``think_end``, within ``max_tokens`` (0: ``max_tokens`` alone; Info.answer_limit).
    answer_max: u32 = 0,
    /// The offered tools as JSON text, for drafters that propose a call's structure; empty: no tools.
    tools_json: []const u8 = "",
    /// Set only when ``Info`` says the engine enforces it.
    call: ?CallGate = null,
    structure: ?Structure = null,
    /// Proposals only, never a binding mask; ignored with a structure or when drafts are disabled.
    draft_hint: ?@import("engine_request_controls.zig").DraftHint = null,
    /// Stop a short exact cycle while the think block is open.
    loop_guard: bool = false,
    /// With ``loop_guard``: the reply ends where the guard fires, with no forced close and no answer after it.
    loop_stop: bool = false,
    /// Prompt row (assistant header's last) where routed lessons decide whether to act (null: none).
    decide: ?u32 = null,
    /// The shipped model: no learned neuron acts, no prompt state is kept or reused (a lesson's writer).
    untaught: bool = false,
    /// Logprob rows for each reply token with this many best tokens (0..20), when ``Info.logprobs``; null: none.
    logprobs: ?u8 = null,
    /// Rows after the first prompt token, with ranks and this many best tokens, when ``Info.prompt_logprobs``.
    prompt_logprobs: ?u8 = null,
    /// Images whose rows replace placeholder tokens of ``prompt``, in order; only when ``Info.vision`` is set.
    images: []const Image = &.{},
    /// Audio clips whose rows replace placeholder tokens of ``prompt``, in order; only when ``Info.audio`` is set.
    audios: []const Audio = &.{},
    /// The prompt as the prompt cache matches it (each image's placeholders by its content); empty: ``prompt``.
    cache_key: []const u32 = &.{},
    handoff: ?@import("lane_export.zig").Handoff = null, // kv_transfer_params.mcdma_handoff (#1594 step 2b)
    /// Unread streamed tokens counted by the server's mailbox; null: not watched.
    unread: ?*const std.atomic.Value(u32) = null,
    /// ``cache_key`` is salted (cache_salt): the lane host neither drafts from nor adds to Recall's shared record.
    salted: bool = false,
    /// A streamed prompt can report progress before its first token.
    return_progress: bool = false,
    /// The full salt id that produced `cache_key`, compared separately from its non-injective masked words.
    cache_salt: u64 = 0,
    /// --confidential-keep-seconds: seconds this request's kept states live (0: it neither keeps nor resumes).
    keep_s: u32 = 0,
    /// #2349: a handover scope's private prompt store (0: the shared cache). Never falls back to the shared one.
    scope: u64 = 0,
    /// Folded Memory Weights v3: latest user-turn token ids for the neural gate (empty: skip memory gating).
    memory_query: []const u32 = &.{},
    /// Leading prompt tokens to strip when memory fires (e.g. an empty template system header).
    memory_strip: u32 = 0,
    /// Validated Mindfall MongrelKV staged page (null for all standard requests; zero overhead when absent).
    mongrel_kv: ?*const @import("mongrelkv").StagedPage = null,
    /// True for sparse-SWA MKKV pages so kept states are never written into the shared prefix cache.
    mongrel_kv_disable_cache_write: bool = false,
    /// Request-local external KV splice and native capture paths (never enters shared prompt cache).
    external_splice: lanes.stream.ExternalSplice = .{},

    /// The cache-tenant identity: null for an unsalted request, the exact numeric salt otherwise.
    pub fn cacheSalt(r: *const Request) ?u64 {
        return if (r.salted) r.cache_salt else null;
    }

    /// The prompt as the prompt cache matches it: an image request's placeholders stand for their images.
    pub fn cacheKey(r: *const Request) []const u32 {
        return if (r.cache_key.len > 0) r.cache_key else r.prompt;
    }

    /// No token is drawn: the backend answers from the prompt's rows (an embedding or a readout).
    pub fn promptOnly(r: *const Request) bool {
        return r.embedding != null or r.readout != null;
    }

    /// Kept states' prompt length: its own, or for a warm pass the request whose reply it prefills.
    pub fn bornLen(r: *const Request) u32 {
        return if (r.born > 0) r.born else @intCast(r.prompt.len);
    }

    /// Effective prompt rows including any hydrated MongrelKV prefix (`pos_offset + n_tokens`).
    pub fn effectivePromptLen(r: *const Request) u32 {
        const base: u64 = @intCast(r.prompt.len);
        const mk_prefix: u64 = if (r.mongrel_kv) |mk_st|
            @as(u64, mk_st.pos_offset) + @as(u64, mk_st.n_tokens)
        else
            0;
        return @intCast(@min(base + mk_prefix, std.math.maxInt(u32)));
    }

    /// True for a post-reply background warm pass whose kept states belong to the preceding reply's turn.
    pub fn isWarmContinuation(r: *const Request) bool {
        return r.background and r.max_tokens == 0 and r.born > 0 and r.born < r.prompt.len;
    }
};
