//! Semi-AR drafter storage: shared round scratch and each stream's BF16 context, carry and walk buffers.
const std = @import("std");
const abi = @import("semiar_abi.zig");
const c = @import("../semiar_config.zig");
const policy = @import("semiar_policy.zig");
const head = @import("semiar_head.zig");

pub const Error = error{SemiARStorageStreams};

/// Streams a drafter keeps a lane for at most.
pub const max_lanes: usize = 8;

/// Rows one ingest chunk holds at most.
pub const max_ingest: usize = 256;

/// The least bytes a buffer is given, so every buffer the kernels bind has a range of its own.
pub const min_bytes: usize = 64;

/// Bytes of one row's four target taps in BF16.
pub const tap_bytes: usize = c.taps.len * c.hidden * 2;

/// Context splits the attention kernel sums a query row in, each keeping its own peak, mass and value sum.
pub const attn_chunks: usize = 16;

/// Rows of a stream's committed block the carry keeps for each of its layers, as keys and as values.
pub const carry_rows: usize = 16;

/// Bytes of `rows` committed BF16 key and value rows across every layer.
pub fn bf16ContextBytes(rows: usize) usize {
    return c.layers_n * 2 * rows * c.kv_width * 2;
}

/// Scratch rows the passes of `streams` streams share: a stream that continues holds two blocks of eight rows.
pub fn scratchRows(streams: usize) usize {
    const stock: policy.Policy = .{};
    const continuing: usize = @min(streams, stock.max_streams);
    return @max(streams, 2 * continuing) * c.block_size;
}

/// BF16 words of one stream's carry: every layer's committed block, then two ping-pong buffers of four conv states.
pub fn carryWords() usize {
    return c.layers_n * 2 * carry_rows * c.kv_width + 2 * c.layers_n * 4 * c.hidden;
}

/// Where the carry keeps row `row` of a layer's committed keys or values, in BF16 words from the stream's carry.
pub fn carryWord(layer: usize, kv: usize, row: usize) usize {
    return ((layer * 2 + kv) * carry_rows + row) * c.kv_width;
}

/// Where the carry keeps conv state `side` of a layer, in ping-pong buffer `buffer`, in BF16 words from the carry.
pub fn convWord(buffer: usize, layer: usize, side: usize) usize {
    return c.layers_n * 2 * carry_rows * c.kv_width + ((buffer * c.layers_n + layer) * 4 + side) * c.hidden;
}

/// One buffer of the scratch a round's passes share; `rows` is `scratchRows` of the round's streams.
pub const Part = enum {
    /// [ingest rows, hidden] BF16: an ingest chunk's projected taps, and a pass's residual stream.
    x,
    /// [ingest rows, hidden] BF16: the normalized rows every projection of a step reads.
    y,
    /// [rows, hidden] BF16: the conv output the attention projections read.
    y2,
    /// [rows, hidden] BF16: the attention and MLP outputs the residual adds into `x`.
    a,
    /// [rows, conv projection] BF16: the dynamic conv kernels each row applies.
    dyn,
    /// [rows, query width] BF16: the raw attention queries, before their norm and rotation.
    q_raw,
    /// [ingest rows, kv width] BF16: the raw keys of an ingest chunk, or of a pass's rows before their norm.
    k_raw,
    /// [ingest rows, kv width] BF16: the raw values of an ingest chunk, or of a pass's rows.
    v_raw,
    /// [rows, query width] BF16: each pass row's normalized, rotated query.
    q,
    /// [rows, kv width] BF16: each pass row's normalized, rotated key.
    kb,
    /// [rows, kv width] BF16: each pass row's value.
    vb,
    /// [rows, query heads, splits] f32: each query's largest score in a context split.
    pm,
    /// [rows, query heads, splits] f32: each query's exponential mass in a context split.
    pl,
    /// [rows, query heads, splits, head dim] f32: each query's weighted value sum in a context split.
    pacc,
    /// [rows, query width] BF16: the merged attention output.
    att,
    /// [rows, intermediate] BF16: the MLP's gate projection.
    gate,
    /// [rows, intermediate] BF16: the MLP's up projection.
    up,
    /// [rows, intermediate] BF16: the activated gate and up.
    act,
    /// [drafts, hidden] BF16: the block drafted so far, embedded and normalized.
    semi_emb,
    /// [drafts, hidden] BF16: the token injector's projection of the same rows.
    semi_proj,
    /// [hidden] BF16: the mask token's embedded row, prepared once at load.
    mask_emb,
    /// [drafts, head rows] BF16: each drafted row's head scores.
    logits,
    /// [drafts, head chunks, top k] f32: the largest scores of each chunk of a row's head scores.
    pv,
    /// [drafts, head chunks, top k] u32: the column of each of those scores.
    pi,
    /// [drafts, 2 * top k] u32: each drafted row's top-k candidate ids, then their raw scores as f32.
    cand,
    /// [drafts, rank] f32: each drafted row's hidden projection, which the selector corrects.
    g,
    /// [rows] i32: the token id of every row of every stream, written by the host.
    ids,
    /// [rows] i32: the position of every row of every stream, written by the host.
    pos,
    /// [streams] `DraftKey`: each stream's sampled proposal key, left zero to draft greedily.
    key,
    /// A stand-in bound where the hot ids would be, when the head is the target's own.
    dummy_hot,
};

/// Whether the host writes a part between passes, which keeps it in shared storage.
pub fn shared(part: Part) bool {
    return switch (part) {
        .ids, .pos, .key, .dummy_hot => true,
        else => false,
    };
}

/// The scratch of a round: how many rows its passes share, and the head they score against.
pub const Scratch = struct {
    streams: usize,
    rows: usize,
    head: head.Head,

    /// The scratch of `streams` streams scoring against `head`: one stream at least, and `max_lanes` at most.
    pub fn init(streams: usize, h: head.Head) Error!Scratch {
        if (streams == 0 or streams > max_lanes) return error.SemiARStorageStreams;
        return .{ .streams = streams, .rows = scratchRows(streams), .head = h };
    }

    /// Rows one pass drafts after its pending row: eight a stream, each scored against the head.
    pub fn drafts(s: *const Scratch) usize {
        return s.streams * c.block_size;
    }

    /// Bytes the part's buffer holds: its rows and columns, and never under `min_bytes`.
    pub fn bytes(s: *const Scratch, part: Part) usize {
        const bf = c.hidden * 2;
        const split = s.rows * c.q_heads * attn_chunks * 4;
        const chunks = s.head.chunks();
        return @max(switch (part) {
            .x, .y => max_ingest * bf,
            .y2, .a => s.rows * bf,
            .dyn => s.rows * c.conv_projection * 2,
            .q_raw, .q, .att => s.rows * c.query_width * 2,
            .k_raw, .v_raw => max_ingest * c.kv_width * 2,
            .kb, .vb => s.rows * c.kv_width * 2,
            .pm, .pl => split,
            .pacc => split * c.head_dim,
            .gate, .up, .act => s.rows * c.intermediate * 2,
            .semi_emb, .semi_proj => s.drafts() * bf,
            .mask_emb => bf,
            .logits => s.drafts() * @as(usize, s.head.rows) * 2,
            .pv, .pi => s.drafts() * chunks * c.top_k * 4,
            .cand => s.drafts() * 2 * c.top_k * 4,
            .g => s.drafts() * c.rank * 4,
            .ids, .pos => s.rows * 4,
            .key => s.streams * @sizeOf(abi.DraftKey),
            .dummy_hot => 0,
        }, min_bytes);
    }

    /// Bytes every part's buffer holds together.
    pub fn totalBytes(s: *const Scratch) usize {
        var total: usize = 0;
        for (std.enums.values(Part)) |part| total += s.bytes(part);
        return total;
    }
};

/// One buffer a stream owns between rounds.
pub const LanePart = enum {
    /// The stored BF16 context window across every layer's keys and values.
    ring,
    /// The carry: every layer's committed block, then its conv states.
    carry,
    /// The stream's walk: its row tokens and chances, then each drafted row's candidates.
    walk,
    /// The landing header of the stream's current proposal.
    header,
    /// [proposal rows] f32: each drafted row's landing chance, which the landing step writes for the host.
    chances,
};

/// Bytes of one buffer of a stream's lane.
pub fn laneBytes(part: LanePart) usize {
    return switch (part) {
        .ring => bf16ContextBytes(c.window_size),
        .carry => carryWords() * 2,
        .walk => abi.walk_bytes,
        .header => @sizeOf(abi.CalibrationHeader),
        .chances => abi.proposal_rows * 4,
    };
}

/// Bytes every buffer of a stream's lane holds together.
pub fn laneTotalBytes() usize {
    var total: usize = 0;
    for (std.enums.values(LanePart)) |part| total += laneBytes(part);
    return total;
}
