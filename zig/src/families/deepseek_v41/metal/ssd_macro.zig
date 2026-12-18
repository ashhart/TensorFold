//! Opt-in layer-major SSD macro-streamed prompt plan for DeepSeek V4.1 Metal: each encoder layer is read once.
const std = @import("std");
const host = @import("dsv41");

const Config = host.config.Config;

/// The order a prompt's encoder (layer, chunk) passes run in; chunk_major is main's `Prompt.encode`.
pub const Mode = enum { chunk_major, layer_major };

pub const Error = error{
    BadRows,
    BadChunks,
    BadLayerBytes,
    TooManyLayers,
    CandidatesInEncoder,
    MemoryCeilingExceeded,
    Overflow,
} || host.ced.Error;

/// The most layers a prompt runs (`Prompt.init` refuses more).
pub const max_layers = 64;

pub const Input = struct {
    /// opt-in: false always plans main's chunk-major order, whatever the budget
    enabled: bool = false,
    /// each encoder chunk's end row, ascending; the last is the prompt's encoder rows (`Prompt.chunkEnd`'s cuts)
    ends: []const u32,
    /// rows a chunk carries at most (`Opts.chunk`), the rows of main's chunk buffers
    chunk: u32,
    /// each encoder layer's weight bytes read from SSD when the layer is not resident (one per encoder layer)
    layer_bytes: []const u64,
    /// bytes held whatever the order: resident weights, KV pool, layer scratch and Engram staging
    resident_bytes: u64,
    /// unified memory the prompt may hold at once
    ceiling_bytes: u64,
    /// the next layer's bytes are read while the current layer runs, so two layers are held
    prefetch: bool = true,
};

pub const Plan = struct {
    mode: Mode,
    rows: u32,
    chunks: u32,
    encoder_layers: u32,
    /// one row's bytes carried from layer to layer: streams [hc][hidden] bf16 and pre mixes [hc] fp32, ping-pong
    row_carry: u64,
    /// carried bytes in the planned order: two chunks' rows (chunk-major) or two prompts' rows (layer-major)
    carry_bytes: u64,
    /// streamed layer bytes held at once: the widest encoder layer, twice with prefetch
    window_bytes: u64,
    /// resident + carry + window in the planned order
    total_bytes: u64,
    /// every encoder layer's streamed bytes once
    stream_bytes: u64,
    /// SSD bytes a prompt reads in each order (see `readsChunkMajor`)
    reads_chunk_major: u64,
    reads_layer_major: u64,
};

/// One encoder pass: `layer` over the chunk's rows [a, b).
pub const Step = struct {
    layer: u32,
    chunk: u32,
    a: u32,
    b: u32,
    /// layer 0: the chunk's ids are embedded first
    first: bool,
    /// the last encoder layer: the chunk's streams then enter the tail ring
    last: bool,
};

/// The encoder layers of `c` whose rows the plan may reorder; carried candidates inside the encoder are refused.
pub fn encoderLayers(c: *const Config) Error!u32 {
    if (c.layers > max_layers) return error.TooManyLayers;
    const d = try host.ced.decoderStart(c);
    for (0..d) |l| if (c.usesCandidates(@intCast(l))) return error.CandidatesInEncoder;
    return d;
}

/// One row's carried bytes, both ping-pong sides: streams [hc][hidden] bf16 and pre mixes [hc] fp32 (`prompt_bufs`).
pub fn rowCarry(c: *const Config) Error!u64 {
    const hc: u64 = c.hc_mult;
    if (hc == 0 or c.hidden == 0) return error.BadRows;
    const one = try add(try mul(try mul(hc, c.hidden), 2), try mul(hc, 4));
    return mul(2, one);
}

/// Validates chunk ends: ascending, none empty, none wider than `chunk`; returns the prompt's encoder rows.
pub fn checkEnds(ends: []const u32, chunk: u32) Error!u32 {
    if (chunk == 0) return error.BadRows;
    if (ends.len == 0 or ends.len > std.math.maxInt(u32)) return error.BadChunks;
    var a: u32 = 0;
    for (ends) |b| {
        if (b <= a or b - a > chunk) return error.BadChunks;
        a = b;
    }
    return a;
}

/// Chunk-major SSD bytes: once if all layers stay cached, else once a chunk (a cyclic LRU sweep evicts before reuse).
pub fn readsChunkMajor(stream_bytes: u64, chunks: u32, room: u64) Error!u64 {
    if (stream_bytes <= room) return stream_bytes;
    return mul(stream_bytes, chunks);
}

/// Main's chunk-major order unless enabled and layer-major reads less; a saving that cannot fit is refused.
pub fn plan(c: *const Config, in: Input) Error!Plan {
    const d = try encoderLayers(c);
    if (in.layer_bytes.len != d) return error.BadLayerBytes;
    const rows = try checkEnds(in.ends, in.chunk);
    const chunks: u32 = @intCast(in.ends.len);
    const per_row = try rowCarry(c);
    var stream: u64 = 0;
    var widest: u64 = 0;
    for (in.layer_bytes) |n| {
        stream = try add(stream, n);
        widest = @max(widest, n);
    }
    const window = if (in.prefetch) try mul(widest, 2) else widest;
    const carry_cm = try mul(per_row, @min(in.chunk, rows));
    const carry_lm = try mul(per_row, rows);
    const held_cm = try add(in.resident_bytes, carry_cm);
    const reads_cm = try readsChunkMajor(stream, chunks, in.ceiling_bytes -| held_cm);
    const total_lm = try add(try add(in.resident_bytes, carry_lm), window);
    var p: Plan = .{
        .mode = .chunk_major,
        .rows = rows,
        .chunks = chunks,
        .encoder_layers = d,
        .row_carry = per_row,
        .carry_bytes = carry_cm,
        .window_bytes = window,
        .total_bytes = try add(held_cm, window),
        .stream_bytes = stream,
        .reads_chunk_major = reads_cm,
        .reads_layer_major = stream,
    };
    if (!in.enabled) return p;
    if (p.total_bytes > in.ceiling_bytes) return error.MemoryCeilingExceeded;
    if (chunks < 2 or stream >= reads_cm) return p;
    if (total_lm > in.ceiling_bytes) return error.MemoryCeilingExceeded;
    p.mode = .layer_major;
    p.carry_bytes = carry_lm;
    p.total_bytes = total_lm;
    return p;
}

/// The passes of `layers` encoder layers over chunks ending at `ends`, in `mode`'s order.
pub const Order = struct {
    mode: Mode,
    ends: []const u32,
    layers: u32,
    i: usize = 0,

    pub fn of(p: Plan, ends: []const u32) Order {
        return .{ .mode = p.mode, .ends = ends, .layers = p.encoder_layers };
    }

    pub fn len(o: *const Order) usize {
        return o.ends.len * o.layers;
    }

    pub fn next(o: *Order) ?Step {
        if (o.layers == 0 or o.i >= o.len()) return null;
        const chunks = o.ends.len;
        const k: usize = switch (o.mode) {
            .chunk_major => o.i / o.layers,
            .layer_major => o.i % chunks,
        };
        const l: usize = switch (o.mode) {
            .chunk_major => o.i % o.layers,
            .layer_major => o.i / chunks,
        };
        o.i += 1;
        return .{
            .layer = @intCast(l),
            .chunk = @intCast(k),
            .a = if (k == 0) 0 else o.ends[k - 1],
            .b = o.ends[k],
            .first = l == 0,
            .last = l + 1 == o.layers,
        };
    }
};

/// Chunk ends of `rows` rows in chunks of `chunk` (no image cuts).
pub fn uniformEnds(a: std.mem.Allocator, rows: u32, chunk: u32) ![]u32 {
    if (rows == 0 or chunk == 0) return error.BadRows;
    const n = (rows - 1) / chunk + 1;
    const ends = try a.alloc(u32, n);
    // u64 product: the final partial chunk's rounded end can pass u32 before the clamp to rows
    for (ends, 0..) |*e, k| e.* = @intCast(@min(@as(u64, rows), @as(u64, k + 1) * chunk));
    return ends;
}

fn add(x: u64, y: u64) Error!u64 {
    return std.math.add(u64, x, y) catch error.Overflow;
}

fn mul(x: u64, y: u64) Error!u64 {
    return std.math.mul(u64, x, y) catch error.Overflow;
}
