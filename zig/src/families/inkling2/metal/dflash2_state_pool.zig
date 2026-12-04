//! Batched DFlash 2 scratch buffers and per-stream sliding K/V lane rings.
const std = @import("std");
const mtl = @import("metal");
const w = @import("dflash2_weights.zig");
const k = @import("dflash2_kernels.zig");
const st = @import("state.zig");
const df2_tree = @import("../dflash2_tree.zig");

/// Calibrated initial logistic mapping for sampled top-16 coupled probabilities (refined online per stream).
pub const sampled_calib_init: df2_tree.Calib = .{
    .slope = 0.70,
    .intercepts = .{ -0.25, -0.45, -0.60, -0.70, -0.75, -0.80, -0.80 },
};

pub const absorb_rows: usize = 256;
pub const max_chunks: usize = (w.window_size + w.block_size + 127) / 128;
pub const max_batch_streams: usize = k.max_batch;
pub const max_batch: usize = max_batch_streams;
pub const min_buffer_bytes: usize = 16;
pub const max_context: u64 = 1048576;
pub const tap_row_bytes: usize = st.feature_row_bytes;
pub const row_bytes: usize = w.kv_width * 2;
pub const layer_row_bytes: u64 = @as(u64, w.layers_n) * 2 * row_bytes;
pub const Tail = struct { buf: mtl.Buffer, off: usize = 0 };

pub const scratch_fields = [_][]const u8{
    "ids",  "resid", "x",  "xc",   "dyn", "q_raw", "k_raw",  "v_raw", "q",    "kb",  "vb",  "part",
    "attn", "y",     "yc", "gate", "up",  "act",   "logits", "hid",   "tval", "tid", "seq", "taps",
    "fcx",  "hctx",  "ck", "cv",
};

pub fn scratchSizes(max_streams: usize) [scratch_fields.len]usize {
    const streams = @max(@as(usize, 1), @min(max_streams, max_batch_streams));
    const n = streams * w.block_size;
    const a = absorb_rows;
    const bf = 2;
    return .{
        n * 4,
        n * w.hidden * 4,
        n * w.hidden * bf,
        n * w.hidden * bf,
        n * w.dyn_width * bf,
        n * w.query_width * bf,
        n * w.kv_width * bf,
        n * w.kv_width * bf,
        n * w.query_width * bf,
        n * w.kv_width * bf,
        n * w.kv_width * bf,
        n * w.q_heads * max_chunks * 132 * 4,
        n * w.query_width * bf,
        n * w.hidden * bf,
        n * w.hidden * bf,
        n * w.intermediate * bf,
        n * w.intermediate * bf,
        n * w.intermediate * bf,
        n * w.padded_vocab * bf,
        n * w.rank * bf,
        n * w.top_k * 4,
        n * w.top_k * 4,
        n * 4,
        if (streams > 1) a * w.taps_n * w.hidden * bf else 0,
        a * w.hidden * bf,
        a * w.hidden * bf,
        a * w.kv_width * bf,
        a * w.kv_width * bf,
    };
}

pub fn scratchBytes(max_streams: usize) u64 {
    var total: u64 = 0;
    for (scratchSizes(max_streams)) |s| total += @max(s, min_buffer_bytes);
    return total;
}

pub fn streamBytes() u64 {
    return @as(u64, w.layers_n) * 2 * w.ring_size * row_bytes;
}

pub const Scratch = struct {
    ids: mtl.Buffer,
    resid: mtl.Buffer,
    x: mtl.Buffer,
    xc: mtl.Buffer,
    dyn: mtl.Buffer,
    q_raw: mtl.Buffer,
    k_raw: mtl.Buffer,
    v_raw: mtl.Buffer,
    q: mtl.Buffer,
    kb: mtl.Buffer,
    vb: mtl.Buffer,
    part: mtl.Buffer,
    attn: mtl.Buffer,
    y: mtl.Buffer,
    yc: mtl.Buffer,
    gate: mtl.Buffer,
    up: mtl.Buffer,
    act: mtl.Buffer,
    logits: mtl.Buffer,
    hid: mtl.Buffer,
    tval: mtl.Buffer,
    tid: mtl.Buffer,
    seq: mtl.Buffer,
    /// Re-packed tap staging buffer when multi-stream absorb is non-contiguous; never indexed when max_streams == 1.
    taps: mtl.Buffer,
    fcx: mtl.Buffer,
    hctx: mtl.Buffer,
    ck: mtl.Buffer,
    cv: mtl.Buffer,

    pub fn init(device: mtl.Device, max_streams: usize) !Scratch {
        @setEvalBranchQuota(10_000);
        const ns = scratchSizes(max_streams);
        var s: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (scratch_fields, 0..) |f, i| if (i < made) @field(s, f).deinit();
        inline for (scratch_fields, 0..) |f, i| {
            @field(s, f) = try device.buffer(@max(ns[i], min_buffer_bytes), mtl.ResourceOptions.shared);
            made += 1;
        }
        return s;
    }

    pub fn bytes(s: *const Scratch) u64 {
        var total: u64 = 0;
        inline for (scratch_fields) |f| total += @field(s, f).length();
        return total;
    }

    pub fn deinit(s: *Scratch) void {
        inline for (scratch_fields) |f| @field(s, f).deinit();
        s.* = undefined;
    }
};

pub const Lane = struct {
    k: [w.layers_n]mtl.Buffer,
    v: [w.layers_n]mtl.Buffer,
    from: u64 = 0,
    end: u64 = 0,
    held: [w.block_size - 1]u32 = @splat(0),
    probs: [w.block_size - 1]f32 = @splat(0),
    raw_probs: [w.block_size - 1]f32 = @splat(0),
    calib: df2_tree.Calib = sampled_calib_init,
    held_len: u32 = 0,
    verified_drafts: u32 = 0,
    probs_valid: bool = false,
    sampled: bool = false,
    preopened: bool = false,

    pub fn init(device: mtl.Device) !Lane {
        var l: Lane = .{ .k = undefined, .v = undefined };
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        };
        for (0..w.layers_n) |i| {
            l.k[i] = try device.buffer(w.ring_size * row_bytes, mtl.ResourceOptions.private);
            l.v[i] = device.buffer(w.ring_size * row_bytes, mtl.ResourceOptions.private) catch |err| {
                l.k[i].deinit();
                return err;
            };
            made += 1;
        }
        return l;
    }

    pub fn deinit(l: *Lane) void {
        for (0..w.layers_n) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        }
        l.* = undefined;
    }
};

pub const AbsorbSeg = struct { lane: *const Lane, src: mtl.Buffer, src_off: usize, pos0: u64, rows: usize };
pub const AbsorbWork = struct { lane: *Lane, prev_end: u64, start: u64, keep_from: u64, end: u64, src: mtl.Buffer, offset: usize };
pub const Block = struct { sampling: ?@import("lanes").Sampling = null, lane: *const Lane, pending: u32, anchor: u64 };

/// Reset a lane back to position zero with no held drafts after a reset or failed restore.
pub fn clearLane(lane: *Lane) void {
    lane.from = 0;
    lane.end = 0;
    lane.held_len = 0;
    lane.verified_drafts = 0;
    lane.probs_valid = false;
    lane.sampled = false;
    lane.calib = sampled_calib_init;
}
