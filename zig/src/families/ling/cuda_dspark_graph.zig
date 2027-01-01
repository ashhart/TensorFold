//! CUDA graph cache, per-sequence KV ring state, and scratch helpers for Ling-3.3 DSpark.
const std = @import("std");
const cuda = @import("cuda");
const dc = @import("native_dspark_config.zig");
const weights = @import("weights.zig");
const dsw = @import("cuda_dspark_weights.zig");
const graph = @import("graph.zig");
const state = @import("state.zig");

const cache_width: usize = state.cache_width;
pub const absorb_chunk: usize = 256;

/// Per-sequence DSpark KV ring and pending verify-window tap buffer.
pub const SeqState = struct {
    arena: cuda.DeviceBuffer,
    ring: [dc.max_layers]u64 = @splat(0),
    win_taps: u64 = 0,
    ring_layer_bytes: usize = 0,
    from: usize = 0,
    end: usize = 0,

    pub fn init(d: *const cuda.Driver, c: *const dc.Config) !SeqState {
        const ring_layer = @as(usize, c.ring()) * cache_width * 2;
        const win_bytes = @as(usize, state.window_rows) * c.tapWidth() * 2;
        var total: usize = 0;
        for (0..c.layers) |_| total += std.mem.alignForward(usize, ring_layer, 256);
        const win_off = total;
        total += std.mem.alignForward(usize, win_bytes, 256);
        var buf = try cuda.DeviceBuffer.alloc(d, @max(total, 256));
        errdefer buf.free();
        try buf.fill8(0, null);
        var s: SeqState = .{ .arena = buf, .ring_layer_bytes = ring_layer };
        var off: usize = 0;
        for (0..c.layers) |li| {
            s.ring[li] = buf.ptr + off;
            off += std.mem.alignForward(usize, ring_layer, 256);
        }
        s.win_taps = buf.ptr + win_off;
        return s;
    }

    pub fn deinit(s: *SeqState) void {
        s.arena.free();
        s.* = undefined;
    }

    pub fn reset(s: *SeqState) void {
        s.from = 0;
        s.end = 0;
    }

    pub fn snapBytes(c: *const dc.Config) usize {
        return @as(usize, c.layers) * @as(usize, c.ring()) * cache_width * 2;
    }
};

/// Optional vision M-RoPE view of the current sequence.
pub const Mrope = struct {
    pos3: u64 = 0,
    frame_end: usize = 0,
    delta: i32 = 0,
    hw_n: u32 = 0,
};

pub fn maxPartBytes(m: *const graph.Modules, w: *const dsw.Weights, head: ?weights.Proj) usize {
    var most: usize = 16;
    const one = struct {
        fn of(mo: *const graph.Modules, p: weights.Proj, rows: usize, best: *usize) void {
            const q = switch (p) {
                .fp8g, .nvfp4, .fp8, .bf16 => |x| x,
                else => return,
            };
            for (1..rows + 1) |k| best.* = @max(best.*, mo.lane.partBytes(k, q));
        }
    };
    const B: usize = w.c.block;
    one.of(m, w.target_proj, absorb_chunk, &most);
    for (0..w.c.layers) |li| {
        const l = w.layers[li];
        one.of(m, l.kv_a, absorb_chunk, &most);
        for ([_]weights.Proj{ l.q_a, l.q_b, l.g, l.o, l.shared.gate, l.shared.up, l.shared.down }) |p| {
            one.of(m, p, B, &most);
        }
        if (l.shared.gate_up) |gu| one.of(m, gu, B, &most);
    }
    if (head) |hd| one.of(m, hd, B, &most);
    return most;
}

/// What a captured DSpark propose graph depends on besides weights: sequence ring, embed, head, depth.
pub const Key = struct { ring0: u64, embed: u64, head: u64, depth: u32 };

pub const Graphs = struct {
    gpa: std.mem.Allocator,
    eng: cuda.graph_cache.CudaEngine,
    cache: cuda.graph_cache.Cache(Key),

    pub fn create(gpa: std.mem.Allocator, d: *const cuda.Driver) !*Graphs {
        const g = try gpa.create(Graphs);
        g.* = .{ .gpa = gpa, .eng = .{ .d = d }, .cache = undefined };
        g.cache = cuda.graph_cache.Cache(Key).init(gpa, g.eng.engine(), .{ .max = 16 });
        g.cache.name = "ling dspark";
        return g;
    }

    pub fn destroy(g: *Graphs) void {
        g.cache.deinit();
        g.gpa.destroy(g);
    }
};

/// Stable device-address fingerprint for a target lm_head projection.
pub fn headId(w: weights.Proj) u64 {
    return switch (w) {
        .exl3 => |q| q.trellis,
        .affine4 => |q| q.w,
        .fp8g, .mxfp8, .nvfp4, .fp8, .bf16 => |q| q.codes,
        .q8_0, .iq2xxs => |q| q.w,
        .tfq6 => |q| q.words,
    };
}

test "DSpark graph key distinguishes ring, embed, head and depth" {
    const a: Key = .{ .ring0 = 1, .embed = 2, .head = 3, .depth = 4 };
    const b: Key = .{ .ring0 = 1, .embed = 2, .head = 3, .depth = 5 };
    try std.testing.expect(!std.meta.eql(a, b));
}
