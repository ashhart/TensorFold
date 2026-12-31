//! Llama on Metal: a stream's caches (every layer holds every position), and a window's or a chunk's scratch.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");

/// Rows one stream's decode window takes at most (a verify window: the pending token and its drafts).
pub const window_rows = 16;
/// Rows a shared decode forward takes at most (several streams' windows, row kernels); more take the prompt path.
pub const batch_rows = 32;
/// Rows a prompt chunk takes at most.
pub const prompt_rows = 2048;

/// Slots of a layer for `capacity` positions: whole 64-key blocks, so a prompt tile's reads stay in the layer.
pub fn slots(capacity: usize) usize {
    return mtl.kv_cache.alignedSlots(capacity, 64);
}

/// Keys a decode attention block takes for a stream of `capacity`: at most 512 blocks, 32 to 2,048 keys each.
pub fn chunk(capacity: usize) usize {
    return mtl.kv_cache.decodeChunk(capacity, 512, 32, 2048);
}
/// Partials a decode row's head holds at most: a layer's blocks at capacity, and more.
pub const max_blocks = 544;
/// The longest stream the blocks reach (512 of 2,048 keys).
pub const max_capacity = 512 * 2048;

/// Bytes one position takes in one layer: its keys and values.
pub fn kvBytes(c: *const cfg.Config) usize {
    return c.kvWidth() * 2 * 2;
}

/// Bytes a stream of `capacity` positions holds in caches (a layer's each pass), its logits row included.
pub fn cacheBytes(c: *const cfg.Config, capacity: usize) usize {
    return c.vocab * 2 + c.slots() * slots(capacity) * kvBytes(c);
}

/// Bytes one KV layer holds for `capacity` positions (prompt-only embeddings, no logits buffer).
pub fn singleLayerCacheBytes(c: *const cfg.Config, capacity: usize) usize {
    return slots(capacity) * kvBytes(c);
}

/// Bytes for cross-layer BF16 hidden activations when an embedding pass spans multiple chunks.
pub fn embedHiddenBytes(c: *const cfg.Config, window: usize) usize {
    return if (window > prompt_rows) window * c.hidden * 2 else 0;
}

/// Rows a prompt chunk takes: decode windows when prompts run on the row kernels.
pub fn promptRows(c: *const cfg.Config) usize {
    return if (c.row_prompts) window_rows else prompt_rows;
}

pub const Cache = struct {
    kv: mtl.Buffer, // keys then values of each layer, at `layer_at`
    logits: mtl.Buffer,
    layer_at: [cfg.max_layers]usize = @splat(0),
    layers: usize,
    kv_width: usize,
    capacity: usize,
    len: usize = 0,
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn setResident(self: *Cache, hook: ?mtl.ResidencySet.Follow) void {
        mtl.kv_cache.setResident(self, hook);
    }

    pub fn init(device: mtl.Device, c: *const cfg.Config, capacity: usize) !Cache {
        var out = Cache{ .kv = undefined, .logits = undefined, .layers = c.slots(), .kv_width = c.kvWidth(), .capacity = capacity };
        var kv: usize = 0;
        for (0..c.slots()) |i| {
            out.layer_at[i] = kv;
            kv += slots(capacity) * kvBytes(c);
        }
        const pair = try mtl.kv_cache.allocKvLogits(device, kv, c.vocab * 2);
        out.kv = pair.kv;
        out.logits = pair.logits;
        return out;
    }

    pub fn keys(self: *const Cache, l: usize) usize {
        return self.layer_at[l];
    }

    pub fn values(self: *const Cache, l: usize) usize {
        return self.layer_at[l] + slots(self.capacity) * self.kv_width * 2;
    }

    pub fn deinit(self: *Cache) void {
        self.setResident(null);
        self.kv.deinit();
        self.logits.deinit();
    }
};

/// One-layer shared KV cache for prompt-only embeddings: O(1) KV across layers, zero vocab logits allocation.
pub fn SingleLayerCacheFor(comptime M: type) type {
    return struct {
        const Self = @This();
        kv: M.Buffer,
        layers: usize,
        kv_width: usize,
        capacity: usize,
        len: usize = 0,
        follow: ?M.ResidencySet.Follow = null,

        pub fn setResident(self: *Self, hook: ?M.ResidencySet.Follow) void {
            mtl.kv_cache.For(M).setResident(self, hook);
        }

        pub fn init(device: M.Device, c: *const cfg.Config, capacity: usize) !Self {
            const kv_bytes = singleLayerCacheBytes(c, capacity);
            return .{
                .kv = try device.buffer(@max(kv_bytes, 16), M.ResourceOptions.private),
                .layers = c.slots(),
                .kv_width = c.kvWidth(),
                .capacity = capacity,
            };
        }

        pub fn keys(self: *const Self, l: usize) usize {
            std.debug.assert(l < self.layers);
            return 0;
        }

        pub fn values(self: *const Self, l: usize) usize {
            std.debug.assert(l < self.layers);
            return slots(self.capacity) * self.kv_width * 2;
        }

        pub fn deinit(self: *Self) void {
            self.setResident(null);
            self.kv.deinit();
        }
    };
}

pub const SingleLayerCache = SingleLayerCacheFor(mtl);

pub const fields = [_][]const u8{ "ids", "resid", "x", "q", "qn", "att", "y", "gu", "act", "logits_all", "pm", "pl", "po", "wq", "tfq5_partials", "tfq5_xrot" };

/// Bytes of each Scratch buffer for `rows` rows at once, in `fields` order.
fn sizes(c: *const cfg.Config, rows: usize) [fields.len]usize {
    const r = rows;
    const prompt = rows > batch_rows;
    const h = c.hidden;
    const qw = r * c.queryWidth() * 2;
    const partials = @as(usize, @min(r, window_rows)) * c.heads * max_blocks * 4; // decode attention's maxima, sums, outputs (fp32)
    const max_proj = @max(@max(c.queryWidth(), c.intermediate), h);
    const tfq5_p = if (c.weights == .tfq5) @as(usize, @min(r, 8)) * @max(max_proj, c.vocab) * 8 * 4 else 16;
    const tfq5_xr = if (c.weights == .tfq5) r * max_proj * 2 else 16;
    return .{
        r * 4,                                       r * h * 2,                                     r * h * 2,                    r * c.qkvWidth() * 2,
        qw,                                          qw,                                            r * h * 2,                    r * 2 * c.intermediate * 2,
        r * c.intermediate * 2,                      @as(usize, @min(r, batch_rows)) * c.vocab * 2, if (prompt) 16 else partials, if (prompt) 16 else partials,
        if (prompt) 16 else partials * cfg.head_dim, if (prompt) projectionBytes(c, r) else 16,     tfq5_p,                       tfq5_xr,
    };
}

/// A prompt chunk's projection scratch: the widest int4 projection as bf16, or an MLX input's fp32 group sums.
fn projectionBytes(c: *const cfg.Config, rows: usize) usize {
    if (c.weights == .int4_g32) return @max(c.queryWidth(), c.intermediate) * c.hidden * 2;
    const w = c.weights.mlx() orelse return 16;
    return rows * @max(c.hidden, c.intermediate, c.queryWidth()) / w.group * 4;
}

/// Bytes a Scratch for `rows` rows holds.
pub fn scratchBytes(c: *const cfg.Config, rows: usize) usize {
    return mtl.kv_cache.sumBytes(&sizes(c, rows));
}

pub const Scratch = struct {
    ids: mtl.Buffer,
    resid: mtl.Buffer, // bf16 [rows, hidden]: the reference's residual
    x: mtl.Buffer, // bf16 normed rows
    q: mtl.Buffer, // the projections' rows: q | k | v
    qn: mtl.Buffer, // q rotated
    att: mtl.Buffer, // attention's output
    y: mtl.Buffer, // a sublayer's bf16 output [rows, hidden]
    gu: mtl.Buffer, // gate | up rows
    act: mtl.Buffer,
    logits_all: mtl.Buffer, // every row's logits of a window
    pm: mtl.Buffer, // decode attention's partials by block: maxima, sums, outputs
    pl: mtl.Buffer,
    po: mtl.Buffer,
    wq: mtl.Buffer, // a prompt chunk's projection scratch: an int4 projection as bf16, or MLX's input group sums
    tfq5_partials: mtl.Buffer, // Split-K fp32 partials for TFQ5 decode
    tfq5_xrot: mtl.Buffer, // FWHT-128 rotated fp16 activations for TFQ5 NAX prefill
    rows: usize,

    /// Buffers for `rows` rows at once (batch_rows for decode, prompt_rows for prompt chunks).
    pub fn init(device: mtl.Device, c: *const cfg.Config, rows: usize) !Scratch {
        var s: Scratch = undefined;
        try mtl.kv_cache.initFields(&fields, &s, device, sizes(c, rows), mtl.ResourceOptions.shared);
        s.rows = rows;
        return s;
    }

    pub fn deinit(s: *Scratch) void {
        mtl.kv_cache.deinitFields(&fields, s);
    }
};

test "llama state: a stream's caches on Nanbeige4.3-33B's geometry, and the decode blocks" {
    const c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/config.json"));
    // 52 layers of 4,096 positions, 4 KiB a position a layer, and a logits row
    try std.testing.expectEqual(@as(usize, 166912 * 2 + 52 * 4096 * 4096), cacheBytes(&c, 4096));
    try std.testing.expectEqual(@as(usize, 208 << 10), c.layers * kvBytes(&c));
    try std.testing.expect(std.math.divCeil(usize, max_capacity, chunk(max_capacity)) catch unreachable <= 512);
    try std.testing.expectEqual(@as(usize, 32), chunk(4096));
    try std.testing.expectEqual(@as(usize, 1024), chunk(524288));
    try std.testing.expect(scratchBytes(&c, prompt_rows) > scratchBytes(&c, batch_rows));
}

test "llama state: the bf16 and int4 releases' scratches keep their bytes; an MLX prompt chunk's holds its group sums" {
    var c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/config.json"));
    try std.testing.expectEqual(@as(usize, 465772640), scratchBytes(&c, prompt_rows));
    try std.testing.expectEqual(@as(usize, 271253680), scratchBytes(&c, batch_rows));
    c.weights = .int4_g32; // the widest projection as bf16 for the GEMM
    try std.testing.expectEqual(@as(usize, 465772640 - 16 + 22016 * 7168 * 2), scratchBytes(&c, prompt_rows));
    c.weights = .mlx_q4_g64; // fp32 sums a group of 64 of the widest input row (the MLP's 22,016)
    try std.testing.expectEqual(@as(usize, 465772640 - 16 + prompt_rows * 22016 / 64 * 4), scratchBytes(&c, prompt_rows));
    try std.testing.expectEqual(@as(usize, 271253680), scratchBytes(&c, batch_rows));
}

test "Qwen3 Metal single-layer KV: O(1) across layers with zero vocab logits allocation" {
    const Mock = struct {
        pub const ResourceOptions = struct {
            pub const shared: usize = 0;
            pub const private: usize = 1;
        };
        pub const Buffer = struct {
            freed: *usize,
            bytes: usize,
            opts: usize,
            pub fn deinit(b: Buffer) void {
                b.freed.* += 1;
            }
        };
        pub const ResidencySet = struct {
            pub const Follow = struct {
                ctx: *anyopaque,
                join: *const fn (*anyopaque, Buffer) void,
                leave: *const fn (*anyopaque, Buffer) void,
            };
        };
        pub const Device = struct {
            allocs: *usize,
            shared_allocs: *usize,
            freed: *usize,
            last_bytes: *usize,
            last_opts: *usize,
            pub fn buffer(d: Device, bytes: usize, opts: usize) !Buffer {
                d.allocs.* += 1;
                if (opts == ResourceOptions.shared) d.shared_allocs.* += 1;
                d.last_bytes.* = bytes;
                d.last_opts.* = opts;
                return .{ .freed = d.freed, .bytes = bytes, .opts = opts };
            }
        };
    };
    const c: cfg.Config = .{ .hidden = 4096, .intermediate = 12288, .layers = 36, .heads = 32, .kv_heads = 8, .vocab = 151665, .eps = 1e-6, .theta = 1e6, .context = 40960 };
    try std.testing.expectEqual(@as(usize, 167_772_160), singleLayerCacheBytes(&c, 40960));
    try std.testing.expectEqual(@as(usize, 151665 * 2 + 36 * 167_772_160), cacheBytes(&c, 40960));
    try std.testing.expectEqual(@as(usize, 8_388_608), singleLayerCacheBytes(&c, 2048));
    try std.testing.expectEqual(@as(usize, 0), embedHiddenBytes(&c, 2048));
    try std.testing.expectEqual(@as(usize, 40960 * 4096 * 2), embedHiddenBytes(&c, 40960));
    var allocs: usize = 0;
    var shared_allocs: usize = 0;
    var freed: usize = 0;
    var last_bytes: usize = 0;
    var last_opts: usize = 99;
    const dev: Mock.Device = .{ .allocs = &allocs, .shared_allocs = &shared_allocs, .freed = &freed, .last_bytes = &last_bytes, .last_opts = &last_opts };
    var cache = try SingleLayerCacheFor(Mock).init(dev, &c, 40960);
    try std.testing.expectEqual(@as(usize, 1), allocs);
    try std.testing.expectEqual(@as(usize, 0), shared_allocs);
    try std.testing.expectEqual(@as(usize, 167_772_160), last_bytes);
    try std.testing.expectEqual(Mock.ResourceOptions.private, last_opts);
    const half = slots(40960) * c.kvWidth() * 2;
    for (0..c.layers) |l| {
        try std.testing.expectEqual(@as(usize, 0), cache.keys(l));
        try std.testing.expectEqual(half, cache.values(l));
    }
    cache.deinit();
    try std.testing.expectEqual(@as(usize, 1), freed);
}

test "Qwen3 Metal single-layer KV: layer-major multi-chunk matches multi-layer chunk-major bit-for-bit" {
    const H = struct {
        fn bf16(x: f32) u16 {
            const u: u32 = @bitCast(x);
            const round = u + 0x7fff + ((u >> 16) & 1);
            return @truncate(round >> 16);
        }
        fn f32Of(b: u16) f32 {
            return @bitCast(@as(u32, b) << 16);
        }
        fn rmsNorm(row: [4]u16, w: [4]u16) [4]u16 {
            var sum: f32 = 0;
            for (row) |v| sum = @mulAdd(f32, f32Of(v), f32Of(v), sum);
            const inv = 1.0 / @sqrt(sum / 4.0 + 1e-6);
            var out: [4]u16 = undefined;
            for (row, w, 0..) |v, wt, j| out[j] = bf16(f32Of(wt) * f32Of(bf16(f32Of(v) * inv)));
            return out;
        }
        fn stepRow(x: [4]u16, kv: *[16][4]u16, pos: usize, layer: usize) [4]u16 {
            const s: f32 = @as(f32, @floatFromInt(layer + 1)) * 0.25;
            var k: [4]u16 = undefined;
            for (x, 0..) |v, j| k[j] = bf16(f32Of(v) * s + @as(f32, @floatFromInt(j)) * 0.125);
            kv[pos] = k;
            var acc: [4]f32 = @splat(0);
            for (0..pos + 1) |p| {
                for (0..4) |j| acc[j] += f32Of(kv[p][j]) * 0.125;
            }
            var y: [4]u16 = undefined;
            for (acc, 0..) |a, j| y[j] = bf16(a);
            return y;
        }
        fn addRow(r: [4]u16, y: [4]u16) [4]u16 {
            var out: [4]u16 = undefined;
            for (r, y, 0..) |a, b, j| out[j] = bf16(f32Of(a) + f32Of(b));
            return out;
        }
    };
    const w_in = [4][4]u16{ .{ H.bf16(1.0), H.bf16(0.9), H.bf16(1.1), H.bf16(0.8) }, .{ H.bf16(0.8), H.bf16(1.2), H.bf16(0.7), H.bf16(1.0) }, .{ H.bf16(1.1), H.bf16(0.8), H.bf16(1.0), H.bf16(0.9) }, .{ H.bf16(0.9), H.bf16(1.0), H.bf16(1.2), H.bf16(0.7) } };
    const w_final = [4]u16{ H.bf16(1.05), H.bf16(0.95), H.bf16(1.0), H.bf16(0.9) };
    const chunk_len: usize = 4;
    for ([_]usize{ 1, 3, 4, 5, 9 }) |len| {
        var init_rows: [16][4]u16 = undefined;
        for (0..len) |t| for (0..4) |j| {
            init_rows[t][j] = H.bf16(@as(f32, @floatFromInt(t * 4 + j + 1)) * 0.1);
        };
        // Reference: multi-layer chunk-major (L=4 distinct KV planes, fused add_norm between layers).
        var multi_kv: [4][16][4]u16 = undefined;
        var want_last: [4]u16 = undefined;
        var at: usize = 0;
        while (at < len) {
            const n = @min(chunk_len, len - at);
            var resid: [4][4]u16 = undefined;
            var normed: [4][4]u16 = undefined;
            for (0..n) |r| {
                resid[r] = init_rows[at + r];
                normed[r] = H.rmsNorm(resid[r], w_in[0]);
            }
            for (0..4) |l| {
                for (0..n) |r| {
                    const y = H.stepRow(normed[r], &multi_kv[l], at + r, l);
                    resid[r] = H.addRow(resid[r], y);
                    if (l + 1 < 4) normed[r] = H.rmsNorm(resid[r], w_in[l + 1]);
                }
            }
            at += n;
            if (at == len) want_last = H.rmsNorm(resid[n - 1], w_final);
        }
        // Single-layer shared KV: single-chunk for len <= chunk_len, layer-major for len > chunk_len.
        var shared_kv: [16][4]u16 = undefined;
        var hidden: [16][4]u16 = undefined;
        for (0..len) |t| hidden[t] = init_rows[t];
        for (0..4) |l| {
            var pos: usize = 0;
            while (pos < len) {
                const n = @min(chunk_len, len - pos);
                for (0..n) |r| {
                    const x = H.rmsNorm(hidden[pos + r], w_in[l]);
                    const y = H.stepRow(x, &shared_kv, pos + r, l);
                    hidden[pos + r] = H.addRow(hidden[pos + r], y);
                }
                pos += n;
            }
        }
        const got_last = H.rmsNorm(hidden[len - 1], w_final);
        try std.testing.expectEqualSlices(u16, &want_last, &got_last);
        // Confirm plain chunk-major with single-layer KV corrupts multi-chunk inputs (len > chunk_len).
        if (len > chunk_len) {
            var bad_kv: [16][4]u16 = undefined;
            var bad_last: [4]u16 = undefined;
            var pos: usize = 0;
            while (pos < len) {
                const n = @min(chunk_len, len - pos);
                var resid: [4][4]u16 = undefined;
                for (0..n) |r| resid[r] = init_rows[pos + r];
                for (0..4) |l| {
                    for (0..n) |r| {
                        const x = H.rmsNorm(resid[r], w_in[l]);
                        const y = H.stepRow(x, &bad_kv, pos + r, l);
                        resid[r] = H.addRow(resid[r], y);
                    }
                }
                pos += n;
                if (pos == len) bad_last = H.rmsNorm(resid[n - 1], w_final);
            }
            try std.testing.expect(!std.mem.eql(u16, &want_last, &bad_last));
        }
    }
}
