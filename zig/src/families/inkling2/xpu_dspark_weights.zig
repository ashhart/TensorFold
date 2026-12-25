//! The DSpark head on the Intel GPU (mtp.safetensors): one arena of joined projections, tile tables and the fold.
const std = @import("std");
const core = @import("core");
const bf = @import("bf16_round");
const proj = @import("xpu_proj.zig");
const dsp = @import("xpu_dspark.zig");
const fold_ = @import("dspark_fold.zig");
const xw = @import("xpu_weights.zig");

pub const Joined = xw.Joined;
pub const max_layers = 8;
/// The layers the mixing table has rows for: its fourth row is the Markov head's.
pub const alpha_layers = 3;
const query = dsp.heads * dsp.head_dim;
const kv = dsp.kv_heads * dsp.head_dim;

/// A layer's norms and joined projections (K = hidden but the output's and the down projection's).
pub const Layer = struct {
    ln_in: u64,
    ln_post: u64,
    qn: u64,
    kn: u64,
    knc: u64,
    dflare: u64,
    qkv: Joined, // q 3072 (slice 0), k 1024 (slice at rows * 3072), v 1024 (slice at rows * 4096)
    kv: Joined, // k_ctx 1024, v_ctx 1024 (slice at rows * 1024)
    o: Joined, // K = 3072
    gu: Joined, // gate 9216, up 9216 (slice at rows * 9216)
    down: Joined, // K = 9216
};

/// Where everything is, as device addresses.
pub const Head = struct {
    layers: [max_layers]Layer = undefined,
    alpha: u64 = 0, // f32 [4][4]: a fuse_weight row's softmax, rounded to bf16 (rows 0..2 layers, row 3 f_rnn)
    mask: u64 = 0,
    fnorm: u64 = 0,
    f_dflare: u64 = 0,
    w1: u64 = 0, // markov_w1 [vocab][rank]
    rnn: Joined = undefined, // [3 * rank][2 * rank + 2 * hidden]
    rnn_b: u64 = 0,
    fold_w: u64 = 0, // [vocab][rank]
    fold_b: u64 = 0, // [vocab]
};

/// The four mixing rows: softmax over the taps, rounded to bf16 (how the reference stores them).
pub fn alphas(raw: *const [16]u16) [16]f32 {
    var out: [16]f32 = undefined;
    for (0..4) |r| {
        var x: [4]f32 = undefined;
        var mx: f32 = -std.math.inf(f32);
        for (0..4) |t| {
            x[t] = bf.value(raw[r * 4 + t]);
            mx = @max(mx, x[t]);
        }
        var z: f32 = 0;
        for (&x) |*v| {
            v.* = @exp(v.* - mx);
            z += v.*;
        }
        for (0..4) |t| out[r * 4 + t] = bf.round32(x[t] / z);
    }
    return out;
}

fn padded(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// The tensor the last refusal is about.
pub const Why = struct {
    buf: [128]u8 = undefined,
    len: usize = 0,

    fn set(w: *Why, name: []const u8) void {
        w.len = @min(name.len, w.buf.len);
        @memcpy(w.buf[0..w.len], name[0..w.len]);
    }

    pub fn text(w: *const Why) []const u8 {
        return w.buf[0..w.len];
    }
};

/// Dev as xpu_weights.Xpu takes it.
pub fn Weights(comptime Dev: type) type {
    const X_ = xw.Xpu(Dev);
    return struct {
        pub const X = X_;
        pub const Loaded = struct {
            head: Head,
            arena: X.Buffer,
            bytes: usize,

            pub fn deinit(l: *Loaded) void {
                l.arena.free();
            }
        };

        /// Hands out the arena in order; with no buffer it only counts, so one pass sizes and the next fills.
        const Cursor = struct {
            at: usize = 0,
            buf: ?X.Buffer = null,

            fn reserve(c: *Cursor, n: usize) u64 {
                const start = c.at;
                c.at += padded(@max(n, 1));
                return if (c.buf) |b| b.ptr + start else 0;
            }

            fn put(c: *Cursor, parts: []const []const u8) !u64 {
                const start = c.at;
                var n: usize = 0;
                for (parts) |p| n += p.len;
                if (c.buf) |b| {
                    var off = start;
                    for (parts) |p| {
                        try b.upload(off, p);
                        off += p.len;
                    }
                }
                return c.reserve(n);
            }
        };

        const Names = struct {
            ck: *core.Checkpoint,
            why: *Why,
            buf: [128]u8 = undefined,

            fn layer(n: *Names, i: usize, comptime suffix: []const u8, dims: []const usize) ![]const u8 {
                return n.global(try std.fmt.bufPrint(&n.buf, "layers.{d}." ++ suffix, .{i}), dims);
            }

            /// The tensor's bytes; a missing or misshapen one is refused and `why` names it.
            fn global(n: *Names, name: []const u8, dims: []const usize) ![]const u8 {
                n.why.set(name);
                const t = (try n.ck.stored(name)) orelse return error.DSparkMissingTensor;
                if (!t.is(.bf16, dims)) return error.DSparkTensorShape;
                return t.bytes;
            }
        };

        /// Tile table of `segs` on the card, then the weight of its parts (each segment's rows in order).
        fn joined(c: *Cursor, gpa: std.mem.Allocator, segs: []const proj.Seg, parts: []const []const u8) !Joined {
            const tiles = try gpa.alloc(proj.Tile, proj.rows(segs) / 16);
            defer gpa.free(tiles);
            try proj.tiles(segs, tiles);
            const t = try c.put(&.{std.mem.sliceAsBytes(tiles)});
            return .{ .w = try c.put(parts), .tiles = t, .n_tiles = @intCast(tiles.len) };
        }

        fn fill(c: *Cursor, gpa: std.mem.Allocator, ck: *core.Checkpoint, why: *Why, g: dsp.Geometry, unembed: []align(1) const u16, threads: usize) !Head {
            if (g.layers > max_layers) return error.Inkling2Drafter;
            if (g.layers > alpha_layers) {
                why.set("a draft head of more than 3 layers: the mixing table has no row for them");
                return error.Inkling2Drafter;
            }
            const h: usize = g.hidden;
            const inter: usize = g.inter;
            const rank: usize = g.rank;
            const v: usize = g.vocab;
            var n: Names = .{ .ck = ck, .why = why };
            var out: Head = .{};
            for (0..g.layers) |i| {
                const l = &out.layers[i];
                l.ln_in = try c.put(&.{try n.layer(i, "input_layernorm.weight", &.{h})});
                l.ln_post = try c.put(&.{try n.layer(i, "post_attention_layernorm.weight", &.{h})});
                l.qn = try c.put(&.{try n.layer(i, "self_attn.q_norm.weight", &.{dsp.head_dim})});
                l.kn = try c.put(&.{try n.layer(i, "self_attn.k_norm.weight", &.{dsp.head_dim})});
                l.knc = try c.put(&.{try n.layer(i, "self_attn.k_norm_ctx.weight", &.{dsp.head_dim})});
                l.dflare = try c.put(&.{try n.layer(i, "dflare_norm.weight", &.{h})});
                l.qkv = try joined(c, gpa, &.{ .{ .xi = 0, .j = query, .oc = 0 }, .{ .xi = 0, .j = kv, .oc = query }, .{ .xi = 0, .j = kv, .oc = query + kv } }, &.{
                    try n.layer(i, "self_attn.q_proj.weight", &.{ query, h }),
                    try n.layer(i, "self_attn.k_proj.weight", &.{ kv, h }),
                    try n.layer(i, "self_attn.v_proj.weight", &.{ kv, h }),
                });
                l.kv = try joined(c, gpa, &.{ .{ .xi = 0, .j = kv, .oc = 0 }, .{ .xi = 0, .j = kv, .oc = kv } }, &.{
                    try n.layer(i, "self_attn.k_proj_ctx.weight", &.{ kv, h }),
                    try n.layer(i, "self_attn.v_proj_ctx.weight", &.{ kv, h }),
                });
                l.o = try joined(c, gpa, &.{.{ .xi = 0, .j = @intCast(h), .oc = 0 }}, &.{try n.layer(i, "self_attn.o_proj.weight", &.{ h, query })});
                l.gu = try joined(c, gpa, &.{ .{ .xi = 0, .j = @intCast(inter), .oc = 0 }, .{ .xi = 0, .j = @intCast(inter), .oc = @intCast(inter) } }, &.{
                    try n.layer(i, "mlp.gate_proj.weight", &.{ inter, h }),
                    try n.layer(i, "mlp.up_proj.weight", &.{ inter, h }),
                });
                l.down = try joined(c, gpa, &.{.{ .xi = 0, .j = @intCast(h), .oc = 0 }}, &.{try n.layer(i, "mlp.down_proj.weight", &.{ h, inter })});
            }
            const raw = try n.global("fuse_weight", &.{ 4, 4 });
            var fuse: [16]u16 = undefined;
            for (&fuse, 0..) |*x, i| x.* = std.mem.readInt(u16, raw[2 * i ..][0..2], .little);
            const al = alphas(&fuse);
            out.alpha = try c.put(&.{std.mem.sliceAsBytes(&al)});
            out.mask = try c.put(&.{try n.global("mask_embed", &.{h})});
            out.fnorm = try c.put(&.{try n.global("norm.weight", &.{h})});
            out.f_dflare = try c.put(&.{try n.global("markov_head.dflare_norm.weight", &.{h})});
            out.w1 = try c.put(&.{try n.global("markov_head.markov_w1.weight", &.{ v, rank })});
            out.rnn = try joined(c, gpa, &.{.{ .xi = 0, .j = @intCast(3 * rank), .oc = 0 }}, &.{try n.global("markov_head.rnn_proj.weight", &.{ 3 * rank, 2 * h + 2 * rank })});
            out.rnn_b = try c.put(&.{try n.global("markov_head.rnn_proj.bias", &.{3 * rank})});
            const hw = try n.global("markov_head.hidden_out.weight", &.{ h, rank });
            const hb = try n.global("markov_head.hidden_out.bias", &.{h});
            if (c.buf == null) { // the sizing pass: the fold is only computed for the real one
                out.fold_w = c.reserve(v * rank * 2);
                out.fold_b = c.reserve(v * 2);
                return out;
            }
            const fw = try gpa.alloc(u16, v * rank);
            defer gpa.free(fw);
            const fb = try gpa.alloc(u16, v);
            defer gpa.free(fb);
            try fold_.fold(gpa, unembed, std.mem.bytesAsSlice(u16, hw), std.mem.bytesAsSlice(u16, hb), rank, fw, fb, .vocab_major, threads);
            out.fold_w = try c.put(&.{std.mem.sliceAsBytes(fw)});
            out.fold_b = try c.put(&.{std.mem.sliceAsBytes(fb)});
            return out;
        }

        /// The head of `ck` (an mtp.safetensors) on the card; `unembed`: the target's head, bf16 [vocab][hidden].
        pub fn load(gpa: std.mem.Allocator, place: X.Place, ck: *core.Checkpoint, why: *Why, g: dsp.Geometry, unembed: []align(1) const u16, threads: usize) !Loaded {
            var count: Cursor = .{};
            _ = try fill(&count, gpa, ck, why, g, unembed, threads);
            var arena = try X.Buffer.alloc(place, @max(count.at, 256));
            errdefer arena.free();
            var real: Cursor = .{ .buf = arena };
            const head = try fill(&real, gpa, ck, why, g, unembed, threads);
            if (real.at != count.at) return error.Inkling2Drafter;
            return .{ .head = head, .arena = arena, .bytes = count.at };
        }
    };
}

test {
    _ = @import("xpu_dspark_weights_test.zig");
}
