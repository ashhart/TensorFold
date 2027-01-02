//! The consolidated text inventory. The same walk validates headers and later binds real device addresses.
const std = @import("std");
const c = @import("config.zig");
const abi = @import("abi.zig");
const DType = @import("shards.zig").DType;

pub const Role = enum { target, mtp, training, vision };
pub const Factor = enum { read, write, retention };

/// Row-major BF16 [N,K]. A mapped tensor need not share an allocation with its neighbors.
pub const Matrix = struct {
    data: u64,
    N: u32,
    K: u32,
    clamp_scale: f32 = 0,

    pub fn args(m: Matrix, rows: u32) abi.DenseArgs {
        return .{ .K = m.K, .N = m.N, .rows = rows, .x_stride = m.K, .y_stride = m.N, .clamp_scale = m.clamp_scale };
    }
};

pub const Projection = struct { offset: u64, args: abi.DenseArgs };

/// Concatenate the outputs of separate dense projections by adjusting only the BF16 output pointer and stride.
pub fn projection(mats: []const Matrix, j: usize, rows: u32) !Projection {
    if (j >= mats.len or rows == 0) return error.InvalidProjection;
    var args = mats[j].args(rows);
    var offset: u64 = 0;
    args.y_stride = 0;
    for (mats, 0..) |m, i| {
        if (m.K != args.K or m.N == 0) return error.InvalidProjection;
        if (i == j) offset = @as(u64, args.y_stride) * 2;
        args.y_stride = try std.math.add(u32, args.y_stride, m.N);
    }
    return .{ .offset = offset, .args = args };
}

pub const WideConn = struct { rd: [3]f32, ww: [3]f32, rt: [3]f32 };
pub const Gdp = struct { qkvg: [6]Matrix, wo: Matrix, weights: abi.GdpWeights };
pub const Dsa = struct {
    qkv: [4]Matrix, // Q, K, V, index K, in kernel row order
    wo: Matrix,
    q_input_norm_w: u64,
    q_input_norm_b: u64,
    wq_b: Matrix,
    weights_proj: Matrix,
    k_norm_w: u64,
    k_norm_b: u64,
};
pub const Ffn = struct { w1: Matrix, w2: Matrix };
pub const Moe = struct {
    shortcut_read: ?[3]f32,
    pre_norm: u64,
    gate: Matrix,
    router_biases: u64, // F32 [512]
    down: Matrix,
    norm: u64,
    up: Matrix,
    shared: Ffn,
    table: u64, // device address of [512]abi.ExpertPtrs
};
pub const Block = struct {
    spec: c.BlockSpec,
    attn_norm: u64,
    attn_conn: WideConn,
    mixer: union(c.MixerKind) { gdp: Gdp, dsa: Dsa },
    ffn_norm: ?u64 = null,
    ffn_conn: ?WideConn = null,
    ffn: union(c.FfnKind) { none, dense: Ffn, moe: Moe } = .none,
};
pub const Mtp = struct {
    norm_e: u64,
    norm_h: u64,
    linear: Matrix,
    norm: u64,
    attn_norm: u64,
    dsa: Dsa,
    ffn_norm: u64,
    moe: Moe,
};
pub const Model = struct {
    head: struct { embedding: Matrix, output: Matrix, read_sc: [3]f32, norm: u64 },
    blocks: [c.block_count]Block,
    mtp: ?Mtp = null,
};

const H = c.hidden;
const L = c.latent;
const I = c.intermediate;
const E = c.experts;

fn Reader(comptime T: type) type {
    return struct {
        const Self = @This();
        source: T,
        prefix: []const u8 = "",
        role: Role = .target,

        fn get(s: Self, suffix: []const u8, dtype: DType, shape: []const u32) !u64 {
            var buf: [192]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "{s}{s}", .{ s.prefix, suffix });
            return s.source.tensor(key, dtype, shape, s.role);
        }

        fn vec(s: Self, name: []const u8, n: u32) !u64 {
            return s.get(name, .bf16, &.{n});
        }

        fn dense(s: Self, comptime stem: []const u8, n: u32, k: u32, sidecar: bool) !Matrix {
            const data = try s.get(stem ++ ".weight", .bf16, &.{ n, k });
            if (sidecar) {
                // Stored values are already BF16. Training qscales are audited but never applied or uploaded.
                var aux = s;
                aux.role = .training;
                _ = try aux.get(stem ++ ".qscale_weight", .f32, &.{ n, k / 32 });
            }
            return .{ .data = data, .N = n, .K = k };
        }

        fn triple(s: Self, name: []const u8, which: Factor) ![3]f32 {
            var buf: [192]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "{s}{s}", .{ s.prefix, name });
            _ = try s.source.tensor(key, .bf16, &.{3}, s.role);
            return s.source.factors(key, which);
        }

        fn connection(s: Self, comptime kind: []const u8) !WideConn {
            return .{
                .rd = try s.triple(kind ++ "_connection.reader.read_logit", .read),
                .ww = try s.triple(kind ++ "_connection.writer.write_logit", .write),
                .rt = try s.triple(kind ++ "_connection.writer.discount.retention_logit", .retention),
            };
        }

        fn gdp(s: Self) !Gdp {
            return .{
                .qkvg = .{
                    try s.dense("attention.wq", 3072, H, false),
                    try s.dense("attention.wk", 9216, H, false),
                    try s.dense("attention.wv", 4608, H, false),
                    try s.dense("attention.wo_gate", 1536, H, false),
                    try s.dense("attention.w_decay", 24, H, false),
                    try s.dense("attention.w_beta", 72, H, false),
                },
                .wo = try s.dense("attention.wo", H, 1536, false),
                .weights = .{
                    .conv_q = try s.get("attention.q_conv1d.weight", .bf16, &.{ 3072, 4 }),
                    .conv_k = try s.get("attention.k_conv1d.weight", .bf16, &.{ 9216, 4 }),
                    .conv_v = try s.get("attention.v_conv1d.weight", .bf16, &.{ 4608, 4 }),
                    .A_log = try s.vec("attention.decay.A_log", 24),
                    .dt_bias = try s.vec("attention.decay.dt_bias", 24),
                    .o_norm = try s.vec("attention.o_norm.weight", 1536),
                },
            };
        }

        fn dsa(s: Self) !Dsa {
            const ix = "attention.indexer.";
            return .{
                .qkv = .{
                    try s.dense("attention.wq", 4096, H, true),
                    try s.dense("attention.wk", 256, H, true),
                    try s.dense("attention.wv", 256, H, true),
                    try s.dense(ix ++ "wk", 128, H, false),
                },
                .wo = try s.dense("attention.wo", H, 4096, true),
                .q_input_norm_w = try s.vec(ix ++ "q_input_norm.weight", H),
                .q_input_norm_b = try s.vec(ix ++ "q_input_norm.bias", H),
                .wq_b = try s.dense(ix ++ "wq_b", 512, H, true),
                .weights_proj = try s.dense(ix ++ "weights_proj", 4, H, false),
                .k_norm_w = try s.vec(ix ++ "k_norm.weight", 128),
                .k_norm_b = try s.vec(ix ++ "k_norm.bias", 128),
            };
        }

        fn ffn(s: Self, comptime stem: []const u8, width: u32) !Ffn {
            var w1 = try s.dense(stem ++ ".w1", width, H, true);
            w1.clamp_scale = c.clamp_scale;
            return .{
                .w1 = w1,
                .w2 = try s.dense(stem ++ ".w2", H, width, true),
            };
        }

        fn moe(s: Self, index: u32) !Moe {
            var entries: [E]abi.ExpertPtrs = undefined;
            for (&entries, 0..) |*entry, e| {
                var buf: [96]u8 = undefined;
                const prefix = try std.fmt.bufPrint(&buf, "{s}experts.{d}.", .{ s.prefix, e });
                const xp: Self = .{ .source = s.source, .role = s.role, .prefix = prefix };
                entry.* = .{
                    .w1p = try xp.get("w1.weight", .u8, &.{ I, L / 2 }),
                    .w1s = try xp.get("w1.weight_scale", .u8, &.{ I, L / 32 }),
                    .w2p = try xp.get("w2.weight", .u8, &.{ L, I / 2 }),
                    .w2s = try xp.get("w2.weight_scale", .u8, &.{ L, I / 32 }),
                };
            }
            return .{
                .shortcut_read = if (s.role == .mtp) null else try s.triple("shortcut_moe_reader.read_logit", .read),
                .pre_norm = try s.vec("shortcut_moe_pre_norm.weight", H),
                .gate = try s.dense("gate", E, H, false),
                .router_biases = try s.get("router_biases", .f32, &.{E}),
                .down = try s.dense("routed_expert_down_proj", L, H, false),
                .norm = try s.vec("routed_expert_norm.weight", L),
                .up = try s.dense("routed_expert_up_proj", H, L, false),
                .shared = try s.ffn("shared_experts", I),
                .table = try s.source.table(index, &entries),
            };
        }

        fn mtp(s: Self) !Mtp {
            const top: Self = .{ .source = s.source, .role = .mtp };
            const layer: Self = .{ .source = s.source, .role = .mtp, .prefix = "mtp_layers.0." };
            return .{
                .norm_e = try top.vec("mtp_norm_e.weight", H),
                .norm_h = try top.vec("mtp_norm_h.weight", H),
                .linear = try top.dense("mtp_linear", H, H * 2, true),
                .norm = try top.vec("mtp_norm.weight", H),
                .attn_norm = try layer.vec("attention_norm.weight", H),
                .dsa = try layer.dsa(),
                .ffn_norm = try layer.vec("ffn_norm.weight", H),
                .moe = try layer.moe(c.moe_count),
            };
        }

        /// These tensors are never bound to the text graph but must be accounted for in the consolidated shards.
        fn vision(s: Self) !void {
            const v: Self = .{ .source = s.source, .role = .vision };
            _ = try v.dense("patch_merger.merging_layer", 2048, 8192, false);
            _ = try v.vec("pre_mm_projector_norm.weight", 2048);
            _ = try v.dense("vision_language_adapter.w_in", H, 2048, false);
            _ = try v.dense("vision_language_adapter.w_out", H, H, false);
            _ = try v.vec("vision_encoder.ln_pre.weight", 2048);
            _ = try v.get("vision_encoder.patch_conv.weight", .bf16, &.{ 2048, 3, 14, 14 });
            for (0..30) |i| {
                var buf: [96]u8 = undefined;
                const prefix = try std.fmt.bufPrint(&buf, "vision_encoder.transformer.layers.{d}.", .{i});
                const l: Self = .{ .source = s.source, .role = .vision, .prefix = prefix };
                inline for (.{ "wq", "wk", "wv", "wo" }) |name|
                    _ = try l.dense("attention." ++ name, 2048, 2048, false);
                _ = try l.vec("attention_norm.weight", 2048);
                _ = try l.vec("ffn_norm.weight", 2048);
                _ = try l.dense("feed_forward.w1", 6144, 2048, false);
                _ = try l.dense("feed_forward.w3", 6144, 2048, false);
                _ = try l.dense("feed_forward.w2", 2048, 6144, false);
            }
        }
    };
}

/// Walk exactly the names implied by the verified config. A source may audit the shapes or bind the returned addresses.
pub fn bind(cfg: *const c.Config, source: anytype) !Model {
    try c.validate(cfg);
    const R = Reader(@TypeOf(source));
    const root: R = .{ .source = source };
    var out: Model = .{
        .head = .{
            .embedding = try root.dense("tok_embeddings", c.vocab, H, false),
            .output = try root.dense("output", c.vocab, H, false),
            .read_sc = try root.triple("wide_residual_readout.read_logit", .read),
            .norm = try root.vec("norm.weight", H),
        },
        .blocks = undefined,
    };
    for (cfg.blocks(), &out.blocks) |b, *block| {
        var buf: [48]u8 = undefined;
        var layer: R = .{ .source = source, .prefix = try std.fmt.bufPrint(&buf, "layers.{d}.", .{b.mixer_sub}) };
        block.* = .{
            .spec = b,
            .attn_norm = try layer.vec("attention_norm.weight", H),
            .attn_conn = try layer.connection("attention"),
            .mixer = switch (b.mixer) {
                .gdp => .{ .gdp = try layer.gdp() },
                .dsa => .{ .dsa = try layer.dsa() },
            },
        };
        if (b.ffn == .none) continue;
        layer.prefix = try std.fmt.bufPrint(&buf, "layers.{d}.", .{b.ffn_sub});
        block.ffn_norm = try layer.vec("ffn_norm.weight", H);
        block.ffn_conn = try layer.connection("ffn");
        block.ffn = switch (b.ffn) {
            .dense => .{ .dense = try layer.ffn("ffn.ffn", 12288) },
            .moe => .{ .moe = try layer.moe(b.moe_idx) },
            .none => unreachable,
        };
    }
    if (cfg.mtp != null) out.mtp = try root.mtp();
    if (cfg.vision != null) try root.vision();
    return out;
}

const Probe = struct {
    totals: [4]u64 = @splat(0),
    count: [4]u32 = @splat(0),
    tables: u32 = 0,
    pins: [9]bool = @splat(false),

    fn tensor(p: *Probe, name: []const u8, dtype: DType, shape: []const u32, role: Role) !u64 {
        const i = @backingInt(role);
        var bytes: u64 = dtype.size();
        for (shape) |d| bytes *= d;
        p.totals[i] += bytes;
        p.count[i] += 1;
        const expected = [_]struct { []const u8, DType, []const u32 }{
            .{ "layers.12.experts.0.w1.weight", .u8, &.{ 4096, 384 } },
            .{ "layers.12.experts.0.w1.weight_scale", .u8, &.{ 4096, 24 } },
            .{ "layers.12.experts.0.w2.weight", .u8, &.{ 768, 2048 } },
            .{ "layers.12.experts.0.w2.weight_scale", .u8, &.{ 768, 128 } },
            .{ "layers.5.router_biases", .f32, &.{512} },
            .{ "layers.71.ffn.ffn.w1.qscale_weight", .f32, &.{ 12288, 96 } },
            .{ "mtp_layers.0.experts.511.w2.weight_scale", .u8, &.{ 768, 128 } },
            .{ "mtp_linear.weight", .bf16, &.{ 3072, 6144 } },
            .{ "output.weight", .bf16, &.{ 262144, 3072 } },
        };
        for (expected, 0..) |entry, j| if (std.mem.eql(u8, entry[0], name)) {
            try std.testing.expectEqual(entry[1], dtype);
            try std.testing.expectEqualSlices(u32, entry[2], shape);
            try std.testing.expect(!p.pins[j]);
            p.pins[j] = true;
        };
        try std.testing.expect(!std.mem.startsWith(u8, name, "layers.6."));
        try std.testing.expect(!std.mem.startsWith(u8, name, "mtp_layers.0.shortcut_moe_reader."));
        return p.totals[i];
    }

    fn factors(_: *Probe, _: []const u8, _: Factor) ![3]f32 {
        return @splat(1);
    }

    fn table(p: *Probe, index: u32, entries: *const [c.experts]abi.ExpertPtrs) !u64 {
        try std.testing.expectEqual(p.tables, index);
        try std.testing.expectEqual(4096 * 24, entries[0].w1s - entries[0].w1p);
        try std.testing.expectEqual(768 * 2048, entries[511].w2p - entries[511].w1s);
        p.tables += 1;
        return @as(u64, p.tables) << 32;
    }
};

test "official Nano inventory resolves all text, MTP, training sidecars and ignored vision tensors" {
    var cfg = try c.testConfig();
    cfg.vision = .{};
    var p: Probe = .{};
    const m = try bind(&cfg, &p);
    try std.testing.expectEqualSlices(u32, &.{ 58400, 2073, 112, 276 }, &p.count);
    try std.testing.expectEqualSlices(u64, &.{ 57912009150, 1869426688, 163184640, 3339231232 }, &p.totals);
    for (p.pins) |seen| try std.testing.expect(seen);
    try std.testing.expectEqual(29, p.tables);
    try std.testing.expectEqual(@as(u64, 29) << 32, m.mtp.?.moe.table);
    try std.testing.expectEqual(1 << 32, m.blocks[3].ffn.moe.table);
    try std.testing.expect(m.blocks[3].ffn.moe.shortcut_read != null);
    try std.testing.expect(m.mtp.?.moe.shortcut_read == null);
    try std.testing.expectEqual(262144, m.head.embedding.N);
    try std.testing.expectEqual(3072, m.head.output.K);
    try std.testing.expectEqual(0, m.head.output.args(1).clamp_scale);
    try std.testing.expectEqual(16, m.blocks[0].ffn.dense.w1.args(4).clamp_scale);
    try std.testing.expectEqual(0, m.blocks[0].ffn.dense.w2.args(4).clamp_scale);
    try std.testing.expectEqual(16, m.blocks[3].ffn.moe.shared.w1.args(1).clamp_scale);
    try std.testing.expectEqual(16, m.mtp.?.moe.shared.w1.args(1).clamp_scale);
    const gdp = try projection(&m.blocks[0].mixer.gdp.qkvg, 5, 17);
    try std.testing.expectEqual(18456 * 2, gdp.offset);
    try std.testing.expectEqual(18528, gdp.args.y_stride);
    const ix = try projection(&m.blocks[3].mixer.dsa.qkv, 3, 1);
    try std.testing.expectEqual(4608 * 2, ix.offset);
    try std.testing.expectEqual(4736, ix.args.y_stride);
}

test "text-only inventory does not synthesize MTP or vision tensors" {
    var cfg = try c.testConfig();
    cfg.mtp = null;
    var p: Probe = .{};
    const m = try bind(&cfg, &p);
    try std.testing.expect(m.mtp == null);
    try std.testing.expectEqualSlices(u32, &.{ 58400, 0, 104, 0 }, &p.count);
    try std.testing.expectEqual(28, p.tables);
}
