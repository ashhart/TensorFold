//! Validated Small DSpark mtp.safetensors weights (5 layers, 8 taps, H=4608) and binary64 output fold.
const std = @import("std");
const mtl = @import("metal");
const sys = @import("sys");
const bf = @import("bf16_round");
const ck = @import("../../../core/checkpoint_metal.zig");
const cfg = @import("../config.zig");
const q4 = @import("draft_head_q4.zig");
const Model = @import("small_model.zig").Model;

pub const hidden: usize = 4608;
pub const query: usize = 6144;
pub const kv: usize = 1024;
pub const intermediate: usize = 18432;
pub const rank: usize = 256;
pub const layers_count: usize = 5;
pub const taps_count: usize = 8;
pub const fusions_count: usize = 6;
pub const vocabulary: usize = 201024;

pub const Layer = struct {
    dflare: ck.Tensor,
    input_norm: ck.Tensor,
    post_norm: ck.Tensor,
    q_norm: ck.Tensor,
    k_norm: ck.Tensor,
    k_norm_ctx: ck.Tensor,
    q: ck.Tensor,
    k: ck.Tensor,
    v: ck.Tensor,
    k_ctx: ck.Tensor,
    v_ctx: ck.Tensor,
    o: ck.Tensor,
    gate: ck.Tensor,
    up: ck.Tensor,
    down: ck.Tensor,
};

pub const Weights = struct {
    fuse: ck.Tensor,
    mask: ck.Tensor,
    norm: ck.Tensor,
    markov_norm: ck.Tensor,
    hidden_out: ck.Tensor,
    hidden_bias: ck.Tensor,
    markov_w1: ck.Tensor,
    rnn: ck.Tensor,
    rnn_bias: ck.Tensor,
    layers: [layers_count]Layer,
};

pub const Q4Layer = struct {
    q: q4.DraftHeadQ4,
    k: q4.DraftHeadQ4,
    v: q4.DraftHeadQ4,
    o: q4.DraftHeadQ4,
    gate: q4.DraftHeadQ4,
    up: q4.DraftHeadQ4,
    down: q4.DraftHeadQ4,

    pub fn deinit(l: *Q4Layer) void {
        l.down.deinit();
        l.up.deinit();
        l.gate.deinit();
        l.o.deinit();
        l.v.deinit();
        l.k.deinit();
        l.q.deinit();
    }

    pub fn fixedBytes(l: *const Q4Layer) u64 {
        return l.q.fixedBytes() + l.k.fixedBytes() + l.v.fixedBytes() + l.o.fixedBytes() +
            l.gate.fixedBytes() + l.up.fixedBytes() + l.down.fixedBytes();
    }
};

pub const Q4Pack = struct {
    unembed: q4.DraftHeadQ4,
    layers: [layers_count]Q4Layer,
    phi_q8: mtl.Buffer,
    phi_scales: mtl.Buffer,

    fn packQ4SubInterleave(h: *const q4.DraftHeadQ4) void {
        const total_u16 = (@as(usize, h.n) * @as(usize, h.k)) / 4;
        const w = h.buf.slice(u16, total_u16);
        var gi: usize = 0;
        while (gi < total_u16) : (gi += 16) {
            const src = w[gi..][0..16].*;
            for (0..4) |hx4| for (0..4) |sub| {
                w[gi + hx4 * 4 + sub] = src[sub * 4 + hx4];
            };
        }
    }

    pub fn init(device: mtl.Device, target: *const Model, w: *const Weights, phi_bf16: []const u16, vocab_n: usize) !Q4Pack {
        var unembed = try q4.init(device, target.weights.unembed.host(u16), target.config.text.unpadded_vocab, hidden);
        errdefer unembed.deinit();
        packQ4SubInterleave(&unembed);
        var layers: [layers_count]Q4Layer = undefined;
        var made: usize = 0;
        errdefer for (layers[0..made]) |*ql| ql.deinit();
        for (w.layers, &layers) |bl, *ql| {
            ql.q = try q4.init(device, bl.q.host(u16), query, hidden);
            errdefer ql.q.deinit();
            ql.k = try q4.init(device, bl.k.host(u16), kv, hidden);
            errdefer ql.k.deinit();
            ql.v = try q4.init(device, bl.v.host(u16), kv, hidden);
            errdefer ql.v.deinit();
            ql.o = try q4.init(device, bl.o.host(u16), hidden, query);
            errdefer ql.o.deinit();
            ql.gate = try q4.init(device, bl.gate.host(u16), intermediate, hidden);
            errdefer ql.gate.deinit();
            ql.up = try q4.init(device, bl.up.host(u16), intermediate, hidden);
            errdefer ql.up.deinit();
            ql.down = try q4.init(device, bl.down.host(u16), hidden, intermediate);
            packQ4SubInterleave(&ql.q);
            packQ4SubInterleave(&ql.k);
            packQ4SubInterleave(&ql.v);
            packQ4SubInterleave(&ql.o);
            packQ4SubInterleave(&ql.gate);
            packQ4SubInterleave(&ql.up);
            packQ4SubInterleave(&ql.down);
            made += 1;
        }
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const phi_q8 = try device.buffer(vocab_n * rank, opts);
        errdefer phi_q8.deinit();
        const phi_scales = try device.buffer(vocab_n * (rank / 64) * 4, opts);
        errdefer phi_scales.deinit();
        const dst_q = phi_q8.slice(i8, vocab_n * rank);
        const dst_s = phi_scales.slice(f32, vocab_n * (rank / 64));
        for (0..vocab_n) |v| {
            const out_v = dst_q[v * rank ..][0..rank];
            const out_s = dst_s[v * 4 ..][0..4];
            for (0..4) |g| {
                var vals: [64]f32 = undefined;
                var amax: f32 = 0.0;
                for (0..64) |i| {
                    const r = g * 64 + i;
                    const x: f32 = @bitCast(@as(u32, phi_bf16[r * vocab_n + v]) << 16);
                    vals[i] = x;
                    if (@abs(x) > amax) amax = @abs(x);
                }
                out_s[g] = if (amax > 0.0) amax / 127.0 else 0.0;
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                for (0..64) |i| out_v[g * 64 + i] = @intFromFloat(@round(std.math.clamp(vals[i] * inv, -127.0, 127.0)));
            }
        }
        return .{ .unembed = unembed, .layers = layers, .phi_q8 = phi_q8, .phi_scales = phi_scales };
    }

    pub fn deinit(p: *Q4Pack) void {
        p.phi_scales.deinit();
        p.phi_q8.deinit();
        for (&p.layers) |*ql| ql.deinit();
        p.unembed.deinit();
    }

    pub fn fixedBytes(p: *const Q4Pack) u64 {
        var total = p.unembed.fixedBytes() + p.phi_q8.length() + p.phi_scales.length();
        for (&p.layers) |*ql| total += ql.fixedBytes();
        return total;
    }
};

pub const Loaded = struct {
    gpa: std.mem.Allocator,
    checkpoint: ck.Checkpoint,
    weights: Weights,
    vocab: usize,
    dflare: mtl.Buffer, // 6 H-wide rows: 5 layers, then the Markov head
    phi: mtl.Buffer, // [256, vocab] BF16, folded once in binary64
    beta: mtl.Buffer, // [vocab] BF16
    rnn_kappa: mtl.Buffer, // [9216, 768] BF16: y then newest_f columns
    rnn_rec: mtl.Buffer, // [512, 768] BF16: state then markov columns
    q4_pack: ?Q4Pack = null,
    owned_bufs: []mtl.Buffer = &.{},

    pub fn deinit(l: *Loaded) void {
        if (l.q4_pack) |*qp| qp.deinit();
        for (l.owned_bufs) |b| b.deinit();
        if (l.owned_bufs.len > 0) l.gpa.free(l.owned_bufs);
        l.rnn_rec.deinit();
        l.rnn_kappa.deinit();
        l.beta.deinit();
        l.phi.deinit();
        l.dflare.deinit();
        l.checkpoint.deinit();
        l.* = undefined;
    }

    pub fn fixedBytes(l: *const Loaded) u64 {
        var extra: u64 = if (l.q4_pack) |*qp| qp.fixedBytes() else 0;
        for (l.owned_bufs) |b| extra += b.length();
        return l.checkpoint.residentBytes() + extra + l.dflare.length() + l.phi.length() + l.beta.length() +
            l.rnn_kappa.length() + l.rnn_rec.length();
    }

    pub fn encodeQ4(l: *const Loaded, target: *const Model, e: mtl.ComputeEncoder, h: *const q4.DraftHeadQ4, input: q4.Ref, out: q4.Ref, rows: usize) void {
        _ = l;
        target.pipes.nax.?.encodeQ4Gemm(e, h.wordsRef(), h.scalesRef(), h.biasesRef(), input, out, @intCast(rows), h.n, h.k);
    }

    pub fn encodeLayerProj(l: *const Loaded, target: *const Model, e: mtl.ComputeEncoder, li: usize, comptime field: []const u8, input: q4.Ref, out: q4.Ref, rows: usize) bool {
        if (l.q4_pack) |*qp| {
            l.encodeQ4(target, e, &@field(qp.layers[li], field), input, out, rows);
            return true;
        }
        return false;
    }

    pub fn encodeLogitsQ8(l: *const Loaded, target: *const Model, e: mtl.ComputeEncoder, base_values: q4.Ref, lambda: q4.Ref, out: q4.Ref, stats: q4.Ref, count: u32, base_stride: u32, streams: u32) bool {
        if (target.q8_dense) |*q8| if (l.q4_pack) |*qp| {
            q8.encodeDsparkLogitsQ8(e, .{ .buf = base_values.buf, .off = base_values.off }, .{ .buf = qp.phi_q8 }, .{ .buf = qp.phi_scales }, .{ .buf = l.beta }, .{ .buf = lambda.buf, .off = lambda.off }, .{ .buf = out.buf, .off = out.off }, .{ .buf = stats.buf, .off = stats.off }, count, @intCast(l.vocab), base_stride, streams);
            return true;
        };
        return false;
    }
};

fn bfValue(h: u16) f64 {
    const x: f32 = @bitCast(@as(u32, h) << 16);
    return x;
}

/// Binary64 dot rounded once through binary32 to BF16.
pub fn foldDot(u: []const f64, w: []const f64) u16 {
    std.debug.assert(u.len == w.len);
    var sum: f64 = 0;
    for (u, w) |x, y| sum += x * y;
    return bf.bits(@floatCast(sum));
}

const FoldWork = struct {
    unembed: []const u16,
    hidden_w: []const f64,
    hidden_b: []const f64,
    phi: []u16,
    beta: []u16,
    v_stride: usize,
    begin: usize,
    end: usize,

    fn run(w: *const FoldWork) void {
        var u: [hidden]f64 = undefined;
        for (w.begin..w.end) |v| {
            for (&u, w.unembed[v * hidden ..][0..hidden]) |*x, h| x.* = bfValue(h);
            for (0..rank) |r| w.phi[r * w.v_stride + v] = foldDot(&u, w.hidden_w[r * hidden ..][0..hidden]);
            w.beta[v] = foldDot(&u, w.hidden_b);
        }
    }
};

/// Phi[r, v] = bf16(f32(f64(U[v]) . f64(hidden_out[:, r]))), beta[v] likewise for hidden_bias.
pub fn fold(
    a: std.mem.Allocator,
    unembed: []const u16,
    hidden_weight: []const u16,
    hidden_bias: []const u16,
    phi: []u16,
    beta: []u16,
) !void {
    const v = beta.len;
    if (unembed.len != v * hidden or hidden_weight.len != hidden * rank or hidden_bias.len != hidden or phi.len != v * rank or v == 0)
        return error.DSparkFoldShape;
    const hw = try a.alloc(f64, hidden * rank);
    defer a.free(hw);
    const hb = try a.alloc(f64, hidden);
    defer a.free(hb);
    for (hidden_weight, 0..) |h, i| hw[(i % rank) * hidden + i / rank] = bfValue(h);
    for (hb, hidden_bias) |*x, h| x.* = bfValue(h);

    const count = @min(@as(usize, 8), v);
    const chunk = (v + count - 1) / count;
    var work: [8]FoldWork = undefined;
    var threads: [8]?std.Thread = @splat(null);
    for (0..count) |i| {
        const begin = @min(i * chunk, v);
        const end = @min(begin + chunk, v);
        work[i] = .{ .unembed = unembed, .hidden_w = hw, .hidden_b = hb, .phi = phi, .beta = beta, .v_stride = v, .begin = begin, .end = end };
        threads[i] = std.Thread.spawn(.{}, FoldWork.run, .{&work[i]}) catch null;
        if (threads[i] == null) work[i].run();
    }
    for (threads) |thread| if (thread) |t| t.join();
}

/// Transpose checkpoint rnn_proj [3*rank, 2*rank + 2*hidden] into coalesced rec and kappa buffers.
pub fn packRnn(src: []const u16, rec_dst: []u16, kappa_dst: []u16) void {
    const rnn_rows = 3 * rank;
    const rec_cols = 2 * rank;
    const kappa_cols = 2 * hidden;
    const rnn_cols = rec_cols + kappa_cols;
    std.debug.assert(src.len == rnn_rows * rnn_cols);
    std.debug.assert(rec_dst.len == rec_cols * rnn_rows);
    std.debug.assert(kappa_dst.len == kappa_cols * rnn_rows);
    for (0..rnn_rows) |ch| {
        const row = src[ch * rnn_cols ..][0..rnn_cols];
        for (0..rec_cols) |d| rec_dst[d * rnn_rows + ch] = row[d];
        for (0..kappa_cols) |d| kappa_dst[d * rnn_rows + ch] = row[rec_cols + d];
    }
}

fn require(t: ck.Tensor, dims: []const usize) !ck.Tensor {
    if (t.dtype != .bf16 or t.rank != dims.len) return error.DSparkTensorShape;
    var count: usize = 1;
    for (dims, 0..) |d, i| {
        if (t.shape[i] != d) return error.DSparkTensorShape;
        count = std.math.mul(usize, count, d) catch return error.DSparkTensorShape;
    }
    if (t.bytes != count * 2) return error.DSparkTensorShape;
    return t;
}

fn get(c: *const ck.Checkpoint, name: []const u8, dims: []const usize) !ck.Tensor {
    const t = c.get(name) catch {
        std.log.err("Small DSpark mtp.safetensors is missing {s}", .{name});
        return error.DSparkMissingTensor;
    };
    return require(t, dims);
}

pub fn admit(c: *const cfg.Config) !void {
    const m = c.mtp orelse return error.DSparkNotConfigured;
    const want_taps = [_]u32{ 5, 11, 17, 23, 29, 35, 41, 48 };
    if (m.layers != layers_count or m.q_heads != 48 or m.kv_heads != 8 or m.head_dim != 128 or m.inter != intermediate or
        m.window != 1024 or m.block != 8 or m.rank != rank or m.rope_theta != 1e6 or m.taps_n != taps_count or
        !m.local[0] or !m.local[1] or m.local[2] or !m.local[3] or !m.local[4] or
        !std.mem.eql(u32, m.taps[0..taps_count], &want_taps))
        return error.UnsupportedDSparkConfig;
}

fn loadLayer(c: *const ck.Checkpoint, i: usize) !Layer {
    var b: [128]u8 = undefined;
    const g = struct {
        fn layerTensor(cp: *const ck.Checkpoint, buf: []u8, i_: usize, suffix: []const u8, dims: []const usize) !ck.Tensor {
            const name = try std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ i_, suffix });
            return get(cp, name, dims);
        }
    }.layerTensor;
    return .{
        .dflare = try g(c, &b, i, "dflare_norm.weight", &.{hidden}),
        .input_norm = try g(c, &b, i, "input_layernorm.weight", &.{hidden}),
        .post_norm = try g(c, &b, i, "post_attention_layernorm.weight", &.{hidden}),
        .q_norm = try g(c, &b, i, "self_attn.q_norm.weight", &.{128}),
        .k_norm = try g(c, &b, i, "self_attn.k_norm.weight", &.{128}),
        .k_norm_ctx = try g(c, &b, i, "self_attn.k_norm_ctx.weight", &.{128}),
        .q = try g(c, &b, i, "self_attn.q_proj.weight", &.{ query, hidden }),
        .k = try g(c, &b, i, "self_attn.k_proj.weight", &.{ kv, hidden }),
        .v = try g(c, &b, i, "self_attn.v_proj.weight", &.{ kv, hidden }),
        .k_ctx = try g(c, &b, i, "self_attn.k_proj_ctx.weight", &.{ kv, hidden }),
        .v_ctx = try g(c, &b, i, "self_attn.v_proj_ctx.weight", &.{ kv, hidden }),
        .o = try g(c, &b, i, "self_attn.o_proj.weight", &.{ hidden, query }),
        .gate = try g(c, &b, i, "mlp.gate_proj.weight", &.{ intermediate, hidden }),
        .up = try g(c, &b, i, "mlp.up_proj.weight", &.{ intermediate, hidden }),
        .down = try g(c, &b, i, "mlp.down_proj.weight", &.{ hidden, intermediate }),
    };
}

pub fn load(gpa: std.mem.Allocator, target: *const Model, dir: []const u8) !Loaded {
    try admit(&target.config);
    const vocab_n = target.config.text.vocab;
    var checkpoint = ck.Checkpoint.init(gpa);
    errdefer checkpoint.deinit();
    const path: [:0]u8 = if (std.mem.endsWith(u8, dir, ".safetensors"))
        try std.fmt.allocPrintSentinel(gpa, "{s}", .{dir}, 0)
    else
        try std.fmt.allocPrintSentinel(gpa, "{s}/mtp.safetensors", .{dir}, 0);
    defer gpa.free(path);
    checkpoint.addFile(target.device, path, "") catch |err| {
        std.log.err("Small DSpark cannot open {s}: {s}", .{ path, @errorName(err) });
        return error.DSparkMissingFile;
    };
    const c = &checkpoint;
    var layers: [layers_count]Layer = undefined;
    for (&layers, 0..) |*l, i| l.* = try loadLayer(c, i);
    const weights: Weights = .{
        .fuse = try get(c, "fuse_weight", &.{ fusions_count, taps_count }),
        .mask = try get(c, "mask_embed", &.{hidden}),
        .norm = try get(c, "norm.weight", &.{hidden}),
        .markov_norm = try get(c, "markov_head.dflare_norm.weight", &.{hidden}),
        .hidden_out = try get(c, "markov_head.hidden_out.weight", &.{ hidden, rank }),
        .hidden_bias = try get(c, "markov_head.hidden_out.bias", &.{hidden}),
        .markov_w1 = try get(c, "markov_head.markov_w1.weight", &.{ vocab_n, rank }),
        .rnn = try get(c, "markov_head.rnn_proj.weight", &.{ 3 * rank, 2 * hidden + 2 * rank }),
        .rnn_bias = try get(c, "markov_head.rnn_proj.bias", &.{3 * rank}),
        .layers = layers,
    };
    const dflare = try target.device.buffer(fusions_count * hidden * 2, mtl.ResourceOptions.shared);
    errdefer dflare.deinit();
    const dflare_packed = dflare.slice(u16, fusions_count * hidden);
    for (weights.layers, 0..) |l, i| @memcpy(dflare_packed[i * hidden ..][0..hidden], l.dflare.host(u16));
    @memcpy(dflare_packed[layers_count * hidden ..][0..hidden], weights.markov_norm.host(u16));
    const phi = try target.device.buffer(vocab_n * rank * 2, mtl.ResourceOptions.shared);
    errdefer phi.deinit();
    const beta = try target.device.buffer(vocab_n * 2, mtl.ResourceOptions.shared);
    errdefer beta.deinit();
    try fold(
        gpa,
        target.weights.unembed.host(u16),
        weights.hidden_out.host(u16),
        weights.hidden_bias.host(u16),
        phi.slice(u16, vocab_n * rank),
        beta.slice(u16, vocab_n),
    );
    const rnn_kappa = try target.device.buffer(2 * hidden * 3 * rank * 2, mtl.ResourceOptions.shared);
    errdefer rnn_kappa.deinit();
    const rnn_rec = try target.device.buffer(2 * rank * 3 * rank * 2, mtl.ResourceOptions.shared);
    errdefer rnn_rec.deinit();
    packRnn(weights.rnn.host(u16), rnn_rec.slice(u16, 2 * rank * 3 * rank), rnn_kappa.slice(u16, 2 * hidden * 3 * rank));
    const wants_q4 = try sys.environment.read(bool, q4.env_name, true);
    const use_q4 = target.pipes.nax != null and wants_q4;
    var q4_pack: ?Q4Pack = if (use_q4) try Q4Pack.init(target.device, target, &weights, phi.slice(u16, vocab_n * rank), vocab_n) else null;
    errdefer if (q4_pack) |*qp| qp.deinit();
    return .{
        .gpa = gpa,
        .checkpoint = checkpoint,
        .weights = weights,
        .vocab = vocab_n,
        .dflare = dflare,
        .phi = phi,
        .beta = beta,
        .rnn_kappa = rnn_kappa,
        .rnn_rec = rnn_rec,
        .q4_pack = q4_pack,
    };
}

test "inkling2 small: DSpark binary64 fold and RNN permute preserve exact shapes and values" {
    const gpa = std.testing.allocator;
    const u = try gpa.alloc(u16, 2 * hidden);
    defer gpa.free(u);
    const w = try gpa.alloc(u16, hidden * rank);
    defer gpa.free(w);
    const b = try gpa.alloc(u16, hidden);
    defer gpa.free(b);
    @memset(u, 0);
    @memset(w, 0);
    @memset(b, 0);
    u[hidden + 3] = bf.bits(1);
    w[3 * rank + 5] = bf.bits(2);
    b[3] = bf.bits(3);
    var phi: [2 * rank]u16 = undefined;
    var beta: [2]u16 = undefined;
    try fold(gpa, u, w, b, &phi, &beta);
    try std.testing.expectEqual(bf.bits(2), phi[5 * 2 + 1]);
    try std.testing.expectEqual(@as(u16, 0), phi[5 * 2]);
    try std.testing.expectEqual(bf.bits(3), beta[1]);
    try std.testing.expectError(error.DSparkFoldShape, fold(gpa, &.{}, w, b, &phi, &beta));

    const cols = 2 * rank + 2 * hidden;
    const src = try gpa.alloc(u16, 3 * rank * cols);
    defer gpa.free(src);
    @memset(src, 0);
    src[5 * cols + 7] = 0x3c00;
    src[9 * cols + 2 * rank + 13] = 0x4000;
    const rec = try gpa.alloc(u16, 2 * rank * 3 * rank);
    defer gpa.free(rec);
    const kappa = try gpa.alloc(u16, 2 * hidden * 3 * rank);
    defer gpa.free(kappa);
    packRnn(src, rec, kappa);
    try std.testing.expectEqual(@as(u16, 0x3c00), rec[7 * 3 * rank + 5]);
    try std.testing.expectEqual(@as(u16, 0x4000), kappa[13 * 3 * rank + 9]);
}
