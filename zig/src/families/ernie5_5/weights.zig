//! ERNIE 5.5's weights on one GPU: each layer packed on the host (pack.zig), then uploaded as lane weights.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const folder = @import("load.zig");
const pack = @import("pack.zig");
const plan = @import("plan.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Weight = cuda.qmmf.Weight;
const fp8 = cuda.fp8;

pub const Hca = struct {
    q_down: Weight,
    kv: Weight,
    q_up: Weight,
    wa: []Weight, // linear_o_group_proj, a group's rows each
    gate: Weight,
    wb: [2]Weight, // o_proj's inputs of the first half of the groups, then the second
    q_up_ranks: [2]Weight, // at world 2, a rank's rows of q_up and of the gate, K sliced as the whole's
    gate_ranks: [2]Weight,
    ckv: Weight, // the compressor's wkv then wgate, bf16
    q_norm: u64, // fp32 [q_lora], as kv_norm
    kv_norm: u64,
    c_norm: u64, // bf16 as stored, as the rest
    ape: u64,
    sinks: u64,
    u: u64,
    v: u64,
};

pub const Dsa = struct {
    q_a: Weight,
    kv_a: Weight,
    q_b: Weight,
    gate: Weight,
    ix_q: Weight,
    wo: [2]Weight, // o_proj's inputs of the first half of the heads, then the second
    q_b_ranks: [2]Weight, // at world 2, a rank's rows of q_b and of the gate, K sliced as the whole's
    gate_ranks: [2]Weight,
    ix_k: Weight, // bf16, as ix_w
    ix_w: Weight,
    q_norm: u64, // fp32, as kv_norm and sinks
    kv_norm: u64,
    sinks: u64,
    k_w: u64, // bf16 as stored, as k_b, u and v
    k_b: u64,
    u: u64,
    v: u64,
    wk: u64, // kv_b in bf16 by head: [heads][nope][kv_lora], then [heads][value][kv_lora]
    wv: u64,
};

pub const Dense = struct {
    gate: Weight,
    up: Weight,
    down: [2]Weight,
    gate_ranks: [2]Weight, // at world 2, a rank's half of the columns: its rows of gate and up, K sliced as the whole's
    up_ranks: [2]Weight,
};

pub const Moe = struct {
    router: Weight, // both routers' rows, bf16, fp32 logits out
    bias: u64, // fp32 [experts]
    rscale: u64,
    fc1: Weight,
    fc2: Weight,
    latent_norm: u64, // fp32 [latent]
    s_gate: Weight,
    s_up: Weight,
    s_down: [2]Weight,
    s_gate_ranks: [2]Weight, // at world 2, a rank's half of the shared expert's columns, K sliced as the whole's
    s_up_ranks: [2]Weight,
    experts: [4]u64, // MXFP4 as stored: w1 and w3 codes interleaved by expert, their scales, then w2's codes and scales
    held: usize = 0, // the first expert the bank holds (a rank of two holds its half)
    tfq6: ?cuda.tfq6.MoeLayer = null, // the folder's moe_L{NN}.tffp6 when it has one: then no MXFP4 experts

    /// The TFQ v6 experts [first, first + count): the layer's metas from first on, ids 0 .. count - 1.
    pub fn tfq6Part(m: Moe, first: usize, count: usize) ?cuda.tfq6.MoeLayer {
        var v = m.tfq6 orelse return null;
        v.metas += (first - m.held) * @sizeOf(cuda.tfq6_format.ExpertMeta);
        v.experts = @intCast(count);
        return v;
    }

    /// The routed experts [first, first + count) as the MXFP4 kernels' layer: pointers at them, ids 0 .. count - 1.
    pub fn view(m: Moe, c: *const folder.config.Config, first: usize, count: usize) cuda.experts.Layer {
        const mx = cuda.experts.Mxfp4Experts;
        const e = c.moe;
        const at = first - m.held;
        return .{
            .format = .mxfp4,
            .up = m.experts[0] + mx.codeBytes(2 * at, e.inter, e.latent),
            .up_scale = m.experts[1] + mx.scaleBytes(2 * at, e.inter, e.latent),
            .down = m.experts[2] + mx.codeBytes(at, e.latent, e.inter),
            .down_scale = m.experts[3] + mx.scaleBytes(at, e.latent, e.inter),
            .width = e.inter,
            .dims = e.latent,
            .experts = count,
            .situ = .{ @floatCast(c.situ_beta), @floatCast(c.situ_linear_beta) },
        };
    }
};

pub const Ffn = union(plan.Ffn) { dense: Dense, moe: Moe };

/// A side's hyper connection: mapping [mixes][streams x hidden] and its 3 alphas fp32, the bias, the side's bf16 norm.
pub const Hyper = struct { fnw: u64, fnb: u64 = 0, scale: u64, base: u64, norm: u64 };

pub const Layer = struct {
    attention: union(plan.Attention) { hca: Hca, dsa: Dsa },
    ffn: Ffn,
    hyper: [2]Hyper, // the attention side's, then the feed-forward's
};

/// The bundled DSpark draft: its layers (HCA attention without a compressor, MoE) and its ends (pack.DraftEnds).
pub const Draft = struct {
    layers: []Layer,
    proj: Weight, // feature_projection [hidden][taps x hidden]
    proj_norm: u64, // fp32 [hidden], as norm
    norm: u64,
    fold_fnw: u64, // its hc_head_fn as [streams][streams x hidden], fp32
    fold_base: u64,
    fold_scale: f32,
    w1: u64, // markov_w1 as [vocab][rank] bf16: a token's row
    w2: Weight, // markov_w2 [vocab][rank], bf16 in the lane's layout
    confidence: u64, // bf16 [hidden + rank]; 0: none
};

/// The draft's Markov head alone: the other rank's half of a block's picks at two ranks (draft_halves.zig).
pub const Markov = struct { w1: u64, w2: Weight };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: folder.config.Config,
    layers: []Layer = &.{},
    embed: u64 = 0, // bf16 [vocab, hidden] as stored: rows gathered by id
    head: Weight = undefined, // lm_head [vocab, hidden] in the lane's bf16 layout, fp32 logits out
    norm: u64 = 0, // fp32 [hidden]
    ranges: [4]u16 = @splat(0), // MultiMax's pieces, bf16: multimax.Coeffs.fromBf16
    ts: [4]u16 = @splat(0),
    fold_fnw: u64 = 0, // hc_head_fn as [streams][streams x hidden], fp32
    fold_base: u64 = 0,
    fold_scale: f32 = 0,
    draft: ?Draft = null, // loadDraft
    half: ?u1 = null, // a rank of two's routed experts only (loadHalf); none: every expert
    buffers: std.ArrayList(DeviceBuffer) = .empty,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        for (w.layers) |l| if (l.attention == .hca) w.gpa.free(l.attention.hca.wa);
        w.gpa.free(w.layers);
        if (w.draft) |x| {
            for (x.layers) |l| if (l.attention == .hca) w.gpa.free(l.attention.hca.wa);
            w.gpa.free(x.layers);
        }
        w.* = undefined;
    }

    /// The bundled draft from the folder at `dir`: its layers as the target's (pack.at numbers them after), its ends.
    pub fn loadDraft(w: *Weights, io: std.Io, d: *const cuda.Driver, dir: []const u8) !void {
        if (w.draft != null) return error.DraftLoaded;
        var f = try folder.open(w.gpa, io, dir);
        defer f.close();
        const c = &w.config;
        const n: usize = plan.build(c).draft_layers;
        if (n == 0) return error.NoDraftHead;
        const layers = try w.gpa.alloc(Layer, n);
        var made: usize = 0;
        errdefer {
            for (layers[0..made]) |l| w.gpa.free(l.attention.hca.wa);
            w.gpa.free(layers);
        }
        for (layers, 0..) |*out, j| {
            var arena: std.heap.ArenaAllocator = .init(w.gpa);
            defer arena.deinit();
            const a = arena.allocator();
            const i = c.layers + j;
            out.attention = .{ .hca = try w.hca(d, try pack.hca(a, &f.ck, c, i)) };
            made += 1;
            // the draft runs unsplit: every expert
            out.ffn = .{ .moe = try w.moe(io, d, dir, &f.ck, c, i, try pack.moe(a, &f.ck, c, i), null) };
            out.hyper = .{ try w.hyper(d, try pack.hyper(a, &f.ck, c, i, .attention)), try w.hyper(d, try pack.hyper(a, &f.ck, c, i, .mlp)) };
        }
        var arena: std.heap.ArenaAllocator = .init(w.gpa);
        defer arena.deinit();
        const e = try pack.draftEnds(arena.allocator(), &f.ck, c);
        w.draft = .{
            .layers = layers,
            .proj = try w.lane(d, e.proj),
            .proj_norm = try w.upload(d, std.mem.sliceAsBytes(e.proj_norm)),
            .norm = try w.upload(d, std.mem.sliceAsBytes(e.norm)),
            .fold_fnw = try w.upload(d, std.mem.sliceAsBytes(e.fold_fnw)),
            .fold_base = try w.upload(d, e.fold_base),
            .fold_scale = e.fold_scale,
            .w1 = try w.upload(d, std.mem.sliceAsBytes(e.w1)),
            .w2 = try w.bf16(d, e.w2, c.vocab, c.dspark.rank),
            .confidence = if (e.confidence.len == 0) 0 else try w.upload(d, e.confidence),
        };
    }

    /// The bundled draft's markov_w1 and markov_w2 from `dir`, nothing else of it.
    pub fn loadMarkov(w: *Weights, io: std.Io, d: *const cuda.Driver, dir: []const u8) !Markov {
        var f = try folder.open(w.gpa, io, dir);
        defer f.close();
        var arena: std.heap.ArenaAllocator = .init(w.gpa);
        defer arena.deinit();
        const e = try pack.draftEnds(arena.allocator(), &f.ck, &w.config);
        return .{ .w1 = try w.upload(d, std.mem.sliceAsBytes(e.w1)), .w2 = try w.bf16(d, e.w2, w.config.vocab, w.config.dspark.rank) };
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(d, bytes);
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        return b.ptr;
    }

    /// Two ranks' row slices, each on `whole`'s K slices: a rank's sums then match the whole's for its rows.
    fn rankLanes(w: *Weights, d: *const cuda.Driver, r: [2]pack.Fp8, whole: Weight) ![2]Weight {
        var out: [2]Weight = undefined;
        for (&out, r) |*o, x| o.* = try cuda.qmmf.pinned(try w.lane(d, x), cuda.qmmf.slices(whole));
        return out;
    }

    fn lane(w: *Weights, d: *const cuda.Driver, p: pack.Fp8) !Weight {
        return fp8.weight(try w.upload(d, p.codes), try w.upload(d, std.mem.sliceAsBytes(p.tiles)), p.n, p.k);
    }

    /// A bf16 matrix [n, k] already in the lane's bf16 layout.
    fn bf16(w: *Weights, d: *const cuda.Driver, codes: []const u16, n: usize, k: usize) !Weight {
        return .{ .mode = .bf16, .codes = try w.upload(d, std.mem.sliceAsBytes(codes)), .scales = 0, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(fp8.padded(n)) };
    }

    fn hca(w: *Weights, d: *const cuda.Driver, h: pack.Hca) !Hca {
        const q_up = try w.lane(d, h.q_up);
        const gate = try w.lane(d, h.gate);
        const wa = try w.gpa.alloc(Weight, h.wa.len);
        errdefer w.gpa.free(wa);
        for (wa, h.wa) |*o, g| o.* = try w.lane(d, g);
        const c = w.config.hca;
        return .{
            .q_down = try w.lane(d, h.q_down),
            .kv = try w.lane(d, h.kv),
            .q_up = q_up,
            .wa = wa,
            .gate = gate,
            .q_up_ranks = try w.rankLanes(d, h.q_up_ranks, q_up),
            .gate_ranks = try w.rankLanes(d, h.gate_ranks, gate),
            .wb = .{ try w.lane(d, h.wb[0]), try w.lane(d, h.wb[1]) },
            // a draft layer has no compressor: no ckv, c_norm or ape
            .ckv = if (h.ckv.len == 0) .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 0, .k = 0, .npad = 0 } else try w.bf16(d, h.ckv, 2 * @as(usize, c.head_dim), w.config.hidden),
            .q_norm = try w.upload(d, std.mem.sliceAsBytes(h.q_norm)),
            .kv_norm = try w.upload(d, std.mem.sliceAsBytes(h.kv_norm)),
            .c_norm = if (h.c_norm.len == 0) 0 else try w.upload(d, h.c_norm),
            .ape = if (h.ape.len == 0) 0 else try w.upload(d, h.ape),
            .sinks = try w.upload(d, h.sinks),
            .u = try w.upload(d, h.u),
            .v = try w.upload(d, h.v),
        };
    }

    fn dsa(w: *Weights, d: *const cuda.Driver, x: pack.Dsa) !Dsa {
        const q_b = try w.lane(d, x.q_b);
        const gate = try w.lane(d, x.gate);
        const ix = w.config.index;
        return .{
            .q_a = try w.lane(d, x.q_a),
            .kv_a = try w.lane(d, x.kv_a),
            .q_b = q_b,
            .gate = gate,
            .q_b_ranks = try w.rankLanes(d, x.q_b_ranks, q_b),
            .gate_ranks = try w.rankLanes(d, x.gate_ranks, gate),
            .ix_q = try w.lane(d, x.ix_q),
            .wo = .{ try w.lane(d, x.wo[0]), try w.lane(d, x.wo[1]) },
            .ix_k = try w.bf16(d, x.ix_k, ix.dim, w.config.hidden),
            .ix_w = try w.bf16(d, x.ix_w, ix.heads, w.config.hidden),
            .q_norm = try w.upload(d, std.mem.sliceAsBytes(x.q_norm)),
            .kv_norm = try w.upload(d, std.mem.sliceAsBytes(x.kv_norm)),
            .sinks = try w.upload(d, std.mem.sliceAsBytes(x.sinks)),
            .k_w = try w.upload(d, x.k_w),
            .k_b = try w.upload(d, x.k_b),
            .u = try w.upload(d, x.u),
            .v = try w.upload(d, x.v),
            .wk = try w.upload(d, std.mem.sliceAsBytes(x.wk)),
            .wv = try w.upload(d, std.mem.sliceAsBytes(x.wv)),
        };
    }

    fn hyper(w: *Weights, d: *const cuda.Driver, h: pack.Hyper) !Hyper {
        const fnb: u64 = if (h.fnb.len == 0) 0 else try w.upload(d, std.mem.sliceAsBytes(h.fnb));
        return .{ .fnw = try w.upload(d, std.mem.sliceAsBytes(h.fnw)), .fnb = fnb, .scale = try w.upload(d, std.mem.sliceAsBytes(&h.scale)), .base = try w.upload(d, h.base), .norm = try w.upload(d, h.norm) };
    }

    fn dense(w: *Weights, d: *const cuda.Driver, x: pack.Dense) !Dense {
        const gate = try w.lane(d, x.gate);
        const up = try w.lane(d, x.up);
        return .{ .gate = gate, .up = up, .down = .{ try w.lane(d, x.down[0]), try w.lane(d, x.down[1]) }, .gate_ranks = try w.rankLanes(d, x.gate_ranks, gate), .up_ranks = try w.rankLanes(d, x.up_ranks, up) };
    }

    /// A layer's TFQ v6 experts [held, held + count) from `dir`'s moe_L{NN}.tffp6, their buffers owned with the rest.
    fn tfq6(w: *Weights, io: std.Io, d: *const cuda.Driver, dir: []const u8, c: *const folder.config.Config, layer: usize, held: usize, count: usize) !cuda.tfq6.MoeLayer {
        const m = c.moe;
        var o = try cuda.tfq6.uploadMoeLayerSlice(w.gpa, io, d, dir, layer, @intCast(m.experts), @intCast(m.latent), @intCast(m.inter), @intCast(held), @intCast(count));
        w.buffers.ensureUnusedCapacity(w.gpa, 4) catch |e| {
            o.deinit();
            return e;
        };
        for ([_]?DeviceBuffer{ o.words, o.scales, o.su_sv, o.metas }) |b| if (b) |x| w.buffers.appendAssumeCapacity(x);
        return o.layer;
    }

    /// An MoE layer's feed-forward, its routed experts (a rank's half or all) from the folder's map or TFQ v6's.
    fn moe(w: *Weights, io: std.Io, d: *const cuda.Driver, dir: []const u8, ck: *core.checkpoint.Checkpoint, c: *const folder.config.Config, layer: usize, x: pack.Moe, half: ?u1) !Moe {
        const m = c.moe;
        const count: usize = if (half == null) m.experts else m.experts / 2;
        const held: usize = if (half) |r| r * count else 0;
        const tfq: ?cuda.tfq6.MoeLayer = if (cuda.tfq6.hasMoeLayer(w.gpa, io, dir, layer)) try w.tfq6(io, d, dir, c, layer, held, count) else null;
        var bank: [4]DeviceBuffer = @splat(.{ .d = d, .ptr = 0, .len = 0, .borrowed = true });
        if (tfq == null) try w.mxfp4(d, ck, c, layer, &bank, held, count);
        const s_gate = try w.lane(d, x.s_gate);
        const s_up = try w.lane(d, x.s_up);
        return .{
            .router = try w.bf16(d, x.router, 2 * @as(usize, m.experts), c.hidden),
            .bias = try w.upload(d, x.bias),
            .rscale = try w.upload(d, x.rscale),
            .fc1 = try w.lane(d, x.fc1),
            .fc2 = try w.lane(d, x.fc2),
            .latent_norm = try w.upload(d, std.mem.sliceAsBytes(x.latent_norm)),
            .s_gate = s_gate,
            .s_up = s_up,
            .s_down = .{ try w.lane(d, x.s_down[0]), try w.lane(d, x.s_down[1]) },
            .s_gate_ranks = try w.rankLanes(d, x.s_gate_ranks, s_gate),
            .s_up_ranks = try w.rankLanes(d, x.s_up_ranks, s_up),
            .experts = .{ bank[0].ptr, bank[1].ptr, bank[2].ptr, bank[3].ptr },
            .held = held,
            .tfq6 = tfq,
        };
    }

    /// The release's MXFP4 experts [held, held + count) copied from the folder's map matrix by matrix into `bank`.
    fn mxfp4(w: *Weights, d: *const cuda.Driver, ck: *core.checkpoint.Checkpoint, c: *const folder.config.Config, layer: usize, bank: *[4]DeviceBuffer, held: usize, count: usize) !void {
        const m = c.moe;
        const mx = cuda.experts.Mxfp4Experts;
        for (bank, [4]usize{ mx.codeBytes(2 * count, m.inter, m.latent), mx.scaleBytes(2 * count, m.inter, m.latent), mx.codeBytes(count, m.latent, m.inter), mx.scaleBytes(count, m.latent, m.inter) }) |*b, n| {
            b.* = try DeviceBuffer.alloc(d, n);
            errdefer b.free();
            try w.buffers.append(w.gpa, b.*);
        }
        for (0..count) |e| for ([3]pack.Mat{ .w1, .w3, .w2 }, [3]usize{ 2 * e, 2 * e + 1, e }, [3]usize{ 0, 0, 2 }) |mat, at, bi| {
            const s = try pack.expert(ck, c, layer, held + e, mat);
            try mx.checkScales(s.scales);
            try bank[bi].upload(at * s.codes.len, s.codes);
            try bank[bi + 1].upload(at * s.scales.len, s.scales);
        };
    }

    /// The device bytes uploaded so far.
    pub fn uploaded(w: *const Weights) u64 {
        var n: u64 = 0;
        for (w.buffers.items) |b| n += b.len;
        return n;
    }

    /// The MoE layers whose routed experts are TFQ v6's.
    pub fn tfq6Layers(w: *const Weights) usize {
        var n: usize = 0;
        for (w.layers) |l| n += @intFromBool(l.ffn == .moe and l.ffn.moe.tfq6 != null);
        return n;
    }

    /// The TFQ v6 layers whose shard names the A8 route.
    pub fn tfq6A8(w: *const Weights) usize {
        var n: usize = 0;
        for (w.layers) |l| n += @intFromBool(l.ffn == .moe and l.ffn.moe.tfq6 != null and l.ffn.moe.tfq6.?.prefers_a8);
        return n;
    }
};

/// The model folder at `dir` checked against the weight map, then layer by layer; `layers` caps them (tests).
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, layers: ?usize) !Weights {
    return loadWith(gpa, io, d, dir, layers, null);
}

/// As load, every routed expert but rank r's half of each MoE layer left on disk: a rank of two's weights.
pub fn loadHalf(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, layers: ?usize, r: u1) !Weights {
    return loadWith(gpa, io, d, dir, layers, r);
}

fn loadWith(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, layers: ?usize, half: ?u1) !Weights {
    var f = try folder.open(gpa, io, dir);
    defer f.close();
    const c = f.config;
    const p = plan.build(&c);
    var w: Weights = .{ .gpa = gpa, .config = c, .half = half };
    errdefer w.deinit();
    const count = @min(layers orelse c.layers, c.layers);
    w.layers = try gpa.alloc(Layer, count);
    for (w.layers) |*l| l.attention = .{ .dsa = undefined }; // deinit frees an HCA layer's groups alone
    for (w.layers, p.layers[0..count], 0..) |*out, kind, i| {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        out.* = .{
            .attention = switch (kind.attention) {
                .hca => .{ .hca = try w.hca(d, try pack.hca(a, &f.ck, &c, i)) },
                .dsa => .{ .dsa = try w.dsa(d, try pack.dsa(a, &f.ck, &c, i)) },
            },
            .ffn = undefined,
            .hyper = undefined,
        };
        out.ffn = switch (kind.ffn) {
            .dense => .{ .dense = try w.dense(d, try pack.dense(a, &f.ck, &c, i)) },
            .moe => .{ .moe = try w.moe(io, d, dir, &f.ck, &c, i, try pack.moe(a, &f.ck, &c, i), half) },
        };
        out.hyper = .{ try w.hyper(d, try pack.hyper(a, &f.ck, &c, i, .attention)), try w.hyper(d, try pack.hyper(a, &f.ck, &c, i, .mlp)) };
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const e = try pack.ends(arena.allocator(), &f.ck, &c);
    w.embed = try w.upload(d, e.embed);
    // cc-defer: lm_head is copied and packed whole on the host (1.6 GB at the release's vocab); stream it if load bites
    const rows = try arena.allocator().alloc(u16, e.head.len / 2);
    @memcpy(std.mem.sliceAsBytes(rows), e.head);
    const lane_head = try arena.allocator().alloc(u16, fp8.padded(c.vocab) * c.hidden);
    cuda.qmmf.packBf16(lane_head, rows, c.vocab, c.hidden);
    w.head = try w.bf16(d, lane_head, c.vocab, c.hidden);
    w.norm = try w.upload(d, std.mem.sliceAsBytes(e.norm));
    w.ranges = e.ranges;
    w.ts = e.ts;
    w.fold_fnw = try w.upload(d, std.mem.sliceAsBytes(e.fold_fnw));
    w.fold_base = try w.upload(d, e.fold_base);
    w.fold_scale = e.fold_scale;
    return w;
}
