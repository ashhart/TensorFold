//! NemoChonk's EXL3 weights on one HIP device: wide residual, mixers, norms, FFNs, two-tier experts, the head.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config = @import("../config.zig");
const embed = @import("embed.zig");

const quant = core.quant;
const Tensor = core.checkpoint.Tensor;
const Allocator = std.mem.Allocator;
pub const Projection = quant.Projection;
pub const streams = hip.launches.nemochonk.streams;

/// A wide residual connection's scalars as the kernels take them: read alpha, write gamma and w.
pub const Connection = struct { alpha: [streams]f32, gamma: [streams]f32, w: [streams]f32 };

/// A host tier's words as the host maps them, and each model id's slot (-1 elsewhere): what staging copies.
pub const HostWords = struct { w1: []const u8, w2: []const u8, slots: []const i32 };

/// One tier of a layer's routed experts: a stack of w1 and w2, and each model id's slot in it (int32, -1 elsewhere).
pub const Tier = struct { w1: Projection, w2: Projection, remap: u64, count: usize, host: ?HostWords = null };

pub const Moe = struct {
    reader: [streams]f32,
    pre_norm: u64,
    gate: Projection,
    bias: u64,
    down: Projection,
    latent_norm: u64,
    up: Projection,
    shared_w1: Projection,
    shared_w2: Projection,
    vram: ?Tier,
    host: ?Tier,
};

pub const Dense = struct { w1: Projection, w2: Projection };
pub const Ffn = union(enum) { none, dense: Dense, moe: Moe };

/// A Gated DeltaProduct mixer: EXL3 q, k, v, gate z and o; dense fp16 decay and beta; fp32 conv taps and scalars.
pub const Gdp = struct {
    q: Projection,
    k: Projection,
    v: Projection,
    z: Projection,
    decay: Projection,
    beta: Projection,
    conv: u64,
    a_log: u64,
    dt_bias: u64,
    o_norm: u64,
    o: Projection,
};

/// A sparse MQA mixer: EXL3 q, k, v and o; the lightning indexer's dense fp16 products and fp32 LayerNorms.
pub const Dsa = struct {
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    q_norm_w: u64,
    q_norm_b: u64,
    wq: Projection,
    wk: Projection,
    k_norm_w: u64,
    k_norm_b: u64,
    weights: Projection,
};

pub const Mixer = union(enum) { gdp: Gdp, dsa: Dsa };

pub const Layer = struct {
    attention: Connection,
    attention_norm: u64,
    mixer: Mixer,
    /// The mixer's index among its kind's layers: its state slot.
    slot: u32,
    ffn_connection: Connection,
    ffn_norm: u64,
    ffn: Ffn,
};

/// The token embedding as the checkpoint maps it: row codec words, fp16 signs, bits a weight.
pub const Embedding = struct { trellis: []const u8, words: usize, signs: []f16, k: u8 };

/// The VRAM a prompt's chosen host experts are copied to, and the host lists one copy reads.
pub const Stage = struct {
    buf: hip.memory.DeviceBuffer,
    /// A prompt's routed picks (at most `prompt_rows * top_k`), and the host slots already copied.
    ids: []i32,
    seen: []bool,

    fn free(st: *Stage, gpa: Allocator) void {
        st.buf.free();
        gpa.free(st.ids);
        gpa.free(st.seen);
    }
};

pub const Weights = struct {
    gpa: Allocator,
    buffers: std.ArrayList(hip.memory.DeviceBuffer) = .empty,
    hosts: std.ArrayList(hip.memory.HostBuffer) = .empty,
    layers: []Layer = &.{},
    readout: [streams]f32 = @splat(0),
    norm: u64 = 0,
    head: Projection = undefined,
    embedding: Embedding = .{ .trellis = &.{}, .words = 0, .signs = &.{}, .k = 0 },
    /// The host tiers' slot tables, and where a prompt's chosen host experts are copied (null: none).
    slots: std.ArrayList([]i32) = .empty,
    staging: ?Stage = null,

    pub fn deinit(w: *Weights) void {
        if (w.staging) |*b| b.free(w.gpa);
        for (w.slots.items) |x| w.gpa.free(x);
        w.slots.deinit(w.gpa);
        for (w.buffers.items) |*b| b.free();
        for (w.hosts.items) |*h| h.free();
        w.buffers.deinit(w.gpa);
        w.hosts.deinit(w.gpa);
        w.gpa.free(w.layers);
        if (w.embedding.signs.len > 0) w.gpa.free(w.embedding.signs);
        w.* = undefined;
    }
};

fn flat(bytes: []const u8) Tensor {
    var shape: [core.safetensors.max_rank]usize = @splat(1);
    shape[0] = bytes.len;
    return .{ .dtype = .u8, .rank = 1, .shape = shape, .bytes = bytes };
}

fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

const Loader = struct {
    a: Allocator,
    ck: *core.checkpoint.Checkpoint,
    up: hip.Upload,
    w: *Weights,
    r: *const hip.Runtime,

    fn name(l: *const Loader, comptime f: []const u8, args: anytype) ![]const u8 {
        return std.fmt.allocPrint(l.a, f, args);
    }

    fn put(l: *const Loader, t: Tensor) !u64 {
        return (try l.up.uploader().tensor(t)).ptr;
    }

    fn floats(l: *const Loader, n: []const u8) ![]f32 {
        const t = try quant.convert.float32(l.a, try l.ck.get(n));
        const v = try l.a.alloc(f32, t.bytes.len / 4);
        @memcpy(std.mem.sliceAsBytes(v), t.bytes);
        return v;
    }

    /// A norm's weight on the device as fp32, as tf_rms takes it.
    fn vector(l: *const Loader, n: []const u8) !u64 {
        return l.put(flat(std.mem.sliceAsBytes(try l.floats(n))));
    }

    fn three(l: *const Loader, n: []const u8) ![streams]f32 {
        const v = try l.floats(n);
        if (v.len != streams) return error.UnexpectedNemochonkTensor;
        return v[0..streams].*;
    }

    fn reader(l: *const Loader, stem: []const u8) ![streams]f32 {
        var alpha = try l.three(try l.name("{s}.read_logit", .{stem}));
        for (&alpha) |*x| x.* = sigmoid(x.*);
        return alpha;
    }

    fn connection(l: *const Loader, stem: []const u8, max_forget: f32) !Connection {
        var c: Connection = .{ .alpha = try l.reader(try l.name("{s}.reader", .{stem})), .gamma = undefined, .w = undefined };
        const keep = try l.three(try l.name("{s}.writer.retention_logit", .{stem}));
        const write = try l.three(try l.name("{s}.writer.write_logit", .{stem}));
        for (0..streams) |i| {
            c.gamma[i] = 1 - max_forget * sigmoid(-keep[i]);
            c.w[i] = 2 * sigmoid(write[i]);
        }
        return c;
    }

    /// One mul1 trellis matrix `stem`, its words, suh and svh as stored.
    fn stored(l: *const Loader, stem: []const u8) !struct { tr: Tensor, suh: Tensor, svh: Tensor, halves: u8, k: usize, n: usize } {
        const marker = try l.ck.get(try l.name("{s}.mul1", .{stem}));
        if (marker.bytes.len != 4 or std.mem.readInt(u32, marker.bytes[0..4], .little) != core.exl3_format.Mul1Mul) return error.UnsupportedExl3Codebook;
        const tr = try l.ck.get(try l.name("{s}.trellis", .{stem}));
        if (tr.dtype != .i16 or tr.rank != 3) return error.UnexpectedNemochonkTensor;
        const halves = quant.exl3.halvesOf(tr.shape[2]) orelse return error.UnsupportedExl3Width;
        if (hip.launches.exl3.widthIndex(halves) == null) return error.UnsupportedExl3Width;
        const k = tr.shape[0] * 16;
        const n = tr.shape[1] * 16;
        const suh = try l.ck.get(try l.name("{s}.suh", .{stem}));
        const svh = try l.ck.get(try l.name("{s}.svh", .{stem}));
        if (suh.numel() != k or svh.numel() != n) return error.UnexpectedNemochonkTensor;
        return .{ .tr = tr, .suh = suh, .svh = svh, .halves = halves, .k = k, .n = n };
    }

    fn exl3(l: *const Loader, stem: []const u8) !Projection {
        const m = try l.stored(stem);
        return .{ .n = @intCast(m.n), .k = @intCast(m.k), .exl3 = .{
            .trellis = try l.put(m.tr),
            .suh = try l.put(m.suh),
            .svh = try l.put(m.svh),
            .halves = m.halves,
        } };
    }

    /// Experts `ids` of a layer's `which` as one stack, words in VRAM or in mapped host memory; suh and svh in VRAM.
    fn stack(l: *const Loader, base: []const u8, which: []const u8, ids: []const u32, host: bool) !Projection {
        const first = try l.stored(try l.name("{s}.ffn.experts.{d}.{s}", .{ base, ids[0], which }));
        const tw = first.tr.bytes.len;
        const suh = try l.a.alloc(u8, ids.len * first.k * 2);
        const svh = try l.a.alloc(u8, ids.len * first.n * 2);
        var words: []u8 = undefined;
        var at: u64 = 0;
        if (host) {
            var h = try hip.memory.HostBuffer.allocMapped(l.r, ids.len * tw);
            errdefer h.free();
            words = h.bytes;
            at = try h.device();
            try l.w.hosts.append(l.w.gpa, h);
        } else words = try l.a.alloc(u8, ids.len * tw);
        for (ids, 0..) |e, i| {
            const m = if (i == 0) first else try l.stored(try l.name("{s}.ffn.experts.{d}.{s}", .{ base, e, which }));
            if (m.halves != first.halves or m.k != first.k or m.n != first.n) return error.UnevenExl3Experts;
            @memcpy(words[i * tw ..][0..tw], m.tr.bytes);
            @memcpy(suh[i * first.k * 2 ..][0 .. first.k * 2], m.suh.bytes);
            @memcpy(svh[i * first.n * 2 ..][0 .. first.n * 2], m.svh.bytes);
        }
        if (!host) at = try l.put(flat(words));
        return .{ .n = @intCast(first.n), .k = @intCast(first.k), .exl3 = .{
            .trellis = at,
            .suh = try l.put(flat(suh)),
            .svh = try l.put(flat(svh)),
            .halves = first.halves,
            .experts = @intCast(ids.len),
        } };
    }

    /// A dense fp16 [n, k] matrix as a projection.
    fn dense(l: *const Loader, n: []const u8) !Projection {
        const t = try l.ck.get(n);
        if (t.dtype != .f16 or t.rank != 2) return error.UnexpectedNemochonkTensor;
        return .{ .n = @intCast(t.shape[0]), .k = @intCast(t.shape[1]), .handle = .{ .dense = .{ .weight = try l.put(t), .dtype = .f16 } } };
    }

    fn gdp(l: *const Loader, m: []const u8, c: *const config.Config) !Gdp {
        const conv = try l.ck.get(try l.name("{s}.conv1d.weight", .{m}));
        const channels = c.gdpQDim() + c.gdpKDim() + c.gdpVDim();
        if (conv.numel() != channels * c.gdp_conv) return error.UnexpectedNemochonkTensor;
        return .{
            .q = try l.exl3(try l.name("{s}.q_proj", .{m})),
            .k = try l.exl3(try l.name("{s}.k_proj", .{m})),
            .v = try l.exl3(try l.name("{s}.v_proj", .{m})),
            .z = try l.exl3(try l.name("{s}.o_gate_proj", .{m})),
            .decay = try l.dense(try l.name("{s}.decay_proj.weight", .{m})),
            .beta = try l.dense(try l.name("{s}.beta_proj.weight", .{m})),
            .conv = try l.vector(try l.name("{s}.conv1d.weight", .{m})),
            .a_log = try l.vector(try l.name("{s}.A_log", .{m})),
            .dt_bias = try l.vector(try l.name("{s}.dt_bias", .{m})),
            .o_norm = try l.vector(try l.name("{s}.o_norm.weight", .{m})),
            .o = try l.exl3(try l.name("{s}.o_proj", .{m})),
        };
    }

    fn dsa(l: *const Loader, m: []const u8) !Dsa {
        return .{
            .q = try l.exl3(try l.name("{s}.q_proj", .{m})),
            .k = try l.exl3(try l.name("{s}.k_proj", .{m})),
            .v = try l.exl3(try l.name("{s}.v_proj", .{m})),
            .o = try l.exl3(try l.name("{s}.o_proj", .{m})),
            .q_norm_w = try l.vector(try l.name("{s}.indexer_q_input_norm.weight", .{m})),
            .q_norm_b = try l.vector(try l.name("{s}.indexer_q_input_norm.bias", .{m})),
            .wq = try l.dense(try l.name("{s}.indexer_wq_b.weight", .{m})),
            .wk = try l.dense(try l.name("{s}.indexer_wk.weight", .{m})),
            .k_norm_w = try l.vector(try l.name("{s}.indexer_k_norm.weight", .{m})),
            .k_norm_b = try l.vector(try l.name("{s}.indexer_k_norm.bias", .{m})),
            .weights = try l.dense(try l.name("{s}.indexer_weights_proj.weight", .{m})),
        };
    }

    fn tier(l: *const Loader, base: []const u8, ids: []const u32, experts: usize, host: bool) !Tier {
        const remap = try l.a.alloc(i32, experts);
        @memset(remap, -1);
        for (ids, 0..) |e, i| remap[e] = @intCast(i);
        var t: Tier = .{
            .w1 = try l.stack(base, "w1", ids, host),
            .w2 = try l.stack(base, "w2", ids, host),
            .remap = try l.put(flat(std.mem.sliceAsBytes(remap))),
            .count = ids.len,
        };
        if (host) {
            const slots = try l.w.gpa.dupe(i32, remap);
            l.w.slots.append(l.w.gpa, slots) catch |err| {
                l.w.gpa.free(slots);
                return err;
            };
            const h = l.w.hosts.items;
            t.host = .{ .w1 = h[h.len - 2].bytes, .w2 = h[h.len - 1].bytes, .slots = slots };
        }
        return t;
    }

    fn moe(l: *const Loader, base: []const u8, c: *const config.Config, resident: usize, rank: ?[]const u8) !Moe {
        const gate = try l.ck.get(try l.name("{s}.ffn.gate.weight", .{base}));
        if (gate.dtype != .f16 or gate.rank != 2 or gate.shape[0] != c.experts or gate.shape[1] != c.hidden) return error.UnexpectedNemochonkTensor;
        const keep = @min(resident, c.experts);
        // the first `keep` of the rank stay on the device
        const ids = try l.a.alloc(u32, c.experts);
        for (ids, 0..) |*e, i| e.* = if (rank) |r| std.mem.readInt(u16, r[i * 2 ..][0..2], .little) else @intCast(i);
        return .{
            .reader = try l.reader(try l.name("{s}.ffn.shortcut_moe_reader", .{base})),
            .pre_norm = try l.vector(try l.name("{s}.ffn.shortcut_moe_pre_norm.weight", .{base})),
            .gate = try l.dense(try l.name("{s}.ffn.gate.weight", .{base})),
            .bias = try l.vector(try l.name("{s}.ffn.router_biases", .{base})),
            .down = try l.exl3(try l.name("{s}.ffn.routed_expert_down_proj", .{base})),
            .latent_norm = try l.vector(try l.name("{s}.ffn.routed_expert_norm.weight", .{base})),
            .up = try l.exl3(try l.name("{s}.ffn.routed_expert_up_proj", .{base})),
            .shared_w1 = try l.exl3(try l.name("{s}.ffn.shared_w1", .{base})),
            .shared_w2 = try l.exl3(try l.name("{s}.ffn.shared_w2", .{base})),
            .vram = if (keep > 0) try l.tier(base, ids[0..keep], c.experts, false) else null,
            .host = if (keep < c.experts) try l.tier(base, ids[keep..], c.experts, true) else null,
        };
    }

    fn layer(l: *const Loader, b: config.BlockSpec, c: *const config.Config, o: Options) !Layer {
        const stem = try l.name("model.language_model.layers.{d}", .{b.block_idx});
        var out: Layer = .{
            .attention = try l.connection(try l.name("{s}.attention_connection", .{stem}), c.max_forget),
            .attention_norm = try l.vector(try l.name("{s}.attention_norm.weight", .{stem})),
            .mixer = switch (b.mixer) {
                .gdp => .{ .gdp = try l.gdp(try l.name("{s}.mixer", .{stem}), c) },
                .dsa => .{ .dsa = try l.dsa(try l.name("{s}.mixer", .{stem})) },
            },
            .slot = if (b.mixer == .gdp) b.gdp_idx else b.dsa_idx,
            .ffn_connection = undefined,
            .ffn_norm = 0,
            .ffn = .none,
        };
        if (b.ffn == .none) return out;
        out.ffn_connection = try l.connection(try l.name("{s}.ffn_connection", .{stem}), c.max_forget);
        out.ffn_norm = try l.vector(try l.name("{s}.ffn_norm.weight", .{stem}));
        out.ffn = switch (b.ffn) {
            .dense => .{ .dense = .{
                .w1 = try l.exl3(try l.name("{s}.ffn.w1", .{stem})),
                .w2 = try l.exl3(try l.name("{s}.ffn.w2", .{stem})),
            } },
            .moe => .{ .moe = try l.moe(stem, c, o.resident, if (o.rank) |rk| rk[b.moe_idx * c.experts * 2 ..][0 .. c.experts * 2] else null) },
            .none => unreachable,
        };
        return out;
    }
};

/// Each MoE layer's experts, most routed first (u16 little endian, [num_moe, experts]): VRAM keeps the first ones.
pub const route_rank = @embedFile("route_rank.bin");

/// What `load` reads: blocks, VRAM experts a layer, prompt rows staged (0: none), VRAM's expert order (null: id order).
pub const Options = struct { resident: usize, blocks: ?usize = null, stage: usize = 0, rank: ?[]const u8 = route_rank };

/// The text model's weights from `ck` onto `r`'s device; the drafter (MTP) is not read yet.
pub fn load(gpa: Allocator, r: *const hip.Runtime, ck: *core.checkpoint.Checkpoint, c: *const config.Config, o: Options) !Weights {
    var w: Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const l: Loader = .{ .a = arena.allocator(), .ck = ck, .up = .{ .r = r, .buffers = &w.buffers, .gpa = gpa }, .w = &w, .r = r };
    const blocks = c.blocks()[0..@min(o.blocks orelse c.blocks().len, c.blocks().len)];
    var lo = o;
    lo.rank = try rankFor(o.rank, c);
    w.layers = try gpa.alloc(Layer, blocks.len);
    for (blocks, w.layers) |b, *out| {
        _ = arena.reset(.retain_capacity);
        out.* = try l.layer(b, c, lo);
    }
    w.readout = try l.reader("model.language_model.wide_residual_readout");
    w.norm = try l.vector("model.language_model.norm.weight");
    w.head = try l.exl3("lm_head");
    const tr = try ck.get("model.language_model.embed_tokens.trellis");
    const sg = try ck.get("model.language_model.embed_tokens.signs");
    const k = embed.bitsOf(tr.shape[1], c.hidden) orelse return error.UnexpectedNemochonkTensor;
    if (tr.shape[0] != c.vocab or sg.numel() != c.hidden) return error.UnexpectedNemochonkTensor;
    const signs = try gpa.alloc(f16, c.hidden);
    @memcpy(std.mem.sliceAsBytes(signs), sg.bytes);
    w.embedding = .{ .trellis = tr.bytes, .words = tr.shape[1], .signs = signs, .k = k };
    if (o.stage > 0) {
        var most: usize = 0;
        var count: usize = 0;
        for (w.layers) |x| if (x.ffn == .moe) if (x.ffn.moe.host) |t| {
            most = @max(most, t.host.?.w1.len + t.host.?.w2.len);
            count = @max(count, t.count);
        };
        if (most > 0) {
            const ids = try gpa.alloc(i32, o.stage * c.topk);
            errdefer gpa.free(ids);
            const seen = try gpa.alloc(bool, count);
            errdefer gpa.free(seen);
            w.staging = .{ .buf = try hip.memory.DeviceBuffer.alloc(r, most), .ids = ids, .seen = seen };
        }
    }
    return w;
}

/// `rank` if it is a permutation of the experts on each MoE layer; id order (null) for another layer count.
fn rankFor(rank: ?[]const u8, c: *const config.Config) !?[]const u8 {
    const rk = rank orelse return null;
    if (rk.len != @as(usize, c.num_moe) * c.experts * 2) {
        std.log.warn("nemochonk: the expert rank is for another MoE layer count; VRAM keeps experts in id order", .{});
        return null;
    }
    var seen: std.DynamicBitSetUnmanaged = try .initEmpty(std.heap.page_allocator, c.experts);
    defer seen.deinit(std.heap.page_allocator);
    for (0..c.num_moe) |m| {
        seen.unsetAll();
        for (0..c.experts) |i| {
            const e = std.mem.readInt(u16, rk[(m * c.experts + i) * 2 ..][0..2], .little);
            if (e >= c.experts or seen.isSet(e)) return error.NemochonkRouteRank;
            seen.set(e);
        }
    }
    return rk;
}

test "NemoChonk HIP expert rank: a permutation a layer, id order for another layer count, bad values refused" {
    var c = try @import("../config_hf.zig").parse(std.testing.allocator, @import("../config_hf.zig").sample_for_tests);
    c.num_moe = 2;
    c.experts = 4;
    const good = std.mem.sliceAsBytes(&[_]u16{ 3, 1, 0, 2, 0, 1, 2, 3 });
    try std.testing.expectEqual(good.ptr, (try rankFor(good, &c)).?.ptr);
    try std.testing.expectEqual(null, try rankFor(good[0..8], &c));
    try std.testing.expectEqual(null, try rankFor(null, &c));
    try std.testing.expectError(error.NemochonkRouteRank, rankFor(std.mem.sliceAsBytes(&[_]u16{ 3, 1, 0, 2, 0, 1, 1, 3 }), &c));
    try std.testing.expectError(error.NemochonkRouteRank, rankFor(std.mem.sliceAsBytes(&[_]u16{ 3, 1, 0, 4, 0, 1, 2, 3 }), &c));
    c.num_moe = 28;
    c.experts = 512;
    try std.testing.expect(try rankFor(route_rank, &c) != null);
}
