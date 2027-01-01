//! Ling-3.3-flash DSpark (LingV3ForCausalLMDSparkMLA) CUDA weight loader (TP=1 or TP=2 sharded).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const dc = @import("native_dspark_config.zig");
const weights = @import("weights.zig");
const proj = @import("weights_proj.zig");
const cuts = @import("weights_cut.zig");
const graph = @import("graph.zig");

const Proj = weights.Proj;
const Mlp = weights.Mlp;
const Store = weights.Store;
const Reader = proj.Reader;
const Span = cuts.Span;

pub const Layer = struct {
    in_norm: u64,
    post_norm: u64,
    q_a: Proj,
    qa_norm: u64,
    q_b: Proj,
    kv_a: Proj,
    kva_norm: u64,
    wk: u64, // bf16 [heads_rank][128][512]
    wv: u64, // bf16 [heads_rank][128][512]
    g: Proj, // [heads_rank, H]
    o: Proj, // [H, heads_rank * 128]
    router: u64, // raw bf16 [experts][H]
    expert_bias: u64, // fp32 [experts]
    shared: Mlp,
    routed: cuda.experts.Layer,
};

pub const Weights = struct {
    c: dc.Config,
    rank: u32,
    world: u32,
    heads_rank: u32,
    moe_rank: u32,
    shared_rank: u32,
    tap_in_lo: u32,
    tap_in_rank: u32,
    v_lo: u32,
    v_rank: u32,
    store: Store,
    target_proj: Proj,
    target_norm: u64,
    final_norm: u64,
    markov_w1: u64, // bf16 [V][256]
    markov_w2: u64, // bf16 [V_rank][256]
    conf_w: u64 = 0, // fp32 [H + (conf_with_markov ? 256 : 0)]
    conf_b: f32 = 0,
    has_conf: bool = false,
    freq: u64, // fp32 [32]
    layers: [dc.max_layers]Layer = undefined,

    pub fn deinit(w: *Weights) void {
        w.store.deinit();
        w.* = undefined;
    }

    pub fn drop(w: *Weights, settled: bool) void {
        w.store.drop(settled);
        w.* = undefined;
    }
};

/// Parse and validate DSpark config.json against target `tc` and TP world size (1 or 2).
pub fn parseConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, tc: *const config.Config, world: u32) !dc.Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(8 << 20));
    defer gpa.free(text);
    const c = try dc.parse(gpa, text, tc);
    try checkTp(&c, world);
    return c;
}

/// Fail-closed TP geometry check for DSpark weights (worlds 1, 2, 4 or 8).
pub fn checkTp(c: *const dc.Config, world: u32) !void {
    if (world != 1 and world != 2 and world != 4 and world != 8) return error.TpWorld;
    if (c.heads % world != 0 or c.moe_inter % world != 0 or c.shared_inter % world != 0) return error.TpShape;
    if (c.tapWidth() % world != 0 or c.vocab % world != 0) return error.TpShape;
    const mr = c.moe_inter / world;
    const sr = c.shared_inter / world;
    const tr = c.tapWidth() / world;
    if (mr % 32 != 0 or sr % 64 != 0 or tr % cuda.qmmf.group != 0) return error.TpShape;
    if ((c.heads / world) * c.v_dim % cuda.qmmf.group != 0) return error.TpShape;
}

/// Open draft_model.safetensors (official bundle) or fall back to model.safetensors.
fn openCheckpoint(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !core.Checkpoint {
    var ck: core.Checkpoint = .{ .gpa = gpa, .io = io };
    ck.add(dir, "draft_model.safetensors") catch |err| switch (err) {
        error.FileNotFound => {
            ck.close();
            return core.Checkpoint.openModel(gpa, io, dir);
        },
        else => {
            ck.close();
            return err;
        },
    };
    return ck;
}

fn modName(buf: []u8, pfx: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ pfx, tail });
}

fn layerMod(buf: []u8, pfx: []const u8, li: usize, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ pfx, li, tail });
}

fn spanOrNull(total: usize, rank: u32, world: u32) ?Span {
    return if (world == 1) null else cuts.even(total, rank, world);
}

fn cutLinear(r: *Reader, module: []const u8, n: usize, k: usize, out_span: ?Span, in_span: ?Span) !Proj {
    if (in_span) |s| return cuts.linear(r, module, n, k, .{ .in = s });
    if (out_span) |s| return cuts.linear(r, module, n, k, .{ .out = &.{s} });
    return r.linear(module, n, k);
}

fn absorbSlice(gpa: std.mem.Allocator, store: *Store, ck: *core.Checkpoint, name: []const u8, heads: usize, h_lo: usize, h_rank: usize, nope: usize, dv: usize, lw: usize) !graph.Absorb {
    const per = nope + dv;
    const t = try ck.get(name);
    if (!t.is(.bf16, &.{ heads * per, lw })) return error.UnexpectedTensor;
    const wk = try gpa.alloc(u16, h_rank * nope * lw);
    defer gpa.free(wk);
    const wv = try gpa.alloc(u16, h_rank * dv * lw);
    defer gpa.free(wv);
    const src = std.mem.bytesAsSlice(u16, t.bytes);
    for (0..h_rank) |hi| {
        const hd = h_lo + hi;
        const base = hd * per * lw;
        @memcpy(wk[hi * nope * lw ..][0 .. nope * lw], src[base..][0 .. nope * lw]);
        @memcpy(wv[hi * dv * lw ..][0 .. dv * lw], src[base + nope * lw ..][0 .. dv * lw]);
    }
    var nb: [96]u8 = undefined;
    return .{
        .wk = try store.keep(std.mem.sliceAsBytes(wk), try std.fmt.bufPrint(&nb, "{s}.wk", .{name})),
        .wv = try store.keep(std.mem.sliceAsBytes(wv), try std.fmt.bufPrint(&nb, "{s}.wv", .{name})),
    };
}

fn packExperts(r: *Reader, m: *const graph.Modules, pfx: []const u8, li: usize, c: *const dc.Config, w_lo: usize, w_rank: usize) !cuda.experts.Layer {
    const E: usize = c.experts;
    const H: usize = c.hidden;
    const I: usize = c.moe_inter;
    const up_one = cuda.experts.Bf16Experts.bytes(1, w_rank, H);
    const dn_one = cuda.experts.Bf16Experts.bytes(1, H, w_rank);
    var lb: [96]u8 = undefined;
    const up_ptr = try r.store.alloc(E * 2 * up_one, try std.fmt.bufPrint(&lb, "dspark.{d}.up", .{li}));
    const dn_ptr = try r.store.alloc(E * dn_one, try std.fmt.bufPrint(&lb, "dspark.{d}.down", .{li}));

    var stage = try cuda.DeviceBuffer.alloc(r.store.d, @max(I * H, H * I) * 2);
    defer if (r.settled()) stage.free();

    var nb: [256]u8 = undefined;
    for (0..E) |ex| {
        const g_t = try r.ck.get(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ pfx, li, ex }));
        if (!g_t.is(.bf16, &.{ I, H })) return error.UnexpectedTensor;
        try stage.upload(0, g_t.bytes);
        r.queued = true;
        try m.bf16_experts.pack(r.stream, stage.ptr, .{ .ld = H, .n0 = w_lo, .in_out = false }, up_ptr + (2 * ex) * up_one, 1, w_rank, H);
        try r.stream.synchronize();
        r.queued = false;

        const u_t = try r.ck.get(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.up_proj.weight", .{ pfx, li, ex }));
        if (!u_t.is(.bf16, &.{ I, H })) return error.UnexpectedTensor;
        try stage.upload(0, u_t.bytes);
        r.queued = true;
        try m.bf16_experts.pack(r.stream, stage.ptr, .{ .ld = H, .n0 = w_lo, .in_out = false }, up_ptr + (2 * ex + 1) * up_one, 1, w_rank, H);
        try r.stream.synchronize();
        r.queued = false;

        const d_t = try r.ck.get(try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.down_proj.weight", .{ pfx, li, ex }));
        if (!d_t.is(.bf16, &.{ H, I })) return error.UnexpectedTensor;
        try stage.upload(0, d_t.bytes);
        r.queued = true;
        try m.bf16_experts.pack(r.stream, stage.ptr, .{ .ld = I, .k0 = w_lo, .in_out = false }, dn_ptr + ex * dn_one, 1, H, w_rank);
        try r.stream.synchronize();
        r.queued = false;

        if ((ex + 1) % 32 == 0) r.ck.release();
    }
    r.ck.release();
    return .{ .format = .bf16, .up = up_ptr, .down = dn_ptr, .width = w_rank, .dims = H, .experts = E, .swiglu = true, .relu2 = false, .limit = 0 };
}

/// Load DSpark weights onto GPU (TP=1 or TP=2 rank share).
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, stream: cuda.Stream, m: *const graph.Modules, pack: *const cuda.modelopt.Packer, dir: []const u8, tc: *const config.Config, rank: u32, world: u32) !Weights {
    const c = try parseConfig(gpa, io, dir, tc, world);
    var ck = try openCheckpoint(gpa, io, dir);
    defer ck.close();

    var dummy_cfg: config.Config = tc.*;
    dummy_cfg.quant = .bf16;
    dummy_cfg.plain_n = 0;

    const pfx: []const u8 = if (c.namespaced) "dspark." else "";
    const tap_span = spanOrNull(c.tapWidth(), rank, world);
    const h_span = cuts.even(c.heads, rank, world);
    const moe_span = cuts.even(c.moe_inter, rank, world);
    const sh_span = cuts.even(c.shared_inter, rank, world);
    const v_span = cuts.even(c.vocab, rank, world);

    var w: Weights = .{
        .c = c,
        .rank = rank,
        .world = world,
        .heads_rank = @intCast(h_span.len()),
        .moe_rank = @intCast(moe_span.len()),
        .shared_rank = @intCast(sh_span.len()),
        .tap_in_lo = if (tap_span) |s| @intCast(s.lo) else 0,
        .tap_in_rank = if (tap_span) |s| @intCast(s.len()) else c.tapWidth(),
        .v_lo = @intCast(v_span.lo),
        .v_rank = @intCast(v_span.len()),
        .store = .{ .gpa = gpa, .d = d },
        .target_proj = undefined,
        .target_norm = 0,
        .final_norm = 0,
        .markov_w1 = 0,
        .markov_w2 = 0,
        .freq = 0,
    };
    errdefer w.drop(weights.drains(stream));

    var r: Reader = .{ .gpa = gpa, .stream = stream, .pack = pack, .ck = &ck, .c = &dummy_cfg, .store = &w.store };
    const f = graph.ops.ropeFreqs(c.theta);
    w.freq = try w.store.keep(std.mem.sliceAsBytes(&f), "dspark.rope.inv_freq");

    var nb: [256]u8 = undefined;
    w.target_proj = try cutLinear(&r, try modName(&nb, pfx, "target_proj"), c.hidden, c.tapWidth(), null, tap_span);
    w.target_norm = try r.small(try modName(&nb, pfx, "target_norm.weight"), c.hidden, .bf16);
    w.final_norm = try r.small(try modName(&nb, pfx, "final_layernorm.weight"), c.hidden, .bf16);

    const w1_t = try ck.get(try modName(&nb, pfx, "markov_head.markov_w1.weight"));
    if (!w1_t.is(.bf16, &.{ c.vocab, c.markov_rank })) return error.UnexpectedTensor;
    w.markov_w1 = try w.store.keep(w1_t.bytes, "dspark.markov_w1");

    const w2_t = try ck.get(try modName(&nb, pfx, "markov_head.markov_w2.weight"));
    if (!w2_t.is(.bf16, &.{ c.vocab, c.markov_rank })) return error.UnexpectedTensor;
    const row_b = @as(usize, c.markov_rank) * 2;
    w.markov_w2 = try w.store.keep(w2_t.bytes[v_span.lo * row_b .. v_span.hi * row_b], "dspark.markov_w2");

    const conf_dim: usize = @as(usize, c.hidden) + (if (c.conf_with_markov) @as(usize, c.markov_rank) else 0);
    const cw_name = try modName(&nb, pfx, "confidence_head.proj.weight");
    if (ck.has(cw_name)) {
        w.conf_w = try r.small(cw_name, conf_dim, .f32);
        const cb_name = try modName(&nb, pfx, "confidence_head.proj.bias");
        if (ck.has(cb_name)) {
            const cb_t = try ck.get(cb_name);
            if (cb_t.numel() != 1) return error.UnexpectedTensor;
            w.conf_b = try proj.value(cb_t, 0);
        }
        w.has_conf = true;
    }

    const qb_span: ?Span = if (world == 1) null else .{ .lo = h_span.lo * c.qkDim(), .hi = h_span.hi * c.qkDim() };
    const o_span: ?Span = if (world == 1) null else .{ .lo = h_span.lo * c.v_dim, .hi = h_span.hi * c.v_dim };
    const g_span: ?Span = if (world == 1) null else h_span;
    const s_span: ?Span = if (world == 1) null else sh_span;

    for (0..c.layers) |li| {
        const lw = &w.layers[li];
        lw.in_norm = try r.small(try layerMod(&nb, pfx, li, "input_layernorm.weight"), c.hidden, .bf16);
        lw.post_norm = try r.small(try layerMod(&nb, pfx, li, "post_attention_layernorm.weight"), c.hidden, .bf16);
        lw.q_a = try r.linear(try layerMod(&nb, pfx, li, "attention.q_a_proj"), c.q_lora, c.hidden);
        lw.qa_norm = try r.small(try layerMod(&nb, pfx, li, "attention.q_a_layernorm.weight"), c.q_lora, .bf16);
        lw.q_b = try cutLinear(&r, try layerMod(&nb, pfx, li, "attention.q_b_proj"), c.qWidth(), c.q_lora, qb_span, null);
        lw.kv_a = try r.linear(try layerMod(&nb, pfx, li, "attention.kv_a_proj_with_mqa"), c.kvWidth(), c.hidden);
        lw.kva_norm = try r.small(try layerMod(&nb, pfx, li, "attention.kv_a_layernorm.weight"), c.kv_lora, .bf16);
        const ab = try absorbSlice(gpa, &w.store, &ck, try layerMod(&nb, pfx, li, "attention.kv_b_proj.weight"), c.heads, h_span.lo, h_span.len(), c.qk_nope, c.v_dim, c.kv_lora);
        lw.wk = ab.wk;
        lw.wv = ab.wv;
        lw.g = try cutLinear(&r, try layerMod(&nb, pfx, li, "attention.g_proj"), c.heads, c.hidden, g_span, null);
        lw.o = try cutLinear(&r, try layerMod(&nb, pfx, li, "attention.dense"), c.hidden, c.outWidth(), null, o_span);

        const rt_t = try ck.get(try layerMod(&nb, pfx, li, "mlp.gate.weight"));
        if (!rt_t.is(.bf16, &.{ c.experts, c.hidden })) return error.UnexpectedTensor;
        lw.router = try w.store.keep(rt_t.bytes, try layerMod(&nb, pfx, li, "mlp.gate.weight"));
        lw.expert_bias = try r.small(try layerMod(&nb, pfx, li, "mlp.gate.expert_bias"), c.experts, .f32);

        var gb: [256]u8 = undefined;
        var ub: [256]u8 = undefined;
        var fb: [96]u8 = undefined;
        const g_name = try layerMod(&gb, pfx, li, "mlp.shared_experts.gate_proj");
        const u_name = try layerMod(&ub, pfx, li, "mlp.shared_experts.up_proj");
        const fused = try @import("weights_fuse.zig").loadFused(&r, try std.fmt.bufPrint(&fb, "dspark.{d}.shared.gate_up", .{li}), &.{ g_name, u_name }, c.shared_inter, c.hidden, s_span);
        const dn = try cutLinear(&r, try layerMod(&nb, pfx, li, "mlp.shared_experts.down_proj"), c.hidden, c.shared_inter, null, s_span);
        lw.shared = if (fused) |gu|
            .{ .gate = gu, .up = gu, .down = dn, .gate_up = gu }
        else
            .{
                .gate = try cutLinear(&r, g_name, c.shared_inter, c.hidden, s_span, null),
                .up = try cutLinear(&r, u_name, c.shared_inter, c.hidden, s_span, null),
                .down = dn,
            };
        lw.routed = try packExperts(&r, m, pfx, li, &c, moe_span.lo, moe_span.len());
    }
    try stream.synchronize();
    return w;
}

/// Approximate GPU bytes for admission budgeting of this rank's DSpark weights.
pub fn rankBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, tc: *const config.Config, world: u32) !u64 {
    const c = try parseConfig(gpa, io, dir, tc, world);
    const H: u64 = c.hidden;
    const hr: u64 = c.heads / world;
    const mr: u64 = c.moe_inter / world;
    const sr: u64 = c.shared_inter / world;
    const vr: u64 = c.vocab / world;
    const tr: u64 = c.tapWidth() / world;
    const globals = H * tr * 2 + (@as(u64, c.vocab) + vr) * c.markov_rank * 2 + H * 8;
    const attn = @as(u64, c.q_lora) * H * 2 + hr * c.qkDim() * c.q_lora * 2 + c.kvWidth() * H * 2 +
        hr * (c.qk_nope + c.v_dim) * c.kv_lora * 2 + hr * H * 2 + H * hr * c.v_dim * 2;
    const moe = @as(u64, c.experts) * (3 * mr * H * 2 + H * 2 + 4) + 3 * sr * H * 2;
    return globals + @as(u64, c.layers) * (attn + moe);
}

test "DSpark checkTp admits Ling-3.3-flash-dspark geometry at world 1, 2, 4 and refuses 3" {
    const c: dc.Config = .{};
    try checkTp(&c, 1);
    try checkTp(&c, 2);
    try checkTp(&c, 4);
    try std.testing.expectError(error.TpWorld, checkTp(&c, 3));
}
