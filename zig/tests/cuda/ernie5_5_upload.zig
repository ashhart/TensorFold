//! `ernie5_5-upload`: a written folder (MoE in layers 1 and 2) loaded by the family, each tensor the layer gates'.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const l1 = @import("ernie5_5_layer_hca_ref.zig");

const c = core.contract.spec;
const Weight = cuda.qmmf.Weight;
const fp8 = cuda.fp8;

/// The first GPU gate's checkpoint: HCA with the dense feed-forward, then HCA and DSA with MoE, vocab 2,048, one tap.
const edits = [_]ernie.load.config_edit.Edit{
    .{ "num_hidden_layers", "3" },         .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "1" },     .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2]" },
};
const dir = ".zig-cache/tmp/ernie5_5-upload";

/// Device bytes against the gates' upload of the same name: n tensors compared, the first that differs.
const Cmp = struct {
    d: *const cuda.Driver,
    a: std.mem.Allocator,
    n: usize = 0,
    bad: ?[]const u8 = null,

    fn at(x: *Cmp, ptr: u64, len: usize) ![]u8 {
        const out = try x.a.alloc(u8, len);
        const v: cuda.DeviceBuffer = .{ .d = x.d, .ptr = ptr, .len = len, .borrowed = true };
        try v.download(0, out);
        return out;
    }

    fn note(x: *Cmp, what: []const u8, ok: bool) !void {
        x.n += 1;
        if (!ok and x.bad == null) x.bad = try std.fmt.allocPrint(x.a, "{s}", .{what});
    }

    fn same(x: *Cmp, what: []const u8, got: u64, want: []const u8) !void {
        try x.note(what, std.mem.eql(u8, try x.at(got, want.len), want));
    }

    fn equal(x: *Cmp, got: Weight, want: Weight) !bool {
        if (got.mode != want.mode or got.n != want.n or got.k != want.k or got.npad != want.npad or got.sk != want.sk) return false;
        const len = @as(usize, got.npad) * got.k * @as(usize, if (got.mode == .bf16) 2 else 1);
        if (!std.mem.eql(u8, try x.at(got.codes, len), try x.at(want.codes, len))) return false;
        if (got.mode == .bf16) return true;
        const tiles = @as(usize, got.npad) * (got.k / fp8.group) * 4;
        return std.mem.eql(u8, try x.at(got.scales, tiles), try x.at(want.scales, tiles));
    }

    fn lane(x: *Cmp, what: []const u8, got: Weight, want: Weight) !void {
        try x.note(what, try x.equal(got, want));
    }
};

fn name(a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fmt.allocPrint(a, fmt, args);
}

/// The gate's upload of rows [row0, row0 + n) and inputs [k0, k0 + k) of the synthetic `nm` [rows, cols].
fn gate(rig: *rig_.Rig, a: std.mem.Allocator, nm: []const u8, rows: usize, cols: usize, row0: usize, n: usize, k0: usize, k: usize) !Weight {
    return (try l1.Fp8.make(a, nm, "_scale_inv", rows, cols)).upload(rig, a, row0, n, k0, k);
}

fn bf16Gate(rig: *rig_.Rig, a: std.mem.Allocator, w: []const u16, n: usize, k: usize) !Weight {
    const p = try a.alloc(u16, fp8.padded(n) * k);
    cuda.qmmf.packBf16(p, w, n, k);
    return .{ .mode = .bf16, .codes = try rig.input(std.mem.sliceAsBytes(p)), .scales = 0, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(fp8.padded(n)) };
}

fn widened(a: std.mem.Allocator, xs: []const u16) ![]const u8 {
    const out = try a.alloc(f32, xs.len);
    for (out, xs) |*o, v| o.* = c.fromBf16(v);
    return std.mem.sliceAsBytes(out);
}

/// fp32 [rows, cols] read as [cols][rows], as the mHC kernels take mapping_proj and hc_head_fn.
fn turned(a: std.mem.Allocator, m: []const f32, rows: usize, cols: usize) ![]const u8 {
    const out = try a.alloc(f32, m.len);
    for (0..rows) |i| for (0..cols) |j| {
        out[j * rows + i] = m[i * cols + j];
    };
    return std.mem.sliceAsBytes(out);
}

fn hcaLayer(x: *Cmp, rig: *rig_.Rig, a: std.mem.Allocator, cfg: *const ernie.config.Config, i: usize, h: ernie.weights.Hca) !void {
    const k = cfg.hca;
    const hidden: usize = cfg.hidden;
    const hd: usize = k.head_dim;
    const ql: usize = k.q_lora;
    const grouped: usize = @as(usize, k.o_groups) * k.o_lora;
    const per = k.heads / k.o_groups * hd;
    const pre = try name(a, "model.layers.{d}.self_attn.", .{i});
    const n = struct {
        fn of(al: std.mem.Allocator, p: []const u8, tail: []const u8) ![]const u8 {
            return std.fmt.allocPrint(al, "{s}{s}", .{ p, tail });
        }
    }.of;
    try x.lane(try n(a, pre, "q_down"), h.q_down, try gate(rig, a, try n(a, pre, "linear_q_down_proj.weight"), ql, hidden, 0, ql, 0, hidden));
    try x.lane(try n(a, pre, "kv"), h.kv, try gate(rig, a, try n(a, pre, "linear_kv_proj.weight"), hd, hidden, 0, hd, 0, hidden));
    try x.lane(try n(a, pre, "q_up"), h.q_up, try gate(rig, a, try n(a, pre, "linear_q_up_proj.weight"), k.heads * hd, ql, 0, k.heads * hd, 0, ql));
    for (h.wa, 0..) |g, j| try x.lane(try n(a, pre, "wa"), g, try gate(rig, a, try n(a, pre, "linear_o_group_proj"), grouped, per, j * k.o_lora, k.o_lora, 0, per));
    try x.lane(try n(a, pre, "gate"), h.gate, try gate(rig, a, try n(a, pre, "gate_proj.weight"), grouped, ql, 0, grouped, 0, ql));
    for (h.wb, 0..) |b, j| try x.lane(try n(a, pre, "wb"), b, try gate(rig, a, try n(a, pre, "o_proj.weight"), hidden, grouped, 0, hidden, j * grouped / 2, grouped / 2));
    // a rank's rows on the whole's K slices, as the DSA gate pins its ranks
    const rq = k.heads / 2 * hd;
    for (h.q_up_ranks, 0..) |r, j| try x.lane(try n(a, pre, "q_up rank"), r, try cuda.qmmf.pinned(try gate(rig, a, try n(a, pre, "linear_q_up_proj.weight"), k.heads * hd, ql, j * rq, rq, 0, ql), cuda.qmmf.slices(h.q_up)));
    for (h.gate_ranks, 0..) |r, j| try x.lane(try n(a, pre, "gate rank"), r, try cuda.qmmf.pinned(try gate(rig, a, try n(a, pre, "gate_proj.weight"), grouped, ql, j * grouped / 2, grouped / 2, 0, ql), cuda.qmmf.slices(h.gate)));
    const cmp = try n(a, pre, "core_attention.compressor.");
    const both = try a.alloc(u16, 2 * hd * hidden);
    @memcpy(both[0 .. hd * hidden], try l1.bf16Of(a, try n(a, cmp, "linear_wkv.weight"), &.{ hd, hidden }));
    @memcpy(both[hd * hidden ..], try l1.bf16Of(a, try n(a, cmp, "linear_wgate.weight"), &.{ hd, hidden }));
    try x.lane(try n(a, pre, "ckv"), h.ckv, try bf16Gate(rig, a, both, 2 * hd, hidden));
    try x.same(try n(a, pre, "q_norm"), h.q_norm, try widened(a, try l1.bf16Of(a, try n(a, pre, "q_layernorm.weight"), &.{ql})));
    try x.same(try n(a, pre, "kv_norm"), h.kv_norm, try widened(a, try l1.bf16Of(a, try n(a, pre, "kv_layernorm.weight"), &.{hd})));
    try x.same(try n(a, pre, "c_norm"), h.c_norm, std.mem.sliceAsBytes(try l1.bf16Of(a, try n(a, cmp, "norm.weight"), &.{hd})));
    try x.same(try n(a, pre, "ape"), h.ape, std.mem.sliceAsBytes(try l1.f32Of(a, try n(a, cmp, "ape"), &.{ @as(u64, @intCast(cfg.compress[i])), hd })));
    try x.same(try n(a, pre, "sinks"), h.sinks, std.mem.sliceAsBytes(try l1.f32Of(a, try n(a, pre, "core_attention.attn_sink"), &.{k.heads})));
    try x.same(try n(a, pre, "u"), h.u, std.mem.sliceAsBytes(try l1.bf16Of(a, try n(a, pre, "vha_postmix_U"), &.{ k.heads, ernie.synth.vha_rank })));
    try x.same(try n(a, pre, "v"), h.v, std.mem.sliceAsBytes(try l1.bf16Of(a, try n(a, pre, "vha_postmix_V"), &.{ k.heads, ernie.synth.vha_rank })));
}

fn dsaLayer(x: *Cmp, rig: *rig_.Rig, a: std.mem.Allocator, cfg: *const ernie.config.Config, i: usize, w: ernie.weights.Dsa) !void {
    const m = cfg.mla;
    const ix = cfg.index;
    const hidden: usize = cfg.hidden;
    const ql: usize = m.q_lora;
    const qh: usize = @as(usize, m.nope) + m.rope;
    const wide: usize = @as(usize, m.heads) * m.value;
    const pre = try name(a, "model.layers.{d}.self_attn.", .{i});
    const ixp = try name(a, "{s}core_attention.indexer.", .{pre});
    const n = struct {
        fn of(al: std.mem.Allocator, p: []const u8, tail: []const u8) ![]const u8 {
            return std.fmt.allocPrint(al, "{s}{s}", .{ p, tail });
        }
    }.of;
    try x.lane(try n(a, pre, "q_a"), w.q_a, try gate(rig, a, try n(a, pre, "q_a_proj.weight"), ql, hidden, 0, ql, 0, hidden));
    try x.lane(try n(a, pre, "kv_a"), w.kv_a, try gate(rig, a, try n(a, pre, "kv_a_proj_with_mqa.weight"), m.kv_lora + m.rope, hidden, 0, m.kv_lora + m.rope, 0, hidden));
    try x.lane(try n(a, pre, "q_b"), w.q_b, try gate(rig, a, try n(a, pre, "q_b_proj.weight"), m.heads * qh, ql, 0, m.heads * qh, 0, ql));
    try x.lane(try n(a, pre, "gate"), w.gate, try gate(rig, a, try n(a, pre, "gate_proj.weight"), wide, ql, 0, wide, 0, ql));
    try x.lane(try n(a, pre, "ix_q"), w.ix_q, try gate(rig, a, try n(a, ixp, "wq_b.weight"), @as(usize, ix.heads) * ix.dim, ql, 0, @as(usize, ix.heads) * ix.dim, 0, ql));
    for (w.wo, 0..) |o, j| try x.lane(try n(a, pre, "wo"), o, try gate(rig, a, try n(a, pre, "o_proj.weight"), hidden, wide, 0, hidden, j * wide / 2, wide / 2));
    const rq = m.heads / 2 * qh;
    for (w.q_b_ranks, 0..) |r, j| try x.lane(try n(a, pre, "q_b rank"), r, try cuda.qmmf.pinned(try gate(rig, a, try n(a, pre, "q_b_proj.weight"), m.heads * qh, ql, j * rq, rq, 0, ql), cuda.qmmf.slices(w.q_b)));
    for (w.gate_ranks, 0..) |r, j| try x.lane(try n(a, pre, "gate rank"), r, try cuda.qmmf.pinned(try gate(rig, a, try n(a, pre, "gate_proj.weight"), wide, ql, j * wide / 2, wide / 2, 0, ql), cuda.qmmf.slices(w.gate)));
    try x.lane(try n(a, pre, "ix_k"), w.ix_k, try bf16Gate(rig, a, try l1.bf16Of(a, try n(a, ixp, "wk.weight"), &.{ ix.dim, hidden }), ix.dim, hidden));
    try x.lane(try n(a, pre, "ix_w"), w.ix_w, try bf16Gate(rig, a, try l1.bf16Of(a, try n(a, ixp, "weights_proj.weight"), &.{ ix.heads, hidden }), ix.heads, hidden));
    try x.same(try n(a, pre, "q_norm"), w.q_norm, try widened(a, try l1.bf16Of(a, try n(a, pre, "q_a_layernorm.weight"), &.{ql})));
    try x.same(try n(a, pre, "kv_norm"), w.kv_norm, try widened(a, try l1.bf16Of(a, try n(a, pre, "kv_a_layernorm.weight"), &.{m.kv_lora})));
    try x.same(try n(a, pre, "sinks"), w.sinks, try widened(a, try l1.bf16Of(a, try n(a, pre, "core_attention.softmax_offset"), &.{m.heads})));
    try x.same(try n(a, pre, "k_w"), w.k_w, std.mem.sliceAsBytes(try l1.bf16Of(a, try n(a, ixp, "k_norm.weight"), &.{ix.dim})));
    try x.same(try n(a, pre, "k_b"), w.k_b, std.mem.sliceAsBytes(try l1.bf16Of(a, try n(a, ixp, "k_norm.bias"), &.{ix.dim})));
    try x.same(try n(a, pre, "u"), w.u, std.mem.sliceAsBytes(try l1.bf16Of(a, try n(a, pre, "vha_postmix_U"), &.{ m.heads, ernie.synth.vha_rank })));
    try x.same(try n(a, pre, "v"), w.v, std.mem.sliceAsBytes(try l1.bf16Of(a, try n(a, pre, "vha_postmix_V"), &.{ m.heads, ernie.synth.vha_rank })));
    // kv_b as the DSA gate's Weights.make takes it: Fp8.at in float64, to fp32, rounded to bf16, split by head
    const kl: usize = m.kv_lora;
    const kv_b = try l1.Fp8.make(a, try n(a, pre, "kv_b_proj.weight"), "_scale_inv", @as(usize, m.heads) * (m.nope + m.value), kl);
    const wk = try a.alloc(u16, @as(usize, m.heads) * m.nope * kl);
    const wv = try a.alloc(u16, wide * kl);
    for (0..m.heads) |h| for (0..m.nope + m.value) |r| for (0..kl) |col| {
        const v = c.toBf16(@floatCast(kv_b.at(h * (m.nope + m.value) + r, col)));
        if (r < m.nope) wk[(h * m.nope + r) * kl + col] = v else wv[(h * m.value + r - m.nope) * kl + col] = v;
    };
    try x.same(try n(a, pre, "wk"), w.wk, std.mem.sliceAsBytes(wk));
    try x.same(try n(a, pre, "wv"), w.wv, std.mem.sliceAsBytes(wv));
}

/// A SiTU-GLU's gate, up and down (the dense feed-forward's or the shared expert's) and its two ranks' columns.
fn glu(x: *Cmp, rig: *rig_.Rig, a: std.mem.Allocator, hidden: usize, inter: usize, mlp: []const u8, tails: [3][]const u8, f: anytype) !void {
    try x.lane(mlp, f.gate, try gate(rig, a, try name(a, "{s}{s}", .{ mlp, tails[0] }), inter, hidden, 0, inter, 0, hidden));
    try x.lane(mlp, f.up, try gate(rig, a, try name(a, "{s}{s}", .{ mlp, tails[1] }), inter, hidden, 0, inter, 0, hidden));
    for (f.down, 0..) |d, j| try x.lane(mlp, d, try gate(rig, a, try name(a, "{s}{s}", .{ mlp, tails[2] }), hidden, inter, 0, hidden, j * inter / 2, inter / 2));
    for (f.gate_ranks, f.up_ranks, 0..) |g, u, j| {
        try x.lane(mlp, g, try cuda.qmmf.pinned(try gate(rig, a, try name(a, "{s}{s}", .{ mlp, tails[0] }), inter, hidden, j * inter / 2, inter / 2, 0, hidden), cuda.qmmf.slices(f.gate)));
        try x.lane(mlp, u, try cuda.qmmf.pinned(try gate(rig, a, try name(a, "{s}{s}", .{ mlp, tails[1] }), inter, hidden, j * inter / 2, inter / 2, 0, hidden), cuda.qmmf.slices(f.up)));
    }
}

/// Device bytes at `ptr` into `out`.
fn download(d: *const cuda.Driver, ptr: u64, out: []u8) !void {
    const v: cuda.DeviceBuffer = .{ .d = d, .ptr = ptr, .len = out.len, .borrowed = true };
    try v.download(0, out);
}

/// An MoE layer's router, latent projections and norm, shared expert, and every routed expert's matrices as stored.
fn moeLayer(x: *Cmp, rig: *rig_.Rig, a: std.mem.Allocator, cfg: *const ernie.config.Config, i: usize, f: ernie.weights.Moe) !bool {
    const hidden: usize = cfg.hidden;
    const m = cfg.moe;
    const e: usize = m.experts;
    const mlp = try name(a, "model.layers.{d}.block_sparse_moe.", .{i});
    const g0 = try l1.bf16Of(a, try name(a, "{s}gate.weight", .{mlp}), &.{ e, hidden });
    const g1 = try l1.bf16Of(a, try name(a, "{s}gate.weight_1", .{mlp}), &.{ e, hidden });
    try x.lane(mlp, f.router, try bf16Gate(rig, a, try std.mem.concat(a, u16, &.{ g0, g1 }), 2 * e, hidden));
    try x.same(mlp, f.bias, std.mem.sliceAsBytes(try l1.f32Of(a, try name(a, "{s}e_score_correction_bias", .{mlp}), &.{e})));
    try x.same(mlp, f.rscale, std.mem.sliceAsBytes(try l1.f32Of(a, try name(a, "{s}gate.routed_scaling_factor_param", .{mlp}), &.{e})));
    try x.lane(mlp, f.fc1, try gate(rig, a, try name(a, "{s}fc1_latent_proj.weight", .{mlp}), m.latent, hidden, 0, m.latent, 0, hidden));
    try x.lane(mlp, f.fc2, try gate(rig, a, try name(a, "{s}fc2_latent_proj.weight", .{mlp}), hidden, m.latent, 0, hidden, 0, m.latent));
    try x.same(mlp, f.latent_norm, try widened(a, try l1.bf16Of(a, try name(a, "{s}latent_norm.weight", .{mlp}), &.{m.latent})));
    const shared = .{ .gate = f.s_gate, .up = f.s_up, .down = f.s_down, .gate_ranks = f.s_gate_ranks, .up_ranks = f.s_up_ranks };
    try glu(x, rig, a, hidden, m.inter, mlp, .{ "shared_experts.w1.weight", "shared_experts.w3.weight", "shared_experts.w2.weight" }, shared);
    // the routed experts one matrix at a time (3.4 GB a layer at the release's width); the control: w1 against w3
    const bytes = @as(usize, m.inter) * m.latent / 2;
    const want = try a.alloc(u8, bytes);
    const got = try a.alloc(u8, bytes);
    const wsc = try a.alloc(u8, bytes / 16);
    const gsc = try a.alloc(u8, bytes / 16);
    var nb: [160]u8 = undefined;
    var sb: [176]u8 = undefined;
    var ok = true;
    var ctl = false;
    for (0..e) |ex| for ([3]ernie.pack.Mat{ .w1, .w3, .w2 }, [3]usize{ 2 * ex, 2 * ex + 1, ex }, [3]usize{ 0, 0, 2 }) |mat, at, bi| {
        const n: u64 = if (mat == .w2) m.latent else m.inter;
        const k: u64 = if (mat == .w2) m.inter else m.latent;
        const nm = try std.fmt.bufPrint(&nb, "{s}experts.{d}.{s}.weight", .{ mlp, ex, @tagName(mat) });
        try ernie.synth.fill(nm, .i8, &.{ n, k / 2 }, 0, want);
        try ernie.synth.fill(try std.fmt.bufPrint(&sb, "{s}_scale_inv", .{nm}), .f8_e8m0, &.{ n, k / 32 }, 0, wsc);
        try download(x.d, f.experts[bi] + at * bytes, got);
        try download(x.d, f.experts[bi + 1] + at * wsc.len, gsc);
        ok = ok and std.mem.eql(u8, want, got) and std.mem.eql(u8, wsc, gsc);
        if (ex == 0 and mat == .w3) { // expert 0's w3 fill against its w1 on the device
            try download(x.d, f.experts[0], got);
            ctl = !std.mem.eql(u8, want, got);
        }
    };
    try x.note(try name(a, "{s}experts", .{mlp}), ok);
    return ctl;
}

fn ffnAndHyper(x: *Cmp, rig: *rig_.Rig, a: std.mem.Allocator, cfg: *const ernie.config.Config, i: usize, l: ernie.weights.Layer) !bool {
    const hidden: usize = cfg.hidden;
    const mlp = try name(a, "model.layers.{d}.mlp.", .{i});
    var ctl = true;
    switch (l.ffn) {
        .dense => |f| try glu(x, rig, a, hidden, cfg.moe.dense_inter, mlp, .{ "gate_proj.weight", "up_proj.weight", "down_proj.weight" }, f),
        .moe => |f| ctl = try moeLayer(x, rig, a, cfg, i, f),
    }
    const s: usize = cfg.hc.streams;
    const wide = s * hidden;
    const mixes = 2 * s + s * s;
    inline for (.{ .{ "self_attention_hyper_connection", "input_layernorm" }, .{ "mlp_hyper_connection", "post_attention_layernorm" } }, 0..) |side, j| {
        const hc = try name(a, "model.layers.{d}." ++ side[0] ++ ".", .{i});
        const hy = l.hyper[j];
        try x.same(hc, hy.fnw, try turned(a, try l1.f32Of(a, try name(a, "{s}mapping_proj.weight", .{hc}), &.{ wide, mixes }), wide, mixes));
        var scale: [3]f32 = undefined;
        inline for (.{ "pre", "post", "res" }, 0..) |m, q| scale[q] = (try l1.f32Of(a, try name(a, "{s}alpha_" ++ m, .{hc}), &.{1}))[0];
        try x.same(hc, hy.scale, std.mem.sliceAsBytes(&scale));
        try x.same(hc, hy.base, std.mem.sliceAsBytes(try l1.f32Of(a, try name(a, "{s}bias", .{hc}), &.{mixes})));
        try x.same(hc, hy.norm, std.mem.sliceAsBytes(try l1.bf16Of(a, try name(a, "model.layers.{d}." ++ side[1] ++ ".weight", .{i}), &.{hidden})));
        if (i == 0 and j == 0) { // layer 0's broadcast: the stream blocks added in fp32, s = 0 .. in order
            const map = std.mem.bytesAsSlice(f32, try turned(a, try l1.f32Of(a, try name(a, "{s}mapping_proj.weight", .{hc}), &.{ wide, mixes }), wide, mixes));
            const fnb = try a.alloc(f32, mixes * hidden);
            for (0..mixes) |mm| for (0..hidden) |dd| {
                var acc: f32 = 0;
                for (0..s) |q| acc += map[mm * wide + q * hidden + dd];
                fnb[mm * hidden + dd] = acc;
            };
            try x.same(hc, hy.fnb, std.mem.sliceAsBytes(fnb));
        }
    }
    return ctl;
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    cwd.deleteTree(gpu.io, dir) catch {};
    defer cwd.deleteTree(gpu.io, dir) catch {};
    var out = try cwd.createDirPathOpen(gpu.io, dir, .{});
    const tw = std.Io.Clock.awake.now(gpu.io);
    try ernie.load.fixture.write(gpu.gpa, gpu.io, out, try ernie.load.config_edit.edited(a, &edits), false);
    out.close(gpu.io);
    const t0 = std.Io.Clock.awake.now(gpu.io);
    const written = @divTrunc(tw.durationTo(t0).nanoseconds, 1_000_000);
    var w = try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, dir, null);
    defer w.deinit();
    const ms = @divTrunc(t0.durationTo(std.Io.Clock.awake.now(gpu.io)).nanoseconds, 1_000_000);
    const cfg = w.config;
    var x: Cmp = .{ .d = gpu.d, .a = a };
    var ctl_differs = false;
    var moe_ctl = true;
    for (w.layers, 0..) |l, i| {
        var layer_arena = std.heap.ArenaAllocator.init(gpu.gpa);
        defer layer_arena.deinit();
        const la = layer_arena.allocator();
        var s = try cuda.Stream.init(gpu.d, false);
        defer s.deinit();
        var rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        defer rig.deinit();
        var lx: Cmp = .{ .d = gpu.d, .a = la, .n = x.n, .bad = x.bad };
        switch (l.attention) {
            .hca => |h| try hcaLayer(&lx, &rig, la, &cfg, i, h),
            .dsa => |d| try dsaLayer(&lx, &rig, la, &cfg, i, d),
        }
        moe_ctl = moe_ctl and try ffnAndHyper(&lx, &rig, la, &cfg, i, l);
        if (i == 0) { // the control: o_proj's second half held to the gate's first half (k0 left at 0) must differ
            const grouped: usize = @as(usize, cfg.hca.o_groups) * cfg.hca.o_lora;
            const first = try gate(&rig, la, "model.layers.0.self_attn.o_proj.weight", cfg.hidden, grouped, 0, cfg.hidden, 0, grouped / 2);
            ctl_differs = !(try lx.equal(l.attention.hca.wb[1], first));
        }
        x.n = lx.n;
        if (x.bad == null) if (lx.bad) |b| {
            x.bad = try a.dupe(u8, b);
        };
    }
    const vocab: usize = cfg.vocab;
    const hidden: usize = cfg.hidden;
    const s: usize = cfg.hc.streams;
    try x.same("embed", w.embed, std.mem.sliceAsBytes(try l1.bf16Of(a, "model.embed_tokens.weight", &.{ vocab, hidden })));
    var head_rig: rig_.Rig = .{ .gpu = gpu, .s = try cuda.Stream.init(gpu.d, false) };
    defer {
        head_rig.deinit();
        head_rig.s.deinit();
    }
    try x.lane("head", w.head, try bf16Gate(&head_rig, a, try l1.bf16Of(a, "lm_head.weight", &.{ vocab, hidden }), vocab, hidden));
    try x.same("norm", w.norm, try widened(a, try l1.bf16Of(a, "model.norm.weight", &.{hidden})));
    try x.note("multimax", std.mem.eql(u16, &w.ranges, try l1.bf16Of(a, "model.lm_head.multimax_ranges", &.{4})) and
        std.mem.eql(u16, &w.ts, try l1.bf16Of(a, "model.lm_head.multimax_ts", &.{4})));
    try x.same("fold", w.fold_fnw, try turned(a, try l1.f32Of(a, "model.mhc_contract.hc_head_fn", &.{ s * hidden, s }), s * hidden, s));
    try x.same("fold base", w.fold_base, std.mem.sliceAsBytes(try l1.f32Of(a, "model.mhc_contract.hc_head_base", &.{s})));
    try x.note("fold scale", w.fold_scale == (try l1.f32Of(a, "model.mhc_contract.hc_head_scale", &.{1}))[0]);
    try check.expect(x.bad == null, "ernie5_5-upload: {s} differs from the layer gates' upload of the same fill", .{x.bad orelse ""});
    try check.expect(ctl_differs, "ernie5_5-upload: the control (o_proj's second half against the first) matched", .{});
    try check.expect(moe_ctl, "ernie5_5-upload: the control (an expert's w3 against its w1) matched", .{});
    check.pass("ernie5_5-upload: a folder (layers [128, 128, -2], MoE in layers 1 and 2, vocab {d}) written in {d} ms and loaded in {d} ms; {d} tensors equal on the device to the layer gates' Fp8.make(name).upload and packing of the same fill, the routed experts as stored; its controls (o_proj's second half against the first, an expert's w3 against its w1) differ", .{ vocab, written, ms, x.n });
}
