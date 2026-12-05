//! The host pack of a written folder equals what the layer gates upload, built their way from the synthetic fill.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const synth = @import("synth.zig");
const load = @import("load.zig");
const edit = load.config_edit;
const pack = @import("pack.zig");

const t = std.testing;
const io = t.io;
const fp8 = cuda.fp8;

/// The small shape with inputs in the lane's groups of 64 and some slices starting in a second 128-wide scale block.
const lane_small = edit.small ++ [_]edit.Edit{
    .{ "hidden_size", "128" },          .{ "q_lora_rank", "64" },
    .{ "o_lora_rank", "128" },          .{ "hybrid_mla_q_lora_rank", "64" },
    .{ "hybrid_mla_v_head_dim", "64" }, .{ "intermediate_size", "256" },
};

fn path(a: std.mem.Allocator, tmp: t.TmpDir) ![]u8 {
    const cwd = try std.process.currentPathAlloc(io, a);
    return std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
}

/// Rows [row0, row0 + n) and inputs [k0, k0 + k) of the synthetic block-FP8 `name` [rows, cols], as Fp8.upload packs.
fn want(a: std.mem.Allocator, name: []const u8, rows: usize, cols: usize, row0: usize, n: usize, k0: usize, k: usize) !pack.Fp8 {
    const codes = try a.alloc(u8, rows * cols);
    try synth.fill(name, .f8_e4m3, &.{ rows, cols }, 0, codes);
    const inv = try a.alloc(f32, ((rows + 127) / 128) * ((cols + 127) / 128));
    try synth.fill(try std.fmt.allocPrint(a, "{s}_scale_inv", .{name}), .f32, &.{ (rows + 127) / 128, (cols + 127) / 128 }, 0, std.mem.sliceAsBytes(inv));
    const sub = try a.alloc(u8, n * k);
    for (0..n) |i| @memcpy(sub[i * k ..][0..k], codes[(row0 + i) * cols + k0 ..][0..k]);
    const out: pack.Fp8 = .{ .codes = try a.alloc(u8, fp8.padded(n) * k), .tiles = try a.alloc(f32, fp8.padded(n) * (k / fp8.group)), .n = n, .k = k };
    fp8.packCodes(out.codes, sub, n, k);
    fp8.packScalesAt(out.tiles, inv, rows, cols, row0, k0, n, k);
    return out;
}

fn expectFp8(w: pack.Fp8, got: pack.Fp8) !void {
    try t.expectEqual(w.n, got.n);
    try t.expectEqual(w.k, got.k);
    try t.expectEqualSlices(u8, w.codes, got.codes);
    try t.expectEqualSlices(f32, w.tiles, got.tiles);
}

fn bf16Of(a: std.mem.Allocator, name: []const u8, dims: []const u64) ![]u16 {
    var n: usize = 1;
    for (dims) |d| n *= d;
    const out = try a.alloc(u16, n);
    try synth.fill(name, .bf16, dims, 0, std.mem.sliceAsBytes(out));
    return out;
}

fn widened(a: std.mem.Allocator, xs: []const u16) ![]f32 {
    const out = try a.alloc(f32, xs.len);
    for (out, xs) |*o, v| o.* = @bitCast(@as(u32, v) << 16);
    return out;
}

const Folder = struct { arena: std.heap.ArenaAllocator, tmp: t.TmpDir, f: load.Folder };

fn written(edits: []const edit.Edit) !*Folder {
    const x = try t.allocator.create(Folder);
    x.arena = .init(t.allocator);
    const a = x.arena.allocator();
    x.tmp = t.tmpDir(.{});
    try load.fixture.write(t.allocator, io, x.tmp.dir, try edit.edited(a, edits), false);
    x.f = try load.open(t.allocator, io, try path(a, x.tmp));
    return x;
}

fn done(x: *Folder) void {
    x.f.close();
    x.tmp.cleanup();
    x.arena.deinit();
    t.allocator.destroy(x);
}

test "an HCA layer's attention packs as ernie5_5-layer-hca uploads it: groups, o_proj's two input halves, the compressor" {
    const x = try written(&lane_small);
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const h = c.hca;
    const hidden: usize = c.hidden;
    const hd: usize = h.head_dim;
    const ql: usize = h.q_lora;
    const grouped: usize = @as(usize, h.o_groups) * h.o_lora;
    const got = try pack.hca(a, &x.f.ck, &c, 0);
    const pre = "model.layers.0.self_attn.";
    try expectFp8(try want(a, pre ++ "linear_q_down_proj.weight", ql, hidden, 0, ql, 0, hidden), got.q_down);
    try expectFp8(try want(a, pre ++ "linear_kv_proj.weight", hd, hidden, 0, hd, 0, hidden), got.kv);
    try expectFp8(try want(a, pre ++ "linear_q_up_proj.weight", h.heads * hd, ql, 0, h.heads * hd, 0, ql), got.q_up);
    const per = h.heads / h.o_groups * hd;
    try t.expectEqual(@as(usize, h.o_groups), got.wa.len);
    for (got.wa, 0..) |g, i| try expectFp8(try want(a, pre ++ "linear_o_group_proj", grouped, per, i * h.o_lora, h.o_lora, 0, per), g);
    try expectFp8(try want(a, pre ++ "gate_proj.weight", grouped, ql, 0, grouped, 0, ql), got.gate);
    for (got.wb, 0..) |half, i| try expectFp8(try want(a, pre ++ "o_proj.weight", hidden, grouped, 0, hidden, i * grouped / 2, grouped / 2), half);
    const rq = h.heads / 2 * hd;
    for (got.q_up_ranks, 0..) |r, i| try expectFp8(try want(a, pre ++ "linear_q_up_proj.weight", h.heads * hd, ql, i * rq, rq, 0, ql), r);
    for (got.gate_ranks, 0..) |r, i| try expectFp8(try want(a, pre ++ "gate_proj.weight", grouped, ql, i * grouped / 2, grouped / 2, 0, ql), r);
    const cmp = pre ++ "core_attention.compressor.";
    const both = try a.alloc(u16, 2 * hd * hidden);
    @memcpy(both[0 .. hd * hidden], try bf16Of(a, cmp ++ "linear_wkv.weight", &.{ hd, hidden }));
    @memcpy(both[hd * hidden ..], try bf16Of(a, cmp ++ "linear_wgate.weight", &.{ hd, hidden }));
    const ckv = try a.alloc(u16, fp8.padded(2 * hd) * hidden);
    cuda.qmmf.packBf16(ckv, both, 2 * hd, hidden);
    try t.expectEqualSlices(u16, ckv, got.ckv);
    try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, pre ++ "q_layernorm.weight", &.{ql})), got.q_norm);
    try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, pre ++ "kv_layernorm.weight", &.{hd})), got.kv_norm);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, cmp ++ "norm.weight", &.{hd})), got.c_norm);
    const ape = try a.alloc(f32, 4 * hd); // compress_ratios[0] is 4
    try synth.fill(cmp ++ "ape", .f32, &.{ 4, hd }, 0, std.mem.sliceAsBytes(ape));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ape), got.ape);
    const sinks = try a.alloc(f32, h.heads);
    try synth.fill(pre ++ "core_attention.attn_sink", .f32, &.{h.heads}, 0, std.mem.sliceAsBytes(sinks));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(sinks), got.sinks);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, pre ++ "vha_postmix_U", &.{ h.heads, synth.vha_rank })), got.u);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, pre ++ "vha_postmix_V", &.{ h.heads, synth.vha_rank })), got.v);
}

test "a slice's rows and inputs are where they say: o_proj's second half is not its first, nor q_up's rows 0 its later ones" {
    const x = try written(&lane_small);
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const h = c.hca;
    const grouped: usize = @as(usize, h.o_groups) * h.o_lora;
    const pre = "model.layers.0.self_attn.";
    const second = try pack.slice(a, &x.f.ck, pre ++ "o_proj.weight", 0, c.hidden, grouped / 2, grouped / 2);
    const first = try want(a, pre ++ "o_proj.weight", c.hidden, grouped, 0, c.hidden, 0, grouped / 2);
    try t.expect(!std.mem.eql(u8, first.codes, second.codes)); // a k0 left at 0 goes red here
    const rows = h.heads / 2 * h.head_dim; // a rank's heads
    const later = try pack.slice(a, &x.f.ck, pre ++ "linear_q_up_proj.weight", rows, rows, 0, h.q_lora);
    try expectFp8(try want(a, pre ++ "linear_q_up_proj.weight", h.heads * h.head_dim, h.q_lora, rows, rows, 0, h.q_lora), later);
    const at0 = try want(a, pre ++ "linear_q_up_proj.weight", h.heads * h.head_dim, h.q_lora, 0, rows, 0, h.q_lora);
    try t.expect(!std.mem.eql(u8, at0.codes, later.codes));
}

test "inputs off the lane's groups, a slice past the tensor and a tensor of another dtype are refused" {
    const x = try written(&lane_small);
    defer done(x);
    const a = x.arena.allocator();
    const pre = "model.layers.0.self_attn.";
    try t.expectError(error.LaneShape, pack.slice(a, &x.f.ck, pre ++ "o_proj.weight", 0, 128, 0, 32));
    try t.expectError(error.LaneShape, pack.slice(a, &x.f.ck, pre ++ "o_proj.weight", 0, 128, 32, 64));
    try t.expectError(error.UnexpectedTensor, pack.slice(a, &x.f.ck, pre ++ "o_proj.weight", 1, 128, 0, 64));
    try t.expectError(error.UnexpectedTensor, pack.slice(a, &x.f.ck, pre ++ "q_layernorm.weight", 0, 1, 0, 64));
}

test "a DSA layer's attention packs as ernie5_5-layer-dsa uploads it: kv_b split by head into wk and wv in bf16" {
    const x = try written(&lane_small);
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const m = c.mla;
    const ix = c.index;
    const hidden: usize = c.hidden;
    const ql: usize = m.q_lora;
    const qh: usize = @as(usize, m.nope) + m.rope;
    const wide: usize = @as(usize, m.heads) * m.value;
    const got = try pack.dsa(a, &x.f.ck, &c, 1); // compress_ratios[1] is -2
    const pre = "model.layers.1.self_attn.";
    const ixp = pre ++ "core_attention.indexer.";
    try expectFp8(try want(a, pre ++ "q_a_proj.weight", ql, hidden, 0, ql, 0, hidden), got.q_a);
    try expectFp8(try want(a, pre ++ "kv_a_proj_with_mqa.weight", m.kv_lora + m.rope, hidden, 0, m.kv_lora + m.rope, 0, hidden), got.kv_a);
    try expectFp8(try want(a, pre ++ "q_b_proj.weight", m.heads * qh, ql, 0, m.heads * qh, 0, ql), got.q_b);
    try expectFp8(try want(a, pre ++ "gate_proj.weight", wide, ql, 0, wide, 0, ql), got.gate);
    try expectFp8(try want(a, ixp ++ "wq_b.weight", @as(usize, ix.heads) * ix.dim, ql, 0, @as(usize, ix.heads) * ix.dim, 0, ql), got.ix_q);
    for (got.wo, 0..) |half, i| try expectFp8(try want(a, pre ++ "o_proj.weight", hidden, wide, 0, hidden, i * wide / 2, wide / 2), half);
    const rq = m.heads / 2 * qh;
    for (got.q_b_ranks, 0..) |r, i| try expectFp8(try want(a, pre ++ "q_b_proj.weight", m.heads * qh, ql, i * rq, rq, 0, ql), r);
    for (got.gate_ranks, 0..) |r, i| try expectFp8(try want(a, pre ++ "gate_proj.weight", wide, ql, i * wide / 2, wide / 2, 0, ql), r);
    inline for (.{ .{ "wk.weight", ix.dim, "ix_k" }, .{ "weights_proj.weight", ix.heads, "ix_w" } }) |b| {
        const p = try a.alloc(u16, fp8.padded(b[1]) * hidden);
        cuda.qmmf.packBf16(p, try bf16Of(a, ixp ++ b[0], &.{ b[1], hidden }), b[1], hidden);
        try t.expectEqualSlices(u16, p, @field(got, b[2]));
    }
    try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, pre ++ "q_a_layernorm.weight", &.{ql})), got.q_norm);
    try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, pre ++ "kv_a_layernorm.weight", &.{m.kv_lora})), got.kv_norm);
    try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, pre ++ "core_attention.softmax_offset", &.{m.heads})), got.sinks);
    inline for (.{ .{ "k_norm.weight", "k_w" }, .{ "k_norm.bias", "k_b" } }) |b|
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, ixp ++ b[0], &.{ix.dim})), @field(got, b[1]));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, pre ++ "vha_postmix_U", &.{ m.heads, synth.vha_rank })), got.u);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, pre ++ "vha_postmix_V", &.{ m.heads, synth.vha_rank })), got.v);
    // kv_b as the gate's Weights.make dequantizes it: e4m3 times the block's scale, to fp32, rounded to bf16
    const rows: usize = @as(usize, m.heads) * (m.nope + m.value);
    const kl: usize = m.kv_lora;
    const codes = try a.alloc(u8, rows * kl);
    try synth.fill(pre ++ "kv_b_proj.weight", .f8_e4m3, &.{ rows, kl }, 0, codes);
    const bc = (kl + 127) / 128;
    const inv = try a.alloc(f32, ((rows + 127) / 128) * bc);
    try synth.fill(pre ++ "kv_b_proj.weight_scale_inv", .f32, &.{ (rows + 127) / 128, bc }, 0, std.mem.sliceAsBytes(inv));
    const wk = try a.alloc(u16, @as(usize, m.heads) * m.nope * kl);
    const wv = try a.alloc(u16, wide * kl);
    for (0..m.heads) |h| for (0..m.nope + m.value) |n| for (0..kl) |k| {
        const r = h * (m.nope + m.value) + n;
        const v = core.bf16_round.bits(@floatCast(core.quant.fp8.e4m3(codes[r * kl + k]) * inv[(r / 128) * bc + k / 128]));
        if (n < m.nope) wk[(h * m.nope + n) * kl + k] = v else wv[(h * m.value + n - m.nope) * kl + k] = v;
    };
    try t.expectEqualSlices(u16, wk, got.wk);
    try t.expectEqualSlices(u16, wv, got.wv);
}

fn f32Of(a: std.mem.Allocator, name: []const u8, dims: []const u64) ![]f32 {
    var n: usize = 1;
    for (dims) |d| n *= d;
    const out = try a.alloc(f32, n);
    try synth.fill(name, .f32, dims, 0, std.mem.sliceAsBytes(out));
    return out;
}

/// [rows][cols] read as its transpose [cols][rows], as the mHC kernels take mapping_proj and hc_head_fn.
fn transposed(a: std.mem.Allocator, m: []const f32, rows: usize, cols: usize) ![]f32 {
    const out = try a.alloc(f32, m.len);
    for (0..rows) |i| for (0..cols) |j| {
        out[j * rows + i] = m[i * cols + j];
    };
    return out;
}

test "every layer dense: the config, the written folder and each layer's SiTU-GLU, down as two input halves" {
    const x = try written(&(lane_small ++ [_]edit.Edit{.{ "first_k_dense_replace", "4" }}));
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const hidden: usize = c.hidden;
    const inter: usize = c.moe.dense_inter;
    for (0..c.layers) |l| try t.expect(c.isDense(@intCast(l)));
    for (0..c.layers) |l| {
        const got = try pack.dense(a, &x.f.ck, &c, l);
        const pre = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.", .{l});
        const n = struct {
            fn of(al: std.mem.Allocator, p: []const u8, tail: []const u8) ![]const u8 {
                return std.fmt.allocPrint(al, "{s}{s}", .{ p, tail });
            }
        }.of;
        try expectFp8(try want(a, try n(a, pre, "gate_proj.weight"), inter, hidden, 0, inter, 0, hidden), got.gate);
        try expectFp8(try want(a, try n(a, pre, "up_proj.weight"), inter, hidden, 0, inter, 0, hidden), got.up);
        for (got.down, 0..) |half, i| try expectFp8(try want(a, try n(a, pre, "down_proj.weight"), hidden, inter, 0, hidden, i * inter / 2, inter / 2), half);
        for (got.gate_ranks, got.up_ranks, 0..) |g, u, i| {
            try expectFp8(try want(a, try n(a, pre, "gate_proj.weight"), inter, hidden, i * inter / 2, inter / 2, 0, hidden), g);
            try expectFp8(try want(a, try n(a, pre, "up_proj.weight"), inter, hidden, i * inter / 2, inter / 2, 0, hidden), u);
        }
    }
}

test "an MoE layer: both routers in the lane's bf16 layout, the latent side, the shared expert split as the dense one" {
    const x = try written(&(lane_small ++ [_]edit.Edit{ .{ "moe_intermediate_size", "256" }, .{ "moe_latent_size", "128" } }));
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const hidden: usize = c.hidden;
    const m = c.moe;
    const e: usize = m.experts;
    const inter: usize = m.inter;
    var layers: usize = 0;
    for (0..c.layers) |l| if (!c.isDense(@intCast(l))) {
        layers += 1;
        const got = try pack.moe(a, &x.f.ck, &c, l);
        const pre = try std.fmt.allocPrint(a, "model.layers.{d}.block_sparse_moe.", .{l});
        const n = struct {
            fn of(al: std.mem.Allocator, p: []const u8, tail: []const u8) ![]const u8 {
                return std.fmt.allocPrint(al, "{s}{s}", .{ p, tail });
            }
        }.of;
        const both = try std.mem.concat(a, u16, &.{ try bf16Of(a, try n(a, pre, "gate.weight"), &.{ e, hidden }), try bf16Of(a, try n(a, pre, "gate.weight_1"), &.{ e, hidden }) });
        const router = try a.alloc(u16, fp8.padded(2 * e) * hidden);
        cuda.qmmf.packBf16(router, both, 2 * e, hidden);
        try t.expectEqualSlices(u16, router, got.router);
        for ([_][]const u8{ "e_score_correction_bias", "gate.routed_scaling_factor_param" }, [_][]const u8{ got.bias, got.rscale }) |tail, g| {
            const v = try a.alloc(u8, e * 4);
            try synth.fill(try n(a, pre, tail), .f32, &.{e}, 0, v);
            try t.expectEqualSlices(u8, v, g);
        }
        try expectFp8(try want(a, try n(a, pre, "fc1_latent_proj.weight"), m.latent, hidden, 0, m.latent, 0, hidden), got.fc1);
        try expectFp8(try want(a, try n(a, pre, "fc2_latent_proj.weight"), hidden, m.latent, 0, hidden, 0, m.latent), got.fc2);
        try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, try n(a, pre, "latent_norm.weight"), &.{m.latent})), got.latent_norm);
        try expectFp8(try want(a, try n(a, pre, "shared_experts.w1.weight"), inter, hidden, 0, inter, 0, hidden), got.s_gate);
        try expectFp8(try want(a, try n(a, pre, "shared_experts.w3.weight"), inter, hidden, 0, inter, 0, hidden), got.s_up);
        for (got.s_down, 0..) |half, i| try expectFp8(try want(a, try n(a, pre, "shared_experts.w2.weight"), hidden, inter, 0, hidden, i * inter / 2, inter / 2), half);
        for (got.s_gate_ranks, got.s_up_ranks, 0..) |g, u, i| {
            try expectFp8(try want(a, try n(a, pre, "shared_experts.w1.weight"), inter, hidden, i * inter / 2, inter / 2, 0, hidden), g);
            try expectFp8(try want(a, try n(a, pre, "shared_experts.w3.weight"), inter, hidden, i * inter / 2, inter / 2, 0, hidden), u);
        }
        for (0..e) |ex| for ([3]pack.Mat{ .w1, .w3, .w2 }) |mat| {
            const s = try pack.expert(&x.f.ck, &c, l, ex, mat);
            const rows: u64 = if (mat == .w2) m.latent else m.inter;
            const k: u64 = if (mat == .w2) m.inter else m.latent;
            const name = try std.fmt.allocPrint(a, "{s}experts.{d}.{s}.weight", .{ pre, ex, @tagName(mat) });
            const codes = try a.alloc(u8, rows * k / 2);
            try synth.fill(name, .i8, &.{ rows, k / 2 }, 0, codes);
            const scales = try a.alloc(u8, rows * k / 32);
            try synth.fill(try n(a, name, "_scale_inv"), .f8_e8m0, &.{ rows, k / 32 }, 0, scales);
            try t.expectEqualSlices(u8, codes, s.codes);
            try t.expectEqualSlices(u8, scales, s.scales);
        };
    };
    try t.expect(layers > 0);
}

test "a layer's two hyper connections: mapping_proj turned to [mixes][streams x hidden], the side's norm as stored" {
    const x = try written(&lane_small);
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const s: usize = c.hc.streams;
    const wide = s * c.hidden;
    const mixes = 2 * s + s * s;
    inline for (.{ .{ .attention, "self_attention_hyper_connection", "input_layernorm" }, .{ .mlp, "mlp_hyper_connection", "post_attention_layernorm" } }) |side| {
        const got = try pack.hyper(a, &x.f.ck, &c, 2, side[0]);
        const pre = "model.layers.2." ++ side[1] ++ ".";
        try t.expectEqualSlices(f32, try transposed(a, try f32Of(a, pre ++ "mapping_proj.weight", &.{ wide, mixes }), wide, mixes), got.fnw);
        inline for (.{ "pre", "post", "res" }, 0..) |m, i| try t.expectEqual((try f32Of(a, pre ++ "alpha_" ++ m, &.{1}))[0], got.scale[i]);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try f32Of(a, pre ++ "bias", &.{mixes})), got.base);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, "model.layers.2." ++ side[2] ++ ".weight", &.{c.hidden})), got.norm);
        try t.expectEqual(@as(usize, 0), got.fnb.len); // only layer 0's attention side is a broadcast
    }
    // layer 0's attention side: fnb, the 4 stream blocks of the turned mapping added in fp32, s = 0 .. in order
    const h0 = try pack.hyper(a, &x.f.ck, &c, 0, .attention);
    const turned0 = try transposed(a, try f32Of(a, "model.layers.0.self_attention_hyper_connection.mapping_proj.weight", &.{ wide, mixes }), wide, mixes);
    const fnb = try a.alloc(f32, mixes * c.hidden);
    for (0..mixes) |m| for (0..c.hidden) |d| {
        var acc: f32 = 0;
        for (0..s) |j| acc += turned0[m * wide + j * c.hidden + d];
        fnb[m * c.hidden + d] = acc;
    };
    try t.expectEqualSlices(f32, fnb, h0.fnb);
}

test "the model's ends: embedding and head as stored, the norm widened, MultiMax's bf16 pieces, the streams' fold" {
    const x = try written(&lane_small);
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const s: usize = c.hc.streams;
    const got = try pack.ends(a, &x.f.ck, &c);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, "model.embed_tokens.weight", &.{ c.vocab, c.hidden })), got.embed);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, "lm_head.weight", &.{ c.vocab, c.hidden })), got.head);
    try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, "model.norm.weight", &.{c.hidden})), got.norm);
    const ranges = try bf16Of(a, "model.lm_head.multimax_ranges", &.{synth.multimax_pieces});
    const ts = try bf16Of(a, "model.lm_head.multimax_ts", &.{synth.multimax_pieces});
    try t.expectEqualSlices(u16, ranges, &got.ranges);
    try t.expectEqualSlices(u16, ts, &got.ts);
    const fold = "model.mhc_contract.hc_head_";
    try t.expectEqualSlices(f32, try transposed(a, try f32Of(a, fold ++ "fn", &.{ s * c.hidden, s }), s * c.hidden, s), got.fold_fnw);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try f32Of(a, fold ++ "base", &.{s})), got.fold_base);
    try t.expectEqual((try f32Of(a, fold ++ "scale", &.{1}))[0], got.fold_scale);
}

test "scale tiles follow row0 and k0 into a second 128-wide block, in every layer whose two blocks differ" {
    const x = try written(&lane_small);
    defer done(x);
    const a = x.arena.allocator();
    var seen = [2]usize{ 0, 0 }; // rows, inputs
    for (0..x.f.config.layers) |l| {
        inline for (.{ .{ "gate_proj", 0 }, .{ "o_proj", 1 } }) |p| {
            const name = try std.fmt.allocPrint(a, "model.layers.{d}.self_attn." ++ p[0] ++ ".weight", .{l});
            const shape = (try x.f.ck.get(name)).shape;
            const br = (shape[0] + 127) / 128;
            const bc = (shape[1] + 127) / 128;
            const inv = try f32Of(a, try std.fmt.allocPrint(a, "{s}_scale_inv", .{name}), &.{ br, bc });
            // the fill gives each block one of two scales, and equal blocks would hide an offset
            if (inv[0] != inv[if (p[1] == 0) bc else 1]) {
                seen[p[1]] += 1;
                const r0: usize = if (p[1] == 0) 128 else 0;
                const k0: usize = if (p[1] == 1) 128 else 0;
                const n = shape[0] - r0;
                const k = shape[1] - k0;
                try expectFp8(try want(a, name, shape[0], shape[1], r0, n, k0, k), try pack.slice(a, &x.f.ck, name, r0, n, k0, k));
            }
        }
    }
    try t.expect(seen[0] > 0 and seen[1] > 0);
}

/// lane_small with a Markov rank the lane's bf16 layout takes (a whole group of inputs).
const draft_small = lane_small ++ [_]edit.Edit{.{ "dspark_markov_rank", "64" }};

test "a draft layer's names follow the target's: model.mtp.{j}. for layer c.layers + j" {
    const x = try written(&draft_small);
    defer done(x);
    const c = x.f.config;
    var buf: [96]u8 = undefined;
    try t.expectEqualStrings("model.layers.3.self_attn.", try pack.at(&buf, &c, 3, "self_attn."));
    try t.expectEqualStrings("model.mtp.0.self_attn.", try pack.at(&buf, &c, c.layers, "self_attn."));
    try t.expectEqualStrings("model.mtp.1.mlp_hyper_connection.", try pack.at(&buf, &c, c.layers + 1, "mlp_hyper_connection."));
}

test "a draft layer's attention packs as an HCA layer's from model.mtp.{j}., without a compressor" {
    const x = try written(&draft_small);
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const h = c.hca;
    const hidden: usize = c.hidden;
    const hd: usize = h.head_dim;
    const ql: usize = h.q_lora;
    const grouped: usize = @as(usize, h.o_groups) * h.o_lora;
    const got = try pack.hca(a, &x.f.ck, &c, c.layers + 1);
    const pre = "model.mtp.1.self_attn.";
    try expectFp8(try want(a, pre ++ "linear_q_down_proj.weight", ql, hidden, 0, ql, 0, hidden), got.q_down);
    try expectFp8(try want(a, pre ++ "linear_kv_proj.weight", hd, hidden, 0, hd, 0, hidden), got.kv);
    for (got.wb, 0..) |half, i| try expectFp8(try want(a, pre ++ "o_proj.weight", hidden, grouped, 0, hidden, i * grouped / 2, grouped / 2), half);
    try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, pre ++ "kv_layernorm.weight", &.{hd})), got.kv_norm);
    try t.expect(got.ckv.len == 0 and got.c_norm.len == 0 and got.ape.len == 0);
    // planted: the target's HCA layer 0 is another tensor
    const target = try pack.hca(a, &x.f.ck, &c, 0);
    try t.expect(!std.mem.eql(u8, target.kv.codes, got.kv.codes));
}

test "the draft's first layer folds its attention side's stream blocks as layer 0 does; its later layers do not" {
    const x = try written(&draft_small);
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const s: usize = c.hc.streams;
    const wide = s * c.hidden;
    const first = try pack.hyper(a, &x.f.ck, &c, c.layers, .attention);
    try t.expectEqual(first.fnw.len / wide * c.hidden, first.fnb.len);
    for (0..first.fnw.len / wide) |m| for (0..c.hidden) |d| {
        var acc: f32 = 0;
        for (0..s) |j| acc += first.fnw[m * wide + j * c.hidden + d];
        try t.expectEqual(acc, first.fnb[m * c.hidden + d]);
    };
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, "model.mtp.0.input_layernorm.weight", &.{c.hidden})), first.norm);
    try t.expectEqual(@as(usize, 0), (try pack.hyper(a, &x.f.ck, &c, c.layers + 1, .attention)).fnb.len);
    try t.expectEqual(@as(usize, 0), (try pack.hyper(a, &x.f.ck, &c, c.layers, .mlp)).fnb.len);
}

test "the draft's ends: the taps' projection, the Markov head's w1 turned by token and w2 in the lane's layout" {
    const x = try written(&draft_small);
    defer done(x);
    const a = x.arena.allocator();
    const c = x.f.config;
    const hidden: usize = c.hidden;
    const v: usize = c.vocab;
    const r: usize = c.dspark.rank;
    const taps: usize = c.dspark.taps_n;
    const e = try pack.draftEnds(a, &x.f.ck, &c);
    try expectFp8(try want(a, "model.mtp.feature_projection.weight", hidden, taps * hidden, 0, hidden, 0, taps * hidden), e.proj);
    try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, "model.mtp.feature_norm.weight", &.{hidden})), e.proj_norm);
    try t.expectEqualSlices(f32, try widened(a, try bf16Of(a, "model.mtp.norm.weight", &.{hidden})), e.norm);
    const w1 = try bf16Of(a, "model.mtp.markov_head.markov_w1.weight", &.{ r, v });
    for (0..v) |tok| for (0..r) |i| try t.expectEqual(w1[i * v + tok], e.w1[tok * r + i]);
    const w2 = try a.alloc(u16, fp8.padded(v) * r);
    cuda.qmmf.packBf16(w2, try bf16Of(a, "model.mtp.markov_head.markov_w2.weight", &.{ v, r }), v, r);
    try t.expectEqualSlices(u16, w2, e.w2);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try bf16Of(a, "model.mtp.confidence_head.projection.weight", &.{ 1, hidden + r })), e.confidence);
    const target = try pack.ends(a, &x.f.ck, &c);
    try t.expect(!std.mem.eql(f32, target.fold_fnw, e.fold_fnw)); // planted: the target's fold is another tensor
}
