//! Transcribe's language model: NeMo's bf16 tensors as published, routed experts as x @ W, the shared one nn.Linear.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const W = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");
const modelopt = @import("cuda_modelopt.zig");
const Config = @import("config.zig").Config;
const draft_ids = @import("draft_ids.zig");
const host4 = core.affine4_host;

const Loader = W.Loader;
const Tensor = core.checkpoint.Tensor;
const Bf16 = cuda.experts.Bf16Experts;

fn name(buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args);
}

/// Every TE `_extra_state` (empty bytes beside a projection) marked as used: there is nothing in them to read.
pub fn skipExtraState(ck: *core.Checkpoint) !void {
    for (ck.files.items) |*f| for (f.names.keys()) |k| {
        if (std.mem.endsWith(u8, k, "._extra_state")) try ck.used.put(ck.gpa, k, {});
    };
}

/// A MoE layer: the bf16 router, its fp32 bias, routed experts and the shared expert's halves as experts E and E + 1.
pub fn moe(L: *Loader, ck: *core.Checkpoint, label: []const u8, pre: []const u8, c: Config) !W.MoE {
    var a: [128]u8 = undefined;
    var b: [192]u8 = undefined;
    const r = try modelopt.router(L, try name(&a, "{s}.router", .{label}), try ck.get(try name(&b, "{s}gate.weight", .{pre})), c);
    const bias = try ck.expect(try name(&b, "{s}gate.e_score_correction_bias", .{pre}), .f32, &.{c.experts});
    return .{ .router = r, .bias = try L.raw(try name(&a, "{s}.bias", .{label}), bias), .experts = try experts(L, ck, label, pre, c) };
}

fn experts(L: *Loader, ck: *core.Checkpoint, label: []const u8, pre: []const u8, c: Config) !kern.Experts {
    const k = &(L.ops.k.bf16x orelse return error.Bf16ExpertsNotLoaded);
    const E = c.experts;
    const w = c.expert_width;
    const D = c.hidden;
    var layer: kern.Experts = .{ .format = .bf16, .up = 0, .down = 0, .width = w, .dims = D, .experts = E + 2, .relu2 = true };
    var a: [128]u8 = undefined;
    var b: [192]u8 = undefined;
    for ([2]bool{ true, false }) |up| {
        const n = if (up) w else D;
        const kk = if (up) D else w;
        const routed = try ck.expect(try name(&b, "{s}experts.{s}", .{ pre, if (up) "gate_and_up_projs" else "down_projs" }), .bf16, &.{ E, kk, n });
        const shared = if (up)
            try ck.expect(try name(&b, "{s}shared_experts.up_proj.weight", .{pre}), .bf16, &.{ 2 * w, D })
        else
            try ck.expect(try name(&b, "{s}shared_experts.down_proj.weight", .{pre}), .bf16, &.{ D, 2 * w });
        const base = try L.tmp(routed.bytes.len + shared.bytes.len);
        try L.src.upload(base, routed.bytes);
        try L.src.upload(base + routed.bytes.len, shared.bytes);
        const out = try L.alloc(try name(&a, "{s}.experts.{s}", .{ label, if (up) "up" else "down" }), Bf16.bytes(E + 2, n, kk));
        try L.src.flush();
        const s = L.ops.s;
        const one = Bf16.bytes(1, n, kk);
        try k.pack(s, base, .{ .stride = kk * n, .ld = n, .in_out = true }, out, E, n, kk);
        const sh = base + routed.bytes.len;
        for (0..2) |h| {
            const from: Bf16.Source = if (up) .{ .ld = D, .n0 = h * w, .in_out = false } else .{ .ld = 2 * w, .k0 = h * w, .in_out = false };
            try k.pack(s, sh, from, out + (E + h) * one, 1, n, kk);
        }
        if (up) layer.up = out else layer.down = out;
    }
    return layer;
}

pub fn mtp4BitEnabled() !bool {
    return @import("sys").environment.read(bool, "TF_NEMOTRON_SALM_MTP_4BIT", false);
}

/// Transpose one BF16 `[kk, n]` expert slice into row-major f32 `[n, kk]` ready for affine-4 quantization.
fn transposeBf16ToF32(raw_bf16: []const u8, values: []f32, n: usize, kk: usize) void {
    for (0..n) |r| {
        for (0..kk) |c| {
            const bits = std.mem.readInt(u16, raw_bf16[2 * (c * n + r) ..][0..2], .little);
            values[r * kk + c] = host4.f32of(bits);
        }
    }
}

/// NeMo's BF16 `[E, kk, n]` expert stack transposed to `[E * n, kk]` and quantized to affine-4 (group 64).
fn transposedExperts4(L: *Loader, t: Tensor, E: usize, n: usize, kk: usize) ![3]Tensor {
    if (kk % host4.group != 0) return error.UnexpectedTensor;
    const per = n * kk;
    const raw = try L.gpa.alloc(u8, E * per * 2);
    defer L.gpa.free(raw);
    try L.src.read(raw, t.bytes);
    const values = try L.gpa.alloc(f32, per);
    defer L.gpa.free(values);
    const words = try L.keep(u32, E * per / 8);
    const sc = try L.keep(u16, E * per / host4.group);
    const bi = try L.keep(u16, E * per / host4.group);
    for (0..E) |e| {
        const off = e * per * 2;
        transposeBf16ToF32(raw[off..][0 .. per * 2], values, n, kk);
        for (values) |v| if (!std.math.isFinite(v)) return error.NonFiniteBf16Weight;
        host4.quantize(
            values,
            words[e * per / 8 ..][0 .. per / 8],
            sc[e * per / host4.group ..][0 .. per / host4.group],
            bi[e * per / host4.group ..][0 .. per / host4.group],
        );
    }
    return .{
        W.made(.u32, E * n, kk / 8, std.mem.sliceAsBytes(words)),
        W.made(.bf16, E * n, kk / host4.group, std.mem.sliceAsBytes(sc)),
        W.made(.bf16, E * n, kk / host4.group, std.mem.sliceAsBytes(bi)),
    };
}

/// MTP head as stored or opt-in affine-4 (`TF_NEMOTRON_SALM_MTP_4BIT=1`), keeping BF16 target weights intact.
pub fn mtp(L: *Loader, ck: *core.Checkpoint, c: Config) !void {
    const p0 = "mtp.layers.0.";
    const p1 = "mtp.layers.1.mixer.";
    const att = p0 ++ "mixer.";
    if (try mtp4BitEnabled()) {
        const qkv = [3][3]Tensor{
            try modelopt.one4(L, ck, att, "q_proj"),
            try modelopt.one4(L, ck, att, "k_proj"),
            try modelopt.one4(L, ck, att, "v_proj"),
        };
        const E = c.experts;
        const w = c.expert_width;
        const D = c.hidden;
        const e = E + 2;
        const up_t = try ck.expect(p1 ++ "experts.gate_and_up_projs", .bf16, &.{ E, D, w });
        const dn_t = try ck.expect(p1 ++ "experts.down_projs", .bf16, &.{ E, w, D });
        const s_up = try modelopt.one4(L, ck, p1, "shared_experts.up_proj");
        const s_down = try modelopt.one4(L, ck, p1, "shared_experts.down_proj");
        L.w.mtp = .{
            .enorm = try L.raw("mtp.enorm", try ck.expect(p0 ++ "enorm.weight", .bf16, &.{D})),
            .hnorm = try L.raw("mtp.hnorm", try ck.expect(p0 ++ "hnorm.weight", .bf16, &.{D})),
            .eh_proj = .{ .affine4 = try L.tile("mtp.eh_proj", &.{try modelopt.one4(L, ck, p0, "eh_proj")}) },
            .attn_norm = try L.raw("mtp.attn_norm", try ck.expect(p0 ++ "norm.weight", .bf16, &.{D})),
            .attn = .{
                .qkv = .{ .affine4 = try L.tile("mtp.attn.qkv", &qkv) },
                .o = .{ .affine4 = try L.tile("mtp.attn.o", &.{try modelopt.one4(L, ck, att, "o_proj")}) },
            },
            .moe_norm = try L.raw("mtp.moe_norm", try ck.expect("mtp.layers.1.norm.weight", .bf16, &.{D})),
            .moe = .{
                .router = try modelopt.router(L, "mtp.moe.router", try ck.get(p1 ++ "gate.weight"), c),
                .bias = try L.raw("mtp.moe.bias", try ck.expect(p1 ++ "gate.e_score_correction_bias", .f32, &.{E})),
                .experts = .{
                    .format = .affine4,
                    .up = try L.packExperts("mtp.moe.experts.up", try transposedExperts4(L, up_t, E, w, D), s_up, false, e, w, D),
                    .down = try L.packExperts("mtp.moe.experts.down", try transposedExperts4(L, dn_t, E, D, w), s_down, true, e, D, w),
                    .experts = e,
                    .width = w,
                    .dims = D,
                },
            },
            .final_norm = try L.raw("mtp.final_norm", try ck.expect("mtp.layers.1.final_layernorm.weight", .bf16, &.{D})),
        };
        return draftHead(L, ck, c);
    }
    L.w.mtp = .{
        .enorm = try L.raw("mtp.enorm", try ck.expect(p0 ++ "enorm.weight", .bf16, &.{c.hidden})),
        .hnorm = try L.raw("mtp.hnorm", try ck.expect(p0 ++ "hnorm.weight", .bf16, &.{c.hidden})),
        .eh_proj = try modelopt.dense(L, ck, "mtp.eh_proj", &.{p0 ++ "eh_proj"}),
        .attn_norm = try L.raw("mtp.attn_norm", try ck.expect(p0 ++ "norm.weight", .bf16, &.{c.hidden})),
        .attn = .{ .qkv = try modelopt.dense(L, ck, "mtp.attn.qkv", &.{ att ++ "q_proj", att ++ "k_proj", att ++ "v_proj" }), .o = try modelopt.dense(L, ck, "mtp.attn.o", &.{att ++ "o_proj"}) },
        .moe_norm = try L.raw("mtp.moe_norm", try ck.expect("mtp.layers.1.norm.weight", .bf16, &.{c.hidden})),
        .moe = try moe(L, ck, "mtp.moe", p1, c),
        .final_norm = try L.raw("mtp.final_norm", try ck.expect("mtp.layers.1.final_layernorm.weight", .bf16, &.{c.hidden})),
    };
    try draftHead(L, ck, c);
}

/// head_rows: lm_head's bf16 rows for the draft ids, packed as a head of their own.
fn draftHead(L: *Loader, ck: *core.Checkpoint, c: Config) !void {
    const m = if (L.ops.k.modelopt) |*x| x else return error.ModeloptNotLoaded;
    const ids = try draft_ids.load(L.gpa, c.vocab);
    defer L.gpa.free(ids);
    const p = try modelopt.part(ck, "lm_head");
    if (p.kind != .bf16 or p.n != c.vocab or p.k != c.hidden) return error.UnexpectedTensor;
    const host = try L.staging(ids.len * p.k * 2);
    try W.gatherRows(L, p.w, ids, host);
    if (try modelopt.headFp8Enabled()) {
        L.w.draft_head = try modelopt.bf16ToFp8(L, "draft_head", host, ids.len, p.k);
    } else {
        const base = try L.tmp(host.len);
        try L.ops.upload(base, host);
        const out = try L.alloc("draft_head.weight", cuda.modelopt.padded(ids.len) * p.k * 2);
        try m.pack.bf16Lane(L.ops.s, base, out, ids.len, p.k);
        L.w.draft_head = .{ .bf16 = cuda.modelopt.bf16Weight(out, ids.len, p.k) };
    }
    try W.draftIds(L, ids);
    if (try @import("sys").environment.read(bool, "TF_NEMOTRON_SALM_DRAFT_COVERAGE", false)) {
        L.w.draft_coverage = try .init(L.gpa, c.vocab, ids);
    }
}

/// ModelOpt HF Transcribe FP8 MTP head (`llm.mtp.*`): affine-4 projections/experts and bf16/FP8 draftHead.
pub fn fp8Mtp(L: *Loader, ck: *core.Checkpoint, c: Config) !void {
    if (!try mtp4BitEnabled()) return error.HfSalmMtpRequires4Bit;
    const p0 = "llm.mtp.layers.0.";
    const p1 = "llm.mtp.layers.1.mixer.";
    const att = p0 ++ "mixer.";
    const qkv = [3][3]Tensor{
        try modelopt.one4(L, ck, att, "q_proj"),
        try modelopt.one4(L, ck, att, "k_proj"),
        try modelopt.one4(L, ck, att, "v_proj"),
    };
    const e = c.experts + 2;
    const s_up = try modelopt.one4(L, ck, p1, "shared_experts.up_proj");
    const s_down = try modelopt.one4(L, ck, p1, "shared_experts.down_proj");
    const moe_layer: W.MoE = .{
        .router = try modelopt.router(L, "mtp.moe.router", try ck.get(p1 ++ "gate.weight"), c),
        .bias = try L.raw("mtp.moe.bias", try ck.expect(p1 ++ "gate.e_score_correction_bias", .f32, &.{c.experts})),
        .experts = .{
            .format = .affine4,
            .up = try L.packExperts("mtp.moe.experts.up", try modelopt.stack4(L, ck, "{s}experts.{d}.up_proj", p1, c.experts, c.expert_width, c.hidden), s_up, false, e, c.expert_width, c.hidden),
            .down = try L.packExperts("mtp.moe.experts.down", try modelopt.stack4(L, ck, "{s}experts.{d}.down_proj", p1, c.experts, c.hidden, c.expert_width), s_down, true, e, c.hidden, c.expert_width),
            .experts = e,
            .width = c.expert_width,
            .dims = c.hidden,
        },
    };
    L.w.mtp = .{
        .enorm = try L.raw("mtp.enorm", try ck.expect(p0 ++ "enorm.weight", .bf16, &.{c.hidden})),
        .hnorm = try L.raw("mtp.hnorm", try ck.expect(p0 ++ "hnorm.weight", .bf16, &.{c.hidden})),
        .eh_proj = .{ .affine4 = try L.tile("mtp.eh_proj", &.{try modelopt.one4(L, ck, p0, "eh_proj")}) },
        .attn_norm = try L.raw("mtp.attn_norm", try ck.expect(p0 ++ "norm.weight", .bf16, &.{c.hidden})),
        .attn = .{
            .qkv = .{ .affine4 = try L.tile("mtp.attn.qkv", &qkv) },
            .o = .{ .affine4 = try L.tile("mtp.attn.o", &.{try modelopt.one4(L, ck, att, "o_proj")}) },
        },
        .moe_norm = try L.raw("mtp.moe_norm", try ck.expect("llm.mtp.layers.1.norm.weight", .bf16, &.{c.hidden})),
        .moe = moe_layer,
        .final_norm = try L.raw("mtp.final_norm", try ck.expect("llm.mtp.layers.1.final_layernorm.weight", .bf16, &.{c.hidden})),
    };
    try draftHead(L, ck, c);
}

test "salm: transposeBf16ToF32 maps [kk, n] to row-major [n, kk]" {
    var raw: [6 * 2]u8 = undefined; // kk=2, n=3
    const src = [_]f32{ 1, 2, 3, 4, 5, 6 }; // k0=[1,2,3], k1=[4,5,6]
    for (src, 0..) |v, i| std.mem.writeInt(u16, raw[2 * i ..][0..2], host4.bf16of(v), .little);
    var dst: [6]f32 = undefined;
    transposeBf16ToF32(&raw, &dst, 3, 2);
    try std.testing.expectEqualSlices(f32, &.{ 1, 4, 2, 5, 3, 6 }, &dst);
}
