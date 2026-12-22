//! NVIDIA ModelOpt checkpoints: each projection FP8, NVFP4 or bf16 as its tensors say; the bf16 MTP head made 4-bit.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const W = @import("cuda_weights.zig");
const kern = @import("cuda_kernels.zig");
const Config = @import("config.zig").Config;
const draft_ids = @import("draft_ids.zig");
const shared_bf16 = @import("cuda_shared_bf16.zig");
const host4 = core.affine4_host;

const Loader = W.Loader;
const Tensor = core.checkpoint.Tensor;
const Nvfp4Experts = cuda.experts.Nvfp4Experts;

pub const Kind = enum { nvfp4, fp8, bf16, q8_0, iq2xxs };

/// Bytes and weights of one ggml block: Q8_0 34 per 32, IQ2_XXS 66 per 256.
fn ggmlBlock(k: Kind) [2]usize {
    return switch (k) {
        .q8_0 => .{ 34, 32 },
        .iq2xxs => .{ 66, 256 },
        else => unreachable,
    };
}

fn kindOf(t: Tensor) !Kind {
    // ggml blocks (Bolt): [rows, blocks, block bytes]; NVFP4 packs pairs as [rows, k / 2]
    if (t.dtype == .u8 and t.rank == 3) return switch (t.dim(2)) {
        34 => .q8_0,
        66 => .iq2xxs,
        else => error.UnsupportedQuantization,
    };
    return switch (t.dtype) {
        .u8 => .nvfp4,
        .f8_e4m3 => .fp8,
        .bf16 => .bf16,
        else => error.UnsupportedQuantization,
    };
}

/// A part's weight, e4m3 block scales (NVFP4), fp32 scale (weight_scale_2 or weight_scale) and input_scale (act).
pub const Part = struct { w: Tensor, blocks: ?Tensor = null, scale: f32 = 1.0, act: f32 = 0, kind: Kind, n: usize, k: usize };

fn name(buf: []u8, comptime fmt: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args);
}

/// An fp32 tensor of one element, read through the map (a few bytes; the loader's O_DIRECT reads are for bulk).
fn scalar(ck: *core.Checkpoint, n: []const u8) !f32 {
    const t = try ck.get(n);
    if (t.dtype != .f32 or t.bytes.len != 4) return error.UnexpectedTensor;
    const v: f32 = @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
    if (!std.math.isFinite(v)) return error.NonFiniteFp8Scale;
    return v;
}

/// `{pre}.weight` and its scales by the weight's dtype, its static input scale (act); FP8 cache scales set aside.
pub fn part(ck: *core.Checkpoint, pre: []const u8) !Part {
    var buf: [192]u8 = undefined;
    const w = try ck.get(try name(&buf, "{s}.weight", .{pre}));
    if (w.rank != 2 and w.rank != 3) return error.UnexpectedTensor;
    // the KV cache stays bf16; the input scale is read for the checkpoint's math (--precision checkpoint)
    var act: f32 = 0;
    for ([_][]const u8{ "input_scale", "k_scale", "v_scale" }) |extra| {
        const n = try name(&buf, "{s}.{s}", .{ pre, extra });
        if (!ck.has(n)) continue;
        if (extra[0] == 'i') act = try scalar(ck, n) else _ = try ck.get(n);
    }
    const kind = try kindOf(w);
    if ((w.rank == 3) != (kind == .q8_0 or kind == .iq2xxs)) return error.UnexpectedTensor;
    const k = switch (kind) {
        .nvfp4 => w.dim(1) * 2,
        .q8_0, .iq2xxs => w.dim(1) * ggmlBlock(kind)[1],
        else => w.dim(1),
    };
    var p: Part = .{ .w = w, .act = act, .kind = kind, .n = w.dim(0), .k = k };
    switch (kind) {
        .bf16, .q8_0, .iq2xxs => {},
        .fp8 => p.scale = try scalar(ck, try name(&buf, "{s}.weight_scale", .{pre})),
        .nvfp4 => {
            p.blocks = try ck.expect(try name(&buf, "{s}.weight_scale", .{pre}), .f8_e4m3, &.{ p.n, p.k / 16 });
            p.scale = try scalar(ck, try name(&buf, "{s}.weight_scale_2", .{pre}));
        },
    }
    return p;
}

fn kernels(L: *Loader) !*const kern.Modelopt {
    return if (L.ops.k.modelopt) |*m| m else error.ModeloptNotLoaded;
}

/// Row-stacked parts (one projection, or q, k, v) of one kind and one scale as a lane weight, packed on the GPU.
pub fn dense(L: *Loader, ck: *core.Checkpoint, label: []const u8, prefixes: []const []const u8) !kern.QLinear {
    const m = try kernels(L);
    var parts: [3]Part = undefined;
    var n: usize = 0;
    for (prefixes, 0..) |pre, i| {
        parts[i] = try part(ck, pre);
        n += parts[i].n;
    }
    const first = parts[0];
    for (parts[0..prefixes.len]) |p| if (p.kind != first.kind or p.scale != first.scale or p.k != first.k) return error.MixedQuantization;
    // the checkpoint's math: e4m3 rows by the input scale every part of an FP8 projection shares
    const act: f32 = if (L.ops.k.ck != null and first.kind == .fp8) first.act else 0;
    if (act != 0) for (parts[0..prefixes.len]) |p| if (p.act != act) return error.MixedQuantization;
    if (L.ops.k.ck != null and first.kind == .fp8 and act == 0) return error.NoInputScale;
    const k = first.k;
    if (k % 64 != 0) return error.UnexpectedTensor;
    var buf: [128]u8 = undefined;
    const s = L.ops.s;
    switch (first.kind) {
        .q8_0, .iq2xxs => return ggmlDense(L, label, parts[0..prefixes.len], n, k),
        .bf16, .fp8 => {
            const size: usize = if (first.kind == .bf16) 2 else 1;
            const base = try L.tmp(n * k * size);
            var at: usize = 0;
            for (parts[0..prefixes.len]) |p| {
                try L.src.upload(base + at, p.w.bytes);
                at += p.w.bytes.len;
            }
            const out = try L.alloc(try name(&buf, "{s}.weight", .{label}), cuda.modelopt.padded(n) * k * size);
            try L.src.flush();
            if (first.kind == .bf16) {
                try m.pack.bf16Lane(s, base, out, n, k);
                return .{ .bf16 = cuda.modelopt.bf16Weight(out, n, k) };
            }
            try m.pack.fp8Lane(s, base, out, n, k);
            var w = cuda.modelopt.fp8Weight(out, first.scale, n, k);
            w.act = act;
            return .{ .fp8 = w };
        },
        .nvfp4 => {
            const codes = n * k / 2;
            const base = try L.tmp(codes + n * k / 16);
            var at = [2]usize{ 0, codes };
            for (parts[0..prefixes.len]) |p| for ([2]Tensor{ p.w, p.blocks.? }, &at) |t, *o| {
                try L.src.upload(base + o.*, t.bytes);
                o.* += t.bytes.len;
            };
            const words = try L.alloc(try name(&buf, "{s}.weight", .{label}), cuda.modelopt.padded(n) * k / 2);
            const tiles = try L.alloc(try name(&buf, "{s}.scales", .{label}), cuda.modelopt.padded(n) * k / 16);
            try L.src.flush();
            try m.pack.fp4Lane(s, base, base + codes, words, tiles, n, k);
            return .{ .nvfp4 = cuda.nvfp4.weight(words, tiles, first.scale, n, k) };
        },
    }
}

/// Row-stacked ggml parts (q, k, v: rows after rows) uploaded as stored, then tiled on the GPU (a byte permutation).
fn ggmlDense(L: *Loader, label: []const u8, parts: []const Part, n: usize, k: usize) !kern.QLinear {
    const g = try ggmlKernels(L);
    const kind = parts[0].kind;
    const base = try L.tmp(n * k / ggmlBlock(kind)[1] * ggmlBlock(kind)[0]);
    var at: usize = 0;
    for (parts) |p| {
        try L.src.upload(base + at, p.w.bytes);
        at += p.w.bytes.len;
    }
    var buf: [128]u8 = undefined;
    const gk: cuda.ggml.Kind = if (kind == .q8_0) .q8_0 else .iq2xxs;
    const out = try L.alloc(try name(&buf, "{s}.weight", .{label}), cuda.ggml.bytes(gk, n, k));
    try L.src.flush();
    try g.pack(L.ops.s, gk, base, out, n, k, 1);
    return if (kind == .q8_0) .{ .q8_0 = cuda.ggml.q8Weight(out, n, k) } else .{ .iq2xxs = cuda.ggml.iq2Weight(out, n, k) };
}

fn ggmlKernels(L: *Loader) !*const cuda.ggml.Kernels {
    return if (L.ops.k.ggml) |*g| g else error.GgmlNotLoaded;
}

/// IQ2_XXS grouped experts from `count` tensors named by `names`, [n, k] each, uploaded back to back and tiled.
fn iq2Experts(L: *Loader, ck: *core.Checkpoint, label: []const u8, count: usize, n: usize, k: usize, names: anytype) !u64 {
    const g = try ggmlKernels(L);
    const one = n * k / 256 * 66;
    const base = try L.tmp(count * one);
    var b: [192]u8 = undefined;
    for (0..count) |i| {
        const p = try part(ck, try names.at(&b, i));
        if (p.kind != .iq2xxs or p.n != n or p.k != k) {
            std.log.err("{s}: {t} [{d}, {d}], expected IQ2_XXS [{d}, {d}]", .{ try names.at(&b, i), p.kind, p.n, p.k, n, k });
            return error.UnexpectedTensor;
        }
        try L.src.upload(base + i * one, p.w.bytes);
    }
    const out = try L.alloc(label, cuda.ggml.bytes(.iq2xxs, n, k) * count);
    try L.src.flush();
    try g.pack(L.ops.s, .iq2xxs, base, out, n, k, count);
    return out;
}

/// A LatentMoE layer (Bolt): router and bias, fc1/fc2_latent_proj, latent IQ2_XXS experts, full-width shared expert.
pub fn latent(L: *Loader, ck: *core.Checkpoint, label: []const u8, pre: []const u8, c: Config, layer: usize) !W.MoE {
    const lm = c.layerMoe(layer);
    const E = lm.experts;
    const Lw = c.latent;
    var a: [128]u8 = undefined;
    var b: [192]u8 = undefined;
    const r = try routerOf(L, try name(&a, "{s}.router", .{label}), try ck.get(try name(&b, "{s}gate.weight", .{pre})), E, c.hidden);
    const bias = try ck.expect(try name(&b, "{s}gate.e_score_correction_bias", .{pre}), .f32, &.{E});
    var m: W.MoE = .{ .router = r, .bias = try L.raw(try name(&a, "{s}.bias", .{label}), bias), .experts = undefined };
    var ex: kern.Experts = .{ .format = .iq2xxs, .up = 0, .down = 0, .width = lm.width, .dims = Lw, .experts = E, .relu2 = true };
    const Names = struct {
        pre: []const u8,
        leaf: []const u8,
        fn at(x: @This(), buf: []u8, i: usize) ![]const u8 {
            return std.fmt.bufPrint(buf, "{s}experts.{d}.{s}", .{ x.pre, i, x.leaf });
        }
    };
    ex.up = try iq2Experts(L, ck, try name(&a, "{s}.experts.up", .{label}), E, lm.width, Lw, Names{ .pre = pre, .leaf = "up_proj" });
    ex.down = try iq2Experts(L, ck, try name(&a, "{s}.experts.down", .{label}), E, Lw, lm.width, Names{ .pre = pre, .leaf = "down_proj" });
    m.experts = ex;
    const Shared = struct {
        pre: []const u8,
        leaf: []const u8,
        fn at(x: @This(), buf: []u8, _: usize) ![]const u8 {
            return std.fmt.bufPrint(buf, "{s}shared_experts.{s}", .{ x.pre, x.leaf });
        }
    };
    var sh: kern.Experts = .{ .format = .iq2xxs, .up = 0, .down = 0, .width = c.shared_width, .dims = c.hidden, .experts = 1, .relu2 = true };
    sh.up = try iq2Experts(L, ck, try name(&a, "{s}.shared.up", .{label}), 1, c.shared_width, c.hidden, Shared{ .pre = pre, .leaf = "up_proj" });
    sh.down = try iq2Experts(L, ck, try name(&a, "{s}.shared.down", .{label}), 1, c.hidden, c.shared_width, Shared{ .pre = pre, .leaf = "down_proj" });
    var p1: [192]u8 = undefined;
    var p2: [192]u8 = undefined;
    m.bolt = .{
        .fc1 = try dense(L, ck, try name(&a, "{s}.fc1_latent", .{label}), &.{try name(&p1, "{s}fc1_latent_proj", .{pre})}),
        .fc2 = try dense(L, ck, try name(&b, "{s}.fc2_latent", .{label}), &.{try name(&p2, "{s}fc2_latent_proj", .{pre})}),
        .shared = sh,
    };
    return m;
}

/// The router as the kernels read it: bf16 [E, D]; an fp32 router is taken only when every value is a bf16.
pub fn router(L: *Loader, label: []const u8, t: Tensor, c: Config) !u64 {
    return routerOf(L, label, t, c.experts, c.hidden);
}

fn routerOf(L: *Loader, label: []const u8, t: Tensor, experts_: usize, hidden: usize) !u64 {
    if (t.rank != 2 or t.dim(0) != experts_ or t.dim(1) != hidden) return error.UnexpectedTensor;
    if (t.dtype == .bf16) return L.raw(label, t);
    if (t.dtype != .f32) return error.UnexpectedTensor;
    const raw = try L.gpa.alloc(u8, t.bytes.len);
    defer L.gpa.free(raw);
    try L.src.read(raw, t.bytes);
    const out = try L.keep(u16, t.bytes.len / 4);
    for (out, 0..) |*o, i| {
        const bits = std.mem.readInt(u32, raw[4 * i ..][0..4], .little);
        if (bits & 0xFFFF != 0) return error.RouterNotBf16; // our router kernel reads bf16 weights
        o.* = @intCast(bits >> 16);
    }
    const ptr = try L.alloc(label, out.len * 2);
    try L.src.flush();
    try L.ops.upload(ptr, std.mem.sliceAsBytes(out));
    return ptr;
}

/// Per-expert fp32 global scales on the GPU.
pub fn scales(L: *Loader, label: []const u8, values: []const f32) !u64 {
    const host = try L.keep(f32, values.len);
    @memcpy(host, values);
    const ptr = try L.alloc(label, values.len * 4);
    try L.src.flush();
    try L.ops.upload(ptr, std.mem.sliceAsBytes(host));
    return ptr;
}

/// A MoE layer: the router, its bias, and NVFP4 experts with the shared expert's halves as experts E and E + 1.
pub fn moe(L: *Loader, ck: *core.Checkpoint, label: []const u8, pre: []const u8, c: Config) !W.MoE {
    var a: [128]u8 = undefined;
    var b: [192]u8 = undefined;
    const r = try router(L, try name(&a, "{s}.router", .{label}), try ck.get(try name(&b, "{s}gate.weight", .{pre})), c);
    const bias = try ck.expect(try name(&b, "{s}gate.e_score_correction_bias", .{pre}), .f32, &.{c.experts});
    return .{ .router = r, .bias = try L.raw(try name(&a, "{s}.bias", .{label}), bias), .experts = try experts(L, ck, label, pre, c), .shared = if (c.shared_bf16) try shared_bf16.load(L, ck, label, pre, c) else null };
}

fn experts(L: *Loader, ck: *core.Checkpoint, label: []const u8, pre: []const u8, c: Config) !kern.Experts {
    const m = try kernels(L);
    const E = c.experts;
    const e = if (c.shared_bf16) E else E + 2;
    const width = c.expert_width;
    const D = c.hidden;
    var layer: kern.Experts = .{ .format = .nvfp4, .up = 0, .down = 0, .width = width, .dims = D, .experts = e, .relu2 = true };
    const gs = try L.gpa.alloc(f32, 2 * e);
    defer L.gpa.free(gs);
    var a: [128]u8 = undefined;
    var b: [192]u8 = undefined;
    for ([2]bool{ true, false }) |up| {
        const n = if (up) width else D;
        const k = if (up) D else width;
        const codes = n * k / 2;
        const blocks = n * k / 16;
        const base = try L.tmp(e * (codes + blocks));
        for (0..E) |i| {
            const p = try part(ck, try name(&b, "{s}experts.{d}.{s}", .{ pre, i, if (up) "up_proj" else "down_proj" }));
            if (p.kind != .nvfp4 or p.n != n or p.k != k) return error.UnexpectedTensor;
            try L.src.upload(base + i * codes, p.w.bytes);
            try L.src.upload(base + e * codes + i * blocks, p.blocks.?.bytes);
            gs[@intFromBool(!up) * e + i] = p.scale;
        }
        if (!c.shared_bf16) {
            const s = try part(ck, try name(&b, "{s}shared_experts.{s}", .{ pre, if (up) "up_proj" else "down_proj" }));
            if (s.kind != .nvfp4 or s.n != (if (up) 2 * n else n) or s.k != (if (up) k else 2 * k)) return error.SharedExpertWidth;
            try L.src.upload(base + E * codes, s.w.bytes); // up: rows 0..2W are experts E and E + 1; down: [D, 2W] apart
            try L.src.upload(base + e * codes + E * blocks, s.blocks.?.bytes);
            gs[@intFromBool(!up) * e + E] = s.scale;
            gs[@intFromBool(!up) * e + E + 1] = s.scale;
        }
        const out = try L.alloc(try name(&a, "{s}.experts.{s}", .{ label, if (up) "up" else "down" }), Nvfp4Experts.bytes(e, n, k, 1));
        try L.src.flush();
        const st = L.ops.s;
        if (up) {
            try m.pack.fp4Experts(st, base, base + e * codes, out, e, n, k, 0, k, 1, 0);
            layer.up = out;
        } else {
            try m.pack.fp4Experts(st, base, base + e * codes, out, E, n, k, 0, k, 1, 0);
            const one = Nvfp4Experts.bytes(1, n, k, 1);
            for (0..e - E) |h| try m.pack.fp4Experts(st, base + E * codes, base + e * codes + E * blocks, out + (E + h) * one, 1, n, 2 * k, h * k, k, 1, 0);
            layer.down = out;
        }
    }
    layer.up_scale = try scales(L, try name(&a, "{s}.experts.up_scale", .{label}), gs[0..e]);
    layer.down_scale = try scales(L, try name(&a, "{s}.experts.down_scale", .{label}), gs[e..]);
    return layer;
}

/// The bf16 token table as stored.
pub fn embed(L: *Loader, ck: *core.Checkpoint, c: Config) !W.Embed {
    var buf: [64]u8 = undefined;
    const t = try ck.expect(try name(&buf, "{s}{s}", .{ c.prefix(), c.embedName() }), .bf16, &.{ c.vocab, c.hidden });
    return .{ .w = try L.raw("embed.weight", t), .n = c.vocab, .k = c.hidden, .bf16 = true };
}

pub fn dequantFp8ToF32(raw: []const u8, scale: f32, values: []f32) !void {
    if (!std.math.isFinite(scale)) return error.NonFiniteFp8Scale;
    var lut: [256]?f32 = @splat(null);
    for (0..256) |b| {
        if ((b & 0x7f) == 0x7f) continue;
        const x = core.quant.fp8.e4m3(@intCast(b)) * @as(f64, scale);
        if (!std.math.isFinite(x) or @abs(x) > @as(f64, std.math.floatMax(f32))) continue;
        lut[b] = @floatCast(x);
    }
    for (raw, values) |b, *v| v.* = lut[b] orelse return error.NonFiniteFp8Weight;
}

/// Quantize a bf16 or scalar-scaled fp8 matrix to group-64 affine-4 on host (words, scales, biases).
fn quantizedPart(L: *Loader, p: Part, words: []u32, sc: []u16, bi: []u16) !void {
    if ((p.kind != .bf16 and p.kind != .fp8) or p.k % host4.group != 0) return error.UnexpectedTensor;
    const count = p.n * p.k;
    const elem_bytes: usize = if (p.kind == .bf16) 2 else 1;
    const raw = try L.gpa.alloc(u8, count * elem_bytes);
    defer L.gpa.free(raw);
    try L.src.read(raw, p.w.bytes);
    const values = try L.gpa.alloc(f32, count);
    defer L.gpa.free(values);
    if (p.kind == .bf16) {
        for (values, 0..) |*v, i| {
            const val = host4.f32of(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
            if (!std.math.isFinite(val)) return error.NonFiniteBf16Weight;
            v.* = val;
        }
    } else {
        try dequantFp8ToF32(raw, p.scale, values);
    }
    host4.quantize(values, words, sc, bi);
}

/// Stack `count` [n, k] bf16 or fp8 matrices (`fmt` names prefix) as stacked host-quantized affine-4 tensors.
pub fn stack4(L: *Loader, ck: *core.Checkpoint, comptime fmt: []const u8, pre: []const u8, count: usize, n: usize, k: usize) ![3]Tensor {
    const per = n * k;
    const words = try L.keep(u32, count * per / 8);
    const sc = try L.keep(u16, count * per / host4.group);
    const bi = try L.keep(u16, count * per / host4.group);
    var buf: [192]u8 = undefined;
    for (0..count) |i| {
        const p = try part(ck, try name(&buf, fmt, .{ pre, i }));
        if (p.n != n or p.k != k) return error.UnexpectedTensor;
        try quantizedPart(L, p, words[i * per / 8 ..][0 .. per / 8], sc[i * per / host4.group ..][0 .. per / host4.group], bi[i * per / host4.group ..][0 .. per / host4.group]);
    }
    return .{ W.made(.u32, count * n, k / 8, std.mem.sliceAsBytes(words)), W.made(.bf16, count * n, k / host4.group, std.mem.sliceAsBytes(sc)), W.made(.bf16, count * n, k / host4.group, std.mem.sliceAsBytes(bi)) };
}

/// One bf16 or fp8 matrix `{pre}{mid}.weight` made 4-bit.
pub fn one4(L: *Loader, ck: *core.Checkpoint, pre: []const u8, mid: []const u8) ![3]Tensor {
    var buf: [192]u8 = undefined;
    const p = try part(ck, try name(&buf, "{s}{s}", .{ pre, mid }));
    const words = try L.keep(u32, p.n * p.k / 8);
    const sc = try L.keep(u16, p.n * p.k / host4.group);
    const bi = try L.keep(u16, p.n * p.k / host4.group);
    try quantizedPart(L, p, words, sc, bi);
    return .{ W.made(.u32, p.n, p.k / 8, std.mem.sliceAsBytes(words)), W.made(.bf16, p.n, p.k / host4.group, std.mem.sliceAsBytes(sc)), W.made(.bf16, p.n, p.k / host4.group, std.mem.sliceAsBytes(bi)) };
}

/// The MTP head (bf16 in these checkpoints) made affine-4 as the MLX one is; the draft head is lm_head's NVFP4 rows.
pub fn mtp(L: *Loader, ck: *core.Checkpoint, c: Config) !void {
    const p0 = "mtp.layers.0.";
    const p1 = "mtp.layers.1.mixer.";
    const att = p0 ++ "mixer.";
    const qkv = [3][3]Tensor{ try one4(L, ck, att, "q_proj"), try one4(L, ck, att, "k_proj"), try one4(L, ck, att, "v_proj") };
    var moe_: W.MoE = .{ .router = try router(L, "mtp.moe.router", try ck.get(p1 ++ "gate.weight"), c), .bias = try L.raw("mtp.moe.bias", try ck.expect(p1 ++ "gate.e_score_correction_bias", .f32, &.{c.experts})), .experts = undefined };
    const e = c.experts + 2;
    const s_up = try one4(L, ck, p1, "shared_experts.up_proj");
    const s_down = try one4(L, ck, p1, "shared_experts.down_proj");
    moe_.experts = .{
        .format = .affine4,
        .up = try L.packExperts("mtp.moe.experts.up", try stack4(L, ck, "{s}experts.{d}.up_proj", p1, c.experts, c.expert_width, c.hidden), s_up, false, e, c.expert_width, c.hidden),
        .down = try L.packExperts("mtp.moe.experts.down", try stack4(L, ck, "{s}experts.{d}.down_proj", p1, c.experts, c.hidden, c.expert_width), s_down, true, e, c.hidden, c.expert_width),
        .experts = e,
        .width = c.expert_width,
        .dims = c.hidden,
    };
    L.w.mtp = .{
        .enorm = try L.raw("mtp.enorm", try ck.get(p0 ++ "enorm.weight")),
        .hnorm = try L.raw("mtp.hnorm", try ck.get(p0 ++ "hnorm.weight")),
        .eh_proj = .{ .affine4 = try L.tile("mtp.eh_proj", &.{try one4(L, ck, p0, "eh_proj")}) },
        .attn_norm = try L.raw("mtp.attn_norm", try ck.get(p0 ++ "norm.weight")),
        .attn = .{ .qkv = .{ .affine4 = try L.tile("mtp.attn.qkv", &qkv) }, .o = .{ .affine4 = try L.tile("mtp.attn.o", &.{try one4(L, ck, att, "o_proj")}) } },
        .moe_norm = try L.raw("mtp.moe_norm", try ck.get("mtp.layers.1.norm.weight")),
        .moe = moe_,
        .final_norm = try L.raw("mtp.final_norm", try ck.get("mtp.layers.1.final_layernorm.weight")),
    };
    try draftHead(L, ck, c);
}

/// head_rows: lm_head's NVFP4 rows for the draft ids, packed as a head of their own (one global scale).
fn draftHead(L: *Loader, ck: *core.Checkpoint, c: Config) !void {
    const m = try kernels(L);
    const ids = try draft_ids.load(L.gpa, c.vocab);
    defer L.gpa.free(ids);
    const p = try part(ck, "lm_head");
    if (p.kind != .nvfp4 or p.n != c.vocab) return error.UnexpectedTensor;
    const rows = [2]usize{ p.k / 2, p.k / 16 };
    const host = try L.staging(ids.len * (rows[0] + rows[1]));
    try W.gatherRows(L, p.w, ids, host);
    try W.gatherRows(L, p.blocks.?, ids, host[ids.len * rows[0] ..]);
    const base = try L.tmp(host.len);
    try L.ops.upload(base, host);
    const n = ids.len;
    const words = try L.alloc("draft_head.weight", cuda.modelopt.padded(n) * p.k / 2);
    const tiles = try L.alloc("draft_head.scales", cuda.modelopt.padded(n) * p.k / 16);
    try m.pack.fp4Lane(L.ops.s, base, base + n * rows[0], words, tiles, n, p.k);
    L.w.draft_head = .{ .nvfp4 = cuda.nvfp4.weight(words, tiles, p.scale, n, p.k) };
    try W.draftIds(L, ids);
}

/// Super's head_rows: lm_head's FP8 rows for the draft ids, packed as a head of their own (the head's scales).
pub fn fp8DraftHead(L: *Loader, ck: *core.Checkpoint, c: Config) !void {
    const m = try kernels(L);
    const ids = try draft_ids.load(L.gpa, c.vocab);
    defer L.gpa.free(ids);
    var buf: [192]u8 = undefined;
    const p = try part(ck, try name(&buf, "{s}lm_head", .{c.prefix()}));
    if (p.kind != .fp8 or p.n != c.vocab or p.k != c.hidden) return error.UnexpectedTensor;
    const act: f32 = if (L.ops.k.ck != null) p.act else 0;
    if (L.ops.k.ck != null and act == 0) return error.NoInputScale;
    const host = try L.staging(ids.len * p.k);
    try W.gatherRows(L, p.w, ids, host);
    const base = try L.tmp(host.len);
    try L.ops.upload(base, host);
    const out = try L.alloc("draft_head.weight", cuda.modelopt.padded(ids.len) * p.k);
    try m.pack.fp8Lane(L.ops.s, base, out, ids.len, p.k);
    var w = cuda.modelopt.fp8Weight(out, p.scale, ids.len, p.k);
    w.act = act;
    L.w.draft_head = .{ .fp8 = w };
    try W.draftIds(L, ids);
    L.w.draft_coverage = try .init(L.gpa, c.vocab, ids); // the whole head stays resident: streams draft on either
}

/// Opt-in FP8 quantization of a BF16 lm_head / draft_head at load time (`TF_NEMOTRON_HEAD_FP8=1`).
pub fn headFp8Enabled() !bool {
    return @import("sys").environment.read(bool, "TF_NEMOTRON_HEAD_FP8", false);
}

const e4m3_pos: [127]f64 = blk: {
    @setEvalBranchQuota(10000);
    var table: [127]f64 = undefined;
    for (0..127) |i| table[i] = core.quant.fp8.e4m3(@intCast(i));
    break :blk table;
};

/// Nearest finite F8_E4M3 code for `x` (ties to even, saturating at +-448).
pub fn encodeE4m3(x: f64) u8 {
    if (!std.math.isFinite(x)) return if (std.math.isNan(x)) 0 else if (x > 0) 0x7e else 0xfe;
    const a = @abs(x);
    if (a == 0) return 0;
    const sign: u8 = if (x < 0) 0x80 else 0;
    if (a >= e4m3_pos[126]) return sign | 0x7e;
    var lo: usize = 0;
    var hi: usize = 126;
    while (lo + 1 < hi) {
        const mid = (lo + hi) / 2;
        if (e4m3_pos[mid] <= a) lo = mid else hi = mid;
    }
    const dl = a - e4m3_pos[lo];
    const dh = e4m3_pos[hi] - a;
    const pick = if (dl < dh) lo else if (dh < dl) hi else if (lo & 1 == 0) lo else hi;
    return sign | @as(u8, @intCast(pick));
}

/// Scalar-scaled F8_E4M3 lane weight from raw BF16 [n, k] bytes (`act = 0`: lane BF16xFP8 path).
pub fn bf16ToFp8(L: *Loader, label: []const u8, raw_bf16: []const u8, n: usize, k: usize) !kern.QLinear {
    const m = try kernels(L);
    if (k % 64 != 0 or raw_bf16.len != n * k * 2) return error.UnexpectedTensor;
    const count = n * k;
    var max_abs: f64 = 0;
    for (0..count) |i| {
        const bits = std.mem.readInt(u16, raw_bf16[2 * i ..][0..2], .little);
        const w = host4.f32of(bits);
        if (!std.math.isFinite(w)) return error.NonFiniteBf16Weight;
        const a = @abs(@as(f64, w));
        if (a > max_abs) max_abs = a;
    }
    const scale: f32 = if (max_abs > 0) @floatCast(max_abs / 448.0) else 1.0;
    if (!std.math.isFinite(scale) or scale <= 0) return error.NonFiniteFp8Scale;
    const inv_scale: f64 = 1.0 / @as(f64, scale);
    var lut: [65536]u8 = undefined;
    for (0..65536) |bits| {
        lut[bits] = encodeE4m3(@as(f64, host4.f32of(@intCast(bits))) * inv_scale);
    }
    const q8 = try L.staging(count);
    for (q8, 0..) |*dst, i| {
        const bits = std.mem.readInt(u16, raw_bf16[2 * i ..][0..2], .little);
        dst.* = lut[bits];
    }
    const base = try L.tmp(count);
    try L.ops.upload(base, q8);
    var buf: [128]u8 = undefined;
    const out = try L.alloc(try name(&buf, "{s}.weight", .{label}), cuda.modelopt.padded(n) * k);
    try m.pack.fp8Lane(L.ops.s, base, out, n, k);
    return .{ .fp8 = cuda.modelopt.fp8Weight(out, scale, n, k) };
}

/// Scalar-scaled F8_E4M3 head loaded from a BF16 `lm_head` tensor (or native `dense` if already quantized).
pub fn fp8Head(L: *Loader, ck: *core.Checkpoint, label: []const u8, pre: []const u8) !kern.QLinear {
    const p = try part(ck, pre);
    if (p.kind != .bf16) return dense(L, ck, label, &.{pre});
    const raw = try L.gpa.alloc(u8, p.n * p.k * 2);
    defer L.gpa.free(raw);
    try L.src.read(raw, p.w.bytes);
    return bf16ToFp8(L, label, raw, p.n, p.k);
}

test "encodeE4m3 round-trips finite codes" {
    for (0..256) |b| {
        const code: u8 = @intCast(b);
        if (code & 0x7f == 0x7f) continue;
        const val = core.quant.fp8.e4m3(code);
        const want: u8 = if (code == 0x80) 0 else code;
        try std.testing.expectEqual(want, encodeE4m3(val));
    }
}

test "modelopt: dequantFp8ToF32 rejects non-finite scales, E4M3 NaN bytes, and f32 overflow" {
    var out: [2]f32 = undefined;
    try dequantFp8ToF32(&.{ 0x00, 0x38 }, 0.5, &out);
    try std.testing.expectEqualSlices(f32, &.{ 0.0, 0.5 }, &out);
    try std.testing.expectError(error.NonFiniteFp8Scale, dequantFp8ToF32(&.{ 0x38, 0x38 }, std.math.nan(f32), &out));
    try std.testing.expectError(error.NonFiniteFp8Weight, dequantFp8ToF32(&.{ 0x38, 0x7f }, 0.5, &out));
    try std.testing.expectError(error.NonFiniteFp8Weight, dequantFp8ToF32(&.{ 0x38, 0xff }, 0.5, &out));
    try std.testing.expectError(error.NonFiniteFp8Weight, dequantFp8ToF32(&.{ 0x38, 0x7e }, 1.0e37, &out));
}
