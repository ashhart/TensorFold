//! DeepSeek V4.1 opt-in Metal 4 NAX CSA2 prompt and decode attention (32-head prompt + 16-head decode/Split-K).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

/// TF_DSV41_CSA2_NAX overrides NAX CSA2 scope; unset follows TF_DSV41_NAX_TURBO or turbo (prefill only).
pub const env_name = "TF_DSV41_CSA2_NAX";
pub const head_dim: u32 = 512;
pub const heads_per_group: u32 = 16;
pub const threads: u32 = 128;
pub const max_decode_rows: u32 = 16;
pub const max_heads: u32 = 64;
pub const max_splits: u32 = 16;
pub const part_stride: u32 = 514;
pub const max_row_splits: u32 = max_decode_rows * 8;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { rows: u32, heads: u32, out: Out = .bf16 };
pub const Bind = struct { q: Ref, w: Ref, c: Ref, i: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref };

const Args = extern struct { rows: u32, heads: u32, scale: f32, splits: u32 = 1, oq_hpg: u32 = 0 };
const names = [_][:0]const u8{ "tf_dsv41_attn_pre_nax_f32", "tf_dsv41_attn_pre_nax_bf16" };
const names32 = [_][:0]const u8{ "tf_dsv41_attn_pre_nax32_f32", "tf_dsv41_attn_pre_nax32_bf16" };

/// Whether the opt-in Metal 4 NAX CSA2 prompt path is enabled; malformed values are refused.
pub fn chosen() !bool {
    return @import("sys").environment.read(bool, env_name, false);
}

/// Device capability gate: Metal 4 tensor units.
pub fn available(device: anytype) bool {
    return device.tensorUnits();
}

/// Metal compiler options shared by the runtime loader and runtime_sources registry.
pub fn compileOptions(comptime M: type) M.CompileOptions {
    return M.CompileOptions.mlx();
}

/// Head count eligibility for the 16-head NAX kernel.
pub fn eligible(heads: u32) bool {
    return heads >= heads_per_group and heads % heads_per_group == 0;
}

pub fn check(c: Call) !void {
    if (c.rows == 0 or !eligible(c.heads)) return error.BadAttnShape;
}

/// Softmax scale head_dim^-0.5 in fp32.
pub fn scale() f32 {
    return 1.0 / @sqrt(@as(f32, head_dim));
}

/// Split-K count for NAX decode attention: independent of `rows` in 1..max_decode_rows for identical accumulation.
pub fn decodeSplits(rows: u32, max_keys: u32) u32 {
    if (rows == 0 or rows > max_decode_rows) return 1;
    return if (max_keys == 0) 4 else 8;
}

/// Bytes allocated for the Split-K partial buffer covering `max_decode_rows` rows at full split count.
pub fn partsBytes() usize {
    return @as(usize, max_row_splits) * max_heads * part_stride * 4;
}

pub const Pipelines = struct {
    pre: [2]mtl.Pipeline,
    pre32: [2]mtl.Pipeline,
    segs: mtl.Pipeline,
    part: mtl.Pipeline,
    part_segs: mtl.Pipeline,
    merge: mtl.Pipeline,
    parts: mtl.Buffer,

    pub fn load(device: mtl.Device) !Pipelines {
        if (!available(device)) return error.Unsupported;
        return loadSource(device, sources.dsv41.csa2_nax);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        return loadSourceWith(device, text, compileOptions(mtl));
    }

    pub fn loadSourceWith(device: mtl.Device, text: []const u8, options: mtl.CompileOptions) !Pipelines {
        return loadSourceImpl(device, text, options, false);
    }

    /// Quiet compile for optional fallback and planted-fault control paths that must not emit error logs.
    pub fn loadSourceQuiet(device: mtl.Device, text: []const u8) !Pipelines {
        return loadSourceImpl(device, text, compileOptions(mtl), true);
    }

    fn loadSourceImpl(device: mtl.Device, text: []const u8, options: mtl.CompileOptions, comptime quiet: bool) !Pipelines {
        const lib = if (quiet)
            try mtl.Library.fromSourceNoLog(device, text, options)
        else
            try mtl.Library.fromSource(device, text, options);
        defer lib.deinit();
        const f32_pipe = try makePipe(device, lib, names[0], quiet);
        errdefer f32_pipe.deinit();
        const bf16_pipe = try makePipe(device, lib, names[1], quiet);
        errdefer bf16_pipe.deinit();
        const f32_32 = try makePipe(device, lib, names32[0], quiet);
        errdefer f32_32.deinit();
        const bf16_32 = try makePipe(device, lib, names32[1], quiet);
        errdefer bf16_32.deinit();
        const segs_pipe = try makePipe(device, lib, "tf_dsv41_attn_dec_nax_segs_bf16", quiet);
        errdefer segs_pipe.deinit();
        const part_pipe = try makePipe(device, lib, "tf_dsv41_attn_dec_nax_part", quiet);
        errdefer part_pipe.deinit();
        const part_segs_pipe = try makePipe(device, lib, "tf_dsv41_attn_dec_nax_part_segs", quiet);
        errdefer part_segs_pipe.deinit();
        const merge_pipe = try makePipe(device, lib, "tf_dsv41_attn_dec_nax_merge_bf16", quiet);
        errdefer merge_pipe.deinit();
        const parts = try device.buffer(partsBytes(), mtl.ResourceOptions.private);
        return .{ .pre = .{ f32_pipe, bf16_pipe }, .pre32 = .{ f32_32, bf16_32 }, .segs = segs_pipe, .part = part_pipe, .part_segs = part_segs_pipe, .merge = merge_pipe, .parts = parts };
    }

    fn makePipe(device: mtl.Device, lib: mtl.Library, name: [:0]const u8, comptime quiet: bool) !mtl.Pipeline {
        if (!quiet) return mtl.Pipeline.init(device, lib, name, false);
        var buf: [1]u8 = undefined;
        var len: usize = 0;
        return mtl.Pipeline.initWithLog(device, lib, name, false, &buf, &len);
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.pre) |x| x.deinit();
        for (p.pre32) |x| x.deinit();
        p.segs.deinit();
        p.part.deinit();
        p.part_segs.deinit();
        p.merge.deinit();
        p.parts.deinit();
    }
};

fn encodeMerge(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, args: Args, oq: ?Ref) void {
    e.barrier();
    e.setPipeline(p.merge);
    e.setBuffer(p.parts, 0, 0);
    e.setBuffer(b.m.buf, b.m.off, 1);
    e.setBuffer(b.sk.buf, b.sk.off, 2);
    e.setBuffer(b.cs.buf, b.cs.off, 3);
    e.setBuffer(b.o.buf, b.o.off, 4);
    e.setValue(args, 5);
    const qref = oq orelse b.o;
    e.setBuffer(qref.buf, qref.off, 6);
    e.dispatchGroups(mtl.Size.of(c.heads, c.rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn encodePrompt(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    const use32 = c.heads >= 32 and c.heads % 32 == 0 and c.rows >= 8;
    e.setPipeline(if (use32) p.pre32[@backingInt(c.out)] else p.pre[@backingInt(c.out)]);
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = 1 }, 8);
    if (use32) {
        e.dispatchGroups(mtl.Size.of(c.heads / 32, c.rows, 1), mtl.Size.of(256, 1, 1));
    } else {
        e.dispatchGroups(mtl.Size.of(c.heads / heads_per_group, c.rows, 1), mtl.Size.of(threads, 1, 1));
    }
}

pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, max_keys: u32) !void {
    _ = try encodeDecodeWithOq(p, e, b, c, max_keys, null, 0);
}

pub fn encodeDecodeWithOq(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, max_keys: u32, oq: ?Ref, oq_groups: u32) !bool {
    try check(c);
    const sp = if (c.out == .bf16 and c.heads <= max_heads) decodeSplits(c.rows, max_keys) else 1;
    if (sp <= 1 or sp > max_splits or @as(u64, c.rows) * sp > max_row_splits) {
        try encodePrompt(p, e, b, c);
        return false;
    }
    const hpg = if (oq != null and oq_groups > 0 and c.heads % oq_groups == 0) (c.heads / oq_groups) else 0;
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = sp, .oq_hpg = hpg };
    e.setPipeline(p.part);
    const pre_refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m };
    for (pre_refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setBuffer(p.parts, 0, 7);
    e.setValue(args, 8);
    e.dispatchGroups(mtl.Size.of(c.heads / heads_per_group, c.rows, sp), mtl.Size.of(threads, 1, 1));
    encodeMerge(p, e, b, c, args, if (hpg > 0) oq else null);
    return hpg > 0;
}

pub fn encodeDecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, max_keys: u32) !void {
    _ = try encodeDecodeSegsWithOq(p, e, b, segs, slots, c, max_keys, null, 0);
}

pub fn encodeDecodeSegsWithOq(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call, max_keys: u32, oq: ?Ref, oq_groups: u32) !bool {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
    const sp = if (c.heads <= max_heads) decodeSplits(c.rows, max_keys) else 1;
    if (sp > 1 and sp <= max_splits and @as(u64, c.rows) * sp <= max_row_splits) {
        const hpg = if (oq != null and oq_groups > 0 and c.heads % oq_groups == 0) (c.heads / oq_groups) else 0;
        const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = sp, .oq_hpg = hpg };
        e.setPipeline(p.part_segs);
        e.setBuffer(b.q.buf, b.q.off, 0);
        e.setBuffer(b.i.buf, b.i.off, 3);
        e.setBuffer(b.m.buf, b.m.off, 4);
        e.setBuffer(p.parts, 0, 7);
        e.setValue(args, 8);
        e.setBuffer(segs.buf, segs.off, 9);
        e.setBuffer(slots.buf, slots.off, 10);
        e.dispatchGroups(mtl.Size.of(c.heads / heads_per_group, c.rows, sp), mtl.Size.of(threads, 1, 1));
        encodeMerge(p, e, b, c, args, if (hpg > 0) oq else null);
        return hpg > 0;
    }
    e.setPipeline(p.segs);
    e.setBuffer(b.q.buf, b.q.off, 0);
    e.setBuffer(b.i.buf, b.i.off, 3);
    e.setBuffer(b.m.buf, b.m.off, 4);
    e.setBuffer(b.sk.buf, b.sk.off, 5);
    e.setBuffer(b.cs.buf, b.cs.off, 6);
    e.setBuffer(b.o.buf, b.o.off, 7);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = 1 }, 8);
    e.setBuffer(segs.buf, segs.off, 9);
    e.setBuffer(slots.buf, slots.off, 10);
    e.dispatchGroups(mtl.Size.of(c.heads / heads_per_group, c.rows, 1), mtl.Size.of(threads, 1, 1));
    return false;
}

test "dsv41 csa2 nax defaults off and validates 16-head prompt geometry" {
    try std.testing.expectEqual(false, try chosen());
    try std.testing.expect(!eligible(0));
    try std.testing.expect(!eligible(8));
    try std.testing.expect(eligible(16));
    try std.testing.expect(eligible(64));
    try std.testing.expectError(error.BadAttnShape, check(.{ .rows = 0, .heads = 64 }));
    try std.testing.expectError(error.BadAttnShape, check(.{ .rows = 4, .heads = 12 }));
    try check(.{ .rows = 4, .heads = 64 });
    const MockM = struct {
        pub const CompileOptions = struct {
            tag: u32 = 0,
            pub fn mlx() @This() {
                return .{ .tag = 41 };
            }
        };
    };
    try std.testing.expectEqual(@as(u32, 41), compileOptions(MockM).tag);
}

test "dsv41 csa2 nax decode splits stay row-independent across 1..16 rows and fit parts buffer" {
    try std.testing.expectEqual(@as(u32, 1), decodeSplits(0, 0));
    try std.testing.expectEqual(@as(u32, 1), decodeSplits(0, 512));
    try std.testing.expectEqual(@as(u32, 1), decodeSplits(max_decode_rows + 1, 512));
    for ([_]u32{ 0, 1, 128, 512, 65536 }) |mk| {
        const expected = decodeSplits(1, mk);
        try std.testing.expect(expected > 1 and expected <= max_splits);
        for (1..max_decode_rows + 1) |r_usize| {
            const rows: u32 = @intCast(r_usize);
            const sp = decodeSplits(rows, mk);
            try std.testing.expectEqual(expected, sp);
            try std.testing.expect(@as(u64, rows) * sp <= max_row_splits);
            const need_bytes: usize = @as(usize, rows) * sp * max_heads * part_stride * 4;
            try std.testing.expect(need_bytes <= partsBytes());
        }
    }
    try std.testing.expect(std.mem.indexOf(u8, sources.dsv41.csa2_nax, "tf_dsv41_attn_dec_nax_part_segs") != null);
}

fn hasToken(text: []const u8, word: []const u8) bool {
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, text, at, word)) |i| : (at = i + 1) {
        const before = i == 0 or !(std.ascii.isAlphanumeric(text[i - 1]) or text[i - 1] == '_');
        const end = i + word.len;
        const after = end == text.len or !(std.ascii.isAlphanumeric(text[end]) or text[end] == '_');
        if (before and after) return true;
    }
    return false;
}

test "dsv41 csa2 nax kernels keep the base BF16 p1 + p2 probability pair and accumulation" {
    const src = sources.dsv41.csa2_nax;
    for ([_][]const u8{ "half", "half4", "exp2", "LOG2E", "HI_PREC", "M_IS_LOG2", "mma_16x32x32" }) |w| {
        try std.testing.expect(!hasToken(src, w));
    }
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "frag<bfloat> p1[2], p2[2];"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "const bfloat b1 = bfloat(p);"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, "p2[kb][e] = bfloat(p - float(b1));"));
    const pv1 = std.mem.indexOf(u8, src, "mma_16x32<false, false>(acc[c][0], acc[c][1], p1[kb], v0, v1);").?;
    const pv2 = std.mem.indexOf(u8, src, "mma_16x32<false, false>(acc[c][0], acc[c][1], p2[kb], v0, v1);").?;
    try std.testing.expect(pv1 < pv2);
    try std.testing.expectEqual(@as(usize, 5), std.mem.count(u8, src, "threadgroup int keyrow[2][32];"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, src, "threadgroup int keyrow[32];"));
    try std.testing.expectEqual(@as(usize, 6), std.mem.count(u8, src, "nax_accum("));
}

fn bfRound(x: f32) f32 {
    const u: u32 = @bitCast(x);
    return @bitCast((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000);
}

fn halfPair(x: f32) f32 {
    const h1: f16 = @floatCast(x);
    const h2: f16 = @floatCast(x - @as(f32, h1));
    return @as(f32, h1) + @as(f32, h2);
}

test "dsv41 csa2 nax BF16 pair keeps P = 2^-30 exact where an FP16 pair flushes it to zero" {
    var p: f32 = 0x1p-30;
    std.mem.doNotOptimizeAway(&p);
    const b1 = bfRound(p);
    try std.testing.expectEqual(@as(u32, 0x30800000), @as(u32, @bitCast(b1 + bfRound(p - b1))));
    try std.testing.expectEqual(@as(f32, 0), halfPair(p));
}

test "dsv41 csa2 nax BF16 QKV fixture with score -22.627417 yields base output 0xb324" {
    // Window key 0 is zero, key 1 has dimension 0 = -512 (keys are values), sink score 0, Q dimension 0 = 1.
    var key: f32 = -512;
    std.mem.doNotOptimizeAway(&key);
    const score = key * scale();
    try std.testing.expectApproxEqAbs(@as(f32, -22.627417), score, 1e-5);
    const m: f32 = 0;
    const p = @exp(score - m);
    const b1 = bfRound(p);
    const b2 = bfRound(p - b1);
    const l = 1.0 + p;
    const af = @exp(m - m);
    const es = @exp(@as(f32, 0) - m);
    const out = (b1 * key + b2 * key) * (af / @mulAdd(f32, l, af, es));
    try std.testing.expectEqual(@as(u16, 0xb324), @as(u16, @truncate(@as(u32, @bitCast(bfRound(out))) >> 16)));
    const lossy = (halfPair(p) * key) * (af / @mulAdd(f32, l, af, es));
    try std.testing.expectEqual(@as(f32, 0), @abs(bfRound(lossy)));
}
