//! DeepSeek V4.1 opt-in Metal 4 NAX CSA2 prompt and decode attention (16 heads x 512 dims, single-pass and Split-K).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

/// TF_DSV41_CSA2_NAX=1 enables opt-in Metal 4 NAX CSA2 prompt attention (default 0; changes rounding order).
pub const env_name = "TF_DSV41_CSA2_NAX";
pub const head_dim: u32 = 512;
pub const heads_per_group: u32 = 16;
pub const threads: u32 = 128;
pub const max_splits: u32 = 16;
pub const part_stride: u32 = 514;
pub const max_row_splits: u32 = 16;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { rows: u32, heads: u32, out: Out = .bf16 };
pub const Bind = struct { q: Ref, w: Ref, c: Ref, i: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref };

const Args = extern struct { rows: u32, heads: u32, scale: f32, splits: u32 = 1 };
const names = [_][:0]const u8{ "tf_dsv41_attn_pre_nax_f32", "tf_dsv41_attn_pre_nax_bf16" };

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

pub fn decodeSplits(rows: u32, max_keys: u32) u32 {
    if (rows == 0 or rows > 8) return 1;
    if (max_keys == 0) return if (rows <= 2) 4 else if (rows <= 4) 2 else 1;
    return if (rows <= 2) 8 else if (rows <= 4) 4 else 2;
}

pub const Pipelines = struct {
    pre: [2]mtl.Pipeline,
    segs: mtl.Pipeline,
    part: mtl.Pipeline,
    merge: mtl.Pipeline,
    parts: mtl.Buffer,

    pub fn load(device: mtl.Device) !Pipelines {
        if (!available(device)) return error.Unsupported;
        return loadSource(device, sources.dsv41.csa2_nax);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, compileOptions(mtl));
        defer lib.deinit();
        const f32_pipe = try mtl.Pipeline.init(device, lib, names[0], false);
        errdefer f32_pipe.deinit();
        const bf16_pipe = try mtl.Pipeline.init(device, lib, names[1], false);
        errdefer bf16_pipe.deinit();
        const segs_pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_nax_segs_bf16", false);
        errdefer segs_pipe.deinit();
        const part_pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_nax_part", false);
        errdefer part_pipe.deinit();
        const merge_pipe = try mtl.Pipeline.init(device, lib, "tf_dsv41_attn_dec_nax_merge_bf16", false);
        errdefer merge_pipe.deinit();
        const pbytes: usize = @as(usize, max_row_splits) * 64 * part_stride * 4;
        const parts = try device.buffer(pbytes, mtl.ResourceOptions.private);
        return .{ .pre = .{ f32_pipe, bf16_pipe }, .segs = segs_pipe, .part = part_pipe, .merge = merge_pipe, .parts = parts };
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.pre) |x| x.deinit();
        p.segs.deinit();
        p.part.deinit();
        p.merge.deinit();
        p.parts.deinit();
    }
};

pub fn encodePrompt(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    e.setPipeline(p.pre[@backingInt(c.out)]);
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = 1 }, 8);
    e.dispatchGroups(mtl.Size.of(c.heads / heads_per_group, c.rows, 1), mtl.Size.of(threads, 1, 1));
}

pub fn encodeDecode(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call, max_keys: u32) !void {
    try check(c);
    const sp = if (c.out == .bf16 and c.heads <= 64) decodeSplits(c.rows, max_keys) else 1;
    if (sp <= 1 or sp > max_splits or @as(u64, c.rows) * sp > max_row_splits) return encodePrompt(p, e, b, c);
    const args = Args{ .rows = c.rows, .heads = c.heads, .scale = scale(), .splits = sp };
    e.setPipeline(p.part);
    const pre_refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m };
    for (pre_refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setBuffer(p.parts, 0, 7);
    e.setValue(args, 8);
    e.dispatchGroups(mtl.Size.of(c.heads / heads_per_group, c.rows, sp), mtl.Size.of(threads, 1, 1));
    e.barrier();
    e.setPipeline(p.merge);
    e.setBuffer(p.parts, 0, 0);
    e.setBuffer(b.m.buf, b.m.off, 1);
    e.setBuffer(b.sk.buf, b.sk.off, 2);
    e.setBuffer(b.cs.buf, b.cs.off, 3);
    e.setBuffer(b.o.buf, b.o.off, 4);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(c.heads, c.rows, 1), mtl.Size.of(64, 1, 1));
}

pub fn encodeDecodeSegs(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, segs: Ref, slots: Ref, c: Call) !void {
    try check(c);
    if (c.out != .bf16) return error.BadAttnShape;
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
    for (0..17) |r_usize| {
        const rows: u32 = @intCast(r_usize);
        for ([_]u32{ 0, 512 }) |mk| {
            const sp = decodeSplits(rows, mk);
            try std.testing.expect(sp >= 1 and sp <= max_splits);
            if (sp > 1) try std.testing.expect(@as(u64, rows) * sp <= max_row_splits);
        }
    }
}
