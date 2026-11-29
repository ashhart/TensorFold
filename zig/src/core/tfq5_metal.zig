//! Apple Silicon Metal TFQ5 (`PWV5` v5 + `TFP5` v5, 1.5..5.0 bpw) Split-K decode and BM=64 NAX prefill pipelines.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("frags.zig");
const tfq5 = @import("tfq3_format").tfq5;

pub const Params = extern struct {
    M: u32,
    N: u32,
    C: u32,
    ldx: u32,
    ldo: u32,
    rate_x2: u32,
    split_k: u32,
    flags: u32,
};

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const Weight = struct {
    words: Ref,
    scales: Ref,
    lut_fp16: Ref,
    su: ?Ref = null,
    sv: ?Ref = null,
    n: u32,
    k: u32,
    rate_x2: u32,
};

const decode1_names = [8][]const u8{
    "tf_tfq5_decode1_r3", "tf_tfq5_decode1_r4", "tf_tfq5_decode1_r5", "tf_tfq5_decode1_r6",
    "tf_tfq5_decode1_r7", "tf_tfq5_decode1_r8", "tf_tfq5_decode1_r9", "tf_tfq5_decode1_r10",
};
const decode4_names = [8][]const u8{
    "tf_tfq5_decode4_r3", "tf_tfq5_decode4_r4", "tf_tfq5_decode4_r5", "tf_tfq5_decode4_r6",
    "tf_tfq5_decode4_r7", "tf_tfq5_decode4_r8", "tf_tfq5_decode4_r9", "tf_tfq5_decode4_r10",
};
const prompt_names = [8][]const u8{
    "tf_tfq5_prompt_nax_r3", "tf_tfq5_prompt_nax_r4", "tf_tfq5_prompt_nax_r5", "tf_tfq5_prompt_nax_r6",
    "tf_tfq5_prompt_nax_r7", "tf_tfq5_prompt_nax_r8", "tf_tfq5_prompt_nax_r9", "tf_tfq5_prompt_nax_r10",
};

/// Picks Split-K factor in `1..8` so small-R projections saturate all Apple Silicon GPU cores.
pub fn pickSplitK(n: u32, k: u32, rows: u32) u32 {
    if (rows > 8 or n < 128 or k < 256) return 1;
    const nbr = n >> 7;
    const nbc = k >> 7;
    const r_tiles: u32 = if (rows == 1) 1 else (rows + 3) / 4;
    const active = nbr * r_tiles;
    const target_tgs: u32 = 128;
    if (active >= target_tgs) return 1;
    const want = (target_tgs + active - 1) / active;
    return @max(@as(u32, 1), @min(@as(u32, 8), @min(want, nbc)));
}

pub const Pipelines = struct {
    fwht_x: mtl.Pipeline,
    reduce_sv: mtl.Pipeline,
    decode1: [8]mtl.Pipeline,
    decode4: [8]mtl.Pipeline,
    prompt_nax: [8]mtl.Pipeline,

    pub fn load(gpa: std.mem.Allocator, device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const text = try frags.source(device, gpa, sources.core_tfq5);
        defer gpa.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const fwht_x = try mtl.Pipeline.init(device, lib, "tf_tfq5_fwht_x", false);
        errdefer fwht_x.deinit();
        const reduce_sv = try mtl.Pipeline.init(device, lib, "tf_tfq5_reduce_sv", false);
        errdefer reduce_sv.deinit();

        var d1: [8]mtl.Pipeline = undefined;
        var d4: [8]mtl.Pipeline = undefined;
        var pn: [8]mtl.Pipeline = undefined;
        var made1: usize = 0;
        var made4: usize = 0;
        var madep: usize = 0;
        errdefer {
            for (d1[0..made1]) |p| p.deinit();
            for (d4[0..made4]) |p| p.deinit();
            for (pn[0..madep]) |p| p.deinit();
        }
        for (0..8) |i| {
            d1[i] = try mtl.Pipeline.init(device, lib, decode1_names[i], false);
            made1 += 1;
            d4[i] = try mtl.Pipeline.init(device, lib, decode4_names[i], false);
            made4 += 1;
            pn[i] = try mtl.Pipeline.init(device, lib, prompt_names[i], false);
            madep += 1;
            if (d1[i].simdWidth() != 32 or d1[i].maxThreads() < 256 or pn[i].maxThreads() < 256) {
                return error.UnsupportedTfq5Pipeline;
            }
        }
        return .{ .fwht_x = fwht_x, .reduce_sv = reduce_sv, .decode1 = d1, .decode4 = d4, .prompt_nax = pn };
    }

    pub fn deinit(self: *Pipelines) void {
        self.fwht_x.deinit();
        self.reduce_sv.deinit();
        for (self.decode1) |p| p.deinit();
        for (self.decode4) |p| p.deinit();
        for (self.prompt_nax) |p| p.deinit();
    }
};

fn flagsWord(has_su: bool, has_sv: bool, in_f32: bool, out_f32: bool) u32 {
    return @as(u32, @intFromBool(has_su)) |
        (@as(u32, @intFromBool(has_sv)) << 1) |
        (@as(u32, @intFromBool(in_f32)) << 2) |
        (@as(u32, @intFromBool(out_f32)) << 3);
}

/// Encodes Split-K Metal decode (`split_k_req == 0` picks automatic Split-K; fused `su`/`sv` FWHT-128).
pub fn encodeDecode(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    w: Weight,
    x: Ref,
    y: Ref,
    partials: ?Ref,
    rows: u32,
    ldx: u32,
    ldo: u32,
    split_k_req: u32,
    in_f32: bool,
    out_f32: bool,
) !void {
    if (!tfq5.validRateX2(w.rate_x2)) return error.InvalidTfq5Rate;
    if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
        return error.InvalidTfq5Geometry;
    }
    const idx: usize = @intCast(w.rate_x2 - 3);
    const nbc = w.k >> 7;
    const split_k = if (split_k_req == 0) pickSplitK(w.n, w.k, rows) else @min(split_k_req, nbc);
    const part_ref = if (split_k > 1) (partials orelse return error.MissingPartialsBuffer) else y;
    const su_ref = w.su orelse w.lut_fp16;
    const sv_ref = w.sv orelse w.lut_fp16;
    const params: Params = .{
        .M = rows,
        .N = w.n,
        .C = w.k,
        .ldx = ldx,
        .ldo = ldo,
        .rate_x2 = w.rate_x2,
        .split_k = split_k,
        .flags = flagsWord(w.su != null, w.sv != null, in_f32, out_f32),
    };
    const use_r4 = rows > 1;
    const row_groups: usize = if (use_r4) (rows + 3) / 4 else rows;
    e.setPipeline(if (use_r4) p.decode4[idx] else p.decode1[idx]);
    e.setBuffer(w.words.buf, w.words.off, 0);
    e.setBuffer(w.scales.buf, w.scales.off, 1);
    e.setBuffer(w.lut_fp16.buf, w.lut_fp16.off, 2);
    e.setBuffer(su_ref.buf, su_ref.off, 3);
    e.setBuffer(sv_ref.buf, sv_ref.off, 4);
    e.setBuffer(x.buf, x.off, 5);
    e.setBuffer(y.buf, y.off, 6);
    e.setBuffer(part_ref.buf, part_ref.off, 7);
    e.setValue(params, 8);
    e.dispatchGroups(.{ .width = w.n >> 7, .height = split_k, .depth = row_groups }, .{ .width = 256 });

    if (split_k > 1) {
        e.barrier();
        e.setPipeline(p.reduce_sv);
        e.setBuffer(part_ref.buf, part_ref.off, 0);
        e.setBuffer(sv_ref.buf, sv_ref.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(params, 3);
        e.dispatchGroups(.{ .width = w.n >> 7, .height = rows }, .{ .width = 32 });
    }
}

/// Encodes input `su` + FWHT-128 followed by `BM=64, BN=128` NAX prefill (`tf_tfq5_prompt_nax_r*`).
pub fn encodePromptNax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    w: Weight,
    x: Ref,
    x_rot: Ref,
    y: Ref,
    rows: u32,
    ldx: u32,
    ldo: u32,
    in_f32: bool,
    out_f32: bool,
) !void {
    if (!tfq5.validRateX2(w.rate_x2)) return error.InvalidTfq5Rate;
    if (rows == 0 or w.n == 0 or w.k == 0 or (w.n % 128) != 0 or (w.k % 128) != 0 or ldx < w.k or ldo < w.n) {
        return error.InvalidTfq5Geometry;
    }
    const idx: usize = @intCast(w.rate_x2 - 3);
    const su_ref = w.su orelse w.lut_fp16;
    const sv_ref = w.sv orelse w.lut_fp16;
    const params: Params = .{
        .M = rows,
        .N = w.n,
        .C = w.k,
        .ldx = ldx,
        .ldo = ldo,
        .rate_x2 = w.rate_x2,
        .split_k = 1,
        .flags = flagsWord(w.su != null, w.sv != null, in_f32, out_f32),
    };
    e.setPipeline(p.fwht_x);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(su_ref.buf, su_ref.off, 1);
    e.setBuffer(x_rot.buf, x_rot.off, 2);
    e.setValue(params, 3);
    e.dispatchGroups(.{ .width = w.k >> 7, .height = rows }, .{ .width = 32 });
    e.barrier();

    e.setPipeline(p.prompt_nax[idx]);
    e.setBuffer(w.words.buf, w.words.off, 0);
    e.setBuffer(w.scales.buf, w.scales.off, 1);
    e.setBuffer(w.lut_fp16.buf, w.lut_fp16.off, 2);
    e.setBuffer(sv_ref.buf, sv_ref.off, 3);
    e.setBuffer(x_rot.buf, x_rot.off, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.setValue(params, 6);
    e.dispatchGroups(.{ .width = w.n >> 7, .height = (rows + 63) / 64 }, .{ .width = 256 });
}

test "TFQ5 Metal: Split-K heuristic saturates cores on small-R projections" {
    try std.testing.expectEqual(@as(u32, 4), pickSplitK(4096, 14336, 1));
    try std.testing.expectEqual(@as(u32, 4), pickSplitK(4096, 14336, 4));
    try std.testing.expectEqual(@as(u32, 2), pickSplitK(8192, 14336, 1));
    try std.testing.expectEqual(@as(u32, 1), pickSplitK(14336, 4096, 4));
}
