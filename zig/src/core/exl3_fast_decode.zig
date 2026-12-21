//! Opt-in compensated-TwoSum mul1 SWAR decode for one to eight rows, 0-ULP exact with the projection lane.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_projection.zig");

pub const Matrix = x3.Matrix;
pub const View = x3.View;

/// Source variants: the default keeps the compensated TwoSum lane; plain_fp32 opts into single-FMA accumulation.
pub const LoadOpts = struct { plain_fp32: bool = false };

/// The row specializations: one, two, four or eight rows a threadgroup (r8 opts in under plain_fp32).
pub const Group = enum(u8) { r1 = 1, r2 = 2, r4 = 4, r8 = 8 };

pub const Args = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    halves: u32,
    su_signs: u32,
    x_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

/// The fused kernel's constants: rotate_in, the walk and rotate_out in one launch, so no sums reach device memory.
pub const OutArgs = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    halves: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32,
    output_f32: u32,
    x_stride: u64,
    y_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

pub const Pipelines = struct {
    r1: mtl.Pipeline,
    r2: mtl.Pipeline,
    r4: mtl.Pipeline,
    out_r1: mtl.Pipeline,
    out_r2: mtl.Pipeline,
    out_r4: mtl.Pipeline,
    plain_fp32: bool = false,
    r8: ?mtl.Pipeline = null,
    out_r8: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadWith(device, .{});
    }

    pub fn loadWith(device: mtl.Device, opts: LoadOpts) !Pipelines {
        if (!opts.plain_fp32) return loadCompiled(device, sources.core_exl3_fast_decode, false);
        const prefix = "#define TF_FAST_DECODE_PLAIN_FP32 1\n";
        var text: [prefix.len + sources.core_exl3_fast_decode.len]u8 = undefined;
        @memcpy(text[0..prefix.len], prefix);
        @memcpy(text[prefix.len..], sources.core_exl3_fast_decode);
        return loadCompiled(device, &text, true);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8, opts: LoadOpts) !Pipelines {
        return loadCompiled(device, text, opts.plain_fp32);
    }

    fn loadCompiled(device: mtl.Device, text: []const u8, plain: bool) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const r1 = try mtl.Pipeline.init(device, lib, "tf_exl3_fast_decode_r1", false);
        errdefer r1.deinit();
        const r2 = try mtl.Pipeline.init(device, lib, "tf_exl3_fast_decode_r2", false);
        errdefer r2.deinit();
        const r4 = try mtl.Pipeline.init(device, lib, "tf_exl3_fast_decode_r4", false);
        errdefer r4.deinit();
        const o1 = try mtl.Pipeline.init(device, lib, "tf_exl3_fast_decode_out_r1", false);
        errdefer o1.deinit();
        const o2 = try mtl.Pipeline.init(device, lib, "tf_exl3_fast_decode_out_r2", false);
        errdefer o2.deinit();
        const o4 = try mtl.Pipeline.init(device, lib, "tf_exl3_fast_decode_out_r4", false);
        errdefer o4.deinit();
        var r8: ?mtl.Pipeline = null;
        var out_r8: ?mtl.Pipeline = null;
        errdefer if (r8) |*q| q.deinit();
        errdefer if (out_r8) |*q| q.deinit();
        if (plain) {
            r8 = try mtl.Pipeline.init(device, lib, "tf_exl3_fast_decode_r8", false);
            out_r8 = try mtl.Pipeline.init(device, lib, "tf_exl3_fast_decode_out_r8", false);
        }
        for ([_]mtl.Pipeline{ r1, r2, r4 }) |p|
            if (p.simdWidth() != 32 or p.maxThreads() < 256) return error.UnsupportedExl3Simd;
        for ([_]mtl.Pipeline{ o1, o2, o4 }) |p|
            if (p.simdWidth() != 32 or p.maxThreads() < 512) return error.UnsupportedExl3Simd;
        if (r8) |q|
            if (q.simdWidth() != 32 or q.maxThreads() < 256) return error.UnsupportedExl3Simd;
        if (out_r8) |q|
            if (q.simdWidth() != 32 or q.maxThreads() < 512) return error.UnsupportedExl3Simd;
        return .{
            .r1 = r1,
            .r2 = r2,
            .r4 = r4,
            .out_r1 = o1,
            .out_r2 = o2,
            .out_r4 = o4,
            .plain_fp32 = plain,
            .r8 = r8,
            .out_r8 = out_r8,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.r8) |*q| q.deinit();
        if (p.out_r8) |*q| q.deinit();
        p.r1.deinit();
        p.r2.deinit();
        p.r4.deinit();
        p.out_r1.deinit();
        p.out_r2.deinit();
        p.out_r4.deinit();
    }
};

/// Below this width the fused tile launches too few threadgroups, so the 16-column pair wins; it reads width only.
pub const narrow_max_n: usize = 16384;

/// The group a decode of `rows` rows takes: one, two, or four rows a threadgroup.
pub fn group(rows: u32) Group {
    return if (rows == 1) .r1 else if (rows == 2) .r2 else .r4;
}

/// The group under loaded pipelines: plain mode takes eight rows a threadgroup above four rows.
fn groupFor(p: *const Pipelines, rows: u32) Group {
    return if (p.plain_fp32 and rows > 4) .r8 else group(rows);
}

pub fn eligible(m: Matrix, rows: u32) bool {
    if (rows == 0 or rows > 8) return false;
    if (m.codebook != .mul1) return false;
    const h = m.width.halves;
    if (!(h == 4 or h == 6 or h == 8 or h == 10 or h == 12)) return false;
    if (m.k % 128 != 0 or m.n % 16 != 0) return false;
    _ = m.kStride() catch return false;
    return true;
}

fn args(m: Matrix, rows: u32) !Args {
    return .{
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .rows = rows,
        .halves = m.width.halves,
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .x_stride = m.k,
        .tile_k_stride = try m.kStride(),
        .tile_n_stride = m.nStride(),
    };
}

fn bind(e: anytype, v: View, index: usize) void {
    e.setBuffer(v.buffer, v.offset, index);
}

/// `which`'s kernel over `rows` rows (ceil(rows / R) groups), loads as the bound pointers allow; caller barriers.
pub fn encodeSumsAs(p: *const Pipelines, e: anytype, m: Matrix, in: View, sums_out: View, rows: u32, which: Group) !void {
    if (!eligible(m, rows)) return error.UnsupportedExl3FastDecode;
    const r: u32 = @backingInt(which);
    e.setPipeline(switch (which) {
        .r1 => p.r1,
        .r2 => p.r2,
        .r4 => p.r4,
        .r8 => p.r8.?,
    });
    bind(e, in, 0);
    bind(e, m.suh, 1);
    bind(e, m.trellis, 2);
    bind(e, sums_out, 3);
    e.setValue(try args(m, rows), 4);
    e.dispatchGroups(.{ .width = m.n / 16, .height = (rows + r - 1) / r }, .{ .width = 256 });
}

/// `which`'s fused kernel: rotate_in, the walk and rotate_out into `out` in one launch; `n % 128 == 0`, no scratch.
pub fn encodeOutAs(p: *const Pipelines, e: anytype, m: Matrix, in: View, out: View, rows: u32, f32_out: bool, which: Group, trail_barrier: bool) !void {
    if (!eligible(m, rows) or m.n % 128 != 0) return error.UnsupportedExl3FastDecode;
    const r: u32 = @backingInt(which);
    e.setPipeline(switch (which) {
        .r1 => p.out_r1,
        .r2 => p.out_r2,
        .r4 => p.out_r4,
        .r8 => p.out_r8.?,
    });
    const a: OutArgs = .{
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .rows = rows,
        .halves = m.width.halves,
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
        .output_f32 = @intFromBool(f32_out),
        .x_stride = m.k,
        .y_stride = m.n,
        .tile_k_stride = try m.kStride(),
        .tile_n_stride = m.nStride(),
    };
    bind(e, in, 0);
    bind(e, m.suh, 1);
    bind(e, m.trellis, 2);
    bind(e, m.svh, 3);
    bind(e, m.bias orelse m.svh, 4);
    bind(e, out, 5);
    e.setValue(a, 6);
    e.dispatchGroups(.{ .width = m.n / 128, .height = (rows + r - 1) / r }, .{ .width = 512 });
    if (trail_barrier) e.barrier();
}

/// One to eight rows through `m` fused into `out` on the group `rows` takes; a barrier after only when asked.
pub fn encodeOut(p: *const Pipelines, e: anytype, m: Matrix, in: View, out: View, rows: u32, f32_out: bool, trail_barrier: bool) !void {
    return encodeOutAs(p, e, m, in, out, rows, f32_out, groupFor(p, rows), trail_barrier);
}

/// The fp32 sums of `rows` rows through `m`: the group `rows` takes; no barrier after.
pub fn encodeSums(p: *const Pipelines, e: anytype, m: Matrix, in: View, sums_out: View, rows: u32) !void {
    return encodeSumsAs(p, e, m, in, sums_out, rows, groupFor(p, rows));
}

pub fn rotateOut(p: *const x3.Pipelines, e: anytype, m: Matrix, sums: View, out: View, rows: u32, f32_out: bool) !void {
    const a: x3.Args = .{
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .rows = rows,
        .halves = m.width.halves,
        .codebook = @intCast(@backingInt(m.codebook)),
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
        .output_f32 = @intFromBool(f32_out),
        .input_ids = 0,
        .output_ids = 0,
        .routed = 0,
        .expert_id = 0,
        .repeat = 1,
        .indexed = 0,
        .experts = 0,
        .x_stride = m.k,
        .y_stride = m.n,
        .tile_k_stride = try m.kStride(),
        .tile_n_stride = m.nStride(),
    };
    e.setPipeline(p.rotate_out);
    bind(e, sums, 0);
    bind(e, m.svh, 1);
    bind(e, m.bias orelse m.svh, 2);
    bind(e, out, 3);
    e.setValue(a, 4);
    bind(e, sums, 5);
    bind(e, sums, 6);
    bind(e, sums, 7);
    e.dispatchGroups(.{ .width = m.n / 128, .height = rows }, .{ .width = 32 });
}

/// `which`'s group: the fp32 sums into `scratch`, then the exact lane's rotate_out into `out`; `n % 128 == 0`.
pub fn encodeAs(p: *const Pipelines, proj: *const x3.Pipelines, e: anytype, m: Matrix, in: View, out: View, scratch: View, rows: u32, f32_out: bool, which: Group) !void {
    try encodeSumsAs(p, e, m, in, scratch, rows, which);
    e.barrier();
    try rotateOut(proj, e, m, scratch, out, rows, f32_out);
    e.barrier();
}

/// One to eight rows through `m` on the group `rows` takes; `scratch` holds the fp32 sums (`rows * n * 4` bytes).
pub fn encode(p: *const Pipelines, proj: *const x3.Pipelines, e: anytype, m: Matrix, in: View, out: View, scratch: View, rows: u32, f32_out: bool) !void {
    return encodeAs(p, proj, e, m, in, out, scratch, rows, f32_out, groupFor(p, rows));
}

/// One projection of a wave: its matrix, its input row and the output it lands in.
pub const WaveItem = struct { m: Matrix, in: View, out: View, f32_out: bool = false };

/// The fp32 sums a wave item takes from `scratch`: its rows' sums, 16-byte aligned.
fn waveSumsBytes(m: Matrix, rows: u32) !usize {
    return (@as(usize, rows) * m.n * 4 + 15) & ~@as(usize, 15);
}

/// One to eight items: every sums launch into its own scratch slice, one barrier, every rotate_out; caller's barrier.
pub fn encodeWave(p: *const Pipelines, proj: *const x3.Pipelines, e: anytype, items: []const WaveItem, rows: u32, scratch: View, trail_barrier: bool) !void {
    if (items.len == 0 or items.len > 8) return error.UnsupportedExl3FastDecode;
    var offs: [8]usize = undefined;
    var need: usize = 0;
    for (items, 0..) |it, i| {
        if (!eligible(it.m, rows) or it.m.n % 128 != 0) return error.UnsupportedExl3FastDecode;
        offs[i] = need;
        need += try waveSumsBytes(it.m, rows);
    }
    if (scratch.buffer.length() -| scratch.offset < need) return error.ScratchTooSmall;
    for (items, 0..) |it, i| {
        const sums: View = .{ .buffer = scratch.buffer, .offset = scratch.offset + offs[i] };
        try encodeSums(p, e, it.m, it.in, sums, rows);
    }
    e.barrier();
    for (items, 0..) |it, i| {
        const sums: View = .{ .buffer = scratch.buffer, .offset = scratch.offset + offs[i] };
        try rotateOut(proj, e, it.m, sums, it.out, rows, it.f32_out);
    }
    if (trail_barrier) e.barrier();
}

/// `m` through the cheaper path for its width: fused from `narrow_max_n` up, else sums into `scratch` plus rotate_out.
pub fn encodeHybrid(p: *const Pipelines, proj: *const x3.Pipelines, e: anytype, m: Matrix, in: View, out: View, scratch: View, rows: u32, f32_out: bool, trail_barrier: bool) !void {
    if (!eligible(m, rows) or m.n % 128 != 0) return error.UnsupportedExl3FastDecode;
    if (m.n >= narrow_max_n) return encodeOut(p, e, m, in, out, rows, f32_out, trail_barrier);
    const need = try waveSumsBytes(m, rows);
    if (scratch.buffer.length() -| scratch.offset < need) return error.ScratchTooSmall;
    try encodeSums(p, e, m, in, scratch, rows);
    e.barrier();
    try rotateOut(proj, e, m, scratch, out, rows, f32_out);
    if (trail_barrier) e.barrier();
}

/// The shared expert's w1 and w3 sums in one wave (no barrier between them), then the exact lane's clamped SwiGLU.
pub fn encodeGateUp(p: *const Pipelines, gp: *const x3.gate_up.Pipelines, e: anytype, w1: Matrix, w3: Matrix, in: View, y: View, yq: View, rows: u32, limit: f32, scratch: View) !void {
    if (!eligible(w1, rows) or !eligible(w3, rows)) return error.UnsupportedExl3FastDecode;
    if (w1.k != w3.k or w1.n != w3.n or w1.n % 128 != 0) return error.UnsupportedExl3FastDecode;
    const sums_bytes = (@as(usize, rows) * w1.n * 4 + 15) & ~@as(usize, 15);
    if (scratch.buffer.length() -| scratch.offset < 2 * sums_bytes) return error.ScratchTooSmall;
    const sg = scratch;
    const su: View = .{ .buffer = scratch.buffer, .offset = scratch.offset + sums_bytes };
    try encodeSums(p, e, w1, in, sg, rows);
    try encodeSums(p, e, w3, in, su, rows);
    e.barrier();
    const r: x3.Rows = .{ .count = rows, .x_stride = w1.k, .y_stride = w1.n };
    const ag = try x3.matrixArgs(w1, in, y, sg, r);
    const au = try x3.matrixArgs(w3, in, yq, su, r);
    e.setPipeline(gp.swiglu);
    bind(e, sg, 0);
    bind(e, su, 1);
    bind(e, w1.svh, 2);
    bind(e, w3.svh, 3);
    bind(e, w1.bias orelse w1.svh, 4);
    bind(e, w3.bias orelse w3.svh, 5);
    bind(e, y, 6);
    bind(e, yq, 7);
    e.setValue(ag, 8);
    e.setValue(au, 9);
    e.setValue(limit, 10);
    e.dispatchGroups(.{ .width = w1.n / 128, .height = rows }, .{ .width = 32 });
    e.barrier();
}
