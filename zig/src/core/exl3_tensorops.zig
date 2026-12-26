//! Opt-in Metal 4 tensor-unit dense EXL3 prefill over the stored trellis: a rotated prepass and a fused rotate-out.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_projection.zig");

/// Rows one launch carries at most.
pub const max_rows: usize = 2048;
/// The widest K the rotated-input lane holds (wo_b's 8192).
pub const max_k: usize = 8192;
/// The rotated fp16 rows of one launch, [row][K]: the one serial lane's buffer, taken only by a load.
pub const rot_lane_bytes: usize = max_rows * max_k * 2;
/// The widths with a tensor kernel, in halves.
pub const halves_set = [_]u16{ 4, 6, 8, 10, 12 };

/// The one prefill mode: off allocates no TensorOps lane, twosum runs BK=16 TwoSum bm32t, turbo runs Stage 3B-Plus.
pub const Mode = enum(u8) { off = 0, twosum = 1, turbo = 2 };

/// Launches on the tensor path so far, process-wide: one a rotated prepass and its dense kernel.
pub var dispatches_tensorops = std.atomic.Value(u64).init(0);
/// Calls that stayed on the exact kernels, a matrix or a row count off the tensor path's, process-wide.
pub var dispatches_fallback = std.atomic.Value(u64).init(0);

var loads = std.atomic.Value(u64).init(0);

pub const Stats = struct { tensorops: u64 = 0, fallback: u64 = 0 };

pub fn stats() Stats {
    return .{ .tensorops = dispatches_tensorops.load(.monotonic), .fallback = dispatches_fallback.load(.monotonic) };
}

pub fn resetStats() void {
    dispatches_tensorops.store(0, .monotonic);
    dispatches_fallback.store(0, .monotonic);
}

/// Whether a Pipelines is loaded in this process: the prompt profile reports the tensor path's launches only then.
pub fn loaded() bool {
    return loads.load(.monotonic) != 0;
}

/// The rotation prepass's constants: tf_exl3_to_rot_in's `a`.
pub const RotArgs = extern struct {
    k: u32,
    rows: u32,
    rows_padded: u32,
    su_signs: u32,
    x_stride: u64,
    rot_stride: u64,
};

/// The dense kernel's constants: tf_exl3_to_dense_*'s `a`.
pub const DenseArgs = extern struct {
    rows: u32,
    rows_padded: u32,
    k: u32,
    n: u32,
    halves: u32,
    codebook: u32,
    sv_signs: u32,
    has_bias: u32,
    output_f32: u32,
    aligned4: u32,
    y_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

comptime {
    if (@sizeOf(RotArgs) != 32 or @offsetOf(RotArgs, "x_stride") != 16) @compileError("TfExl3ToRotArgs ABI moved");
    if (@sizeOf(DenseArgs) != 64 or @offsetOf(DenseArgs, "y_stride") != 40) @compileError("TfExl3ToDenseArgs ABI moved");
}

fn halvesIndex(halves: u16) ?usize {
    for (halves_set, 0..) |h, hi| if (h == halves) return hi;
    return null;
}

fn scaleBytes(len: usize, format: x3.ScaleFormat) usize {
    return len * 2 / (if (format == .packed_signs) @as(usize, 16) else 1);
}

fn aligned4(m: x3.Matrix) bool {
    const base = m.trellis.buffer.gpuAddress() + m.trellis.offset;
    return base % 4 == 0 and m.nStride() % 4 == 0 and (m.kStride() catch return false) % 4 == 0;
}

/// The matrix's storage and both views as the exact kernels check them, against the launch's own counts.
fn validate(m: x3.Matrix, x: x3.View, y: x3.View, r: x3.Rows) !void {
    const storage = try m.storageBytes();
    try x3.check(m.trellis, storage, 2);
    try x3.check(m.suh, scaleBytes(m.k, m.suh_format), 2);
    try x3.check(m.svh, scaleBytes(m.n, m.svh_format), 2);
    if (m.bias) |b| try x3.check(b, m.n * 2, 2);
    if (r.x_stride < m.k or r.y_stride < m.n) return error.InvalidExl3Stride;
    const ob: usize = if (r.output == .f32) 4 else 2;
    const xbytes = ((r.count - 1) * r.x_stride + m.k) * 2;
    const ybytes = ((r.count - 1) * r.y_stride + m.n) * ob;
    try x3.check(x, xbytes, 2);
    try x3.check(y, ybytes, ob);
    try x3.disjoint(x, xbytes, y, ybytes);
    try x3.disjoint(x, xbytes, m.trellis, storage);
    try x3.disjoint(y, ybytes, m.trellis, storage);
}

pub const Pipelines = struct {
    mode: Mode,
    lib: mtl.Library,
    rot_in: mtl.Pipeline,
    dense: [halves_set.len][3]mtl.Pipeline,
    dense_twosum: [halves_set.len]mtl.Pipeline,
    x_rot: mtl.Buffer,

    /// The tensor path's kernels and its one rotated-input lane: refused without Metal 4 tensor units.
    pub fn load(device: mtl.Device) !Pipelines {
        return loadWith(device, .turbo);
    }

    /// Mode-specific load: off allocates nothing, twosum loads only bm32t, turbo loads the Stage 3B-Plus bm16/32/64.
    pub fn loadWith(device: mtl.Device, mode: Mode) !Pipelines {
        if (!device.tensorUnits()) return error.TensorUnitsRequired;
        return loadSourceWith(device, sources.core_exl3_tensorops_dense, mode);
    }

    /// The same kernels from other source: the contract's planted control edits the mul1 multiplier.
    pub fn loadSource(device: mtl.Device, src: []const u8) !Pipelines {
        return loadSourceWith(device, src, .turbo);
    }

    pub fn loadSourceWith(device: mtl.Device, src: []const u8, mode: Mode) !Pipelines {
        if (mode == .off) return error.UnsupportedExl3Mode;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const rot_in = try mtl.Pipeline.init(device, lib, "tf_exl3_to_rot_in", false);
        errdefer rot_in.deinit();
        if (rot_in.simdWidth() != 32 or rot_in.maxThreads() < 128) return error.UnsupportedExl3Simd;
        var dense: [halves_set.len][3]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (0..made) |i| dense[i / 3][i % 3].deinit();
        var dense_twosum: [halves_set.len]mtl.Pipeline = undefined;
        var made_t: usize = 0;
        errdefer for (0..made_t) |i| dense_twosum[i].deinit();
        var name: [64]u8 = undefined;
        if (mode == .turbo) {
            for (halves_set, 0..) |h, hi| {
                for ([_]u32{ 16, 32, 64 }, 0..) |bm, bi| {
                    const kernel = try std.fmt.bufPrint(&name, "tf_exl3_to_dense_h{d}_bm{d}", .{ h, bm });
                    dense[hi][bi] = try mtl.Pipeline.init(device, lib, kernel, false);
                    made += 1;
                    if (dense[hi][bi].simdWidth() != 32 or dense[hi][bi].maxThreads() < 128) return error.UnsupportedExl3Simd;
                }
            }
        } else {
            for (halves_set, 0..) |h, hi| {
                const kernel = try std.fmt.bufPrint(&name, "tf_exl3_to_dense_h{d}_bm32t", .{h});
                dense_twosum[hi] = try mtl.Pipeline.init(device, lib, kernel, false);
                made_t += 1;
                if (dense_twosum[hi].simdWidth() != 32 or dense_twosum[hi].maxThreads() < 128) return error.UnsupportedExl3Simd;
            }
        }
        const x_rot = try device.buffer(rot_lane_bytes, mtl.ResourceOptions.shared);
        errdefer x_rot.deinit();
        @memset(x_rot.contents()[0..rot_lane_bytes], 0);
        _ = loads.fetchAdd(1, .monotonic);
        return .{ .mode = mode, .lib = lib, .rot_in = rot_in, .dense = dense, .dense_twosum = dense_twosum, .x_rot = x_rot };
    }

    pub fn deinit(p: *Pipelines) void {
        switch (p.mode) {
            .turbo => for (&p.dense) |*pair| for (pair) |q| q.deinit(),
            .twosum => for (&p.dense_twosum) |*q| q.deinit(),
            .off => unreachable,
        }
        p.rot_in.deinit();
        p.x_rot.deinit();
        p.lib.deinit();
        _ = loads.fetchSub(1, .monotonic);
        p.* = undefined;
    }
};

/// Fewest rows the tensor path takes.
pub const min_rows: usize = 16;

/// The tensor path takes an unrouted dense matrix of a served width at min_rows rows or more, its K inside the lane.
pub fn supports(m: x3.Matrix, rows: usize, r: x3.Rows) bool {
    if (rows < min_rows or m.k > max_k or m.k % 128 != 0 or m.n % 128 != 0) return false;
    if (r.grouped or r.routes != null or r.input_ids != null or r.output_ids != null) return false;
    return halvesIndex(m.width.halves) != null;
}

/// The M5 tile: 64 rows from 512 once the 64-row tiles fill an 80-core wave (160); else 32 or 16.
pub fn chooseBm(n: usize, rows: usize) u32 {
    const blocks = n / 128;
    if (rows >= 512 and blocks * ((rows + 63) / 64) >= 160) return 64;
    return if (rows >= 32 and blocks * ((rows + 31) / 32) >= 160) 32 else 16;
}

/// One launch of up to max_rows rows: the rotated prepass, a barrier, the dense kernel, a barrier; tail rows zeroed.
pub fn encodeRotWithBm(p: *const Pipelines, e: mtl.ComputeEncoder, m: x3.Matrix, x: x3.View, y: x3.View, rows: u32, r: x3.Rows, bm: u32) !void {
    _ = halvesIndex(m.width.halves) orelse return error.UnsupportedExl3Width;
    if (rows == 0 or rows > max_rows or m.k > max_k or m.k % 128 != 0 or m.n % 128 != 0) return error.UnsupportedExl3Shape;
    var rr = r;
    rr.count = rows;
    try validate(m, x, y, rr);
    const rows_padded = (rows + bm - 1) / bm * bm;
    const k: u32 = @intCast(m.k);
    e.setPipeline(p.rot_in);
    e.setBuffer(x.buffer, x.offset, 0);
    e.setBuffer(m.suh.buffer, m.suh.offset, 1);
    e.setBuffer(p.x_rot, 0, 2);
    e.setValue(RotArgs{
        .k = k,
        .rows = rows,
        .rows_padded = rows_padded,
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .x_stride = r.x_stride,
        .rot_stride = m.k,
    }, 3);
    e.dispatchGroups(mtl.Size.of(m.k / 128, rows_padded / 4, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
}

pub fn encodeDenseKernel(p: *const Pipelines, e: mtl.ComputeEncoder, m: x3.Matrix, x: x3.View, y: x3.View, rows: u32, r: x3.Rows, bm: u32) !void {
    const hi = halvesIndex(m.width.halves) orelse return error.UnsupportedExl3Width;
    if (rows == 0 or rows > max_rows or m.k > max_k or m.k % 128 != 0 or m.n % 128 != 0) return error.UnsupportedExl3Shape;
    const twosum = p.mode == .twosum;
    if (twosum and bm != 32) return error.UnsupportedExl3Shape;
    const bi: usize = if (twosum) 0 else switch (bm) {
        16 => 0,
        32 => 1,
        64 => 2,
        else => return error.UnsupportedExl3Shape,
    };
    var rr = r;
    rr.count = rows;
    try validate(m, x, y, rr);
    const rows_padded = (rows + bm - 1) / bm * bm;
    const k: u32 = @intCast(m.k);
    const bias = m.bias orelse m.svh;
    e.setPipeline(if (twosum) p.dense_twosum[hi] else p.dense[hi][bi]);
    e.setBuffer(m.trellis.buffer, m.trellis.offset, 0);
    e.setBuffer(p.x_rot, 0, 1);
    e.setBuffer(m.svh.buffer, m.svh.offset, 2);
    e.setBuffer(bias.buffer, bias.offset, 3);
    e.setBuffer(y.buffer, y.offset, 4);
    e.setValue(DenseArgs{
        .rows = rows,
        .rows_padded = rows_padded,
        .k = k,
        .n = @intCast(m.n),
        .halves = m.width.halves,
        .codebook = @intCast(@backingInt(m.codebook)),
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
        .output_f32 = @intFromBool(r.output == .f32),
        .aligned4 = @intFromBool(aligned4(m)),
        .y_stride = r.y_stride,
        .tile_k_stride = try m.kStride(),
        .tile_n_stride = m.nStride(),
    }, 5);
    e.dispatchGroups(mtl.Size.of(m.n / 128, rows_padded / bm, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
}

pub fn encodeLaunchWithBm(p: *const Pipelines, e: mtl.ComputeEncoder, m: x3.Matrix, x: x3.View, y: x3.View, rows: u32, r: x3.Rows, bm: u32) !void {
    const eff_bm = if (p.mode == .twosum) @as(u32, 32) else bm;
    try encodeRotWithBm(p, e, m, x, y, rows, r, eff_bm);
    try encodeDenseKernel(p, e, m, x, y, rows, r, eff_bm);
    _ = dispatches_tensorops.fetchAdd(1, .monotonic);
}

pub fn encodeLaunch(p: *const Pipelines, e: mtl.ComputeEncoder, m: x3.Matrix, x: x3.View, y: x3.View, rows: u32, r: x3.Rows) !void {
    const bm: u32 = if (p.mode == .twosum) 32 else chooseBm(m.n, rows);
    return encodeLaunchWithBm(p, e, m, x, y, rows, r, bm);
}

/// `r.count` rows on the tensor path, max_rows a launch; false, counted, leaves the caller on the exact kernels.
pub fn encodeDenseWithBm(p: *const Pipelines, e: mtl.ComputeEncoder, m: x3.Matrix, x: x3.View, y: x3.View, r: x3.Rows, bm: u32) !bool {
    if (!supports(m, r.count, r)) {
        _ = dispatches_fallback.fetchAdd(1, .monotonic);
        return false;
    }
    const ob: usize = if (r.output == .f32) 4 else 2;
    var row: usize = 0;
    while (row < r.count) {
        const rows: u32 = @intCast(@min(r.count - row, max_rows));
        try encodeLaunchWithBm(p, e, m, .{ .buffer = x.buffer, .offset = x.offset + row * r.x_stride * 2 }, .{ .buffer = y.buffer, .offset = y.offset + row * r.y_stride * ob }, rows, r, bm);
        row += rows;
    }
    return true;
}

pub fn encodeDense(p: *const Pipelines, e: mtl.ComputeEncoder, m: x3.Matrix, x: x3.View, y: x3.View, r: x3.Rows) !bool {
    return encodeDenseWithBm(p, e, m, x, y, r, if (p.mode == .twosum) 32 else chooseBm(m.n, r.count));
}

test "the tensor path takes the served widths from 16 rows and leaves routed, grouped or wider matrices alone" {
    var m: x3.Matrix = .{ .trellis = undefined, .suh = undefined, .svh = undefined, .k = 5120, .n = 1280, .width = .{ .halves = 10 } };
    const r: x3.Rows = .{ .count = 256, .x_stride = 5120, .y_stride = 1280 };
    for (halves_set) |h| {
        m.width.halves = h;
        try std.testing.expect(supports(m, 16, r));
    }
    m.width.halves = 10;
    try std.testing.expect(!supports(m, 15, r));
    m.width.halves = 16;
    try std.testing.expect(!supports(m, 256, r));
    m.width.halves = 4;
    m.k = 8320;
    try std.testing.expect(!supports(m, 256, r));
    m.k = 5120;
    var routed = r;
    routed.routes = .{ .ids = .{ .buffer = undefined } };
    try std.testing.expect(!supports(m, 256, routed));
    try std.testing.expectEqual(@as(u32, 32), chooseBm(5120, 192));
    try std.testing.expectEqual(@as(u32, 32), chooseBm(32768, 256));
    try std.testing.expectEqual(@as(u32, 16), chooseBm(1280, 256));
    try std.testing.expectEqual(@as(u32, 16), chooseBm(32768, 31));
}
