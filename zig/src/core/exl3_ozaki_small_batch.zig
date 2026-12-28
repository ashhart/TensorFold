//! Batched single-launch exact small-row EXL3 mul1 wave (wo_a slices and wq_a+wkv projections).
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_projection.zig");
const small = @import("exl3_ozaki_small.zig");

const max_items = small.max_wave_slots;

pub const BatchItem = extern struct {
    x: u64,
    su: u64,
    trellis: u64,
    sv: u64,
    bias: u64,
    sums: u64,
    y: u64,
    xq: u64 = 0,
    ex: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    n: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32,
    output_f32: u32,
    pad: u32 = 0,
};

pub const BatchArgs = extern struct {
    k: u32,
    max_n: u32,
    rows: u32,
    count: u32,
    halves: u32,
    epoch: u32,
};

comptime {
    if (@sizeOf(BatchItem) != 112 or @sizeOf(BatchArgs) != 24)
        @compileError("exl3_ozaki_small_batch ABI mismatch");
}

pub const Pipelines = struct {
    r: [3][3]mtl.Pipeline,
    rot_out: mtl.Pipeline,

    pub fn loadFromLib(device: mtl.Device, lib: mtl.Library) !Pipelines {
        const names = [3][3][:0]const u8{
            .{ "tf_ozaki_small_batch_r1_h8", "tf_ozaki_small_batch_r2_h8", "tf_ozaki_small_batch_r4_h8" },
            .{ "tf_ozaki_small_batch_r1_h10", "tf_ozaki_small_batch_r2_h10", "tf_ozaki_small_batch_r4_h10" },
            .{ "tf_ozaki_small_batch_r1_h12", "tf_ozaki_small_batch_r2_h12", "tf_ozaki_small_batch_r4_h12" },
        };
        var p: Pipelines = undefined;
        var ri: usize = 0;
        errdefer {
            var k: usize = 0;
            while (k < ri) : (k += 1) p.r[k / 3][k % 3].deinit();
        }
        for (0..3) |hi| for (0..3) |gi| {
            p.r[hi][gi] = try mtl.Pipeline.init(device, lib, names[hi][gi], false);
            ri += 1;
            const need_t: usize = if (gi == 0) 512 else 256;
            if (p.r[hi][gi].simdWidth() != 32 or p.r[hi][gi].maxThreads() < need_t) return error.UnsupportedExl3Simd;
        };
        p.rot_out = try mtl.Pipeline.init(device, lib, "tf_ozaki_small_batch_rot_out", false);
        errdefer p.rot_out.deinit();
        if (p.rot_out.simdWidth() != 32 or p.rot_out.maxThreads() < 32) return error.UnsupportedExl3Simd;
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.rot_out.deinit();
        for (&p.r) |*row| for (row) |*q| q.deinit();
    }
};

fn widthIndex(halves: u32) ?usize {
    return switch (halves) {
        8 => 0,
        10 => 1,
        12 => 2,
        else => null,
    };
}

/// True when `items` share one `k` and `halves` (<= 5120 for legacy r1) so all items run in one 3D launch.
pub fn eligible(items: []const small.WaveItem, rows: u32) bool {
    if (items.len < 2 or items.len > max_items or rows == 0) return false;
    const k0 = items[0].m.k;
    const h0 = items[0].m.width.halves;
    if (widthIndex(h0) == null) return false;
    if (small.group(rows) == .r1 and k0 > 5120) return false;
    for (items) |it| {
        if (it.m.k != k0 or it.m.width.halves != h0) return false;
    }
    return true;
}

/// Single-launch batched sums + barrier + single-launch batched rotate_out/fixup for `items`.
pub fn encodeWave(
    p: *const small.Pipelines,
    e: anytype,
    items: []const small.WaveItem,
    offs: []const usize,
    rows: u32,
    scratch: x3.View,
    ep: u32,
    trail_barrier: bool,
) !void {
    _ = trail_barrier;
    if (!eligible(items, rows) or offs.len != items.len or rows > 4096) return error.UnsupportedExl3OzakiSmall;
    const hi = widthIndex(items[0].m.width.halves) orelse return error.UnsupportedExl3OzakiSmall;
    var desc: [max_items]BatchItem = undefined;
    var max_n: u32 = 0;
    for (items, 0..) |it, i| {
        const m = it.m;
        if (!small.eligible(m, rows)) return error.UnsupportedExl3OzakiSmall;
        const ob: usize = if (it.f32_out) 4 else 2;
        const xbytes = @as(usize, rows) * m.k * 2;
        const ybytes = @as(usize, rows) * m.n * ob;
        const sbytes = @as(usize, rows) * m.n * 4;
        try x3.check(it.in, xbytes, 2);
        try x3.check(it.out, ybytes, ob);
        try x3.check(m.trellis, try m.storageBytes(), 2);
        const su_b = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
        const sv_b = m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1);
        try x3.check(m.suh, su_b, 2);
        try x3.check(m.svh, sv_b, 2);
        if (m.bias) |b| try x3.check(b, m.n * 2, 2);
        const bias_v = m.bias orelse m.svh;
        const sums_v: x3.View = .{ .buffer = scratch.buffer, .offset = scratch.offset + offs[i] };
        try x3.check(sums_v, sbytes, 4);
        try x3.disjoint(it.in, xbytes, it.out, ybytes);
        try x3.disjoint(it.in, xbytes, sums_v, sbytes);
        try x3.disjoint(it.out, ybytes, sums_v, sbytes);
        for (items[0..i]) |prev| {
            const pob: usize = if (prev.f32_out) 4 else 2;
            const pxb = @as(usize, rows) * prev.m.k * 2;
            const pyb = @as(usize, rows) * prev.m.n * pob;
            try x3.disjoint(prev.out, pyb, it.out, ybytes);
            try x3.disjoint(prev.in, pxb, it.out, ybytes);
            try x3.disjoint(it.in, xbytes, prev.out, pyb);
        }
        e.useResource(it.in.buffer, mtl.ResourceUsage.read);
        e.useResource(m.suh.buffer, mtl.ResourceUsage.read);
        e.useResource(m.trellis.buffer, mtl.ResourceUsage.read);
        e.useResource(m.svh.buffer, mtl.ResourceUsage.read);
        if (m.bias) |b| e.useResource(b.buffer, mtl.ResourceUsage.read);
        e.useResource(it.out.buffer, mtl.ResourceUsage.write);
        desc[i] = .{
            .x = it.in.buffer.gpuAddress() + it.in.offset,
            .su = m.suh.buffer.gpuAddress() + m.suh.offset,
            .trellis = m.trellis.buffer.gpuAddress() + m.trellis.offset,
            .sv = m.svh.buffer.gpuAddress() + m.svh.offset,
            .bias = bias_v.buffer.gpuAddress() + bias_v.offset,
            .sums = sums_v.buffer.gpuAddress() + sums_v.offset,
            .y = it.out.buffer.gpuAddress() + it.out.offset,
            .tile_k_stride = @intCast(try m.kStride()),
            .tile_n_stride = @intCast(m.nStride()),
            .n = @intCast(m.n),
            .su_signs = @intFromBool(m.suh_format == .packed_signs),
            .sv_signs = @intFromBool(m.svh_format == .packed_signs),
            .has_bias = @intFromBool(m.bias != null),
            .output_f32 = @intFromBool(it.f32_out),
        };
        if (m.n > max_n) max_n = @intCast(m.n);
    }
    e.useResource(scratch.buffer, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    const args: BatchArgs = .{
        .k = @intCast(items[0].m.k),
        .max_n = max_n,
        .rows = rows,
        .count = @intCast(items.len),
        .halves = items[0].m.width.halves,
        .epoch = ep,
    };
    const which = small.group(rows);
    const gi: usize = switch (which) {
        .r1 => 0,
        .r2 => 1,
        .r4 => 2,
    };
    const rg: u32 = @backingInt(which);
    const thr: usize = if (which == .r1) 512 else 256;
    e.setPipeline(p.batch.r[hi][gi]);
    e.setBytes(std.mem.sliceAsBytes(desc[0..items.len]), 0);
    e.setBuffer(p.fix_buf, 0, 1);
    e.setValue(args, 2);
    e.dispatchGroups(.{ .width = max_n / 16, .height = (rows + rg - 1) / rg, .depth = items.len }, .{ .width = thr });
    e.barrier();
    e.setPipeline(p.batch.rot_out);
    e.setBytes(std.mem.sliceAsBytes(desc[0..items.len]), 0);
    e.setBuffer(p.mul1_w_int, 0, 1);
    e.setBuffer(p.fix_buf, 0, 2);
    e.setBuffer(p.cum_fixup, 0, 3);
    e.setValue(args, 4);
    e.dispatchGroups(.{ .width = max_n / 128, .height = rows, .depth = items.len }, .{ .width = 32 });
    e.barrier();
}

pub fn wideR1ScratchBytes(m: x3.Matrix) usize {
    return small.small_pre.scratchBytes(m, 1) catch 0;
}

pub fn wideR1Eligible(m: x3.Matrix, rows: u32, avail: usize) bool {
    if (rows != 1 or !small.eligible(m, 1)) return false;
    const need = small.small_pre.scratchBytes(m, 1) catch return false;
    return avail >= need;
}

/// Single-row pre-rotated exact path: forwards to unified rot_enc -> pre16 -> rot_out.
pub fn encodeWideR1(
    p: *const small.Pipelines,
    e: anytype,
    m: x3.Matrix,
    in: x3.View,
    out: x3.View,
    scratch: x3.View,
    f32_out: bool,
    trail_barrier: bool,
) !void {
    _ = trail_barrier;
    return small.small_pre.encodePre(p, e, m, in, out, scratch, 1, f32_out);
}

pub fn rotateOut(proj: *const x3.Pipelines, e: anytype, m: x3.Matrix, sums: x3.View, out: x3.View, rows: u32, f32_out: bool) !void {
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
    e.setPipeline(proj.rotate_out);
    e.setBuffer(sums.buffer, sums.offset, 0);
    e.setBuffer(m.svh.buffer, m.svh.offset, 1);
    const bv = m.bias orelse m.svh;
    e.setBuffer(bv.buffer, bv.offset, 2);
    e.setBuffer(out.buffer, out.offset, 3);
    e.setValue(a, 4);
    e.setBuffer(sums.buffer, sums.offset, 5);
    e.setBuffer(sums.buffer, sums.offset, 6);
    e.setBuffer(m.svh.buffer, m.svh.offset, 7);
    e.dispatchGroups(.{ .width = m.n / 128, .height = rows }, .{ .width = 32 });
}
