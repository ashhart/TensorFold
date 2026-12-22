//! Explicitly enabled GPU load-time c4x2 expert storage; W2 reductions differ from the dense path.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const kernels = @import("kernels.zig");
const comp_k = @import("kernels_moe_comp.zig");
const pack = @import("weights_pack.zig");

pub const CompMeta = comp_k.CompMeta;

pub const CompactMoe = struct {
    slab: mtl.Buffer,
    metas: mtl.Buffer,
    g_lut: mtl.Buffer,
    orig_bytes: usize,
    comp_bytes: usize,
};

inline fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

inline fn align4(v: u32) u32 {
    return (v + 3) & ~@as(u32, 3);
}

pub const Plan = struct {
    metas: []CompMeta,
    kept_idx: []u16,
    kept_offs: []u32,
    g_lut: []u8,
    total_live: u64,
    max_live_I: u32,
    comp_bytes: usize,

    pub fn deinit(pl: *Plan, gpa: std.mem.Allocator) void {
        gpa.free(pl.metas);
        gpa.free(pl.kept_idx);
        gpa.free(pl.kept_offs);
        gpa.free(pl.g_lut);
    }
};

/// Build exact c4x2 layout from per-(expert, 32-group) live neuron bitmasks.
pub fn buildPlan(gpa: std.mem.Allocator, live_masks: []const u32, E: u32, I: u32, L: u32) !Plan {
    if (E == 0 or I == 0 or I % 32 != 0 or I > 8192 or L == 0 or L % 32 != 0 or live_masks.len != @as(usize, E) * (I / 32))
        return error.InvalidCompactGeometry;
    const groups: usize = I / 32;
    const metas = try gpa.alloc(CompMeta, E);
    errdefer gpa.free(metas);
    const kept_offs = try gpa.alloc(u32, E);
    errdefer gpa.free(kept_offs);

    var kept_list: std.ArrayList(u16) = .empty;
    errdefer kept_list.deinit(gpa);
    var glut_list: std.ArrayList(u8) = .empty;
    errdefer glut_list.deinit(gpa);

    var total_live: u64 = 0;
    var max_live_I: u32 = 0;
    var slab_off: usize = 0;
    const w1_rowb: usize = L / 2;
    const w1s_rowb: usize = L / 32;
    const w2s_e: usize = @as(usize, L) * groups;

    for (0..E) |ei| {
        const g_lut_off: u32 = @intCast(glut_list.items.len);
        const k_off: u32 = @intCast(kept_list.items.len);
        kept_offs[ei] = k_off;
        var n_ch4: u32 = 0;

        for (0..groups) |g| {
            const mask = live_masks[ei * groups + g];
            if (mask == 0) continue;
            var live_cnt: u32 = 0;
            var live_buf: [32]u16 = undefined;
            var dead_buf: [32]u16 = undefined;
            var dead_cnt: u32 = 0;
            const base: u16 = @intCast(g * 32);
            for (0..32) |o| {
                const idx: u16 = base + @as(u16, @intCast(o));
                if ((mask & (@as(u32, 1) << @intCast(o))) != 0) {
                    live_buf[live_cnt] = idx;
                    live_cnt += 1;
                } else {
                    dead_buf[dead_cnt] = idx;
                    dead_cnt += 1;
                }
            }
            const c4: u32 = (live_cnt + 3) & ~@as(u32, 3);
            try kept_list.appendSlice(gpa, live_buf[0..live_cnt]);
            const pad = c4 - live_cnt;
            if (pad > 0) try kept_list.appendSlice(gpa, dead_buf[0..pad]);
            const ch_here = c4 / 4;
            for (0..ch_here) |_| try glut_list.append(gpa, @intCast(g));
            n_ch4 += ch_here;
        }
        // Keep n_ch4 even so c4x2 pair loads are always full 8-weight uint loads!
        if ((n_ch4 & 1) != 0) {
            try kept_list.appendSlice(gpa, &.{ 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF });
            try glut_list.append(gpa, 0);
            n_ch4 += 1;
        }
        // Align g_lut_off for next expert to 4 bytes
        while ((glut_list.items.len & 3) != 0) try glut_list.append(gpa, 0);

        const live_I: u32 = n_ch4 * 4;
        const w2_row_bytes: u32 = @intCast(align16(@as(usize, n_ch4) * 2));
        const w1p_off = slab_off;
        slab_off = align16(slab_off + @as(usize, live_I) * w1_rowb);
        const w1s_off = slab_off;
        slab_off = align16(slab_off + @as(usize, live_I) * w1s_rowb);
        const w2p_off = slab_off;
        slab_off = align16(slab_off + @as(usize, L) * w2_row_bytes);
        const w2s_off = slab_off;
        slab_off = align16(slab_off + w2s_e);

        metas[ei] = .{
            .live_I = live_I,
            .n_ch4 = n_ch4,
            .w2_row_bytes = w2_row_bytes,
            .g_lut_off = g_lut_off,
            .w1p_off = @intCast(w1p_off),
            .w1s_off = @intCast(w1s_off),
            .w2p_off = @intCast(w2p_off),
            .w2s_off = @intCast(w2s_off),
        };
        total_live += live_I;
        if (live_I > max_live_I) max_live_I = live_I;
    }

    const kept_idx = try kept_list.toOwnedSlice(gpa);
    errdefer gpa.free(kept_idx);
    const g_lut = try glut_list.toOwnedSlice(gpa);
    return .{
        .metas = metas,
        .kept_idx = kept_idx,
        .kept_offs = kept_offs,
        .g_lut = g_lut,
        .total_live = total_live,
        .max_live_I = max_live_I,
        .comp_bytes = @max(slab_off, 16),
    };
}

/// Compact eligible exact-zero storage after the caller opts into the experimental arithmetic.
pub fn maybeCompact(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    owned: *pack.Owned,
    c: *const config.Config,
    raw_slab: mtl.Buffer,
    raw_w1s_off: usize,
    raw_w2_off: usize,
    raw_w2s_off: usize,
    raw_total_bytes: usize,
) !?CompactMoe {
    const E = c.experts;
    const I = c.moe_inter;
    const L = c.latent;
    if (!supportsDeviceGeometry(E, I, L)) return null;

    const groups: u32 = I / 32;
    const w1p_e: u64 = @as(u64, I) * (L / 2);
    const w1s_e: u64 = @as(u64, I) * (L / 32);
    const w2p_e: u64 = @as(u64, L) * (I / 2);
    const w2s_e: u64 = @as(u64, L) * groups;

    const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const mask_count: usize = @as(usize, E) * groups;
    const mask_buf = try device.buffer(mask_count * 4, shared_opts);
    defer mask_buf.deinit();

    // Scan W2 column codes before allocating compact storage.
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        enc.setPipeline(k.comp.scan_w2_live);
        enc.setBuffer(raw_slab, raw_w2_off, 0);
        enc.setBuffer(mask_buf, 0, 1);
        enc.setValue(comp_k.CompScanArgs{ .E = E, .I = I, .L = L, .w2p_stride = w2p_e }, 2);
        enc.dispatchGroups(mtl.Size.of(groups, E, 1), mtl.Size.of(32, 1, 1));
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailed;
    }

    // Quick CPU check: count live c4 neurons across all experts; skip compaction if <5% saved.
    const masks = mask_buf.slice(u32, mask_count);
    var est_live: u64 = 0;
    for (masks) |m| {
        const cnt: u32 = @popCount(m);
        if (cnt > 0) est_live += (cnt + 3) & ~@as(u32, 3);
    }
    const total_orig: u64 = @as(u64, E) * I;
    if (est_live * 100 > total_orig * 95) return null;

    var plan = try buildPlan(gpa, masks, E, I, L);
    defer plan.deinit(gpa);
    if (plan.comp_bytes + plan.metas.len * @sizeOf(CompMeta) + plan.g_lut.len >= raw_total_bytes * 96 / 100) {
        return null;
    }

    // Step 2: Upload metadata/LUT/kept_idx staging buffers, compact on GPU into Private slab, release raw slab!
    const metas_bytes = @as(usize, E) * @sizeOf(CompMeta);
    const glut_bytes = @max(plan.g_lut.len, 16);
    const kept_bytes = @max(plan.kept_idx.len * 2, 16);
    const koffs_bytes = @as(usize, E) * 4;

    const st_metas = try device.buffer(metas_bytes, shared_opts);
    defer st_metas.deinit();
    @memcpy(st_metas.slice(CompMeta, E), plan.metas);

    const st_glut = try device.buffer(glut_bytes, shared_opts);
    defer st_glut.deinit();
    if (plan.g_lut.len > 0) @memcpy(st_glut.slice(u8, plan.g_lut.len), plan.g_lut);

    const st_kept = try device.buffer(kept_bytes, shared_opts);
    defer st_kept.deinit();
    if (plan.kept_idx.len > 0) @memcpy(st_kept.slice(u16, plan.kept_idx.len), plan.kept_idx);

    const st_koffs = try device.buffer(koffs_bytes, shared_opts);
    defer st_koffs.deinit();
    @memcpy(st_koffs.slice(u32, E), plan.kept_offs);

    const comp_slab = try owned.allocBuf(device, plan.comp_bytes);
    const comp_metas = try owned.allocBuf(device, metas_bytes);
    const comp_glut = try owned.allocBuf(device, glut_bytes);

    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const be = cb.blit();
        be.copy(st_metas, 0, comp_metas, 0, metas_bytes);
        be.copy(st_glut, 0, comp_glut, 0, glut_bytes);
        be.end();

        const enc = cb.compute(.concurrent);
        const pa = comp_k.CompPackArgs{
            .E = E,
            .I = I,
            .L = L,
            .max_live_I = plan.max_live_I,
            .w1p_stride = w1p_e,
            .w1s_stride = w1s_e,
            .w2p_stride = w2p_e,
            .w2s_stride = w2s_e,
        };
        if (plan.max_live_I > 0) {
            enc.setPipeline(k.comp.compact_w1);
            enc.setBuffer(raw_slab, 0, 0);
            enc.setBuffer(raw_slab, raw_w1s_off, 1);
            enc.setBuffer(comp_slab, 0, 2);
            enc.setBuffer(st_metas, 0, 3);
            enc.setBuffer(st_kept, 0, 4);
            enc.setBuffer(st_koffs, 0, 5);
            enc.setValue(pa, 6);
            enc.dispatchGroups(mtl.Size.of((plan.max_live_I + 3) / 4, E, 1), mtl.Size.of(128, 1, 1));
        }
        enc.setPipeline(k.comp.compact_w2);
        enc.setBuffer(raw_slab, raw_w2_off, 0);
        enc.setBuffer(raw_slab, raw_w2s_off, 1);
        enc.setBuffer(comp_slab, 0, 2);
        enc.setBuffer(st_metas, 0, 3);
        enc.setBuffer(st_kept, 0, 4);
        enc.setBuffer(st_koffs, 0, 5);
        enc.setValue(pa, 6);
        enc.dispatchGroups(mtl.Size.of((L + 3) / 4, E, 1), mtl.Size.of(128, 1, 1));
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailed;
    }

    // Release raw storage only after all packing commands complete.
    owned.releaseBuf(raw_slab, raw_total_bytes);

    return .{
        .slab = comp_slab,
        .metas = comp_metas,
        .g_lut = comp_glut,
        .orig_bytes = raw_total_bytes,
        .comp_bytes = plan.comp_bytes + metas_bytes + glut_bytes,
    };
}

test "c4x2 buildPlan produces even n_ch4, 16B alignment, and handles empty/odd experts" {
    const gpa = std.testing.allocator;
    // E=3, I=64, L=64: e=0 empty, e=1 odd ch4 padded to even, e=2 multi-group odd padded to 4 ch4.
    const masks = [_]u32{
        0,           0,
        (1 << 5),    0,
        0b101010101, 0b1111,
    };
    var pl = try buildPlan(gpa, &masks, 3, 64, 64);
    defer pl.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0), pl.metas[0].live_I);
    try std.testing.expectEqual(@as(u32, 0), pl.metas[0].n_ch4);
    try std.testing.expectEqual(@as(u32, 8), pl.metas[1].live_I);
    try std.testing.expectEqual(@as(u32, 2), pl.metas[1].n_ch4);
    try std.testing.expectEqual(@as(u32, 16), pl.metas[1].w2_row_bytes);
    try std.testing.expectEqual(@as(u16, 5), pl.kept_idx[pl.kept_offs[1] + 0]);
    try std.testing.expectEqual(@as(u16, 0xFFFF), pl.kept_idx[pl.kept_offs[1] + 4]);
    try std.testing.expectEqual(@as(u32, 16), pl.metas[2].live_I);
    try std.testing.expectEqual(@as(u32, 4), pl.metas[2].n_ch4);
    try std.testing.expectEqual(@as(u8, 0), pl.g_lut[pl.metas[2].g_lut_off + 0]);
    try std.testing.expectEqual(@as(u8, 0), pl.g_lut[pl.metas[2].g_lut_off + 1]);
    try std.testing.expectEqual(@as(u8, 1), pl.g_lut[pl.metas[2].g_lut_off + 2]);
    for (pl.metas) |m| {
        try std.testing.expect((m.w1p_off & 15) == 0);
        try std.testing.expect((m.w1s_off & 15) == 0);
        try std.testing.expect((m.w2p_off & 15) == 0);
        try std.testing.expect((m.w2s_off & 15) == 0);
    }
}

test "c4x2 compaction requires an explicit load policy" {
    try std.testing.expect(!(@import("weights.zig").LoadOptions{}).compact_experts);
}

test "c4x2 buildPlan rejects malformed geometry" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidCompactGeometry, buildPlan(a, &.{}, 0, 64, 64));
    try std.testing.expectError(error.InvalidCompactGeometry, buildPlan(a, &.{0}, 1, 33, 64));
    try std.testing.expectError(error.InvalidCompactGeometry, buildPlan(a, &.{0}, 1, 64, 64));
    try std.testing.expectError(error.InvalidCompactGeometry, buildPlan(a, &.{0}, 1, 32, 16));
}

fn planAllocationProbe(a: std.mem.Allocator) !void {
    var plan = try buildPlan(a, &.{ 0x55555555, 0x1 }, 1, 64, 64);
    defer plan.deinit(a);
}

test "c4x2 buildPlan releases every partial allocation" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, planAllocationProbe, .{});
}

pub fn supportsDeviceGeometry(E: u32, I: u32, L: u32) bool {
    return E != 0 and I != 0 and L != 0 and I % 64 == 0 and L % 64 == 0 and I <= 8192;
}

test "c4x2 device staging requires full 64-column input tiles" {
    const t = std.testing;
    try t.expect(supportsDeviceGeometry(512, 2048, 1536));
    try t.expect(supportsDeviceGeometry(1, 8192, 64));
    try t.expect(!supportsDeviceGeometry(0, 64, 64));
    try t.expect(!supportsDeviceGeometry(1, 0, 64));
    try t.expect(!supportsDeviceGeometry(1, 64, 0));
    try t.expect(!supportsDeviceGeometry(1, 32, 64));
    try t.expect(!supportsDeviceGeometry(1, 64, 32));
    try t.expect(!supportsDeviceGeometry(1, 8256, 64));
}
