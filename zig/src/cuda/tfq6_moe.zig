//! CUDA TFQ v6 (`TFQ`) MoE layer upload (EP-in-TP expert slicing, shared-su preservation), discovery, and launch.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq6 = fmt.tfq6;
const driver = @import("driver.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const memory = @import("memory.zig");
const base = @import("tfq6.zig");

const Driver = driver.Driver;
const Stream = stream_.Stream;
const DeviceBuffer = memory.DeviceBuffer;

pub const tile_bm_mid: u32 = 8;
pub const tile_bm_prefill: u32 = 16;
pub const max_batch_experts: u32 = 1024;
pub const skip_expert_id: u32 = 0xFFFF_FFFF;
pub const tile_bytes: usize = 16;
pub const default_batch_slots: usize = 4096;

/// Device view of one TFQ routed MoE layer (zero LUT; per-expert & per-projection mixed rates `3..12`).
pub const MoeLayer = struct {
    words: u64,
    scales: u64,
    su_sv: u64,
    metas: u64,
    dims: u32,
    inter: u32,
    experts: u32,
    first_expert: u32 = 0,
    total_experts: u32 = 0,
    has_gate: bool = true,
    prefers_a8: bool = false,
    solo: bool = false, // A16: every row on the one-row kernels, one launch (each row's bytes its own one-row call's)
    split_gu: bool = false, // solo: gate and up in their own blocks at any row count, to fill the SMs (same sums)
    fp16: bool = false, // turned inputs rounded to FP16 for tensor-core dots, one order at any row count (tfq6_moe_f16.zig)
};

/// Owning GPU allocation for one TFQ routed MoE layer (full or rank-sliced for EP-in-TP).
pub const OwnedMoeLayer = struct {
    layer: MoeLayer,
    words: DeviceBuffer,
    scales: DeviceBuffer,
    su_sv: ?DeviceBuffer = null,
    metas: DeviceBuffer,
    bytes: usize,

    pub fn deinit(self: *OwnedMoeLayer) void {
        self.words.free();
        self.scales.free();
        if (self.su_sv) |*b| b.free();
        self.metas.free();
        self.* = undefined;
    }

    pub fn free(self: *OwnedMoeLayer) void {
        self.deinit();
    }
};

fn fileExists(io: std.Io, path: []const u8) bool {
    var f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

/// Returns true when `dir` holds at least one non-MoE `.tffp6` dense shard (zero external table file).
pub fn hasDense(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    _ = gpa;
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |ent| {
        if (ent.kind != .file) continue;
        if (!std.mem.endsWith(u8, ent.name, ".tffp6") or std.mem.startsWith(u8, ent.name, "moe_L")) continue;
        return true;
    }
    return false;
}

/// Finds `moe_L{layer:0>2}.tffp6` (or `moe_L{layer}.tffp6`) in `dir`; caller owns returned path.
pub fn findMoeShard(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize) !?[]u8 {
    var b0: [64]u8 = undefined;
    const n0 = std.fmt.bufPrint(&b0, "moe_L{d:0>2}.tffp6", .{layer}) catch return null;
    const p0 = try std.fs.path.join(gpa, &.{ dir, n0 });
    if (fileExists(io, p0)) return p0;
    gpa.free(p0);
    var b1: [64]u8 = undefined;
    const n1 = std.fmt.bufPrint(&b1, "moe_L{d}.tffp6", .{layer}) catch return null;
    const p1 = try std.fs.path.join(gpa, &.{ dir, n1 });
    if (fileExists(io, p1)) return p1;
    gpa.free(p1);
    return null;
}

pub fn hasMoeLayer(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize) bool {
    const p = (findMoeShard(gpa, io, dir, layer) catch null) orelse return false;
    gpa.free(p);
    return true;
}

/// Computes `(first, count)` expert partition for EP-in-TP rank `rank` of `world`.
pub fn expertSlice(total: usize, world: usize, rank: usize) !struct { first: usize, count: usize } {
    if (world == 0 or rank >= world or total == 0) return error.InvalidTfq6Geometry;
    const base_n = total / world;
    const rem = total % world;
    const first = rank * base_n + @min(rank, rem);
    const count = base_n + @intFromBool(rank < rem);
    if (count == 0) return error.InvalidTfq6Geometry;
    return .{ .first = first, .count = count };
}

pub fn shardHasGate(parsed: tfq6.Tfp6Shard, total_experts: u32) !bool {
    if (total_experts == 0) return error.InvalidTfq6Geometry;
    return parsed.find("e000.gate") != null;
}

/// Builds `ExpertMeta[count]` for rank-owned experts `[first..first+count)` from a validated `TFQ` MoE shard.
pub fn buildMoeMetas(
    gpa: std.mem.Allocator,
    parsed: tfq6.Tfp6Shard,
    total_experts: u32,
    dims: u32,
    inter: u32,
    first: u32,
    count: u32,
) ![]tfq6.ExpertMeta {
    if (count == 0 or dims == 0 or inter == 0 or (dims % 128) != 0 or (inter % 128) != 0) return error.InvalidTfq6Geometry;
    if ((try std.math.add(u32, first, count)) > total_experts) return error.InvalidTfq6Geometry;
    const has_gate = try shardHasGate(parsed, total_experts);
    _ = try @import("tfq6_flags.zig").uniformMoe("MoE metadata", parsed.metas);
    const out = try gpa.alloc(tfq6.ExpertMeta, count);
    errdefer gpa.free(out);
    var nbuf: [32]u8 = undefined;
    for (0..count) |li| {
        const e = first + @as(u32, @intCast(li));
        const mu = parsed.find(std.fmt.bufPrint(&nbuf, "e{d:0>3}.up", .{e}) catch return error.InvalidTfq6Shard) orelse return error.InvalidTfq6Shard;
        const md = parsed.find(std.fmt.bufPrint(&nbuf, "e{d:0>3}.down", .{e}) catch return error.InvalidTfq6Shard) orelse return error.InvalidTfq6Shard;
        // the MoE kernels take no original widths, so padded projections are refused as the backends' packers do
        if (mu.isMixed() or md.isMixed() or mu.r != inter or mu.c != dims or md.r != dims or md.c != inter or padded(mu) or padded(md)) return error.InvalidTfq6Geometry;
        const mg = if (has_gate)
            parsed.find(std.fmt.bufPrint(&nbuf, "e{d:0>3}.gate", .{e}) catch return error.InvalidTfq6Shard) orelse return error.InvalidTfq6Shard
        else
            null;
        if (mg) |m| if (m.isMixed() or m.r != inter or m.c != dims or padded(m)) return error.InvalidTfq6Geometry;
        out[li] = expertMeta(mg, mu, md);
    }
    return out;
}

const Projection = *align(1) const tfq6.Tfp6TensorMeta;

fn padded(m: Projection) bool {
    return m.origR() != m.r or m.origC() != m.c;
}

/// Binds the S_u/S_v calibration, scales and rate for each projection in the native kernel ABI.
pub fn expertMeta(gate: ?Projection, mu: Projection, md: Projection) tfq6.ExpertMeta {
    var em = std.mem.zeroes(tfq6.ExpertMeta);
    em.up_word_off = mu.word_off;
    em.down_word_off = md.word_off;
    em.up_sc_off = mu.sc_off;
    em.down_sc_off = md.sc_off;
    em.up_su_off = if (mu.hasSu()) mu.su_off else 0;
    em.up_sv_off = if (mu.hasSv()) mu.sv_off else 0;
    em.down_su_off = if (md.hasSu()) md.su_off else 0;
    em.down_sv_off = if (md.hasSv()) md.sv_off else 0;
    em.up_rate_x2 = mu.rate_x2;
    em.down_rate_x2 = md.rate_x2;
    var fl: u32 = (@as(u32, @intFromBool(mu.hasSu())) << 2) | (@as(u32, @intFromBool(mu.hasSv())) << 3) |
        (@as(u32, @intFromBool(md.hasSu())) << 4) | (@as(u32, @intFromBool(md.hasSv())) << 5);
    if (gate) |mg| {
        em.gate_word_off = mg.word_off;
        em.gate_sc_off = mg.sc_off;
        em.gate_su_off = if (mg.hasSu()) mg.su_off else 0;
        em.gate_sv_off = if (mg.hasSv()) mg.sv_off else 0;
        em.gate_rate_x2 = mg.rate_x2;
        fl |= (@as(u32, @intFromBool(mg.hasSu())) << 0) | (@as(u32, @intFromBool(mg.hasSv())) << 1);
        if (mg.hasA8() and mu.hasA8() and md.hasA8()) fl |= 64;
    } else if (mu.hasA8() and md.hasA8()) fl |= 64;
    em.flags = fl;
    return em;
}

pub const CompactedMoeSlice = struct {
    words: []u8,
    scales: []u8,
    su_sv: []u8,
    metas: []tfq6.ExpertMeta,
    has_gate: bool,
    prefers_a8: bool,

    pub fn deinit(self: *CompactedMoeSlice, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
        gpa.free(self.scales);
        gpa.free(self.su_sv);
        gpa.free(self.metas);
        self.* = undefined;
    }
};

/// A compacted scale or S_u/S_v offset in halves; aliased checkpoint ranges can compact past the descriptor's u32.
fn offset32(bytes: usize) !u32 {
    return std.math.cast(u32, bytes / 2) orelse error.Tfq6Overflow;
}

/// Compacts rank-owned experts `[first..first+count)` on host, preserving shared `gate_su_off == up_su_off` aliasing.
pub fn compactMoeSlice(
    gpa: std.mem.Allocator,
    parsed: tfq6.Tfp6Shard,
    total_experts: u32,
    dims: u32,
    inter: u32,
    first: u32,
    count: u32,
) !CompactedMoeSlice {
    const has_gate = try shardHasGate(parsed, total_experts);
    _ = try @import("tfq6_flags.zig").uniformMoe("MoE metadata", parsed.metas);
    const sliced = try buildMoeMetas(gpa, parsed, total_experts, dims, inter, first, count);
    defer gpa.free(sliced);

    const h = parsed.header;
    const src_sc = std.mem.bytesAsSlice(u16, parsed.bytes[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2]);
    const src_susv = std.mem.bytesAsSlice(u16, parsed.bytes[@intCast(h.off_su_sv)..@intCast(h.off_weights)]);
    const src_w = std.mem.bytesAsSlice(u32, parsed.bytes[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4]);

    var own_w: std.ArrayList(u8) = .empty;
    errdefer own_w.deinit(gpa);
    var own_sc: std.ArrayList(u8) = .empty;
    errdefer own_sc.deinit(gpa);
    var own_susv: std.ArrayList(u8) = .empty;
    errdefer own_susv.deinit(gpa);
    const own_metas = try gpa.alloc(tfq6.ExpertMeta, count);
    errdefer gpa.free(own_metas);

    const sc_gu: usize = @intCast(tfq6.matScales(inter, dims));
    const sc_dn: usize = @intCast(tfq6.matScales(dims, inter));
    const all_a8 = try @import("tfq6_flags.zig").uniformMoe("MoE metadata", parsed.metas);
    for (0..count) |li| {
        const em = sliced[li];
        const u_wc: usize = @intCast(try tfq6.tensorU32Words(inter, dims, em.up_rate_x2));
        const d_wc: usize = @intCast(try tfq6.tensorU32Words(dims, inter, em.down_rate_x2));
        var nm = em;
        if (em.hasGate()) {
            const g_wc: usize = @intCast(try tfq6.tensorU32Words(inter, dims, em.gate_rate_x2));
            nm.gate_word_off = @intCast(own_w.items.len / 4);
            try own_w.appendSlice(gpa, std.mem.sliceAsBytes(src_w[@intCast(em.gate_word_off)..][0..g_wc]));
        } else {
            nm.gate_word_off = 0;
            nm.gate_rate_x2 = 0;
        }
        nm.up_word_off = @intCast(own_w.items.len / 4);
        try own_w.appendSlice(gpa, std.mem.sliceAsBytes(src_w[@intCast(em.up_word_off)..][0..u_wc]));
        nm.down_word_off = @intCast(own_w.items.len / 4);
        try own_w.appendSlice(gpa, std.mem.sliceAsBytes(src_w[@intCast(em.down_word_off)..][0..d_wc]));

        if (em.hasGate()) {
            nm.gate_sc_off = try offset32(own_sc.items.len);
            try own_sc.appendSlice(gpa, std.mem.sliceAsBytes(src_sc[em.gate_sc_off..][0..sc_gu]));
        } else nm.gate_sc_off = 0;
        nm.up_sc_off = try offset32(own_sc.items.len);
        try own_sc.appendSlice(gpa, std.mem.sliceAsBytes(src_sc[em.up_sc_off..][0..sc_gu]));
        nm.down_sc_off = try offset32(own_sc.items.len);
        try own_sc.appendSlice(gpa, std.mem.sliceAsBytes(src_sc[em.down_sc_off..][0..sc_dn]));

        const shared_gu_su = em.hasGate() and (em.flags & 1) != 0 and (em.flags & 4) != 0 and em.gate_su_off == em.up_su_off;
        if (em.hasGate() and (em.flags & 1) != 0) {
            nm.gate_su_off = try offset32(own_susv.items.len);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.gate_su_off..][0..dims]));
        } else nm.gate_su_off = 0;
        if (em.hasGate() and (em.flags & 2) != 0) {
            nm.gate_sv_off = try offset32(own_susv.items.len);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.gate_sv_off..][0..inter]));
        } else nm.gate_sv_off = 0;
        if ((em.flags & 4) != 0) {
            if (shared_gu_su) {
                nm.up_su_off = nm.gate_su_off;
            } else {
                nm.up_su_off = try offset32(own_susv.items.len);
                try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.up_su_off..][0..dims]));
            }
        }
        if ((em.flags & 8) != 0) {
            nm.up_sv_off = try offset32(own_susv.items.len);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.up_sv_off..][0..inter]));
        }
        if ((em.flags & 16) != 0) {
            nm.down_su_off = try offset32(own_susv.items.len);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.down_su_off..][0..inter]));
        }
        if ((em.flags & 32) != 0) {
            nm.down_sv_off = try offset32(own_susv.items.len);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.down_sv_off..][0..dims]));
        }
        own_metas[li] = nm;
    }
    return .{
        .words = try own_w.toOwnedSlice(gpa),
        .scales = try own_sc.toOwnedSlice(gpa),
        .su_sv = try own_susv.toOwnedSlice(gpa),
        .metas = own_metas,
        .has_gate = has_gate,
        .prefers_a8 = all_a8,
    };
}

pub fn uploadMoePathSlice(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const Driver,
    path: []const u8,
    total_experts: u32,
    dims: u32,
    inter: u32,
    first: u32,
    count: u32,
) !OwnedMoeLayer {
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer {
        @import("file_cache.zig").drop(f);
        f.close(io);
    }
    const len: usize = std.math.cast(usize, (try f.stat(io)).size) orelse return error.InvalidTfq6Shard;
    var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    const parsed = try tfq6.validateTfp6Shard(map.memory);
    const a8 = try @import("tfq6_flags.zig").uniformMoe(path, parsed.metas);
    try @import("tfq6_flags.zig").validateMoeBackend(path, parsed.metas, a8, try shardHasGate(parsed, total_experts), total_experts);
    var comp = try compactMoeSlice(gpa, parsed, total_experts, dims, inter, first, count);
    defer comp.deinit(gpa);

    var d_w = try DeviceBuffer.fromHost(d, comp.words);
    errdefer d_w.free();
    var d_sc = try DeviceBuffer.fromHost(d, comp.scales);
    errdefer d_sc.free();
    var d_susv: ?DeviceBuffer = if (comp.su_sv.len > 0) try DeviceBuffer.fromHost(d, comp.su_sv) else null;
    errdefer if (d_susv) |*b| b.free();
    var d_metas = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(comp.metas));
    errdefer d_metas.free();
    const bytes = d_w.len + d_sc.len + (if (d_susv) |b| b.len else 0) + d_metas.len;
    return .{
        .layer = .{
            .words = d_w.ptr,
            .scales = d_sc.ptr,
            .su_sv = if (d_susv) |b| b.ptr else 0,
            .metas = d_metas.ptr,
            .dims = dims,
            .inter = inter,
            .experts = count,
            .first_expert = first,
            .total_experts = total_experts,
            .has_gate = comp.has_gate,
            .prefers_a8 = comp.prefers_a8,
        },
        .words = d_w,
        .scales = d_sc,
        .su_sv = d_susv,
        .metas = d_metas,
        .bytes = bytes,
    };
}

/// Fast full-shard upload for world==1 (validates full shard integrity, skips compaction copy).
fn uploadPinned(d: *const Driver, pin: []align(16) u8, bytes: []const u8) !DeviceBuffer {
    if (bytes.len > 0 and pin.len == 0) return error.InvalidTfq6Shard;
    var b = try DeviceBuffer.alloc(d, bytes.len);
    errdefer b.free();
    if (bytes.len == 0) return b;
    var off: usize = 0;
    while (off < bytes.len) {
        const n = @min(bytes.len - off, pin.len);
        @memcpy(pin[0..n], bytes[off..][0..n]);
        try d.check(d.api.cuMemcpyHtoDAsync_v2(b.ptr + off, pin.ptr, n, null), "cuMemcpyHtoDAsync");
        try d.check(d.api.cuStreamSynchronize(null), "cuStreamSynchronize");
        off += n;
    }
    return b;
}

pub fn uploadMoeBytesFullFast(
    gpa: std.mem.Allocator,
    d: *const Driver,
    pin: []align(16) u8,
    path: []const u8,
    bytes: []const u8,
    total_experts: u32,
    dims: u32,
    inter: u32,
) !OwnedMoeLayer {
    if (total_experts == 0 or dims == 0 or inter == 0 or (dims % 128) != 0 or (inter % 128) != 0) return error.InvalidTfq6Geometry;
    const parsed = try tfq6.validateTfp6Shard(bytes);
    const metas = parsed.metas;
    const has_gate = try shardHasGate(parsed, total_experts);
    const a8 = try @import("tfq6_flags.zig").uniformMoe(path, metas);
    try @import("tfq6_flags.zig").validateMoeBackend(path, metas, a8, has_gate, total_experts);

    const out_metas = try gpa.alloc(tfq6.ExpertMeta, total_experts);
    defer gpa.free(out_metas);
    var nbuf: [32]u8 = undefined;
    const stride: usize = if (has_gate) 3 else 2;
    const fast_order = metas.len == @as(usize, total_experts) * stride;
    for (0..total_experts) |ei| {
        const e: u32 = @intCast(ei);
        var mg: ?Projection = null;
        var mu: ?Projection = null;
        var md: ?Projection = null;
        if (fast_order and has_gate) {
            const c0 = &metas[ei * 3 + 0];
            const c1 = &metas[ei * 3 + 1];
            const c2 = &metas[ei * 3 + 2];
            const ng = std.fmt.bufPrint(&nbuf, "e{d:0>3}.gate", .{e}) catch return error.InvalidTfq6Shard;
            if (std.mem.eql(u8, c0.nameSlice(), ng)) mg = c0;
            const nu = std.fmt.bufPrint(&nbuf, "e{d:0>3}.up", .{e}) catch return error.InvalidTfq6Shard;
            if (std.mem.eql(u8, c1.nameSlice(), nu)) mu = c1;
            const nd = std.fmt.bufPrint(&nbuf, "e{d:0>3}.down", .{e}) catch return error.InvalidTfq6Shard;
            if (std.mem.eql(u8, c2.nameSlice(), nd)) md = c2;
        }
        if (has_gate and mg == null) {
            mg = parsed.find(std.fmt.bufPrint(&nbuf, "e{d:0>3}.gate", .{e}) catch return error.InvalidTfq6Shard) orelse return error.InvalidTfq6Shard;
        }
        if (mu == null) {
            mu = parsed.find(std.fmt.bufPrint(&nbuf, "e{d:0>3}.up", .{e}) catch return error.InvalidTfq6Shard) orelse return error.InvalidTfq6Shard;
        }
        if (md == null) {
            md = parsed.find(std.fmt.bufPrint(&nbuf, "e{d:0>3}.down", .{e}) catch return error.InvalidTfq6Shard) orelse return error.InvalidTfq6Shard;
        }
        const m_u = mu.?;
        const m_d = md.?;
        if (m_u.isMixed() or m_d.isMixed() or m_u.r != inter or m_u.c != dims or m_d.r != dims or m_d.c != inter or padded(m_u) or padded(m_d)) {
            return error.InvalidTfq6Geometry;
        }
        if (mg) |m_g| {
            if (m_g.isMixed() or m_g.r != inter or m_g.c != dims or padded(m_g)) return error.InvalidTfq6Geometry;
            if (!tfq6.validRateX2(m_g.rate_x2)) return error.InvalidTfq6Shard;
        }
        if (!tfq6.validRateX2(m_u.rate_x2) or !tfq6.validRateX2(m_d.rate_x2)) return error.InvalidTfq6Shard;
        out_metas[ei] = expertMeta(mg, m_u, m_d);
    }

    const words_raw = std.mem.sliceAsBytes(parsed.weights);
    const scales_raw = std.mem.sliceAsBytes(parsed.scales);
    const susv_raw = std.mem.sliceAsBytes(parsed.su_sv);

    var d_w = try uploadPinned(d, pin, words_raw);
    errdefer d_w.free();
    var d_sc = try uploadPinned(d, pin, scales_raw);
    errdefer d_sc.free();
    var d_susv: ?DeviceBuffer = if (susv_raw.len > 0) try uploadPinned(d, pin, susv_raw) else null;
    errdefer if (d_susv) |*b| b.free();
    var d_metas = try uploadPinned(d, pin, std.mem.sliceAsBytes(out_metas));
    errdefer d_metas.free();
    const total_b = d_w.len + d_sc.len + (if (d_susv) |b| b.len else 0) + d_metas.len;
    return .{
        .layer = .{
            .words = d_w.ptr,
            .scales = d_sc.ptr,
            .su_sv = if (d_susv) |b| b.ptr else 0,
            .metas = d_metas.ptr,
            .dims = dims,
            .inter = inter,
            .experts = total_experts,
            .first_expert = 0,
            .total_experts = total_experts,
            .has_gate = has_gate,
            .prefers_a8 = a8,
        },
        .words = d_w,
        .scales = d_sc,
        .su_sv = d_susv,
        .metas = d_metas,
        .bytes = total_b,
    };
}

pub fn uploadMoeLayerSlice(gpa: std.mem.Allocator, io: std.Io, d: *const Driver, dir: []const u8, layer: usize, total_experts: u32, dims: u32, inter: u32, first: u32, count: u32) !OwnedMoeLayer {
    const path = (try findMoeShard(gpa, io, dir, layer)) orelse return error.MissingTfq6MoeShard;
    defer gpa.free(path);
    return uploadMoePathSlice(gpa, io, d, path, total_experts, dims, inter, first, count);
}

/// Exact tight upper bound on emitted work-tiles across `[0, experts)` plus the non-owned EP-in-TP bucket.
pub fn maxTiles(rows: u32, top_k: u32, experts: u32, tile_bm: u32) !u32 {
    if (tile_bm == 0) return error.InvalidTfq6Geometry;
    const total = try std.math.mul(u32, rows, top_k);
    if (total == 0) return 0;
    const buckets: u32 = try std.math.add(u32, experts, 1);
    const k: u32 = @min(total, buckets);
    return (total - k) / tile_bm + k;
}

pub fn tilesRegionBytes(max_slots: usize) !usize {
    return std.math.mul(usize, max_slots, tile_bytes);
}

pub fn batchScratchBytes(max_slots: usize) !usize {
    return std.math.add(usize, try tilesRegionBytes(max_slots), try std.math.mul(usize, max_slots, 4));
}

pub fn pickTileBm(rows: usize, top_k: u32, experts: u32) u32 {
    _ = top_k;
    _ = experts;
    return if (rows < 16) tile_bm_mid else tile_bm_prefill;
}

pub fn ergoSplitScratchCapRows(moe_act_bytes: usize, dims: u32, inter: u32, top_k: u32) usize {
    if (top_k == 0 or dims == 0 or inter == 0) return 0;
    const act_per_row = std.math.mul(usize, top_k, @as(usize, inter) * 2) catch return 0;
    const ey_per_row = std.math.mul(usize, top_k, @as(usize, dims) * 4) catch return 0;
    const per_row = std.math.add(usize, act_per_row, ey_per_row) catch return 0;
    if (per_row == 0 or moe_act_bytes < per_row) return 0;
    var cap = moe_act_bytes / per_row;
    while (cap > 0) : (cap -= 1) {
        if (std.mem.alignForward(usize, cap * act_per_row, 256) + cap * ey_per_row <= moe_act_bytes) return cap;
    }
    return 0;
}

pub const tile = @import("tfq6_moe_tile.zig");

pub const launchOwnPicks = @import("tfq6_moe_launch.zig").launchOwnPicks;

pub const launchBucketTokens = @import("tfq6_moe_launch.zig").launchBucketTokens;

pub const launchPrepXA8Pf = @import("tfq6_moe_launch.zig").launchPrepXA8Pf;

pub const launchA8Xq = @import("tfq6_moe_xq.zig").launchA8Xq;

pub const xqRegions = @import("tfq6_moe_xq.zig").xqRegions;

pub const xq_max_width = @import("tfq6_moe_xq.zig").xq_max_width;

pub const planMoeDispatch = @import("tfq6_moe_plan.zig").planMoeDispatch;

/// Launches 3-projection TFQ SwiGLU MoE (`solo M=1`, `mid-M TILE_BM=8`, `prefill TILE_BM=16`, or `A8 mma.sync.s8`).
pub const launchMoe = @import("tfq6_moe_launch.zig").launchMoe;
pub const ActivationWorkspace = @import("tfq6_moe_launch.zig").ActivationWorkspace;

/// Launches 2-projection Ergo TFQ MoE (`up_relu2` -> `down` -> per-expert RMSNorm + FP32 weighted top-k sum).
pub const launchMoeErgo = @import("tfq6_moe_launch.zig").launchMoeErgo;
