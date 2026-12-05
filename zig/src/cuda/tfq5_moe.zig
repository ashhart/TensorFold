//! CUDA TFQ5 MoE layer upload (with EP-in-TP expert slicing), directory discovery, and fused MoE launch helpers.
const std = @import("std");
const fmt = @import("tfq3_format.zig");
const tfq5 = fmt.tfq5;
const driver = @import("driver.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const memory = @import("memory.zig");
const base = @import("tfq5.zig");

const Driver = driver.Driver;
const Stream = stream_.Stream;
const DeviceBuffer = memory.DeviceBuffer;

/// Device view of one TFQ5 routed MoE layer (per-expert & per-projection mixed rates `3..10`).
pub const MoeLayer = struct {
    words: u64,
    scales: u64,
    su_sv: u64,
    metas: u64,
    lut_fp16: u64,
    dims: u32,
    inter: u32,
    experts: u32,
    first_expert: u32 = 0,
    total_experts: u32 = 0,
};

/// Owning GPU allocation for one TFQ5 routed MoE layer (full or rank-sliced for `--tp 2/4/8`).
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

/// Returns true when `dir/pw_v5_tables.bin` is present.
pub fn hasTables(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const p = std.fs.path.join(gpa, &.{ dir, "pw_v5_tables.bin" }) catch return false;
    defer gpa.free(p);
    return fileExists(io, p);
}

/// Returns true when `dir` holds `pw_v5_tables.bin` and at least one non-MoE `.tffp5` shard.
pub fn hasDense(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    if (!hasTables(gpa, io, dir)) return false;
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |ent| {
        if (ent.kind != .file) continue;
        if (!std.mem.endsWith(u8, ent.name, ".tffp5")) continue;
        if (std.mem.startsWith(u8, ent.name, "moe_L")) continue;
        return true;
    }
    return false;
}

/// Finds `moe_L{layer:0>2}.tffp5` (or `moe_L{layer}.tffp5`) in `dir`; caller owns returned path.
pub fn findMoeShard(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize) !?[]u8 {
    var b0: [64]u8 = undefined;
    const n0 = std.fmt.bufPrint(&b0, "moe_L{d:0>2}.tffp5", .{layer}) catch return null;
    const p0 = try std.fs.path.join(gpa, &.{ dir, n0 });
    if (fileExists(io, p0)) return p0;
    gpa.free(p0);
    var b1: [64]u8 = undefined;
    const n1 = std.fmt.bufPrint(&b1, "moe_L{d}.tffp5", .{layer}) catch return null;
    const p1 = try std.fs.path.join(gpa, &.{ dir, n1 });
    if (fileExists(io, p1)) return p1;
    gpa.free(p1);
    return null;
}

/// Returns true when `dir` has `pw_v5_tables.bin` and a TFQ5 MoE shard for `layer`.
pub fn hasMoeLayer(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize) bool {
    if (!hasTables(gpa, io, dir)) return false;
    const p = (findMoeShard(gpa, io, dir, layer) catch null) orelse return false;
    gpa.free(p);
    return true;
}

/// Computes `(first, count)` expert partition for EP-in-TP rank `rank` of `world`.
pub fn expertSlice(total: usize, world: usize, rank: usize) !struct { first: usize, count: usize } {
    if (world == 0 or rank >= world or total == 0) return error.InvalidTfq5Geometry;
    const base_n = total / world;
    const rem = total % world;
    const first = rank * base_n + @min(rank, rem);
    const count = base_n + @intFromBool(rank < rem);
    if (count == 0) return error.InvalidTfq5Geometry;
    return .{ .first = first, .count = count };
}

/// Uploads one `moe_L{layer}.tffp5` shard, compacting ONLY rank-owned experts `[first..first+count)` to VRAM.
pub fn uploadMoeLayerSlice(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const Driver,
    tables: base.UploadedTables,
    dir: []const u8,
    layer: usize,
    total_experts: u32,
    dims: u32,
    inter: u32,
    world: usize,
    rank: usize,
) !OwnedMoeLayer {
    const path = (try findMoeShard(gpa, io, dir, layer)) orelse return error.MissingTfq5MoeShard;
    defer gpa.free(path);
    return uploadMoePathSlice(gpa, io, d, tables, path, total_experts, dims, inter, world, rank);
}

/// Uploads one `.tffp5` MoE shard at `path`, compacting ONLY rank-owned experts `[first..first+count)` to VRAM.
pub fn uploadMoePathSlice(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const Driver,
    tables: base.UploadedTables,
    path: []const u8,
    total_experts: u32,
    dims: u32,
    inter: u32,
    world: usize,
    rank: usize,
) !OwnedMoeLayer {
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const stat = try f.stat(io);
    const len: usize = std.math.cast(usize, stat.size) orelse return error.InvalidTfq5Shard;
    var map = try std.Io.File.MemoryMap.create(io, f, .{
        .len = len,
        .protection = .{ .read = true, .write = false },
        .populate = false,
    });
    defer map.destroy(io);
    const parsed = try tfq5.validateTfp5Shard(map.memory);
    const part = try expertSlice(total_experts, world, rank);
    const sliced_metas = try tfq5.mixed.buildMoeMetas(gpa, parsed, total_experts, dims, inter, @intCast(part.first), @intCast(part.count));
    defer gpa.free(sliced_metas);
    const h = parsed.header;
    const src_sc = std.mem.bytesAsSlice(u16, map.memory[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2]);
    const su_sv_raw = map.memory[@intCast(h.off_su_sv)..@intCast(h.off_weights)];
    const src_susv = std.mem.bytesAsSlice(u16, su_sv_raw);
    const src_w = std.mem.bytesAsSlice(u32, map.memory[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4]);

    if (world == 1 and rank == 0) {
        var dw = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(src_w));
        errdefer dw.free();
        var dsc = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(src_sc));
        errdefer dsc.free();
        var dsusv: ?DeviceBuffer = if (su_sv_raw.len > 0) try DeviceBuffer.fromHost(d, su_sv_raw) else null;
        errdefer if (dsusv) |*b| b.free();
        var dm = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(sliced_metas));
        errdefer dm.free();
        return .{
            .layer = .{
                .words = dw.ptr,
                .scales = dsc.ptr,
                .su_sv = if (dsusv) |b| b.ptr else 0,
                .metas = dm.ptr,
                .lut_fp16 = tables.lutFp16Ptr(),
                .dims = dims,
                .inter = inter,
                .experts = total_experts,
                .first_expert = 0,
                .total_experts = total_experts,
            },
            .words = dw,
            .scales = dsc,
            .su_sv = dsusv,
            .metas = dm,
            .bytes = dw.len + dsc.len + (if (dsusv) |b| b.len else 0) + dm.len,
        };
    }

    var own_w: std.ArrayList(u8) = .empty;
    defer own_w.deinit(gpa);
    var own_sc: std.ArrayList(u8) = .empty;
    defer own_sc.deinit(gpa);
    var own_susv: std.ArrayList(u8) = .empty;
    defer own_susv.deinit(gpa);
    const own_metas = try gpa.alloc(tfq5.ExpertMeta, part.count);
    defer gpa.free(own_metas);

    const sc_gu: usize = @intCast(tfq5.matScales(inter, dims));
    const sc_dn: usize = @intCast(tfq5.matScales(dims, inter));
    for (0..part.count) |li| {
        const em = sliced_metas[li];
        const g_wc: usize = @intCast(try tfq5.tensorU32Words(inter, dims, em.gate_rate_x2));
        const u_wc: usize = @intCast(try tfq5.tensorU32Words(inter, dims, em.up_rate_x2));
        const d_wc: usize = @intCast(try tfq5.tensorU32Words(dims, inter, em.down_rate_x2));

        var nm = em;
        nm.gate_word_off = @intCast(own_w.items.len / 4);
        try own_w.appendSlice(gpa, std.mem.sliceAsBytes(src_w[@intCast(em.gate_word_off)..][0..g_wc]));
        nm.up_word_off = @intCast(own_w.items.len / 4);
        try own_w.appendSlice(gpa, std.mem.sliceAsBytes(src_w[@intCast(em.up_word_off)..][0..u_wc]));
        nm.down_word_off = @intCast(own_w.items.len / 4);
        try own_w.appendSlice(gpa, std.mem.sliceAsBytes(src_w[@intCast(em.down_word_off)..][0..d_wc]));

        nm.gate_sc_off = @intCast(own_sc.items.len / 2);
        try own_sc.appendSlice(gpa, std.mem.sliceAsBytes(src_sc[em.gate_sc_off..][0..sc_gu]));
        nm.up_sc_off = @intCast(own_sc.items.len / 2);
        try own_sc.appendSlice(gpa, std.mem.sliceAsBytes(src_sc[em.up_sc_off..][0..sc_gu]));
        nm.down_sc_off = @intCast(own_sc.items.len / 2);
        try own_sc.appendSlice(gpa, std.mem.sliceAsBytes(src_sc[em.down_sc_off..][0..sc_dn]));

        if ((em.flags & 1) != 0) {
            nm.gate_su_off = @intCast(own_susv.items.len / 2);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.gate_su_off..][0..dims]));
        }
        if ((em.flags & 2) != 0) {
            nm.gate_sv_off = @intCast(own_susv.items.len / 2);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.gate_sv_off..][0..inter]));
        }
        if ((em.flags & 4) != 0) {
            nm.up_su_off = @intCast(own_susv.items.len / 2);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.up_su_off..][0..dims]));
        }
        if ((em.flags & 8) != 0) {
            nm.up_sv_off = @intCast(own_susv.items.len / 2);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.up_sv_off..][0..inter]));
        }
        if ((em.flags & 16) != 0) {
            nm.down_su_off = @intCast(own_susv.items.len / 2);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.down_su_off..][0..inter]));
        }
        if ((em.flags & 32) != 0) {
            nm.down_sv_off = @intCast(own_susv.items.len / 2);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.down_sv_off..][0..dims]));
        }
        own_metas[li] = nm;
    }

    var dw = try DeviceBuffer.fromHost(d, own_w.items);
    errdefer dw.free();
    var dsc = try DeviceBuffer.fromHost(d, own_sc.items);
    errdefer dsc.free();
    var dsusv: ?DeviceBuffer = if (own_susv.items.len > 0)
        try DeviceBuffer.fromHost(d, own_susv.items)
    else
        null;
    errdefer if (dsusv) |*b| b.free();
    var dm = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(own_metas));
    errdefer dm.free();
    return .{
        .layer = .{
            .words = dw.ptr,
            .scales = dsc.ptr,
            .su_sv = if (dsusv) |b| b.ptr else 0,
            .metas = dm.ptr,
            .lut_fp16 = tables.lutFp16Ptr(),
            .dims = dims,
            .inter = inter,
            .experts = @intCast(part.count),
            .first_expert = @intCast(part.first),
            .total_experts = total_experts,
        },
        .words = dw,
        .scales = dsc,
        .su_sv = dsusv,
        .metas = dm,
        .bytes = dw.len + dsc.len + (if (dsusv) |b| b.len else 0) + dm.len,
    };
}

/// Launches fused CUDA TFQ5 MoE (`tf_tfq5_moe_gu_swiglu` + `tf_tfq5_moe_down`) with chunked activation scratch.
pub fn launchMoe(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    picks: u64,
    pick_stride: u32,
    ey: u64,
    out_slot_stride: u32,
    rows: usize,
    top_k: u32,
    mode: tfq5.MoeActMode,
    param0: f32,
    param1: f32,
    in_f32: bool,
    out_f32: bool,
) !void {
    const act = k.moe_act orelse return error.Tfq5ScratchNotReserved;
    return launchMoeWithScratch(k, stream, l, x, x_stride, picks, pick_stride, ey, out_slot_stride, rows, top_k, mode, param0, param1, in_f32, out_f32, .{ .ptr = act.ptr, .elements = k.moe_act_floats, .fp32 = true });
}

/// Caller-owned activation storage, in elements of the declared staging precision.
pub const ActScratch = struct {
    ptr: u64,
    elements: usize,
    fp32: bool,
    pub fn rowCapacity(s: ActScratch, top: u32, intermediate: usize) !usize {
        if (top == 0 or intermediate == 0) return error.InvalidTfq5Geometry;
        const per_row = try std.math.mul(usize, top, intermediate);
        const capacity = s.elements / per_row;
        if (capacity == 0) return error.Tfq5ScratchNotReserved;
        return capacity;
    }
};

pub fn launchMoeWithScratch(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    picks: u64,
    pick_stride: u32,
    ey: u64,
    out_slot_stride: u32,
    rows: usize,
    top_k: u32,
    mode: tfq5.MoeActMode,
    param0: f32,
    param1: f32,
    in_f32: bool,
    out_f32: bool,
    scratch: ActScratch,
) !void {
    if (rows == 0 or top_k == 0 or l.dims == 0 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or x_stride < l.dims) {
        return error.InvalidTfq5Geometry;
    }
    const cap_rows = try scratch.rowCapacity(top_k, l.inter);

    const in_elem: usize = if (in_f32) 4 else 2;
    const out_elem: usize = if (out_f32) 4 else 2;
    const flags: u32 = @as(u32, @intFromBool(in_f32)) | (@as(u32, @intFromBool(out_f32)) << 1) | (@as(u32, @intFromBool(scratch.fp32)) << 2);

    var done: usize = 0;
    while (done < rows) {
        const take: usize = @min(rows - done, cap_rows);
        const x_off = x + done * x_stride * in_elem;
        const p_off = picks + done * @as(usize, pick_stride) * 4;
        const ey_off = ey + done * @as(usize, out_slot_stride) * l.dims * out_elem;
        const slots: u32 = @intCast(take * top_k);
        {
            var a: launch_.Args = .{};
            a.add(l.words);
            a.add(l.scales);
            a.add(l.su_sv);
            a.add(l.metas);
            a.add(l.lut_fp16);
            a.add(x_off);
            a.add(p_off);
            a.add(scratch.ptr);
            a.add(l.dims);
            a.add(l.inter);
            a.add(l.experts);
            a.add(top_k);
            a.add(pick_stride);
            a.add(@as(u32, @intCast(x_stride)));
            a.add(@backingInt(mode));
            a.add(param0);
            a.add(param1);
            a.add(flags);
            try launch_.launch(k.moe_gu, .{ .grid = .{ .x = l.inter >> 7, .y = slots }, .block = .{ .x = 256 } }, stream, &a);
        }
        {
            var a: launch_.Args = .{};
            a.add(l.words);
            a.add(l.scales);
            a.add(l.su_sv);
            a.add(l.metas);
            a.add(l.lut_fp16);
            a.add(scratch.ptr);
            a.add(p_off);
            a.add(ey_off);
            a.add(l.dims);
            a.add(l.inter);
            a.add(l.experts);
            a.add(top_k);
            a.add(pick_stride);
            a.add(out_slot_stride);
            a.add(flags);
            try launch_.launch(k.moe_down, .{ .grid = .{ .x = l.dims >> 7, .y = slots }, .block = .{ .x = 256 } }, stream, &a);
        }
        done += take;
    }
}

/// Remaps global routed expert ids into `[0, count)` for EP-in-TP ranks, setting non-owned ids to `-1`.
pub fn launchOwnPicks(
    k: *const base.Kernels,
    stream: Stream,
    picks_in: u64,
    picks_out: u64,
    total: u32,
    first: u32,
    count: u32,
) !void {
    if (total == 0) return;
    var a: launch_.Args = .{};
    a.add(picks_in);
    a.add(picks_out);
    a.add(total);
    a.add(first);
    a.add(count);
    try launch_.launch(k.moe_own_picks, .{ .grid = .{ .x = (total + 255) / 256 }, .block = .{ .x = 256 } }, stream, &a);
}
