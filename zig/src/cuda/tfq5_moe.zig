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
    /// True for 3-projection SwiGLU MoE (gate+up+down); false for 2-projection Ergo ReLU^2 MoE (up+down).
    has_gate: bool = true,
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
    const has_gate = try tfq5.mixed.shardHasGate(parsed, total_experts);

    if (world == 1 and rank == 0) {
        const sliced_metas = try tfq5.mixed.buildMoeMetas(gpa, parsed, total_experts, dims, inter, 0, total_experts);
        defer gpa.free(sliced_metas);
        const h = parsed.header;
        const src_sc = map.memory[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2];
        const su_sv_raw = map.memory[@intCast(h.off_su_sv)..@intCast(h.off_weights)];
        const src_w = map.memory[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4];

        var dw = try DeviceBuffer.fromHost(d, src_w);
        errdefer dw.free();
        var dsc = try DeviceBuffer.fromHost(d, src_sc);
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
                .has_gate = has_gate,
            },
            .words = dw,
            .scales = dsc,
            .su_sv = dsusv,
            .metas = dm,
            .bytes = dw.len + dsc.len + (if (dsusv) |b| b.len else 0) + dm.len,
        };
    }

    var compacted = try compactMoeSlice(gpa, parsed, total_experts, dims, inter, @intCast(part.first), @intCast(part.count));
    defer compacted.deinit(gpa);

    var dw = try DeviceBuffer.fromHost(d, compacted.words);
    errdefer dw.free();
    var dsc = try DeviceBuffer.fromHost(d, compacted.scales);
    errdefer dsc.free();
    var dsusv: ?DeviceBuffer = if (compacted.su_sv.len > 0)
        try DeviceBuffer.fromHost(d, compacted.su_sv)
    else
        null;
    errdefer if (dsusv) |*b| b.free();
    var dm = try DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(compacted.metas));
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
            .has_gate = compacted.has_gate,
        },
        .words = dw,
        .scales = dsc,
        .su_sv = dsusv,
        .metas = dm,
        .bytes = dw.len + dsc.len + (if (dsusv) |b| b.len else 0) + dm.len,
    };
}

/// Host-side compacted EP-in-TP MoE expert slice (supports both 3-proj SwiGLU and 2-proj Ergo shards).
pub const CompactedMoeSlice = struct {
    words: []u8,
    scales: []u8,
    su_sv: []u8,
    metas: []tfq5.ExpertMeta,
    has_gate: bool,

    pub fn deinit(self: *CompactedMoeSlice, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
        gpa.free(self.scales);
        gpa.free(self.su_sv);
        gpa.free(self.metas);
        self.* = undefined;
    }
};

/// Compacts rank-owned experts `[first..first+count)` from a validated `TFP5` v5 MoE shard on host.
pub fn compactMoeSlice(
    gpa: std.mem.Allocator,
    parsed: tfq5.Tfp5Shard,
    total_experts: u32,
    dims: u32,
    inter: u32,
    first: u32,
    count: u32,
) !CompactedMoeSlice {
    const has_gate = try tfq5.mixed.shardHasGate(parsed, total_experts);
    const sliced_metas = try tfq5.mixed.buildMoeMetas(gpa, parsed, total_experts, dims, inter, first, count);
    defer gpa.free(sliced_metas);

    const h = parsed.header;
    const src_sc = std.mem.bytesAsSlice(u16, parsed.bytes[@intCast(h.off_scales)..][0 .. @as(usize, @intCast(h.total_scale_halfs)) * 2]);
    const su_sv_raw = parsed.bytes[@intCast(h.off_su_sv)..@intCast(h.off_weights)];
    const src_susv = std.mem.bytesAsSlice(u16, su_sv_raw);
    const src_w = std.mem.bytesAsSlice(u32, parsed.bytes[@intCast(h.off_weights)..][0 .. @as(usize, @intCast(h.total_weight_words)) * 4]);

    var own_w: std.ArrayList(u8) = .empty;
    errdefer own_w.deinit(gpa);
    var own_sc: std.ArrayList(u8) = .empty;
    errdefer own_sc.deinit(gpa);
    var own_susv: std.ArrayList(u8) = .empty;
    errdefer own_susv.deinit(gpa);
    const own_metas = try gpa.alloc(tfq5.ExpertMeta, count);
    errdefer gpa.free(own_metas);

    const sc_gu: usize = @intCast(tfq5.matScales(inter, dims));
    const sc_dn: usize = @intCast(tfq5.matScales(dims, inter));
    for (0..count) |li| {
        const em = sliced_metas[li];
        const u_wc: usize = @intCast(try tfq5.tensorU32Words(inter, dims, em.up_rate_x2));
        const d_wc: usize = @intCast(try tfq5.tensorU32Words(dims, inter, em.down_rate_x2));

        var nm = em;
        if (em.hasGate()) {
            const g_wc: usize = @intCast(try tfq5.tensorU32Words(inter, dims, em.gate_rate_x2));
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
            nm.gate_sc_off = @intCast(own_sc.items.len / 2);
            try own_sc.appendSlice(gpa, std.mem.sliceAsBytes(src_sc[em.gate_sc_off..][0..sc_gu]));
        } else {
            nm.gate_sc_off = 0;
        }
        nm.up_sc_off = @intCast(own_sc.items.len / 2);
        try own_sc.appendSlice(gpa, std.mem.sliceAsBytes(src_sc[em.up_sc_off..][0..sc_gu]));
        nm.down_sc_off = @intCast(own_sc.items.len / 2);
        try own_sc.appendSlice(gpa, std.mem.sliceAsBytes(src_sc[em.down_sc_off..][0..sc_dn]));

        if (em.hasGate() and (em.flags & 1) != 0) {
            nm.gate_su_off = @intCast(own_susv.items.len / 2);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.gate_su_off..][0..dims]));
        } else {
            nm.gate_su_off = 0;
        }
        if (em.hasGate() and (em.flags & 2) != 0) {
            nm.gate_sv_off = @intCast(own_susv.items.len / 2);
            try own_susv.appendSlice(gpa, std.mem.sliceAsBytes(src_susv[em.gate_sv_off..][0..inter]));
        } else {
            nm.gate_sv_off = 0;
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

    return .{
        .words = try own_w.toOwnedSlice(gpa),
        .scales = try own_sc.toOwnedSlice(gpa),
        .su_sv = try own_susv.toOwnedSlice(gpa),
        .metas = own_metas,
        .has_gate = has_gate,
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
    if (!l.has_gate or rows == 0 or top_k == 0 or l.dims == 0 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or x_stride < l.dims) {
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

/// Launches 2-projection Ergo TFQ5 MoE `up_proj` + fused `bf16(relu(f32(u))^2)` (`tfq5_moe_ergo_up_relu2_bf16_k`).
pub fn launchMoeErgoUpRelu2(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    picks: u64,
    pick_stride: u32,
    act_out: u64,
    rows: usize,
    top_k: u32,
    in_f32: bool,
    act_f32: bool,
) !void {
    if (rows == 0 or top_k == 0 or l.dims == 0 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or x_stride < l.dims) {
        return error.InvalidTfq5Geometry;
    }
    const flags: u32 = @as(u32, @intFromBool(in_f32)) | (@as(u32, @intFromBool(act_f32)) << 2);
    const slots: u32 = @intCast(try std.math.mul(usize, rows, top_k));
    var a: launch_.Args = .{};
    a.add(l.words);
    a.add(l.scales);
    a.add(l.su_sv);
    a.add(l.metas);
    a.add(l.lut_fp16);
    a.add(x);
    a.add(picks);
    a.add(act_out);
    a.add(l.dims);
    a.add(l.inter);
    a.add(l.experts);
    a.add(top_k);
    a.add(pick_stride);
    a.add(@as(u32, @intCast(x_stride)));
    a.add(flags);
    try launch_.launch(k.moe_ergo_up_relu2, .{ .grid = .{ .x = l.inter >> 7, .y = slots }, .block = .{ .x = 256 } }, stream, &a);
}

/// Launches 2-projection Ergo TFQ MoE `down_proj` + per-expert output RMSNorm (`eps=1e-12`, BF16 rounded) +
pub fn launchMoeErgoDownRmsNormSum(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    act_in: u64,
    expert_norm_w: u64,
    picks: u64,
    pick_stride: u32,
    weights: u64,
    weight_stride: u32,
    out: u64,
    out_stride: u32,
    rows: usize,
    top_k: u32,
    eps: f32,
    act_f32: bool,
    out_f32: bool,
    norm_w_bf16: bool,
) !void {
    if (rows == 0 or top_k == 0 or l.dims == 0 or l.dims > 8192 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or out_stride < l.dims) {
        return error.InvalidTfq5Geometry;
    }
    const flags: u32 = (@as(u32, @intFromBool(out_f32)) << 1) |
        (@as(u32, @intFromBool(act_f32)) << 2) |
        (@as(u32, @intFromBool(norm_w_bf16)) << 3);
    var a: launch_.Args = .{};
    a.add(l.words);
    a.add(l.scales);
    a.add(l.su_sv);
    a.add(l.metas);
    a.add(l.lut_fp16);
    a.add(act_in);
    a.add(expert_norm_w);
    a.add(picks);
    a.add(weights);
    a.add(out);
    a.add(l.dims);
    a.add(l.inter);
    a.add(l.experts);
    a.add(top_k);
    a.add(pick_stride);
    a.add(weight_stride);
    a.add(out_stride);
    a.add(eps);
    a.add(flags);
    try launch_.launch(k.moe_ergo_down_rmsnorm_sum, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
}

/// Launches full 2-projection Ergo TFQ5 MoE (`up_relu2` -> `down_rmsnorm_sum`) using chunked `k.moe_act` scratch.
pub fn launchMoeErgo(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    expert_norm_w: u64,
    picks: u64,
    pick_stride: u32,
    weights: u64,
    weight_stride: u32,
    out: u64,
    out_stride: u32,
    rows: usize,
    top_k: u32,
    eps: f32,
    in_f32: bool,
    out_f32: bool,
    norm_w_bf16: bool,
) !void {
    if (rows == 0 or top_k == 0 or l.dims == 0 or l.dims > 8192 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or x_stride < l.dims or out_stride < l.dims) {
        return error.InvalidTfq5Geometry;
    }
    const act = k.moe_act orelse return error.Tfq5ScratchNotReserved;
    // Store BF16 activations (2 bytes/elem) inside `moe_act` (`moe_act_floats * 4` bytes capacity).
    const per_row_bf16 = try std.math.mul(usize, top_k, l.inter);
    const cap_bf16 = try std.math.mul(usize, k.moe_act_floats, 2);
    const cap_rows = cap_bf16 / per_row_bf16;
    if (cap_rows == 0) return error.Tfq5ScratchNotReserved;

    const in_elem: usize = if (in_f32) 4 else 2;
    const out_elem: usize = if (out_f32) 4 else 2;

    var done: usize = 0;
    while (done < rows) {
        const take: usize = @min(rows - done, cap_rows);
        const x_off = x + done * x_stride * in_elem;
        const p_off = picks + done * @as(usize, pick_stride) * 4;
        const w_off = weights + done * @as(usize, weight_stride) * 4;
        const out_off = out + done * @as(usize, out_stride) * out_elem;
        try launchMoeErgoUpRelu2(k, stream, l, x_off, x_stride, p_off, pick_stride, act.ptr, take, top_k, in_f32, false);
        try launchMoeErgoDownRmsNormSum(k, stream, l, act.ptr, expert_norm_w, p_off, pick_stride, w_off, weight_stride, out_off, out_stride, take, top_k, eps, false, out_f32, norm_w_bf16);
        done += take;
    }
}

test {
    _ = @import("tfq5_moe_test.zig");
}
