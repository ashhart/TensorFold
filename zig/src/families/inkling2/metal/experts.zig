//! Real Metal dispatch for Inkling 2 Mini's M3 NVFP4/MXFP8 routed experts.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_metal");
const plan = @import("experts_plan.zig");
const unit_sums = @import("unit_sums.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Format = plan.Format;
pub const Call = plan.Call;
pub const Operation = enum {
    nvfp4_gu,
    nvfp4_down,
    mxfp8_gu,
    mxfp8_down,
    nvfp4_quantize,
    mxfp8_quantize,
    combine,
    expert_group,
    nvfp4_gu_grouped,
    nvfp4_down_grouped,
    mxfp8_gu_grouped,
    mxfp8_down_grouped,
};

pub const function_names = [_][:0]const u8{
    "tf_ink2_nvfp4_gu",
    "tf_ink2_nvfp4_down",
    "tf_ink2_mxfp8_gu",
    "tf_ink2_mxfp8_down",
    "tf_ink2_nvfp4_quantize",
    "tf_ink2_mxfp8_quantize",
    "tf_ink2_combine",
    "tf_ink2_expert_group",
    "tf_ink2_nvfp4_gu_grouped",
    "tf_ink2_nvfp4_down_grouped",
    "tf_ink2_mxfp8_gu_grouped",
    "tf_ink2_mxfp8_down_grouped",
};

/// The grouping launch, then gate-up and down for each format, on simdgroup matrices.
const mma_names = [_][:0]const u8{ "tf_ink2_mma_group", "tf_ink2_nvfp4_gu_mma", "tf_ink2_nvfp4_down_mma", "tf_ink2_mxfp8_gu_mma", "tf_ink2_mxfp8_down_mma" };
/// The weight rows a simdgroup-matrix threadgroup takes.
const mma_tile_rows = 64;
/// The route pairs one expert may take: a chunk's rows, each of which names an expert once.
pub const mma_cap: u32 = 1024;
/// A chunk of at least this many rows takes the simdgroup-matrix kernels.
pub const mma_rows: u32 = 16;
pub const max_grouped_rows: u32 = plan.max_grouped_rows;

const MmaGroupArgs = extern struct { pairs: u32, experts: u32, cap: u32 };
const MmaArgs = extern struct { k: u32, n: u32, topk: u32, cap: u32 };
/// The turned NVFP4 products' args: `MmaArgs`, then the flat band worklist's pairs (0: every band, direct).
const BandUnitsArgs = extern struct { k: u32, n: u32, topk: u32, cap: u32, pairs: u32 };
pub const Globals = struct { amax: Ref, denominator: Ref };

/// The units entries on the ordered packets: 128 threads a threadgroup; the fold's entries run 256.
const packets_names = [_][]const u8{ "tf_ink2_nvfp4_gu_units_t", "tf_ink2_nvfp4_down_units_t", "tf_ink2_dense_units_p" };
/// A chunk of more rows than this gives an expert enough pairs for the turned tiles, 32 pairs a band.
const turned_rows: u32 = 512;
/// After the counts and the route pairs: a wide NVFP4 call's band worklist (at most 380 `ushort2`) and its grid.
const band_cap: usize = plan.expert_count + (mma_cap * plan.top_k - plan.expert_count) / 32;
const band_list_off_bytes: usize = (plan.expert_count + plan.expert_count * mma_cap) * @sizeOf(u32);
const band_grid_off_bytes: usize = band_list_off_bytes + band_cap * @sizeOf(u32);
const groups_bytes: usize = band_grid_off_bytes + 3 * @sizeOf(u32);
/// Both turned products' 2,304 weight rows: four 16-row tiles a threadgroup.
const flat_gx: u32 = 2 * plan.intermediate / 16 / 4;
comptime {
    std.debug.assert(band_cap == 380 and band_list_off_bytes % 4 == 0 and band_grid_off_bytes % 4 == 0);
}

/// The columns the units kernels read a row: experts_units.metal's INK2_GU_K and INK2_DOWN_K.
const units_gu_k = 2304;
const units_down_k = 1152;
const units_names = [_][:0]const u8{ "tf_ink2_nvfp4_gu_units", "tf_ink2_nvfp4_down_units", "tf_ink2_mxfp8_gu_units", "tf_ink2_mxfp8_down_units", "tf_ink2_logits_units", "tf_ink2_dense_units", "tf_ink2_nvfp4_gu_units_t", "tf_ink2_nvfp4_down_units_t", "tf_ink2_mxfp8_gu_units_t", "tf_ink2_mxfp8_down_units_t", "tf_ink2_dense_units_p" };

pub const Pipelines = struct {
    units: ?[units_names.len]mtl.Pipeline = null,
    entries: [function_names.len]mtl.Pipeline,
    /// Each expert's count, then its route pairs: launches in one encoder run in order, so they share it.
    groups: ?mtl.Buffer = null,
    mma: ?[mma_names.len]mtl.Pipeline = null,
    group_wide: ?mtl.Pipeline = null,
    /// The band worklist of the flat turned tiles, from the units source.
    band_compact: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !Pipelines {
        var out = try loadSource(device, src.experts);
        errdefer out.deinit();
        try out.loadMma(device, src.experts_mma);
        // main's kernels serve every GPU unless TF_INKLING2_UNIT_SUMS=1 asks for the tensor-unit sums
        const opted = try @import("sys").environment.read(bool, "TF_INKLING2_UNIT_SUMS", false);
        if (unit_sums.load(device.tensorUnits(), opted)) try out.loadUnits(device, src.experts_units);
        return out;
    }

    /// The simdgroup-matrix kernels from `text`; the contract's controls pass an edited one.
    pub fn loadMma(p: *Pipelines, device: mtl.Device, text: []const u8) !void {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [mma_names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (mma_names, 0..) |name, i| {
            pipes[i] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            const need: usize = if (i == 0) 128 else 256;
            if (pipes[i].maxThreads() < need) return error.ExpertThreads;
        }
        const wide = try mtl.Pipeline.init(device, lib, "tf_ink2_group_wide", false);
        errdefer wide.deinit();
        if (wide.maxThreads() < 256) return error.ExpertThreads;
        const groups = try device.buffer(groups_bytes, mtl.ResourceOptions.shared);
        if (p.mma) |old| for (old) |pipe| pipe.deinit();
        if (p.groups) |old| old.deinit();
        if (p.group_wide) |old| old.deinit();
        p.mma = pipes;
        p.groups = groups;
        p.group_wide = wide;
    }

    /// The tensor-unit kernels from `text`; the contract's controls pass an edited one. The GPU must have the units.
    pub fn loadUnits(p: *Pipelines, device: mtl.Device, text: []const u8) !void {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [units_names.len]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (units_names, &pipes) |name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            const need: usize = for (packets_names) |packet| {
                if (std.mem.eql(u8, packet, name)) break 128;
            } else 256;
            if (pipe.maxThreads() < need) return error.ExpertThreads;
        }
        const bands = try mtl.Pipeline.init(device, lib, "tf_ink2_band_compact", false);
        errdefer bands.deinit();
        if (bands.maxThreads() < 128) return error.ExpertThreads;
        if (p.units) |old| for (old) |pipe| pipe.deinit();
        if (p.band_compact) |old| old.deinit();
        p.units = pipes;
        p.band_compact = bands;
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var out: Pipelines = .{ .entries = undefined };
        var made: usize = 0;
        errdefer for (out.entries[0..made]) |pipe| pipe.deinit();
        for (function_names, 0..) |name, i| {
            out.entries[i] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            const op: Operation = @fromBackingInt(@intCast(i));
            const need: usize = switch (op) {
                .expert_group, .combine => 128,
                .nvfp4_gu_grouped, .nvfp4_down_grouped, .mxfp8_gu_grouped, .mxfp8_down_grouped => 64,
                else => 32,
            };
            if (out.entries[i].maxThreads() < need) return error.ExpertThreads;
        }
        return out;
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.units) |pipes| for (pipes) |pipe| pipe.deinit();
        if (p.band_compact) |pipe| pipe.deinit();
        if (p.mma) |pipes| for (pipes) |pipe| pipe.deinit();
        if (p.groups) |buf| buf.deinit();
        if (p.group_wide) |pipe| pipe.deinit();
        for (p.entries) |pipe| pipe.deinit();
    }

    fn get(p: *const Pipelines, op: Operation) mtl.Pipeline {
        return p.entries[@backingInt(op)];
    }
};

fn args(c: Call) plan.MatrixArgs {
    return .{ .k = c.k, .n = c.n, .topk = c.topk, .experts = c.experts };
}

fn groupedArgs(c: Call) plan.GroupedMatrixArgs {
    return .{ .rows = c.rows, .k = c.k, .n = c.n, .topk = c.topk, .experts = c.experts };
}

fn launch(p: *const Pipelines, e: mtl.ComputeEncoder, op: Operation, groups: u32) void {
    e.setPipeline(p.get(op));
    e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(32, 1, 1));
}

/// Products and combine: groups along outputs (x) by route pairs or tokens (y); 16-byte words need 16-byte offsets.
fn launchGrid(p: *const Pipelines, e: mtl.ComputeEncoder, op: Operation, g: plan.Geometry, words: []const Ref) !void {
    for (words) |r| if (r.off % 16 != 0) return error.ExpertAlignment;
    e.setPipeline(p.get(op));
    e.dispatchGroups(mtl.Size.of(g.blocks, g.groups, 1), mtl.Size.of(g.threads, 1, 1));
}

/// Packed NVFP4 GU: X [rows,k], ids [rows,topk], Y [rows*topk,n].
pub fn nvfp4Gu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ x, w, scales, amax, denominator, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 7);
    try launchGrid(p, e, .nvfp4_gu, plan.geometry(c), &.{ x, w });
}

/// Packed MXFP8 GU with UE8M0 scales per row/block32.
pub fn mxfp8Gu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ x, w, scales, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 5);
    try launchGrid(p, e, .mxfp8_gu, plan.geometry(c), &.{ x, w });
}

pub fn nvfp4Down(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ act, w, scales, amax, denominator, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 7);
    try launchGrid(p, e, .nvfp4_down, plan.geometry(c), &.{ act, w });
}

pub fn mxfp8Down(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ act, w, scales, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 5);
    try launchGrid(p, e, .mxfp8_down, plan.geometry(c), &.{ act, w });
}

/// Decode one expert matrix to BF16, not an activation quantization operation.
pub fn nvfp4Quantize(p: *const Pipelines, e: mtl.ComputeEncoder, w: Ref, scales: Ref, amax: Ref, denominator: Ref, out: Ref, rows: u32, k: u32) !void {
    if (k == 0 or k % 16 != 0 or rows == 0) return error.BadExpertBlock;
    for ([_]Ref{ w, scales, amax, denominator, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(plan.DecodeArgs{ .rows = rows, .k = k }, 5);
    launch(p, e, .nvfp4_quantize, (rows * k + 31) / 32);
}

pub fn mxfp8Quantize(p: *const Pipelines, e: mtl.ComputeEncoder, w: Ref, scales: Ref, out: Ref, rows: u32, k: u32) !void {
    if (k == 0 or k % 32 != 0 or rows == 0) return error.BadExpertBlock;
    for ([_]Ref{ w, scales, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(plan.DecodeArgs{ .rows = rows, .k = k }, 3);
    launch(p, e, .mxfp8_quantize, (rows * k + 31) / 32);
}

/// Sum per-token BF16 down outputs in ascending expert index and round once to BF16.
pub fn combine(p: *const Pipelines, e: mtl.ComputeEncoder, down: Ref, ids: Ref, weights: Ref, out: Ref, c: Call) !void {
    try plan.check(c);
    // The kernel orders a token's routes in eight registers.
    if (c.topk > 8) return error.BadExpertShape;
    for ([_]Ref{ down, ids, weights, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 4);
    // Combine's rows are tokens, rather than route pairs.
    try launchGrid(p, e, .combine, plan.combineGeometry(c), &.{});
}

pub fn gu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, nv_globals: ?struct { amax: Ref, denominator: Ref }, ids: Ref, out: Ref, c: Call) !void {
    switch (c.format) {
        .nvfp4 => if (nv_globals) |g| return nvfp4Gu(p, e, x, w, scales, g.amax, g.denominator, ids, out, c) else return error.MissingNvfp4Globals,
        .mxfp8 => return mxfp8Gu(p, e, x, w, scales, ids, out, c),
    }
}

/// Each expert's route pairs of `ids` [rows, topk], for the simdgroup-matrix products after it.
pub fn group(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, c: Call) !void {
    try plan.check(c);
    if (c.rows > mma_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    if (plan.wideGroup(c)) try groupWide(p, e, ids, c) else try groupScalar(p, e, ids, c);
    if (flatEligible(p.units != null, c)) bandCompact(p, e);
}

/// NVFP4, past the turned-tile width, every expert and the checkpoint's top-k: `group` also builds the band worklist.
pub fn flatEligible(has_units: bool, c: Call) bool {
    return has_units and c.format == .nvfp4 and c.rows > turned_rows and c.experts == plan.expert_count and c.topk == plan.top_k;
}

/// The band worklist and its dispatch grid, right after `group`'s dispatch; the caller's barrier follows.
fn bandCompact(p: *const Pipelines, e: mtl.ComputeEncoder) void {
    const table = p.groups.?;
    e.barrier();
    for ([_]Ref{ .{ .buf = table }, .{ .buf = table, .off = band_list_off_bytes }, .{ .buf = table, .off = band_grid_off_bytes } }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(flat_gx, 3);
    e.setPipeline(p.band_compact.?);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
}

/// The current serial grouping launch, retained as the exact device reference.
pub fn groupScalar(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, c: Call) !void {
    const pipes = p.mma orelse return error.NoSimdgroupMatrices;
    try plan.check(c);
    if (c.rows > mma_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    const groups = p.groups.?;
    e.setPipeline(pipes[0]);
    e.setBuffer(ids.buf, ids.off, 0);
    e.setBuffer(groups, 0, 1);
    e.setBuffer(groups, plan.expert_count * @sizeOf(u32), 2);
    e.setValue(MmaGroupArgs{ .pairs = c.rows * c.topk, .experts = c.experts, .cap = mma_cap }, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(c.experts, 1, 1));
}

/// Wide grouping preserves the serial table's ascending pair order and untouched tail.
pub fn groupWide(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, c: Call) !void {
    const wide = p.group_wide orelse return error.NoSimdgroupMatrices;
    try plan.check(c);
    if (c.rows > mma_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    const groups = p.groups.?;
    e.setPipeline(wide);
    e.setBuffer(ids.buf, ids.off, 0);
    e.setBuffer(groups, 0, 1);
    e.setBuffer(groups, plan.expert_count * @sizeOf(u32), 2);
    e.setValue(MmaGroupArgs{ .pairs = c.rows * c.topk, .experts = c.experts, .cap = mma_cap }, 3);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Gate-up, or down (`down`), after `group`: 64 weight rows by bands of 32 of an expert's pairs a threadgroup.
pub fn mma(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    const pipes = p.mma orelse return error.NoSimdgroupMatrices;
    try plan.check(c);
    const weight_rows = if (down) c.n else 2 * c.n;
    if (weight_rows % mma_tile_rows != 0 or c.k % 64 != 0 or c.experts > plan.expert_count) return error.BadExpertShape;
    const groups = p.groups.?;
    const nv = c.format == .nvfp4;
    e.setPipeline(pipes[1 + (if (nv) @as(usize, 0) else 2) + @intFromBool(down)]);
    var at: usize = 0;
    for ([_]Ref{ x, w, scales }) |b| {
        e.setBuffer(b.buf, b.off, at);
        at += 1;
    }
    if (nv) {
        const g = nv_globals orelse return error.MissingNvfp4Globals;
        for ([_]Ref{ g.amax, g.denominator }) |b| {
            e.setBuffer(b.buf, b.off, at);
            at += 1;
        }
    }
    e.setBuffer(groups, 0, at);
    e.setBuffer(groups, plan.expert_count * @sizeOf(u32), at + 1);
    e.setBuffer(out.buf, out.off, at + 2);
    e.setValue(MmaArgs{ .k = c.k, .n = c.n, .topk = c.topk, .cap = mma_cap }, at + 3);
    e.dispatchGroups(mtl.Size.of(weight_rows / mma_tile_rows, c.experts, 1), mtl.Size.of(256, 1, 1));
}

/// gu, or the down products (`down`), after group on the tensor units: an op is 16 of an expert's pairs by 32 rows.
pub fn units(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    return launchUnits(p, e, down, c.rows > turned_rows, x, w, scales, nv_globals, out, c);
}

/// The same products on the turned tiles, 16 rows by 32 of an expert's pairs an op: the same sums, for wide chunks.
pub fn unitsTurned(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    return launchUnits(p, e, down, true, x, w, scales, nv_globals, out, c);
}

fn launchUnits(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, turned: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?Globals, out: Ref, c: Call) !void {
    try plan.check(c);
    const pipes = p.units orelse return error.NoTensorUnits;
    if (c.rows > mma_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    const table = p.groups orelse return error.NoSimdgroupMatrices;
    const counts = Ref{ .buf = table };
    const members = Ref{ .buf = table, .off = plan.expert_count * @sizeOf(u32) };
    const value = MmaArgs{ .k = c.k, .n = c.n, .topk = c.topk, .cap = mma_cap };
    // Gate and up rows interleave, so gu has two weight rows an output; the kernels fix the columns of each product.
    const weight_rows = if (down) c.n else 2 * c.n;
    if (c.k != @as(u32, if (down) units_down_k else units_gu_k) or weight_rows % 32 != 0) return error.BadExpertShape;
    // Flat: the worklist `group` built for these routes, the pair count in the args saying so; else every band direct.
    const flat = turned and flatEligible(p.units != null, c) and weight_rows == 2 * plan.intermediate;
    switch (c.format) {
        .nvfp4 => {
            const g = nv_globals orelse return error.MissingNvfp4Globals;
            for ([_]Ref{ x, w, scales, g.amax, g.denominator, counts, members, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            if (turned) {
                // The turned tiles' band worklist; a direct launch leaves it unread.
                e.setBuffer(table, band_list_off_bytes, 9);
                e.setValue(BandUnitsArgs{ .k = c.k, .n = c.n, .topk = c.topk, .cap = mma_cap, .pairs = if (flat) c.rows * c.topk else 0 }, 8);
            } else e.setValue(value, 8);
            e.setPipeline(pipes[(if (turned) @as(usize, 6) else 0) + @intFromBool(down)]);
        },
        .mxfp8 => {
            for ([_]Ref{ x, w, scales, counts, members, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(value, 6);
            e.setPipeline(pipes[(if (turned) @as(usize, 6) else 0) + 2 + @as(usize, @intFromBool(down))]);
        },
    }
    // The wide NVFP4 gate-up's and down's ordered packets put four 16-row tiles, one a simdgroup, in a threadgroup.
    const packets = turned and c.format == .nvfp4;
    const tiles = if (turned) weight_rows / 16 else (weight_rows + 31) / 32;
    if (flat) return e.dispatchIndirect(table, band_grid_off_bytes, mtl.Size.of(128, 1, 1));
    e.dispatchGroups(mtl.Size.of(if (packets) (tiles + 3) / 4 else tiles, c.experts, 1), mtl.Size.of(if (packets) 128 else 256, 1, 1));
}

/// Bucket route pairs by expert ID into <= 8-pair work items on GPU without host readback.
pub fn groupBuckets(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, out: Ref, c: Call) !void {
    try plan.checkGrouped(c);
    e.setBuffer(ids.buf, ids.off, 0);
    e.setBuffer(out.buf, out.off, 1);
    e.setValue(plan.GroupArgs{ .rows = c.rows, .topk = c.topk, .experts = c.experts }, 2);
    e.setPipeline(p.get(.expert_group));
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn nvfp4GuGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, group_buf: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.checkGrouped(c);
    for ([_]Ref{ x, w, scales, amax, denominator, group_buf, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(groupedArgs(c), 7);
    try launchGrid(p, e, .nvfp4_gu_grouped, plan.groupedGeometry(c), &.{ x, w });
}

pub fn mxfp8GuGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, group_buf: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.checkGrouped(c);
    for ([_]Ref{ x, w, scales, group_buf, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(groupedArgs(c), 5);
    try launchGrid(p, e, .mxfp8_gu_grouped, plan.groupedGeometry(c), &.{ x, w });
}

pub fn nvfp4DownGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, group_buf: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.checkGrouped(c);
    for ([_]Ref{ act, w, scales, amax, denominator, group_buf, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(groupedArgs(c), 7);
    try launchGrid(p, e, .nvfp4_down_grouped, plan.groupedGeometry(c), &.{ act, w });
}

pub fn mxfp8DownGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, group_buf: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.checkGrouped(c);
    for ([_]Ref{ act, w, scales, group_buf, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(groupedArgs(c), 5);
    try launchGrid(p, e, .mxfp8_down_grouped, plan.groupedGeometry(c), &.{ act, w });
}

pub fn guGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, nv_globals: ?struct { amax: Ref, denominator: Ref }, group_buf: Ref, out: Ref, c: Call) !void {
    switch (c.format) {
        .nvfp4 => if (nv_globals) |g| return nvfp4GuGrouped(p, e, x, w, scales, g.amax, g.denominator, group_buf, out, c) else return error.MissingNvfp4Globals,
        .mxfp8 => return mxfp8GuGrouped(p, e, x, w, scales, group_buf, out, c),
    }
}

const LogitArgs = extern struct { rows: u32, vocab: u32 };
/// Rows of h against the vocabulary on the tensor units: fp32 out[row][v], bf16-rounded and capped as the glue's.
pub fn logitsUnits(p: *const Pipelines, e: mtl.ComputeEncoder, h: Ref, unembed: Ref, out: Ref, rows: u32, vocab: u32) !void {
    const pipes = p.units orelse return error.NoTensorUnits;
    for ([_]Ref{ h, unembed, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(LogitArgs{ .rows = rows, .vocab = vocab }, 3);
    e.setPipeline(pipes[4]);
    e.dispatchGroups(mtl.Size.of((vocab + 31) / 32, (rows + 15) / 16, 1), mtl.Size.of(256, 1, 1));
}

const DenseArgs = extern struct { rows: u32, n: u32, k: u32 };
/// A chunk of more rows than this against a weight of at least this many outputs takes the ordered packets.
const packets_rows: u32 = 512;
/// Below either the fold stays: its eight simdgroups a tile hide the long K chain's latency in a small launch.
const packets_outputs: u32 = 1024;

/// A prompt's rows of x [rows][k] against a bf16 weight [n][k] on the tensor units; k is 2,304 or 3,072.
pub fn denseUnits(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, out: Ref, rows: u32, n: u32, k: u32) !void {
    return denseUnitsOn(p, e, x, w, out, rows, n, k, rows > packets_rows and n >= packets_outputs);
}

/// The same with the entry chosen: the ordered packets (`packets`) or the fold; the kernel contract serves either.
pub fn denseUnitsOn(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, out: Ref, rows: u32, n: u32, k: u32, packets: bool) !void {
    const pipes = p.units orelse return error.NoTensorUnits;
    if ((k != 2304 and k != 3072) or rows == 0 or n == 0) return error.BadExpertShape;
    for ([_]Ref{ x, w, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(DenseArgs{ .rows = rows, .n = n, .k = k }, 3);
    const step: u32 = if (packets) 32 else 16;
    e.setPipeline(pipes[if (packets) 10 else 5]);
    e.dispatchGroups(mtl.Size.of(if (packets) (n + 127) / 128 else (n + 31) / 32, (rows + step - 1) / step, 1), mtl.Size.of(if (packets) 128 else 256, 1, 1));
}
