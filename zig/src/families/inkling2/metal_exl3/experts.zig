//! Real Metal dispatch for Inkling 2 Mini's M3 NVFP4/MXFP8 routed experts.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const plan = @import("experts_plan.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const NvGlobals = struct { amax: Ref, denominator: Ref };
pub const Format = plan.Format;
pub const Call = plan.Call;
pub const Operation = enum { nvfp4_gu, nvfp4_down, mxfp8_gu, mxfp8_down, nvfp4_quantize, mxfp8_quantize, combine, group, group_wide, nvfp4_gu_grouped, nvfp4_down_grouped, mxfp8_gu_grouped, mxfp8_down_grouped };

pub const function_names = [_][:0]const u8{
    "tf_ink2_nvfp4_gu",
    "tf_ink2_nvfp4_down",
    "tf_ink2_mxfp8_gu",
    "tf_ink2_mxfp8_down",
    "tf_ink2_nvfp4_quantize",
    "tf_ink2_mxfp8_quantize",
    "tf_ink2_combine",
    "tf_ink2_group",
    "tf_ink2_group_wide",
    "tf_ink2_nvfp4_gu_grouped",
    "tf_ink2_nvfp4_down_grouped",
    "tf_ink2_mxfp8_gu_grouped",
    "tf_ink2_mxfp8_down_grouped",
};

/// The columns the units kernels read a row: experts_units.metal's INK2_GU_K and INK2_DOWN_K.
const units_gu_k = 2304;
const units_down_k = 1152;
pub const units_names = [4][:0]const u8{ "tf_ink2_nvfp4_gu_units", "tf_ink2_nvfp4_down_units", "tf_ink2_mxfp8_gu_units", "tf_ink2_mxfp8_down_units" };

/// A chunk of at least this many rows runs grouped by expert; a row's sums are the same either way.
pub const grouped_rows: u32 = 8;
pub const group_cap: u32 = plan.group_cap;
const groups_bytes: usize = (plan.expert_count + plan.expert_count * group_cap) * @sizeOf(u32);

pub const Pipelines = struct {
    entries: [function_names.len]mtl.Pipeline,
    /// Each expert's count, then its route pairs: launches in one encoder run in order, so they share it.
    groups: mtl.Buffer,
    /// Tensor-unit expert pipelines (NVFP4 then MXFP8), where the GPU has them.
    units: ?[4]mtl.Pipeline = null,

    pub fn load(device: mtl.Device) !Pipelines {
        var out = try loadSource(device, src.experts);
        errdefer out.deinit();
        if (device.tensorUnits()) try out.loadUnits(device, src.experts_units);
        return out;
    }

    /// The tensor-unit kernels from `text`; the contract's controls pass an edited one. The GPU must have the units.
    pub fn loadUnits(p: *Pipelines, device: mtl.Device, text: []const u8) !void {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var pipes: [4]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        for (units_names, &pipes) |name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            if (pipe.maxThreads() < 256) return error.ExpertThreads;
        }
        p.units = pipes;
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var out: Pipelines = undefined;
        var made: usize = 0;
        errdefer for (out.entries[0..made]) |pipe| pipe.deinit();
        for (function_names, 0..) |name, i| {
            out.entries[i] = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            const scalar = std.mem.endsWith(u8, name, "quantize") or std.mem.endsWith(u8, name, "group");
            if (out.entries[i].maxThreads() < @as(usize, if (scalar) 32 else 256)) return error.ExpertThreads;
        }
        out.groups = try device.buffer(groups_bytes, mtl.ResourceOptions.shared);
        out.units = null;
        return out;
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.units) |pipes| for (pipes) |pipe| pipe.deinit();
        p.groups.deinit();
        for (p.entries) |pipe| pipe.deinit();
    }

    fn get(p: *const Pipelines, op: Operation) mtl.Pipeline {
        return p.entries[@backingInt(op)];
    }

    pub fn groupCounts(p: *const Pipelines, experts_n: u32) []const u32 {
        return p.groups.slice(u32, @intCast(experts_n));
    }

    pub fn groupMembers(p: *const Pipelines, expert: u32, count: u32) []const u32 {
        const start = plan.expert_count + @as(usize, expert) * group_cap;
        const all = p.groups.slice(u32, start + @as(usize, count));
        return all[start..][0..count];
    }
};

fn args(c: Call) plan.MatrixArgs {
    return .{ .k = c.k, .n = c.n, .topk = c.topk, .experts = c.experts };
}

fn launch(p: *const Pipelines, e: mtl.ComputeEncoder, op: Operation, groups: u32) void {
    e.setPipeline(p.get(op));
    e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(32, 1, 1));
}

fn launchGrid(p: *const Pipelines, e: mtl.ComputeEncoder, op: Operation, g: plan.Geometry) void {
    e.setPipeline(p.get(op));
    e.dispatchGroups(mtl.Size.of(g.outputs, g.pairs, 1), mtl.Size.of(g.threads, 1, 1));
}

/// Packed NVFP4 GU: X [rows,k], ids [rows,topk], Y [rows*topk,n].
pub fn nvfp4Gu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ x, w, scales, amax, denominator, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 7);
    launchGrid(p, e, .nvfp4_gu, plan.geometry(c));
}

/// Packed MXFP8 GU with UE8M0 scales per row/block32.
pub fn mxfp8Gu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ x, w, scales, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 5);
    launchGrid(p, e, .mxfp8_gu, plan.geometry(c));
}

pub fn nvfp4Down(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, amax: Ref, denominator: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .nvfp4) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ act, w, scales, amax, denominator, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 7);
    launchGrid(p, e, .nvfp4_down, plan.geometry(c));
}

pub fn mxfp8Down(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, ids: Ref, out: Ref, c: Call) !void {
    if (c.format != .mxfp8) return error.WrongExpertFormat;
    try plan.check(c);
    for ([_]Ref{ act, w, scales, ids, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 5);
    launchGrid(p, e, .mxfp8_down, plan.geometry(c));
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
    for ([_]Ref{ down, ids, weights, out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(args(c), 4);
    launchGrid(p, e, .combine, plan.combineGeometry(c));
}

fn groupedArgs(c: Call) plan.GroupedArgs {
    return .{ .k = c.k, .n = c.n, .topk = c.topk, .cap = group_cap };
}

fn counts(p: *const Pipelines) Ref {
    return .{ .buf = p.groups };
}

fn members(p: *const Pipelines) Ref {
    return .{ .buf = p.groups, .off = plan.expert_count * @sizeOf(u32) };
}

fn launchGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, op: Operation, c: Call) void {
    e.setPipeline(p.get(op));
    e.dispatchGroups(mtl.Size.of((c.n + 7) / 8, c.experts, 1), mtl.Size.of(256, 1, 1));
}

fn groupDispatch(p: *const Pipelines, e: mtl.ComputeEncoder, wide: bool, ids: Ref, counts_ref: Ref, members_ref: Ref, cap: u32, pairs: u32, experts_n: u32) void {
    for ([_]Ref{ ids, counts_ref, members_ref }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
    e.setValue(plan.GroupArgs{ .pairs = pairs, .experts = experts_n, .cap = cap }, 3);
    if (wide) {
        e.setPipeline(p.get(.group_wide));
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    } else {
        e.setPipeline(p.get(.group));
        e.dispatchThreads(mtl.Size.of(experts_n, 1, 1), mtl.Size.of(32, 1, 1));
    }
}

/// Dispatch `.group` or `.group_wide` into caller-supplied `(counts, members)` buffers with explicit `cap`.
pub fn groupInto(p: *const Pipelines, e: mtl.ComputeEncoder, wide: bool, ids: Ref, counts_ref: Ref, members_ref: Ref, cap: u32, c: Call) !void {
    try plan.groupCheck(c);
    groupDispatch(p, e, wide, ids, counts_ref, members_ref, cap, c.rows * c.topk, c.experts);
}

/// The same grouping without a packed Call: the EXL3 store shares these kernels over its own buffers.
pub fn groupPairs(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, counts_ref: Ref, members_ref: Ref, cap: u32, pairs: u32, experts_n: u32) !void {
    if (experts_n == 0 or experts_n > plan.max_group_experts or pairs > plan.max_group_pairs) return error.BadExpertShape;
    groupDispatch(p, e, pairs > 256, ids, counts_ref, members_ref, cap, pairs, experts_n);
}

/// Direct `tf_ink2_group_wide` dispatch into internal `groups` buffer for contract testing.
pub fn groupWide(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, c: Call) !void {
    if (c.rows > group_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    return groupInto(p, e, true, ids, counts(p), members(p), group_cap, c);
}

/// Each expert's route pairs for grouped launches: `.group` for `pairs <= 256`, `.group_wide` for `> 256`.
pub fn group(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, c: Call) !void {
    if (c.rows > group_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    return groupInto(p, e, c.rows * c.topk > 256, ids, counts(p), members(p), group_cap, c);
}

/// gu after group: the same outputs, each expert's weight blocks decoded once a pass of four rows.
pub fn guGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, nv_globals: ?struct { amax: Ref, denominator: Ref }, out: Ref, c: Call) !void {
    try plan.groupCheck(c);
    if (c.rows > group_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    switch (c.format) {
        .nvfp4 => {
            const g = nv_globals orelse return error.MissingNvfp4Globals;
            for ([_]Ref{ x, w, scales, g.amax, g.denominator, counts(p), members(p), out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(groupedArgs(c), 8);
            launchGrouped(p, e, .nvfp4_gu_grouped, c);
        },
        .mxfp8 => {
            for ([_]Ref{ x, w, scales, counts(p), members(p), out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(groupedArgs(c), 6);
            launchGrouped(p, e, .mxfp8_gu_grouped, c);
        },
    }
}

/// gu or down products after group on the tensor units over `c.experts`.
pub fn units(p: *const Pipelines, e: mtl.ComputeEncoder, down: bool, x: Ref, w: Ref, scales: Ref, nv_globals: ?NvGlobals, out: Ref, c: Call) !void {
    try plan.groupCheck(c);
    if (c.rows > group_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    const pipes = p.units orelse return error.NoTensorUnits;
    const weight_rows = if (down) c.n else 2 * c.n;
    if (c.k != @as(u32, if (down) units_down_k else units_gu_k) or weight_rows % 32 != 0) return error.BadExpertShape;
    switch (c.format) {
        .nvfp4 => {
            const g = nv_globals orelse return error.MissingNvfp4Globals;
            for ([_]Ref{ x, w, scales, g.amax, g.denominator, counts(p), members(p), out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(groupedArgs(c), 8);
            e.setPipeline(pipes[@intFromBool(down)]);
        },
        .mxfp8 => {
            for ([_]Ref{ x, w, scales, counts(p), members(p), out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(groupedArgs(c), 6);
            e.setPipeline(pipes[2 + @as(usize, @intFromBool(down))]);
        },
    }
    e.dispatchGroups(mtl.Size.of((weight_rows + 31) / 32, c.experts, 1), mtl.Size.of(256, 1, 1));
}

/// The down products after group, as guGrouped.
pub fn downGrouped(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, w: Ref, scales: Ref, nv_globals: ?struct { amax: Ref, denominator: Ref }, out: Ref, c: Call) !void {
    try plan.groupCheck(c);
    if (c.rows > group_cap or c.experts > plan.expert_count) return error.BadExpertShape;
    switch (c.format) {
        .nvfp4 => {
            const g = nv_globals orelse return error.MissingNvfp4Globals;
            for ([_]Ref{ act, w, scales, g.amax, g.denominator, counts(p), members(p), out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(groupedArgs(c), 8);
            launchGrouped(p, e, .nvfp4_down_grouped, c);
        },
        .mxfp8 => {
            for ([_]Ref{ act, w, scales, counts(p), members(p), out }, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(groupedArgs(c), 6);
            launchGrouped(p, e, .mxfp8_down_grouped, c);
        },
    }
}

pub fn gu(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, scales: Ref, nv_globals: ?struct { amax: Ref, denominator: Ref }, ids: Ref, out: Ref, c: Call) !void {
    switch (c.format) {
        .nvfp4 => if (nv_globals) |g| return nvfp4Gu(p, e, x, w, scales, g.amax, g.denominator, ids, out, c) else return error.MissingNvfp4Globals,
        .mxfp8 => return mxfp8Gu(p, e, x, w, scales, ids, out, c),
    }
}
