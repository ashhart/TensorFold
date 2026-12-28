//! The split 1-8 row projection's launch: each thread one (column, 64-group) partial, then a sum in group order.
const std = @import("std");
const wo = @import("weight_only.zig");

/// Rows the split kernel takes in one launch; wider calls keep the production tile kernel.
pub const max_rows = 8;
/// Threadgroup partials the kernel declares (column sets x columns per thread x rows x groups), in floats.
pub const partial_floats = 4096;
/// Threadgroups a launch aims for before it trades columns per thread or threads for more groups.
const target_groups = 320;

/// The kernel's constant block after TfWeightOnly (buffer 6).
pub const Meta = extern struct { cpt: c_int, groups: c_int, reserved0: c_int = 0, reserved1: c_int = 0 };

pub const Plan = struct { threads: usize, meta: Meta, grid: usize };

/// Column sets in a threadgroup: one per `groups` threads, or one striding every group past the threads.
fn sets(threads: usize, groups: usize) usize {
    return threads / @min(groups, threads);
}

fn grid(n: usize, threads: usize, groups: usize, cpt: usize) usize {
    const per = sets(threads, groups) * cpt;
    return (n + per - 1) / per;
}

fn fits(threads: usize, groups: usize, cpt: usize, rows: usize) bool {
    return sets(threads, groups) * cpt * rows * groups <= partial_floats;
}

/// The launch for `p`, or null when the production kernel keeps it (shape, format or alignment).
pub fn plan(p: wo.Params, x: wo.Range, w: wo.Range) ?Plan {
    if (p.n < 1 or p.k < 1 or p.rows < 1 or p.rows > max_rows or p.group != 64 or @mod(p.k, 64) != 0) return null;
    switch (p.format) {
        .bf16, .mlx4, .mlx8 => {},
        else => return null,
    }
    if (x.address % 16 != 0 or w.address % 16 != 0) return null;
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    const groups: usize = @intCast(@divExact(p.k, 64));
    if (groups > partial_floats / rows) return null;
    var threads: usize = 256;
    var cpt: usize = 4;
    while (cpt > 1 and (!fits(threads, groups, cpt, rows) or grid(n, threads, groups, cpt) < target_groups)) cpt /= 2;
    // Halving past one column set a threadgroup only serializes its groups: it adds no threadgroups.
    while (threads > 32 and threads / 2 >= groups and (!fits(threads, groups, cpt, rows) or grid(n, threads, groups, cpt) < target_groups)) threads /= 2;
    if (!fits(threads, groups, cpt, rows)) return null;
    return .{ .threads = threads, .meta = .{ .cpt = @intCast(cpt), .groups = @intCast(groups) }, .grid = grid(n, threads, groups, cpt) };
}

const t = std.testing;
const aligned: wo.Range = .{ .address = 4096, .len = 1 << 30 };

fn params(rows: c_int, n: c_int, k: c_int, format: wo.Format) wo.Params {
    return .{ .rows = rows, .n = n, .k = k, .format = format, .group = 64, .scale_kind = .bf16 };
}

/// weight_only_split.metal's `threadgroup float part[4096]`, written out so a wrong `partial_floats` or `fits` shows.
const kernel_partials = 4096;

/// Floats the kernel indexes in `part`: its highest (local * rows + r) * G + g, plus one.
fn held(pl: Plan, rows: usize) usize {
    const groups: usize = @intCast(pl.meta.groups);
    const columns = pl.threads / @min(groups, pl.threads) * @as(usize, @intCast(pl.meta.cpt));
    return ((columns - 1) * rows + rows - 1) * groups + groups;
}

test "weight-only split plan: every launch stays inside the kernel's threadgroup partials" {
    try t.expectEqual(@as(usize, kernel_partials), partial_floats);
    var full = false;
    for (1..max_rows + 1) |rows| for ([_]c_int{ 1, 33, 256, 8192, 248320 }) |n| for (1..513) |groups| {
        const pl = plan(params(@intCast(rows), n, @intCast(groups * 64), .mlx8), aligned, aligned) orelse {
            try t.expect(rows * groups > kernel_partials);
            continue;
        };
        try t.expect(held(pl, rows) <= kernel_partials);
        full = full or held(pl, rows) == kernel_partials;
    };
    try t.expect(full);
}

test "weight-only split plan: small outputs get many threadgroups, partials fit, every column covered" {
    for ([_]c_int{ 1, 2, 4, 8 }) |rows| {
        for ([_][2]c_int{ .{ 4, 8192 }, .{ 256, 8192 }, .{ 8192, 256 }, .{ 32, 2048 }, .{ 1, 2048 }, .{ 8192, 2048 }, .{ 248320, 2048 } }) |nk| {
            const pl = plan(params(rows, nk[0], nk[1], .mlx8), aligned, aligned).?;
            const groups: usize = @intCast(@divExact(nk[1], 64));
            const cpt: usize = @intCast(pl.meta.cpt);
            try t.expect(pl.threads <= 256 and held(pl, @intCast(rows)) <= kernel_partials);
            try t.expect(pl.grid * sets(pl.threads, groups) * cpt >= @as(usize, @intCast(nk[0])));
        }
    }
    try t.expect(plan(params(1, 256, 8192, .mlx8), aligned, aligned).?.grid >= 128);
    // Group counts that are no power of two and columns longer than a threadgroup stride their groups.
    try t.expect(plan(params(8, 5120, 192, .mlx8), aligned, aligned) != null);
    try t.expect(plan(params(1, 4, 20480, .mlx4), aligned, aligned) != null);
}

test "weight-only split plan: other formats, groups, widths and misaligned inputs keep the production kernel" {
    try t.expect(plan(params(9, 64, 2048, .mlx8), aligned, aligned) == null);
    try t.expect(plan(params(1, 64, 2048, .fp8), aligned, aligned) == null);
    try t.expect(plan(params(1, 64, 2000, .mlx8), aligned, aligned) == null);
    try t.expect(plan(params(8, 64, 64 * 1024, .mlx8), aligned, aligned) == null);
    var g32 = params(1, 64, 2048, .mlx4);
    g32.group = 32;
    try t.expect(plan(g32, aligned, aligned) == null);
    try t.expect(plan(params(1, 64, 2048, .bf16), .{ .address = 4098, .len = 1 << 20 }, aligned) == null);
}

test "weight-only split plan: invalid dimensions refuse before division and casts" {
    for ([_][3]c_int{ .{ 1, 0, 64 }, .{ 1, -1, 64 }, .{ 1, 1, 0 }, .{ 1, 1, -64 }, .{ 0, 1, 64 }, .{ -1, 1, 64 } }) |shape|
        try t.expect(plan(params(shape[0], shape[1], shape[2], .bf16), aligned, aligned) == null);
}

test "weight-only split plan: ragged widths and large dimensions keep bounded partials and wide columns" {
    var past_signed = false;
    for (1..9) |rows| for ([_]c_int{ 1, 7, 31, 33, 255, 257, std.math.maxInt(c_int) }) |n| {
        for ([_]c_int{ 64, 192, 20480, 262144 }) |k| {
            const pl = plan(params(@intCast(rows), n, k, .mlx4), aligned, aligned) orelse continue;
            const per = sets(pl.threads, @intCast(pl.meta.groups)) * @as(usize, @intCast(pl.meta.cpt));
            const last: u64 = @as(u64, pl.grid - 1) * per + per - 1;
            past_signed = past_signed or last > std.math.maxInt(c_int);
            try t.expect(last >= @as(u64, @intCast(n - 1)));
            try t.expect(last - @as(u64, @intCast(n - 1)) < per);
            try t.expect(held(pl, rows) <= kernel_partials);
        }
    };
    try t.expect(past_signed);
    try t.expect(plan(params(1, 1, 2147483584, .mlx8), aligned, aligned) == null);
}
