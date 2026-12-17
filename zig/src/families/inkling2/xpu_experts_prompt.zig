//! Inkling 2's routed experts on prompt windows: rows sorted by expert, the nGEN GEMMs a row tile at a time.
const std = @import("std");
const X = @import("xpu_experts.zig");

/// Row tiles: the private GEMMs take 64 rows an expert tile, the shared ones 256.
pub const private_rows = 64;
pub const shared_rows = 256;
/// An NVFP4 expert with at least this many rows uses the shared GEMMs; MXFP8 has the shared ones only.
pub const shared_from = 128;
/// The GEMMs' K: private steps of 128 (8 steps of 16), shared pairs of 64-k chunks.
pub const k_multiple = 128;
/// The least K: the generator's prologue and tail take four 64-k chunks, MXFP8's prologue the next 128-k scale block.
pub const min_k = 256;
/// The columns a work-group covers: private 256, shared 128.
const private_cols = 256;
const shared_cols = 128;

/// The geometries the prompt GEMMs take: the decode checks, K steps and least K, whole work-group columns.
pub fn admit(g: X.Geometry) error{Inkling2Geometry}!void {
    try g.check();
    if (g.hidden % k_multiple != 0 or g.inter % k_multiple != 0) return error.Inkling2Geometry;
    if (g.hidden < min_k or g.inter < min_k) return error.Inkling2Geometry;
    if ((2 * g.inter) % private_cols != 0 or g.hidden % private_cols != 0) return error.Inkling2Geometry;
}

/// A window sorted by expert: slot to row (idx), pick to slot (inv), and each family's row tiles {expert, slot, rows}.
pub const Plan = struct {
    idx: []u32,
    inv: []u32,
    seg_p: []u32,
    seg_s: []u32,
    np: u32 = 0,
    ns: u32 = 0,

    pub fn init(a: std.mem.Allocator, picks: usize, experts: u32) !Plan {
        const segs = picks + experts; // a tile at least holds a row; an expert may add one partial tile
        return .{
            .idx = try a.alloc(u32, picks),
            .inv = try a.alloc(u32, picks),
            .seg_p = try a.alloc(u32, 3 * segs),
            .seg_s = try a.alloc(u32, 3 * segs),
        };
    }

    pub fn deinit(p: *Plan, a: std.mem.Allocator) void {
        a.free(p.idx);
        a.free(p.inv);
        a.free(p.seg_p);
        a.free(p.seg_s);
    }
};

/// Sorts `rows` x `topk` picks by expert (stable, rows in order) and cuts each expert's run into row tiles.
pub fn plan(a: std.mem.Allocator, p: *Plan, picks: []const i32, experts: u32, topk: u32, nvfp4: bool) !void {
    const cnt = try a.alloc(u32, experts * 2);
    defer a.free(cnt);
    @memset(cnt, 0);
    const fill = cnt[experts..];
    for (picks) |e| {
        if (e < 0 or @as(u32, @intCast(e)) >= experts) return error.Inkling2Expert;
        cnt[@intCast(e)] += 1;
    }
    var acc: u32 = 0;
    const start = try a.alloc(u32, experts);
    defer a.free(start);
    for (start, cnt[0..experts]) |*st, c| {
        st.* = acc;
        acc += c;
    }
    @memcpy(fill, start);
    for (picks, 0..) |e, g| {
        const slot = fill[@intCast(e)];
        fill[@intCast(e)] += 1;
        p.idx[slot] = @intCast(g / topk);
        p.inv[g] = slot;
    }
    p.np = 0;
    p.ns = 0;
    for (0..experts) |e| {
        const c = cnt[e];
        if (c == 0) continue;
        const big = c >= shared_from or !nvfp4;
        const tile: u32 = if (big) shared_rows else private_rows;
        const list = if (big) p.seg_s else p.seg_p;
        const count = if (big) &p.ns else &p.np;
        var off: u32 = 0;
        while (off < c) : (off += tile) {
            list[3 * count.*] = @intCast(e);
            list[3 * count.* + 1] = start[e] + off;
            list[3 * count.* + 2] = @min(tile, c - off);
            count.* += 1;
        }
    }
}

/// Dev: Context, Module, Kernel, Stream; load, unload, kernel, deinit, dispatch (as X.Experts).
pub fn Prompt(comptime Dev: type) type {
    return struct {
        /// The GEMMs' images, in this order: private gate_up, down; shared NVFP4 gate_up, down
        pub const image_count = 6;

        pub const Kernels = struct {
            geometry: X.Geometry,
            mods: [image_count]Dev.Module,
            k: [image_count]Dev.Kernel,

            pub fn load(ctx: *const Dev.Context, images: [image_count][]const u8, geometry: X.Geometry) !Kernels {
                try admit(geometry);
                var r: Kernels = undefined;
                r.geometry = geometry;
                var made: usize = 0;
                errdefer for (0..made) |i| {
                    Dev.deinit(&r.k[i]);
                    Dev.unload(&r.mods[i]);
                };
                inline for (names, 0..) |name, i| {
                    r.mods[i] = try Dev.load(ctx, images[i]);
                    errdefer Dev.unload(&r.mods[i]);
                    r.k[i] = try Dev.kernel(r.mods[i], name[0], .{ name[1], 1, 1 });
                    made += 1;
                }
                return r;
            }

            pub fn unload(r: *Kernels) void {
                for (&r.k, &r.mods) |*k, *m| {
                    Dev.deinit(k);
                    Dev.unload(m);
                }
                r.* = undefined;
            }
        };

        const names = .{
            .{ "ink2_pn_gate_up", 128 },
            .{ "ink2_pn_down", 128 },
            .{ "ink2_pn_gate_up_s", 256 },
            .{ "ink2_pn_down_s", 256 },
            .{ "ink2_pm_gate_up_s", 256 },
            .{ "ink2_pm_down_s", 256 },
        };

        /// A window's working memory
        pub const Scratch = struct { xs: X.Ptr, act: X.Ptr, down: X.Ptr, seg_p: X.Ptr, seg_s: X.Ptr };

        /// The window's experts: `xs` holds the rows sorted by expert; `act` and `down` come out in sorted order, bf16.
        pub fn run(r: *const Kernels, s: Dev.Stream, l: X.Layer, sc: Scratch, pl: *const Plan, picks: u32) !void {
            const g = r.geometry;
            const f: usize = if (l.nvfp4) 0 else 2;
            const gu_n = 2 * g.inter;
            if (pl.np > 0) {
                try Dev.dispatch(r.k[0], s, .{ gu_n / private_cols, pl.np, 1 }, args(l.gate_up, sc.seg_p, sc.xs, sc.act, picks));
                try Dev.dispatch(r.k[1], s, .{ g.hidden / private_cols, pl.np, 1 }, args(l.down, sc.seg_p, sc.act, sc.down, picks));
            }
            if (pl.ns > 0) {
                try Dev.dispatch(r.k[2 + f], s, .{ gu_n / shared_cols, pl.ns, 1 }, args(l.gate_up, sc.seg_s, sc.xs, sc.act, picks));
                try Dev.dispatch(r.k[3 + f], s, .{ g.hidden / shared_cols, pl.ns, 1 }, args(l.down, sc.seg_s, sc.act, sc.down, picks));
            }
        }

        fn args(m: X.Matrix, seg: X.Ptr, a: X.Ptr, c: X.Ptr, rows: u32) @TypeOf(.{ a, m.w, m.s, m.f, seg, c, rows, @as(u32, 1) }) {
            return .{ a, m.w, m.s, m.f, seg, c, rows, @as(u32, 1) };
        }
    };
}

test "a window's picks are sorted by expert, rows in order, and cut into row tiles" {
    const a = std.testing.allocator;
    var pl = try Plan.init(a, 6, 4);
    defer pl.deinit(a);
    // two rows picking 3 of 4 experts each: row 0: 2 0 3; row 1: 3 2 1
    try plan(a, &pl, &.{ 2, 0, 3, 3, 2, 1 }, 4, 3, true);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 0, 1, 0, 1 }, pl.idx);
    try std.testing.expectEqual(@as(u32, 4), pl.np);
    try std.testing.expectEqual(@as(u32, 0), pl.ns);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 4, 2 }, pl.seg_p[0 .. 3 * 4]);
    try std.testing.expectEqual(@as(u32, 2), pl.inv[0]); // row 0's expert 2: slot 2 (after expert 0 and 1's)
}

test "an expert past the shared threshold, and MXFP8's experts, take 256-row tiles" {
    const a = std.testing.allocator;
    var picks: [300]i32 = undefined;
    for (&picks, 0..) |*p, i| p.* = if (i < 260) 1 else 0;
    var pl = try Plan.init(a, picks.len, 2);
    defer pl.deinit(a);
    try plan(a, &pl, &picks, 2, 1, true);
    try std.testing.expectEqual(@as(u32, 1), pl.np); // expert 0: 40 rows
    try std.testing.expectEqual(@as(u32, 2), pl.ns); // expert 1: 260 rows, tiles of 256 and 4
    try std.testing.expectEqual(@as(u32, 4), pl.seg_s[5]);
    try plan(a, &pl, &picks, 2, 1, false);
    try std.testing.expectEqual(@as(u32, 0), pl.np);
    try std.testing.expectEqual(@as(u32, 3), pl.ns);
}

test "the prompt GEMMs admit Mini's and the tiny Mini's experts, and refuse a K under four 64-k chunks" {
    try admit(.{ .hidden = 2304, .inter = 1152, .experts = 128, .topk = 8 });
    try admit(.{ .hidden = 256, .inter = 256, .experts = 16, .topk = 8 });
    try std.testing.expectError(error.Inkling2Geometry, admit(.{ .hidden = 256, .inter = 128, .experts = 16, .topk = 8 }));
    try std.testing.expectError(error.Inkling2Geometry, admit(.{ .hidden = 128, .inter = 256, .experts = 16, .topk = 8 }));
}
