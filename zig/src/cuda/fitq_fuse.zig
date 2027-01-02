//! FITQ producer fused into norm and SiLU rows (fitq_fuse.cu): = tf_q35_norm / mlp_act, then Kernels.produce.
const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const kernels = @import("kernels.zig");
const launch = @import("launch.zig");
const host = @import("fitq_plan.zig");

const rot_blocks = 13; // rot_in 1 .. 4096
const norm_threads = 256;
const norm_widest = 8192;
const norm_static = 16 * 1024 + 2 * 32 * 4 + 8 * 4;
const act_threads = 256;

/// Which row kernel a group's producer rides on.
pub const Site = enum { norm, act };

/// Producer half of a fused launch: input block, sign words (0: rot_in 1), and int8 output rows.
pub const Feed = struct { rot_in: u32, signs: u64, x: host.Rows };

/// Norm arguments: H += R (R 0: none), X = w * norm(H), XS (0: none) group sums, P device counts.
pub const Norm = struct { h: u64, r: u64, w: u64, x: u64, eps: f32, d: u32, params: u64, xs: u64 };

/// SiLU MLP activation arguments: OUT = bf16(silu(GATE) * UP), rows D wide, XS (0: none) group sums.
pub const Act = struct { gate: u64, up: u64, out: u64, d: u32, params: u64, xs: u64 };

fn slot(e: u32) usize {
    return switch (e) {
        8, 16, 32 => 0,
        64 => 1,
        else => 2,
    };
}

fn values(bs: u32) []const u32 {
    return if (bs == 4096) &.{ 32, 128 } else if (bs == 2048) &.{ 16, 64, 128 } else &.{ 8, 64, 128 };
}

fn normBuilt(bs: u32, e: u32) bool {
    return if (bs < 2048) e == 8 else if (bs == 2048) e == 16 or e == 64 else e == 32 or e == 128;
}

fn pdlSupported(d: *const Driver) bool {
    if (builtin.is_test) return false;
    var dev: abi.Device = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    var major: c_int = 0;
    if (d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) != abi.success) return false;
    return major >= 9;
}

pub const Fused = struct {
    mod: Module,
    norm_fns: [rot_blocks][3]?Function,
    act_fns: [rot_blocks][3]?Function,
    moe_fns: [rot_blocks][3]?Function,
    smem_optin: u32,
    norm_static_max: u32,
    act_static_max: u32,
    pdl: bool = false,

    /// Loads fitq_fuse (owned: call unload) and opts each instance into its widest row's shared memory.
    pub fn load(d: *const Driver, smem_optin: u32) !Fused {
        @setEvalBranchQuota(100_000);
        var f: Fused = undefined;
        f.mod = try Module.load(d, kernels.fitq_fuse);
        errdefer f.mod.unload();
        f.smem_optin = smem_optin;
        f.norm_static_max = norm_static;
        f.act_static_max = 0;
        f.pdl = pdlSupported(d);
        inline for (0..rot_blocks) |b| {
            const bs: u32 = 1 << b;
            f.norm_fns[b] = .{ null, null, null };
            f.act_fns[b] = .{ null, null, null };
            f.moe_fns[b] = .{ null, null, null };
            inline for (comptime values(bs)) |e| {
                if (comptime normBuilt(bs, e)) {
                    const fun = try f.mod.function(std.fmt.comptimePrint("tf_fitq_norm_{d}_{d}", .{ bs, e }));
                    const static_smem: u32 = @max(norm_static, @as(u32, @intCast(@max(try fun.attribute(.shared_size_bytes), 0))));
                    f.norm_static_max = @max(f.norm_static_max, static_smem);
                    const most = @min(host.rotShared(norm_widest, bs, e), smem_optin -| static_smem);
                    if (most + static_smem > 48 * 1024) try fun.allowDynamicShared(most);
                    f.norm_fns[b][slot(e)] = fun;
                }
                inline for (.{ "tf_fitq_act_{d}_{d}", "tf_fitq_moe_act_{d}_{d}" }, .{ &f.act_fns, &f.moe_fns }) |name, fns| {
                    const fun = try f.mod.function(std.fmt.comptimePrint(name, .{ bs, e }));
                    const static_smem: u32 = @intCast(@max(try fun.attribute(.shared_size_bytes), 0));
                    f.act_static_max = @max(f.act_static_max, static_smem);
                    const most = @min(host.rotShared(host.widest(e), bs, e), smem_optin -| static_smem);
                    if (most + static_smem > 48 * 1024) try fun.allowDynamicShared(most);
                    fns[b][slot(e)] = fun;
                }
            }
        }
        return f;
    }

    pub fn unload(f: *Fused) void {
        f.mod.unload();
    }

    /// Fused instance for rows D wide at block rot_in, or null when the row kernel cannot carry it.
    pub fn function(f: *const Fused, site: Site, d: u32, rot_in: u32) ?Function {
        const e = host.perThread(rot_in, d) catch return null;
        const threads = host.rotThreads(d, e);
        const shared = host.rotShared(d, rot_in, e);
        const b = std.math.log2_int(u32, rot_in);
        if (b >= rot_blocks) return null;
        return switch (site) {
            .norm => if (d % 256 != 0 or d > norm_widest or threads > norm_threads or shared + f.norm_static_max > f.smem_optin) null else f.norm_fns[b][slot(e)],
            .act => if (d % 64 != 0 or threads > 1024 or shared + f.act_static_max > f.smem_optin) null else f.act_fns[b][slot(e)],
        };
    }

    /// Routed-expert SiLU+producer instance (tf_fitq_moe_act_BS_E) for pair rows D wide at block rot_in.
    pub fn moeFunction(f: *const Fused, d: u32, rot_in: u32) ?Function {
        if (f.function(.act, d, rot_in) == null) return null;
        const e = host.perThread(rot_in, d) catch return null;
        return f.moe_fns[std.math.log2_int(u32, rot_in)][slot(e)];
    }

    fn feedArgs(a: *launch.Args, d: u32, feed: Feed) !void {
        if ((feed.rot_in > 1) != (feed.signs != 0) or feed.signs % 4 != 0) return error.FitqShape;
        const x = feed.x;
        if (x.xq % 16 != 0 or x.ldx % 16 != 0 or x.ldx < host.rowPitch(d) or x.amax % 4 != 0 or x.sum % 4 != 0) return error.FitqShape;
        a.add(feed.signs);
        a.add(x.xq);
        a.add(@as(i32, @intCast(x.ldx)));
        a.add(x.amax);
        a.add(x.sum);
    }

    /// Fused norm + producer over rows first.. of X into int8 rows 0..rows - first.
    pub fn norm(f: *const Fused, s: Stream, n: Norm, rows: u32, first: u32, feed: Feed) !void {
        if (rows == 0) return;
        if (first >= rows or n.x % 16 != 0 or n.h % 16 != 0 or n.r % 16 != 0 or n.w % 16 != 0) return error.FitqShape;
        const fun = f.function(.norm, n.d, feed.rot_in) orelse return error.FitqShape;
        var a: launch.Args = .{};
        for ([_]u64{ n.h, n.r, n.w, n.x }) |p| a.add(p);
        a.add(n.eps);
        a.add(@as(i32, @intCast(n.d)));
        a.add(n.params);
        a.add(n.xs);
        a.add(@as(i32, @intCast(first)));
        try feedArgs(&a, n.d, feed);
        const e = try host.perThread(feed.rot_in, n.d);
        const cfg: launch.Config = .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = norm_threads }, .shared = host.rotShared(n.d, feed.rot_in, e), .pdl = if (builtin.is_test) false else f.pdl };
        try launch.launch(fun, cfg, s, &a);
    }

    /// Fused SiLU MLP activation + producer over `rows` rows D wide.
    pub fn act(f: *const Fused, s: Stream, m: Act, rows: u32, feed: Feed) !void {
        if (rows == 0) return;
        if (m.gate % 16 != 0 or m.up % 16 != 0 or m.out % 16 != 0) return error.FitqShape;
        const fun = f.function(.act, m.d, feed.rot_in) orelse return error.FitqShape;
        var a: launch.Args = .{};
        for ([_]u64{ m.gate, m.up, m.out, m.params }) |p| a.add(p);
        a.add(@as(i32, @intCast(m.d)));
        a.add(m.xs);
        try feedArgs(&a, m.d, feed);
        const e = try host.perThread(feed.rot_in, m.d);
        const threads = @max(act_threads, host.rotThreads(m.d, e));
        const cfg: launch.Config = .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = threads }, .shared = host.rotShared(m.d, feed.rot_in, e), .pdl = if (builtin.is_test) false else f.pdl };
        try launch.launch(fun, cfg, s, &a);
    }

    /// Fused routed-expert SiLU + per-expert sign producer over `rows` sorted pair rows.
    pub fn moeAct(f: *const Fused, s: Stream, h: u64, ldh: u32, d: u32, out: u64, ldo: u32, rows: u32, sidx: u64, sstride: u32, feed: Feed) !void {
        if (rows == 0) return;
        if (d % 4 != 0 or h % 8 != 0 or ldh % 4 != 0 or ldh < 2 * d or out % 16 != 0 or ldo % 8 != 0 or ldo < d) return error.FitqShape;
        const fun = f.moeFunction(d, feed.rot_in) orelse return error.FitqShape;
        var a: launch.Args = .{};
        a.add(h);
        a.add(@as(i32, @intCast(ldh)));
        a.add(@as(i32, @intCast(d)));
        a.add(out);
        a.add(@as(i32, @intCast(ldo)));
        if ((feed.rot_in > 1) != (feed.signs != 0) or feed.signs % 4 != 0) return error.FitqShape;
        const x = feed.x;
        if (x.xq % 16 != 0 or x.ldx % 16 != 0 or x.ldx < host.rowPitch(d) or x.amax % 4 != 0 or x.sum % 4 != 0) return error.FitqShape;
        a.add(feed.signs);
        a.add(sidx);
        a.add(@as(i32, @intCast(sstride)));
        a.add(x.xq);
        a.add(@as(i32, @intCast(x.ldx)));
        a.add(x.amax);
        a.add(x.sum);
        const e = try host.perThread(feed.rot_in, d);
        const threads = @max(act_threads, host.rotThreads(d, e));
        const cfg: launch.Config = .{ .grid = .{ .x = rows, .y = 1, .z = 1 }, .block = .{ .x = threads }, .shared = host.rotShared(d, feed.rot_in, e), .pdl = if (builtin.is_test) false else f.pdl };
        try launch.launch(fun, cfg, s, &a);
    }
};

test "fitq fuse: a standalone 8192-point rotation cannot use the fused activation tables" {
    var f: Fused = undefined;
    f.smem_optin = 48 * 1024;
    f.act_static_max = 0;
    try std.testing.expectEqual(16, try host.rotValues(8192, 8192));
    try std.testing.expect(f.function(.act, 8192, 8192) == null);
    try std.testing.expect(f.moeFunction(8192, 8192) == null);
}

test "fitq fuse: norm instances match every producer choice fitting 256 threads" {
    var d: u32 = 256;
    while (d <= norm_widest) : (d += 256) {
        var bs: u32 = 1;
        while (bs <= 4096) : (bs *= 2) {
            const e = host.perThread(bs, d) catch continue;
            if (host.rotThreads(d, e) <= norm_threads) try std.testing.expect(normBuilt(bs, e));
        }
    }
    try std.testing.expect(normBuilt(2048, 16) and normBuilt(2048, 64) and normBuilt(128, 8));
    try std.testing.expect(!normBuilt(128, 64) and !normBuilt(2048, 128));
}
