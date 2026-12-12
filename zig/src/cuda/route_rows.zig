//! route_rows.cu for every CUDA family: router logits on mma tiles and softmax top-k rows, a row's bits its own.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

/// Logits a top-k row reads at most (the kernel's NT * MOST) and picks it keeps (its scratch).
pub const most_experts = 1024;
pub const most_picks = 128;

/// tf_route_logits' staged rows (16 inputs and 32 experts, padded by 8): two stages of 128, or three of 256.
pub const many_shared: u32 = 2 * 48 * (128 + 8) * 2;
pub const few_shared: u32 = 3 * 48 * (256 + 8) * 2;
/// tf_route_logits_wide's: 128 inputs and 64 experts, two stages of 64.
pub const wide_shared: u32 = 2 * 192 * (64 + 8) * 2;
/// tf_route_logits_wide288's: 64 inputs and 288 experts (single pass over X for 256+1 routers), two stages of 64.
pub const wide288_shared: u32 = 2 * (64 + 288) * (64 + 8) * 2;
/// tf_thor_route_topk_tc's: two stages of (128x64 + 256x64) bf16 SW128 + 5 mbarriers + TMEM slot (2 CTAs/SM on Thor).
pub const tc_route_shared: u32 = 2 * (128 * 64 * 2 + 256 * 64 * 2) + 5 * 8 + 24;
pub const tc_route_threads: u32 = 160;
pub const tc_env = "TF_THOR_ROUTE_TC";

/// On by default on sm_110a unless TF_THOR_ROUTE_TC=0 (fallback: wide288 + topk_w32).
pub fn tcWanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

pub const RouteRows = struct {
    mod: Module,
    logits_fn: Function,
    few_fn: Function,
    wide_fn: Function,
    wide288_fn: ?Function,
    topk_fn: Function,
    topk_w32_fn: ?Function,
    route_topk_tc_fn: ?Function = null,

    pub fn load(d: *const Driver) !RouteRows {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.route_rows);
        errdefer mod.unload();
        var route_topk_tc_fn: ?Function = null;
        if (tcWanted(if (std.c.getenv(tc_env)) |v| std.mem.span(v) else null)) {
            if ((d.currentCapability() catch 0) == 110) {
                if (mod.function("tf_thor_route_topk_tc")) |ftc| {
                    if (ftc.allowDynamicShared(tc_route_shared)) |_| {
                        route_topk_tc_fn = ftc;
                    } else |_| {}
                } else |_| {}
            }
        }
        const r: RouteRows = .{
            .mod = mod,
            .logits_fn = try mod.function("tf_route_logits"),
            .few_fn = try mod.function("tf_route_logits_few"),
            .wide_fn = try mod.function("tf_route_logits_wide"),
            .wide288_fn = mod.function("tf_route_logits_wide288") catch null,
            .topk_fn = try mod.function("tf_route_topk"),
            .topk_w32_fn = mod.function("tf_route_topk_w32") catch null,
            .route_topk_tc_fn = route_topk_tc_fn,
        };
        try r.few_fn.allowDynamicShared(few_shared);
        try r.wide_fn.allowDynamicShared(wide_shared);
        if (r.wide288_fn) |w288| try w288.allowDynamicShared(wide288_shared);
        return r;
    }

    pub fn unload(g: *RouteRows) void {
        g.mod.unload();
    }

    /// Fused router GEMM + Top-K softmax on Thor sm_110a (kills router_l DRAM + topk_w32); falls back to logits + topk.
    pub fn logitsTopk(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, l_scratch: u64, picks: u64, wts: u64, rows: usize, d: usize, experts: usize, top_k: usize, slots: usize, shared: bool) !void {
        const need = experts + @intFromBool(shared);
        if (d % 16 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return error.RowShape;
        if (experts > most_experts or top_k == 0 or top_k > most_picks or top_k > experts or slots < top_k + @intFromBool(shared)) return error.RowShape;
        if (rows == 0) return;
        if (g.route_topk_tc_fn) |ftc| {
            if (rows >= 64 and d % 64 == 0 and experts <= 256 and top_k <= 8) {
                var a: launch_.Args = .{};
                a.add(x);
                a.add(@as(i32, @intCast(x_ld)));
                a.add(w);
                a.add(picks);
                a.add(wts);
                for ([_]usize{ rows, d, experts, top_k, slots, @intFromBool(shared) }) |v| a.add(@as(i32, @intCast(v)));
                try launch_.launch(ftc, .{
                    .grid = .{ .x = @intCast((rows + 127) / 128), .y = 1, .z = 1 },
                    .block = .{ .x = tc_route_threads },
                    .shared = tc_route_shared,
                }, s, &a);
                return;
            }
        }
        try g.logits(s, x, x_ld, w, l_scratch, rows, d, need);
        try g.topk(s, l_scratch, need, experts, top_k, picks, wts, slots, rows, shared);
    }

    /// out [rows, e] fp32 = x [rows, d] (bf16, x_ld apart) times w [e, d] bf16 transposed; d % 16 == 0, 16-byte rows.
    pub fn logits(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, out: u64, rows: usize, d: usize, e: usize) !void {
        if (d % 16 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return error.RowShape;
        if (rows == 0 or e == 0) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(x_ld)));
        a.add(w);
        a.add(out);
        for ([_]usize{ rows, d, e }) |v| a.add(@as(i32, @intCast(v)));
        // up to 16 rows, deeper staging (the same sums: the router rows' reads set the time)
        const few = rows <= 16;
        if (rows >= 64) {
            if (e > 64 and e <= 288) {
                if (g.wide288_fn) |w288| {
                    try launch_.launch(w288, .{ .grid = .{ .x = @intCast((e + 287) / 288), .y = @intCast((rows + 63) / 64), .z = 1 }, .block = .{ .x = 288 }, .shared = wide288_shared }, s, &a);
                    return;
                }
            }
            // 128 rows and 64 experts a block (the same sums); x walks the expert blocks: a row tile's run together
            try launch_.launch(g.wide_fn, .{ .grid = .{ .x = @intCast((e + 63) / 64), .y = @intCast((rows + 127) / 128), .z = 1 }, .block = .{ .x = 256 }, .shared = wide_shared }, s, &a);
            return;
        }
        try launch_.launch(if (few) g.few_fn else g.logits_fn, .{ .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast((e + 31) / 32), .z = 1 }, .block = .{ .x = 128 }, .shared = if (few) few_shared else many_shared }, s, &a);
    }

    /// Each row's top_k of its first `experts` logits into picks and weights [rows, slots]; `shared`: slot top_k too.
    pub fn topk(g: *const RouteRows, s: Stream, l: u64, ld: usize, experts: usize, top_k: usize, picks: u64, wts: u64, slots: usize, rows: usize, shared: bool) !void {
        const need = experts + @intFromBool(shared);
        if (experts > most_experts or top_k == 0 or top_k > most_picks or top_k > experts or slots < top_k + @intFromBool(shared) or ld < need) return error.RowShape;
        if (rows == 0) return;
        if (rows >= 4 and experts <= 256 and top_k <= 32) {
            if (g.topk_w32_fn) |fw| {
                var aw: launch_.Args = .{};
                aw.add(l);
                for ([_]usize{ rows, ld, experts, top_k }) |v| aw.add(@as(i32, @intCast(v)));
                aw.add(picks);
                aw.add(wts);
                aw.add(@as(i32, @intCast(slots)));
                aw.add(@as(i32, @intFromBool(shared)));
                try launch_.launch(fw, .{ .grid = .{ .x = @intCast((rows + 3) / 4), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &aw);
                return;
            }
        }
        var a: launch_.Args = .{};
        a.add(l);
        for ([_]usize{ ld, experts, top_k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(picks);
        a.add(wts);
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intFromBool(shared)));
        try launch_.launch(g.topk_fn, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
    }
};

test "the top-k scratch holds a 512-expert router's ten picks" {
    try std.testing.expect(most_experts >= 513 and most_picks >= 11);
    try std.testing.expect(tcWanted(null));
    try std.testing.expect(tcWanted("1"));
    try std.testing.expect(!tcWanted("0"));
    try std.testing.expectEqual(@as(u32, 98368), tc_route_shared);
    try std.testing.expect(2 * (tc_route_shared + 1024) <= 227 * 1024);
}
