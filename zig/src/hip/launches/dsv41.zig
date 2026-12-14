//! DeepSeek-V4.1's indexer top-512 (deepseek_v41/topk512.hip, a 1,024-thread block a row) and MoE route (route.hip).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// The indices a row keeps, and the threads of the block that ranks it.
pub const keep = 512;
pub const block = 1024;

pub const Fns = struct {
    topk512: Function,
    route_backbone: Function,
    route_drafter: Function,

    pub fn load(m: Module, route_m: Module) Error!Fns {
        return .{
            .topk512 = try m.function("tf_dsv41_topk512"),
            .route_backbone = try route_m.function("tf_dsv41_route_select_backbone"),
            .route_drafter = try route_m.function("tf_dsv41_route_select_drafter"),
        };
    }
};

/// At least one row of at least one score, each within an int: rows a grid's x, a row's indices int32 outputs.
pub fn fits(rows: usize, width: usize) bool {
    return rows > 0 and width > 0 and rows <= std.math.maxInt(c_int) and width <= std.math.maxInt(c_int);
}

/// selected [rows, 512] int32: row r's top min(512, visible[r]) of scores [rows, width] fp32 (fault 0 when served).
pub fn topk512(l: *const Launcher, scores: u64, visible: u64, selected: u64, rows: usize, width: usize, fault: c_int, s: S) Error!void {
    if (!fits(rows, width) or fault < 0 or fault > 4) return invalid("dsv41 topk512");
    var a: Args = .{};
    try a.add(scores);
    try a.add(visible);
    try a.add(selected);
    try a.add(@as(u32, @intCast(width)));
    try a.add(fault);
    try l.go(l.dsv41.topk512, dim(rows, 1, 1), dim(block, 1, 1), 0, s, &a);
}

/// The MoE route's two widths: the backbone's 384 experts and 6 picks, the drafter's 128 and 3.
pub const Route = enum {
    backbone,
    drafter,

    pub fn experts(v: Route) usize {
        return if (v == .backbone) 384 else 128;
    }

    pub fn picks(v: Route) usize {
        return if (v == .backbone) 6 else 3;
    }
};

/// The rows a route block holds, a wave each.
pub const route_rows = 8;

/// At least one row, within an int, and 1 to the variant's picks a row.
pub fn routeFits(v: Route, rows: usize, topk: usize) bool {
    return rows > 0 and rows <= std.math.maxInt(c_int) and topk > 0 and topk <= v.picks();
}

/// pick and wts [rows, topk]: the top-k of sqrt(softplus(logits[r])) + bias (bias_vl where image[r] != 0), -1 none.
pub fn route(l: *const Launcher, v: Route, logits: u64, bias: u64, bias_vl: u64, image: u64, pick: u64, wts: u64, rows: usize, topk: usize, scale: f32, eps: f32, fault: c_int, s: S) Error!void {
    if (!routeFits(v, rows, topk) or fault < 0 or fault > 4) return invalid("dsv41 route");
    var a: Args = .{};
    try a.add(logits);
    try a.add(bias);
    try a.add(bias_vl);
    try a.add(image);
    try a.add(@as(c_int, @intCast(rows)));
    try a.add(@as(c_int, @intCast(topk)));
    try a.add(scale);
    try a.add(eps);
    try a.add(pick);
    try a.add(wts);
    try a.add(fault);
    const f = if (v == .backbone) l.dsv41.route_backbone else l.dsv41.route_drafter;
    try l.go(f, dim(util.cdiv(rows, route_rows), 1, 1), dim(route_rows * 32, 1, 1), 0, s, &a);
}

test "dsv41 topk512 launches: a row a block, any width whose indices an int32 holds" {
    try std.testing.expect(fits(1, 1) and fits(8192, 1 << 20) and fits(1, std.math.maxInt(c_int)));
    try std.testing.expect(!fits(0, 512) and !fits(1, 0) and !fits(@as(usize, std.math.maxInt(c_int)) + 1, 512));
    try std.testing.expect(!fits(1, @as(usize, std.math.maxInt(c_int)) + 1));
}

test "dsv41 route launches: rows within an int, 1 to the variant's picks" {
    try std.testing.expect(routeFits(.backbone, 1, 6) and routeFits(.drafter, 8192, 3) and routeFits(.backbone, 1, 1));
    try std.testing.expect(!routeFits(.backbone, 0, 6) and !routeFits(.backbone, 1, 7) and !routeFits(.drafter, 1, 4));
    try std.testing.expect(!routeFits(.drafter, 1, 0) and !routeFits(.backbone, @as(usize, std.math.maxInt(c_int)) + 1, 6));
}
