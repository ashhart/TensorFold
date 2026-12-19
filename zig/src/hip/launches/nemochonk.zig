//! NemoChonk's own launches (nemochonk/nemochonk.hip): the wide residual's read and write, ReLU squared, the router.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

/// The residual streams a row holds, and the most experts and picks the router's block takes.
pub const streams = 3;
pub const most_experts = 1024;
pub const most_picks = 16;
const threads = 256;

pub const Fns = struct {
    wide_read: Function,
    wide_write: Function,
    relu2: Function,
    route: Function,

    pub fn load(m: Module) Error!Fns {
        return .{
            .wide_read = try m.function("tf_nc_wide_read"),
            .wide_write = try m.function("tf_nc_wide_write"),
            .relu2 = try m.function("tf_nc_relu2"),
            .route = try m.function("tf_nc_route"),
        };
    }
};

fn rowsFit(rows: usize, d: usize) bool {
    return rows > 0 and d > 0 and rows <= std.math.maxInt(u16) and d <= std.math.maxInt(c_int);
}

/// out [rows, d] of `kind` (0 fp32, 1 fp16, 2 bf16) = the alpha-weighted sum of streams [rows, 3, d] fp32.
pub fn wideRead(l: *const Launcher, s: u64, alpha: [streams]f32, out: u64, kind: c_int, rows: usize, d: usize, st: S) Error!void {
    if (!rowsFit(rows, d) or kind < 0 or kind > 2) return invalid("nemochonk wide read");
    var a: Args = .{};
    try a.add(s);
    for (alpha) |v| try a.add(v);
    try a.add(out);
    try a.add(kind);
    try a.add(@as(c_int, @intCast(d)));
    try l.go(l.nemochonk.wide_read, dim(cdiv(d, threads), rows, 1), dim(threads, 1, 1), 0, st, &a);
}

/// streams [rows, 3, d] fp32 = gamma * streams + w * u (u [rows, d] of `kind`); gamma all zero writes w * u.
pub fn wideWrite(l: *const Launcher, s: u64, u: u64, kind: c_int, gamma: [streams]f32, w: [streams]f32, rows: usize, d: usize, st: S) Error!void {
    if (!rowsFit(rows, d) or kind < 0 or kind > 2) return invalid("nemochonk wide write");
    var a: Args = .{};
    try a.add(s);
    try a.add(u);
    try a.add(kind);
    for (gamma) |v| try a.add(v);
    for (w) |v| try a.add(v);
    try a.add(@as(c_int, @intCast(d)));
    try l.go(l.nemochonk.wide_write, dim(cdiv(d, threads), rows, 1), dim(threads, 1, 1), 0, st, &a);
}

/// y [n] of `y_kind` = relu(c tanh(x / c)) squared of x [n] of `x_kind`, in fp32.
pub fn relu2(l: *const Launcher, x: u64, x_kind: c_int, y: u64, y_kind: c_int, n: usize, c: f32, st: S) Error!void {
    if (n == 0 or x_kind < 0 or x_kind > 2 or y_kind < 0 or y_kind > 2 or !(c > 0)) return invalid("nemochonk relu2");
    if (cdiv(n, threads) > std.math.maxInt(c_int)) return invalid("nemochonk relu2");
    var a: Args = .{};
    try a.add(x);
    try a.add(x_kind);
    try a.add(y);
    try a.add(y_kind);
    try a.add(@as(c_longlong, @intCast(n)));
    try a.add(c);
    try l.go(l.nemochonk.relu2, dim(cdiv(n, threads), 1, 1), dim(threads, 1, 1), 0, st, &a);
}

/// pick, wts [rows, k]: each row's k experts by sigmoid(logits) + bias, their scores normed to sum `scale`.
pub fn route(l: *const Launcher, logits: u64, bias: u64, pick: u64, wts: u64, rows: usize, experts: usize, k: usize, scale: f32, st: S) Error!void {
    if (rows == 0 or rows > std.math.maxInt(c_int) or experts == 0 or experts > most_experts or k == 0 or k > most_picks or k > experts) {
        return invalid("nemochonk route");
    }
    var a: Args = .{};
    try a.add(logits);
    try a.add(bias);
    try a.add(pick);
    try a.add(wts);
    try a.add(@as(c_int, @intCast(experts)));
    try a.add(@as(c_int, @intCast(k)));
    try a.add(scale);
    try l.go(l.nemochonk.route, dim(rows, 1, 1), dim(threads, 1, 1), 0, st, &a);
}

test "nemochonk launches: shapes within the kernels' arguments" {
    try std.testing.expect(rowsFit(1, 3072) and !rowsFit(0, 3072) and !rowsFit(1, 0) and !rowsFit(1 << 16, 3072));
}
