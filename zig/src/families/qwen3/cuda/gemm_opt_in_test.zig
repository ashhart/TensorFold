//! TF_QWEN3_CUDA_ONE_ROW off keeps main's plan: one algorithm an (n, k), no 1-row heuristic, Linear or probe.
const std = @import("std");
const cuda = @import("cuda");
const gemm = @import("gemm.zig");

const cublaslt = cuda.cublaslt;
const one_row = cuda.one_row;
const S = cublaslt.Status;
const t = std.testing;

/// What the stand-in cuBLASLt saw: handles made, heuristic asks (algorithms wanted, D's columns), checks and runs.
const Seen = struct {
    creates: usize = 0,
    numeric: bool = false,
    reject_bias: bool = false,
    asks: [4][2]u64 = undefined,
    n_asks: usize = 0,
    checks: [8]u64 = undefined,
    n_checks: usize = 0,
    runs: [8][2]u64 = undefined, // the algorithm's tag (D's columns at its heuristic ask), D's columns at the run
    n_runs: usize = 0,
};

var seen: Seen = .{};
var objects: [3]u8 = undefined;
var cols: [16]u64 = undefined; // each layout's column count
var n_cols: usize = 0;
const Desc = struct { epilogue: u32 = 1, bias: u64 = 0 };
var descs: [16]Desc = undefined;
var n_descs: usize = 0;
fn descOf(d: cublaslt.MatmulDesc) *Desc {
    return @ptrCast(@alignCast(d.?));
}

fn colsOf(l: cublaslt.Layout) *u64 {
    return @ptrCast(@alignCast(l.?));
}

fn create(out: *cublaslt.Handle) callconv(.c) S {
    seen.creates += 1;
    out.* = @ptrCast(&objects[0]);
    return 0;
}

fn destroy(_: cublaslt.Handle) callconv(.c) S {
    return 0;
}

fn statusName(_: S) callconv(.c) ?[*:0]const u8 {
    return null;
}

fn descCreate(out: *cublaslt.MatmulDesc, _: c_int, _: cublaslt.DataType) callconv(.c) S {
    descs[n_descs] = .{};
    out.* = @ptrCast(&descs[n_descs]);
    n_descs += 1;
    return 0;
}

fn descDestroy(_: cublaslt.MatmulDesc) callconv(.c) S {
    return 0;
}

fn descSet(d: cublaslt.MatmulDesc, attr: c_int, value: ?*const anyopaque, _: usize) callconv(.c) S {
    if (attr == cublaslt.desc_bias_pointer) descOf(d).bias = @as(*const u64, @ptrCast(@alignCast(value.?))).*;
    if (attr == cublaslt.desc_epilogue) descOf(d).epilogue = @as(*const u32, @ptrCast(@alignCast(value.?))).*;
    return 0;
}

fn layoutCreate(out: *cublaslt.Layout, _: cublaslt.DataType, _: u64, c: u64, _: i64) callconv(.c) S {
    cols[n_cols] = c;
    out.* = @ptrCast(&cols[n_cols]);
    n_cols += 1;
    return 0;
}

fn layoutDestroy(_: cublaslt.Layout) callconv(.c) S {
    return 0;
}

fn layoutSet(l: cublaslt.Layout, attr: c_int, value: ?*const anyopaque, _: usize) callconv(.c) S {
    if (attr == cublaslt.layout_cols) colsOf(l).* = @as(*const u64, @ptrCast(@alignCast(value.?))).*;
    return 0;
}

fn prefCreate(out: *cublaslt.Preference) callconv(.c) S {
    out.* = @ptrCast(&objects[2]);
    return 0;
}

fn prefDestroy(_: cublaslt.Preference) callconv(.c) S {
    return 0;
}

fn prefSet(_: cublaslt.Preference, _: c_int, _: ?*const anyopaque, _: usize) callconv(.c) S {
    return 0;
}

/// One algorithm a call, tagged with D's columns at the ask: the plan's is reference_rows, a 1-row ask's is 1.
fn heuristic(_: cublaslt.Handle, _: cublaslt.MatmulDesc, _: cublaslt.Layout, _: cublaslt.Layout, _: cublaslt.Layout, d: cublaslt.Layout, _: cublaslt.Preference, want: c_int, out: [*]cublaslt.Heuristic, count: *c_int) callconv(.c) S {
    seen.asks[seen.n_asks] = .{ @intCast(want), colsOf(d).* };
    seen.n_asks += 1;
    out[0] = std.mem.zeroes(cublaslt.Heuristic);
    out[0].algo.data[0] = colsOf(d).*;
    count.* = 1;
    return 0;
}

fn algoCheck(_: cublaslt.Handle, desc: cublaslt.MatmulDesc, _: cublaslt.Layout, _: cublaslt.Layout, _: cublaslt.Layout, d: cublaslt.Layout, algo: *const cublaslt.Algo, out: *cublaslt.Heuristic) callconv(.c) S {
    seen.checks[seen.n_checks] = colsOf(d).*;
    seen.n_checks += 1;
    out.* = std.mem.zeroes(cublaslt.Heuristic);
    if (seen.reject_bias and descOf(desc).epilogue == 4) out.state = 1;
    out.algo = algo.*;
    return 0;
}

/// Split K 1 and no reduction scheme: every algorithm keeps one K order.
fn configGet(_: *const cublaslt.Algo, attr: c_int, buf: ?*anyopaque, _: usize, written: ?*usize) callconv(.c) S {
    @as(*c_int, @ptrCast(@alignCast(buf.?))).* = if (attr == cublaslt.algo_config_splitk) 1 else 0;
    if (written) |w| w.* = @sizeOf(c_int);
    return 0;
}

fn matmul(_: cublaslt.Handle, desc: cublaslt.MatmulDesc, _: ?*const anyopaque, w: u64, _: cublaslt.Layout, x: u64, _: cublaslt.Layout, _: ?*const anyopaque, _: u64, _: cublaslt.Layout, y: u64, dl: cublaslt.Layout, algo: ?*const cublaslt.Algo, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) S {
    seen.runs[seen.n_runs] = .{ algo.?.data[0], colsOf(dl).* };
    seen.n_runs += 1;
    if (seen.numeric) {
        const xp: [*]const u16 = @ptrFromInt(x);
        const wp: [*]const u16 = @ptrFromInt(w);
        const yp: [*]u16 = @ptrFromInt(y);
        const d = descOf(desc);
        const b = if (d.epilogue == 4) wide(@as(*const u16, @ptrFromInt(d.bias)).*) else 0;
        for (0..colsOf(dl).*) |i| {
            const acc = wide(xp[2 * i]) * wide(wp[0]) + wide(xp[2 * i + 1]) * wide(wp[1]);
            yp[i] = @import("core").quant.convert.bf16(acc + b);
        }
    }
    return 0;
}

fn api() cublaslt.Api {
    var a: cublaslt.Api = undefined;
    a.cublasLtCreate = create;
    a.cublasLtDestroy = destroy;
    a.cublasLtGetStatusName = statusName;
    a.cublasLtMatmulDescCreate = descCreate;
    a.cublasLtMatmulDescDestroy = descDestroy;
    a.cublasLtMatmulDescSetAttribute = descSet;
    a.cublasLtMatrixLayoutCreate = layoutCreate;
    a.cublasLtMatrixLayoutDestroy = layoutDestroy;
    a.cublasLtMatrixLayoutSetAttribute = layoutSet;
    a.cublasLtMatmulPreferenceCreate = prefCreate;
    a.cublasLtMatmulPreferenceDestroy = prefDestroy;
    a.cublasLtMatmulPreferenceSetAttribute = prefSet;
    a.cublasLtMatmulAlgoGetHeuristic = heuristic;
    a.cublasLtMatmulAlgoCheck = algoCheck;
    a.cublasLtMatmulAlgoConfigGetAttribute = configGet;
    a.cublasLtMatmul = matmul;
    return a;
}

/// Gemms on the stand-in cuBLASLt and a driver nothing may call: a device buffer would be refused by the held limit.
fn gemms(a: std.mem.Allocator, d: *const cuda.Driver) gemm.Gemms {
    seen = .{};
    n_cols = 0;
    n_descs = 0;
    return .{ .gpa = a, .d = d, .lt = .{ .lib = undefined, .api = api() }, .workspace = .{ .d = d, .ptr = 0x1000, .len = gemm.workspace_bytes, .borrowed = true } };
}

/// Gemms.deinit without closing the library the stand-in never opened.
fn drop(g: *gemm.Gemms) void {
    var it = g.plans.valueIterator();
    while (it.next()) |p| {
        if (p.one) |*o| o.deinit();
        p.checked.deinit(g.gpa);
        p.linear.deinit();
    }
    g.plans.deinit(g.gpa);
    var biased = g.biased.valueIterator();
    while (biased.next()) |p| {
        p.checked.deinit(g.gpa);
        p.linear.deinit();
    }
    g.biased.deinit(g.gpa);
}

const n = 1024;
const k = 3072;
const ref: u64 = gemm.reference_rows;

/// Plans, then runs at 1, 4 and 1 rows; the device limit held at what is in use, so any probe buffer is refused.
fn planAndRun(g: *gemm.Gemms) !*gemm.Gemms.Plan {
    const u = cuda.usage(false);
    const old = try cuda.setAllocationLimit(u.device + u.host);
    defer _ = cuda.setAllocationLimit(old) catch unreachable;
    const p = try g.plan(n, k);
    const s: cuda.Stream = .{ .d = g.d, .handle = null };
    for ([_]usize{ 1, 4, 1 }) |rows| try g.run(s, 0x2000, 0x3000, 0x4000, rows, n, k);
    return p;
}

test "qwen3 gemm opt-in off: main's plan, its one algorithm at 1 and 4 rows, no 1-row heuristic, Linear or probe" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    var counted = t.FailingAllocator.init(t.allocator, .{});
    var g = gemms(counted.allocator(), &d);
    defer drop(&g);
    const p = try planAndRun(&g);
    try t.expectEqual(@as(usize, 1), seen.creates); // the plan's own Linear alone
    try t.expectEqualSlices([2]u64, &[_][2]u64{.{ 1, ref }}, seen.asks[0..seen.n_asks]);
    try t.expect(p.one == null);
    try t.expectEqual(ref, p.linear.algo.data[0]);
    try t.expectEqualSlices(u64, &[_]u64{ ref, 1, 4 }, seen.checks[0..seen.n_checks]);
    try t.expectEqualSlices([2]u64, &[_][2]u64{ .{ ref, 1 }, .{ ref, 4 }, .{ ref, 1 } }, seen.runs[0..seen.n_runs]);
    try t.expect(counted.allocated_bytes < 2 * one_row.block); // the probe's host weights block never allocated
}

test "qwen3 gemm opt-in on: a plan asks for 1-row algorithms and builds the probe; refused, 1 row keeps the plan's" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    var counted = t.FailingAllocator.init(t.allocator, .{});
    var g = gemms(counted.allocator(), &d);
    defer drop(&g);
    g.one_rows = true;
    const p = try planAndRun(&g);
    try t.expectEqual(@as(usize, 2), seen.creates);
    try t.expectEqualSlices([2]u64, &[_][2]u64{ .{ 1, ref }, .{ 1, 1 }, .{ one_row.candidates, 1 } }, seen.asks[0..seen.n_asks]);
    try t.expect(counted.allocated_bytes >= 2 * one_row.block); // the probe began (host block)
    try t.expect(p.one == null);
    try t.expectEqualSlices([2]u64, &[_][2]u64{ .{ ref, 1 }, .{ ref, 4 }, .{ ref, 1 } }, seen.runs[0..seen.n_runs]);
}

test "qwen3 gemm opt-in setting: unset, blank and 0 are off, 1 is on, anything else is refused" {
    for ([_]?[]const u8{ null, "", "0" }) |raw| try t.expect(!try one_row.parse(raw));
    try t.expect(try one_row.parse("1"));
    for ([_][]const u8{ "2", "on", "true" }) |raw| try t.expectError(error.InvalidEnvironment, one_row.parse(raw));
}

fn wide(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

test "Qwen3 attention bias: CUDA keeps biased plans separate and fuses before its one rounding" {
    var driver: cuda.Driver = undefined;
    var g = gemms(t.allocator, &driver);
    defer drop(&g);
    seen.numeric = true;
    const x = [_]u16{ 0x3f80, 0x3b80, 0xbf80, 0xbb80 };
    const w = [_]u16{ 0x3f80, 0x3f80 };
    const b: u16 = 0x3b80;
    var out: [2]u16 = undefined;
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };
    try g.runBias(stream, @intFromPtr(&x), @intFromPtr(&w), @intFromPtr(&b), @intFromPtr(&out), 2, 1, 2);
    try t.expectEqualSlices(u16, &.{ 0x3f81, 0xbf80 }, &out);
    try t.expectEqual(@as(u32, 1), g.biased.count());
    try t.expectEqual(@as(u32, 0), g.plans.count());
    const plan = g.biased.get(gemm.key(1, 2)).?;
    try t.expectEqual(cublaslt.Epilogue.bias, plan.linear.epilogue);
    try t.expectEqual(@intFromPtr(&b), descOf(plan.linear.desc).bias);
    try t.expect(plan.one == null);
    try g.checkRows(3);
    try g.runBias(stream, @intFromPtr(&x), @intFromPtr(&w), null, @intFromPtr(&out), 2, 1, 2);
    try t.expectEqualSlices(u16, &.{ 0x3f80, 0xbf80 }, &out);
    try t.expectEqual(@as(u32, 1), g.plans.count());
}

test "Qwen3 attention bias: CUDA refuses an unsupported epilogue before launching" {
    var driver: cuda.Driver = undefined;
    var g = gemms(t.allocator, &driver);
    defer drop(&g);
    seen.reject_bias = true;
    try t.expectError(error.UnsupportedAttentionBias, g.biasPlan(1, 2));
    try t.expectEqual(@as(usize, 0), seen.n_runs);
    try t.expectEqual(@as(u32, 0), g.biased.count());
}
