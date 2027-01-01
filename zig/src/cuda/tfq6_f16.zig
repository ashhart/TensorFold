//! A TFQ v6 matrix at 6 bits on FP16 inputs: rows rotated and rounded once, each summed in one order at any row count.
const std = @import("std");
const tfq6 = @import("tfq6.zig");
const launch = @import("launch.zig");
const Function = @import("module.zig").Function;
const Module = @import("module.zig").Module;
const Stream = @import("stream.zig").Stream;

/// Rows rotated at once: eight of a prompt's tiles.
pub const at_once = 512;
/// Rows a block takes: a decode call's, and a prompt's.
const few = 16;
const many = 64;

pub const Fns = struct {
    rotate: Function,
    rows: Function,
    prompt: Function,
    heads: [2]Function,

    pub fn load(mod: *Module) !Fns {
        return .{ .rotate = try mod.function("tf_tfq6_f16_rotate"), .rows = try mod.function("tf_tfq6_f16_rows"), .prompt = try mod.function("tf_tfq6_f16_prompt"), .heads = .{ try mod.function("tf_tfq6_f16_heads_16"), try mod.function("tf_tfq6_f16_heads_64") } };
    }
};

/// Room for the rotated rows of matrices of up to `inputs` columns, and for 16 rows' slices at any shape.
pub fn reserve(k: *tfq6.Kernels, inputs: usize) !void {
    return k.reserve(2 * at_once * inputs, few * 2 * 128 * 128);
}

/// `rows` rows of `x` turned by `w`'s su and FWHT-128 into the scratch.
pub fn rotate(k: *const tfq6.Kernels, s: Stream, w: tfq6.DenseWeight, x: u64, ldx: usize, rows: usize, in_f32: bool) !void {
    var a: launch.Args = .{};
    inline for (.{ x, w.su, k.x_i8.?.ptr, w.k, w.orig_k, @as(u32, @intCast(ldx)), @as(u32, @intFromBool(in_f32)) }) |v| a.add(v);
    try launch.launch(k.f16.?.rotate, .{ .grid = .{ .x = (w.k / 128 + 7) / 8, .y = @intCast(rows) }, .block = .{ .x = 256 } }, s, &a);
}

/// `rows` rows of `x`, `ldx` apart, by `w` into rows of `out`, `ldo` apart: bf16, or fp32 as told.
pub fn project(k: *const tfq6.Kernels, s: Stream, w: tfq6.DenseWeight, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, in_f32: bool, out_f32: bool) !void {
    if (w.rate_x2 != 12 or w.prefersA8()) return error.Tfq6NeedsSixBitsA16;
    if (rows == 0 or w.n == 0 or w.k == 0 or w.n % 128 != 0 or w.k % 128 != 0 or ldx < w.effK() or ldo < w.effN()) return error.InvalidTfq6Geometry;
    const fns = k.f16 orelse return error.BuiltWithoutKernels;
    const rotated = k.x_i8 orelse return error.Tfq6ScratchNotReserved;
    const slices = tfq6.pickSplitKShape(w.n, w.k); // by the shape alone: a row's sums take one order at any row count
    const part = k.partials orelse return error.Tfq6ScratchNotReserved;
    if (@min(rows, few) * w.n * slices > k.partials_floats) return error.Tfq6ScratchNotReserved;
    const most = @min(at_once, k.x_i8_elems / (2 * @as(usize, w.k)) / many * many);
    if (@min(rows, many) > most) return error.Tfq6ScratchNotReserved;
    var done: usize = 0;
    while (done < rows) : (done += most) {
        const take: u32 = @intCast(@min(rows - done, most));
        try rotate(k, s, w, x + done * ldx * @as(usize, if (in_f32) 4 else 2), ldx, take, in_f32);
        const to = out + done * ldo * @as(usize, if (out_f32) 4 else 2);
        var a: launch.Args = .{};
        inline for (.{ w.words, w.scales, w.sv, rotated.ptr, to, part.ptr, take, w.n, w.k, w.orig_n, @as(u32, @intCast(ldo)), slices, @as(u32, @intFromBool(out_f32)) }) |v| a.add(v);
        const bm: u32 = if (take <= few) few else many;
        try launch.launch(if (bm == few) fns.rows else fns.prompt, .{ .grid = .{ .x = (take + bm - 1) / bm, .y = w.n / 128, .z = if (bm == few) slices else 1 }, .block = .{ .x = 256 } }, s, &a);
        if (bm == few and slices > 1) try k.launchReduceSv(s, part.ptr, w.sv, to, w.n, w.orig_n, ldo, take, slices, out_f32);
    }
}

/// A 6-bit matrix a head, `n` x `k` blocks each and one after another; su and sv step `su_head` and `sv_head` a head.
pub const Heads = struct { words: u64, scales: u64, su: u64, sv: u64, n: u32, k: u32, orig_k: u32, su_head: u32, sv_head: u32 };

/// Where a head's columns lie: rows `row` bf16 elements apart, heads `head` apart.
pub const Place = struct { at: u64, row: usize, head: usize };

/// `rows` rows of `count` heads, each head's own `orig_k` columns by its own matrix into `n` columns: bf16 in and out.
pub fn heads(k: *const tfq6.Kernels, s: Stream, w: Heads, x: Place, out: Place, rows: usize, count: usize) !void {
    if (rows == 0 or count == 0 or w.n == 0 or w.k == 0 or w.n % 128 != 0 or w.k % 128 != 0 or w.orig_k > w.k or w.orig_k + 127 < w.k) return error.InvalidTfq6Geometry;
    if (x.head < w.orig_k or out.head < w.n or x.row < x.head * count or out.row < out.head * count) return error.InvalidTfq6Geometry;
    const fns = k.f16 orelse return error.BuiltWithoutKernels;
    const bm: usize = if (rows <= few) few else many;
    var a: launch.Args = .{};
    inline for (.{ w.words, w.scales, w.su, w.sv, x.at, out.at }) |v| a.add(v);
    inline for (.{ rows, w.n, w.k, w.orig_k, x.row, x.head, out.row, out.head, w.su_head, w.sv_head }) |v| a.add(@as(u32, @intCast(v)));
    try launch.launch(fns.heads[@intFromBool(bm == many)], .{ .grid = .{ .x = @intCast((rows + bm - 1) / bm), .y = w.n / 128, .z = @intCast(count) }, .block = .{ .x = 256 } }, s, &a);
}

/// A 6-bit matrix under A8 or on 16-bit inputs, as its flag says.
pub fn dense(k: *const tfq6.Kernels, s: Stream, w: tfq6.DenseWeight, x: u64, ldx: usize, out: u64, ldo: usize, rows: usize, in_f32: bool, out_f32: bool) !void {
    return if (w.prefersA8()) k.projectA8(s, w, x, ldx, out, ldo, rows, in_f32, out_f32) else project(k, s, w, x, ldx, out, ldo, rows, in_f32, out_f32);
}

test "CUDA TFQ v6: on FP16 inputs rows are rotated once; up to 16 take a block a slice, more 64-row tiles in runs of 512" {
    const t = std.testing;
    const driver = @import("driver.zig");
    const abi = @import("abi.zig");
    const Device = struct {
        const Seen = struct { f: usize, x: c_uint, y: c_uint, z: c_uint = 1, first: u64, out: u64 = 0, rows: u32 };
        var seen: std.ArrayList(Seen) = .empty;
        fn launched(f: abi.Function, x: c_uint, y: c_uint, z: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            const at = struct {
                fn of(comptime T: type, p: ?*anyopaque) T {
                    return std.mem.bytesToValue(T, @as([*]const u8, @ptrCast(p.?))[0..@sizeOf(T)]);
                }
            }.of;
            const id = @intFromPtr(f.?) / 16;
            seen.append(t.allocator, .{ .f = id, .x = x, .y = y, .z = z, .first = at(u64, params.?[0]), .out = if (id == 1) 0 else at(u64, params.?[if (id == 4) 2 else 4]), .rows = if (id == 1 or id == 4) y else at(u32, params.?[6]) }) catch return abi.error_not_ready;
            return abi.success;
        }
    };
    defer Device.seen.deinit(t.allocator);
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Device.launched;
    var k: tfq6.Kernels = undefined;
    k.d = &d;
    k.f16 = .{ .rotate = .{ .d = &d, .handle = @ptrFromInt(16) }, .rows = .{ .d = &d, .handle = @ptrFromInt(32) }, .prompt = .{ .d = &d, .handle = @ptrFromInt(48) }, .heads = .{ .{ .d = &d, .handle = @ptrFromInt(80) }, .{ .d = &d, .handle = @ptrFromInt(96) } } };
    k.reduce_sv = .{ .d = &d, .handle = @ptrFromInt(64) };
    k.partials = .{ .d = &d, .ptr = 0x20000, .len = 0 };
    k.partials_floats = 16 * 640 * 8;
    k.x_i8 = .{ .d = &d, .ptr = 0x10000, .len = 2 * at_once * 1280 };
    k.x_i8_elems = 2 * at_once * 1280;
    const s: Stream = .{ .d = &d, .handle = null };
    // 576 outputs in blocks for 640, as kv_a's lie, from 1280 inputs
    const w: tfq6.DenseWeight = .{ .words = 0x100, .scales = 0x200, .su = 0x300, .sv = 0x400, .n = 640, .k = 1280, .orig_n = 576, .orig_k = 1280, .rate_x2 = 12 };
    for ([_]usize{ 1, 16, 17, 1025 }, [_]usize{ 1, 1, 1, 3 }) |rows, runs| {
        Device.seen.clearRetainingCapacity();
        try project(&k, s, w, 0x1000, 1283, 0x2000, 2624, rows, false, true); // an odd stride, and room for a neighbour's outputs
        const last: u32 = @intCast(rows - (runs - 1) * at_once);
        try t.expectEqual(2 * runs + @intFromBool(last <= 16), Device.seen.items.len);
        for (0..runs) |i| {
            const take: u32 = @intCast(@min(rows - i * at_once, at_once));
            const few_ = take <= 16;
            const out = 0x2000 + i * at_once * 2624 * 4;
            const turned, const product = Device.seen.items[2 * i ..][0..2].*;
            try t.expectEqual(Device.Seen{ .f = 1, .x = 2, .y = take, .first = 0x1000 + i * at_once * 1283 * 2, .rows = take }, turned);
            try t.expectEqual(Device.Seen{ .f = if (few_) 2 else 3, .x = if (few_) 1 else (take + 63) / 64, .y = 5, .z = if (few_) 8 else 1, .first = 0x100, .out = out, .rows = take }, product);
            if (few_) try t.expectEqual(Device.Seen{ .f = 4, .x = 5, .y = take, .first = 0x20000, .out = out, .rows = take }, Device.seen.items[2 * i + 2]);
        }
    }
    var other = w;
    other.rate_x2 = 8;
    try t.expectError(error.Tfq6NeedsSixBitsA16, project(&k, s, other, 0x1000, 1280, 0x2000, 640, 1, false, false));
    other = w;
    other.flags = @import("tfq3_format.zig").tfq6.flag_a8_hadamard;
    try t.expectError(error.Tfq6NeedsSixBitsA16, project(&k, s, other, 0x1000, 1280, 0x2000, 640, 1, false, false));
    try t.expectError(error.InvalidTfq6Geometry, project(&k, s, w, 0x1000, 1279, 0x2000, 640, 1, false, false));
    k.partials_floats -= 1;
    try t.expectError(error.Tfq6ScratchNotReserved, project(&k, s, w, 0x1000, 1280, 0x2000, 640, 16, false, false));
    k.partials_floats += 1;
    k.x_i8_elems = 2 * 63 * 1280; // fewer rows than a tile
    try t.expectError(error.Tfq6ScratchNotReserved, project(&k, s, w, 0x1000, 1280, 0x2000, 640, 64, false, false));
    k.x_i8 = null;
    try t.expectError(error.Tfq6ScratchNotReserved, project(&k, s, w, 0x1000, 1280, 0x2000, 640, 1, false, false));
}

test "CUDA TFQ v6: a matrix a head takes one launch, a head a layer of its grid, 16 or 64 rows a block" {
    const t = std.testing;
    const driver = @import("driver.zig");
    const abi = @import("abi.zig");
    const Device = struct {
        var seen: [4]c_uint = undefined;
        var held: [10]u32 = undefined;
        fn launched(f: abi.Function, x: c_uint, y: c_uint, z: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            seen = .{ @intCast(@intFromPtr(f.?) / 16), x, y, z };
            for (&held, 6..) |*v, i| v.* = std.mem.bytesToValue(u32, @as([*]const u8, @ptrCast(params.?[i].?))[0..4]);
            return abi.success;
        }
    };
    var d: driver.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Device.launched;
    var k: tfq6.Kernels = undefined;
    k.f16 = .{ .rotate = undefined, .rows = undefined, .prompt = undefined, .heads = .{ .{ .d = &d, .handle = @ptrFromInt(16) }, .{ .d = &d, .handle = @ptrFromInt(32) } } };
    const s: Stream = .{ .d = &d, .handle = null };
    const keys: Heads = .{ .words = 1, .scales = 1, .su = 1, .sv = 1, .n = 512, .k = 256, .orig_k = 192, .su_head = 256, .sv_head = 0 };
    const q: Place = .{ .at = 0x1000, .row = 22 * 256, .head = 256 };
    const qa: Place = .{ .at = 0x2000, .row = 22 * 576, .head = 576 };
    for ([_]usize{ 1, 16, 17, 2048 }, [_][2]c_uint{ .{ 1, 1 }, .{ 1, 1 }, .{ 2, 1 }, .{ 2, 32 } }) |rows, want| {
        try heads(&k, s, keys, q, qa, rows, 22);
        try t.expectEqual([4]c_uint{ want[0], want[1], 4, 22 }, Device.seen);
        try t.expectEqual([10]u32{ @intCast(rows), 512, 256, 192, 22 * 256, 256, 22 * 576, 576, 256, 0 }, Device.held);
    }
    try t.expectError(error.InvalidTfq6Geometry, heads(&k, s, keys, .{ .at = 0, .row = 22 * 128, .head = 128 }, qa, 1, 22)); // narrower than its inputs
    try t.expectError(error.InvalidTfq6Geometry, heads(&k, s, keys, q, .{ .at = 0, .row = 22 * 256, .head = 256 }, 1, 22));
    try t.expectError(error.InvalidTfq6Geometry, heads(&k, s, keys, q, qa, 1, 23)); // a head past the row
    k.f16 = null;
    try t.expectError(error.BuiltWithoutKernels, heads(&k, s, keys, q, qa, 1, 22));
}
