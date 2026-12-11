//! ModelOpt NVFP4 as stored: e2m1 codes, an E4M3 scale every 16 inputs, one global scale, and the f64 reference.

const std = @import("std");
const types = @import("types.zig");
const slice = @import("slice.zig");
const convert = @import("convert.zig");
const fp8 = @import("fp8.zig");

const bf16 = @import("../root.zig").bf16_round;
const Tensor = types.Tensor;
const Allocator = std.mem.Allocator;

/// Inputs one e4m3 scale covers.
pub const group = 16;

/// An e2m1 nibble's value.
pub fn e2m1(n: u8) f64 {
    const mag = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    return (if (n & 8 != 0) @as(f64, -1) else 1) * mag[n & 7];
}

/// As stored: `weight` u8 [..., N, K / 2] (even columns low nibbles), `scale` BF16 [..., N, K / 16], one global scale.
pub const Host = struct { weight: Tensor, scale: Tensor, global: []const f32 };

fn name(buf: []u8, key: []const u8, suffix: []const u8) ?[]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ key, suffix }) catch null;
}

fn refuse(key: []const u8, what: []const u8) error{UnexpectedTensor} {
    return types.refuse(key, what);
}

/// Why these tensors cannot be this format, or null when they can: checked without a log, as `bf16.unfit` is.
pub fn unfit(w: Tensor, s: Tensor, g: Tensor) ?[]const u8 {
    if (w.dtype != .u8 or w.rank != 2) return "an NVFP4 weight is U8 [N, K/2]";
    const n = w.shape[0];
    // checked before any product: an empty tensor's header passes with any width ([0, 2^63] holds no bytes)
    const k = std.math.mul(usize, w.shape[1], 2) catch return "an NVFP4 weight's K is past 2^64";
    if (n > std.math.maxInt(u32) or k > std.math.maxInt(u32)) return "an NVFP4 weight's N and K are each below 2^32";
    if (k % 32 != 0) return "an NVFP4 weight's K is a multiple of 32 (eights of codes, groups of 16)";
    if (s.rank != 2 or s.shape[0] != n) return "NVFP4 scales are [N, K/16]";
    const sk = std.math.mul(usize, s.shape[1], group) catch return "NVFP4 scales are [N, K/16]";
    if (sk != k) return "NVFP4 scales are [N, K/16]";
    if (g.numel() != 1 or g.dtype != .f32) return "NVFP4's second scale is one F32";
    const global = convert.load(.f32, g.bytes, 0);
    if (!std.math.isFinite(global) or global == 0) return "NVFP4's second scale is zero, infinite or nan";
    switch (s.dtype) {
        .f8_e4m3 => for (0..s.numel()) |i| {
            if (s.bytes[i] & 0x7f == 0x7f) return "an NVFP4 scale is E4M3 nan";
        },
        else => return "NVFP4 scales are E4M3, which is what ModelOpt writes and the 16-bit table holds",
    }
    return null;
}

/// `key`'s projection as stored, its group table widened; any other dtype, rank or value is refused by name.
pub fn read(a: Allocator, t: anytype, key: []const u8) !Host {
    var b: [3][320]u8 = undefined;
    const wn = name(&b[0], key, ".weight") orelse return error.UnexpectedTensor;
    const sn = name(&b[1], key, ".weight_scale") orelse return error.UnexpectedTensor;
    const gn = name(&b[2], key, ".weight_scale_2") orelse return error.UnexpectedTensor;
    const w = try t.get(wn);
    const s = try t.get(sn);
    const g = try t.get(gn);
    if (unfit(w, s, g)) |why| return refuse(wn, why);
    const one = try a.alloc(f32, 1);
    one[0] = convert.load(.f32, g.bytes, 0);
    return .{ .weight = w, .scale = try widened(a, s), .global = one };
}

/// The group table as the kernel reads it: E4M3's values as BF16 (exact: three mantissa bits fit seven).
fn widened(a: Allocator, s: Tensor) !Tensor {
    const out = try a.alloc(u16, s.numel());
    for (out, 0..) |*o, i| {
        const value: f32 = @floatCast(fp8.e4m3(s.bytes[i]));
        o.* = @truncate(@as(u32, @bitCast(value)) >> 16);
    }
    return .{ .dtype = .bf16, .rank = s.rank, .shape = s.shape, .bytes = std.mem.sliceAsBytes(out) };
}

pub fn rows(h: Host) usize {
    return h.weight.shape[0];
}

pub fn bytes(h: Host) usize {
    return h.weight.bytes.len + h.scale.bytes.len + @sizeOf(f32) * h.global.len;
}

/// Inputs of the projection.
fn inputs(h: Host) usize {
    return 2 * h.weight.shape[1];
}

/// Columns [from, to) of K, copied: a cut on an even input (a byte of codes) and a group boundary.
fn cols(a: Allocator, p: Host, from: usize, to: usize) slice.Error!Host {
    if (from % 2 != 0 or to % 2 != 0 or from % group != 0 or to % group != 0) return error.UnevenSplit;
    return .{
        .weight = try slice.takeCols(a, p.weight, from / 2, to / 2),
        .scale = try slice.takeCols(a, p.scale, from / group, to / group),
        .global = p.global,
    };
}

/// Both halves along K, copied (K a multiple of 32).
pub fn halves(a: Allocator, p: Host) slice.Error![2]Host {
    const k = inputs(p);
    if (k % 32 != 0) return error.UnevenSplit;
    return .{ try cols(a, p, 0, k / 2), try cols(a, p, k / 2, k) };
}

pub fn sliceRows(a: Allocator, p: Host, spans: []const slice.Span) slice.Error!Host {
    return .{ .weight = try slice.takeRows(a, p.weight, spans), .scale = try slice.takeRows(a, p.scale, spans), .global = p.global };
}

pub fn sliceCols(a: Allocator, p: Host, r: slice.Rank, what: []const u8) slice.Error!Host {
    const width = try slice.even(inputs(p), r.world, what);
    return cols(a, p, r.rank * width, (r.rank + 1) * width);
}

/// An uploaded projection: the checkpoint's codes and group table on the device, the global scale a number.
pub const Device = struct { weight: types.Buf, scale: types.Buf, global: f32 };

/// The tensors as stored: this format keeps its layout, as MLX's does.
pub fn upload(u: types.Uploader, h: Host) !Device {
    if (h.global.len != 1) return error.UnexpectedTensor; // a stack's experts carry a global each
    return .{ .weight = try u.tensor(h.weight), .scale = try u.tensor(h.scale), .global = h.global[0] };
}

/// What the kernels read of an NVFP4 projection: codes, group table, and scalar or per-expert global scale(s).
pub const Matrix = struct {
    codes: u64,
    scale: u64,
    tables: types.Tables,
    global: f32,
    globals: u64 = 0,
    split_globals: bool = false,
    experts: u32 = 0,
};

pub const View = struct { n: u32, k: u32, matrix: Matrix };

/// Uploads a rank-3 routed NVFP4 stack `[E, N, K/2]`, BF16 scales `[E, N, K/16]`, and `[E]` or `[2*E]` globals.
pub fn uploadStack(u: types.Uploader, w: Tensor, s: Tensor, globals: []const f32, split_globals: bool) !View {
    if (w.dtype != .u8 or w.rank != 3 or s.dtype != .bf16 or s.rank != 3) return error.UnexpectedTensor;
    const e = w.shape[0];
    const n = w.shape[1];
    const k = std.math.mul(usize, w.shape[2], 2) catch return error.UnexpectedTensor;
    const sk = std.math.mul(usize, s.shape[2], group) catch return error.UnexpectedTensor;
    if (e == 0 or n == 0 or k == 0 or k % 32 != 0) return error.UnexpectedTensor;
    if (s.shape[0] != e or s.shape[1] != n or sk != k) return error.UnexpectedTensor;
    if (split_globals and n % 2 != 0) return error.UnexpectedTensor;
    if (std.math.cast(i32, e) == null or std.math.cast(i32, n) == null or std.math.cast(i32, k) == null) return error.UnexpectedTensor;
    const en = std.math.mul(usize, e, n) catch return error.UnexpectedTensor;
    const want_w = std.math.mul(usize, en, w.shape[2]) catch return error.UnexpectedTensor;
    const want_s = std.math.mul(usize, en, std.math.mul(usize, s.shape[2], 2) catch return error.UnexpectedTensor) catch return error.UnexpectedTensor;
    if (w.bytes.len != want_w or s.bytes.len != want_s) return error.UnexpectedTensor;
    const want_g = if (split_globals) std.math.mul(usize, e, 2) catch return error.UnexpectedTensor else e;
    if (globals.len != want_g) return error.UnexpectedTensor;
    for (globals) |gv| if (!std.math.isFinite(gv) or gv == 0) return error.UnexpectedTensor;
    const n32: u32 = @intCast(n);
    const k32: u32 = @intCast(k);
    const dw = try u.tensor(w);
    const ds = try u.tensor(s);
    const gt: Tensor = .{ .dtype = .f32, .rank = 1, .shape = .{ want_g, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(globals) };
    const dg = try u.tensor(gt);
    return .{
        .n = n32,
        .k = k32,
        .matrix = .{ .codes = dw.ptr, .scale = ds.ptr, .tables = .bf16, .global = 1, .globals = dg.ptr, .split_globals = split_globals, .experts = @intCast(e) },
    };
}

fn tableKind(dtype: types.DType) error{UnsupportedTables}!types.Tables {
    return switch (dtype) {
        .f32 => .f32,
        .bf16 => .bf16,
        .f16 => .f16,
        else => error.UnsupportedTables,
    };
}

/// The projection's (N, K) and addresses; a stack is refused: its experts carry a global scale each.
pub fn view(d: Device, stacked: bool) error{UnsupportedTables}!View {
    if (stacked or d.weight.dtype != .u8 or d.weight.rank != 2) return error.UnsupportedTables;
    const k = std.math.mul(usize, d.weight.shape[1], 2) catch return error.UnsupportedTables;
    const sk = std.math.mul(usize, d.scale.shape[1], group) catch return error.UnsupportedTables;
    if (d.scale.rank != 2 or d.scale.shape[0] != d.weight.shape[0] or sk != k) return error.UnsupportedTables;
    return .{
        .n = std.math.cast(u32, d.weight.shape[0]) orelse return error.UnsupportedTables,
        .k = std.math.cast(u32, k) orelse return error.UnsupportedTables,
        .matrix = .{ .codes = d.weight.ptr, .scale = d.scale.ptr, .tables = try tableKind(d.scale.dtype), .global = d.global },
    };
}

/// Weights of a projection: its rows (a stack's leading dimensions folded) by K.
pub fn elements(h: Host) usize {
    return h.weight.numel() * 2;
}

/// A group table entry as fp64, in whichever form the host holds it.
fn scaleOf(h: Host, i: usize) f64 {
    return switch (h.scale.dtype) {
        .f8_e4m3 => fp8.e4m3(h.scale.bytes[i]),
        else => convert.load(h.scale.dtype, h.scale.bytes, i),
    };
}

/// fp64 dequantization of every row of `h` (a stack's leading dimensions folded), code * scale * global, into `out`.
pub fn reference(h: Host, out: []f64) error{UnexpectedTensor}!void {
    const rank = h.weight.rank;
    if (rank < 2 or rank > h.weight.shape.len or h.scale.rank != rank or h.weight.dtype != .u8) return error.UnexpectedTensor;
    if (h.scale.dtype != .f8_e4m3 and !convert.tableDtype(h.scale.dtype)) return error.UnexpectedTensor;
    const n = h.weight.shape[rank - 2];
    const k = h.weight.shape[rank - 1] * 2;
    if (n == 0 or k == 0) return error.UnexpectedTensor;
    for (0..rank - 2) |d| if (h.weight.shape[d] == 0 or h.weight.shape[d] != h.scale.shape[d]) return error.UnexpectedTensor;
    if (h.scale.shape[rank - 2] != n or h.scale.shape[rank - 1] * group != k or out.len != elements(h)) return error.UnexpectedTensor;
    const stack = elements(h) / (n * k);
    if (h.global.len != stack) return error.UnexpectedTensor;
    for (0..stack) |e| for (0..n) |r| for (0..k) |c| {
        const row = e * n + r;
        const byte = h.weight.bytes[row * (k / 2) + c / 2];
        const nib: u8 = if (c & 1 == 0) byte & 0xF else byte >> 4;
        out[row * k + c] = e2m1(nib) * scaleOf(h, row * (k / group) + c / group) * h.global[e];
    };
}

fn parsed(a: Allocator, text: []const u8) !std.json.ObjectMap {
    return (try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{})).object;
}

test "an NVFP4 stack against hand-decoded values" {
    // two experts of [1, 32]: two scale groups a row; byte 0 holds columns 0 (low) and 1 (high)
    var codes: [2 * 16]u8 = @splat(0);
    codes[0] = 0xF2; // column 0: e2m1 2 -> 1.0; column 1: e2m1 0xF -> -6
    codes[8] = 0x07; // column 16: 6
    codes[16 + 15] = 0x30; // expert 1, column 31: e2m1 3 -> 1.5
    const scales = [_]u8{ 0x38, 0x40, 0x38, 0x30 }; // 1, 2 | 1, 0.5
    const global = [_]f32{ 0.25, 2 };
    const h: Host = .{
        .weight = .{ .dtype = .u8, .rank = 3, .shape = .{ 2, 1, 16, 1, 1 }, .bytes = &codes },
        .scale = .{ .dtype = .f8_e4m3, .rank = 3, .shape = .{ 2, 1, 2, 1, 1 }, .bytes = &scales },
        .global = &global,
    };
    var out: [64]f64 = undefined;
    try reference(h, &out);
    try std.testing.expectEqual(@as(f64, 0.25), out[0]);
    try std.testing.expectEqual(@as(f64, -1.5), out[1]);
    try std.testing.expectEqual(@as(f64, 3), out[16]);
    try std.testing.expectEqual(@as(f64, 1.5), out[32 + 31]);
    try std.testing.expectEqual(@as(f64, 0), out[2]);
}

test "a reference refuses mismatched expert stacks" {
    const codes: [16]u8 = @splat(0x22);
    const scales: [2]u8 = @splat(0x38);
    const global = [_]f32{ 1, 1 };
    const h: Host = .{
        .weight = .{ .dtype = .u8, .rank = 3, .shape = .{ 2, 1, 8, 1, 1 }, .bytes = &codes },
        .scale = .{ .dtype = .f8_e4m3, .rank = 3, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = &scales },
        .global = &global,
    };
    var out: [32]f64 = undefined;
    try std.testing.expectError(error.UnexpectedTensor, reference(h, &out));
}

const Fake = struct {
    w: Tensor,
    s: Tensor,
    g: Tensor,

    pub fn get(f: *const Fake, key: []const u8) !Tensor {
        if (std.mem.endsWith(u8, key, ".weight")) return f.w;
        if (std.mem.endsWith(u8, key, ".weight_scale_2")) return f.g;
        if (std.mem.endsWith(u8, key, ".weight_scale")) return f.s;
        return error.MissingTensor;
    }

    pub fn has(f: *const Fake, key: []const u8) bool {
        _ = f;
        return std.mem.endsWith(u8, key, ".weight_scale_2");
    }
};

test "a projection is read as stored, its E4M3 table widened exactly; a bad scale is unfit" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var codes: [4 * 16]u8 = @splat(0);
    codes[0] = 0x21; // row 0, inputs 0 and 1: e2m1 1 (+0.5) and 2 (+1.0)
    const scales = [_]u8{ 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x40 }; // [4, 2]: 1s, then 2 in the last row
    const g = [_]f32{0.5};
    const t: Fake = .{
        .w = .{ .dtype = .u8, .rank = 2, .shape = .{ 4, 16, 1, 1, 1 }, .bytes = &codes },
        .s = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ 4, 2, 1, 1, 1 }, .bytes = &scales },
        .g = .{ .dtype = .f32, .rank = 1, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&g) },
    };
    try std.testing.expect(unfit(t.w, t.s, t.g) == null);
    const h = try read(a, &t, "x");
    try std.testing.expectEqual(types.DType.bf16, h.scale.dtype);
    try std.testing.expectEqual(@as(f32, 0.5), h.global[0]);
    try std.testing.expectEqual(@as(usize, 4), rows(h));
    try std.testing.expectEqual(@as(usize, 64 + 8 * 2 + 4), bytes(h));
    var out: [128]f64 = undefined;
    try reference(h, &out);
    try std.testing.expectEqual(@as(f64, 0.25), out[0]);
    try std.testing.expectEqual(@as(f64, 0.5), out[1]);
    try std.testing.expectEqual(@as(f64, 0), out[2]);

    var nan = scales;
    nan[7] = 0x7f;
    try std.testing.expect(unfit(t.w, .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ 4, 2, 1, 1, 1 }, .bytes = &nan }, t.g) != null);
    const zero = [_]f32{0};
    try std.testing.expect(unfit(t.w, t.s, .{ .dtype = .f32, .rank = 1, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&zero) }) != null);
    var f32_table = [_]f32{ 1.0, 1.0 };
    try std.testing.expect(unfit(t.w, .{ .dtype = .f32, .rank = 2, .shape = .{ 4, 2, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&f32_table) }, t.g) != null);
    var short = t.w; // K = 16, but K is a multiple of 32
    short.shape = .{ 4, 8, 1, 1, 1 };
    try std.testing.expect(unfit(short, t.s, t.g) != null);
}

test "halves cut the codes on a byte and the scales on a group" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var codes: [2 * 32]u8 = undefined;
    for (&codes, 0..) |*c, i| c.* = @truncate(i);
    const scales = [_]u8{ 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38 }; // [2, 4]
    const g = [_]f32{1};
    const h: Host = .{
        .weight = .{ .dtype = .u8, .rank = 2, .shape = .{ 2, 32, 1, 1, 1 }, .bytes = &codes },
        .scale = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ 2, 4, 1, 1, 1 }, .bytes = &scales },
        .global = &g,
    };
    const pair = try halves(a, h);
    try std.testing.expectEqualSlices(u8, codes[0..16], pair[0].weight.bytes[0..16]);
    try std.testing.expectEqualSlices(u8, codes[32..48], pair[0].weight.bytes[16..32]);
    try std.testing.expectEqualSlices(u8, codes[16..32], pair[1].weight.bytes[0..16]);
    try std.testing.expectEqualSlices(u8, codes[48..64], pair[1].weight.bytes[16..32]);
    try std.testing.expectEqual(@as(usize, 2), pair[0].scale.shape[1]);
    try std.testing.expectEqual(@as(usize, 64), elements(pair[0]));
}

test "a view is the codes' and table's addresses and the global scale; a stack is refused" {
    const d: Device = .{
        .weight = .{ .ptr = 4096, .len = 64, .dtype = .u8, .rank = 2, .shape = .{ 4, 16, 1, 1, 1 } },
        .scale = .{ .ptr = 8192, .len = 16, .dtype = .bf16, .rank = 2, .shape = .{ 4, 2, 1, 1, 1 } },
        .global = 0.25,
    };
    const v = try view(d, false);
    try std.testing.expectEqual(@as(u32, 4), v.n);
    try std.testing.expectEqual(@as(u32, 32), v.k);
    try std.testing.expectEqual(@as(u64, 4096), v.matrix.codes);
    try std.testing.expectEqual(@as(u64, 8192), v.matrix.scale);
    try std.testing.expectEqual(types.Tables.bf16, v.matrix.tables);
    try std.testing.expectEqual(@as(f32, 0.25), v.matrix.global);
    try std.testing.expectError(error.UnsupportedTables, view(d, true));
    var narrow = d;
    narrow.scale.shape = .{ 4, 1, 1, 1, 1 }; // K/16 of 1 does not cover K = 32
    try std.testing.expectError(error.UnsupportedTables, view(narrow, false));
}

test "a stack of experts is refused: a global scale is one a projection" {
    var codes: [2 * 8 * 16]u8 = @splat(0);
    const scales: [2 * 8 * 2]u8 = @splat(0x38);
    const g = [_]f32{ 1, 1 };
    const w: Tensor = .{ .dtype = .u8, .rank = 3, .shape = .{ 2, 8, 16, 1, 1 }, .bytes = &codes };
    const s: Tensor = .{ .dtype = .f8_e4m3, .rank = 3, .shape = .{ 2, 8, 2, 1, 1 }, .bytes = &scales };
    const gg: Tensor = .{ .dtype = .f32, .rank = 1, .shape = .{ 2, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&g) };
    try std.testing.expect(unfit(w, s, gg) != null);
}

test "uploadStack validates byte lengths before uploading any buffer" {
    const Counter = struct {
        puts: usize = 0,
        fn put(ctx: *anyopaque, t: Tensor) !types.Buf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.puts += 1;
            return .{ .ptr = self.puts * 0x1000, .len = t.bytes.len, .dtype = t.dtype, .rank = t.rank, .shape = t.shape };
        }
    };
    var cnt: Counter = .{};
    const u: types.Uploader = .{ .ctx = &cnt, .put = Counter.put };
    var codes: [2 * 4 * 16]u8 = @splat(0x21);
    var scales: [2 * 4 * 2 * 2]u8 = @splat(0);
    const g = [_]f32{ 0.5, 0.25 };
    const w_ok: Tensor = .{ .dtype = .u8, .rank = 3, .shape = .{ 2, 4, 16, 1, 1 }, .bytes = &codes };
    const s_ok: Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 2, 4, 2, 1, 1 }, .bytes = &scales };
    const w_short: Tensor = .{ .dtype = .u8, .rank = 3, .shape = .{ 2, 4, 16, 1, 1 }, .bytes = codes[0 .. codes.len - 1] };
    const s_short: Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 2, 4, 2, 1, 1 }, .bytes = scales[0 .. scales.len - 2] };
    try std.testing.expectError(error.UnexpectedTensor, uploadStack(u, w_short, s_ok, &g, false));
    try std.testing.expectError(error.UnexpectedTensor, uploadStack(u, w_ok, s_short, &g, false));
    try std.testing.expectEqual(@as(usize, 0), cnt.puts);
    const v = try uploadStack(u, w_ok, s_ok, &g, false);
    try std.testing.expectEqual(@as(usize, 3), cnt.puts);
    try std.testing.expectEqual(@as(u32, 4), v.n);
    try std.testing.expectEqual(@as(u32, 32), v.k);
    try std.testing.expect(v.matrix.globals != 0 and !v.matrix.split_globals and v.matrix.experts == 2);
}

test "every NVFP4 code and scale product has exact bf16 operands, including the software NaN-byte fallback" {
    const code = [16]u16{
        0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
        0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
    };
    for (0..256) |byte| {
        for (0..2) |h| {
            const index = if (h == 0) byte & 15 else byte >> 4;
            try std.testing.expectEqual(code[index], bf16.bits(@floatCast(e2m1(@intCast(index)))));
        }
    }
    for (0..16) |n| for (0..256) |scale| {
        const a = bf16.value(code[n]);
        const b = bf16.value(bf16.bits(@floatCast(fp8.e4m3(@intCast(scale)))));
        const exact = e2m1(@intCast(n)) * fp8.e4m3(@intCast(scale));
        try std.testing.expectEqual(bf16.bits(@floatCast(exact)), bf16.bits(a * b));
    };
}
