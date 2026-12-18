//! TF_DSV41_FLOAT_LINEAR: a projection a pack keeps as a float matrix alone, planned and run as that matrix.

const std = @import("std");
const block = @import("block.zig");
const knobs = @import("serve_knobs.zig");
const Config = @import("config.zig").Config;
const Emitter = block.Emitter;

/// The width table's names, under a block, of the projections `names.plainOf` covers.
pub const projections = [_][]const u8{ "wq_a", "comp_wkv", "comp_wgate", "ix_wk", "ix_wq_b" };

pub fn isEngramWkv(w: []const u8) bool {
    return std.mem.endsWith(u8, w, ".engram.wkv");
}

pub fn engramFp8Bytes(rows: usize, cols: usize) usize {
    return std.mem.alignForward(usize, rows * cols, 256) + rows * @sizeOf(f32);
}

/// plain_fp64.BK: the K step `_plain` accumulates in, ascending, whatever the row count.
const plain_bk: i64 = 256;

/// A float projection: `_plain`'s fp64 sums, rounded to fp32 then bf16 in the launch, into `p.y` from column `p.col`.
pub fn plain(e: *Emitter, p: Emitter.Proj) !void {
    const k: i64 = @intCast(p.k);
    const n: i64 = @intCast(p.n);
    const y = p.y.t;
    if (y.dt != .bf16 or y.shape.len != 2 or p.x.t.shape.len != 2) return error.Unsupported;
    // `_plain` has no output stride of its own: it stores at OUT + row * N + output, so N is `y`'s row stride
    const stride = y.stride[0];
    const out = try e.view(y.role, .bf16, &.{ e.n, n }, &.{ stride, 1 }, y.offset + 2 * @as(i64, @intCast(p.col)));
    if (e.o.engram_wkv_fp8 and isEngramWkv(p.w) and p.x.t.dt == .bf16 and (p.k & 31) == 0) {
        const packed_bytes: i64 = @intCast(engramFp8Bytes(p.n, p.k));
        const scratch: @import("block_calls.zig").Arg = if (e.n > 16)
            try e.buf("L.engram.x8", .{}, .u8, &.{@intCast(engramFp8Bytes(@intCast(e.n), p.k))})
        else
            .none;
        try e.ext("tf_dsv41_engram_fp8_v1.gemm", &.{
            p.x,
            try e.weight("{s}.plain", .{p.w}, .u8, &.{packed_bytes}),
            out,
            scratch,
            .{ .i = e.n },
            .{ .i = n },
            .{ .i = k },
            .{ .i = p.x.t.stride[0] },
            .{ .i = stride },
        });
        return;
    }
    try e.triton("_plain", .{ e.n, n, 1 }, &.{
        .{ .name = "X", .arg = p.x },                                                 .{ .name = "x_rs", .arg = .{ .i = p.x.t.stride[0] } },
        .{ .name = "W", .arg = try e.weight("{s}.plain", .{p.w}, .f32, &.{ n, k }) }, .{ .name = "w_rs", .arg = .{ .i = k } },
        .{ .name = "OUT", .arg = out },                                               .{ .name = "K", .arg = .{ .i = k } },
        .{ .name = "N", .arg = .{ .i = stride } },                                    .{ .name = "BK", .arg = .{ .i = plain_bk } },
        .{ .name = "PDL", .arg = .{ .b = false } },                                   .{ .name = "BF16", .arg = .{ .b = true } },
    });
}

/// `w` with every projection a backbone block may keep float at width 0, which `block.Widths.plain` reads.
pub fn floatWidths(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths) !block.Widths {
    var out: block.Widths = .{ .dense = try w.dense.clone(a), .experts = w.experts, .gm = w.gm };
    var nb: [64]u8 = undefined;
    for (0..cfg.layers) |L| for (projections) |proj| {
        if (out.dense.getPtr(try std.fmt.bufPrint(&nb, "L{d}.attn.{s}", .{ L, proj }))) |k2| k2.* = 0;
    };
    return out;
}

/// `aot-needs`: the width tables its programs are enumerated over, the second the setting's float projections.
pub fn tables(a: std.mem.Allocator, cfg: *const Config, w: *const block.Widths, get: knobs.Get, log: *std.Io.Writer) ![]const block.Widths {
    if (!try knobs.floatLinear(get)) return a.dupe(block.Widths, &.{w.*});
    try log.print("aot-needs: TF_DSV41_FLOAT_LINEAR, a second pass with every projection a pack may keep float\n", .{});
    try log.flush();
    return a.dupe(block.Widths, &.{ w.*, try floatWidths(a, cfg, w) });
}

test "the float width table takes a backbone block's five projections to width 0, and nothing else" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    var nb: [64]u8 = undefined;
    for (projections) |proj| {
        try w.dense.put(a, try std.fmt.allocPrint(a, "L2.attn.{s}", .{proj}), 10);
        try w.dense.put(a, try std.fmt.allocPrint(a, "L{d}.attn.{s}", .{ cfg.layers, proj }), 10);
    }
    try w.dense.put(a, "L2.attn.wkv", 10);
    const f = try floatWidths(a, &cfg, &w);
    for (projections) |proj| {
        try std.testing.expect(f.plain(try std.fmt.bufPrint(&nb, "L2.attn.{s}", .{proj})));
        try std.testing.expect(!f.plain(try std.fmt.bufPrint(&nb, "L{d}.attn.{s}", .{ cfg.layers, proj })));
        try std.testing.expect(!w.plain(try std.fmt.bufPrint(&nb, "L2.attn.{s}", .{proj})));
    }
    try std.testing.expect(!f.plain("L2.attn.wkv") and !f.plain("L2.attn.wq_b"));
}

test "aot-needs enumerates the float width table only when TF_DSV41_FLOAT_LINEAR is set" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    try w.dense.put(a, "L2.attn.wq_a", 10);
    var log: std.Io.Writer.Allocating = .init(a);
    const Env = struct {
        var value: ?[]const u8 = null;
        fn get(name: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, name, "TF_DSV41_FLOAT_LINEAR")) value else null;
        }
    };
    for ([_]?[]const u8{ null, "0", "1" }, [_]usize{ 1, 1, 2 }) |value, count| {
        Env.value = value;
        const ts = try tables(a, &cfg, &w, &Env.get, &log.writer);
        try std.testing.expectEqual(count, ts.len);
        try std.testing.expect(!ts[0].plain("L2.attn.wq_a"));
        if (count == 2) try std.testing.expect(ts[1].plain("L2.attn.wq_a"));
    }
}

test "engram_wkv_fp8 emits native FP8 decode and prefill calls while keeping default and attn on _plain" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var w: block.Widths = .{};
    try w.dense.put(a, "L1.engram.wkv", 0);
    try w.dense.put(a, "L2.attn.comp_wgate", 0);

    var e_dec: Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .engram_wkv_fp8 = true }, .n = 4, .start = 0 };
    const x_dec = try e_dec.buf("L.engram.rows", .{}, .bf16, &.{ 4, 6144 });
    const y_dec = try e_dec.buf("L.engram.kv", .{}, .bf16, &.{ 4, 12800 });
    try plain(&e_dec, .{ .w = "L1.engram.wkv", .x = x_dec, .y = y_dec, .k = 6144, .n = 12800 });
    const x_att = try e_dec.buf("L.xn", .{}, .bf16, &.{ 4, 5120 });
    const y_att = try e_dec.buf("L.comp", .{}, .bf16, &.{ 4, 512 });
    try plain(&e_dec, .{ .w = "L2.attn.comp_wgate", .x = x_att, .y = y_att, .k = 5120, .n = 512 });
    try std.testing.expectEqual(@as(usize, 2), e_dec.out.items.len);
    try std.testing.expectEqualStrings("tf_dsv41_engram_fp8_v1.gemm", e_dec.out.items[0].name);
    try std.testing.expectEqual(@as(i64, @intCast(engramFp8Bytes(12800, 6144))), e_dec.out.items[0].args[1].arg.t.shape[0]);
    try std.testing.expect(e_dec.out.items[0].args[3].arg == .none);
    try std.testing.expectEqualStrings("_plain", e_dec.out.items[1].name);

    var e_pf: Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .engram_wkv_fp8 = true }, .n = 64, .start = 0 };
    const x_pf = try e_pf.buf("L.engram.rows", .{}, .bf16, &.{ 64, 6144 });
    const y_pf = try e_pf.buf("L.engram.kv", .{}, .bf16, &.{ 64, 12800 });
    try plain(&e_pf, .{ .w = "L1.engram.wkv", .x = x_pf, .y = y_pf, .k = 6144, .n = 12800 });
    try std.testing.expectEqualStrings("tf_dsv41_engram_fp8_v1.gemm", e_pf.out.items[0].name);
    try std.testing.expect(e_pf.out.items[0].args[3].arg == .t);
    try std.testing.expectEqual(@as(i64, @intCast(engramFp8Bytes(64, 6144))), e_pf.out.items[0].args[3].arg.t.shape[0]);

    var e_off: Emitter = .{ .a = a, .cfg = &cfg, .w = &w, .o = .{ .engram_wkv_fp8 = false }, .n = 4, .start = 0 };
    try plain(&e_off, .{ .w = "L1.engram.wkv", .x = x_dec, .y = y_dec, .k = 6144, .n = 12800 });
    try std.testing.expectEqualStrings("_plain", e_off.out.items[0].name);
}
