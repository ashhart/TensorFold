//! Qwen4 Metal projections written straight into columns of wider rows, so packed matrices skip per-row copies.
const std = @import("std");
const core = @import("core");

/// `G` is the engine's pointer; a void kernel type is one this build leaves out.
pub fn Columns(comptime G: type, comptime Bf16: type, comptime Q8: type, comptime Exl3: type, comptime View: type) type {
    return struct {
        fn raw(b: anytype) View {
            return .{ .buffer = b, .len = b.length() };
        }

        /// `w`'s product into columns `col..` of `out`'s rows when `project` would take the split kernel; else false.
        pub fn project(g: G, w: anytype, x: anytype, out: anytype, col: usize) !bool {
            var p = w.params;
            p.rows = @intCast(x.rows);
            // UTQ matrices hold placeholder weights, and loaded UTQ kernels take the plain ones too.
            if (w.isUtq() or g.utq != null) return false;
            if (x.rows > core.weight_only.max_rows or out.rows != x.rows) return false;
            if (Exl3 != void and w.exl3_halves != 0) return false;
            if (comptime Bf16 != void) if (g.bf16 != null and Bf16.canHandle(p, x.offset)) return false;
            if (comptime Q8 != void) if (g.q8 != null and p.format == .bf16) return false;
            const src: View = .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() };
            const dst: View = .{ .buffer = out.buffer, .offset = out.offset + col * 2, .len = (out.rows * out.width - col) * 2 };
            return g.projection.?.encodeColumns(try g.encoder(), p, src, raw(w.weight), raw(w.scales), raw(w.biases), dst, out.width);
        }
    };
}

test "Qwen4 Metal columns: UTQ matrices and engines never reach the split kernel" {
    const t = std.testing;
    const Buffer = struct {
        fn length(_: @This()) usize {
            return 0;
        }
    };
    const View = struct { buffer: Buffer, offset: usize = 0, len: usize };
    const Tensor = struct {
        buffer: Buffer = .{},
        offset: usize = 0,
        rows: usize = 2,
        width: usize = 128,
        fn bytes(x: @This()) !usize {
            return x.rows * x.width * 2;
        }
    };
    const Matrix = struct {
        params: core.weight_only.Params = .{ .rows = 1, .n = 64, .k = 128, .format = .bf16, .group = 64, .scale_kind = .bf16 },
        weight: Buffer = .{},
        scales: Buffer = .{},
        biases: Buffer = .{},
        exl3_halves: u8 = 0,
        packed_utq: bool = false,
        fn isUtq(w: @This()) bool {
            return w.packed_utq;
        }
    };
    const Projection = struct {
        encoded: usize = 0,
        fn encodeColumns(k: *@This(), _: void, _: core.weight_only.Params, _: View, _: View, _: View, _: View, _: View, _: usize) !bool {
            k.encoded += 1;
            return true;
        }
    };
    const Engine = struct {
        utq: ?u8 = null,
        projection: ?Projection = .{},
        fn encoder(_: *@This()) !void {}
    };
    const columns = Columns(*Engine, void, void, void, View);
    const out: Tensor = .{ .width = 192 };
    var g: Engine = .{};
    try t.expect(!try columns.project(&g, Matrix{ .packed_utq = true }, Tensor{}, out, 0));
    g.utq = 1;
    try t.expect(!try columns.project(&g, Matrix{}, Tensor{}, out, 0));
    try t.expectEqual(@as(usize, 0), g.projection.?.encoded);
    g.utq = null;
    try t.expect(try columns.project(&g, Matrix{}, Tensor{}, out, 64));
    try t.expectEqual(@as(usize, 1), g.projection.?.encoded);
}
