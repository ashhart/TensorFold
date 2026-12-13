//! Qwen4 Metal projections written straight into columns of wider rows, so packed matrices skip per-row copies.
const core = @import("core");

fn raw(comptime View: type, b: anytype) View {
    return .{ .buffer = b, .len = b.length() };
}

/// `w`'s product into columns `col..` of `out`'s rows when `project` would take the split kernel; else false.
pub fn project(comptime Bf16: type, comptime Q8: type, comptime Exl3: type, comptime View: type, g: anytype, w: anytype, x: anytype, out: anytype, col: usize) !bool {
    var p = w.params;
    p.rows = @intCast(x.rows);
    if (x.rows > core.weight_only.max_rows or out.rows != x.rows) return false;
    if (Exl3 != void and w.exl3_halves != 0) return false;
    if (comptime Bf16 != void) if (g.bf16 != null and Bf16.canHandle(p, x.offset)) return false;
    if (comptime Q8 != void) if (g.q8 != null and p.format == .bf16) return false;
    const src: View = .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() };
    const dst: View = .{ .buffer = out.buffer, .offset = out.offset + col * 2, .len = (out.rows * out.width - col) * 2 };
    return g.projection.?.encodeColumns(try g.encoder(), p, src, raw(View, w.weight), raw(View, w.scales), raw(View, w.biases), dst, out.width);
}
