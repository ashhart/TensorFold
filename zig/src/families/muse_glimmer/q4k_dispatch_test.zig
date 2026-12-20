//! Q4_K dispatch against a recording encoder, and the shader source held to the oracle's order and launch shape.
const std = @import("std");
const mtl = @import("metal");
const q4k = @import("q4k.zig");
const qk = @import("q4k_kernels.zig");
const Ref = @import("store.zig").Ref;
const source = @embedFile("mg_q4k_metal");
const common = @embedFile("mg_common_h");
const lists = @embedFile("metal_source_lists_text");

const t = std.testing;

fn kernels() !qk.Kernels {
    return qk.Kernels.init(.{}, .{});
}

fn buf(id: u32, len: usize) Ref {
    return .{ .buf = .{ .id = id, .len = len } };
}

fn weight(k: *const qk.Kernels, id: u32, len: usize) Ref {
    return .{ .buf = .{ .id = id, .len = len }, .q4k = k };
}

fn expectProject(calls: []const mtl.Call, sym: []const u8, x: u32, w: u32, y: u32, a: q4k.Args) !void {
    try t.expectEqualStrings(sym, calls[0].pipeline);
    for ([_]u32{ x, w, y }, 0..) |id, slot| {
        try t.expectEqual(id, calls[1 + slot].buffer.id);
        try t.expectEqual(slot, calls[1 + slot].buffer.slot);
    }
    try t.expectEqual(@as(usize, 3), calls[4].value.slot);
    try t.expectEqualSlices(u8, std.mem.asBytes(&a), calls[4].value.bytes[0..calls[4].value.len]);
    try t.expectEqual(@as(usize, (a.N + 3) / 4), calls[5].dispatch.groups.width);
    try t.expectEqual(@as(usize, 1), calls[5].dispatch.groups.height);
    try t.expectEqual(@as(usize, 128), calls[5].dispatch.threads.width);
}

test "q4k dispatch: a projection binds x, W, y and its arguments and launches one simdgroup per output" {
    var log: std.ArrayList(mtl.Call) = .empty;
    defer log.deinit(t.allocator);
    var k = try kernels();
    defer k.deinit();
    const e: mtl.ComputeEncoder = .{ .calls = &log };
    for ([_]struct { rows: u32, sym: []const u8 }{ .{ .rows = 1, .sym = "mg_q4k_gemv_bf16_r1" }, .{ .rows = 3, .sym = "mg_q4k_gemv_bf16_r4" }, .{ .rows = 9, .sym = "mg_q4k_gemv_bf16_r8" } }) |c| {
        log.clearRetainingCapacity();
        const a: q4k.Args = .{ .K = 512, .N = 10, .rows = c.rows, .x_stride = 512, .y_stride = 10 };
        k.project(e, buf(1, c.rows * 1024), weight(&k, 2, 10 * 288), buf(3, c.rows * 20), a);
        try t.expectEqual(@as(usize, 6), log.items.len);
        try expectProject(log.items, c.sym, 1, 2, 3, a);
    }
}

test "q4k dispatch: a BF16 or foreign weight and an out-of-buffer launch are refused, a sound one is not" {
    var k = try kernels();
    defer k.deinit();
    var other = try kernels();
    defer other.deinit();
    const a: q4k.Args = .{ .K = 256, .N = 4, .rows = 2, .x_stride = 256, .y_stride = 4 };
    try t.expect(k.refusal(buf(1, 1024), weight(&k, 2, 4 * 144), buf(3, 16), a) == null);
    try t.expect(k.refusal(buf(1, 1024), buf(2, 4 * 144), buf(3, 16), a) != null);
    try t.expect(k.refusal(buf(1, 1024), weight(&other, 2, 4 * 144), buf(3, 16), a) != null);
    try t.expectEqualStrings("Q4kExtent", k.refusal(buf(1, 1024), weight(&k, 2, 4 * 144), buf(3, 15), a).?);
    try t.expectEqualStrings("Q4kExtent", k.refusal(buf(1, 1022), weight(&k, 2, 4 * 144), buf(3, 16), a).?);
    var off = buf(1, 1026);
    off.off = 4;
    try t.expectEqualStrings("Q4kExtent", k.refusal(off, weight(&k, 2, 4 * 144), buf(3, 16), a).?);
}

test "q4k dispatch: qkvg is four independent projections with no barrier between them" {
    var log: std.ArrayList(mtl.Call) = .empty;
    defer log.deinit(t.allocator);
    var k = try kernels();
    defer k.deinit();
    const e: mtl.ComputeEncoder = .{ .calls = &log };
    k.qkvg(e, buf(1, 2 * 512), weight(&k, 2, 256 * 288), weight(&k, 3, 128 * 288), weight(&k, 4, 128 * 288), weight(&k, 5, 256 * 288), buf(6, 512), buf(7, 256), buf(8, 256), buf(9, 512), .{ .K = 512, .Q = 256, .KV = 128, .rows = 1 });
    try t.expectEqual(@as(usize, 24), log.items.len);
    const n = [_]u32{ 256, 128, 128, 256 };
    for (0..4) |i| try expectProject(log.items[i * 6 ..], "mg_q4k_gemv_bf16_r1", 1, @intCast(2 + i), @intCast(6 + i), .{ .K = 512, .N = n[i], .rows = 1, .x_stride = 512, .y_stride = n[i] });
}

const Base = struct {
    seen: ?struct { gate: u32, up: u32, act: u32, n: u32 } = null,
    pub fn swiglu(b: *Base, _: mtl.ComputeEncoder, gate: Ref, up: Ref, act: Ref, n: u32) void {
        b.seen = .{ .gate = gate.buf.id, .up = up.buf.id, .act = act.buf.id, .n = n };
    }
};

test "q4k dispatch: gate and up land in BF16 scratch, then a barrier, then the shared SwiGLU over rows*N" {
    var log: std.ArrayList(mtl.Call) = .empty;
    defer log.deinit(t.allocator);
    var k = try kernels();
    defer k.deinit();
    for ([_]mtl.DispatchType{ .concurrent, .serial }) |kind| {
        log.clearRetainingCapacity();
        var base: Base = .{};
        const a: q4k.Args = .{ .K = 256, .N = 512, .rows = 2, .x_stride = 256, .y_stride = 512 };
        k.gateUpSwiglu(&base, .{ .calls = &log, .kind = kind }, buf(1, 1024), weight(&k, 2, 512 * 144), weight(&k, 3, 512 * 144), buf(4, 2048), buf(5, 2048), buf(6, 2048), a);
        try expectProject(log.items, "mg_q4k_gemv_bf16_r4", 1, 2, 5, a);
        try expectProject(log.items[6..], "mg_q4k_gemv_bf16_r4", 1, 3, 6, a);
        try t.expectEqual(@as(usize, if (kind == .concurrent) 13 else 12), log.items.len);
        if (kind == .concurrent) try t.expect(log.items[12] == .barrier);
        try t.expectEqual(@as(u32, 1024), base.seen.?.n);
        try t.expectEqual(@as(u32, 4), base.seen.?.act);
    }
}

test "q4k dispatch: a pipeline that cannot hold 128 threads is refused at load" {
    mtl.Pipeline.limit = 64;
    defer mtl.Pipeline.limit = 1024;
    try t.expectError(error.Q4kThreadgroupTooSmall, kernels());
}

fn after(text: []const u8, from: usize, needle: []const u8) !usize {
    return std.mem.indexOfPos(u8, text, from, needle) orelse error.MissingAnchor;
}

test "q4k shader: exact-order pragmas, launch shape, symbols and the oracle's butterfly are in the source" {
    _ = try after(source, 0, "#pragma clang fp contract(off)");
    _ = try after(source, 0, "#pragma clang fp reassociate(off)");
    _ = try after(source, 0, std.fmt.comptimePrint("max_total_threads_per_threadgroup({d})", .{q4k.threads}));
    _ = try after(source, 0, std.fmt.comptimePrint("tg * {d}u + sg", .{q4k.outputs_per_group}));
    _ = try after(source, 0, "const float w = dl * float(q) - ml;");
    _ = try after(source, 0, "acc[r] = acc[r] + w * xv;");
    var at: usize = 0;
    inline for (q4k.butterfly) |off| at = try after(source, at, std.fmt.comptimePrint("v = v + simd_shuffle_xor(v, ushort({d}));", .{off}));
    at = 0;
    inline for (q4k.symbols, q4k.row_blocks) |sym, rb| {
        at = try after(source, at, std.fmt.comptimePrint("[[host_name(\"{s}\")]] kernel void mg_q4k_gemv<bfloat, {d}>", .{ sym, rb }));
    }
    for ([_][]const u8{ "fma(", "simd_sum", "dot(", "fast::", "precise::" }) |banned| try t.expect(std.mem.indexOf(u8, source, banned) == null);
    _ = try after(common, 0, "struct DenseArgs {\n  uint K;\n  uint N;\n  uint rows;\n  uint x_stride;\n  uint y_stride;\n};");
    try t.expectEqual(@as(usize, 20), @sizeOf(q4k.Args));
    const glimmer = try after(lists, 0, "pub const muse_glimmer_kernels = [_][]const u8{");
    try t.expect(try after(lists, glimmer, "    \"mg_q4k.metal\",\n") < try after(lists, glimmer, "};"));
}

test "q4k hooks: dense, qkvg and gateUpSwiglu hand a Q4_K weight to these kernels before any BF16 dispatch" {
    const src = @embedFile("kernels.zig");
    const hooks = [_][2][]const u8{
        .{ "pub fn dense(k: *const Kernels, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, f32_out: bool, a: DenseArgs) void {\n", "if (w.q4k) |q| return q.dense(e, x, w, y, f32_out, a);\n" },
        .{ "pub fn qkvg(", "if (wq.q4k) |q| return q.qkvg(e, x, wq, wk, wv, wg, yq, yk, yv, yg, a);\n" },
        .{ "pub fn gateUpSwiglu(", "if (w_gate.q4k) |q| return q.gateUpSwiglu(k, e, x, w_gate, w_up, act, fallback_gate, fallback_up, a);\n" },
    };
    for (hooks) |h| {
        const at = try after(src, 0, h[0]);
        const body = try after(src, at, ") void {\n") + ") void {\n".len;
        try t.expectEqualStrings(h[1], std.mem.trimStart(u8, src[body..][0 .. std.mem.indexOfScalarPos(u8, src, body, '\n').? + 1 - body], " "));
    }
    try t.expectEqual(@as(usize, 3), std.mem.count(u8, src, ".q4k) |q| return q."));
}

test "q4k dispatch: the dense hook forwards the BF16 path's arguments unchanged" {
    var log: std.ArrayList(mtl.Call) = .empty;
    defer log.deinit(t.allocator);
    var k = try kernels();
    defer k.deinit();
    const Dense = extern struct { K: u32, N: u32, rows: u32, x_stride: u32, y_stride: u32 };
    const a: Dense = .{ .K = 256, .N = 6, .rows = 2, .x_stride = 300, .y_stride = 7 };
    k.dense(.{ .calls = &log }, buf(1, 1200), weight(&k, 2, 6 * 144), buf(3, 28), false, a);
    try expectProject(log.items, "mg_q4k_gemv_bf16_r4", 1, 2, 3, .{ .K = 256, .N = 6, .rows = 2, .x_stride = 300, .y_stride = 7 });
}

test "q4k v2: dispatch accepts even activation offsets and refuses odd inputs or outputs before encoding" {
    var k = try kernels();
    defer k.deinit();
    const args: q4k.Args = .{ .K = 256, .N = 8, .rows = 1, .x_stride = 256, .y_stride = 8 };
    const w = weight(&k, 2, 8 * 144);
    for ([_]usize{ 0, 2 }) |offset| {
        var x = buf(1, 1024);
        var y = buf(3, 64);
        x.off = offset;
        y.off = offset;
        try t.expect(k.refusal(x, w, y, args) == null);
    }
    var x = buf(1, 1024);
    var y = buf(3, 64);
    x.off = 1;
    try t.expect(k.refusal(x, w, y, args) != null);
    x.off = 0;
    y.off = 1;
    try t.expect(k.refusal(x, w, y, args) != null);
}

test "q4k parity: the live fixture weight belongs to the dispatching kernels" {
    var k = try kernels();
    defer k.deinit();
    var other = try kernels();
    defer other.deinit();
    const a: q4k.Args = .{ .K = 512, .N = 10, .rows = 3, .x_stride = 512, .y_stride = 10 };
    const w = @import("q4k_parity.zig").weight(&k, .{ .id = 2, .len = 10 * 288 });
    try t.expect(w.q4k == &k);
    try t.expect(k.refusal(buf(1, 3 * 1024), w, buf(3, 3 * 20), a) == null);
    try t.expect(other.refusal(buf(1, 3 * 1024), w, buf(3, 3 * 20), a) != null);
}
