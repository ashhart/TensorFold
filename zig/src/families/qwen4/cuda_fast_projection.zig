//! Narrow automatic selection for the qualified Qwen4-35B-A3B checkpoint.
const std = @import("std");
const core = @import("core");
const dims = @import("moe_geometry.zig");

pub fn qualified(c: anytype, ctx: anytype) !bool {
    if (c.quant.mode != .fp8_block or c.layers != 40 or c.hidden != 2048 or c.vocab != 248320 or
        c.streams != 4 or c.lowrank != 256 or c.intermediate != dims.intermediate or
        c.experts != dims.experts or c.top_k != dims.top) return false;
    if (try ctx.capability() != 121) return false;
    var buf: [256]u8 = undefined;
    return std.mem.eql(u8, try ctx.name(&buf), "NVIDIA GB10");
}

/// FITQ 2.0 and UTQ checkpoints keep BF16 routers, readouts and hyper-connections, so unset selects their fast/exact-order kernels.
pub fn selected(c: anytype, override: ?bool) bool {
    return override orelse (c.quant.mode == .utq or c.quant.mode == .fitq2);
}

pub fn planFast(comptime Projection: type, c: anytype) !bool {
    const fast_override = try Projection.Kernels.fastOverride(@import("sys").environment.rawText("TF_QWEN4_FAST_PROJ"));
    return selected(c, fast_override);
}

pub fn loadKernels(comptime C: type, comptime Projection: type, b: anytype, out: anytype, image: []const u8) !void {
    const fast_override = try Projection.Kernels.fastOverride(@import("sys").environment.rawText("TF_QWEN4_FAST_PROJ"));
    out.projection_memory = b.projection orelse .{ .fast = selected(out.c, fast_override) };
    out.projection = try Projection.Kernels.loadWithOptions(b.driver, image, false, .{
        .fast = if (out.projection_memory.fast) true else fast_override,
        .fused_argmax = try core.weight_only.fusedArgmaxEnabled(),
    });
    if (out.projection.?.hasWide() and out.projection_memory.wide_x > 0)
        out.wide_x = try C.DeviceBuffer.alloc(b.driver, out.projection_memory.wide_x);
    if (out.projection.?.hasSplit() and out.projection_memory.split_sums > 0)
        out.split_sums = try C.DeviceBuffer.alloc(b.driver, out.projection_memory.split_sums);
    if (out.projection.?.fast_enabled) {
        out.pack_columns = try out.projection.?.optionalFunction("tf_qwen4_pack_columns");
        if (out.pack_columns) |f| if (try f.attribute(.max_threads_per_block) < 256) {
            out.pack_columns = null;
        };
    }
}

pub fn prepareAuto(g: anytype, reader: anytype) !void {
    const projection = &g.projection.?;
    if (projection.auto_bf16 != .pending or reader.stats.routed != .fp8_block128) return;
    const ctx = g.backend.context orelse return;
    if (!try qualified(g.c, ctx)) return;
    const ready = try projection.prepareBf16Decode();
    std.log.info("Qwen4 CUDA FAST_PROJ auto GB10 FP8 BF16 verify M=2..8 {s}", .{if (projection.verifyFastReady()) "enabled" else "scalar (fast image unavailable)"});
    std.log.info("Qwen4 CUDA FAST_PROJ auto GB10 FP8 BF16 verify M=9..16 {s}", .{if (projection.verifyM16Ready()) "enabled" else "scalar (fast image unavailable)"});
    std.log.info("Qwen4 CUDA FAST_PROJ auto GB10 FP8 BF16 M=1 {s}", .{if (ready) "enabled" else "scalar (fast image unavailable)"});
}

pub fn projectArgmax(comptime C: type, comptime Projection: type, g: anytype, scratch: anytype, w: anytype, x: anytype, out_buffer: C.DeviceBuffer, out_offset: usize) !void {
    var p = w.params;
    p.rows = @intCast(x.rows);
    if (x.width != w.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
    const xv: Projection.View = .{ .buffer = &x.buffer, .offset = x.offset, .len = try x.bytes() };
    const wv: Projection.View = .{ .buffer = &w.weight, .len = w.weight.len };
    const rx: core.weight_only.Range = .{ .address = try std.math.add(usize, @intCast(x.buffer.ptr), x.offset), .len = xv.len };
    const rw: core.weight_only.Range = .{ .address = @intCast(w.weight.ptr), .len = wv.len };
    const plan = try core.weight_only.argmaxPlan(p, rx, rw);
    const mark = scratch.used;
    defer scratch.rewind(mark) catch unreachable;
    const parts = try scratch.take(1, plan.parts_u32_cuda, .i32);
    const out_bytes = try std.math.mul(usize, x.rows, 4);
    const ob = out_buffer;
    const ov: Projection.View = .{ .buffer = &ob, .offset = out_offset, .len = out_bytes };
    const pv: Projection.View = .{ .buffer = &parts.buffer, .offset = parts.offset, .len = try parts.bytes() };
    try g.projection.?.encodeArgmax(g.backend.stream, p, xv, wv, pv, ov);
}

test "Qwen4 fast projection: unset selects UTQ and FITQ 2.0 and an explicit value always wins" {
    const Fake = struct { quant: struct { mode: @FieldType(@FieldType(@import("config.zig").Config, "quant"), "mode") } };
    const t = std.testing;
    for (std.enums.values(@FieldType(@FieldType(Fake, "quant"), "mode"))) |mode| {
        const c: Fake = .{ .quant = .{ .mode = mode } };
        try t.expectEqual(mode == .utq or mode == .fitq2, selected(&c, null));
        try t.expect(!selected(&c, false));
        try t.expect(selected(&c, true));
    }
}
