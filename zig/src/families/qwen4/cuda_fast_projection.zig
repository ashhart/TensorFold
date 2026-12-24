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

pub fn loadKernels(comptime C: type, comptime Projection: type, b: anytype, out: anytype, image: []const u8) !void {
    const fast_override = try Projection.Kernels.fastOverride(@import("sys").environment.rawText("TF_QWEN4_FAST_PROJ"));
    out.projection_memory = b.projection orelse .{ .fast = fast_override orelse false };
    out.projection = try Projection.Kernels.loadWithOptions(b.driver, image, false, .{
        .fast = if (out.projection_memory.fast) true else fast_override,
        .fused_argmax = try core.weight_only.fusedArgmaxEnabled(),
        .tc_prefill = try core.weight_only.tcPrefillEnabled(),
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

pub fn projectRows(g: anytype, w: anytype, default_rows: usize) usize {
    if (g.projection) |*proj| {
        if (proj.hasTcPrefill() and w.params.format == .bf16 and @mod(w.params.k, 32) == 0 and w.exl3_halves == 0 and !w.isFitq()) return core.weight_only.tc_max_rows;
    }
    return default_rows;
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

test "projectRows keeps default slice unless TC prefill is enabled on aligned BF16" {
    const Proj = struct {
        tc: bool,
        pub fn hasTcPrefill(self: *const @This()) bool {
            return self.tc;
        }
    };
    const G = struct { projection: ?Proj };
    const W = struct {
        params: core.weight_only.Params,
        exl3_halves: usize = 0,
        fitq: bool = false,
        pub fn isFitq(self: @This()) bool {
            return self.fitq;
        }
    };
    const bf16_ok: W = .{ .params = .{ .rows = 128, .n = 4096, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 } };
    const default_rows: usize = 128;
    try std.testing.expectEqual(default_rows, projectRows(G{ .projection = null }, bf16_ok, default_rows));
    try std.testing.expectEqual(default_rows, projectRows(G{ .projection = .{ .tc = false } }, bf16_ok, default_rows));
    try std.testing.expectEqual(core.weight_only.tc_max_rows, projectRows(G{ .projection = .{ .tc = true } }, bf16_ok, default_rows));
    var bad_k = bf16_ok;
    bad_k.params.k = 2064;
    try std.testing.expectEqual(default_rows, projectRows(G{ .projection = .{ .tc = true } }, bad_k, default_rows));
    var bad_fmt = bf16_ok;
    bad_fmt.params.format = .mlx8;
    try std.testing.expectEqual(default_rows, projectRows(G{ .projection = .{ .tc = true } }, bad_fmt, default_rows));
    var bad_fitq = bf16_ok;
    bad_fitq.fitq = true;
    try std.testing.expectEqual(default_rows, projectRows(G{ .projection = .{ .tc = true } }, bad_fitq, default_rows));
}
