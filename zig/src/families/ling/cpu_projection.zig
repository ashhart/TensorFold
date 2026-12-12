//! Resolve the optional arithmetic once before a GGUF is opened; projection calls only use the chosen entry.
const std = @import("std");
const rows = @import("cpu_rows.zig");
const avx2 = @import("cpu_rows_avx2.zig");
const sys = @import("sys");
pub const Range = *const fn (rows.Tensor, []const f32, []f32, usize, usize, usize, bool, usize, usize) void;
pub const Project = *const fn (rows.Tensor, []const f32, []f32, usize, usize, usize, bool, usize) anyerror!void;
pub const Selection = struct {
    mode: avx2.Mode = .off,
    range: Range = rows.projectRange,
    project: Project = rows.projectOn,
    pub fn label(s: Selection) []const u8 {
        return if (s.mode == .on) "approximate TF_LING_AVX2 (F32 rows)" else "exact portable";
    }
};
pub const Hooks = struct {
    context: *anyopaque,
    read: *const fn (*anyopaque) anyerror!bool,
    probe: *const fn (*anyopaque) bool,
    describe: *const fn (*anyopaque, avx2.Mode) void,
};
pub fn setupWith(h: Hooks) !Selection {
    const asked = try h.read(h.context);
    if (!asked) return .{};
    const mode = avx2.modeOf(true, h.probe(h.context));
    h.describe(h.context, mode);
    if (mode != .on) return .{ .mode = mode };
    return .{ .mode = .on, .range = avx2.projectRange, .project = projectAvx2 };
}
fn read(_: *anyopaque) !bool {
    return sys.environment.read(bool, "TF_LING_AVX2", false);
}
fn probe(_: *anyopaque) bool {
    return avx2.hostAvx2();
}
fn describe(_: *anyopaque, mode: avx2.Mode) void {
    if (mode == .on) std.log.info("Ling CPU: TF_LING_AVX2 selects reordered, approximate FMA row dots", .{}) else std.log.warn("TF_LING_AVX2=1 needs x86_64 Linux with OS YMM state, AVX2 and FMA; keeping portable rows", .{});
}
pub fn setup() !Selection {
    var context: u8 = 0;
    return setupWith(.{ .context = &context, .read = read, .probe = probe, .describe = describe });
}
fn projectAvx2(t: rows.Tensor, x: []const f32, y: []f32, count: usize, width: usize, outputs: usize, rounded: bool, threads: usize) !void {
    if (threads == 0 or threads > 8) return error.CpuThreadCount;
    try rows.check(t, &.{ outputs, width });
    if (count == 0 or width == 0 or outputs == 0 or x.len != try std.math.mul(usize, count, width) or
        y.len != try std.math.mul(usize, count, outputs)) return error.CpuRowShape;
    const n = @min(threads, outputs);
    var workers: [7]std.Thread = undefined;
    var made: usize = 0;
    defer for (workers[0..made]) |w| w.join();
    for (0..n - 1) |i| {
        workers[made] = try std.Thread.spawn(.{}, avx2.projectRange, .{ t, x, y, count, width, outputs, rounded, i * outputs / n, (i + 1) * outputs / n });
        made += 1;
    }
    avx2.projectRange(t, x, y, count, width, outputs, rounded, (n - 1) * outputs / n, outputs);
}
