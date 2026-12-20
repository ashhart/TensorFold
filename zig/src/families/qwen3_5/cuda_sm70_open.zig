//! Refuse unqualified Volta (sm_70) modes before Qwen's paging checks or weight loading.
const std = @import("std");
const cuda = @import("cuda");
const native = @import("cuda_native.zig");
const modes = @import("cuda_sm70_modes.zig");

pub fn check(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, o: native.Options) !void {
    if (try ctx.capability() != 70) return;
    try modes.checkMath(70, try modes.optedIn());
    var now = modes.current(o.kv8, o.prompt_int8, o.rope_yarn != null);
    now.slide = o.slide;
    try modes.check(70, now);
    if (o.tp != 1 or o.rank != 0) return error.QwenSm70MultiGpuUnqualified;
    if (o.vision != null) return error.QwenSm70VisionUnqualified;
    if (o.precision == .full) return error.QwenSm70FullPrecisionUnqualified;
    if (o.mtp_drafts != null) return error.QwenSm70MtpUnqualified;
    if (!modes.admitsGeometry(try @import("cuda_geometry.zig").Geometry.read(gpa, io, dir)))
        return error.QwenSm70GeometryUnqualified;
    const drafter = o.drafter orelse return;
    const path = try std.fs.path.join(gpa, &.{ drafter, "config.json" });
    defer gpa.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch return error.QwenSm70DrafterConfigUnreadable;
    defer gpa.free(bytes);
    const doc = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.QwenSm70DrafterConfigUnreadable;
    defer doc.deinit();
    try modes.check(70, .{ .dspine = @import("core").dspine.declared(doc.value) });
    if (doc.value != .object or !doc.value.object.contains("dflash_config"))
        return error.Sm70ProductDrafter;
}
