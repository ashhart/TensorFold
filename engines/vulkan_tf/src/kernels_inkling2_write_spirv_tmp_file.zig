//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const Builder = module_owner.Builder;
const spirv_val_c_io = module_owner.spirv_val_c_io;
pub fn writeSpirvTmpFile(path: [*:0]const u8, words: []const u32) !void {
    const fp = spirv_val_c_io.fopen(path, "wb") orelse return error.TempFileOpenFailed;
    const raw = std.mem.sliceAsBytes(words);
    const written = spirv_val_c_io.fwrite(raw.ptr, 1, raw.len, fp);
    _ = spirv_val_c_io.fclose(fp);
    if (written != raw.len) return error.TempFileWriteFailed;
}

pub fn spirvValSupportsCoopMatKhr(a: std.mem.Allocator, tool: []const u8) !bool {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    _ = b.typeCoopMat(b.typeF16(), spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const probe_words = try b.finish();
    defer a.free(probe_words);
    const probe_path = "/tmp/vktf_ink2_coop_probe.spv";
    try writeSpirvTmpFile(probe_path, probe_words);
    defer _ = spirv_val_c_io.remove(probe_path);
    const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env vulkan1.2 --scalar-block-layout {s} >/dev/null 2>&1", .{ tool, probe_path }, 0);
    defer a.free(cmd);
    return spirv_val_c_io.system(cmd.ptr) == 0;
}

pub fn validateWithKhronosSpirvVal(a: std.mem.Allocator, tool: []const u8, name: []const u8, words: []const u32) !void {
    const spv_path = try std.fmt.allocPrintSentinel(a, "/tmp/vktf_ink2_{s}.spv", .{name}, 0);
    defer {
        _ = spirv_val_c_io.remove(spv_path.ptr);
        a.free(spv_path);
    }
    try writeSpirvTmpFile(spv_path.ptr, words);
    const envs = [_][]const u8{ "vulkan1.2", "vulkan1.3" };
    for (envs) |env| {
        const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env {s} --scalar-block-layout {s}", .{ tool, env, spv_path }, 0);
        defer a.free(cmd);
        const rc = spirv_val_c_io.system(cmd.ptr);
        if (rc != 0) return error.SpirvValFailed;
    }
}
