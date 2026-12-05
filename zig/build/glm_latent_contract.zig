//! The retained MLA predecessor is a contract image; it is never embedded in the native engine.
const std = @import("std");

pub fn image(b: *std.Build, runner: *std.Build.Step.Compile, install: *std.Build.Step, prebuilt: ?[]const u8, nvcc: ?[]const u8, version: ?std.Build.LazyPath, sms: []const u8) void {
    const file = if (prebuilt) |dir|
        b.graph.cwdRelativePath(b.pathJoin(&.{ dir, "contract_glm6251.fatbin" }))
    else if (nvcc) |tool|
        @import("cuda_fatbin.zig").fatbin(b, tool, version.?, .{ .name = "contract_glm6251", .flags = &.{"-O3"}, .min_sm = 80 }, sms)
    else
        null;
    runner.root_module.addAnonymousImport("fatbin_contract_glm6251", .{
        .root_source_file = file orelse b.addWriteFiles().add("contract_glm6251.fatbin", ""),
    });
    if (file) |path| install.dependOn(&b.addInstallFile(path, "fatbin/contract_glm6251.fatbin").step);
}

pub fn inert(b: *std.Build, m: *std.Build.Module) void {
    m.addAnonymousImport("fatbin_contract_glm6251", .{
        .root_source_file = b.addWriteFiles().add("contract_glm6251.fatbin", "contract_glm6251"),
    });
}
