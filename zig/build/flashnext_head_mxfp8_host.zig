//! TF_FLASHNEXT_HEAD_MXFP8's host contract as `test-flashnext-head-mxfp8-host`, without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, family: *std.Build.Module, all: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/cuda_head_mxfp8_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var imports = family.import_table.iterator();
    while (imports.next()) |e| root.addImport(e.key_ptr.*, e.value_ptr.*);
    const step = b.step("test-flashnext-head-mxfp8-host", "Flash Next MXFP8 lm_head contract: reader, admission, byte plan, re-code parity, start-up refusals");
    // only this file's tests: the imported files' own tests run in the family's suites
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"Flash Next MXFP8 head:"} })).step);
    all.dependOn(step);
}
