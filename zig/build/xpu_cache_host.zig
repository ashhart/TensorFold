//! Actual Runner allocation and snapshot lifecycle without a GPU.
const std = @import("std");
pub fn tests(b: *std.Build, parent: *std.Build.Step, owner: *std.Build.Module) void {
    // Linux x86_64 only: the fixtures load a fake Level Zero table from libc.so.6 via std.DynLib.
    const host = b.graph.host.result;
    if (host.os.tag != .linux or host.cpu.arch != .x86_64) return;
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_cache_isolation_test.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    var imports = owner.import_table.iterator();
    while (imports.next()) |entry| root.addImport(entry.key_ptr.*, entry.value_ptr.*);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"XPU cache isolation:"} }));
    run.setCwd(b.path("."));
    run.has_side_effects = true;
    const step = b.step("test-xpu-cache-isolation-host", "Current-main constructor bytes and real snapshot lifecycle, with FAST absent or zero");
    step.dependOn(&run.step);
    parent.dependOn(step);
    const lifetime = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/xpu_cache_fast_test.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    var lifetime_imports = owner.import_table.iterator();
    while (lifetime_imports.next()) |entry| lifetime.addImport(entry.key_ptr.*, entry.value_ptr.*);
    const checks = b.addRunArtifact(b.addTest(.{ .root_module = lifetime, .filters = &.{"XPU cache fast:"} }));
    checks.setCwd(b.path("."));
    checks.has_side_effects = true;
    const fast = b.step("test-xpu-cache-fast-lifetime-host", "Fast-only registration, staging, failure cleanup and concurrent runner lifetimes");
    fast.dependOn(&checks.step);
    parent.dependOn(fast);
}
