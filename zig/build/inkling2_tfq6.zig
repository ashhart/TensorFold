const std = @import("std");
pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const host = @import("inkling2_host.zig").module(b, b.graph.host, .debug, "zig/inkling2_tfq6_host.zig");
    host.addImport("contract", host);
    host.addImport("tensorfold", host);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = host, .filters = &.{ "TFQ6", "A8 calibration" } }));
    b.step("test-inkling2-tfq6-host", "TFQ6 admission, A8 reference, raw source controls and full-runner ownership").dependOn(&run.step);
    all.dependOn(&run.step);
    const mac = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos });
    const check = @import("inkling2_host.zig").module(b, mac, .debug, "zig/inkling2_tfq6_contract_compile.zig");
    const metal = check.import_table.get("metal").?;
    metal.frameworks.clearRetainingCapacity();
    metal.link_objects.clearRetainingCapacity();
    check.addImport("contract", check);
    check.addImport("tensorfold", check);
    const object = b.addObject(.{ .name = "inkling2-tfq6-contract", .root_module = check });
    _ = object.getEmittedBin();
    b.step("compile-inkling2-tfq6-contract-host", "Analyze actual TFQ6 Metal contract probes without devices").dependOn(&object.step);
}
