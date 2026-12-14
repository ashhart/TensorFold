const std = @import("std");

pub fn steps(b: *std.Build) void {
    const step = b.step("test-table-rows-host", "Table values and order after deriving outer row counts, without a GPU");
    for ([_][]const u8{
        "zig/src/core/contract/hip_records_table_test.zig",
        "zig/src/server/cli_remote.zig",
        "zig/src/cuda/qmmf_group.zig",
    }) |path| {
        const run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path(path),
            .target = b.graph.host,
            .link_libc = true,
        }), .filters = &.{"table rows:"} }));
        step.dependOn(&run.step);
        if (std.mem.endsWith(u8, path, "hip_records_table_test.zig")) b.step("test-hip-records-table", "Frozen base HIP records and appended EXL3 identities").dependOn(&run.step);
    }
    const ex = @import("exlr8.zig");
    const core = b.createModule(.{});
    const shared = ex.testModules(b, b.graph.host, .debug, core);
    const dense = ex.denseModules(b, b.graph.host, .debug, core, shared[0]);
    const names = [_][]const u8{ "exlr8_ref", "exlr8_cases", "exlr8_layer", "exlr8_dense_cases", "exlr8_dense_real" };
    for (shared ++ dense, names, 0..) |row, name, i| {
        const path = row.module.root_source_file.?.src_path.sub_path;
        const imports = row.module.import_table;
        const expected_count: usize = if (i == 0) 1 else 2;
        if (!std.mem.eql(u8, row.name, name) or !std.mem.eql(u8, path, b.fmt("zig/tests/{s}.zig", .{name})) or
            imports.count() != expected_count or imports.get("exlr8") != core or
            (i != 0 and imports.get("exlr8_ref") != shared[0].module))
            step.dependOn(&b.addFail("EXLR8 table names, paths, order or dependency edges changed").step);
    }
    if (!@import("kolibri_metal.zig").tableRowsMatch(b))
        step.dependOn(&b.addFail("Kolibri module roles, paths or dependencies changed").step);
    const lint = b.addSystemCommand(&.{ "python3", "-m", "unittest", "discover", "-s", "tools/zig", "-p", "*lean*test.py" });
    const tables = b.addSystemCommand(&.{ "python3", "tools/zig/table_length_test.py" });
    step.dependOn(&lint.step);
    step.dependOn(&tables.step);
}
