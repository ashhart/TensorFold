const std = @import("std");
const driver = @import("driver.zig");
const fixtures = @import("hip_fixtures");

test {
    _ = @import("affine.zig");
    _ = @import("args.zig");
    _ = @import("caps.zig");
    _ = @import("gfx942_host_test.zig");
    _ = @import("code_object.zig");
    _ = @import("abi.zig");
    _ = @import("runtime.zig");
    _ = @import("launch.zig");
    _ = @import("graph.zig");
    _ = @import("arena.zig");
    _ = @import("launches.zig");
    _ = @import("launches/planes.zig");
    _ = @import("launches/planes_test.zig");
    _ = @import("launches/tfq6.zig");
    _ = @import("launches/flashnext_wmma.zig");
    _ = @import("launches/exl3_head_screen.zig");
    _ = @import("launches/exl3_hc.zig");
    _ = @import("launches/exl3_mul24.zig");
    _ = @import("ops/ops.zig");
    _ = @import("context.zig").Context.init;
    _ = @import("stream.zig").Stream.init;
    _ = @import("memory.zig").DeviceBuffer.alloc;
    _ = @import("upload.zig");
    _ = @import("upload_test.zig");
    _ = @import("mapped_host_test.zig");
    _ = @import("policy.zig");
    _ = @import("module.zig").Module.load;
    _ = @import("module.zig").Module.loadForArchitecture;
    _ = @import("launch.zig").launch;
    _ = @import("comm/identity.zig");
}

test "admission-only fixture cannot satisfy complete runtime ABI" {
    try std.testing.expectError(error.MissingSymbol, @import("runtime.zig").Runtime.openPath(fixtures.success));
}

test "real dynamic loading admits the mock HIP ABI" {
    var d = try driver.Driver.openPath(fixtures.success);
    defer d.close();
    try std.testing.expectEqual(@as(c_int, 2), try d.deviceCount());
}

test "real dynamic loading refuses missing symbols and failed initialization" {
    try std.testing.expectError(error.MissingSymbol, driver.Driver.openPath(fixtures.missing));
    try std.testing.expectError(error.HipFailed, driver.Driver.openPath(fixtures.failed));
}

test "NemoChonk params-only window respects the default and exact native boundary" {
    const admission = @import("admission.zig");
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data =
        \\{"hybrid_layer_pattern":"M-*E","gdp":{},"max_position_embeddings":1048576}
    });
    const native = admission.modelContext(a, io, dir);
    try std.testing.expectEqual(1048576, native);
    try std.testing.expectEqual(32768, try admission.contextWindow(null, native, 32768));
    try std.testing.expectEqual(native, try admission.contextWindow(0, native, 32768));
    try std.testing.expectEqual(native, try admission.contextWindow(1048576, native, 32768));
    try std.testing.expectError(error.PastNative, admission.contextWindow(1048577, native, 32768));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"max_position_embeddings":4096,"text_config":{"max_position_embeddings":2048}}
    });
    try std.testing.expectEqual(2048, admission.modelContext(a, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "bad" });
    try std.testing.expectEqual(0, admission.modelContext(a, io, dir));
    try tmp.dir.deleteFile(io, "config.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "params.json", .data =
        \\{"max_position_embeddings":8192,"hybrid_layer_pattern":"M-*E"}
    });
    try std.testing.expectEqual(0, admission.modelContext(a, io, dir));
}
