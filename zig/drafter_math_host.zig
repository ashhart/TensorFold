const std = @import("std");
const policy = @import("src/platform/drafter_math.zig");
const catalog = @import("build/cuda_kernels.zig");
test "drafter math: maintained CUDA units and Metal compilation policy are clean" {
    const a = std.testing.allocator;
    for (catalog.kernels ++ catalog.standalone) |unit| {
        const name = unit.src orelse unit.name;
        const path = try std.fmt.allocPrint(a, "zig/kernels/cuda/{s}.cu", .{name});
        defer a.free(path);
        const relevant = @import("src/core/drafter_math_source.zig").source(a, std.testing.io, path, 0) catch |err| switch (err) {
            error.FileNotFound => policy.relevant(name, ""),
            else => return err,
        };
        try policy.options(if (relevant) "rope" else name, "", unit.flags);
        try policy.options(if (relevant) "rope" else name, "", &catalog.torch_flags);
    }
    const library = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/src/metal/library.zig", a, .limited(1 << 20));
    defer a.free(library);
    try policy.assignments(library);
    try std.testing.expect(std.mem.indexOf(u8, library, "drafter_math") != null);
}
test {
    _ = policy;
    _ = @import("src/core/rope_phase.zig");
    _ = @import("src/core/rope_phase_device_test.zig");
}

test "drafter math: an included RoPE body makes its translation unit strict" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "main.cu", .data = "#include \"part.cuh\"\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "part.cuh", .data = "void rope() {}" });
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/main.cu", .{tmp.sub_path});
    defer a.free(path);
    const scan = @import("src/core/drafter_math_source.zig");
    try std.testing.expect(try scan.source(a, io, path, 0));
    try policy.options("rope", "", &.{"--fmad=false"});
    try std.testing.expectError(error.FastMathDraftRope, policy.options("rope", "", &.{"--use_fast_math"}));
    try tmp.dir.writeFile(io, .{ .sub_path = "part.cuh", .data = "void properties() {}" });
    try std.testing.expect(!try scan.source(a, io, path, 0));
}

test "drafter math: offline Metal source closure permits only unrelated fast-math controls" {
    const list = @import("build/metal_source_lists.zig");
    for (list.generated) |name| {
        const role = try @import("src/core/drafter_math_source.zig").source(std.testing.allocator, std.testing.io, name, 0);
        try policy.options(if (role) "rope" else name, "", &.{"-fmetal-math-mode=fast"});
    }
    try std.testing.expectError(error.FastMathDraftRope, policy.options("rope.metal", "", &.{"-fmetal-math-mode=fast"}));
}
