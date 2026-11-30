const std = @import("std");

/// Byte width of each `values[]` binding in order; ACT_TYPE is f32 when act_f32 else u16; panics on unreadable shapes.
pub fn widths(b: *std.Build, a: std.mem.Allocator, path: []const u8, count: usize, act_f32: bool) []const u8 {
    const src = std.Io.Dir.cwd().readFileAlloc(b.graph.io, path, a, .limited(1 << 20)) catch @panic("bindingWidths: unreadable shader");
    var w: [16]u32 = @splat(0);
    var binding: ?usize = null;
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.indexOf(u8, line, "binding = ")) |at| {
            binding = std.fmt.parseInt(usize, line[at + "binding = ".len ..][0..1], 10) catch null;
            continue;
        }
        const idx = binding orelse continue;
        if (std.mem.indexOf(u8, line, "values[]") == null) continue;
        const ty = std.mem.trim(u8, line[0 .. std.mem.indexOf(u8, line, " ") orelse line.len], " ");
        w[idx] = if (std.mem.eql(u8, ty, "ACT_TYPE"))
            (if (act_f32) 4 else 2)
        else if (std.mem.eql(u8, ty, "uint16_t") or std.mem.eql(u8, ty, "int16_t") or std.mem.eql(u8, ty, "float16_t")) 2 else if (std.mem.eql(u8, ty, "uint8_t") or std.mem.eql(u8, ty, "int8_t")) 1 else 4; // float, uint, int, vector types
    }
    var out: std.ArrayList(u8) = .empty;
    for (0..count) |i| {
        if (w[i] == 0) @panic("bindingWidths: a binding declares no values[] element");
        out.print(a, "{d}", .{w[i]}) catch @panic("bindingWidths: fmt");
        if (i + 1 != count) out.appendSlice(a, ", ") catch @panic("bindingWidths: fmt");
    }
    return out.items;
}

/// Compiles the probe's qmm.comp at act_f32 into files and returns a module exposing qmm (SPIR-V) and binding_bytes.
pub fn probeQmm(b: *std.Build, glslang: []const u8, files: *std.Build.Step.WriteFile, act_f32: bool) *std.Build.Module {
    const spirv = b.addSystemCommand(&.{ glslang, "-V", "--target-env", "vulkan1.2", "-S", "comp" });
    if (act_f32) spirv.addArg("-DACT_F32");
    spirv.addArg("-o");
    const qmm = spirv.addOutputFileArg("qmm.spv");
    spirv.addFileArg(b.path("zig/kernels/vulkan/qmm.comp"));
    _ = files.addCopyFile(qmm, "qmm.spv");
    const src = b.fmt("pub const qmm align(4) = @embedFile(\"qmm.spv\").*;\npub const binding_bytes = [_]u32{{ {s} }};\n", .{widths(b, b.allocator, "zig/kernels/vulkan/qmm.comp", 5, act_f32)});
    return b.createModule(.{ .root_source_file = files.add("shaders.zig", src) });
}
