const std = @import("std");

/// Byte width of each `values[]` binding in order; ACT_TYPE is f32 when act_f32 else u16; panics on unreadable shapes.
pub fn widths(b: *std.Build, a: std.mem.Allocator, path: []const u8, count: usize, act_f32: bool) []const u8 {
    b.dependOnFileContents(b.path(path));
    const rel = if (b.root.sub_path.len == 0) path else b.pathJoin(&.{ b.root.sub_path, path });
    const src = b.root.root_dir.handle.readFileAlloc(b.graph.io, rel, a, .limited(1 << 20)) catch @panic("bindingWidths: unreadable shader");
    return widthsFromSource(a, src, count, act_f32);
}

fn widthsFromSource(a: std.mem.Allocator, src: []const u8, count: usize, act_f32: bool) []const u8 {
    var w: [16]u32 = @splat(0);
    var binding: ?usize = null;
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.indexOf(u8, line, "binding")) |at| {
            const after = at + "binding".len;
            const bounded = (at == 0 or (!std.ascii.isAlphanumeric(line[at - 1]) and line[at - 1] != '_')) and
                (after == line.len or line[after] == ' ' or line[after] == '\t' or line[after] == '=');
            if (bounded) {
                var rest = std.mem.trimStart(u8, line[after..], " \t");
                if (rest.len != 0 and rest[0] == '=') {
                    rest = std.mem.trimStart(u8, rest[1..], " \t");
                    var end: usize = 0;
                    while (end < rest.len and std.ascii.isDigit(rest[end])) end += 1;
                    binding = if (end == 0) null else std.fmt.parseInt(usize, rest[0..end], 10) catch null;
                    continue;
                }
            }
        }
        const idx = binding orelse continue;
        if (std.mem.indexOf(u8, line, "values[]") == null) continue;
        if (idx >= w.len) @panic("bindingWidths: a binding index is out of range");
        // The element type is the whitespace-delimited token immediately
        // before `values[]`; qualifiers or tab separators on the left do not
        // corrupt it.
        const vat = std.mem.indexOf(u8, line, "values[]").?;
        var ty: []const u8 = "";
        var tit = std.mem.tokenizeAny(u8, line[0..vat], " \t");
        while (tit.next()) |tok| ty = tok;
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

test "binding parse: multi-digit and spacing variants map widths to the right slot" {
    const a = std.heap.page_allocator;
    const src =
        \\layout(local_size_x = 64) in;
        \\layout(set = 0, binding = 0) readonly buffer In {
        \\  uint16_t values[];
        \\};
        \\layout(set = 0, binding = 1) writeonly buffer Out {
        \\  float values[];
        \\};
        \\layout(set = 0, binding = 2) buffer Mask {
        \\  int8_t values[];
        \\};
        \\layout(set = 0, binding = 10) buffer Weights {
        \\  uint8_t values[];
        \\};
        \\layout(set = 0, binding=3) buffer Scales {
        \\  ACT_TYPE values[];
        \\};
        \\layout(set = 0, binding  =  4) buffer Biases {
        \\  float values[];
        \\};
        \\layout(set = 0, binding = 5) readonly buffer Tabbed {
        \\
    ++ "\treadonly uint8_t values[];\n};\n";
    // Binding 10 is beyond the queried range but must not corrupt slot 1 the way a single-digit parse did.
    const got = widthsFromSource(a, src, 6, false);
    try std.testing.expectEqualStrings("2, 4, 1, 2, 4, 1", got);
    const got_f32 = widthsFromSource(a, src, 6, true);
    try std.testing.expectEqualStrings("2, 4, 1, 4, 4, 1", got_f32);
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
