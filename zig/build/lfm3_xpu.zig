//! LFM3 and LFM3-VL module wiring for the XPU build graph.
const std = @import("std");

/// #1502's families/lfm3/image.zig, its relative core imports read as `core`'s (one module a file in a program).
pub fn image(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, core: *std.Build.Module) *std.Build.Module {
    const file = b.root.join(b.allocator, "zig/src/families/lfm3/image.zig") catch @panic("OOM");
    const src = file.root_dir.handle.readFileAlloc(b.graph.io, file.sub_path, b.allocator, .limited(1 << 20)) catch @panic("zig/src/families/lfm3/image.zig");
    for ([_][]const u8{ "@import(\"../../core/picture/picture.zig\")", "@import(\"../../core/qwen_vl/geometry.zig\")" }) |imp|
        if (std.mem.count(u8, src, imp) != 1) @panic("families/lfm3/image.zig: its core imports changed");
    var text = std.mem.replaceOwned(u8, b.allocator, src, "@import(\"../../core/picture/picture.zig\")", "@import(\"core\").picture") catch @panic("OOM");
    text = std.mem.replaceOwned(u8, b.allocator, text, "@import(\"../../core/qwen_vl/geometry.zig\")", "@import(\"core\").qwen_vl.geometry") catch @panic("OOM");
    const wf = b.addWriteFiles();
    _ = wf.add("image.zig", text);
    const root = wf.add("lfm3_image.zig", "pub const image = @import(\"image.zig\");\n");
    const m = b.createModule(.{ .root_source_file = root, .target = target, .optimize = optimize, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    return m;
}

/// LFM3's forward and engine on the runtime module `xpu`.
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, xpu: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/lfm3/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("xpu", xpu);
    const core = xpu.import_table.get("core") orelse @panic("lfm3Module: the xpu module imports core");
    const wf = b.addWriteFiles();
    const rope = wf.add("rope_freq.zig", "const r = @import(\"core\").rope_freq;\npub const inverseFrequencies = r.inverseFrequencies;\npub const proportional = r.proportional;\npub const Legacy = r.Legacy;\npub const selected = r.selected;\n");
    m.addImport("rope_freq", b.createModule(.{ .root_source_file = rope, .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} }));
    return m;
}
