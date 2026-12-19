//! Assemble production Metal libraries without a device, command queue or dispatch.
const std = @import("std");
const mtl = @import("metal");
pub const emit_args = @import("emit_args.zig");
pub const Set = @import("set.zig").Set;
const nax_q8 = @import("../src/families/qwen4/metal_nax_q8.zig");
pub fn generate(a: std.mem.Allocator, units: bool, generation: u32) !Set {
    return generateInternal(a, units, generation, null);
}

/// Deterministic macOS-major simulation for provenance; production and default tests retain `generate`.
pub fn generateForOs(a: std.mem.Allocator, units: bool, generation: u32, os_major: u32) !Set {
    return generateInternal(a, units, generation, os_major);
}

fn generateInternal(a: std.mem.Allocator, units: bool, generation: u32, os_major: ?u32) !Set {
    var s = Set{ .a = a, .units = units, .generation = generation };
    const device = mtl.Device{ .units = units, .gen = generation, .os_major = os_major };
    try @import("catalogs.zig").add(&s, device);
    try @import("core.zig").add(&s, device);
    try @import("../src/families/glm/kernels.zig").visitSources(a, device, &s);
    try @import("models.zig").add(&s, device);
    try @import("qwen27.zig").add(&s);
    try @import("dsv41.zig").add(&s, device);
    try @import("flashnext.zig").add(&s);
    for (try @import("../src/families/qwen4/metal_source_inventory.zig").generateWith(@import("flashnext_sources"), @import("core"), @import("core").replay_glue, a)) |e| {
        if (std.mem.endsWith(u8, e.name, "-production") or std.mem.endsWith(u8, e.name, "-0") or std.mem.startsWith(u8, e.name, "draw-") or
            std.mem.eql(u8, e.name, "bf16-proj") or std.mem.eql(u8, e.name, "gdn-fast") or std.mem.eql(u8, e.name, "moe-exl3"))
        {
            try s.raw("qwen4", e.name, e.text);
        } else if (std.mem.startsWith(u8, e.name, "dflash2-q") or std.mem.eql(u8, e.name, "safetensors-moe")) {
            try s.add("qwen4", e.name, e.text, .{ .language = mtl.mlx().language, .math_functions = .precise });
        } else if ((std.mem.eql(u8, e.name, "nax-q8-hc") or std.mem.eql(u8, e.name, "nax-q8-dense")) and nax_q8.available(device)) {
            try s.add("qwen4", e.name, e.text, nax_q8.compileOptions(mtl));
        } else if ((std.mem.eql(u8, e.name, "tfq6-nax-mr") or std.mem.eql(u8, e.name, "moe-route-nax16")) and nax_q8.available(device)) {
            try s.add("qwen4", e.name, e.text, .{ .language = mtl.types.languageVersion(4, 0) });
        }
    }
    try @import("completion.zig").add(&s, device);
    return s;
}

pub const packed_probe = @import("../src/families/nemotron/kernels.zig").probe_source;
