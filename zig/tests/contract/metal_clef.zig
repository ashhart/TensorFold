//! Each Clef-2 entry point runs with its production pipeline and a paired negative control.
const std = @import("std");
const M = @import("metal");
const g = @import("contract").gates;
const src = @import("qwen4").family.metal_gpu.clef_sources;
const prefix = "metal clef2 ";

pub fn options(name: []const u8) ?M.CompileOptions {
    return if (std.mem.startsWith(u8, name, prefix)) src.options(M) else null;
}

pub fn source(op: []const u8) []const u8 {
    if (std.mem.startsWith(u8, op, "clef_gdn_")) return src.gdn;
    if (std.mem.startsWith(u8, op, "clef_qsa_")) return src.attention;
    if (std.mem.startsWith(u8, op, "clef_vision_")) return src.vision;
    return src.text;
}

fn Group(comptime tests: type) type {
    return struct {
        const Self = @This();
        pipes: [tests.ops.len]M.Pipeline = undefined,
        probes: [tests.ops.len * 2]tests.Probe = undefined,
        made: usize = 0,
        count: usize = 0,

        fn collect(s: *Self, a: std.mem.Allocator, device: M.Device, queue: M.Queue, only: ?[]const u8, list: *std.ArrayList(g.Kernel)) !void {
            var library: ?M.Library = null;
            defer if (library) |lib| lib.deinit();
            inline for (tests.ops, 0..) |op, i| {
                var pipe: ?M.Pipeline = null;
                inline for (.{ false, true }) |bad| {
                    const name = prefix ++ op ++ (if (bad) " control" else "");
                    if (only == null or std.mem.indexOf(u8, name, only.?) != null) {
                        if (library == null) library = try M.Library.fromSource(device, source(op), src.options(M));
                        if (pipe == null) {
                            pipe = try M.Pipeline.init(device, library.?, op, false);
                            s.pipes[s.made] = pipe.?;
                            s.made += 1;
                        }
                        const p = &s.probes[s.count];
                        p.* = tests.Probe.init(a, device, queue, pipe.?, i, bad);
                        s.count += 1;
                        var k = p.kernel();
                        k.spec.name = name;
                        try list.append(a, k);
                    }
                }
            }
        }

        fn deinit(s: *Self) void {
            for (s.probes[0..s.count]) |*p| p.deinit();
            for (s.pipes[0..s.made]) |p| p.deinit();
        }
    };
}

pub const Suite = struct {
    groups: struct {
        Group(@import("metal_clef_gdn.zig")),
        Group(@import("metal_clef_attention.zig")),
        Group(@import("metal_clef_projection.zig")),
        Group(@import("metal_clef_hc.zig")),
        Group(@import("metal_clef_vision.zig")),
    } = .{ .{}, .{}, .{}, .{}, .{} },

    pub fn collect(s: *Suite, a: std.mem.Allocator, device: M.Device, queue: M.Queue, only: ?[]const u8, list: *std.ArrayList(g.Kernel)) !void {
        inline for (&s.groups) |*group| try group.collect(a, device, queue, only, list);
    }

    pub fn deinit(s: *Suite) void {
        inline for (&s.groups) |*group| group.deinit();
    }
};
