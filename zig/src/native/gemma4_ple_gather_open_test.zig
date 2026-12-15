//! Direct native opener checks for TF_CUDA_GEMMA4_FUSED_PLE_GATHER before checkpoint or device access.
const std = @import("std");
const api = @import("engine_api");
const sys = @import("sys");
const gate = sys.gemma4_ple_gather;
const t = std.testing;

fn restore(saved: ?[:0]u8) void {
    if (saved) |v| {
        _ = sys.env.setenv(gate.name, v.ptr, 1);
        std.heap.c_allocator.free(v);
    } else {
        _ = sys.env.unsetenv(gate.name);
    }
}

fn saveCurrent() !?[:0]u8 {
    return if (sys.environment.rawText(gate.name)) |v| try std.heap.c_allocator.dupeSentinel(u8, v, 0) else null;
}

/// Exercise a direct `open` entry point across unset, "0", "1", empty, "true", "2", whitespace, and "01".
pub fn checkOpen(comptime open_fn: anytype, model_type: []const u8) !void {
    const saved = try saveCurrent();
    defer restore(saved);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const o: api.Open = .{ .dir = "missing-gemma4-ple-gather-checkpoint", .model_type = model_type };

    _ = sys.env.setenv(gate.name, "1", 1);
    var why: []const u8 = "";
    try t.expect((try open_fn(a, t.allocator, t.io, o, &why)) == null);
    try t.expectEqualStrings(gate.unwired, why);

    for ([_][:0]const u8{ "", "true", "2", " ", "01" }) |bad| {
        // Windows' CRT removes a variable set to empty, so blank reads as unset there (parse covers it)
        if (sys.windows and bad.len == 0) continue;
        _ = sys.env.setenv(gate.name, bad, 1);
        why = "";
        try t.expect((try open_fn(a, t.allocator, t.io, o, &why)) == null);
        try t.expectEqualStrings(gate.malformed, why);
    }

    for ([_]?[:0]const u8{ null, "0" }) |off| {
        if (off) |v| _ = sys.env.setenv(gate.name, v, 1) else _ = sys.env.unsetenv(gate.name);
        why = "";
        const res = open_fn(a, t.allocator, t.io, o, &why) catch {
            try t.expect(std.mem.indexOf(u8, why, gate.name) == null);
            continue;
        };
        if (res) |opened| opened.close(opened.ctx);
        try t.expect(std.mem.indexOf(u8, why, gate.name) == null);
    }
}

/// Exercise a direct `follow` entry point across unset, "0", "1", empty, "true", "2", whitespace, and "01".
pub fn checkFollow(comptime follow_fn: anytype, model_type: []const u8) !void {
    const saved = try saveCurrent();
    defer restore(saved);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const o: api.Open = .{ .dir = "missing-gemma4-ple-gather-checkpoint", .model_type = model_type, .tp = 2, .rank = 1 };

    _ = sys.env.setenv(gate.name, "1", 1);
    var why: []const u8 = "";
    try t.expect(!try follow_fn(a, t.allocator, t.io, o, &why));
    try t.expectEqualStrings(gate.unwired, why);

    for ([_][:0]const u8{ "", "true", "2", " ", "01" }) |bad| {
        // Windows' CRT removes a variable set to empty, so blank reads as unset there (parse covers it)
        if (sys.windows and bad.len == 0) continue;
        _ = sys.env.setenv(gate.name, bad, 1);
        why = "";
        try t.expect(!try follow_fn(a, t.allocator, t.io, o, &why));
        try t.expectEqualStrings(gate.malformed, why);
    }

    for ([_]?[:0]const u8{ null, "0" }) |off| {
        if (off) |v| _ = sys.env.setenv(gate.name, v, 1) else _ = sys.env.unsetenv(gate.name);
        why = "";
        _ = follow_fn(a, t.allocator, t.io, o, &why) catch {
            try t.expect(std.mem.indexOf(u8, why, gate.name) == null);
            continue;
        };
        try t.expect(std.mem.indexOf(u8, why, gate.name) == null);
    }
}
