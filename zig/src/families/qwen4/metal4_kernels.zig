//! TF_METAL4=1 promises a family's kernels in Metal 3's order with bit-identical outputs (docs/environment.md).
const std = @import("std");

pub const env_name = "TF_QWEN4_METAL4_KERNELS";

/// Whether a queue takes the Metal 4-only kernels: a Metal 4 queue and the opt-in, nothing else.
pub fn chosen(queue_metal4: bool, opt_in: bool) bool {
    return queue_metal4 and opt_in;
}

test "Qwen4 Metal 4 kernels: only a Metal 4 queue with the opt-in takes them" {
    try std.testing.expect(!chosen(false, false));
    try std.testing.expect(!chosen(false, true));
    try std.testing.expect(!chosen(true, false)); // TF_METAL4=1 alone: Metal 3's kernels, Metal 4's queue
    try std.testing.expect(chosen(true, true));
}

test "Qwen4 Metal 4 kernels: the backend switch follows the queue and the opt-in" {
    const Fake = struct {
        pub const Queue = struct {
            m4: bool,
            pub fn isMetal4(q: Queue) bool {
                return q.m4;
            }
        };
        pub const Device = struct {};
        pub const Buffer = struct {};
        pub const CommandSession = struct {};
        pub const ResourceOptions = struct {};
    };
    const B = @import("metal_storage.zig").Backend(Fake);
    for ([_]bool{ false, true }) |m4| for ([_]bool{ false, true }) |opt| {
        const b: B = .{ .device = .{}, .queue = .{ .m4 = m4 }, .metal4_kernels = opt };
        try std.testing.expectEqual(chosen(m4, opt), b.metal4Kernels());
    };
}

test "Qwen4 Metal 4 kernels: the switch is strict 0 or 1, off when unset, and refuses blank" {
    const t = std.testing;
    const e = @import("sys").environment;
    try t.expect(!e.rule(env_name).blank_default);
    try t.expectEqual(false, try e.value(bool, env_name, null, false));
    try t.expectEqual(false, try e.value(bool, env_name, "0", false));
    try t.expectEqual(true, try e.value(bool, env_name, "1", false));
    for ([_][]const u8{ "", " ", "2", "true", "on", " 1", "1 ", "01" }) |raw|
        try t.expectError(error.InvalidEnvironment, e.value(bool, env_name, raw, false));
}

test "Qwen4 Metal 4 kernels: no Qwen4 Metal source picks a kernel by the queue alone" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var d = try std.Io.Dir.cwd().openDir(io, "zig/src/families/qwen4", .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    var seen: usize = 0;
    while (try it.next(io)) |e| {
        if (e.kind != .file or !std.mem.startsWith(u8, e.name, "metal") or !std.mem.endsWith(u8, e.name, ".zig")) continue;
        const text = try d.readFileAlloc(io, e.name, a, .limited(1 << 22));
        defer a.free(text);
        seen += 1;
        // metal_storage.zig owns the one switch (and this file names it); every other file asks it
        if (std.mem.eql(u8, e.name, "metal_storage.zig") or std.mem.eql(u8, e.name, "metal4_kernels.zig")) continue;
        if (std.mem.indexOf(u8, text, "queue.isMetal4()") != null) {
            std.debug.print("{s} reads queue.isMetal4() directly; use backend.metal4Kernels()\n", .{e.name});
            return error.TestUnexpectedResult;
        }
    }
    try std.testing.expect(seen > 20);
}
