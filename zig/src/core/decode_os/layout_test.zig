//! control_block.h as the C compiler lays it out, number for number against the Zig block.
const std = @import("std");
const cb = @import("control_block.zig");
const ring = @import("ring.zig");
const tree_round = @import("../tree_round.zig");
const t = std.testing;

extern fn tf_decode_layout_count() u32;
extern fn tf_decode_layout_number(index: u32) u32;
extern fn tf_decode_layout_record(lap: u32, end: u32, low: u32) u32;

/// Walks the C table in step with the Zig declarations, so a field added on one side alone cannot pass.
const Numbers = struct {
    next: u32 = 0,

    fn expect(self: *Numbers, name: []const u8, zig: usize) !void {
        if (self.next >= tf_decode_layout_count()) return error.HeaderIsShort;
        const c = tf_decode_layout_number(self.next);
        self.next += 1;
        if (c == zig) return;
        std.debug.print("{s}: control_block.h has {d}, control_block.zig has {d}\n", .{ name, c, zig });
        return error.LayoutsDiffer;
    }
};

test "control_block.h puts every field and constant where control_block.zig does" {
    var numbers: Numbers = .{};
    inline for (.{ cb.DecodeControlBlock, cb.Setup, cb.Device, tree_round.Match, cb.Host }) |T| {
        try numbers.expect(@typeName(T), @sizeOf(T));
        inline for (@typeInfo(T).@"struct".field_names) |name| try numbers.expect(name, @offsetOf(T, name));
    }
    try numbers.expect("abi_version", cb.abi_version);
    try numbers.expect("block_bytes", cb.block_bytes);
    try numbers.expect("max_stops", cb.max_stops);
    for (std.enums.values(cb.Phase)) |phase| try numbers.expect(@tagName(phase), @backingInt(phase));
    for (std.enums.values(cb.Fault)) |fault| try numbers.expect(@tagName(fault), @backingInt(fault));
    try t.expectEqual(tf_decode_layout_count(), numbers.next);
}

test "control_block.h names nothing with a word that Metal reserves" {
    const reserved = [_][]const u8{ "constant", "device", "fragment", "kernel", "thread", "threadgroup", "vertex" };
    var lines = std.mem.splitScalar(u8, @embedFile("control_block.h"), '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "//")) continue;
        var words = std.mem.tokenizeAny(u8, line, " ;,{}[]");
        while (words.next()) |word| {
            for (reserved) |taken| if (std.mem.eql(u8, word, taken)) return error.ReservedByMetal;
        }
    }
}

test "control_block.h's record constants build the words ring.zig builds" {
    try t.expectEqual(ring.encode(3, 8, .{ .token = 77 }), tf_decode_layout_record(1, 0, 77));
    try t.expectEqual(ring.encode(8, 8, .{ .end = .eos }), tf_decode_layout_record(2, 1, @backingInt(cb.Phase.eos)));
}

test "tree_round statuses keep their numbers as faults" {
    for (std.enums.values(tree_round.Status)) |status| {
        const fault = std.enums.fromInt(cb.Fault, @backingInt(status)) orelse return error.UnnamedFault;
        try t.expectEqualStrings(if (status == .ok) "none" else @tagName(status), @tagName(fault));
    }
}
