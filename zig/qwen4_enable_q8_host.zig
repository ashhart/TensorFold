//! Frozen-main callback order, arguments, type/instance presence and cache reuse; no device calls.
const std = @import("std");
const fast = @import("src/families/qwen4/metal_gpu_fast.zig");
const Backend = struct { device: usize };
const Event = struct { kind: enum { bf16, cache }, allocator: usize, device: usize };
var events: [8]Event = undefined;
var count: usize = 0;
fn record(kind: @FieldType(Event, "kind"), a: std.mem.Allocator, device: usize) void {
    events[count] = .{ .kind = kind, .allocator = @intFromPtr(a.ptr), .device = device };
    count += 1;
}
const Callback = struct {
    tag: u8 = 0,
    pub fn enableQ8(_: *@This(), a: std.mem.Allocator, device: usize) void {
        record(.bf16, a, device);
    }
    pub fn load(a: std.mem.Allocator, device: usize) @This() {
        record(.cache, a, device);
        return .{ .tag = 23 };
    }
};
const Gpu = struct { bf16: ?Callback, q8: ?Callback, backend: *const Backend };
fn frozen(comptime Bf16: type, comptime Q8: type, g: anytype, a: std.mem.Allocator) void {
    if (comptime Bf16 != void) if (g.bf16) |*b| {
        b.enableQ8(a, g.backend.device);
        return;
    };
    if (comptime Q8 != void) if (g.q8 == null) {
        g.q8 = Q8.load(a, g.backend.device);
    };
}
test "Qwen4 Q8 move: frozen main branches callbacks arguments and repeated calls" {
    inline for ([_]bool{ false, true }) |bf_type| inline for ([_]bool{ false, true }) |q8_type| {
        for ([_]bool{ false, true }) |has_bf16| for ([_]bool{ false, true }) |has_cache| {
            const backend: Backend = .{ .device = 0x12345678 };
            const initial: Gpu = .{ .bf16 = if (has_bf16) .{ .tag = 5 } else null, .q8 = if (has_cache) .{ .tag = 7 } else null, .backend = &backend };
            var want = initial;
            count = 0;
            for (0..2) |_| frozen(if (bf_type) Callback else void, if (q8_type) Callback else void, &want, std.testing.allocator);
            const n = count;
            const expected = events;
            var got = initial;
            count = 0;
            for (0..2) |_| fast.enableQ8(if (bf_type) Callback else void, if (q8_type) Callback else void, &got, std.testing.allocator);
            try std.testing.expectEqual(n, count);
            try std.testing.expectEqualDeep(want.q8, got.q8);
            try std.testing.expectEqualDeep(want.bf16, got.bf16);
            try std.testing.expectEqualDeep(expected[0..n], events[0..count]);
        };
    };
}
fn body(text: []const u8, name: []const u8) ![]const u8 {
    var needle: [80]u8 = undefined;
    const at = std.mem.indexOf(u8, text, try std.fmt.bufPrint(&needle, "fn {s}(", .{name})) orelse return error.MissingQ8Body;
    const begin = at + (std.mem.indexOfScalar(u8, text[at..], '{') orelse return error.MissingQ8Body);
    var depth: usize = 0;
    for (text[begin..], begin..) |c, i| {
        if (c == '{') depth += 1;
        if (c == '}') {
            depth -= 1;
            if (depth == 0) return text[begin .. i + 1];
        }
    }
    return error.UnterminatedQ8Body;
}
fn tokens(want: []const u8, got: []const u8) !void {
    const wz = try std.testing.allocator.dupeSentinel(u8, want, 0);
    defer std.testing.allocator.free(wz);
    const gz = try std.testing.allocator.dupeSentinel(u8, got, 0);
    defer std.testing.allocator.free(gz);
    var x = std.zig.Tokenizer.init(wz);
    var y = std.zig.Tokenizer.init(gz);
    while (true) {
        const a = x.next();
        const b = y.next();
        try std.testing.expectEqual(a.tag, b.tag);
        try std.testing.expectEqualStrings(want[a.loc.start..a.loc.end], got[b.loc.start..b.loc.end]);
        if (a.tag == .eof) break;
    }
}
test "Qwen4 Q8 move: body tokens stay frozen and real GPU delegates" {
    try tokens(try body(@embedFile("qwen4_enable_q8_host.zig"), "frozen"), try body(@embedFile("src/families/qwen4/metal_gpu_fast.zig"), "enableQ8"));
    try tokens("{ fast_ops.enableQ8(Bf16, Q8, g, a); }", try body(@embedFile("src/families/qwen4/metal_gpu.zig"), "enableQ8"));
}
