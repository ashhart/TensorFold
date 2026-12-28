//! Time request JSON parsing; emit the exact parsed document for baseline comparison.
const std = @import("std");
const json = @import("json.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedFixtureRepeatsAndIterations;
    const repeats = try std.fmt.parseInt(usize, args[2], 10);
    const iterations = try std.fmt.parseInt(usize, args[3], 10);
    const chunk: []const u8 = if (std.mem.eql(u8, args[1], "prose"))
        "Summarize the following report for someone unfamiliar with the project. "
    else if (std.mem.eql(u8, args[1], "code"))
        "fn update(state: *State) void {\\n    state.log(\\\"starting update\\\");\\n}\\n"
    else if (std.mem.eql(u8, args[1], "utf8"))
        "请总结这些报告并写出主要结论。日本語で結果を確認します。"
    else
        return error.UnknownFixture;

    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(a);
    try body.appendSlice(a, "{\"model\":\"demo\",\"messages\":[{\"role\":\"user\",\"content\":\"");
    for (0..repeats) |_| try body.appendSlice(a, chunk);
    try body.appendSlice(a, "\"}],\"stream\":true,\"max_tokens\":128}");

    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const parsed = try json.parse(alloc, body.items);
    if (parsed != .ok) return error.InvalidFixture;
    const exact = try json.stringify(a, parsed.ok, .{ .ascii = false, .compact = true });
    defer a.free(exact);

    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |_| {
        _ = arena.reset(.retain_capacity);
        std.mem.doNotOptimizeAway(body.items.ptr);
        const result = try json.parse(alloc, body.items);
        if (result != .ok) return error.InvalidFixture;
        std.mem.doNotOptimizeAway(result.ok);
    }
    const elapsed = start.durationTo(std.Io.Clock.awake.now(init.io));
    std.debug.print("{d} {d}\n{s}\n", .{ elapsed.nanoseconds, body.items.len, exact });
}
