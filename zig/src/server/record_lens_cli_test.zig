//! CLI parsing, request wiring, confidential and witness checks for --record-lens.
const std = @import("std");
const cli = @import("cli.zig");
const confidential = @import("confidential.zig");
const witness = @import("witness.zig");
const t = std.testing;

test "record-lens: parses with --record, forwards to Open, and refuses missing --record or empty path" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};

    const ok = try cli.parse(a, &.{ "m", "--record", "/rows", "--record-lens", "/lens.safetensors" }, &u);
    try t.expectEqualStrings("/rows", ok.record.?);
    try t.expectEqualStrings("/lens.safetensors", ok.record_lens.?);
    const req = try cli.request(a, "d", "qwen3_5", ok);
    try t.expectEqualStrings("/rows", req.record.?);
    try t.expectEqualStrings("/lens.safetensors", req.record_lens.?);

    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--record-lens", "/lens.safetensors" }, &u));
    try t.expect(std.mem.indexOf(u8, u.message, "--record") != null);

    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--record", "/rows", "--record-lens", "" }, &u));
    try t.expect(std.mem.indexOf(u8, u.message, "--record-lens") != null);

    try t.expectEqualStrings("--record", confidential.kept(.{ .confidential = true, .record_lens = "/lens.safetensors" }).?);
    try t.expectEqualStrings("--record", witness.excluded(.{ .record_lens = "/lens.safetensors" }).?);
}
