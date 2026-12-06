//! An EXLR8 release as the openers serve it: bound and counted, else refused by name; and the Metal text they compile.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const config = @import("config.zig");
const bind = @import("exlr8_bind.zig");
const fixture = @import("exlr8_fixture.zig");
const written = @import("exlr8_bind_test.zig");

test "Inkling 2 EXLR8 serve: a release folder binds for its backend, and a changed byte refuses it as the refusal named it" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var why: config.Why = .{};
    const c = try config.parse(a, try fixture.configText(mem), &why);
    const f = try fixture.folders(tmp, mem, &c);
    const g: written.Geo = .{ .hidden = c.text.hidden, .units = c.text.expert_inter / 128, .experts = c.text.experts, .layers = c.text.layers };
    for (0..g.layers) |l| try written.writeLayer(tmp, mem, "release", g, l, &.{ 2, 3 }, "2,3", true);
    const units = g.layers * g.experts * 3 * g.units;
    var problem: []const u8 = "";
    {
        var b = try bind.serve(mem, a, t.io, f.release, null, "Metal", &problem);
        defer b.deinit(t.io);
        try t.expectEqual(units, b.table.slots.len);
        try t.expectEqual(units / 2, b.table.count(4));
        try t.expectEqual(@as(usize, g.layers), b.layers.len);
        try t.expectEqualStrings("", problem);
    }
    const k3 = try std.fmt.allocPrint(mem, "{s}/experts/exlr8-layer-003.k3.safetensors", .{f.release});
    var image = try std.Io.Dir.cwd().readFileAlloc(t.io, k3, mem, .unlimited);
    image[8 + std.mem.readInt(u64, image[0..8], .little)] ^= 0x40;
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = k3, .data = image });
    try t.expectError(error.Exlr8Bind, bind.serve(mem, a, t.io, f.release, null, "CUDA", &problem));
    try t.expectEqualStrings("inkling2_loop EXLR8 release: experts/exlr8-layer-003.k3: expert 0 gate unit 0: Exlr8ChecksumMismatch", problem);
    try t.expectEqualStrings(problem, try bind.refusal(mem, a, t.io, f.release, null, "Metal"));
}

test "Inkling 2 EXLR8 Metal: the job and activation kernels follow the experts text, the header after its address spaces" {
    const src = @import("inkling2_metal");
    const text = src.exlr8;
    try t.expect(std.mem.startsWith(u8, text, src.experts));
    const rest = text[src.experts.len..];
    const spaces = std.mem.indexOf(u8, rest, "#define INK2_EXLR8_CONST device const").?;
    const header = std.mem.indexOf(u8, rest, "struct Ink2Exlr8Descriptor").?;
    try t.expect(spaces < header and std.mem.indexOf(u8, rest, "#define INK2_EXLR8_WRITE device\n").? < header);
    // the bounds exlr8.zig dispatches with: 32 threads a group of slots, 256 a group of activations
    for ([_][2][]const u8{ .{ "tf_ink2_exlr8_jobs", "(32)" }, .{ "tf_ink2_exlr8_act", "(256)" } }) |k| {
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, text, k[0]));
        const at = std.mem.indexOf(u8, rest, k[0]).?;
        const line = rest[std.mem.lastIndexOfScalar(u8, rest[0..at], '[').? - 1 .. at];
        try t.expect(std.mem.indexOf(u8, line, k[1]) != null);
    }
    try t.expect(std.mem.indexOf(u8, rest, "ink2_act(float(gate[i]), float(up[i]))") != null);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, text, "inline bfloat ink2_act("));
}
