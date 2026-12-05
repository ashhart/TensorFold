//! The MTP drafter on the actual engine and adapter with recorded zero arithmetic: wiring, positions and refusals.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const cfg = @import("config.zig");
const support = @import("engine_test.zig");
const lanes = @import("drafted_lanes_test.zig");
const E = @import("engine.zig").Engine(support.G);
/// Zero arithmetic makes every draft token 0; this target picks 0 at most positions, so deep chains are accepted.
const D = struct {
    rows: usize = 16,
    out: [256]u32 = @splat(0),
    pub const bytes = lanes.D.bytes;
    pub fn deinitDrained(_: *D) void {}
    pub fn draw(d: *D, x: E.Tensor, off: usize, positions: []const u64, _: ?L.Sampling, _: []const u32) !void {
        try t.expectEqual(x.rows, positions.len);
        for (positions, 0..) |position, r| d.out[off / 4 + r] = if (position % 7 == 3) 9 else 0;
    }
    pub fn read(d: *D, off: usize, out: []u32) !void {
        @memcpy(out, d.out[off / 4 ..][0..out.len]);
    }
};
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const M = @import("mtp_drafter.zig").Drafter(E, A, L);

const Pack = struct {
    tmp: t.TmpDir,
    mem: std.heap.ArenaAllocator,
    path: []const u8,
    fn open(fields: []const u8, mtp: bool) !Pack {
        var mem: std.heap.ArenaAllocator = .init(a);
        errdefer mem.deinit();
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const text = try @import("mtp_fixture.zig").native(mem.allocator(), fields);
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, text, &p);
        defer c.deinit();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
        try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, mem.allocator(), &c, mtp);
        return .{ .tmp = tmp, .mem = mem, .path = try std.fmt.allocPrint(mem.allocator(), ".zig-cache/tmp/{s}", .{tmp.sub_path}) };
    }
    fn close(k: *Pack) void {
        k.tmp.cleanup();
        k.mem.deinit();
    }
};

fn reply(pack: *const Pack, depth: ?u32) ![]u32 {
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    var s = try L.Stream.init(a, .{ .id = "s", .prompt = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, .max_new = 20, .drafts = depth != null });
    defer s.deinit(a);
    var clock: L.backend.WallClock = .{ .io = t.io };
    if (depth) |k| {
        const head = try M.load(a, e, &adapter, k, std.math.maxInt(u64), &p);
        defer head.deinitDrained();
        var wrap = try L.drafted.Drafted.init(a, adapter.backend(), head.drafter());
        defer wrap.deinit();
        var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
        defer config.deinit(a);
        config.timed = false;
        var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
        defer core.deinit();
        try core.addStream(&s);
        while (core.activeCount() > 0) try core.step();
        try t.expect(s.drafted > 0 and s.accepted > s.drafted / 2);
        // The head's cache ends at most one hold's chain past the rows it absorbed, never past the target's.
        try t.expect(head.lanes[0].state.pos <= s.cache_len + k);
    } else {
        var config = try L.Config.init(a, adapter.facts(), 8, 7);
        defer config.deinit(a);
        config.timed = false;
        var core = L.Engine.init(a, &config, adapter.backend(), clock.clock());
        defer core.deinit();
        try core.addStream(&s);
        while (core.activeCount() > 0) try core.step();
    }
    return a.dupe(u32, s.emitted());
}

test "Qwen4 MTP drafter: drafted replies equal plain ones at every depth on the actual engine" {
    var pack = try Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    const plain = try reply(&pack, null);
    defer a.free(plain);
    try t.expectEqual(@as(usize, 20), plain.len);
    for ([_]u32{ 1, 2, 3, 5 }) |k| {
        const drafted = try reply(&pack, k);
        defer a.free(drafted);
        try t.expectEqualSlices(u32, plain, drafted);
    }
}

test "Qwen4 MTP drafter: a pack without the head, or with another head, names why and keeps serving plain" {
    for ([_]struct { fields: []const u8, mtp: bool, why: []const u8 }{
        .{ .fields = "\"mtp_num_hidden_layers\": 1", .mtp = false, .why = "mtp.fc_embedding.weight" },
        .{ .fields = "\"mtp_num_hidden_layers\": 0", .mtp = false, .why = "the checkpoint declares no MTP layer (mtp_num_hidden_layers is 0)" },
        .{ .fields = "\"mtp_num_hidden_layers\": 1, \"mtp\": {\"layer_types\": [\"linear_attention\"]}", .mtp = true, .why = "mtp.layer_types must be [full_attention]" },
    }) |case| {
        var pack = try Pack.open(case.fields, case.mtp);
        defer pack.close();
        var p: cfg.Problem = .{};
        var b: support.B = .{};
        const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
        defer e.close() catch unreachable;
        var d: D = .{};
        var adapter = try A.init(a, e, &d);
        defer adapter.deinitDrained();
        var why: cfg.Problem = .{};
        try t.expectError(error.UnsupportedQwen4, M.load(a, e, &adapter, 3, std.math.maxInt(u64), &why));
        try t.expectEqualStrings(case.why, why.name());
    }
}
