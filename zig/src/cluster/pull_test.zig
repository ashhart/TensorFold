//! Two nodes on the fake network: the one without a shard pulls its ranges from the one with it, over cluster links.
const std = @import("std");
const node = @import("node.zig");
const fake_net = @import("fake_net.zig");
const membership = @import("membership.zig");
const checkpoint = @import("checkpoint.zig");
const loader = @import("loader.zig");
const pull = @import("pull.zig");

const io = std.testing.io;
const gpa = std.testing.allocator;

const Sim = struct {
    net: *fake_net.Net,
    members: [2]membership.Membership,
    agents: [2]pull.Agent = undefined,
    now: u64 = 0,

    fn pump(ctx: *anyopaque) anyerror!void {
        const s: *Sim = @ptrCast(@alignCast(ctx));
        s.now += std.time.ns_per_ms;
        for (&s.members, &s.agents, 0..) |*m, *ag, i| try m.step(s.now, s.net.transport(@intCast(i)), ag.sink());
    }
};

test "a node pulls a missing shard's ranges from its peer over the links and loads it" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var have = std.testing.tmpDir(.{});
    defer have.cleanup();
    var lack = std.testing.tmpDir(.{});
    defer lack.cleanup();
    const bytes = try checkpoint.image(a, &.{
        .{ .name = "model.layers.0.mlp.experts.0.down_proj.weight", .dtype = "U8", .shape = &.{ 100, 900 }, .fill = 7 },
        .{ .name = "model.layers.0.mlp.experts.1.down_proj.weight", .dtype = "U8", .shape = &.{ 100, 900 }, .fill = 8 },
    });
    try have.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = bytes });
    const files = [_]checkpoint.File{.{ .name = "model.safetensors", .size = bytes.len }};
    const sim = try a.create(Sim);
    sim.* = .{ .net = try fake_net.Net.init(gpa, 2, 2), .members = .{ .init(gpa, .{}, .{ .id = 1 }, 1), .init(gpa, .{}, .{ .id = 2 }, 1) } };
    defer {
        for (&sim.members) |*m| m.deinit();
        for (&sim.agents) |*ag| ag.deinit();
        sim.net.deinit();
    }
    sim.net.limit_bytes = 64 << 10;
    sim.net.cable(0, 0, 1, 1);
    for (&sim.agents, [_]std.Io.Dir{ have.dir, lack.dir }, 0..) |*ag, d, i| {
        ag.* = .{ .io = io, .gpa = gpa, .dir = d, .files = &files, .members = &sim.members[i], .t = sim.net.transport(@intCast(i)), .pump = Sim.pump, .pump_ctx = sim, .sources = &.{ 1, 2 } };
    }
    for (0..400) |_| try Sim.pump(sim);
    try std.testing.expect(sim.members[1].settled());
    const header = bytes.len - 180_000;
    const ranges = [_]loader.Range{.{ .file = 0, .offset = header + 90_000, .len = 90_000 }};
    const Check = struct {
        want: []const u8,
        fn run(ptr: *anyopaque, r: loader.Range, view_offset: u64, view: []align(loader.page) const u8) anyerror!void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            try std.testing.expectEqualSlices(u8, c.want[@intCast(r.offset)..][0..@intCast(r.len)], view[@intCast(r.offset - view_offset)..][0..@intCast(r.len)]);
        }
    };
    var check: Check = .{ .want = bytes };
    var rep = try loader.load(io, a, lack.dir, .{ .files = &files, .chunk = 32 << 10 }, &ranges, sim.agents[1].source(), .{ .ptr = &check, .run = Check.run }, null);
    defer rep.release(a);
    try std.testing.expectEqual(@as(u64, 90_000), rep.pulled_bytes);
    try std.testing.expectEqual(@as(u64, 3), sim.agents[0].served);
    for (bytes[header + 90_000 ..][0..10]) |b| try std.testing.expectEqual(@as(u8, 8), b);
}

/// Answers a pull as the fabric might: chunks from another peer first, then the source's own, relayed on another link.
const Answers = struct {
    ag: *pull.Agent,
    step: u32 = 0,

    fn chunk(x: *Answers, link: u8, from: node.NodeId, status: pull.Status, fill: u8, data: []const u8) !void {
        const wire = @import("wire.zig");
        var buf: [128]u8 = undefined;
        var o: wire.Out = .{ .buf = &buf };
        try o.int(u32, x.ag.next_id);
        try o.int(u8, @backingInt(status));
        try o.bytes(&@as([32]u8, @splat(fill)));
        try o.bytes(data);
        const s = x.ag.sink();
        s.handle(s.ctx, link, .{ .kind = .chunk, .from = from, .to = 1, .len = @intCast(o.at) }, buf[wire.header_bytes..o.at]);
    }

    fn pump(ctx: *anyopaque) anyerror!void {
        const x: *Answers = @ptrCast(@alignCast(ctx));
        x.step += 1;
        switch (x.step) {
            1 => try x.chunk(2, 2, .failed, 0, ""), // node 2 is not the source: ignored
            2 => try x.chunk(2, 2, .ok, 0xAA, "BAD!"),
            3 => try x.chunk(1, 3, .ok, 0xBB, "GOOD"), // the source, on link 1 though the request left on link 2
            else => {},
        }
    }
};

test "STATE-3: a pull takes only its source's answer, ignoring other peers', and takes it on any link (a relay)" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var net = try fake_net.Net.init(gpa, 3, 3);
    defer net.deinit();
    net.cable(0, 2, 1, 2); // the request's route toward node 3
    var m0 = membership.Membership.init(gpa, .{}, .{ .id = 1 }, 1);
    defer m0.deinit();
    try m0.members.append(gpa, .{ .entry = .{ .id = 3, .incarnation = 1 }, .heard = 0, .route = 2 });
    const files = [_]checkpoint.File{};
    var answers: Answers = .{ .ag = undefined };
    var ag: pull.Agent = .{ .io = io, .gpa = gpa, .dir = tmp.dir, .files = &files, .members = &m0, .t = net.transport(0), .pump = Answers.pump, .pump_ctx = &answers, .sources = &.{3} };
    defer ag.deinit();
    answers.ag = &ag;
    var out = [_]u8{ 0, 0, 0, 0 };
    const src = ag.source();
    const sha = try src.pull(src.ptr, 0, 0, &out);
    try std.testing.expectEqual(@as([32]u8, @splat(0xBB)), sha);
    try std.testing.expectEqualStrings("GOOD", &out);
}
