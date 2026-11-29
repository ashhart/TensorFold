//! Split-KV shard export tests: per-rank manifest identity and empty follower shards over dump and link.
const std = @import("std");
const fabric = @import("fabric");
const plan = @import("handoff/plan.zig");
const metal = @import("handoff/metal.zig");
const im = @import("handoff/import.zig");
const p2 = @import("handoff/p2.zig");
const s = @import("handoff/synth.zig");
const cx = @import("cuda_export.zig");
const cxt = @import("cuda_export_test.zig");
const file = @import("handoff_file.zig");
const serve = @import("cuda_export_serve.zig");
const base = @import("cuda_export_serve_test.zig");

const gpa = std.testing.allocator;
const io = std.testing.io;

fn pullOverLink(a: std.mem.Allocator, arena: std.mem.Allocator, built: *cx.Built, model: []const u8, tokens: []const u32, shard: u32, shards: u32, imp: *im.Import) !fabric.decoder.Pulled {
    const half: u64 = 4 << 20;
    var link = try fabric.link_fake.Link.init(a, half, half, true, .immediate);
    defer link.deinit();
    link.up();
    const mac = link.box(0);
    const peer = link.box(1);
    var table: fabric.producer.Table = .{ .gpa = a, .ttl_ns = 60 * std.time.ns_per_s, .clock = fabric.words.nowNs };
    defer table.deinit();
    var serving: fabric.producer.Serving = undefined;
    serving.init(a, &peer, fabric.words.native, &table, model);
    defer serving.deinit();
    serving.responder.tp_rank = shard;
    serving.responder.tp_size = shards;
    try table.add(built.exp.handoff, "split", .{ .ready = &built.exp });
    var stop: std.atomic.Value(bool) = .init(false);
    const daemons = try std.Thread.spawn(.{}, fabric.link_fake.Link.run, .{ &link, &stop });
    const service = try std.Thread.spawn(.{}, fabric.producer.Serving.run, .{&serving});
    defer {
        stop.store(true, .release);
        serving.stop.store(true, .release);
        daemons.join();
        service.join();
    }
    var client = try fabric.mailbox.Client.init(&mac, fabric.words.native, 30 * std.time.ns_per_s);
    var sink: p2.ShardSink = .{ .imp = imp, .shard = shard };
    var reason: fabric.decoder.Reason = .{};
    return fabric.decoder.pull(arena, &client, built.exp.handoff, .{ .model = model, .tokens = tokens, .tp_rank = shard, .tp_size = shards, .protocol = 2 }, sink.sink(), &reason);
}

test "a KV_SPLIT pair's producers each dump their shard with rank identity, matching the replicated landing" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const upto: u64 = 700;
    const tokens = try base.tokensOf(a, upto);
    const id: [16]u8 = @splat(0x44);
    const shape: plan.Shape = .{ .upto = upto, .ds_rows = 128, .shards = 2, .split = true };
    const via = try base.target(a);
    var imp = try im.Import.init(a, shape, .{ .@"packed" = via }, .{});
    for (0..2) |k| {
        const fake = try base.Fake.initShard(upto, @intCast(k), 2);
        defer fake.deinit();
        const dump = try std.fmt.allocPrint(a, "{s}/shard{d}", .{ dir, k });
        var problem: []const u8 = "";
        const p = try serve.Produce.open(gpa, io, fake.source(), .{ .dump = dump, .model = base.model, .shard = @intCast(k), .shards = 2 }, &problem);
        defer p.stop();
        p.exported(id, tokens, try p.save(upto));
        var name_buf: [32 + file.extension.len]u8 = undefined;
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dump, file.fileName(&name_buf, id) }), a, .limited(64 << 20));
        var sink: p2.ShardSink = .{ .imp = &imp, .shard = @intCast(k) };
        var reason: fabric.decoder.Reason = .{};
        try std.testing.expectError(error.Mismatch, file.pull(a, bytes, .{ .model = base.model, .tokens = tokens, .protocol = 2 }, sink.sink(), &reason));
        const got = try file.pull(a, bytes, .{ .model = base.model, .tokens = tokens, .protocol = 2, .tp_rank = k, .tp_size = 2 }, sink.sink(), &reason);
        try std.testing.expectEqual(@as(u16, 2), got.manifest.protocol);
        try std.testing.expectEqual(@as(u64, k), got.manifest.tp_rank);
        try std.testing.expectEqual(@as(u64, 2), got.manifest.tp_size);
        var sh = shape;
        sh.shard = @intCast(k);
        try p2.check(a, sh, got.manifest);
    }
    const done = try imp.complete();
    try std.testing.expectEqual(upto, done.upto);

    // Match byte for byte against the replicated world of the same prompt.
    const w = try s.make(a, .{ .upto = upto, .ds_rows = 128, .seed = upto });
    const rep_snap = try cxt.snapshotOf(a, w);
    const built_rep = try cx.build(gpa, id, tokens, .{ .pos = upto, .ds_rows = 128, .pieces = rep_snap.pieces, .pages = rep_snap.pages });
    defer built_rep.deinit(gpa);
    const direct = try base.target(a);
    var imp_rep = try im.Import.init(a, .{ .upto = upto, .ds_rows = 128 }, .{ .@"packed" = direct }, .{});
    var sink_rep: p2.ShardSink = .{ .imp = &imp_rep, .shard = 0 };
    for (built_rep.exp.layers, built_rep.exp.sources) |layer, src| {
        for (src.parts, 0..) |bytes, pi| try sink_rep.sink().put_fn(sink_rep.sink().ptr, &layer, pi, 1, bytes);
    }
    _ = try imp_rep.complete();
    try std.testing.expectEqualSlices(u8, direct.live, via.live);
    try std.testing.expectEqualSlices(u8, direct.storage, via.storage);
}

test "a two-token TP2 prompt preserves protocol 2 on the empty follower shard over dump and link" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const upto: u64 = 1; // two-token prompt: cut at 1 token leaves 1 page on rank 0, 0 pages on rank 1
    const tokens = try base.tokensOf(a, upto);
    const id: [16]u8 = @splat(0x45);
    const shape: plan.Shape = .{ .upto = upto, .ds_rows = 1, .shards = 2, .split = true };

    // 1. Replicated baseline.
    const w = try s.make(a, .{ .upto = upto, .ds_rows = 1, .seed = upto });
    const rep_snap = try cxt.snapshotOf(a, w);
    const built_rep = try cx.build(gpa, id, tokens, .{ .pos = upto, .ds_rows = 1, .pieces = rep_snap.pieces, .pages = rep_snap.pages });
    defer built_rep.deinit(gpa);
    const direct = try base.target(a);
    var imp_rep = try im.Import.init(a, .{ .upto = upto, .ds_rows = 1 }, .{ .@"packed" = direct }, .{});
    var sink_rep: p2.ShardSink = .{ .imp = &imp_rep, .shard = 0 };
    for (built_rep.exp.layers, built_rep.exp.sources) |layer, src| {
        for (src.parts, 0..) |bytes, pi| try sink_rep.sink().put_fn(sink_rep.sink().ptr, &layer, pi, 1, bytes);
    }
    _ = try imp_rep.complete();

    // 2. Split dump path (rank 0 + empty rank 1).
    const via_dump = try base.target(a);
    var imp_dump = try im.Import.init(a, shape, .{ .@"packed" = via_dump }, .{});
    for (0..2) |k| {
        const fake = try base.Fake.initShard(upto, @intCast(k), 2);
        defer fake.deinit();
        const dump = try std.fmt.allocPrint(a, "{s}/short{d}", .{ dir, k });
        var problem: []const u8 = "";
        const p = try serve.Produce.open(gpa, io, fake.source(), .{ .dump = dump, .model = base.model, .shard = @intCast(k), .shards = 2 }, &problem);
        defer p.stop();
        p.exported(id, tokens, try p.save(upto));
        var name_buf: [32 + file.extension.len]u8 = undefined;
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dump, file.fileName(&name_buf, id) }), a, .limited(64 << 20));
        var sink: p2.ShardSink = .{ .imp = &imp_dump, .shard = @intCast(k) };
        var reason: fabric.decoder.Reason = .{};
        try std.testing.expectError(error.Mismatch, file.pull(a, bytes, .{ .model = base.model, .tokens = tokens, .protocol = 2 }, sink.sink(), &reason));
        const got = try file.pull(a, bytes, .{ .model = base.model, .tokens = tokens, .protocol = 2, .tp_rank = k, .tp_size = 2 }, sink.sink(), &reason);
        try std.testing.expectEqual(@as(u16, 2), got.manifest.protocol);
        try std.testing.expectEqual(@as(u64, k), got.manifest.tp_rank);
        try std.testing.expectEqual(@as(u64, 2), got.manifest.tp_size);
        if (k == 1) {
            try std.testing.expectEqual(@as(usize, 0), got.manifest.layers.len);
            try std.testing.expectEqual(@as(u64, 0), got.frames);
        }
        var sh = shape;
        sh.shard = @intCast(k);
        try p2.check(a, sh, got.manifest);
    }
    _ = try imp_dump.complete();
    try std.testing.expectEqualSlices(u8, direct.live, via_dump.live);
    try std.testing.expectEqualSlices(u8, direct.storage, via_dump.storage);

    // 3. Split link path (Responder + decoder.pull on rank 0 + empty rank 1).
    const via_link = try base.target(a);
    var imp_link = try im.Import.init(a, shape, .{ .@"packed" = via_link }, .{});
    for (0..2) |k| {
        const fake = try base.Fake.initShard(upto, @intCast(k), 2);
        defer fake.deinit();
        const cap = try fake.source().take(fake.source().ptr, gpa, upto);
        defer fake.source().release(cap.ctx);
        const built = try cx.build(gpa, id, tokens, cap.state);
        defer built.deinit(gpa);
        const got = try pullOverLink(gpa, a, built, base.model, tokens, @intCast(k), 2, &imp_link);
        try std.testing.expectEqual(@as(u16, 2), got.manifest.protocol);
        if (k == 1) {
            try std.testing.expectEqual(@as(usize, 0), got.manifest.layers.len);
            try std.testing.expectEqual(@as(u64, 0), got.frames);
        }
        var sh = shape;
        sh.shard = @intCast(k);
        try p2.check(a, sh, got.manifest);
    }
    _ = try imp_link.complete();
    try std.testing.expectEqualSlices(u8, direct.live, via_link.live);
    try std.testing.expectEqualSlices(u8, direct.storage, via_link.storage);
}
